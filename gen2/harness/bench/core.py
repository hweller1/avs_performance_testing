"""
Shared execution core: query embedding cache, ENN ground truth, timed ANN queries,
provenance capture, and the unified CSV writer.

Fixes two upstream harness bugs while keeping its published methodology:
  - concurrency runs against the correct per-test exact list (upstream reused the
    Unfiltered ground truth for filtered concurrency cells)
  - embeddings dict is initialized before use
"""
import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date

import numpy as np
import pymongo

import config


# ── Client ───────────────────────────────────────────────────────────────────────────
def get_collection(coll_name=None):
    client = pymongo.MongoClient(config.MONGODB_URI, readPreference="nearest")
    return client[config.DB_NAME][coll_name or config.COLL_NAME]


# ── Query embeddings (cached to CSV so reruns skip the Voyage call) ──────────────────
def query_embeddings():
    """The 50 published queries, embedded with config.QUERY_MODEL, cached to CSV.

    Routed through bench.embed_client (the Atlas proxy) rather than the voyageai SDK:
    Atlas model API keys are environment-scoped and the SDK targets api.voyageai.com,
    which rejects them. Before this change there was no working path to voyage-4-large
    query vectors at all, which silently blocked every v4 arm.
    """
    cache = config.ROOT / f"{config.DIMS}_query_embeddings_{config.QUERY_MODEL}.csv"
    if cache.exists():
        with open(cache, newline="") as f:
            return [[float(x) for x in row] for row in csv.reader(f)]
    from bench import embed_client
    embs, tokens = embed_client.embed(
        config.SEARCHES, model=config.QUERY_MODEL, dims=config.DIMS,
        dtype="float", api_key=config.VOYAGE_API_KEY)
    print(f"[embed] {len(embs)} query vectors, {tokens} tokens, model "
          f"{config.QUERY_MODEL}")
    with open(cache, "w", newline="") as f:
        csv.writer(f).writerows(embs)
    return embs


# ── Run-2 query set ──────────────────────────────────────────────────────────────────
# REAL query set (decision 2026-10-02: the only measured query corpus). Built by
# bench/build_real_query_set.py from shopper-style phrases embedded on the legacy
# Voyage platform. The corpus-derived set it replaces lives on under the
# "query_set_voyage-3.5_2048" prefix, but no runner defaults to it any more.
QUERY_SET_PREFIX = os.environ.get(
    "AVS_QUERY_SET_PREFIX",
    f"query_set_real_{config.QUERY_MODEL}_{config.DIMS}")


def query_set_path(prefix=None):
    return config.ROOT / f"{prefix or QUERY_SET_PREFIX}.npy"


def load_query_set(stratum="corpus_derived", prefix=None):
    """The run-2 query set: published 50 + ~950 corpus document vectors.

    Returns (vectors, rows). rows[j] describes vectors[j] and carries:
      qid, stratum, source_id, and `qidx` -- the query's position in the FULL
      1,000-query artifact.

    `qidx` is the load-bearing field. The batched ENN artifact keys its lists
    `Unfiltered.{qidx}` over the full set, so any stratum subset must carry the
    original index forward; re-deriving it from enumerate() after filtering
    shifts every lookup and scores each query against another query's ground
    truth. That failure is invisible in the output -- recall just reads low and
    plausible -- so the index is carried explicitly rather than recomputed.

    stratum: "corpus_derived" (the measured set), "published_50" (the continuity
    set, reported separately and never pooled with the above -- corpus document
    vectors sit in denser neighbourhoods, so pooling would let the 950 dominate a
    mean that is supposed to be comparable to the published benchmark), or "all".
    """
    npy = query_set_path(prefix)
    meta_path = config.ROOT / (npy.stem + ".meta.json")
    if not npy.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"[qset] missing {npy.name} / {meta_path.name}. Build it with "
            f"`python -m bench.build_query_set` before any run-2 cell.")
    arr = np.load(npy)
    rows = json.loads(meta_path.read_text())["queries"]
    if len(rows) != arr.shape[0]:
        raise RuntimeError(f"[qset] {npy.name} has {arr.shape[0]} vectors but "
                           f"{meta_path.name} describes {len(rows)}")
    for i, r in enumerate(rows):
        r["qidx"] = i
    if stratum != "all":
        keep = [r for r in rows if r["stratum"] == stratum]
        if not keep:
            raise RuntimeError(f"[qset] no queries with stratum={stratum!r}; "
                               f"have {sorted({r['stratum'] for r in rows})}")
        rows = keep
    vectors = [arr[r["qidx"]].tolist() for r in rows]
    print(f"[qset] {npy.name}: {len(vectors)} queries (stratum={stratum}, "
          f"dims={arr.shape[1]})", flush=True)
    return vectors, rows


def enn_lists_for(enn, rows, enn_key):
    """Ground-truth lists aligned to `rows`, looked up by qidx not by position."""
    missing = [r["qid"] for r in rows if f"{enn_key}.{r['qidx']}" not in enn]
    if missing:
        raise RuntimeError(
            f"[enn] artifact has no {enn_key} lists for {len(missing)} queries "
            f"(e.g. {missing[:3]}). Refusing to score a partial set: a missing "
            f"list is indistinguishable from a real recall difference.")
    return [enn[f"{enn_key}.{r['qidx']}"] for r in rows]


# ── Network floor ────────────────────────────────────────────────────────────────────
def measure_floor(reps=25):
    """Median `ping` round trip, in ms — the client-to-cluster network floor.

    Every measured latency includes this. Recorded per run so a reader can subtract it
    instead of guessing. Measured 2026-09-15: ~85ms with Cloudflare WARP on, ~20ms with
    it off, against a published <50ms server-side claim — i.e. the VPN alone was larger
    than the thing being measured.
    """
    # readPreference must match get_collection(), or the floor is measured against a
    # different node than the queries hit — a live suspect for the 57-70ms floors
    # recorded on 2026-09-15 against ~20ms measured separately.
    client = pymongo.MongoClient(config.MONGODB_URI, readPreference="nearest")
    db = client[config.DB_NAME]
    db.command("ping")          # discard first: connection setup and auth
    samples = []
    for _ in range(reps):
        t0 = time.time()
        db.command("ping")
        samples.append((time.time() - t0) * 1000)
    floor = float(np.median(samples))
    print(f"[floor] network p50 {floor:.1f} ms (min {min(samples):.1f}, "
          f"max {max(samples):.1f}, n={reps})")
    return floor


# ── Provenance ───────────────────────────────────────────────────────────────────────
def index_similarity(coll, index_name):
    """Read similarity back off the live index. config.SIMILARITY is what we intend
    to build; this is what is actually being queried. They diverged across clusters."""
    try:
        for i in coll.list_search_indexes():
            if i.get("name") != index_name:
                continue
            for f in (i.get("latestDefinition") or {}).get("fields", []):
                if f.get("type") == "vector":
                    return f.get("similarity"), f.get("indexingMethod")
    except Exception:
        pass
    return None, None


def _client_host(client):
    """Host label that also works against a sharded cluster.

    `client.address` raises InvalidOperation when the driver is load-balancing
    across several mongoses, which is exactly the case on a sharded deployment —
    so reading it unguarded made every sharded run die in provenance() before
    measuring anything.
    """
    try:
        addr = client.address
        if addr:
            return addr[0].split("-shard")[0]
    except Exception:
        pass
    try:
        nodes = sorted(client.nodes)
        if nodes:
            return nodes[0][0].split("-shard")[0]
    except Exception:
        pass
    return "unknown"


def _mongot_version():
    """mongot build for this run's provenance.

    No driver command exposes it. The authoritative value comes from bench.probe_build,
    which reads the feature-flag block of a $vectorSearch explain; point AVS_BUILD_PROBE
    at its JSON. AVS_MONGOT_VERSION, the run-2 static label, is still honoured, but if
    both are set they must agree: a hand-typed label that disagrees with the probe is
    exactly how mixed builds would slip into one page.
    """
    import json
    import os
    label = os.environ.get("AVS_MONGOT_VERSION")
    probe_path = os.environ.get("AVS_BUILD_PROBE")
    if probe_path:
        probed = json.loads(open(probe_path).read()).get("mongot_version")
        if not probed:
            raise RuntimeError(f"{probe_path} has no unique mongot_version; re-run bench.probe_build")
        if label and label != probed:
            raise RuntimeError(f"AVS_MONGOT_VERSION={label} disagrees with probe {probe_path} ({probed})")
        return probed
    return label or "unrecorded"


def provenance(index_name, arm, sku, net_floor_ms=None, coll=None, quant_key=None,
               enn_source_index=None, ram_resident=None):
    client = pymongo.MongoClient(config.MONGODB_URI)
    server_version = client.server_info().get("version", "unknown")
    host = _client_host(client)
    similarity, _ = index_similarity(coll, index_name) if coll is not None else (None, None)
    mongot_version = _mongot_version()
    return {
        "server_version": server_version,
        "mongot_version": mongot_version,
        "index_name": index_name,
        "stored_source": config.RETURN_STORED_SOURCE,
        "concurrent": config.CONCURRENT_SEGMENT_QUERY,
        "arm": arm,
        "sku": sku,
        "run_date": date.today().isoformat(),
        "net_floor_ms": round(net_floor_ms, 1) if net_floor_ms is not None else None,
        "embedding_model": config.QUERY_MODEL,
        "cluster_host": host,
        "quant_key": quant_key,
        "similarity": similarity,
        "corpus_coll": coll.name if coll is not None else config.COLL_NAME,
        "enn_source_index": enn_source_index or index_name,
        "ram_resident": ram_resident,
    }


# ── Query-vector encoding ────────────────────────────────────────────────────────────
def encode_query(embedding, encoding="float"):
    """Encode a float query vector to match the index's ingested representation.

    Required, not cosmetic: a float query against an int8 binData index returns zero
    results silently (measured 2026-09-15). See config.QUERY_ENCODING.
    """
    if encoding == "float":
        return embedding if isinstance(embedding, list) else list(embedding)
    from bson.binary import Binary, BinaryVectorDtype
    v = np.asarray(embedding, dtype=np.float32)
    if encoding == "int8":
        scale = 127.0 / max(float(np.abs(v).max()), 1e-9)
        q = np.clip(np.round(v * scale), -127, 127).astype(np.int8)
        return Binary.from_vector([int(x) for x in q], BinaryVectorDtype.INT8)
    if encoding == "packed_bit":
        bits = (v > 0).astype(np.uint8)
        packed = np.packbits(bits)          # 2048 bits -> 256 bytes
        return Binary.from_vector([int(b) for b in packed],
                                  BinaryVectorDtype.PACKED_BIT)
    raise ValueError(f"unknown encoding {encoding}")


# ── Pipelines ────────────────────────────────────────────────────────────────────────
def vector_search_stage(index, embedding, k, candidates=None, filter_clause=None,
                        exact=False, path=None, stored=None, encoding="float"):
    """stored=False forces returnStoredSource off — required inside $rankFusion /
    $scoreFusion subpipelines, which reject it (measured on 9.0.0-rc3, 2026-08-13:
    'input pipelines must not contain $vectorSearch because it modifies or transforms
    the input documents'; concurrent:true is accepted)."""
    stage = {
        "index": index,
        "path": path or config.VECTOR_FIELD,
        "queryVector": encode_query(embedding, encoding),
        "limit": k,
    }
    if exact:
        stage["exact"] = True
    else:
        stage["numCandidates"] = candidates
        # Always send the boolean, both values. Previously AVS_CONCURRENT=0 simply
        # omitted the field, so the "off" arm inherited the server default and the
        # ablation was a silent no-op producing two identical curves.
        stage["concurrent"] = bool(config.CONCURRENT_SEGMENT_QUERY)
        if (config.RETURN_STORED_SOURCE if stored is None else stored):
            stage["returnStoredSource"] = True
    if filter_clause is not None:
        stage["filter"] = filter_clause
    return {"$vectorSearch": stage}


def run_titles_query(coll, pipeline, k):
    """Run a pipeline and return up to k result keys (config.RECALL_FIELD, stringified).

    Named for continuity with the published harness; the unit is now _id by default —
    see config.RECALL_FIELD for why.
    """
    cursor = coll.aggregate(pipeline)
    keys = []
    for doc in cursor:
        keys.append(str(doc.get(config.RECALL_FIELD)))
        if len(keys) >= k:
            break
    return keys


def timed_ann_query(coll, index, embedding, k, candidates, filter_clause,
                    exact_titles=None, encoding="float", path=None,
                    source_id=None):
    """One ANN query; returns (recall_or_None, seconds).

    `path` exists for the dimensionality arm, where one collection carries a
    vector field per dimensionality and one index covers all of them. Without it
    every call fell back to config.VECTOR_FIELD and mongot rejected the query
    with "vector is not indexed as vector" -- the default field does not exist
    on that collection at all.
    """
    vpath = path or config.VECTOR_FIELD
    # Retrieve k+1 when the query came from a corpus document, so that dropping the
    # document's own _id still leaves k to score. Do NOT assume the self hit lands at
    # rank 1: under binary quantization that is not guaranteed, so it is excluded by
    # _id from both sides rather than by position.
    fetch = k + 1 if source_id else k
    pipeline = [
        vector_search_stage(index, embedding, fetch, candidates, filter_clause,
                            encoding=encoding, path=vpath),
        {"$project": {vpath: 0}},
    ]
    start = time.time()
    ann = run_titles_query(coll, pipeline, fetch)
    elapsed = time.time() - start
    recall = None
    if exact_titles is not None:
        recall = score_recall(ann, exact_titles, k, source_id)
    return recall, elapsed


def score_recall(ann_ids, enn_ids, k, source_id=None):
    """|ANN top-k AND ENN top-k| / k, with the self-match removed from BOTH sides.

    A query built from a corpus document retrieves that document. Leaving it in gives
    every such query one trivially-correct slot and biases recall upward by up to ~10 pp
    at k=10. Removing it from only one side is worse than leaving it in.
    """
    if source_id:
        ann_ids = [i for i in ann_ids if i != source_id]
        enn_ids = [i for i in enn_ids if i != source_id]
    expected = set(enn_ids[:k])
    got = set(ann_ids[:k])
    return len(expected & got) / len(expected) if expected else None


# ── ENN ground truth ─────────────────────────────────────────────────────────────────
def batched_enn_path(collection, field, encoding, metric):
    """Artifact written by bench.enn_build -- one corpus scan for all queries."""
    return config.ROOT / (f"enn_{collection}_{field}_{encoding}_{metric}"
                          f"_{config.QUERY_MODEL}_{config.DIMS}.json")


def load_batched_enn(coll, field=None, encoding="float", metric=None,
                     filters=("Unfiltered",), n_queries=None):
    """Load precomputed ENN if it exists and actually covers what we need.

    Returns (cache, meta) or (None, None). Prefer this over build_or_load_enn's
    `exact: true` path: that rescans the corpus ONCE PER QUERY (~45 min per arm for 50
    queries in run 1), so at 1,000 queries it is ~15 h per set. The batched artifact is
    one scan for every query at once.

    Deliberately strict about coverage. A partially-covering artifact silently scores some
    cells against ground truth and others against nothing, which is indistinguishable from
    a real recall difference in the output.
    """
    field = field or config.VECTOR_FIELD
    metric = metric or config.SIMILARITY
    path = batched_enn_path(coll.name, field, encoding, metric)
    if not path.exists():
        return None, None
    data = json.loads(path.read_text())
    meta = data.get("_meta", {})
    nq = n_queries if n_queries is not None else meta.get("n_queries", 0)
    missing = [f"{name}.{i}" for name in filters for i in range(nq)
               if f"{name}.{i}" not in data]
    if missing:
        print(f"[enn] {path.name} exists but is missing {len(missing)} of "
              f"{len(filters) * nq} keys (e.g. {missing[:3]}); NOT using it", flush=True)
        return None, None
    print(f"[enn] using batched artifact {path.name} "
          f"({meta.get('n_queries')} queries, filters {sorted(meta.get('filters', {}))}, "
          f"built {meta.get('built_at')})", flush=True)
    return data, meta


def build_or_load_enn(coll, index, embeddings, filters: dict, encoding="float"):
    """
    filters: {"Unfiltered": None, "filtered": <clause>}
    Returns {f"{name}.{i}": [keys...]} at k=max published limit.

    The cache is keyed by INDEX as well as corpus/model/dims — see
    config.enn_cache_path for why sharing one file across arms invalidated a
    full day of measurements.

    WARNING: exhaustive search over the full corpus — exhausts search-node memory.
    Run this alone, never adjacent to measured runs.
    """
    path = config.enn_cache_path(coll.name, index)
    cache = {}
    if path.exists():
        cache = json.loads(path.read_text())
    k = max(config.GRID["k_values"])
    changed = False
    for name, clause in filters.items():
        for i, emb in enumerate(embeddings):
            key = f"{name}.{i}"
            if key in cache:
                continue
            print(f"[enn] building exact results for {key}")
            pipeline = [
                vector_search_stage(index, emb, k, filter_clause=clause, exact=True,
                                    encoding=encoding),
                {"$project": {config.VECTOR_FIELD: 0}},
            ]
            hits = run_titles_query(coll, pipeline, k)
            # An index over int8 or packed-bit binData returns zero results, silently
            # and with no error, for a float query vector. Caching that empty list
            # would make every arm score 0% recall against a ground truth that looks
            # structurally fine — so refuse rather than persist it.
            if not hits:
                raise RuntimeError(
                    f"[enn] {key} on {index} returned ZERO results. Almost certainly a "
                    f"query-encoding mismatch: this index wants "
                    f"encoding={encoding!r}. Nothing cached.")
            cache[key] = hits
            changed = True
            if changed and i % 10 == 0:
                path.write_text(json.dumps(cache, indent=2))
    if changed:
        path.write_text(json.dumps(cache, indent=2))
    return cache


# ── idLookup path counters ────────────────────────────────────────────────────────────
def idlookup_counters(coll):
    """serverStatus().metrics.search.idLookup counters, flattened to dotted keys.

    The measured check (2026-09-30): storedSource OFF moves sbe.found and
    enrichBatchesStarted; storedSource ON leaves everything flat (idLookup is
    bypassed entirely). Either pattern is fine -- what is NOT fine is a non-zero
    `notHandled` delta across a measured run, which means some queries silently
    took the legacy path and the cell mixes two executions.
    """
    try:
        s = coll.database.command("serverStatus")
        m = s["metrics"]["search"]["idLookup"]
    except Exception as e:
        print(f"[idlookup] serverStatus unavailable ({type(e).__name__}); "
              "path gate skipped")
        return {}
    out = {}
    for leg in ("sbe", "aggregation"):
        for kind in ("found", "notFound", "notHandled"):
            out[f"{leg}.{kind}"] = int(m.get(leg, {}).get(kind, 0))
    out["enrichBatchesStarted"] = int(m.get("enrichBatchesStarted", 0))
    return out


# ── Warmup ───────────────────────────────────────────────────────────────────────────
def warmup(coll, index, embeddings, filter_clause=None, k=10, candidates=1000,
           encoding="float", n=None, path=None):
    """Page the index into the search-node cache before timing anything.

    Measured on the 15.3M corpus (2026-08-28): a cold exact query took ~5 min against
    ~15-20s warm — roughly 15x. Each cluster and each index has its own cache, so an
    unwarmed first cell is not slightly pessimistic, it is wrong. Returns seconds spent.
    """
    start = time.time()
    # n=None keeps the small default. A per-cell warm passes n=len(embeddings): the timed cell then
    # touches 950 DISTINCT queries, and warming only a few leaves the first pass over the rest cold,
    # which lands inside that cell's p99 (the "limit 100 is faster at nc 500 than nc 200" artifact).
    n = min(len(embeddings), n if n else config.WARMUP_QUERIES)
    for emb in embeddings[:n]:
        pipeline = [
            vector_search_stage(index, emb, k, candidates, filter_clause,
                                encoding=encoding, path=path),
            {"$project": {(path or config.VECTOR_FIELD): 0}},
        ]
        try:
            run_titles_query(coll, pipeline, k)
        except Exception as e:
            print(f"[warmup] query failed: {str(e)[:100]}")
            break
    warm_members(coll, [[vector_search_stage(index, emb, k, candidates, filter_clause, encoding=encoding, path=path),
                         {"$project": {(path or config.VECTOR_FIELD): 0}}] for emb in embeddings[:n]], k)
    elapsed = time.time() - start
    print(f"[warmup] {n} queries on {index} in {elapsed:.1f}s "
          f"({elapsed / max(n, 1):.1f}s/query)")
    return elapsed


# ── Sweep cell execution ─────────────────────────────────────────────────────────────
def server_ms_from_explain(ex):
    """mongot's own per-query engine time, in ms.

    The client-observed floor to the cluster is ~54 ms of pure coast-to-coast RTT,
    which is 2-5x a real query. These numbers are measured
    inside mongot and are immune to that. Returns (total_ms, agg_stage_ms); the two
    should track each other closely on a warm index -- if they diverge, explain is
    skipping work that a real query does and the number is not publishable.
    """
    total = agg = None
    try:
        total = ex["stages"][0]["query"]["stats"]["context"]["millisElapsed"]
    except (KeyError, IndexError, TypeError):
        pass
    try:
        agg = ex["stages"][1]["executionTimeMillisEstimate"]
    except (KeyError, IndexError, TypeError):
        pass
    return total, agg


def explain_pass(coll, index, embeddings, k, candidates, filter_clause=None,
                 encoding="float", path=None):
    """Explain-only pass for server-side latency.

    Deliberately SEPARATE from the timed pass: interleaving explain with a timed
    query measures two different executions of the same pipeline and contaminates
    both. Run this after the timed pass, over the same already-warm index.
    """
    vpath = path or config.VECTOR_FIELD
    totals, aggs = [], []
    for emb in embeddings:
        pipeline = [
            vector_search_stage(index, emb, k, candidates, filter_clause,
                                encoding=encoding, path=vpath),
            {"$project": {vpath: 0}},
        ]
        try:
            ex = coll.database.command(
                "explain", {"aggregate": coll.name, "pipeline": pipeline,
                            "cursor": {}}, verbosity="executionStats")
        except Exception as e:
            print(f"[explain] failed: {str(e)[:100]}")
            continue
        t, a = server_ms_from_explain(ex)
        if t is not None:
            totals.append(t)
        if a is not None:
            aggs.append(a)
    return totals, aggs


def max_grid_candidates():
    """Widest search the grid will ask for."""
    return min(max(config.GRID["k_values"]) * max(config.GRID["mult"]),
               config.NUMCANDIDATES_CAP)


def warmup_until_stable(coll, index, embeddings, filter_clause=None, k=None,
                        candidates=None, encoding="float", max_passes=6,
                        tol=0.15, path=None):
    """Warm until server-side p50 stops moving, then report how many passes it took.

    config.WARMUP_QUERIES fixed passes is not enough: the corpus has ~21 Lucene
    segments and a first look at a freshly-READY index read server p50 74 ms with a
    min of 3.7 ms -- a bimodal distribution where p50 measures cold-segment incidence
    rather than latency. Stop when consecutive passes agree within `tol`.

    Warms at the grid's WIDEST numCandidates, not at a fixed 1000. Warming narrow and
    then measuring wide leaves the outer graph regions cold and reads as a latency
    cliff in the product: scalar-quantized measured 127.9 ms at nc=4000 warmed to
    1000, and 8.9 ms warmed to 4000 -- a 14x artifact that looked like a real finding.
    A wide warm subsumes the narrower searches.
    """
    if candidates is None:
        candidates = max_grid_candidates()
    if k is None:
        k = max(config.GRID["k_values"])
    vpath = path or config.VECTOR_FIELD
    prev, passes = None, 0
    for i in range(max_passes):
        for emb in embeddings:
            pipeline = [
                vector_search_stage(index, emb, k, candidates, filter_clause,
                                    encoding=encoding, path=vpath),
                {"$project": {vpath: 0}},
            ]
            try:
                run_titles_query(coll, pipeline, k)
            except Exception as e:
                print(f"[warmup] query failed: {str(e)[:100]}")
                return i
        passes = i + 1
        totals, _ = explain_pass(coll, index, embeddings[:10], k, candidates,
                                 filter_clause, encoding, vpath)
        if not totals:
            break
        p50 = float(np.median(totals))
        moved = abs(p50 - prev) / max(prev, 1e-9) if prev is not None else 1.0
        print(f"[warmup] pass {passes} on {index}: server p50 {p50:.2f} ms"
              + (f" (moved {moved*100:.0f}%)" if prev is not None else ""))
        if prev is not None and moved <= tol:
            return passes
        prev = p50
    return passes


def run_cell(coll, index, embeddings, k, candidates, concurrency, filter_clause,
             exact_lists, encoding="float", with_explain=True, path=None,
             source_ids=None):
    """
    exact_lists: list aligned with embeddings, each the exact titles for that query
    (correct per-test list — fixes upstream bug). Returns metrics dict fragment.

    source_ids: aligned with embeddings, the _id a query vector was taken from, or
    None for a query that is not a corpus document. A corpus-derived query retrieves
    its own document, and that self-match is removed from BOTH the ANN and the ENN
    side before scoring. Leaving it in hands every such query one free correct slot
    and inflates recall by up to ~10 pp at k=10 -- and 950 of the 1,000 queries are
    corpus-derived, so this is not an edge case. Removing it from only one side is
    worse than leaving it in.
    """
    if source_ids is None:
        source_ids = [None] * len(embeddings)
    if len(source_ids) != len(embeddings):
        raise ValueError(f"source_ids has {len(source_ids)} entries for "
                         f"{len(embeddings)} queries")
    recalls, times, per_pass = [], [], []
    n = len(embeddings)
    # Upstream clamped this to min(concurrency, numCandidates). Client concurrency
    # is how many requests are in flight and has nothing to do with how many
    # candidates the graph visits, so the clamp silently downgraded conc=100 to 50
    # at nc=50 -- which is precisely the gen-1 published 5x ratio for k=10, the cell
    # we most want at high concurrency. Dropped.
    eff_concurrency = concurrency

    if eff_concurrency == 1:
        # Repeat the recall pass: a single pass carries 0.8-2.4pp of run-to-run
        # engine noise (see config.RECALL_REPEATS), which is larger than several
        # of the inter-arm differences we want to report.
        #
        # Latency is timed on EVERY pass with a shuffled order per pass, not
        # just the first: a single ordered pass lets OS caching, connection
        # reuse, or segment-warming line up with query order and bias the
        # percentiles. p95 comes from all passes' samples pooled.
        import random
        order = list(range(n))
        per_pass = []
        for rep in range(max(1, config.RECALL_REPEATS)):
            if rep:
                random.shuffle(order)
            pass_recalls = []
            for j in order:
                r, t = timed_ann_query(coll, index, embeddings[j], k, candidates,
                                       filter_clause, exact_lists[j], encoding,
                                       path, source_id=source_ids[j])
                pass_recalls.append(r)
                times.append(t)          # every pass, not just the first
            good = [x for x in pass_recalls if x is not None]
            if good:
                per_pass.append(float(np.mean(good)) * 100)
            recalls.extend(pass_recalls)
        passes_done = max(1, config.RECALL_REPEATS)
        qps = n * passes_done / float(np.sum(times))
    else:
        futures = []
        with ThreadPoolExecutor(max_workers=eff_concurrency) as ex:
            start = time.time()
            for emb, exact, sid in zip(embeddings, exact_lists, source_ids):
                futures.append(ex.submit(
                    timed_ann_query, coll, index, emb, k, candidates,
                    filter_clause, exact, encoding, path, source_id=sid))
            for f in as_completed(futures):
                r, t = f.result()
                recalls.append(r)
                times.append(t)
            qps = n / (time.time() - start)

    recalls = [r for r in recalls if r is not None]
    cell = {
        "Recall": float(np.mean(recalls)) * 100 if recalls else None,
        "recall_spread_pp": (round(max(per_pass) - min(per_pass), 3)
                             if eff_concurrency == 1 and len(per_pass) > 1 else None),
        "recall_passes": len(per_pass) if eff_concurrency == 1 else 1,
        "Mean Latency (ms)": float(np.mean(times)) * 1000,
        "p95 Latency": float(np.percentile(times, 95)) * 1000,
        "p99 Latency": float(np.percentile(times, 99)) * 1000,
        "QPS": qps,
        "Concurrent Requests": eff_concurrency,
    }

    # Server-side latency, measured AFTER the timed pass over the same warm index.
    # Only at concurrency 1: mongot's per-query time does not depend on how many
    # requests the client has in flight, so repeating it per concurrency level would
    # be redundant work. Throughput is the metric for those cells.
    if with_explain and eff_concurrency == 1:
        totals, aggs = explain_pass(coll, index, embeddings, k, candidates,
                                    filter_clause, encoding, path)
        if totals:
            cell["server_mean_ms"] = float(np.mean(totals))
            cell["server_p50_ms"] = float(np.median(totals))
            cell["server_p99_ms"] = float(np.percentile(totals, 99))
        if aggs:
            cell["server_agg_mean_ms"] = float(np.mean(aggs))
    return cell


# ── Results ──────────────────────────────────────────────────────────────────────────
# G5. Run 1 gated the floor as a FRACTION of the smallest mean latency, which can
# never pass for a client-side benchmark: even a 2 ms floor against a 5 ms mean is
# 40%. All 51 run-1 files carry the *.UNSOUND-LATENCY.csv marker for that reason, so
# the marker discriminated nothing. Worse for run 2 -- the in-region floor is now
# ~0.35 ms, and a genuinely excellent 1 ms cell would read 35% and be stamped
# unsound, i.e. the fraction gate penalises exactly the fast cells it should pass.
#
# Replaced with an ABSOLUTE gate: the floor is a property of where the client sits,
# not of how fast the query is, so the threshold belongs on the floor alone.
# 3 ms is the pre-flight bar for an in-region client; measured us-east-1
# in-region is 0.34-0.37 ms, so there is an order of magnitude of headroom and a
# failure means the client moved, not that the engine got fast.
FLOOR_GATE_MAX_MS = float(os.environ.get("AVS_FLOOR_GATE_MAX_MS", "3.0"))

# Kept only so an old caller importing it does not break; no longer consulted.
FLOOR_GATE_FRACTION = 0.30


def floor_gate(rows):
    """Reject a latency set whose network floor is too large to publish against.

    Measured 2026-09-15: floors of 56.7-70.0ms under an ~87ms mean left 17-30ms of
    signal, with the floor varying 13ms across arms — comparable to the entire
    inter-arm difference. That made the arm *ranking* suspect, not just absolutes.
    Run 2 moved the client in-region (us-east-1, 0.34-0.37 ms) to fix that, and this
    gate is how we prove the move held rather than assuming it.
    """
    floors = [r.get("net_floor_ms") for r in rows]
    means = [r.get("Mean Latency (ms)") for r in rows
             if isinstance(r.get("Mean Latency (ms)"), (int, float))]
    if not means:
        return True, "no latency rows"
    if any(f is None for f in floors):
        return False, "net_floor_ms missing on at least one row"
    worst, smallest = max(floors), min(means)
    if worst > FLOOR_GATE_MAX_MS:
        return (False, f"floor {worst:.2f}ms exceeds the absolute gate "
                       f"{FLOOR_GATE_MAX_MS:.2f}ms — the client is not in-region; "
                       f"relative deltas only")
    return True, (f"floor {worst:.2f}ms <= {FLOOR_GATE_MAX_MS:.2f}ms gate "
                  f"(smallest mean {smallest:.2f}ms)")


def write_results(rows, filename):
    ok, why = floor_gate(rows)
    if not ok:
        print(f"[results] FLOOR GATE FAILED: {why}")
        print("[results] writing anyway to *.UNSOUND-LATENCY.csv — recall is usable, "
              "absolute latency is not")
        filename = filename.replace(".csv", ".UNSOUND-LATENCY.csv")
    else:
        print(f"[results] floor gate ok: {why}")
    out = config.RESULTS / filename
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=config.CSV_COLUMNS)
        w.writeheader()
        for row in rows:
            w.writerow({c: row.get(c) for c in config.CSV_COLUMNS})
    print(f"[results] {len(rows)} rows -> {out}")
    return out


# ── Warm every replica-set member ──────────────────────────────────────────────────
# Measured 2026-11-07 (run 3): reads go out with readPreference=nearest, so a query lands on any of the three
# mongod members, and each member has its own WiredTiger cache. One warm pass over N queries leaves a given
# query's documents cold on ~2/3 of members, so the timed pass pays a cold document read on some queries --
# a 4-5 ms tail on a ~4 ms ANN query (exact_n30000: p99 10.5 ms cold member, 4.1-4.9 ms once each member was
# warmed directly; run 2 read 5.0 ms because its clusters had been queried for days). Warm each member
# directly before timing. Sharded (mongos) clusters return [coll] unchanged.
_MEMBER_CLIENTS = {}


def member_collections(coll, uri=None):
    import os
    if os.environ.get("AVS_WARM_ALL_MEMBERS", "1") == "0":
        return []
    uri = uri or config.MONGODB_URI
    hello = coll.database.client.admin.command("hello")
    hosts = hello.get("hosts") or []
    if not hosts or hello.get("msg") == "isdbgrid":
        return []
    parsed = pymongo.uri_parser.parse_uri(uri)
    out = []
    for h in hosts:
        key = (uri, h)
        if key not in _MEMBER_CLIENTS:
            _MEMBER_CLIENTS[key] = pymongo.MongoClient(
                h, username=parsed.get("username"), password=parsed.get("password"),
                authSource=parsed["options"].get("authSource", "admin"), tls=True, directConnection=True,
                readPreference="secondaryPreferred", serverSelectionTimeoutMS=20000)
        out.append(_MEMBER_CLIENTS[key][coll.database.name][coll.name])
    return out


def warm_members(coll, pipelines, k, uri=None):
    """Run every warm pipeline once on each replica-set member (direct connection)."""
    n = 0
    for mc in member_collections(coll, uri):
        for pipe in pipelines:
            try:
                run_titles_query(mc, pipe, k); n += 1
            except Exception as e:
                print(f"[warm-members] query failed: {str(e)[:100]}")
    return n
