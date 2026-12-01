"""
Batched exact-nearest-neighbour ground truth: one corpus scan, all queries at once.

WHY BATCHED. `core.build_or_load_enn` builds ground truth with `exact: true` against the
live index, which rescans the corpus ONCE PER QUERY. Run 1 measured ~45 min per arm for 50
queries over 15.3M; at the 1,000-query set that is ~15 h per set and ~180 h for the suite.
Batching inverts the cost: stream the corpus once, one GEMM against every query, per-query
min-heaps of size k. Cost is then dominated by the single scan, so query count is nearly
free -- ~45 min for the float32 field.

WHAT ENN MEANS HERE. Exact in the INDEX's OWN representation, not in float32. Recall is
meant to measure graph-traversal loss, not quantization loss, so for the int8 corpus both
corpus and query are int8 -- which is exactly what `exact: true` on an int8 index computes.
Getting this wrong makes every int8 recall number measure the wrong thing.

SHARING. ENN is index-independent for a fixed (collection, field, similarity) -- verified
byte-identical over 1,100 ranked positions in run 1 -- so scalar and binary share one set
and int8/int8bq share another. Filtered levels scan only matching documents, so they are
CHEAPER than unfiltered, not more expensive.

SELF-MATCH. Corpus-derived queries retrieve their own document. This writes k+PAD
neighbours so the scorer can drop a query's `source_id` from BOTH the ANN and the ENN set
and still have k left. Do not assume the self hit is at rank 1 -- under binary quantization
that is not guaranteed.

  AVS_BENCH_URI="$AVS_URI_BINSCALAR" python -u -m bench.enn_build \
      --collection amazon_ecommerce_voyage_latest_2048_binData \
      --encoding float --filters Unfiltered,excl_50,excl_80,excl_90,excl_99,excl_99p9
"""
import argparse
import heapq
import json
import time

import numpy as np
import pymongo
from bson import ObjectId

import config
from bench import core

BATCH = 2000
PAD = 10
FILTER_INDEX = "idx_highcard"   # mongod index on highCardinalityCategoryInt            # headroom above k so self-match exclusion still leaves k
DTYPE_FLOAT32 = 0x27
DTYPE_INT8 = 0x03
DTYPE_PACKED_BIT = 0x10


def load_query_set(prefix=None):
    """Returns (vectors, meta_rows). Falls back to the published-50 CSV."""
    prefix = prefix or f"query_set_real_{config.QUERY_MODEL}_{config.DIMS}"
    npy = config.ROOT / f"{prefix}.npy"
    meta = config.ROOT / f"{prefix}.meta.json"
    if npy.exists() and meta.exists():
        v = np.load(npy).astype(np.float32)
        m = json.loads(meta.read_text())["queries"]
        print(f"[enn] query set {npy.name}: {v.shape[0]} queries "
              f"({sum(1 for r in m if r['stratum'] == 'published_50')} published)", flush=True)
        return v, m
    print("[enn] no built query set; falling back to the published 50", flush=True)
    v = np.asarray(core.query_embeddings(), dtype=np.float32)
    m = [{"qid": f"pub-{i}", "stratum": "published_50", "source_id": None}
         for i in range(v.shape[0])]
    return v, m


def decode_batch(raws, encoding, dims):
    """binData payloads -> float32 matrix in the index's own representation."""
    if encoding == "float":
        return np.frombuffer(b"".join(raws), dtype="<f4").reshape(len(raws), dims) \
                 .astype(np.float32, copy=True)
    if encoding == "int8":
        return np.frombuffer(b"".join(raws), dtype=np.int8).reshape(len(raws), dims) \
                 .astype(np.float32)
    if encoding == "packed_bit":
        b = np.frombuffer(b"".join(raws), dtype=np.uint8).reshape(len(raws), dims // 8)
        return np.unpackbits(b, axis=1).astype(np.float32)
    raise ValueError(encoding)


def prepare_queries(q, encoding, dims):
    """Put queries in the same representation the index is queried with."""
    if encoding == "float":
        out = q[:, :dims].astype(np.float32)
    elif encoding == "int8":
        out = np.empty((q.shape[0], dims), dtype=np.float32)
        for i, v in enumerate(q[:, :dims]):
            scale = 127.0 / max(float(np.abs(v).max()), 1e-9)
            out[i] = np.clip(np.round(v * scale), -127, 127)
    elif encoding == "packed_bit":
        out = (q[:, :dims] > 0).astype(np.float32)
    else:
        raise ValueError(encoding)
    return out


def expected_len(encoding, dims):
    return {"float": 2 + dims * 4, "int8": 2 + dims, "packed_bit": 2 + dims // 8}[encoding]


def expected_dtype(encoding):
    return {"float": DTYPE_FLOAT32, "int8": DTYPE_INT8,
            "packed_bit": DTYPE_PACKED_BIT}[encoding]


def _save_partial(ckpt, label, last_id, seen, heaps):
    ckpt.write_text(json.dumps({
        "partial": {"level": label, "last_id": last_id, "seen": seen,
                    "heaps": [[[sc, i] for sc, i in h] for h in heaps]}}))


def _load_partial(ckpt, label, nq):
    """Returns (heaps, last_id, seen) or (None, None, 0)."""
    if not ckpt.exists():
        return None, None, 0
    d = json.loads(ckpt.read_text()).get("partial") or {}
    if d.get("level") != label or len(d.get("heaps") or []) != nq:
        return None, None, 0
    heaps = [[(float(sc), i) for sc, i in h] for h in d["heaps"]]
    for h in heaps:
        heapq.heapify(h)
    print(f"[enn] {label}: resuming after _id {d['last_id']} ({d['seen']:,} scanned)",
          flush=True)
    return heaps, d["last_id"], int(d.get("seen", 0))


def build_one(coll, field, encoding, metric, q, k, filter_clause, label, ckpt=None):
    """One streaming pass. Returns {query_index: [ranked _id strings]}.

    Resume behaviour differs by pass type, and the asymmetry is forced rather than chosen.
    An UNFILTERED pass can sort by _id and resume on `_id > last_id` for free, because it
    is a full scan either way. A FILTERED pass is hinted onto idx_highcard to stay
    proportional to its pass-through rate; sorting that by _id would abandon the hint and
    make the planner FETCH all 15.3M documents to evaluate the filter -- 122 GiB, which is
    the whole thing the hint exists to avoid. So filtered levels checkpoint at LEVEL
    granularity only: a restart re-does the level in progress but skips completed ones.
    That is acceptable because the filtered levels are short (excl_50 is the longest at
    ~30 min) while the unfiltered pass is ~60 min and is the one worth protecting.
    """
    dims = config.DIMS if field in (config.VECTOR_FIELD, "embedding") \
        else int(field.split("_")[0])
    qm = prepare_queries(q, encoding, dims)
    if metric == "cosine":
        qm = qm / np.maximum(np.linalg.norm(qm, axis=1, keepdims=True), 1e-9)
    qT = np.ascontiguousarray(qm.T)
    nq = qm.shape[0]
    keep = k + PAD
    resumable = filter_clause is None        # see docstring
    heaps, resume_after, pre_seen = (_load_partial(ckpt, label, nq)
                                     if (ckpt and resumable) else (None, None, 0))
    if heaps is None:
        heaps = [[] for _ in range(nq)]
        resume_after, pre_seen = None, 0

    query = dict(filter_clause or {})
    total = coll.count_documents(query, maxTimeMS=600000) if filter_clause \
        else coll.estimated_document_count()
    print(f"[enn] {label}: field={field} enc={encoding} metric={metric} "
          f"scanning {total:,} docs for {nq} queries, keeping top {keep}", flush=True)

    probe = coll.find_one(query, {field: 1})
    if probe is None or field not in probe:
        raise SystemExit(f"[enn] {label}: no document carries {field!r}")
    raw = bytes(probe[field])
    if raw[0] != expected_dtype(encoding) or len(raw) != expected_len(encoding, dims):
        raise SystemExit(
            f"[enn] {label}: {field} is dtype 0x{raw[0]:02x} len {len(raw)}, expected "
            f"0x{expected_dtype(encoding):02x} / {expected_len(encoding, dims)} for "
            f"encoding={encoding!r}. Wrong collection, field, or encoding.")

    t0, seen, ids, raws = time.time(), pre_seen, [], []
    last_flushed_id = resume_after

    def flush():
        m = decode_batch(raws, encoding, dims)
        if metric == "cosine":
            m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
        if metric == "euclidean":
            s = -(np.sum(m * m, axis=1, keepdims=True) - 2.0 * (m @ qT)
                  + np.sum(qm * qm, axis=1))
        else:
            s = m @ qT                      # cosine (pre-normalized) or dotProduct
        take = min(keep, s.shape[0])
        for j in range(nq):
            col = s[:, j]
            idx = np.argpartition(col, -take)[-take:]
            h = heaps[j]
            for r in idx:
                item = (float(col[r]), ids[r])
                if len(h) < keep:
                    heapq.heappush(h, item)
                elif item[0] > h[0][0]:
                    heapq.heapreplace(h, item)

    # HINT the filter index explicitly. Without it the planner picks a COLLSCAN at broad
    # selectivity -- measured 2026-10-01: excl_50 (50% pass) COLLSCANs and times out at
    # 600 s, while the same count with hint="idx_highcard" returns in 1.8 s. A COLLSCAN
    # here reads every 8 KB vector, so a filtered pass would cost the same as unfiltered
    # and the whole "filtered ENN is cheaper" cost model would be wrong.
    # OUTER RESUME LOOP. Atlas rolls OS maintenance across the fleet unannounced -- on
    # 2026-10-01 it killed a derivation at 49.6% on `for doc in cursor`, a code path whose
    # write-side retries did not cover it. A 60-minute scan that cannot resume loses
    # everything to a one-minute stepdown.
    stalls, batches = 0, 0
    while True:
        try:
            qq = dict(query)
            if resumable and last_flushed_id:
                qq["_id"] = {"$gt": ObjectId(last_flushed_id)}
            cur = coll.find(qq, {field: 1})
            if filter_clause:
                try:
                    cur = cur.hint(FILTER_INDEX)
                except Exception as e:
                    print(f"[enn] {label}: hint({FILTER_INDEX}) rejected "
                          f"({type(e).__name__}); the planner may COLLSCAN", flush=True)
            elif resumable:
                cur = cur.sort("_id", 1)
            cur = cur.batch_size(500)
            for doc in cur:
                ids.append(str(doc["_id"]))
                raws.append(bytes(doc[field])[2:])
                if len(ids) >= BATCH:
                    last = ids[-1]
                    flush(); seen += len(ids); ids, raws = [], []
                    batches += 1
                    if resumable:
                        last_flushed_id = last
                    if batches % 50 == 0:
                        rate = (seen - pre_seen) / max(time.time() - t0, 1)
                        print(f"[enn] {label}: {seen:,}/{total:,} "
                              f"({100*seen/max(total,1):.1f}%) {rate:.0f} docs/s "
                              f"ETA {(total-seen)/max(rate,1)/60:.1f} min", flush=True)
                    if ckpt and resumable and batches % 100 == 0:
                        _save_partial(ckpt, label, last_flushed_id, seen, heaps)
            if ids:
                flush(); seen += len(ids); ids, raws = [], []
            break
        except (pymongo.errors.AutoReconnect,
                pymongo.errors.ServerSelectionTimeoutError,
                pymongo.errors.NotPrimaryError,
                pymongo.errors.ExecutionTimeout,
                pymongo.errors.CursorNotFound) as e:
            stalls += 1
            if stalls > 40:
                raise RuntimeError(f"[enn] {label}: gave up after {stalls} reconnects") from e
            ids, raws = [], []          # drop the unflushed window
            wait = min(15 * stalls, 120)
            if not resumable:
                print(f"[enn] {label}: {type(e).__name__} at {seen:,}; this level is "
                      f"filtered so it cannot resume mid-scan — RESTARTING the level "
                      f"in {wait}s", flush=True)
                heaps = [[] for _ in range(nq)]
                seen, batches = 0, 0
                t0 = time.time()
            else:
                print(f"[enn] {label}: {type(e).__name__} at {seen:,}; resuming after "
                      f"{last_flushed_id} in {wait}s (stall {stalls})", flush=True)
            time.sleep(wait)

    out = {}
    for j in range(nq):
        ranked = sorted(heaps[j], key=lambda x: -x[0])
        out[j] = [i for _, i in ranked]
    print(f"[enn] {label}: scanned {seen:,} in {(time.time()-t0)/60:.1f} min", flush=True)
    return out, seen, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", default=config.COLL_NAME)
    ap.add_argument("--field", default=config.VECTOR_FIELD)
    ap.add_argument("--encoding", default="float", choices=["float", "int8", "packed_bit"])
    ap.add_argument("--metric", default=config.SIMILARITY,
                    choices=["cosine", "dotProduct", "euclidean"])
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--filters", default="Unfiltered",
                    help="comma-separated keys from config.FILTER_SWEEP (or Unfiltered)")
    ap.add_argument("--query-prefix", default=None)
    ap.add_argument("--out", default=None, help="artifact path; default is derived")
    ap.add_argument("--expect-docs", type=int, default=None)
    args = ap.parse_args()

    coll = core.get_collection(args.collection)
    if args.expect_docs is not None:
        n = coll.estimated_document_count()
        if n != args.expect_docs:
            raise SystemExit(f"[enn] REFUSING: {coll.full_name} has {n:,} docs, expected "
                             f"{args.expect_docs:,}. Exact ground truth over a partial "
                             f"corpus is not exact, and recall-vs-ENN cannot detect it.")

    q, qmeta = load_query_set(args.query_prefix)
    want = [f.strip() for f in args.filters.split(",") if f.strip()]

    result, scanned = {}, {}
    ckpt = config.ROOT / f".enn_{args.collection}_{args.field}_{args.encoding}.json"
    for name in want:
        clause = None if name == "Unfiltered" else config.FILTER_SWEEP.get(name)
        if name != "Unfiltered" and clause is None:
            raise SystemExit(f"[enn] unknown filter {name!r}; known: "
                             f"{sorted(config.FILTER_SWEEP)}")
        ranked, seen, total = build_one(coll, args.field, args.encoding, args.metric,
                                        q, args.k, clause, name, ckpt=ckpt)
        for j, ids in ranked.items():
            result[f"{name}.{j}"] = ids
        scanned[name] = {"scanned": seen, "matched": total}
        if ckpt.exists():
            ckpt.unlink()          # level done; a stale partial would resume the wrong one

    out = config.ROOT / (args.out or
        f"enn_{args.collection}_{args.field}_{args.encoding}_{args.metric}"
        f"_{config.QUERY_MODEL}_{config.DIMS}.json")

    # MERGE, never replace. The artifact path is keyed on (collection, field,
    # encoding, metric) and deliberately NOT on filter level, because levels are
    # built in separate invocations -- an unfiltered pass is ~60 min and each
    # filtered level is its own pass. Writing only this invocation's levels would
    # silently delete every previously built level in the same file, and the loss is
    # invisible downstream: load_batched_enn would simply decline the artifact and a
    # runner would fall back to the per-query `exact: true` path, turning a scored
    # cell into a 15-hour one. So load, check compatibility, and union.
    if out.exists():
        prior = json.loads(out.read_text())
        pm = prior.get("_meta", {})
        incompatible = {
            k: (pm.get(k), v) for k, v in {
                "collection": coll.full_name, "field": args.field,
                "encoding": args.encoding, "metric": args.metric,
                "k": args.k, "n_queries": int(q.shape[0]),
            }.items() if k in pm and pm[k] != v
        }
        if incompatible:
            raise SystemExit(
                f"[enn] REFUSING to merge into {out.name}: it was built with "
                f"{ {k: a for k, (a, b) in incompatible.items()} } but this run uses "
                f"{ {k: b for k, (a, b) in incompatible.items()} }. Union-ing these "
                f"would put two different ground truths in one file. Move the old "
                f"artifact aside or pass --out.")
        kept = {k: v for k, v in prior.items() if k != "_meta" and k not in result}
        result.update(kept)
        merged_levels = sorted({k.rsplit(".", 1)[0] for k in kept})
        scanned = {**(pm.get("filters") or {}), **scanned}
        print(f"[enn] merging into existing {out.name}: kept {len(kept)} lists from "
              f"levels {merged_levels}", flush=True)

    result["_meta"] = {
        "collection": coll.full_name, "field": args.field, "encoding": args.encoding,
        "metric": args.metric, "k": args.k, "pad": PAD,
        "n_queries": int(q.shape[0]),
        "query_prefix": args.query_prefix or core.QUERY_SET_PREFIX,
        "query_strata": {s: sum(1 for r in qmeta if r["stratum"] == s)
                         for s in {r["stratum"] for r in qmeta}},
        "source_ids": {r["qid"]: r.get("source_id") for r in qmeta},
        "filters": scanned,
        "model": config.QUERY_MODEL, "dims": config.DIMS,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "note": "Exact in the COLLECTION's STORED representation (this file: "
                f"{args.encoding}). Not the index's internal quantized space: Lucene's "
                "scalar and binary codecs keep per-segment parameters a client cannot "
                "reproduce, so scalar-space ENN is not buildable and was never "
                "intended. float32 is the correct reference for the scalar and binary "
                "arms -- binary rescores against full-fidelity vectors, and scalar's "
                "recall plateau IS its quantization loss, which is the finding rather "
                "than an artifact. int8 arms reference int8 space; do not put the two "
                "references on one recall axis. Stores k+pad so the scorer can drop a "
                "query's source_id from BOTH ANN and ENN sets and still have k.",
    }
    out.write_text(json.dumps(result))
    mb = out.stat().st_size / 1e6
    print(f"[enn] wrote {out.name} ({mb:.1f} MB, {len(result)-1} ranked lists)", flush=True)


if __name__ == "__main__":
    main()
