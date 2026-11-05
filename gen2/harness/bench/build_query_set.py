"""
Build the run-2 query set: the 50 published queries plus ~950 corpus document vectors.

Why not just embed 1,000 new query texts: the endpoint cannot serve the corpus model.
Verified across four independently-minted Atlas model API keys on 2026-09-30 —
`voyage-3.5` returns all-zero vectors, `voyage-3-large` zeros, `voyage-4-large` random
(L2 ~45, cos ~0 between two calls of identical text), all with HTTP 200. Only
`voyage-3.5-lite` and `voyage-code-4` are correct, and neither is the corpus model. So
new query *vectors* have to come from the corpus itself, which is guaranteed to be in
the right embedding space and needs no endpoint at all.

Why 1,000: p99 over the published 50 is arithmetically the maximum of 50, not a tail
statistic. 1,000 queries x ~10 passes gives ~10,000 samples with ~100 above the p99
threshold, touches ~20x more distinct documents (so WiredTiger caching stops flattering
latency, and storedSource-off especially), and tightens recall's standard error ~4.5x --
which is what stops the Performance-vs-Recall curve folding back on itself.

TWO STRATA, REPORTED SEPARATELY, NEVER POOLED. Corpus document vectors sit in denser
neighbourhoods than short search phrases, so their recall runs higher. A pooled mean
would be dominated by the 950 and would not be comparable to the published benchmark.

SELF-MATCH: a corpus-derived query retrieves its own document. Do NOT assume it lands at
rank 1 -- under binary quantization that is not guaranteed. The manifest records each
query's `source_id` so the scorer can retrieve k+1 and drop that _id from BOTH the ANN
and the ENN sets before truncating to k. Leaving it in hands every such query one
trivially-correct slot and biases recall upward by up to ~10 pp at k=10.

  AVS_BENCH_URI="$AVS_URI_BINSCALAR" python -u -m bench.build_query_set --n-corpus 950
"""
import argparse
import json
import time

import numpy as np

import config
from bench import core


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-corpus", type=int, default=950)
    ap.add_argument("--collection", default=config.COLL_NAME)
    ap.add_argument("--out-prefix", default=None)
    args = ap.parse_args()

    prefix = args.out_prefix or f"query_set_{config.QUERY_MODEL}_{config.DIMS}"
    npy = config.ROOT / f"{prefix}.npy"
    meta_path = config.ROOT / f"{prefix}.meta.json"

    # Stratum 1: the published 50, from the committed cache. core.query_embeddings()
    # falls back to the embedding endpoint if the CSV is missing, and that fallback is
    # unguarded -- it would hand us 50 zero vectors. Refuse rather than risk it.
    cache = config.ROOT / f"{config.DIMS}_query_embeddings_{config.QUERY_MODEL}.csv"
    if not cache.exists():
        raise SystemExit(f"[qset] REFUSING: {cache.name} is missing. core.query_embeddings() "
                         f"would re-embed the queries instead of using the published set. "
                         f"Restore the cache first.")
    published = np.asarray(core.query_embeddings(), dtype=np.float32)
    n = np.linalg.norm(published, axis=1)
    if float(n.min()) < 0.5:
        raise SystemExit(f"[qset] REFUSING: published cache has a near-zero vector "
                         f"(min L2 {n.min():.4f}) — that is the broken-endpoint signature.")
    print(f"[qset] published stratum: {published.shape[0]} queries, "
          f"L2 mean {n.mean():.6f}", flush=True)

    # Stratum 2: corpus document vectors. $sample is server-side, so no scan crosses the
    # wire beyond the sampled docs themselves.
    coll = core.get_collection(args.collection)
    total = coll.estimated_document_count()
    print(f"[qset] sampling {args.n_corpus} of {total:,} docs from {coll.full_name}",
          flush=True)
    t0 = time.time()
    docs = list(coll.aggregate([
        {"$sample": {"size": args.n_corpus}},
        {"$project": {config.VECTOR_FIELD: 1, config.TITLE_FIELD: 1}},
    ], allowDiskUse=True))
    print(f"[qset] sampled {len(docs)} in {time.time()-t0:.1f}s", flush=True)
    if len(docs) != args.n_corpus:
        print(f"[qset] WARNING: $sample returned {len(docs)}, asked for {args.n_corpus}. "
              f"Below ~5% of the collection $sample uses a pseudo-random cursor and can "
              f"under-deliver; the manifest records what was actually taken.", flush=True)

    rows, meta = [], []
    for i, e in enumerate(published):
        rows.append(e)
        meta.append({"qid": f"pub-{i}", "stratum": "published_50",
                     "text": config.SEARCHES[i], "source_id": None})
    bad = 0
    for j, d in enumerate(docs):
        raw = bytes(d[config.VECTOR_FIELD])
        if raw[0] != 0x27 or len(raw) != 2 + config.DIMS * 4:
            bad += 1
            continue
        v = np.frombuffer(raw[2:], dtype="<f4")
        rows.append(v.astype(np.float32))
        meta.append({"qid": f"corp-{j}", "stratum": "corpus_derived",
                     "text": d.get(config.TITLE_FIELD), "source_id": str(d["_id"])})
    if bad:
        print(f"[qset] skipped {bad} docs whose vector was not binData float32", flush=True)

    arr = np.vstack(rows).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1)
    np.save(npy, arr)
    meta_path.write_text(json.dumps({
        "_meta": {
            "model": config.QUERY_MODEL, "dims": config.DIMS,
            "n_total": int(arr.shape[0]),
            "n_published": int(published.shape[0]),
            "n_corpus_derived": int(arr.shape[0] - published.shape[0]),
            "source_collection": coll.full_name,
            "corpus_docs_at_build": total,
            "l2_mean": float(norms.mean()), "l2_min": float(norms.min()),
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "note": "Two strata. Report separately, never pooled. corpus_derived queries "
                    "carry source_id; exclude that _id from BOTH ANN and ENN result sets "
                    "before truncating to k.",
        },
        "queries": meta,
    }, indent=1))
    print(f"[qset] wrote {npy.name} {arr.shape} and {meta_path.name}", flush=True)
    print(f"[qset] L2: mean {norms.mean():.6f} min {norms.min():.6f} max {norms.max():.6f}",
          flush=True)


if __name__ == "__main__":
    main()
