"""
Exact search, scoped to where it fits — and one datapoint showing where it does not.

Decision 2026-09-17: keep the 15.3M "don't do this at scale" number, then
show the "here's where it fits" case using a high-cardinality filter to reach a
tenant-sized slice, and demonstrate it works via BOTH a flat index and `exact: true`
on an HNSW index.

Three mechanisms, all returning exact results, compared on cost rather than recall
(which is 1.0 for all of them by construction):

  flat + exact      indexingMethod:"flat", no graph built — exact by construction
  hnsw + exact      `exact: true` on an HNSW index — ENN scan, ignores the graph
  hnsw + ANN        ordinary approximate search — the control everything is measured against

Scoped by filtering the real 15.3M collection rather than carving tenant copies, so
the comparison runs against the same data and hardware the rest of the suite uses.

  AVS_BENCH_URI="$AVS_URI_UNQUANT" python -m bench.run_exact --sku s80-inregion
"""
import argparse
import time

import numpy as np

import config
from bench import core

# highCardinalityCategoryInt has 10K distinct values over 15.3M docs, so each value
# is ~1,531 docs. These thresholds bracket the flat/exact fit range.
SLICES = [("tenant_1.5k", {"highCardinalityCategoryInt": {"$lte": 1}}),
          ("tenant_8k", {"highCardinalityCategoryInt": {"$lte": 5}}),
          ("full_15.3M", None)]
K = 10


def slice_size(coll, index, emb, clause):
    """Count matches through the search index — a collection scan on an unindexed
    field times out, and the search index already has the filter declared.

    Unfiltered means the whole corpus, so return that rather than running the
    probe: the probe caps at its own limit and reported "10,000 docs matched"
    for a 15.3M-document scan, which reads as a slice size and is not one.
    """
    if clause is None:
        return coll.estimated_document_count()
    pipeline = [core.vector_search_stage(index, emb, 10000, filter_clause=clause,
                                         exact=True),
                {"$count": "n"}]
    try:
        out = list(coll.aggregate(pipeline))
        return out[0]["n"] if out else 0
    except Exception as e:
        return f"uncounted ({type(e).__name__})"


def timed(coll, pipeline, k, reps=3):
    """Median of `reps` timed runs; exact search is slow enough that one sample is
    noisy and cheap enough that three is affordable."""
    ts = []
    for _ in range(reps):
        t0 = time.time()
        list(coll.aggregate(pipeline))
        ts.append((time.time() - t0) * 1000)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sku", default="s80-inregion")
    ap.add_argument("--index", default="unquantized",
                    help="flat index name on this cluster")
    ap.add_argument("--flat-uri-var", default="AVS_V3_URI_UNQUANT",
                    help="cluster holding the flat index; the flat index lives on "
                         "the unquant cluster, NOT on binscalar — pointing flat_coll at "
                         "the wrong cluster silently returns zero results")
    ap.add_argument("--hnsw-uri-var", default="AVS_V3_URI_BINSCALAR")
    ap.add_argument("--hnsw-index", default="scalar-quantized")
    args = ap.parse_args()

    import os
    import pymongo  # noqa: F401 -- used by flat_coll and hnsw_coll wiring

    import os as _os
    flat_coll = pymongo.MongoClient(
        _os.environ[args.flat_uri_var], readPreference="nearest"
    )[config.DB_NAME][config.COLL_NAME]
    # Real query set only (decision 2026-10-02: no other query corpora). A 50-query
    # subset: the 15.3M exact scans cost ~650ms each, so the full 950 would make
    # this arm hours for no added information -- latency here is mechanism cost,
    # not a recall measurement.
    ALL_REAL, _meta = core.load_query_set(stratum="real_queries")
    emb = ALL_REAL[:50]
    print(f"[exact] using {len(emb)} of the {len(ALL_REAL)} real queries")
    floor = core.measure_floor()
    hnsw_coll = pymongo.MongoClient(
        os.environ[args.hnsw_uri_var], readPreference="nearest"
    )[config.DB_NAME][config.COLL_NAME]

    rows = []
    for label, clause in SLICES:
        n = slice_size(flat_coll, args.index, emb[0], clause)
        print(f"\n[exact] {label}: {n if isinstance(n,str) else f'{n:,}'} docs matched",
              flush=True)

        # Warm each index against this filter before timing.
        core.warmup_until_stable(flat_coll, args.index, emb[:10], clause,
                                 k=K, candidates=1000)
        core.warmup_until_stable(hnsw_coll, args.hnsw_index, emb[:10], clause,
                                 k=K, candidates=1000)

        for mech, coll, index, exact, nc in (
                ("flat + exact", flat_coll, args.index, True, None),
                ("hnsw + exact", hnsw_coll, args.hnsw_index, True, None),
                ("hnsw + ANN", hnsw_coll, args.hnsw_index, False, 100)):
            lat, hits = [], None
            for e in emb:
                pipeline = [core.vector_search_stage(index, e, K, nc,
                                                     filter_clause=clause,
                                                     exact=exact),
                            {"$project": {config.VECTOR_FIELD: 0}}]
                t0 = time.time()
                got = core.run_titles_query(coll, pipeline, K)
                lat.append((time.time() - t0) * 1000)
                hits = hits if hits is not None else len(got)
            mean, p99 = float(np.mean(lat)), float(np.percentile(lat, 99))
            print(f"  {mech:<14} mean {mean:8.1f} ms   p99 {p99:8.1f} ms   "
                  f"returned {hits}", flush=True)
            rows.append({
                "Test Case": f"exact.{label}.{mech.replace(' ','')}.k{K}",
                "Dimensions": config.DIMS, "Limit": K,
                "numCandidates": nc, "Concurrent Requests": 1,
                "Num Test Queries": len(emb), "Filter Type": label,
                "Recall": None, "Mean Latency (ms)": mean, "p99 Latency": p99,
                "QPS": len(emb) / (sum(lat) / 1000.0),
                "slice_docs": n if not isinstance(n, str) else None,
                "mechanism": mech,
                **core.provenance(index, arm="F_exact", sku=args.sku,
                                  net_floor_ms=floor, coll=coll,
                                  quant_key="exact", enn_source_index=index),
            })
    core.write_results(rows, f"exact_{args.sku}_{rows[0]['run_date']}.csv")


if __name__ == "__main__":
    main()
