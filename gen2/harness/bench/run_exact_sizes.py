"""Exact search vs corpus size, on PHYSICAL collections (see build_exact_sizes.py).

Three mechanisms, all exact except the control:
  flat + exact     unquantized flat index, no graph
  hnsw + exact     `exact: true` on the scalar-quantized HNSW index (ignores the graph)
  hnsw + ANN       ordinary approximate search at numCandidates=100 (the control)

100 real queries, spread across the query set's categories (every 9th), one timed call per query.
p99 of 100 samples is the 99th of 100 -- stated on the chart, not dressed up as a tail percentile.

  AVS_BENCH_URI="$AVS_V3_URI_UNQUANT" python -m bench.run_exact_sizes --sku s80-highcpu
"""
import argparse
import os
import time

import numpy as np
import pymongo

import config
from bench import core
from bench.build_exact_sizes import SIZES, name_for

K = 10
NQ = 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sku", required=True)
    ap.add_argument("--uri-var", default="AVS_V3_URI_UNQUANT")
    ap.add_argument("--sizes", default=",".join(str(s) for s in SIZES))
    ap.add_argument("--full", action="store_true",
                    help="measure the full 15.3M corpus instead of the size collections: 50 queries, "
                         "3-query warm, flat on --uri-var (unquant) and HNSW on --hnsw-uri-var (binscalar)")
    ap.add_argument("--full-warm", action="store_true",
                    help="with --full: untimed pass over ALL 50 queries before timing (hours at 15.3M, "
                         "but every timed query has then been seen once, matching the smaller sizes)")
    ap.add_argument("--mechanisms", default="hnsw + ANN,hnsw + exact,flat + exact")
    ap.add_argument("--hnsw-uri-var", default="AVS_V3_URI_BINSCALAR")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    want = {m.strip() for m in args.mechanisms.split(",")}
    db = pymongo.MongoClient(os.environ[args.uri_var], readPreference="nearest")[config.DB_NAME]
    allq, _ = core.load_query_set(stratum="real_queries")
    emb = allq[::9][:NQ]
    floor = core.measure_floor()
    rows = []
    FULL = "amazon_ecommerce_voyage_latest_2048_binData"
    hdb = pymongo.MongoClient(os.environ[args.hnsw_uri_var], readPreference="nearest")[config.DB_NAME]
    sizes = [15_313_970] if args.full else [int(x) for x in args.sizes.split(",")]
    if args.full:
        emb = emb[:50]
    for n in sizes:
        for mech, index, exact, nc in (("hnsw + ANN", "scalar-quantized", False, 100),
                                       ("hnsw + exact", "scalar-quantized", True, None),
                                       ("flat + exact", "unquantized", True, None)):
            if mech not in want:
                continue
            base = (hdb if index == "scalar-quantized" else db) if args.full else db
            coll = base[FULL if args.full else name_for(n)]
            have = coll.estimated_document_count()
            if have != n:
                raise SystemExit(f"{coll.name} has {have:,} docs, expected {n:,}")
            # Full untimed pass over the SAME 100 queries before timing. Warming on 5 queries left the
            # first-timed mechanism at each size (ANN) paying cold-segment cost: ANN read 14.8 ms at 10k
            # docs but 16.4 ms at 1M, which is not physical. Measured 2026-10-05.
            for e in (emb[:3] if (args.full and not args.full_warm) else emb):   # 3 queries at 15.3M: a full exact pass is hours
                core.run_titles_query(coll, [core.vector_search_stage(index, e, K, nc, exact=exact)], K)
            # ...and on every replica-set member directly (see core.member_collections). Skipped at 15.3M exact: a
            # 2-minute query x 3 members x 50 queries is hours, and that cell is a disk-bound scan anyway.
            if not (args.full and exact):
                wu = os.environ[args.hnsw_uri_var if (args.full and index == "scalar-quantized") else args.uri_var]
                core.warm_members(coll, [[core.vector_search_stage(index, e, K, nc, exact=exact)] for e in emb], K, uri=wu)
            lat, got = [], 0
            for e in emb:
                pipe = [core.vector_search_stage(index, e, K, nc, exact=exact),
                        {"$project": {config.VECTOR_FIELD: 0}}]
                t0 = time.time()
                got = len(core.run_titles_query(coll, pipe, K))
                lat.append((time.time() - t0) * 1000)
            print(f"[exact-sizes] n={n:>9,} {mech:<13} mean {np.mean(lat):9.1f} ms  "
                  f"p95 {np.percentile(lat,95):9.1f}  p99 {np.percentile(lat,99):9.1f}  "
                  f"returned {got}", flush=True)
            if got != K:
                raise SystemExit(f"{coll.name} {mech} returned {got} results, not {K}: wrong index or empty")
            rows.append({
                "Test Case": f"exact_sizes.n{n}.{mech.replace(' ', '')}.k{K}",
                "Dimensions": config.DIMS, "Limit": K, "numCandidates": nc,
                "Concurrent Requests": 1, "Num Test Queries": len(emb), "Filter Type": f"n{n}",
                "Mean Latency (ms)": float(np.mean(lat)), "p95 Latency": float(np.percentile(lat, 95)),
                "p99 Latency": float(np.percentile(lat, 99)),
                "QPS": None, "slice_docs": n, "mechanism": mech,
                "query_stratum": "real_queries",
                **core.provenance(index, arm="F_exact_sizes", sku=args.sku, net_floor_ms=floor,
                                  coll=coll, quant_key="exact", enn_source_index=index),
            })
    core.write_results(rows, f"exact_{'full' if args.full else 'sizes'}_{args.sku}_{rows[0]['run_date']}"
                            f"{('_' + args.tag) if args.tag else ''}.csv")


if __name__ == "__main__":
    main()
