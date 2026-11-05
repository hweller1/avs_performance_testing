"""Exact-search throughput (QPS) vs collection size, on the PHYSICAL size collections.

Same ladder as every other QPS chart: peak QPS across concurrency {1,10,25,50,100}, one client process.
Three mechanisms: hnsw + ANN (nc=100), hnsw + exact:true, flat + exact. Sizes 1k..1M only: at 15.3M a single
exact query takes 60-130 s, so a 30-60 s window completes ~0 queries and measures nothing -- stated on the chart.

Windows are 30 s for small collections and 60 s from 300k up (a 1M exact query is ~0.3-0.4 s; 30 s at
concurrency 1 would complete <100 queries). The completion gate is therefore lower than run_throughput's.

  AVS_BENCH_URI is unused; the cluster comes from --uri-var.
  python -m bench.run_exact_throughput --sku s80-highcpu
"""
import argparse
import os

import numpy as np
import pymongo

import config
from bench import core
from bench.build_exact_sizes import SIZES, name_for
from bench.run_throughput import sustained

K = 10
LEVELS = [1, 10, 25, 50, 100]
MIN_DONE = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sku", required=True)
    ap.add_argument("--uri-var", default="AVS_V3_URI_UNQUANT")
    ap.add_argument("--sizes", default=",".join(str(s) for s in SIZES))
    ap.add_argument("--tag", default="")
    ap.add_argument("--full", action="store_true",
                    help="15.3M corpus: flat on --uri-var (unquant), HNSW on --hnsw-uri-var (binscalar). Exact queries "
                         "take 1-2 min, so windows are --full-seconds long and the exact mechanisms run rungs {1,10} only "
                         "(a 100-deep queue of minute-long scans is not a throughput measurement). QPS here is approximate.")
    ap.add_argument("--full-seconds", type=int, default=1200)
    ap.add_argument("--hnsw-uri-var", default="AVS_V3_URI_BINSCALAR")
    ap.add_argument("--mechanisms", default="hnsw + ANN,hnsw + exact,flat + exact")
    args = ap.parse_args()
    want = {m.strip() for m in args.mechanisms.split(",")}
    db = pymongo.MongoClient(os.environ[args.uri_var], readPreference="nearest")[config.DB_NAME]
    allq, _ = core.load_query_set(stratum="real_queries")
    emb = allq[::9][:100]
    floor = core.measure_floor()
    FULL = "amazon_ecommerce_voyage_latest_2048_binData"
    hdb = pymongo.MongoClient(os.environ[args.hnsw_uri_var], readPreference="nearest")[config.DB_NAME]
    sizes = [15_313_970] if args.full else [int(x) for x in args.sizes.split(",")]
    rows = []
    for n in sizes:
        secs = args.full_seconds if args.full else (60 if n >= 300_000 else 30)
        for mech, index, exact, nc in (("hnsw + ANN", "scalar-quantized", False, 100),
                                       ("hnsw + exact", "scalar-quantized", True, None),
                                       ("flat + exact", "unquantized", True, None)):
            if mech not in want:
                continue
            base = (hdb if index == "scalar-quantized" else db) if args.full else db
            coll = base[FULL if args.full else name_for(n)]
            if coll.estimated_document_count() != n:
                raise SystemExit(f"{coll.name} does not hold {n:,} docs")
            slow = args.full and exact
            for e in (emb[:3] if slow else emb):      # a full exact pass at 15.3M is hours; ANN gets the full pass
                core.run_titles_query(coll, [core.vector_search_stage(index, e, K, nc, exact=exact)], K)
            for conc in ([1, 10] if slow else LEVELS):
                w = secs if slow else (60 if args.full else secs)
                qps, lats, failed = sustained(coll, index, emb, K, nc, conc, w, exact=exact)
                if failed:
                    raise SystemExit(f"{coll.name} {mech} conc={conc}: {failed} failed queries")
                if len(lats) < (3 if slow else MIN_DONE):
                    raise SystemExit(f"{coll.name} {mech} conc={conc}: only {len(lats)} completions in {w}s")
                print(f"[exact-qps] n={n:>9,} {mech:<13} conc={conc:>3} -> {qps:8.1f} QPS  "
                      f"p99 {np.percentile(lats, 99) * 1000:8.1f} ms  done={len(lats)}", flush=True)
                rows.append({
                    "Test Case": f"exact_qps.n{n}.{mech.replace(' ', '')}.conc{conc}",
                    "Dimensions": config.DIMS, "Limit": K, "numCandidates": nc, "Concurrent Requests": conc,
                    "Num Test Queries": len(lats), "Filter Type": f"n{n}", "QPS": qps,
                    "Mean Latency (ms)": float(np.mean(lats)) * 1000,
                    "p95 Latency": float(np.percentile(lats, 95)) * 1000,
                    "p99 Latency": float(np.percentile(lats, 99)) * 1000,
                    "slice_docs": n, "mechanism": mech, "n_failed_queries": failed,
                    "query_stratum": "real_queries",
                    **core.provenance(index, arm="F_exact_qps", sku=args.sku, net_floor_ms=floor, coll=coll,
                                      quant_key="exact", enn_source_index=index),
                })
    _write(rows, args)


def _write(rows, args):
    core.write_results(rows, f"exact_qps_{args.sku}_{rows[0]['run_date']}{('_' + args.tag) if args.tag else ''}.csv")


if __name__ == "__main__":
    main()
