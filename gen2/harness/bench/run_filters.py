"""
Run-2 filtered sweep: recall and latency as the filter excludes 50/80/90/99/99.9% of the corpus.

Replaces the run-1 runner, which used the 50 published queries, the old selectivity levels, and
per-query `exact: true` ground truth (~15 h). This one reads the batched ENN artifact, which is
already built for all five levels against the 950 real queries (float32, binscalar), so ground
truth costs nothing here.

Levels are fraction EXCLUDED (VDBBench "filtering ratio"); measured pass-through is stamped on
every row via config.RUN2_FILTER_MEASURED because a nominal selectivity was wrong once already
(published "~3%" measured 1.74%). limit 10 only (settled default); storedSource OFF.

  AVS_BENCH_URI="$AVS_V3_URI_BINSCALAR" AVS_RECALL_REPEATS=3 AVS_STORED_SOURCE=0 \
      python -m bench.run_filters --quant scalar --sku s80-highcpu
"""
import argparse

import config
from bench import core

K = 10
NCS = [20, 50, 100, 200, 400, 1000, 2000, 4000, 10000]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", choices=["scalar", "binary", "int8", "int8bq"], required=True,
                    help="scalar and binary share the float32 ENN artifact; int8 and int8bq "
                         "use the int8-space artifact on the derived collection (recall is "
                         "scored in int8 space -- do not share an axis with scalar/binary)")
    ap.add_argument("--sku", required=True)
    ap.add_argument("--levels", default=",".join(config.RUN2_FILTER_LEVELS))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    index = config.VECTOR_INDEXES[args.quant]
    encoding = config.QUERY_ENCODING.get(args.quant, "float")
    config.require_model_for(args.quant)
    coll = core.get_collection(config.collection_for(args.quant))
    emb, rows_meta = core.load_query_set(stratum="real_queries")
    levels = [l for l in args.levels.split(",") if l]
    enn, enn_meta = core.load_batched_enn(coll, field=config.VECTOR_FIELD, encoding=encoding,
                                          metric=config.SIMILARITY, filters=tuple(levels))
    if enn is None:
        raise SystemExit(f"[filters] no ENN artifact covering {levels}")
    enn_name = core.batched_enn_path(coll.name, config.VECTOR_FIELD, encoding,
                                     config.SIMILARITY).name
    floor = core.measure_floor()
    prov = core.provenance(index, arm="A_filters", sku=args.sku, net_floor_ms=floor, coll=coll,
                           quant_key=args.quant, enn_source_index=index)
    print(f"[filters] {coll.full_name} index={index} levels={levels} queries={len(emb)} "
          f"storedSource={config.RETURN_STORED_SOURCE} floor={floor}ms", flush=True)

    out = []
    for level in levels:
        clause = config.FILTER_SWEEP[level]
        meas = config.RUN2_FILTER_MEASURED[level]
        exact_lists = core.enn_lists_for(enn, rows_meta, level)
        warm = core.warmup_until_stable(coll, index, emb, clause, encoding=encoding)
        core.warmup(coll, index, emb, clause, k=K, candidates=max(NCS), encoding=encoding)
        print(f"[filters] {level}: {meas['excluded_pct']:.3f}% excluded "
              f"({meas['matched']:,} docs pass)", flush=True)
        for nc in NCS:
            cell = core.run_cell(coll, index, emb, K, nc, 1, clause, exact_lists, encoding)
            print(f"  [{level}] nc={nc}: recall {cell['Recall']:.1f}%  "
                  f"mean {cell['Mean Latency (ms)']:.1f} ms  p99 {cell['p99 Latency']:.1f} ms",
                  flush=True)
            out.append({
                "Test Case": f"15.3M.{config.DIMS}.k{K}.candidates{nc}.{level}.concurrency1."
                             f"test_queries{len(emb)}",
                "Dimensions": config.DIMS, "Limit": K, "numCandidates": nc,
                "Num Test Queries": len(emb), "Filter Type": level,
                "slice_docs": meas["matched"], "warmup_passes": warm,
                "query_stratum": "real_queries", "query_source": "queryset",
                "enn_artifact": enn_name, "enn_encoding": encoding, "self_match_excluded": 0,
                **cell, **prov,
            })
    ss = "on" if config.RETURN_STORED_SOURCE else "off"
    core.write_results(out, f"filters_{args.quant}_real_queries_{args.sku}_ss{ss}_"
                            f"{prov['run_date']}{('_' + args.tag) if args.tag else ''}.csv")


if __name__ == "__main__":
    main()
