"""
Arm A — optimized-stack sweep.

Run 2 (default):
  python -m bench.run_sweep --quant scalar --sku s80-highcpu --grid run2
  python -m bench.run_sweep --quant scalar --sku s80-highcpu --grid run2 \
      --stratum published_50            # continuity table, reported separately

Run 1 reproduction (unchanged behaviour, 50 published queries, per-query exact:true):
  AVS_SCALE=full python -m bench.run_sweep --quant scalar --sku s50-storage \
      --grid published --query-source legacy50

Set AVS_STORED_SOURCE=0 / AVS_CONCURRENT=0 to ablate a knob. Run 2 pins
returnStoredSource OFF by default; section 5 carries the on/off comparison.
"""
import argparse
import json as _json

import config
from bench import core


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", choices=list(config.VECTOR_INDEXES), required=True)
    ap.add_argument("--sku", required=True, help="s80-highcpu | s50-storage (provenance label)")
    ap.add_argument("--grid", choices=sorted(config.GRIDS), default=None,
                    help="run2 = section-2 grid (limits 10/100, serial only). "
                         "Defaults to the AVS_SCALE-derived run-1 grid.")
    ap.add_argument("--query-source", choices=["queryset", "legacy50"], default="queryset",
                    help="queryset = the 1,000-query run-2 set scored against the batched "
                         "ENN artifact. legacy50 = run-1's published 50 with per-query "
                         "exact:true ground truth.")
    ap.add_argument("--stratum", choices=["real_queries", "corpus_derived",
                                          "published_50", "all"],
                    default="real_queries",
                    help="Which stratum to measure. Never pooled: corpus document "
                         "vectors sit in denser neighbourhoods than short search "
                         "phrases, so a pooled mean is dominated by the 950 and is not "
                         "comparable to the published benchmark. Charts use "
                         "corpus_derived; published_50 is the continuity table.")
    ap.add_argument("--no-warm-cell", action="store_true",
                    help="skip the untimed full pass before each cell (run-1 behaviour; leaves the first "
                         "cell of each limit block cold)")
    ap.add_argument("--tag", default="",
                    help="suffix for the output filename (e.g. leg1). Required to run the "
                         "same arm+storedSource twice on one day without overwriting.")
    ap.add_argument("--ram-resident", default=None,
                    help="'true'/'false' — stamp whether the index fits in search-node "
                         "RAM. float32 at 15.3M/2048d is ~140-150GiB against 128GiB, "
                         "so its latency is not a fair point against quantized arms.")
    ap.add_argument("--enn-only", action="store_true",
                    help="build ENN ground truth then exit (legacy50 path only)")
    args = ap.parse_args()

    index = config.VECTOR_INDEXES[args.quant]
    encoding = config.QUERY_ENCODING.get(args.quant, "float")
    # v4 arms live on their own collections and their own embedding model; both are
    # enforced rather than defaulted, because a mismatch produces plausible-looking
    # recall that is silently meaningless.
    config.require_model_for(args.quant)
    coll = core.get_collection(config.collection_for(args.quant))
    grid = config.GRIDS[args.grid] if args.grid else config.GRID

    # ── Queries and ground truth ────────────────────────────────────────────────
    # The two paths differ in ground truth, not just in query count, so they are
    # kept distinct rather than unified behind a flag that quietly changes what
    # "recall" means in the output.
    if args.query_source == "legacy50":
        embeddings = core.query_embeddings()
        rows_meta = [{"qid": f"pub-{i}", "stratum": "published_50",
                      "source_id": None, "qidx": i} for i in range(len(embeddings))]
        enn = core.build_or_load_enn(coll, index, embeddings,
                                     {"Unfiltered": None,
                                      "filtered": config.FILTER_CLAUSE},
                                     encoding=encoding)
        enn_artifact = config.enn_cache_path(coll.name, index).name
        if args.enn_only:
            print("[sweep] ENN ground truth complete; exiting (--enn-only)")
            return
    else:
        if args.enn_only:
            raise SystemExit(
                "[sweep] --enn-only applies to --query-source legacy50. The batched "
                "artifact is built by `python -m bench.enn_build`, which scans the "
                "corpus once for all queries instead of once per query.")
        embeddings, rows_meta = core.load_query_set(stratum=args.stratum)
        enn_keys = sorted({t for t in grid["tests"]})
        needed = ["Unfiltered"] + (["filtered"] if any("filtered" in t for t in enn_keys) else [])
        enn, enn_meta = core.load_batched_enn(
            coll, field=config.VECTOR_FIELD, encoding=encoding,
            metric=config.SIMILARITY, filters=tuple(needed))
        if enn is None:
            raise SystemExit(
                f"[sweep] no batched ENN artifact covering {needed} for "
                f"{coll.name}/{config.VECTOR_FIELD} encoding={encoding} "
                f"metric={config.SIMILARITY}. Build it first:\n"
                f"  python -m bench.enn_build --encoding {encoding} "
                f"--filters {','.join(needed)}")
        enn_artifact = core.batched_enn_path(
            coll.name, config.VECTOR_FIELD, encoding, config.SIMILARITY).name
        # The artifact is scored in the collection's STORED representation. For an
        # int8 arm that is int8 space, so its recall is not directly comparable to a
        # float32-referenced arm; stamp the reference so a chart cannot silently put
        # two different references on one axis.
        print(f"[sweep] ENN reference: encoding={encoding} "
              f"n_queries={enn_meta.get('n_queries')} k={enn_meta.get('k')}")

    source_ids = [r.get("source_id") for r in rows_meta]
    n_self = sum(1 for s in source_ids if s)

    floor = core.measure_floor()
    prov = core.provenance(index, arm="A_optimized_stack", sku=args.sku,
                           net_floor_ms=floor, coll=coll, quant_key=args.quant,
                           enn_source_index=index, ram_resident=args.ram_resident)
    print(f"[sweep] {coll.full_name} index={index} grid={args.grid or config.SCALE} "
          f"storedSource={config.RETURN_STORED_SOURCE} "
          f"concurrent={config.CONCURRENT_SEGMENT_QUERY} encoding={encoding} "
          f"server={prov['server_version']} floor={floor}ms")
    print(f"[sweep] queries={len(embeddings)} stratum={args.stratum} "
          f"self-match exclusions={n_self} enn={enn_artifact}")

    sample_stage = core.vector_search_stage(index, embeddings[0], 10, 1000,
                                            encoding=encoding)
    redacted = dict(sample_stage["$vectorSearch"])
    redacted["queryVector"] = f"<{type(redacted['queryVector']).__name__}>"
    print(f"[sweep] emitted stage: {_json.dumps(redacted, default=str)}")

    rows = []
    for test in grid["tests"]:
        concurrency = int(test.split("_")[1]) if "concurrency" in test else 1
        if "filtered" in test:
            filter_type, clause, enn_key = "compound", config.FILTER_CLAUSE, "filtered"
        else:
            filter_type, clause, enn_key = "Unfiltered", None, "Unfiltered"
        exact_lists = core.enn_lists_for(enn, rows_meta, enn_key)

        # Warm until server-side p50 stops moving. A fixed-count warmup is not
        # enough against ~21 Lucene segments: a freshly-READY index read server p50
        # 74 ms with a min of 3.7 ms, i.e. p50 was measuring cold-segment incidence.
        warm_passes = core.warmup_until_stable(coll, index, embeddings, clause,
                                               encoding=encoding)

        for k in grid["k_values"]:
            # One full warm pass at THIS k: the first cell of a new limit reads
            # elevated in every arm (k=100/nc=200 read 13-30ms vs ~10ms at the
            # next nc) -- the limit-100 path has its own cold cost that warming
            # at k=10 does not cover.
            core.warmup(coll, index, embeddings, clause, k=k,
                        candidates=grid["mult"][-1] * k, encoding=encoding)
            for mult in grid["mult"]:
                candidates = k * mult
                if candidates > config.NUMCANDIDATES_CAP:
                    continue
                print(f"[sweep] {test} k={k} nc={candidates}")
                if not args.no_warm_cell:
                    core.warmup(coll, index, embeddings, clause, k=k, candidates=candidates,
                                encoding=encoding, n=len(embeddings))
                cell = core.run_cell(coll, index, embeddings, k, candidates,
                                     concurrency, clause, exact_lists, encoding,
                                     source_ids=source_ids)
                cell["warmup_passes"] = warm_passes
                n = len(embeddings)
                scale_label = "15.3M" if config.SCALE == "full" else "1M"
                rows.append({
                    "Test Case": (f"{scale_label}.{config.DIMS}.k{k}.candidates{candidates}."
                                  f"{test}.concurrency{cell['Concurrent Requests']}."
                                  f"test_queries{n}"),
                    "Dimensions": config.DIMS,
                    "Limit": k,
                    "numCandidates": candidates,
                    "Num Test Queries": n,
                    "Filter Type": filter_type,
                    "query_stratum": args.stratum,
                    "query_source": args.query_source,
                    "enn_artifact": enn_artifact,
                    "enn_encoding": encoding,
                    "self_match_excluded": n_self,
                    **cell,
                    **prov,
                })

    tag = f"{args.stratum}_" if args.query_source == "queryset" else ""
    # stored_source MUST be in the filename: the section-A pilot compares on vs off
    # legs of the same arm on the same date, and without it the second leg silently
    # overwrites the first (measured 2026-10-02: the on-leg clobbered the off-leg CSV).
    ss = "on" if config.RETURN_STORED_SOURCE else "off"
    core.write_results(
        rows,
        f"{config.SCALE}_armA_{args.quant}_{tag}{args.sku}_ss{ss}_{prov['run_date']}{('_' + args.tag) if args.tag else ''}.csv")


if __name__ == "__main__":
    main()
