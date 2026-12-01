"""
Arm: dimensionality. Reproduces the published multidimensional figure.

One collection carries a vector field per dimensionality (2048/1024/512/256), one
index covers all four paths, and the sweep varies `path` — which is how upstream
did it (`run_amazon_ecommerce_voyage_multidim.py`). Unfiltered only, matching
upstream's `tests = ['no_filter']`.

Run 2 conventions: the REAL query set (bench/build_real_query_set.py) truncated
per dimension — the corpus was built by the same Matryoshka truncation, so query
and document spaces match by construction — and batched ENN artifacts from
bench/enn_build (one per {dim}_embedding field), not per-query exact:true.

  AVS_BENCH_URI="$AVS_V3_URI_UNQUANT" python -m bench.run_multidim --sku s80-highcpu
"""
import argparse

import numpy as np

import config
from bench import core

COLL = "all_dims_amazon_dataset"
# NO index named "all_dims_vector_index" exists (checked live 2026-10-03). The
# real indexes quantize at ingress, one per arm — querying a nonexistent name
# returned ZERO results silently, which surfaced as recall 0.00 in every cell.
INDEX_BY_QUANT = {"scalar": "all_dims_scalar", "binary": "all_dims_binary"}
DIMS = [2048, 1024, 512, 256]
# Run-2 grid: matches section 2 (k x mult, capped at config.NUMCANDIDATES_CAP = 10,000).
# This was upstream's grid ({10: ..1000, 100: ..2000}) through run 1 and the first run-2
# pass: the figure stopped at 2k and recall at 2048d/nc=1000 (94.6%) was still climbing,
# so the plateau -- the thing the figure exists to show -- was never reached.
GRID = {10: [20, 50, 100, 200, 400, 1000, 2000, 4000, 10000],
        100: [200, 500, 1000, 2000, 4000, 10000]}


def path_for(dim):
    return "embedding" if dim == 2048 else f"{dim}_embedding"


def queries_for(dim, base):
    """Truncate the 2048d real query set to `dim` and renormalize.

    Same transform that built the corpus fields, so query and document spaces
    stay aligned; renormalization restores the unit norm cosine assumes.
    """
    t = base[:, :dim]
    n = np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return (t / n).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sku", default="s80-highcpu")
    ap.add_argument("--quant", default="scalar", choices=["scalar", "binary"],
                    help="quantization the index is CURRENTLY built with. Upstream "
                         "varied this between runs; it is not inferable from the "
                         "index name, so it must be stated and recorded.")
    args = ap.parse_args()

    coll = core.get_collection(COLL)
    n = coll.estimated_document_count()
    floor = core.measure_floor()
    INDEX = INDEX_BY_QUANT[args.quant]
    print(f"[multidim] {coll.full_name}: {n:,} docs, index={INDEX}", flush=True)

    # The full 2048d real query set + its meta (qidx keys the ENN artifacts).
    embeddings_2048, rows_meta = core.load_query_set(stratum="real_queries")
    base = np.asarray(embeddings_2048, dtype=np.float32)

    rows = []
    for dim in DIMS:
        emb = queries_for(dim, base)
        enn, _meta = core.load_batched_enn(coll, field=path_for(dim), encoding="float",
                                           metric=config.SIMILARITY,
                                           filters=("Unfiltered",))
        if enn is None:
            raise SystemExit(
                f"[multidim] no batched ENN for {path_for(dim)} — build it: "
                f"python -m bench.enn_build --collection {COLL} "
                f"--field {path_for(dim)} --encoding float")
        exact_lists = core.enn_lists_for(enn, rows_meta, "Unfiltered")
        print(f"[multidim] d{dim} path={path_for(dim)} queries={len(emb)}x{dim}",
              flush=True)
        prov = core.provenance(INDEX, arm="E_dimensionality", sku=args.sku,
                               net_floor_ms=floor, coll=coll,
                               quant_key=args.quant, enn_source_index=INDEX)
        for k, ncs in GRID.items():
            core.warmup_until_stable(coll, INDEX, emb, k=k, candidates=max(ncs),
                                     path=path_for(dim))
            for nc in ncs:
                # untimed full pass at THIS cell's numCandidates (see core.warmup): without it the
                # first cell of each limit block times a cold first pass inside its p99.
                core.warmup(coll, INDEX, emb, None, k=k, candidates=nc, encoding="float",
                            n=len(emb), path=path_for(dim))
                cell = core.run_cell(coll, INDEX, emb, k, nc, 1, None,
                                     exact_lists, "float", path=path_for(dim))
                print(f"  d{dim} k={k} nc={nc}: recall {cell['Recall']:.1f}%  "
                      f"client {cell['Mean Latency (ms)']:.1f}ms", flush=True)
                rows.append({
                    "Test Case": (f"5.5M.{dim}.k{k}.candidates{nc}.no_filter."
                                  f"concurrency1.test_queries{len(emb)}"),
                    "Dimensions": dim, "Limit": k, "numCandidates": nc,
                    "Num Test Queries": len(emb), "Filter Type": "Unfiltered",
                    "query_stratum": "real_queries", "dims": dim, **cell, **prov,
                })
    core.write_results(rows,
                       f"multidim_{args.quant}_{args.sku}_{prov['run_date']}.csv")


if __name__ == "__main__":
    main()
