"""
Build the two vector indexes over the 5.5M Matryoshka multidim corpus.

Separate from `bench/rebuild_indexes.py` because that tool's `definition()` builds a
SINGLE vector field per index, and this collection carries four -- `embedding` (2048d),
`1024_embedding`, `512_embedding`, `256_embedding`. One index covers all four paths, which
is how run 1's `all_dims_vector_index` worked and why `run_multidim` takes a `--path`.

TWO indexes, not one: the dimensionality chart distinguishes dimensionality by colour and
quantization by marker shape (triangle = BQ, square = SQ), so both quantizations have to
exist over the same four paths.

Run 1's equivalent index was created out-of-band and never committed, which is why the
overnight chain derived the corpus and then had nothing to index it with.

  AVS_BENCH_URI="$AVS_URI_UNQUANT" python -u -m bench.build_multidim_indexes --apply
"""
import argparse
import time

import config
from bench import core

COLL = "all_dims_amazon_dataset"
DIMS = [2048, 1024, 512, 256]
INDEXES = {"all_dims_scalar": "scalar", "all_dims_binary": "binary"}
FILTERS = ["lowCardinalityCategoryInt", "highCardinalityCategoryInt", "category", "price"]
STORED = ["_id", "id", "title", "category", "price", "average_rating",
          "lowCardinalityCategoryInt", "highCardinalityCategoryInt"]


def path_for(dim):
    """Matches bench/derive_multidim.py exactly: 2048d is the bare field name."""
    return "embedding" if dim == 2048 else f"{dim}_embedding"


def definition(quantization):
    fields = [{"type": "vector", "path": path_for(d), "numDimensions": d,
               "similarity": config.SIMILARITY, "quantization": quantization}
              for d in DIMS]
    fields += [{"type": "filter", "path": p} for p in FILTERS]
    return {"fields": fields, "storedSource": {"include": STORED}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="omit for a dry run")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()

    coll = core.get_collection(COLL)
    n = coll.estimated_document_count()
    print(f"[multidim-idx] {coll.full_name}: {n:,} docs")
    if n == 0:
        raise SystemExit("[multidim-idx] collection is empty — run bench.derive_multidim first")

    # Confirm every path actually exists before issuing a build that would fail late.
    probe = coll.find_one({}, {p: 1 for p in (path_for(d) for d in DIMS)})
    missing = [path_for(d) for d in DIMS if path_for(d) not in (probe or {})]
    if missing:
        raise SystemExit(f"[multidim-idx] corpus is missing vector fields {missing}; "
                         f"derive_multidim did not finish")

    live = {i["name"]: i for i in coll.list_search_indexes()}
    for name, quant in INDEXES.items():
        cur = live.get(name)
        if args.status:
            print(f"   {name:18s} {cur.get('status') if cur else 'MISSING':10s} "
                  f"queryable={cur.get('queryable') if cur else '-'}")
            continue
        if cur:
            print(f"   {name}: exists (status={cur.get('status')}) — leaving alone")
            continue
        d = definition(quant)
        print(f"   {name}: MISSING — {len(DIMS)} vector paths, quantization={quant}, "
              f"{len(FILTERS)} filters")
        if args.apply:
            coll.create_search_index({"name": name, "type": "vectorSearch", "definition": d})
            print(f"   {name}: create issued at {time.strftime('%H:%M:%S')}")
        else:
            print(f"   {name}: dry run, not created (pass --apply)")


if __name__ == "__main__":
    main()
