"""
Rebuild live search indexes to the decided methodology. Three corrections, all
found by auditing the LIVE definitions on 2026-09-16 rather than trusting config:

  D  similarity split  - scalar/binary/flat were dotProduct while the int8 rungs
                         were cosine, splitting the Factor 1 ladder down the middle
                         of its own headline comparison. the decision is cosine
                         everywhere (Voyage vectors measure L2 ~45, not unit-norm).
                         int1 is the one exception and it is FORCED, not chosen:
                         packed-bit vectors require euclidean (error 65160).
  C  filter fields     - no v3 index declared `category` or `price`, so Factor 3's
                         continuity-with-published cell could not execute on v3 at
                         all. Free to add while rebuilding for D.
  A  storedSource      - the v4 indexes omitted `_id` while RECALL_FIELD is `_id`.
                         Failure mode is silent: run_titles_query str()s a missing
                         _id to "None", collapsing every result set to one element
                         and surfacing as recall ~0-2% that reads like "int1 is bad".

Usage:
  python -m bench.rebuild_indexes --plan          # print, change nothing
  python -m bench.rebuild_indexes --apply --cluster BINSCALAR
  python -m bench.rebuild_indexes --status
"""
import argparse
import os
import time

import pymongo

import config

# Union of what recall scoring needs (_id), what the semantic sanity check needs
# (title), and what the filter sweep reads back.
STORED = ["_id", "id", "title", "category", "price", "average_rating",
          "lowCardinalityCategoryInt", "highCardinalityCategoryInt"]

FILTERS = ["lowCardinalityCategoryInt", "highCardinalityCategoryInt",
           "category", "price"]

V3_COLL = "amazon_ecommerce_voyage_latest_2048_binData"
INT8_COLL = "amazon_voyage3_int8_derived"   # see bench/derive_int8.py

# cluster -> list of (collection, index, quantization, method, similarity)
PLAN = {
    "BINSCALAR": [(V3_COLL, "scalar-quantized", "scalar", "hnsw", "cosine"),
                  (V3_COLL, "binary-quantized", "binary", "hnsw", "cosine")],
    # The int8 ARMS measure int8 *ingress*, so they index the quantized corpus
    # produced by `bench/derive_int8.py`, not the float32 one. Pointing them at
    # V3_COLL (as this PLAN did through run 1) indexes float32 and measures
    # nothing about ingress.
    "INT8":      [(INT8_COLL, "int8-unquantized", None, "hnsw", "cosine"),
                  (INT8_COLL, "int8-binary-quantized", "binary", "hnsw", "cosine")],
    "UNQUANT":   [(V3_COLL, "unquantized", None, "flat", "cosine")],
    # Run 3's dedicated exact cluster: the whole exact suite (1k..1M size collections, built by
    # bench/build_exact_sizes.py, plus these two over the full 15.3M) on one cluster, so a pinned
    # mongot build touches nothing else. Same names and definitions the run-2 exact runners query.
    "EXACT":     [(V3_COLL, "scalar-quantized", "scalar", "hnsw", "cosine"),
                  (V3_COLL, "unquantized", None, "flat", "cosine")],
    # int1 ingress is out of scope: calibrated ubinary needs a full re-embed of the corpus.
}


def definition(quantization, method, similarity):
    field = {"type": "vector", "path": config.VECTOR_FIELD,
             "numDimensions": config.DIMS, "similarity": similarity}
    if quantization:
        field["quantization"] = quantization
    if method == "flat":
        field["indexingMethod"] = "flat"
    return {"fields": [field] + [{"type": "filter", "path": p} for p in FILTERS],
            "storedSource": {"include": STORED}}


def client(cluster):
    # Run 2's host env named clusters AVS_URI_<X>; run 3's provision_v3.sh writes AVS_V3_URI_<X>.
    uri = os.environ.get(f"AVS_V3_URI_{cluster}") or os.environ[f"AVS_URI_{cluster}"]
    return pymongo.MongoClient(uri, serverSelectionTimeoutMS=20000)


def current(db, coll, name):
    for i in db[coll].list_search_indexes():
        if i["name"] == name:
            return i
    return None


def diff(live, want):
    """Human-readable reason this index needs rebuilding, or None."""
    d = live.get("latestDefinition", {})
    reasons = []
    lf = (d.get("fields") or [{}])[0]
    wf = want["fields"][0]
    if lf.get("similarity") != wf["similarity"]:
        reasons.append(f"similarity {lf.get('similarity')} -> {wf['similarity']}")
    have_filters = {f.get("path") for f in d.get("fields", [])
                    if f.get("type") == "filter"}
    missing = [p for p in FILTERS if p not in have_filters]
    if missing:
        reasons.append(f"+filter {missing}")
    ss = d.get("storedSource")
    have_ss = ss.get("include", []) if isinstance(ss, dict) else []
    miss_ss = [p for p in STORED if p not in have_ss]
    if miss_ss:
        reasons.append(f"+storedSource {miss_ss}")
    return "; ".join(reasons) or None


def run(clusters, apply):
    for cluster in clusters:
        c = client(cluster)
        db = c[config.DB_NAME]
        print(f"\n=== {cluster} ({c.address[0].split('.')[0]}) ===")
        for coll, name, quant, method, sim in PLAN[cluster]:
            want = definition(quant, method, sim)
            live = current(db, coll, name)
            if live is None:
                print(f"  {name}: MISSING on {coll} — would create")
                if apply:
                    db[coll].create_search_index(
                        {"name": name, "type": "vectorSearch", "definition": want})
                    print(f"  {name}: create issued")
                continue
            reason = diff(live, want)
            if reason is None:
                print(f"  {name}: already correct ({live.get('status')})")
                continue
            print(f"  {name}: {reason}")
            if apply:
                db[coll].update_search_index(name, want)
                print(f"  {name}: update issued at {time.strftime('%H:%M:%S')} "
                      f"— rebuilds in place, poll --status")


def status(clusters):
    for cluster in clusters:
        c = client(cluster)
        db = c[config.DB_NAME]
        print(f"\n=== {cluster} ===")
        for coll, name, quant, method, sim in PLAN[cluster]:
            live = current(db, coll, name)
            if live is None:
                print(f"  {name}: MISSING")
                continue
            d = live.get("latestDefinition", {})
            f = (d.get("fields") or [{}])[0]
            ok = diff(live, definition(quant, method, sim)) is None
            print(f"  {name:<24} status={live.get('status'):<10} "
                  f"queryable={live.get('queryable')} sim={f.get('similarity'):<10} "
                  f"def={'OK' if ok else 'STALE'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--cluster", action="append",
                    help="BINSCALAR | INT8 | UNQUANT (repeatable; default = all three)")
    args = ap.parse_args()
    clusters = args.cluster or ["BINSCALAR", "INT8", "UNQUANT"]
    if args.status:
        status(clusters)
    else:
        run(clusters, apply=args.apply)


if __name__ == "__main__":
    main()
