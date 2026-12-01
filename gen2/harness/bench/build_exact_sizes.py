"""Physical collections at 1k..1M documents, each with a flat and a scalar-HNSW index.

Run 1 and the first run-2 pass produced "small corpus" points by FILTERING the 15.3M
collection (tenant slices). That measures filtered search against a 15.3M-document index,
which is a different thing from a small collection -- smaller graph, different segment
layout, no 15.3M-node traversal -- and it could not produce 100k or 1M points at all.

Each size is an independent uniform $sample of the corpus ($out), not a prefix of one
sample: independent samples avoid any ordering bias in how the corpus was loaded. Copies
only; the source collection is never written. Names are fixed (exact_n<size>) and the script
refuses to touch anything else.

  AVS_BENCH_URI="$AVS_V3_URI_UNQUANT" python -m bench.build_exact_sizes --apply
"""
import argparse
import os
import time

import pymongo

import config
from bench.rebuild_indexes import definition

SIZES = [1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000]
SRC = "amazon_ecommerce_voyage_latest_2048_binData"
INDEXES = [("unquantized", None, "flat"), ("scalar-quantized", "scalar", "hnsw")]


def name_for(n):
    return f"exact_n{n}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--uri-var", default="AVS_V3_URI_UNQUANT")
    args = ap.parse_args()
    db = pymongo.MongoClient(os.environ[args.uri_var], serverSelectionTimeoutMS=30000)[config.DB_NAME]
    src_n = db[SRC].estimated_document_count()
    print(f"[sizes] source {SRC}: {src_n:,} docs on {db.client.address[0].split('.')[0]}", flush=True)
    if src_n != 15_313_970:
        raise SystemExit("source is not the full corpus; refusing")
    for n in SIZES:
        name = name_for(n)
        have = db[name].estimated_document_count() if name in db.list_collection_names() else 0
        if have == n:
            print(f"[sizes] {name}: already {n:,} docs", flush=True)
        elif have:
            raise SystemExit(f"{name} exists with {have:,} docs (expected {n:,}); not overwriting")
        elif args.apply:
            t0 = time.time()
            list(db[SRC].aggregate([{"$sample": {"size": n}}, {"$out": name}], allowDiskUse=True))
            print(f"[sizes] {name}: copied {db[name].estimated_document_count():,} docs "
                  f"in {time.time()-t0:.0f}s", flush=True)
        else:
            print(f"[sizes] {name}: would create {n:,} docs")
            continue
        live = {i["name"] for i in db[name].list_search_indexes()}
        for iname, quant, method in INDEXES:
            if iname in live:
                continue
            if args.apply:
                db[name].create_search_index({"name": iname, "type": "vectorSearch",
                                              "definition": definition(quant, method, "cosine")})
                print(f"[sizes] {name}.{iname}: create issued", flush=True)
    if args.apply:
        while True:
            pend = []
            for n in SIZES:
                for i in db[name_for(n)].list_search_indexes():
                    if i.get("status") != "READY":
                        pend.append(f"{name_for(n)}.{i['name']}={i.get('status')}")
            if not pend:
                print("[sizes] all indexes READY", flush=True)
                break
            print(f"[sizes] waiting on {len(pend)}: {pend[:4]}", flush=True)
            time.sleep(30)


if __name__ == "__main__":
    main()
