"""
Arm D — flat vs HNSW where flat belongs: multi-tenant tiny collections (<10K vectors).

Carves tenant-sized slices (100 / 1K / 10K docs) from the Amazon corpus into small
collections, builds a flat index and an HNSW index on each, and compares latency,
recall (flat = 1.0 by construction; HNSW measured against it), and index build time.
Do NOT extrapolate flat beyond 10K vectors — that is the point of this arm.

Usage:
  python -m bench.run_flatfit --prepare        # carve slices + build indexes
  python -m bench.run_flatfit --sku s50-storage
"""
import argparse
import time

import numpy as np

import config
from bench import core


def prepare():
    src = core.get_collection()
    for size in config.TENANT_SIZES:
        name = config.FLATFIT_COLL.format(size=size)
        dst = core.get_collection(name)
        dst.drop()
        print(f"[flatfit] carving {size} docs -> {name}")
        src.aggregate([
            {"$sample": {"size": size}},
            {"$out": {"db": config.DB_NAME, "coll": name}},
        ])
        for method, iname in config.FLATFIT_INDEXES.items():
            definition = {
                "fields": [{
                    "type": "vector", "path": config.VECTOR_FIELD,
                    "numDimensions": config.DIMS, "similarity": config.SIMILARITY,
                }],
                "storedSource": {"include": config.STORED_SOURCE_FIELDS},
            }
            if method == "flat":
                definition["fields"][0]["indexingMethod"] = "flat"
            start = time.time()
            dst.create_search_index({"name": iname, "type": "vectorSearch",
                                     "definition": definition})
            print(f"[flatfit] {name}.{iname} create issued ({time.time()-start:.1f}s); "
                  f"poll readiness in Atlas before running")


def run(sku):
    embeddings = core.query_embeddings()
    rows = []
    for size in config.TENANT_SIZES:
        coll = core.get_collection(config.FLATFIT_COLL.format(size=size))
        # Ground truth: flat IS exact — build reference from the flat index.
        reference = {}
        for k in (10, 100):
            for i, emb in enumerate(embeddings):
                pipeline = [core.vector_search_stage(
                    config.FLATFIT_INDEXES["flat"], emb, k,
                    candidates=min(k * 10, config.NUMCANDIDATES_CAP))]
                reference[(k, i)] = core.run_titles_query(coll, pipeline, k)

        for method, iname in config.FLATFIT_INDEXES.items():
            prov = core.provenance(iname, arm=f"D_flatfit_{method}", sku=sku)
            # Serial only: the multi-tenant tiny-collection story is a latency and
            # build-cost comparison; a concurrency dimension here was cosmetic (the
            # loop ran serially regardless) and is dropped rather than faked.
            for k in (10, 100):
                if k > size:
                    continue
                recalls, times = [], []
                for i, emb in enumerate(embeddings):
                    pipeline = [core.vector_search_stage(
                        iname, emb, k,
                        candidates=min(k * 10, config.NUMCANDIDATES_CAP))]
                    start = time.time()
                    titles = set(core.run_titles_query(coll, pipeline, k))
                    times.append(time.time() - start)
                    expected = set(reference[(k, i)][:k])
                    recalls.append(len(expected & titles) / len(expected)
                                   if expected else None)
                recalls = [r for r in recalls if r is not None]
                rows.append({
                    "Test Case": f"flatfit.{size}docs.{method}.k{k}",
                    "Dimensions": config.DIMS,
                    "Limit": k,
                    "numCandidates": min(k * 10, config.NUMCANDIDATES_CAP),
                    "Concurrent Requests": 1,
                    "Num Test Queries": len(embeddings),
                    "Filter Type": "Unfiltered",
                    "Recall": float(np.mean(recalls)) * 100,
                    "Mean Latency (ms)": float(np.mean(times)) * 1000,
                    "p99 Latency": float(np.percentile(times, 99)) * 1000,
                    "QPS": len(embeddings) / float(np.sum(times)),
                    **prov,
                })
    core.write_results(rows, f"armD_flatfit_{sku}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--sku", default="s50-storage")
    args = ap.parse_args()
    if args.prepare:
        prepare()
    else:
        run(args.sku)


if __name__ == "__main__":
    main()
