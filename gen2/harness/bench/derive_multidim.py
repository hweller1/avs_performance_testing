"""
Build the multidimensional dataset by Matryoshka truncation instead of re-embedding.

Reproduces upstream's `all_dims_amazon_dataset`: ~5.5M docs carrying one vector
field per dimensionality, so the published "higher dimensions retain recall at
lower numCandidates" figure can be re-measured.

Why truncation is sound, and how it was verified: upstream generates each
dimensionality with `output_dimension=d` on a Matryoshka-trained Voyage model,
and for those models that parameter IS truncate-then-renormalize. Verified on
2026-09-17 against voyage-3.5-lite: native output at 512 and 256 dims matched truncate+renormalize of the
1024d vector with cos = 1.00000000 and max elementwise difference ~1e-8. So no
embedding API is needed, which matters because the endpoint returns random vectors
for voyage-4-large and zero vectors for voyage-3.5.

Field names follow upstream exactly: 2048d is `embedding`, the rest are
`{dim}_embedding`, all under one index over four vector paths.

  AVS_BENCH_URI="$AVS_URI_INT8" SRC_URI="$AVS_URI_BINSCALAR" \
      python -m bench.derive_multidim --limit 5500000
"""
import argparse
import json
import os
import time

import numpy as np
import pymongo
from bson.binary import Binary, BinaryVectorDtype
from pymongo import UpdateOne
from pymongo.errors import AutoReconnect

import config
from bench import core

DIMS = [2048, 1024, 512, 256]
TARGET = "all_dims_amazon_dataset"
SRC_COLL = "amazon_ecommerce_voyage_latest_2048_binData"
CARRY = ["id", "title", "category", "price", "average_rating",
         "lowCardinalityCategoryInt", "highCardinalityCategoryInt"]


def path_for(dim):
    return "embedding" if dim == 2048 else f"{dim}_embedding"


def derive(v2048):
    """Truncate + renormalize to each lower dimensionality."""
    out = {}
    for d in DIMS:
        v = v2048[:d]
        n = np.linalg.norm(v)
        v = (v / n) if n else v
        out[path_for(d)] = Binary.from_vector(
            [float(x) for x in v], BinaryVectorDtype.FLOAT32)
    return out


def ckpt_path():
    return config.ROOT / f".derive_multidim_{TARGET}.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=5_500_000)
    ap.add_argument("--batch", type=int, default=2000)
    args = ap.parse_args()

    src_uri = os.environ.get("SRC_URI") or config.MONGODB_URI
    src = pymongo.MongoClient(src_uri)[config.DB_NAME][SRC_COLL]
    dst = core.get_collection(TARGET)

    p = ckpt_path()
    last_id, done = None, 0
    if p.exists():
        c = json.loads(p.read_text())
        last_id, done = c.get("last_id"), c.get("done", 0)
        if last_id:
            from bson import ObjectId
            last_id = ObjectId(last_id)
    print(f"[multidim] {src.full_name} -> {dst.full_name}")
    print(f"[multidim] target {args.limit:,} docs, resuming at {done:,}", flush=True)

    proj = {f: 1 for f in CARRY}
    proj["vector"] = 1
    q = {} if last_id is None else {"_id": {"$gt": last_id}}
    cur = src.find(q, proj).sort("_id", 1).batch_size(500)

    started, ops, t_last = time.time(), [], time.time()
    for doc in cur:
        if done >= args.limit:
            break
        raw = bytes(doc["vector"])
        if raw[0] != 0x27:
            raise SystemExit(f"[multidim] expected float32 binData (0x27), got "
                             f"0x{raw[0]:02x} — wrong source collection?")
        v = np.frombuffer(raw[2:], dtype="<f4").astype(np.float64)
        sets = {k: doc[k] for k in CARRY if k in doc}
        sets.update(derive(v))
        ops.append(UpdateOne({"_id": doc["_id"]}, {"$set": sets}, upsert=True))
        if len(ops) >= args.batch:
            for attempt in range(6):
                try:
                    dst.bulk_write(ops, ordered=False)
                    break
                except AutoReconnect as e:
                    wait = min(2 ** attempt, 30)
                    print(f"[multidim] AutoReconnect, retry in {wait}s: {str(e)[:80]}",
                          flush=True)
                    time.sleep(wait)
            else:
                raise RuntimeError("bulk_write failed after 6 retries")
            done += len(ops)
            last_id = doc["_id"]
            ops = []
            p.write_text(json.dumps({"last_id": str(last_id), "done": done}))
            if time.time() - t_last > 20:
                el = time.time() - started
                rate = done / max(el, 1)
                print(f"[multidim] {done:,}/{args.limit:,} "
                      f"({100*done/args.limit:.2f}%) {rate:.0f} docs/s "
                      f"ETA {(args.limit-done)/max(rate,1)/3600:.2f}h", flush=True)
                t_last = time.time()
    if ops:
        dst.bulk_write(ops, ordered=False)
        done += len(ops)
        p.write_text(json.dumps({"last_id": str(last_id), "done": done}))
    print(f"[multidim] done: {done:,} docs in {(time.time()-started)/3600:.2f}h",
          flush=True)
    print(f"[multidim] next: build one index over "
          f"{[path_for(d) for d in DIMS]} and derive query embeddings with "
          f"bench/derive_multidim_queries.py", flush=True)


if __name__ == "__main__":
    main()
