"""
Derive int1 (packed-bit) vectors from the existing float32 corpus.

PATH TEST ONLY. Once voyage-4-large is embedded we ingest Voyage's native int1
(output_dtype="ubinary"), which is calibrated rather than naively sign-thresholded.
This exists to prove the int1 query encoding and index path work end to end before the
real corpus arrives, so voyage-4 is a data swap rather than a debugging session.

Reads the local corpus (no 122GB network pull) and writes int1 to the target cluster.
Output is tiny — 258 bytes per doc, ~4GB for the whole corpus — so the write is cheap.
Full corpus rather than a subset, deliberately: the existing ground truth is keyed to
all 15.3M _ids, and a subset would make recall meaningless.

  AVS_BENCH_URI="$AVS_URI_INT1" python -m bench.derive_int1
"""
import argparse
import json
import time

import numpy as np
import pymongo
from bson import ObjectId
from bson.binary import Binary, BinaryVectorDtype
from pymongo import UpdateOne

import config
from bench import core

LOCAL_URI = "mongodb://localhost:27077"
LOCAL_DB = "vector-test"
LOCAL_COLL = "amazon_ecommerce_voyage_latest_2048_binData"
TARGET_COLL = "amazon_voyage3_int1_derived"
BATCH = 2000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    src = pymongo.MongoClient(LOCAL_URI)[LOCAL_DB][LOCAL_COLL]
    dst = core.get_collection(TARGET_COLL)
    ckpt = config.ROOT / f".derive_int1_{TARGET_COLL}.json"

    last_id, done = None, 0
    if ckpt.exists():
        ck = json.loads(ckpt.read_text())
        last_id = ObjectId(ck["last_id"]) if ck.get("last_id") else None
        done = ck.get("done", 0)
        print(f"[int1] resuming after {last_id} ({done:,} done)")

    total = src.estimated_document_count()
    print(f"[int1] {LOCAL_COLL} (local) -> {dst.full_name}: {total:,} docs", flush=True)

    proj = {f: 1 for f in config.CARRY_FIELDS}
    proj[config.VECTOR_FIELD] = 1
    query = {} if last_id is None else {"_id": {"$gt": last_id}}
    cursor = src.find(query, proj).sort("_id", 1).batch_size(200)

    started, batch = time.time(), []

    def flush(batch):
        ops = []
        for d in batch:
            # binData float32 -> numpy float32; first 2 bytes are the BSON vector header
            f = np.frombuffer(bytes(d[config.VECTOR_FIELD])[2:], dtype="<f4")
            packed = np.packbits((f > 0).astype(np.uint8))   # 2048 bits -> 256 bytes
            sets = {k: d[k] for k in config.CARRY_FIELDS if k in d}
            sets["vector"] = Binary.from_vector([int(b) for b in packed],
                                                BinaryVectorDtype.PACKED_BIT)
            ops.append(UpdateOne({"_id": d["_id"]}, {"$set": sets}, upsert=True))
        dst.bulk_write(ops, ordered=False)
        return batch[-1]["_id"]

    for doc in cursor:
        batch.append(doc)
        if len(batch) >= BATCH:
            last_id = flush(batch); done += len(batch); batch = []
            rate = done / max(time.time() - started, 1)
            print(f"[int1] {done:,}/{total:,} ({100*done/total:.1f}%) {rate:.0f} docs/s "
                  f"ETA {(total-done)/max(rate,1)/3600:.1f}h", flush=True)
            ckpt.write_text(json.dumps({"last_id": str(last_id), "done": done}))
            if args.limit and done >= args.limit:
                print("[int1] limit reached"); break
    if batch:
        last_id = flush(batch); done += len(batch)
        ckpt.write_text(json.dumps({"last_id": str(last_id), "done": done}))
    print(f"[int1] done: {done:,} docs in {(time.time()-started)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
