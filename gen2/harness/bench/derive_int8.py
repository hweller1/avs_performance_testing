"""
Derive the int8-binData corpus from the restored float32 corpus.

Why this exists: the int8 arms measure int8 *ingress* — the client sends int8 binData
(2050 B/vector) rather than float32 (8194 B). Rather than re-embed 15.3M documents, we
quantize the float32 vectors the corpus already has.

Quantization matches `core.encode_query`'s int8 branch EXACTLY — per-vector symmetric
scaling, `scale = 127 / max|v|`. That convention matters twice over:
  * Query and corpus must share it, or an int8 index returns zero results silently
    for a mismatched query (measured 2026-09-15).
  * Per-vector scaling is a positive scalar multiple, so it preserves direction, and
    cosine is scale-invariant. Ranking is therefore unaffected except by quantization
    error itself — which is the thing the arm is meant to measure.

Reads and writes the SAME cluster by default, so 122 GiB never crosses a region
boundary. Run it on the in-region host, not the laptop.

Writes a NEW collection rather than overwriting `vector` in place: a half-finished
in-place pass leaves a collection that is part float32 and part int8, which queries
silently and wrongly rather than failing.

  AVS_BENCH_URI="$AVS_URI_INT8" python -u -m bench.derive_int8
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

TARGET_COLL = "amazon_voyage3_int8_derived"
BATCH = 2000


def quantize(f32):
    """float32 -> int8, identical to core.encode_query(..., 'int8')."""
    scale = 127.0 / max(float(np.abs(f32).max()), 1e-9)
    q = np.clip(np.round(f32 * scale), -127, 127).astype(np.int8)
    return Binary.from_vector([int(x) for x in q], BinaryVectorDtype.INT8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-uri-var", default=None,
                    help="env var holding the SOURCE uri; default = same cluster as dest")
    ap.add_argument("--src-coll", default=config.COLL_NAME)
    ap.add_argument("--target", default=TARGET_COLL)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--expect-docs", type=int, default=None,
                    help="refuse to start unless the source holds exactly this many docs")
    args = ap.parse_args()

    import os
    src_uri = os.environ[args.src_uri_var] if args.src_uri_var else config.MONGODB_URI
    src = pymongo.MongoClient(src_uri, serverSelectionTimeoutMS=60000)[config.DB_NAME][args.src_coll]
    dst = core.get_collection(args.target)

    total = src.estimated_document_count()
    if args.expect_docs is not None and total != args.expect_docs:
        raise SystemExit(f"[int8] REFUSING: source has {total:,} docs, expected "
                         f"{args.expect_docs:,}. Quantizing a partial corpus yields a "
                         f"corpus whose recall is meaningless against 15.3M ground truth.")

    # Representation guard up front rather than failing on a reshape 10M docs in.
    probe = src.find_one({}, {config.VECTOR_FIELD: 1})
    if probe is None:
        raise SystemExit(f"[int8] source {src.full_name} is empty")
    raw = bytes(probe[config.VECTOR_FIELD])
    expected = 2 + config.DIMS * 4
    if raw[0] != 0x27 or len(raw) != expected:
        raise SystemExit(f"[int8] source is not binData float32: dtype=0x{raw[0]:02x} "
                         f"len={len(raw)} (expected 0x27 / {expected}). Wrong collection?")

    ckpt = config.ROOT / f".derive_int8_{args.target}.json"
    last_id, done = None, 0
    if ckpt.exists():
        ck = json.loads(ckpt.read_text())
        last_id = ObjectId(ck["last_id"]) if ck.get("last_id") else None
        done = ck.get("done", 0)
        print(f"[int8] resuming after {last_id} ({done:,} done)", flush=True)

    print(f"[int8] {src.full_name} -> {dst.full_name}: {total:,} docs "
          f"(8194 B -> 2050 B per vector)", flush=True)

    proj = {f: 1 for f in config.CARRY_FIELDS}
    proj[config.VECTOR_FIELD] = 1
    started, batch = time.time(), []
    done_at_start = done   # rate must count THIS session's work, not the
                           # checkpoint's, or a resume reports a nonsense
                           # rate and an ETA of 0.0h

    def flush(rows):
        ops = []
        for d in rows:
            f = np.frombuffer(bytes(d[config.VECTOR_FIELD])[2:], dtype="<f4")
            sets = {k: d[k] for k in config.CARRY_FIELDS if k in d}
            sets[config.VECTOR_FIELD] = quantize(f)
            ops.append(UpdateOne({"_id": d["_id"]}, {"$set": sets}, upsert=True))
        for attempt in range(6):
            try:
                dst.bulk_write(ops, ordered=False)
                return rows[-1]["_id"]
            except pymongo.errors.AutoReconnect as e:
                wait = min(2 ** attempt, 30)
                print(f"[int8] AutoReconnect, retry in {wait}s: {str(e)[:80]}", flush=True)
                time.sleep(wait)
        raise RuntimeError("[int8] bulk_write failed after 6 retries")

    # OUTER RESUME LOOP. The read cursor needs the same protection as the writes, and
    # originally did not have it: on 2026-10-01 an Atlas rolling OS maintenance took a
    # secondary offline mid-pass and the job died on `for doc in cursor` with
    # ServerSelectionTimeoutError at 49.6%, while flush()'s retry wrapper covered only
    # bulk_write. Maintenance rolls across the fleet unannounced, so any multi-hour scan
    # must re-establish its cursor from the checkpoint rather than abort.
    stalls = 0
    while True:
        query = {} if last_id is None else {"_id": {"$gt": last_id}}
        try:
            cursor = src.find(query, proj).sort("_id", 1).batch_size(200)
            for doc in cursor:
                batch.append(doc)
                if len(batch) >= BATCH:
                    last_id = flush(batch); done += len(batch); batch = []
                    rate = (done - done_at_start) / max(time.time() - started, 1)
                    print(f"[int8] {done:,}/{total:,} ({100*done/total:.1f}%) "
                          f"{rate:.0f} docs/s "
                          f"ETA {(total-done)/max(rate,1)/3600:.1f}h", flush=True)
                    ckpt.write_text(json.dumps({"last_id": str(last_id), "done": done}))
                    if args.limit and done >= args.limit:
                        print("[int8] limit reached", flush=True)
                        break
            if batch:
                last_id = flush(batch); done += len(batch)
                ckpt.write_text(json.dumps({"last_id": str(last_id), "done": done}))
                batch = []
            break                                  # cursor exhausted cleanly
        except (pymongo.errors.AutoReconnect,
                pymongo.errors.ServerSelectionTimeoutError,
                pymongo.errors.NotPrimaryError,
                pymongo.errors.ExecutionTimeout,
                pymongo.errors.CursorNotFound) as e:
            stalls += 1
            if stalls > 40:
                raise RuntimeError(f"[int8] gave up after {stalls} reconnects") from e
            wait = min(15 * stalls, 120)
            print(f"[int8] {type(e).__name__} at {done:,} docs; resuming after "
                  f"{last_id} in {wait}s (stall {stalls})", flush=True)
            batch = []                             # drop the in-flight, unflushed window
            time.sleep(wait)

    final = dst.estimated_document_count()
    print(f"[int8] done: {done:,} written in {(time.time()-started)/60:.1f} min; "
          f"target now holds {final:,}", flush=True)
    if final != total:
        print(f"[int8] WARNING: target {final:,} != source {total:,} — do NOT build "
              f"indexes until this reconciles.", flush=True)


if __name__ == "__main__":
    main()
