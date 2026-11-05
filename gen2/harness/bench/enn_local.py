"""
Exact float32 nearest neighbours, computed locally in numpy.

Why this exists rather than an `exact: true` query. An unquantized float32 index at
15.3M x 2048d is ~125 GiB raw and ~140-150 GiB with graph overhead, against 128 GiB of
search-node RAM — it cannot be resident, so building one to obtain a reference would
measure paging and consume a cluster already near its disk ceiling.

More importantly it is the *correct* reference for the quantized-ingress arms. int1
indexes only support euclidean similarity, so an int1 index cannot produce a cosine or
dotProduct float reference for itself; and int8 ingress has nothing higher-fidelity
stored to rescore against. Brute force over the float32 collection gives every arm one
common, exact answer key in whichever metric we choose.

Streams {_id, vector} and keeps only a top-k heap per query, so memory is O(queries x k)
regardless of corpus size. One pass.

  AVS_BENCH_URI="$AVS_URI_INT1" AVS_QUERY_MODEL=voyage-4-large \
    python -m bench.enn_local --collection amazon_voyage4_2048_f32 --metric cosine
"""
import argparse
import heapq
import json
import time

import numpy as np

import config
from bench import core

BATCH = 2000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", required=True)
    ap.add_argument("--metric", default="cosine",
                    choices=["cosine", "dotProduct", "euclidean"])
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--expect-docs", type=int, default=None,
                    help="refuse to run unless the collection holds exactly this "
                         "many docs; guards against building an 'exact' reference "
                         "over a corpus that is still loading")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--src", default="cluster", choices=["cluster", "local"],
                    help="local reads mongodb://localhost:27077 (the restored v3 corpus)")
    args = ap.parse_args()

    if args.src == "local":
        import pymongo
        coll = pymongo.MongoClient("mongodb://localhost:27077")["vector-test"][args.collection]
    else:
        coll = core.get_collection(args.collection)

    q = np.asarray(core.query_embeddings(), dtype=np.float32)   # (50, 2048)
    if args.metric == "cosine":
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
    qT = np.ascontiguousarray(q.T)                              # (2048, 50)
    nq = q.shape[0]

    # One min-heap per query holding the k best (score, _id) seen so far.
    heaps = [[] for _ in range(nq)]
    total = coll.estimated_document_count()
    # A brute-force reference computed while the collection is still being written is
    # not exact, and nothing about the output says so — the 2026-09-16 12:39 artifact
    # was built mid-re-embed over ~12% less corpus than it claims. Same failure class
    # as the shared-ENN defect: a ground truth that looks fine and is quietly wrong.
    if args.expect_docs is not None and total != args.expect_docs:
        raise SystemExit(
            f"[enn] REFUSING: {coll.full_name} has {total:,} docs, expected "
            f"{args.expect_docs:,}. An exact reference over a partial corpus is not "
            f"exact. Wait for the load to finish, or pass --expect-docs {total}.")
    print(f"[enn] {coll.full_name}: {total:,} docs, metric={args.metric}, "
          f"k={args.k}, {nq} queries", flush=True)

    started, seen, ids, buf = time.time(), 0, [], []

    def flush(ids, buf):
        # np.frombuffer returns a read-only view; normalization is in-place, so copy.
        m = np.frombuffer(b"".join(buf), dtype="<f4").reshape(
            len(ids), config.DIMS).astype(np.float32, copy=True)
        if args.metric == "cosine":
            norms = np.linalg.norm(m, axis=1, keepdims=True)
            np.divide(m, np.maximum(norms, 1e-9), out=m)
        if args.metric == "euclidean":
            # rank by negative squared distance so "larger is better" holds throughout
            scores = -(np.sum(m * m, axis=1, keepdims=True)
                       - 2.0 * (m @ qT) + np.sum(q * q, axis=1))
        else:
            scores = m @ qT                                     # (batch, nq)
        for j in range(nq):
            col = scores[:, j]
            h = heaps[j]
            for i in np.argpartition(col, -min(args.k, len(col)))[-args.k:]:
                item = (float(col[i]), ids[i])
                if len(h) < args.k:
                    heapq.heappush(h, item)
                elif item[0] > h[0][0]:
                    heapq.heapreplace(h, item)

    # Guard the representation before streaming 15M docs. Pointing this at an int8 or
    # packed-bit collection parses 2048B/256B payloads as float32 and fails on a reshape
    # thousands of documents in; check the binData dtype header up front instead.
    probe = coll.find_one({}, {"vector": 1})
    if probe is None or probe.get("vector") is None:
        raise SystemExit(f"{coll.full_name}: no vector field found")
    raw = bytes(probe["vector"])
    dtype_code, expected = raw[0], 2 + config.DIMS * 4
    if dtype_code != 0x27 or len(raw) != expected:
        raise SystemExit(
            f"{coll.full_name}: vector is not binData float32 "
            f"(dtype 0x{dtype_code:02x}, {len(raw)} bytes; expected 0x27, {expected}). "
            "This reference must be computed over the float32 collection.")

    cur = coll.find({}, {"vector": 1}).batch_size(500)
    for doc in cur:
        v = doc.get("vector")
        if v is None:
            continue
        ids.append(str(doc["_id"]))
        buf.append(bytes(v)[2:])          # strip the 2-byte binData vector header
        if len(ids) >= BATCH:
            flush(ids, buf); seen += len(ids); ids, buf = [], []
            el = time.time() - started
            print(f"[enn] {seen:,}/{total:,} ({100*seen/total:.1f}%) "
                  f"{seen/max(el,1):.0f} docs/s  ETA {(total-seen)/max(seen/max(el,1),1)/3600:.2f}h",
                  flush=True)
            if args.limit and seen >= args.limit:
                print("[enn] --limit reached"); break
    if ids:
        flush(ids, buf); seen += len(ids)

    out = {}
    for j in range(nq):
        ranked = [i for _, i in sorted(heaps[j], key=lambda t: -t[0])]
        out[f"Unfiltered.{j}"] = ranked
    path = config.enn_cache_path(coll.name, f"local-{args.metric}")
    # Stamp the corpus this was computed over so a partial reference can never again
    # be mistaken for a complete one after the fact.
    out["_meta"] = {"collection": coll.full_name, "docs_scanned": seen,
                    "docs_in_collection": total, "metric": args.metric,
                    "k": args.k, "model": config.QUERY_MODEL, "dims": config.DIMS,
                    "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    path.write_text(json.dumps(out, indent=2))
    print(f"[enn] wrote {path.name}: {len(out)} queries x {len(out['Unfiltered.0'])} "
          f"in {(time.time()-started)/3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
