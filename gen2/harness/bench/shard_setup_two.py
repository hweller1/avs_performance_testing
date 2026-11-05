"""Prepare TWO empty sharded collections on the sharded cluster for the scale-out experiment.

  hashed : sample_vectors.amazon_ecommerce_voyage_latest_2048_binData   shard key {_id: 'hashed'}
           -> a filter on highCardinalityCategoryInt is a NON-shard-key filter; its matches spread across every shard.
  range  : sample_vectors.amazon_ecommerce_voyage_range                  shard key {highCardinalityCategoryInt: 1}
           -> the same filter IS a shard-key filter; chunks are pinned one contiguous key range per shard
              (<=3333 | 3334..6666 | >=6667), so a range filter's matches live on one (or two) shards.

Both are created EMPTY and pre-split so mongorestore writes to every shard in parallel. The mongod index named
`idx_highcard` is created BEFORE sharding the range collection so it doubles as the shard-key index (the benchmark
hints that name when it counts filter matches). Refuses to touch a non-empty collection.

  AVS_BENCH_URI="$AVS_V3_URI_SHARDED" python -m bench.shard_setup_two
"""
import os
import sys

import pymongo

import config

DB = config.DB_NAME
HASHED = "amazon_ecommerce_voyage_latest_2048_binData"
RANGE = "amazon_ecommerce_voyage_range"
KEY = "highCardinalityCategoryInt"


def main():
    c = pymongo.MongoClient(os.environ["AVS_BENCH_URI"], serverSelectionTimeoutMS=60000)
    if c.admin.command("hello").get("msg") != "isdbgrid":
        sys.exit("not a mongos")
    shards = sorted(s["_id"] for s in c.config.shards.find())
    if len(shards) != 3:
        sys.exit(f"expected 3 shards, found {shards}")
    for name in (HASHED, RANGE):
        if name in c[DB].list_collection_names() and c[DB][name].estimated_document_count() > 0:
            sys.exit(f"{name} is not empty -- refusing")
    c.admin.command("enableSharding", DB)

    c.admin.command("shardCollection", f"{DB}.{HASHED}", key={"_id": "hashed"}, numInitialChunks=24)
    print(f"[shard] {HASHED}: hashed _id, 24 initial chunks", flush=True)

    c[DB][RANGE].create_index([(KEY, 1)], name="idx_highcard")
    c.admin.command("shardCollection", f"{DB}.{RANGE}", key={KEY: 1})
    for split in (3334, 6667):
        c.admin.command("split", f"{DB}.{RANGE}", middle={KEY: split})
    for probe, shard in ((1, shards[0]), (4000, shards[1]), (8000, shards[2])):
        try:
            c.admin.command("moveChunk", f"{DB}.{RANGE}", find={KEY: probe}, to=shard, _waitForDelete=True)
        except pymongo.errors.OperationFailure as e:
            if "already" not in str(e).lower():
                raise
    try:   # keep the pinned layout: nothing here needs the balancer, and a rebalance would blur the experiment
        c.admin.command("balancerStop")
    except Exception as e:
        print("[shard] balancerStop not permitted:", type(e).__name__, str(e)[:100], flush=True)
    uuid = c.config.collections.find_one({"_id": f"{DB}.{RANGE}"})["uuid"]
    layout = [(ch["min"].get(KEY), ch["shard"]) for ch in c.config.chunks.find({"uuid": uuid}).sort("min", 1)]
    print(f"[shard] {RANGE}: range on {KEY}; chunk layout {layout}", flush=True)
    if len({sh for _, sh in layout}) != 3:
        sys.exit("range chunks are not spread over 3 shards")


if __name__ == "__main__":
    main()
