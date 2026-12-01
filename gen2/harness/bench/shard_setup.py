"""Shard the corpus collection on a hashed _id BEFORE loading it.

Hashed _id on an EMPTY collection with numInitialChunks pre-splits and distributes chunks across
shards up front, so mongorestore writes to all shards in parallel instead of landing on one shard and
waiting for the balancer. This is what took the run-1 restore from hours to ~25 minutes.

Refuses unless the collection is empty. Never touches any other collection.

  AVS_BENCH_URI="$AVS_V3_URI_SHARDED" python -m bench.shard_setup
"""
import os
import sys

import pymongo

import config

COLL = "amazon_ecommerce_voyage_latest_2048_binData"


def main():
    c = pymongo.MongoClient(os.environ.get("AVS_BENCH_URI") or os.environ["AVS_V3_URI_SHARDED"],
                            serverSelectionTimeoutMS=60000)
    if c.admin.command("hello").get("msg") != "isdbgrid":
        sys.exit("not connected to a mongos -- refusing (this is not a sharded cluster)")
    shards = c.config.shards.count_documents({})
    db = c[config.DB_NAME]
    if COLL in db.list_collection_names() and db[COLL].estimated_document_count() > 0:
        sys.exit(f"{COLL} is not empty -- refusing to (re)shard populated data")
    c.admin.command("enableSharding", config.DB_NAME)
    c.admin.command("shardCollection", f"{config.DB_NAME}.{COLL}", key={"_id": "hashed"},
                    numInitialChunks=shards * 8)
    n = c.config.chunks.count_documents({"ns": f"{config.DB_NAME}.{COLL}"}) if False else None
    print(f"[shard] {config.DB_NAME}.{COLL} sharded on hashed _id across {shards} shards "
          f"(numInitialChunks={shards * 8})", flush=True)


if __name__ == "__main__":
    main()
