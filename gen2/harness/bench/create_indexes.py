"""
Create the arm A/B indexes on the main collection and poll until queryable.

Usage:
  python -m bench.create_indexes --quant scalar          # vidx_scalar_ss
  python -m bench.create_indexes --quant binary          # vidx_binary_ss
  python -m bench.create_indexes --text                  # sidx_text
Serialize builds; wait for Search Normalized Process CPU ~0% before measured runs.
"""
import argparse
import time

import config
from bench import core


def wait_queryable(coll, name, poll_s=60):
    while True:
        info = {i["name"]: i for i in coll.list_search_indexes()}
        status = info.get(name, {}).get("status")
        queryable = info.get(name, {}).get("queryable")
        print(f"[index] {name}: status={status} queryable={queryable}")
        if queryable:
            return
        time.sleep(poll_s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", choices=list(config.VECTOR_INDEXES))
    ap.add_argument("--text", action="store_true")
    args = ap.parse_args()
    coll = core.get_collection()

    if args.quant:
        name = config.VECTOR_INDEXES[args.quant]
        coll.create_search_index({
            "name": name, "type": "vectorSearch",
            "definition": config.vector_index_def(args.quant),
        })
        wait_queryable(coll, name)
    if args.text:
        coll.create_search_index({
            "name": config.TEXT_INDEX, "type": "search",
            "definition": config.TEXT_INDEX_DEF,
        })
        wait_queryable(coll, config.TEXT_INDEX)


if __name__ == "__main__":
    main()
