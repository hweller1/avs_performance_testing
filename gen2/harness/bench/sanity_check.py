"""
Semantic sanity check — the one thing recall-vs-ENN cannot catch.

Recall is computed between ANN and ENN results for the *same* query vector, so a
mismatched embedding model still scores high recall while returning semantically
wrong documents. The only way to detect a model mismatch is to read the results.

Run this before any measured sweep, on a handful of queries, and read the titles.

Usage: python -m bench.sanity_check --index vidx_scalar_ss
"""
import argparse

import config
from bench import core

PROBES = [0, 9, 25]   # ceramic mugs, jewelry kit, sticker paper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=config.VECTOR_INDEXES["scalar"])
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    coll = core.get_collection()
    embs = core.query_embeddings()
    print(f"corpus: {coll.full_name}  index: {args.index}  "
          f"query model: {config.QUERY_MODEL}\n")

    for i in PROBES:
        query = config.SEARCHES[i]
        pipeline = [
            core.vector_search_stage(args.index, embs[i], args.k, candidates=200),
            {"$project": {config.VECTOR_FIELD: 0}},
        ]
        print(f'  "{query}"')
        for doc in coll.aggregate(pipeline):
            title = (doc.get("title") or "(no title)")[:88]
            print(f"     - {title}")
        print()

    print("If these read as unrelated to the query text, the query embedding model does not\n"
          "match the corpus embedding model. Recall numbers will look fine regardless.")


if __name__ == "__main__":
    main()
