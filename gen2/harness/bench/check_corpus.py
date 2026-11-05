"""
Post-restore corpus checks (Phase 1/2 gate):
  - doc count, sample doc shape, vector field type
  - price units: selectivity of the published filter vs cents-adjusted variant
  - description fill-rate (decides title-only vs title+description text index)

Usage: python -m bench.check_corpus
"""
import config
from bench import core


def main():
    coll = core.get_collection()
    n = coll.estimated_document_count()
    print(f"collection: {coll.full_name}  docs: {n:,}")

    doc = coll.find_one()
    print("fields:", sorted(doc.keys()))
    v = doc.get(config.VECTOR_FIELD)
    print(f"vector field `{config.VECTOR_FIELD}`: type={type(v).__name__}")

    for price_max, label in [(1000, "published ($ semantics)"),
                             (100_000, "cents semantics ($1000 -> 100000)")]:
        clause = {"price": {"$lte": price_max}, "category": "Pet_Supplies"}
        c = coll.count_documents(clause)
        print(f"filter price<={price_max} + Pet_Supplies ({label}): "
              f"{c:,} docs = {100*c/n:.2f}% (published target ~3%)")

    sample_n = 10_000
    filled = coll.aggregate([
        {"$sample": {"size": sample_n}},
        {"$match": {"description": {"$exists": True, "$nin": [None, "", []]}}},
        {"$count": "n"},
    ])
    filled = next(filled, {}).get("n", 0)
    print(f"description fill-rate (n={sample_n:,} sample): {100*filled/sample_n:.1f}%")

    cats = list(coll.aggregate([
        {"$sample": {"size": sample_n}},
        {"$group": {"_id": "$category", "n": {"$sum": 1}}},
        {"$sort": {"n": -1}}, {"$limit": 10},
    ]))
    print("top categories (sampled):")
    for c in cats:
        print(f"  {c['_id']}: {c['n']}")


if __name__ == "__main__":
    main()
