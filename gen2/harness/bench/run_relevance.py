"""
Retrieval quality on a relevance-judged corpus: lexical vs vector vs hybrid, with a
weight sweep. This is the arm that can legitimately show hybrid beating either leg.

Methodology follows the internal Retrieval Evaluation skill
(standard BEIR + qrels evaluation): BEIR dataset with human qrels, metrics NDCG@10 / MAP /
Recall@10 / MRR / Precision@10, deltas reported against pure vector.

Why the weight sweep is the point. Their own experiment labels equal-weight RRF
"the broken hybrid" and carries a separate vector-favored alpha=0.8 arm. Naive 50/50
fusion dilutes a strong vector leg with a weak lexical one; hybrid only wins once the
blend is tuned. Publishing a single un-tuned hybrid number would understate it.

Requires: python -m bench.load_beir --dataset <name>   (corpus, queries, qrels, indexes)

  python -m bench.run_relevance --dataset scifact
"""
import argparse
import statistics
import time

import config
from bench import core, metrics

ALPHAS = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0]   # vector weight; 0=lexical, 1=vector
K = 10
RETRIEVE = 100          # first-stage depth, matching Voyage's rerank protocol


def lexical_pipeline(text, coll_text_index, n):
    return [{"$search": {"index": coll_text_index,
                         "text": {"query": text, "path": ["title", "text"]}}},
            {"$limit": n}]


def vector_pipeline(emb, n):
    return [core.vector_search_stage("vidx_beir", emb, n, candidates=n * 10,
                                     path="embedding", stored=False)]


def hybrid_pipeline(text, emb, alpha, text_index, n):
    spec = {"input": {"pipelines": {
                "vectorPipeline": vector_pipeline(emb, n),
                "textPipeline": lexical_pipeline(text, text_index, n)}}}
    # Always send the weights, including at the endpoints. Skipping them at
    # alpha 0.0/1.0 did NOT produce a single-leg run -- $rankFusion with both
    # subpipelines and no combination block is plain equal-weight RRF, so those
    # two rows were silently duplicate 50/50 runs mislabelled as the extremes.
    # (Harmless side effect: a=0.0/0.5/1.0 then measured the same configuration
    # three times and agreed to within 0.002 NDCG@10, which is a free
    # repeatability check on this arm.)
    spec["combination"] = {"weights": {"vectorPipeline": alpha,
                                       "textPipeline": round(1 - alpha, 3)}}
    return [{"$rankFusion": spec}]


def run_mode(coll, queries, mode, alpha, text_index):
    per_query, times = [], []
    for q in queries:
        if mode == "lexical":
            pipe = lexical_pipeline(q["text"], text_index, RETRIEVE)
        elif mode == "vector":
            pipe = vector_pipeline(q["embedding"], RETRIEVE)
        else:
            pipe = hybrid_pipeline(q["text"], q["embedding"], alpha, text_index, RETRIEVE)
        pipe = pipe + [{"$limit": K}, {"$project": {"doc_id": 1}}]
        t0 = time.time()
        ranked = [d.get("doc_id") for d in coll.aggregate(pipe)]
        times.append((time.time() - t0) * 1000)
        per_query.append(metrics.all_metrics(ranked, q["qrels"], K))
    agg = {k: statistics.mean(m[k] for m in per_query) for k in per_query[0]}
    agg["mean_ms"] = statistics.mean(times)
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", default=None,
                    help="comma-separated vector weights; default the coarse ladder")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--text-index", default="sidx_beir_text")
    args = ap.parse_args()

    coll = core.get_collection(f"beir_{args.dataset}")
    qcoll = core.get_collection(f"beir_{args.dataset}_queries")
    queries = list(qcoll.find({}, {"query_id": 1, "text": 1, "embedding": 1, "qrels": 1}))
    print(f"[relevance] {args.dataset}: {len(queries)} judged queries, "
          f"corpus {coll.estimated_document_count():,}\n")

    alphas = ([float(x) for x in args.alphas.split(",")]
              if args.alphas else ALPHAS)
    runs = [("lexical", None), ("vector", None)] + [("hybrid", a) for a in alphas]
    results = {}
    for mode, alpha in runs:
        label = mode if alpha is None else f"hybrid a={alpha:.1f}"
        results[label] = run_mode(coll, queries, mode, alpha, args.text_index)
        r = results[label]
        print(f"  {label:16s} NDCG@10 {r['NDCG@10']:.4f}  Recall@10 {r['Recall@10']:.4f}  "
              f"MAP {r['MAP']:.4f}  MRR {r['MRR']:.4f}  {r['mean_ms']:.0f}ms")

    base = results["vector"]["NDCG@10"]
    print(f"\n  delta in NDCG@10 vs pure vector ({base:.4f}):")
    for label, r in results.items():
        if label == "vector":
            continue
        d = r["NDCG@10"] - base
        print(f"    {label:16s} {d:+.4f}  ({100 * d / base:+.1f}%)")

    rows = [{"Test Case": f"relevance.{args.dataset}.{label}",
             "Dimensions": config.DIMS, "Limit": K, "numCandidates": RETRIEVE * 10,
             "Concurrent Requests": 1, "Num Test Queries": len(queries),
             "Filter Type": "Unfiltered",
             "Recall": r[f"Recall@{K}"] * 100,
             # Persist every quality metric, not just Recall@10. NDCG@10 is the
             # headline for this arm and was previously printed to the log and
             # then dropped on the floor -- the CSV could not reproduce the claim.
             "ndcg10": r.get(f"NDCG@{K}"),
             "map": r.get("MAP"),
             "mrr": r.get("MRR"),
             "precision10": r.get(f"Precision@{K}"),
             "alpha": (float(label.split("a=")[1]) if "a=" in label else None),
             "mode": label.split(" ")[0],
             "Mean Latency (ms)": r["mean_ms"], "p99 Latency": None,
             "QPS": None,
             **core.provenance("vidx_beir", arm=f"C_relevance_{label}", sku="beir"),
             } for label, r in results.items()]
    # Include the ladder in the filename. Naming by dataset alone meant a fine
    # sweep silently overwrote the coarse one -- same file, fewer rows, and the
    # endpoint-validation points (a=0.0, a=1.0) gone.
    tag = "" if not args.alphas else "_a" + "-".join(
        f"{a:g}" for a in sorted(alphas))
    core.write_results(rows, f"relevance_{args.dataset}{tag}.csv")


if __name__ == "__main__":
    main()
