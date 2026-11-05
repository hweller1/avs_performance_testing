"""
Arm C — $rerank recall/NDCG lift on a relevance-labeled corpus.

Methodology follows the Voyage rerank-2.5 evaluation (BEIR-style, NDCG@10 against
human qrels): https://blog.voyageai.com/2025/08/11/rerank-2-5/
Datasets: small BEIR subsets (scifact, nfcorpus) loaded by bench/load_beir.py into
{beir_<name>, beir_<name>_queries} with voyage-3.5 embeddings and a scalar-quantized
vector index named `vidx_beir`. Requires the $rerank project toggle enabled
(public preview, MongoDB 8.3+ / 9.0).

Also emits per-query latency with/without $rerank — the rerank cost story.

Usage: python -m bench.run_rerank --dataset scifact --sku s50-storage
"""
import argparse
import math
import time

import numpy as np

import config
from bench import core


def ndcg_at_k(ranked_ids, qrels, k=10):
    """qrels: {doc_id: graded relevance}. Standard NDCG@k."""
    dcg = sum(qrels.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked_ids[:k]))
    ideal = sorted(qrels.values(), reverse=True)[:k]
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked_ids, qrels, k=10):
    relevant = {d for d, rel in qrels.items() if rel > 0}
    if not relevant:
        return None
    return len(relevant & set(ranked_ids[:k])) / min(len(relevant), k)


def retrieve(coll, embedding, k, with_rerank, query_text):
    pipeline = [
        core.vector_search_stage("vidx_beir", embedding, config.RERANK_RETRIEVE_K,
                                 candidates=config.RERANK_RETRIEVE_K * 10,
                                 path="embedding"),
    ]
    if with_rerank:
        pipeline.append({"$rerank": {
            "query": {"text": query_text},
            "path": ["text"],
            "model": config.RERANK_MODEL,
            "numDocsToRerank": config.RERANK_RETRIEVE_K,
        }})
    pipeline += [{"$limit": k}, {"$project": {"doc_id": 1}}]
    start = time.time()
    ids = [d["doc_id"] for d in coll.aggregate(pipeline)]
    return ids, time.time() - start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=config.BEIR_DATASETS, required=True)
    ap.add_argument("--sku", required=True)
    args = ap.parse_args()

    coll = core.get_collection(f"beir_{args.dataset}")
    qcoll = core.get_collection(f"beir_{args.dataset}_queries")
    queries = list(qcoll.find({}, {"query_id": 1, "text": 1, "embedding": 1,
                                   "qrels": 1}))
    print(f"[rerank] {args.dataset}: {len(queries)} labeled queries")

    # Measure the floor and thread it into provenance: without net_floor_ms the
    # writer stamps *.UNSOUND-LATENCY and plots.load() blanks the latency column.
    floor = core.measure_floor()
    rows = []
    for with_rerank in (False, True):
        prov = core.provenance("vidx_beir",
                               arm=f"C_rerank_{'on' if with_rerank else 'off'}",
                               sku=args.sku, net_floor_ms=floor,
                               coll=coll, quant_key="rerank",
                               enn_source_index="vidx_beir")
        ndcgs, recalls, times = [], [], []
        for q in queries:
            ids, t = retrieve(coll, q["embedding"], config.RERANK_FINAL_K,
                              with_rerank, q["text"])
            qrels = {k: int(v) for k, v in q["qrels"].items()}
            ndcgs.append(ndcg_at_k(ids, qrels, config.RERANK_FINAL_K))
            r = recall_at_k(ids, qrels, config.RERANK_FINAL_K)
            if r is not None:
                recalls.append(r)
            times.append(t)
        label = "with_rerank" if with_rerank else "no_rerank"
        rows.append({
            "Test Case": f"rerank.{args.dataset}.{label}.k{config.RERANK_FINAL_K}",
            "Dimensions": config.DIMS,
            "Limit": config.RERANK_FINAL_K,
            "numCandidates": config.RERANK_RETRIEVE_K * 10,
            "Concurrent Requests": 1,
            "Num Test Queries": len(queries),
            # Dataset in Filter Type (it IS the slice selector for this arm) so
            # plots can facet without parsing Test Case strings; ndcg10 in its own
            # CSV column — burying it in the Test Case label meant write_results
            # never carried the number (found 2026-10-05 rendering the figure).
            "Filter Type": args.dataset,
            "ndcg10": float(np.mean(ndcgs)),
            "mrr": None,
            "mechanism": label,
            # Recall column carries recall@10 vs qrels.
            "Recall": float(np.mean(recalls)) * 100,
            "Mean Latency (ms)": float(np.mean(times)) * 1000,
            "p99 Latency": float(np.percentile(times, 99)) * 1000,
            "QPS": len(queries) / float(np.sum(times)),
            **prov,
        })
        print(f"[rerank] {label}: NDCG@10={np.mean(ndcgs):.4f} "
              f"recall@10={np.mean(recalls):.4f} mean={np.mean(times)*1000:.1f}ms")

    core.write_results(rows, f"armC_rerank_{args.dataset}_{args.sku}.csv")


if __name__ == "__main__":
    main()
