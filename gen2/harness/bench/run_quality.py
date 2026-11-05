"""Run-2 retrieval quality on a BEIR dataset: lexical, vector, hybrid, + $rerank variants.

One runner, one code path, one metric implementation (bench.metrics.all_metrics) for every
system -- the previous pieces came from different runners on different days, and the rerank
runner never computed MAP or MRR.

Alpha selection: 2-FOLD CROSS-VALIDATION over the judged queries. Alpha is chosen on one half
and the hybrid score is reported on the OTHER half (then the two held-out halves are pooled).
Choosing alpha on the same queries it is scored on is tuning on the test set, which flatters
hybrid; the spec's proper fix (select on train/dev qrels) needs new BEIR query embeddings, and
the legacy Voyage endpoint is rate-limited to 3 RPM here. CV removes the optimism without them.

Rerank is run at two depths: numDocsToRerank = limit (10, the spec: it can only REORDER the
top-10, so Recall@10 is unchanged by construction) and 50 (it can pull relevant documents up
from below the cut, which is how rerank is normally used).

  AVS_BENCH_URI="$AVS_V3_URI_BINSCALAR" python -m bench.run_quality --dataset scifact
"""
import argparse
import statistics
import time

import numpy as np

import config
from bench import core, metrics
from bench.run_relevance import K, RETRIEVE, hybrid_pipeline, lexical_pipeline, vector_pipeline

ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DEPTHS = [10, 50]
MODELS = ["rerank-3", "rerank-2.5"]


def rerank_stage(text, depth, model):
    return {"$rerank": {"query": {"text": text}, "path": ["text"], "model": model,
                        "numDocsToRerank": depth}}


def run(coll, q, pipe):
    t0 = time.time()
    ranked = [d.get("doc_id") for d in coll.aggregate(pipe + [{"$limit": K}, {"$project": {"doc_id": 1}}])]
    return metrics.all_metrics(ranked, q["qrels"], K), (time.time() - t0) * 1000


def pick_model(coll, q):
    """Use rerank-3 if the project serves it, else fall back, and RECORD which."""
    for m in MODELS:
        try:
            run(coll, q, vector_pipeline(q["embedding"], RETRIEVE) + [rerank_stage(q["text"], 10, m)])
            return m
        except Exception as e:
            print(f"[quality] model {m} unavailable: {type(e).__name__}: {str(e)[:100]}", flush=True)
    raise SystemExit("[quality] no rerank model works -- is Native Reranking enabled on the project?")


def agg(per):
    return {k: statistics.mean(m[k] for m, _ in per) for k in per[0][0]} | {
        "mean_ms": statistics.mean(t for _, t in per)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--text-index", default="sidx_beir_text")
    ap.add_argument("--sku", default="s80-highcpu")
    args = ap.parse_args()
    coll = core.get_collection(f"beir_{args.dataset}")
    qs = list(core.get_collection(f"beir_{args.dataset}_queries").find(
        {}, {"query_id": 1, "text": 1, "embedding": 1, "qrels": 1}))
    print(f"[quality] {args.dataset}: {len(qs)} judged queries, {coll.estimated_document_count():,} docs", flush=True)
    model = pick_model(coll, qs[0])
    print(f"[quality] rerank model: {model}", flush=True)

    per = {}      # system -> list[(metrics, ms)] aligned with qs
    per["lexical"] = [run(coll, q, lexical_pipeline(q["text"], args.text_index, RETRIEVE)) for q in qs]
    per["vector"] = [run(coll, q, vector_pipeline(q["embedding"], RETRIEVE)) for q in qs]
    for a in ALPHAS:
        per[f"hybrid a={a}"] = [run(coll, q, hybrid_pipeline(q["text"], q["embedding"], a, args.text_index, RETRIEVE))
                                for q in qs]
        print(f"  hybrid a={a}: NDCG@10 {agg(per[f'hybrid a={a}'])['NDCG@10']:.4f}", flush=True)

    # 2-fold CV for alpha.
    folds = [[i for i in range(len(qs)) if i % 2 == f] for f in (0, 1)]
    chosen = {}
    for f in (0, 1):
        train = folds[f]
        best = max(ALPHAS, key=lambda a: statistics.mean(per[f"hybrid a={a}"][i][0]["NDCG@10"] for i in train))
        for i in folds[1 - f]:
            chosen[i] = best
        print(f"[quality] fold {f}: alpha chosen on {len(train)} queries = {best}  "
              f"-> applied to the other {len(folds[1-f])}", flush=True)
    per["hybrid (cv alpha)"] = [per[f"hybrid a={chosen[i]}"][i] for i in range(len(qs))]

    for depth in DEPTHS:
        per[f"vector + rerank @{depth}"] = [
            run(coll, q, vector_pipeline(q["embedding"], RETRIEVE) + [rerank_stage(q["text"], depth, model)])
            for q in qs]
        print(f"  vector + rerank @{depth}: NDCG@10 {agg(per[f'vector + rerank @{depth}'])['NDCG@10']:.4f}", flush=True)
        try:
            per[f"hybrid + rerank @{depth}"] = [
                run(coll, q, hybrid_pipeline(q["text"], q["embedding"], chosen[i], args.text_index, RETRIEVE)
                    + [rerank_stage(q["text"], depth, model)]) for i, q in enumerate(qs)]
            print(f"  hybrid + rerank @{depth}: NDCG@10 {agg(per[f'hybrid + rerank @{depth}'])['NDCG@10']:.4f}", flush=True)
        except Exception as e:
            print(f"[quality] hybrid + $rerank @{depth} FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)

    floor = core.measure_floor()
    rows = []
    for label, p in per.items():
        r = agg(p)
        alpha = float(label.split("a=")[1]) if "a=" in label else None
        rows.append({
            "Test Case": f"quality.{args.dataset}.{label}", "Dimensions": config.DIMS, "Limit": K,
            "Concurrent Requests": 1, "Num Test Queries": len(qs), "Filter Type": args.dataset,
            "Recall": r[f"Recall@{K}"] * 100, "ndcg10": r["NDCG@10"], "map": r["MAP"], "mrr": r["MRR"],
            "precision10": r[f"Precision@{K}"], "alpha": alpha, "mode": label,
            "mechanism": model if "rerank" in label else "",
            "Mean Latency (ms)": r["mean_ms"],
            **core.provenance("vidx_beir", arm=f"Q_{label}", sku=args.sku, net_floor_ms=floor,
                              coll=coll, quant_key="quality", enn_source_index="vidx_beir"),
        })
    cv = {a: sum(1 for v in chosen.values() if v == a) for a in sorted(set(chosen.values()))}
    print(f"[quality] CV alpha usage: {cv}", flush=True)
    core.write_results(rows, f"quality_{args.dataset}_{args.sku}_{rows[0]['run_date']}.csv")


if __name__ == "__main__":
    main()
