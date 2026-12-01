"""
IR metrics against relevance judgments, following a standard BEIR + qrels evaluation
(src/lib_metrics.py) so our numbers line up with the internal Retrieval Evaluation
methodology rather than inventing a parallel one.

Accepts qrels as a set (binary) or dict (graded, scores >= 1 mean relevant).

NOTE ON THE WORD "RECALL". This module measures retrieval *quality* — what fraction
of the documents a human judged relevant did we return. The benchmark's other recall
number measures index *approximation* — what fraction of the true nearest neighbors
did ANN return. Same word, different reference point. Never put them on one chart.
"""
from __future__ import annotations

import math
from typing import Mapping


def _rel_set(qrels) -> set:
    if isinstance(qrels, Mapping):
        return {d for d, s in qrels.items() if s and int(s) > 0}
    return set(qrels)


def _graded(qrels, doc_id) -> int:
    if isinstance(qrels, Mapping):
        return max(0, int(qrels.get(doc_id, 0) or 0))
    return 1 if doc_id in qrels else 0


def precision_at_k(ranked, qrels, k) -> float:
    if k <= 0:
        return 0.0
    rel = _rel_set(qrels)
    return sum(1 for d in ranked[:k] if d in rel) / k


def recall_at_k(ranked, qrels, k) -> float:
    rel = _rel_set(qrels)
    if not rel:
        return 0.0
    return len(set(ranked[:k]) & rel) / len(rel)


def average_precision(ranked, qrels) -> float:
    rel = _rel_set(qrels)
    if not rel:
        return 0.0
    hits, cum = 0, 0.0
    for rank, d in enumerate(ranked, 1):
        if d in rel:
            hits += 1
            cum += hits / rank
    return cum / len(rel)


def reciprocal_rank(ranked, qrels) -> float:
    rel = _rel_set(qrels)
    for rank, d in enumerate(ranked, 1):
        if d in rel:
            return 1.0 / rank
    return 0.0


def dcg_at_k(ranked, qrels, k) -> float:
    return sum(_graded(qrels, d) / math.log2(rank + 1)
               for rank, d in enumerate(ranked[:k], 1))


def ndcg_at_k(ranked, qrels, k) -> float:
    ideal = sorted((_graded(qrels, d) for d in _rel_set(qrels)), reverse=True)[:k]
    idcg = sum(g / math.log2(rank + 1) for rank, g in enumerate(ideal, 1))
    return dcg_at_k(ranked, qrels, k) / idcg if idcg > 0 else 0.0


def all_metrics(ranked, qrels, k=10) -> dict:
    return {
        f"NDCG@{k}": ndcg_at_k(ranked, qrels, k),
        f"Recall@{k}": recall_at_k(ranked, qrels, k),
        f"Precision@{k}": precision_at_k(ranked, qrels, k),
        "MAP": average_precision(ranked, qrels),
        "MRR": reciprocal_rank(ranked, qrels),
    }
