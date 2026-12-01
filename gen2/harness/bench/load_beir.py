"""
Load a small BEIR subset (corpus + queries + qrels) into Atlas for the rerank arm,
embedding with BEIR_MODEL (default voyage-3.5-lite).

Embeddings verified deterministic (cos(repeat)=1.0000) and semantically sane
(dog/puppy 0.755, dog/diesel 0.342). State the model wherever these numbers
appear: this arm is a RELATIVE comparison of lexical vs vector vs fusion on one
model, not a statement about model quality.

Creates:
  vector-test.beir_<name>          {doc_id, title, text, embedding(binData)}
  vector-test.beir_<name>_queries  {query_id, text, embedding, qrels:{doc_id: rel}}
plus a scalar-quantized vector index `vidx_beir` on beir_<name>.

Usage: python -m bench.load_beir --dataset scifact
"""
import argparse
import time

from bson.binary import Binary, BinaryVectorDtype
from datasets import load_dataset

import config
from bench import core

# 8 docs ≈ ~2K tokens on scifact-size abstracts. Measured 2026-10-04: even
# 32-doc batches (~8K tokens) 429 on the Voyage AI API's 10K TPM free-tier cap
# on EVERY attempt, so no retry budget survives — only small enough batches do.
BATCH = 8
import os
BEIR_MODEL = os.environ.get("AVS_BEIR_MODEL", "voyage-3.5-lite")


def embed_batches(_unused, texts):
    """Embed through bench/embed_client.py (raw HTTP, no SDK dependency).

    Guards the output: a batch whose vectors are all-zero or mutually orthogonal
    means the endpoint is serving a broken model, which it silently does for
    several of them. Failing here is far cheaper than discovering it after a full
    load and a relevance run.
    """
    import numpy as np
    from bench import embed_client
    out = []
    # Voyage AI API free tier: 3 requests/min and 10K tokens/min (429 otherwise,
    # and embed_client's retry budget dies mid-corpus). Pace BELOW the limit and
    # keep a deep retry budget; a corpus load takes hours throttled but finishes.
    import time as _time
    for i in range(0, len(texts), BATCH):
        if i:
            _time.sleep(25)
        batch = texts[i:i + BATCH]
        vecs, _ = embed_client.embed(batch, model=BEIR_MODEL, dims=config.DIMS,
                                     input_type="document", max_retries=30)
        a = np.asarray(vecs, dtype=np.float64)
        norms = np.linalg.norm(a, axis=1)
        if not np.all(norms > 1e-9):
            raise SystemExit(f"[beir] {BEIR_MODEL} returned zero vectors — the "
                             f"endpoint does not serve this model correctly")
        if len(a) > 4:
            u = a / norms[:, None]
            off = u[:5] @ u[:5].T
            spread = float(np.abs(off[np.triu_indices(5, 1)]).mean())
            if spread < 0.05:
                raise SystemExit(
                    f"[beir] {BEIR_MODEL} vectors are mutually orthogonal "
                    f"(mean |cos| {spread:.4f}) — that is random output, not "
                    f"embeddings. Refusing to load.")
        out += [list(map(float, v)) for v in vecs]
        if (i // BATCH) % 10 == 0:
            print(f"[embed] {min(i + BATCH, len(texts))}/{len(texts)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=config.BEIR_DATASETS, required=True)
    args = ap.parse_args()
    name = args.dataset
    vo = None   # embedding goes through bench/embed_client, not the SDK
    corpus = load_dataset(f"BeIR/{name}", "corpus", split="corpus")
    queries = load_dataset(f"BeIR/{name}", "queries", split="queries")
    qrels = load_dataset(f"BeIR/{name}-qrels", split="test")

    # qrels: query-id -> {corpus-id: score}
    rel = {}
    for row in qrels:
        rel.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = row["score"]
    test_qids = set(rel)
    queries = [q for q in queries if str(q["_id"]) in test_qids]
    print(f"[load] {name}: {len(corpus)} docs, {len(queries)} test queries")

    doc_texts = [f"{d['title']} {d['text']}".strip() for d in corpus]
    doc_embs = embed_batches(vo, doc_texts)
    coll = core.get_collection(f"beir_{name}")
    coll.drop()
    coll.insert_many([
        {"doc_id": str(d["_id"]), "title": d["title"], "text": d["text"],
         "embedding": Binary.from_vector(e, BinaryVectorDtype.FLOAT32)}
        for d, e in zip(corpus, doc_embs)
    ])

    q_embs = embed_batches(vo, [q["text"] for q in queries])
    qcoll = core.get_collection(f"beir_{name}_queries")
    qcoll.drop()
    qcoll.insert_many([
        {"query_id": str(q["_id"]), "text": q["text"],
         "embedding": e, "qrels": rel[str(q["_id"])]}
        for q, e in zip(queries, q_embs)
    ])

    coll.create_search_index({
        "name": "vidx_beir",
        "type": "vectorSearch",
        "definition": {
            "fields": [{"type": "vector", "path": "embedding",
                        "numDimensions": config.DIMS, "similarity": config.SIMILARITY,
                        "quantization": "scalar"}],
            "storedSource": {"include": ["doc_id", "title", "text"]},
        },
    })
    coll.create_search_index({
        "name": "sidx_beir_text", "type": "search",
        "definition": {"mappings": {"dynamic": False, "fields": {
            "title": {"type": "string"}, "text": {"type": "string"}}}},
    })
    print(f"[load] {name} loaded; vidx_beir + sidx_beir_text building")


if __name__ == "__main__":
    main()
