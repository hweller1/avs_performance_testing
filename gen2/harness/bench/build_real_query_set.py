"""Build the run-2 REAL query set: 950 shopper-style search phrases, embedded
with the corpus model on the legacy Voyage platform.

Why this exists: an earlier query set used corpus document vectors as queries. That
is a defensible fallback, but document vectors probe dense near-duplicate
neighbourhoods rather than how users actually search. These are real phrases embedded
with the corpus model through the Voyage AI API (verified 2026-10-02: L2 1.000000,
deterministic).

Decision 2026-10-02: this set REPLACES the corpus-derived set as the
only measured query corpus. No strata pooling, no side sets.

Usage:
  export AVS_EMBED_ENDPOINT=https://api.voyageai.com/v1/embeddings
  export VOYAGE_API_KEY=<Voyage AI API key>
  python -m bench.build_real_query_set

Batched at BATCH phrases per call with retry/backoff — the platform rate-limits
aggressively (429s observed on rapid single calls).
"""
import json
import time

import numpy as np

import config
from bench import embed_client

PREFIX = "query_set_real"
BATCH = 32          # small batches: rate limits bite, and a failed batch is cheap to redo
PHRASES_FILE = config.ROOT / "queries_run2.txt"


def main():
    phrases = [l.strip() for l in PHRASES_FILE.read_text().splitlines() if l.strip()]
    dupes = len(phrases) - len(set(phrases))
    if dupes:
        raise SystemExit(f"[qset-real] {dupes} duplicate phrases — fix the phrase file")
    print(f"[qset-real] {len(phrases)} phrases from {PHRASES_FILE.name}")

    if embed_client.ENDPOINT != "https://api.voyageai.com/v1/embeddings":
        raise SystemExit(
            f"[qset-real] refusing: endpoint is {embed_client.ENDPOINT}. This build "
            "must run against the Voyage AI API "
            "(AVS_EMBED_ENDPOINT=https://api.voyageai.com/v1/embeddings).")

    vecs = []
    t_tokens = 0
    t0 = time.time()
    for i in range(0, len(phrases), BATCH):
        chunk = phrases[i:i + BATCH]
        embs, tok = embed_client.embed(
            chunk, model=config.QUERY_MODEL, dims=config.DIMS, dtype="float",
            input_type="query", api_key=None, max_retries=8)
        # Zero-vector check: an endpoint can answer HTTP 200 with all-zero
        # vectors. A single zero row means the endpoint is broken — persisting
        # it would poison every downstream recall number invisibly.
        norms = np.linalg.norm(np.asarray(embs), axis=1)
        if float(norms.min()) < 0.9:
            raise SystemExit(
                f"[qset-real] zero/degenerate vectors in batch {i//BATCH} "
                f"(min L2 {norms.min():.4f}) — endpoint is returning noise; "
                "refusing to cache it.")
        vecs.extend(embs)
        t_tokens += tok
        done = i + len(chunk)
        rate = done / max(time.time() - t0, 1)
        print(f"[qset-real] {done}/{len(phrases)} embedded ({rate:.1f}/s, "
              f"ETA {(len(phrases)-done)/max(rate,.1)/60:.1f} min)", flush=True)

    arr = np.asarray(vecs, dtype=np.float32)
    # voyage-3.5 is unit-normalized; verify on OUR copy, never assume it.
    n = np.linalg.norm(arr, axis=1)
    print(f"[qset-real] L2 mean {n.mean():.6f} std {n.std():.6f} "
          f"min {n.min():.6f} max {n.max():.6f}")

    meta = {
        "stratum_note": "real shopper-style search phrases; the ONLY run-2 query "
                        "corpus (decision 2026-10-02). No corpus-derived queries, "
                        "no self-match exclusion (source_id always None).",
        "queries": [
            {"qid": f"real-{i}", "stratum": "real_queries", "source_id": None,
             "text": p}
            for i, p in enumerate(phrases)
        ],
        "endpoint": embed_client.ENDPOINT,
        "model": config.QUERY_MODEL, "dims": config.DIMS,
        "total_tokens": t_tokens,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    npy = config.ROOT / f"{PREFIX}_{config.QUERY_MODEL}_{config.DIMS}.npy"
    mjson = config.ROOT / f"{PREFIX}_{config.QUERY_MODEL}_{config.DIMS}.meta.json"
    np.save(npy, arr)
    mjson.write_text(json.dumps(meta))
    print(f"[qset-real] wrote {npy.name} ({arr.shape}) + {mjson.name} "
          f"({t_tokens:,} tokens)")


if __name__ == "__main__":
    main()
