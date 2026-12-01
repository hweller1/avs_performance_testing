"""
Derive per-dimension query embeddings from the cached 2048d set by truncation.

Upstream generated these with `output_dimension=dim` on a Matryoshka model. For
those models that parameter IS truncate-then-renormalize — verified against
voyage-3.5-lite at 512 and 256 dims with cos = 1.00000000 and max elementwise
difference ~1e-8 — so the queries can be derived rather than re-embedded.

Writes {dim}_query_embeddings_{model}.csv alongside the existing 2048d cache.

  python -m bench.derive_multidim_queries
"""
import csv

import numpy as np

import config
from bench import core

DIMS = [1024, 512, 256]


def main():
    base = np.asarray(core.query_embeddings(), dtype=np.float64)
    n = np.linalg.norm(base, axis=1)
    print(f"source: {base.shape[0]} queries x {base.shape[1]}d, "
          f"L2 mean {n.mean():.6f} (unit-normalized: {abs(n.mean()-1) < 1e-6})")
    for d in DIMS:
        t = base[:, :d]
        t = t / np.linalg.norm(t, axis=1, keepdims=True)
        path = config.ROOT / f"{d}_query_embeddings_{config.QUERY_MODEL}.csv"
        with open(path, "w", newline="") as f:
            csv.writer(f).writerows(t.tolist())
        print(f"wrote {path.name}: {t.shape[0]} x {t.shape[1]}, "
              f"L2 {np.linalg.norm(t, axis=1).mean():.6f}")


if __name__ == "__main__":
    main()
