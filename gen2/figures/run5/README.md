# Run 5 figures (December 2026)

Vector (SVG) figures from the December 2026 benchmark refresh: MongoDB 9.0.10,
15.3M documents x 2048d (voyage-3.5), storedSource off.

- `perf-recall-{p99,qps}-limit{10,100}.svg` — float32 vs scalar vs binary
  quantization across the numCandidates grid.
- `filtering-{recall,p99,qps}.svg` — scalar quantization on HNSW vs a flat
  index, limit 100, system-computed numCandidates, 0-99.9% of the corpus
  excluded (1% granularity between 90% and 99%).
- `exact-{unfiltered,filtered}-{p99,qps}.svg` — flat vs HNSW exact vs HNSW
  approximate on physical collections from 1k to 5M documents, unfiltered and
  with 95% of the corpus excluded.

Data: `gen2/results/run5/points.csv` (to be added with the harness update).
