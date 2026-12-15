# Benchmark figures

Published figures from the gen-2 benchmark runs. SVGs are canonical (text stays
text at any zoom); PNGs are the same renders for Slack and other shares. Every
image is axes, axis labels, legend, and data point labels only — captions live
in the docs page.

## December 2026 refresh (MongoDB 9.0.10, 15.3M x 2048d voyage-3.5, storedSource off)

- `perf-recall-{p99,qps}-limit{10,100}.{svg,png}` — float32 vs scalar vs binary
  quantization across the numCandidates grid.
- `filtering-{recall,p99,qps}.{svg,png}` — scalar quantization on HNSW vs a
  flat index, limit 100, system-computed numCandidates, 0-99.9% of the corpus
  excluded (1% granularity between 90% and 99%).
- `exact-{unfiltered,filtered}-{p99,qps}.{svg,png}` — flat vs HNSW exact vs
  HNSW approximate on physical collections from 1k to 5M documents, unfiltered
  and with 95% of the corpus excluded.

## Run 3 (November 2026, MongoDB 9.0.7) — sections not re-measured in December

- `dimensionality__{recall_ann,p99_ms}.{png,svg}` — recall and latency at
  256/512/1024/2048 dimensions.
- `throughput__ladder__{p99_ms,qps_peak}.{png,svg}` — concurrency ladder.
- `sharding__{recall_ann,p99_ms,qps_peak}.{png,svg}` — 3 shards vs unsharded.
- `quality__rerank_depth=50__{ndcg10,map,mrr}.{png,svg}` — hybrid search and
  rerank quality on BEIR SciFact, rerank depth 50.

Earlier perf/recall, filtering, exact, and rerank depth-10 figures were removed:
the December set supersedes the first three, and depth 50 is the recommended
rerank configuration.

Data: `gen2/results/run3/points.csv` and `gen2/results/run5/points.csv` — the
figures render from these files and nothing else.
