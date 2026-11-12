# MongoDB Vector Search benchmark: gen 2

Gen 2 re-runs the public [MongoDB Vector Search benchmark](https://www.mongodb.com/docs/vector-search/benchmark/)
on MongoDB 9.0 and extends it to exact search and to hybrid search and reranking.

- **[METHODOLOGY.md](METHODOLOGY.md)**: environment, data, queries, and how recall, latency and
  throughput are measured. Start here.
- **[TESTS.md](TESTS.md)**: what each test runs and what question it answers.
- **[harness/](harness/README.md)**: the code that produced every number, and how to run it.
- **[results/](results/)**: per-run data. `points.csv` in each run is the single file every figure is drawn from.
- **[figures/](figures/)**: the published figures, regenerated from `points.csv`.

The gen-1 scripts in the repository root are unchanged. They are the record of the 2025
benchmark, and the published 2025 results came from them.

## What changed from gen 1

| | Gen 1 (2025) | Gen 2 (2026) |
|---|---|---|
| Server | Not recorded | MongoDB 9.0.7, pre-release mongot build |
| Embedding model | Documented as `voyage-3-large`; actually `voyage-3.5` | `voyage-3.5` (same corpus) |
| Queries | 50 | 950 shopper-style queries; p99 from 2,850 samples per point |
| Recall matched on | Product title, de-duplicated | Document `_id` |
| Ground truth | Float exact search | Exact search in the index's own vector representation (float32 or int8), one set per filter level |
| Network floor | Not reported | Measured every run; gated at p50 ≤ 3 ms (measured 0.3 to 0.6 ms) |
| Throughput | Concurrency 1, 10, 100 | Ladder 1, 10, 25, 50, 100 requests in flight from one client process |
| Filtering | One category filter (selectivity misstated as ~3%; measured 1.74%) | Five levels from 50% to 99.9% of the corpus excluded |
| Sharding | `_id` shard key, concurrency 10 and 100 | Three shards on a hashed `_id` vs unsharded: recall, p99 and peak QPS across `numCandidates` |
| Quantization arms | Scalar, binary | Scalar, binary |
| New factors | — | Exact search, hybrid search + rerank |
| Figures | Static images | Generated from one data file; no hand-edited charts |

## Status

| Run | MongoDB | Search (mongot) | Measured | Data |
|---|---|---|---|---|
| Run 3 | 9.0.7 | Pre-release build ([release state](METHODOLOGY.md#release-state-of-measured-features)) | November 2026 | [results/run3](results/run3/) |

Each published result states the server and Search versions it was measured on. Results from
different builds are never mixed on one page.
