# MongoDB Vector Search benchmark: gen 2

Gen 2 re-runs the public [MongoDB Vector Search benchmark](https://www.mongodb.com/docs/vector-search/benchmark/)
on MongoDB 9.0 and extends it to exact search, hybrid search and reranking, and `storedSource`.

- **[METHODOLOGY.md](METHODOLOGY.md)**: environment, data, queries, and how recall, latency and
  throughput are measured. Start here.
- **[TESTS.md](TESTS.md)**: what each test runs and what question it answers.

The gen-1 scripts in the repository root are unchanged. They are the record of the 2025
benchmark, and the published 2025 results came from them.

## What changed from gen 1

| | Gen 1 (2025) | Gen 2 (2026) |
|---|---|---|
| Server | Not recorded | MongoDB 9.0.4, mongot 1.76.0 |
| Embedding model | Documented as `voyage-3-large`; actually `voyage-3.5` | `voyage-3.5` (same corpus) |
| Queries | 50 | 950 shopper-style queries; p99 from 2,850 samples per point |
| Recall matched on | Product title, de-duplicated | Document `_id` |
| Ground truth | Float exact search | Exact search in the index's own vector representation (float32 or int8), one set per filter level |
| Network floor | Not reported | Measured every run; gated at p50 ≤ 3 ms (measured 0.3 to 0.6 ms) |
| Throughput | Concurrency 1, 10, 100 | Ladder 1 → 100 per client, plus up to 16 synchronized clients |
| Filtering | One category filter (selectivity misstated as ~3%; measured 1.74%) | Five levels from 50% to 99.9% of the corpus excluded |
| Sharding | `_id` shard key, concurrency 10 and 100 | Unsharded vs hashed vs range-on-filter-field, 1 to 16 clients |
| Quantization arms | Scalar, binary | Scalar, binary, int8 ingestion, int8 ingestion + binary |
| New factors | — | Exact search, hybrid + rerank, `storedSource` |
| Figures | Static images | Generated from one data file; no hand-edited charts |

## Status

Gen 2 measured the stack as of October 2026. Several scoring improvements have shipped or are in
progress since then, and gen 2 will be re-measured on a release that carries them. Each published
result states the server version it was measured on.
