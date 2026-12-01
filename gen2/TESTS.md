# Gen 2 tests

One section per benchmark factor. Shared settings (cluster, client, query set, recall
definition, warm-up and throughput ladder) are in [METHODOLOGY.md](METHODOLOGY.md). Every
test below uses the 15.3M corpus, limit 10 and 100, `returnStoredSource` off and default
index parameters unless it says otherwise.

| # | Factor | Question it answers |
|---|---|---|
| 1 | [Quantization: performance vs recall](#1-quantization-performance-vs-recall) | What latency and throughput does each quantization type cost at a given recall? |
| 2 | [Vector dimensionality](#2-vector-dimensionality) | How much recall do lower dimensions give up, and at what `numCandidates`? |
| 3 | [Filtering](#3-filtering) | How do recall and latency change as a filter excludes more of the corpus? |
| 4 | [Concurrency and throughput](#4-concurrency-and-throughput) | How much load can the cluster sustain, and where does it saturate? |
| 5 | [Sharding](#5-sharding) | How do recall, latency and throughput change on a sharded cluster? |
| 6 | [Exact search](#6-exact-search) | Up to what collection size is exact search a reasonable choice? |
| 7 | [Hybrid search and reranking](#7-hybrid-search-and-reranking) | How much do fusion and reranking improve relevance? |

---

## 1. Quantization: performance vs recall

| | |
|---|---|
| Arms | Scalar quantization (int8 in the index), binary quantization (1-bit in the index, with automatic full-fidelity rescoring) |
| Grid | `numCandidates`: 20 → 10,000 at limit 10; 200 → 10,000 at limit 100 |
| Metrics | Recall@k; serial p50 / p95 / p99 / mean (n = 2,850 per point); peak QPS from the ladder |
| Read it as | One curve per arm of latency against recall. Each point is a `numCandidates` value |

Scalar quantization doesn't rescore, so its recall levels off. Binary quantization rescores,
so its recall keeps rising with `numCandidates`, at a latency cost.

## 2. Vector dimensionality

| | |
|---|---|
| Corpus | 5.5M-item multi-dimensional collection at 256, 512, 1024 and 2048 dimensions (see [Data](METHODOLOGY.md#derived-collections)) |
| Arms | Scalar and binary quantization at each dimensionality |
| Grid | As in test 1 |
| Metrics | Recall@k (against exact search at the same dimensionality); serial p95 / p99 (n = 2,850) |

## 3. Filtering

| | |
|---|---|
| Filter | Range filter on `highCardinalityCategoryInt`, an integer field with 10,000 approximately uniform values |
| Levels | Share of the corpus **excluded**: 50%, 80%, 90%, 99%, 99.9% (`<= 5000, 2000, 1000, 100, 10`) |
| Measured matches | 7,658,971 · 3,064,460 · 1,531,324 · 152,723 · 15,218 documents |
| Arms | Scalar and binary quantization |
| Grid | `numCandidates` 100, limit 10 |
| Metrics | Recall@10 against filtered exact search; serial p99; peak QPS |

Filter levels are stated as the share excluded, following the
[VDBBench](https://github.com/zilliztech/VectorDBBench) convention. At the most selective
levels, few enough documents match that the engine scores them directly instead of
traversing the graph. That is why recall rises as the filter narrows.

## 4. Concurrency and throughput

| | |
|---|---|
| Arm | Scalar quantization |
| Cells | limit 10 / `numCandidates` 50 (85.5% recall); limit 100 / `numCandidates` 200 (93.3% recall) |
| Ladder | 1, 10, 25, 50, 100 in flight from one client process, 30 s per rung |
| Metrics | Peak sustained QPS; p99 at each load level |

## 5. Sharding

| | |
|---|---|
| Configurations | Unsharded replica set · 3 shards, hashed `_id` shard key |
| Hardware | The sharded cluster has about **3x the Search Node hardware** of the unsharded one |
| Arm | Binary quantization, limit 10 and 100, no filter |
| Grid | The `numCandidates` grid from test 1 |
| Load | Serial for recall and p99; the concurrency ladder from test 4 (one client process) for peak QPS |
| Metrics | Recall@k; serial p99; peak QPS |

Each shard returns its own `numCandidates` candidates, so at equal `numCandidates` the sharded
cluster examines about three times as many. Compare the two at equal recall.

## 6. Exact search

| | |
|---|---|
| Collections | Physical collections at 1k, 3k, 10k, 30k, 100k, 300k and 1M items, plus the 15.3M corpus |
| Arms | Flat index (unquantized) · HNSW index with `exact: true` · HNSW with approximate search |
| Queries | 100 per size (50 at 15.3M). p99 at this n sits near the maximum |
| Metrics | Serial p95 / p99 / mean; peak QPS |

Each size is a real collection with its own indexes. A filtered slice of the 15.3M
corpus would measure a filtered search against a 15.3M-document index, which is a different
thing from searching a small collection.

## 7. Hybrid search and reranking

| | |
|---|---|
| Corpus | BEIR scifact (5,183 documents, 300 test queries, human judgments), embedded with `voyage-3.5-lite` |
| Systems | Lexical (`$search`) · vector (`$vectorSearch`) · hybrid (`$rankFusion`, weighted) · vector + `$rerank` · hybrid + `$rerank` |
| Hybrid weight | Vector weight α from 0.1 to 0.9, chosen by **2-fold cross-validation**: chosen on one half of the queries, scored on the other |
| Reranker | `rerank-3`, at depths 10 (reorders the top 10 only) and 50 |
| Metrics | NDCG@10, MAP, MRR against human judgments |

These metrics measure relevance, not recall against exact search, and the two are never
plotted together.
