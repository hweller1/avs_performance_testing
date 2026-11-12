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
| 5 | [Sharding](#5-sharding) | When does sharding raise throughput, and when does it cost throughput? |
| 6 | [storedSource](#6-storedsource) | What does returning stored fields from the search index save? |
| 7 | [Exact search](#7-exact-search) | Up to what collection size is exact search a reasonable choice? |
| 8 | [Hybrid search and reranking](#8-hybrid-search-and-reranking) | How much do fusion and reranking improve relevance? |

> **Published in the run-3 results:** tests 1, 2, 3 (scalar and binary), 4 (single-client ladder),
> 5 (three shards on a hashed `_id` vs unsharded), 7 and 8. The harness also defines
> `storedSource` (6), the int8 ingestion arms, multi-client saturation and sharded scale-out.
> They can be run, but they aren't part of the published results.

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
| Arms | Scalar, binary, int8 ingestion, int8 ingestion + binary quantization |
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
| Saturation | 1, 4, 8 synchronized client processes, 100 in flight each; QPS summed |
| Metrics | Peak sustained QPS; p99 at each load level |

## 5. Sharding

| | |
|---|---|
| Configurations | Unsharded replica set · 3 shards, hashed `_id` key · 3 shards, range key on `highCardinalityCategoryInt` (one contiguous key range per shard) |
| Hardware | The sharded cluster has about **3x the Search Node hardware** of the unsharded one |
| Arm | Binary quantization, limit 10 |
| Scenarios | No filter · `<= 3333` (33% of the corpus, on one shard of the range-sharded copy) · `<= 6667` (67%, two shards) · `== 5000` (about 0.01%) |
| Grid | `numCandidates` 50 and 1,000. These correspond to about 70% and 97% recall in test 1 |
| Load | 1, 4, 8, 12, 16 synchronized client processes, 100 in flight each |
| Metrics | Peak QPS; p99. Recall was not measured in this test |

Every configuration uses the same filters at the same selectivity. Only data placement differs.

## 6. storedSource

| | |
|---|---|
| Comparison | `returnStoredSource: true` (fields returned from the search index) vs `false` (documents fetched from the database) |
| Index | `storedSource` includes the fields the query returns |
| Arms | Scalar and binary quantization |
| Grid | `numCandidates` sweep at limit 10 and 100; limit sweep 10 / 25 / 50 / 100 at `numCandidates` = 10 x limit |
| Run order | On and off legs **interleaved** (on, off, on, off) on the same index, so warm-up order can't favour either |
| Metrics | Recall (unchanged by design); serial p95 / p99; peak QPS (single client process) |

`returnStoredSource` can't be used inside `$rankFusion` or `$scoreFusion` input pipelines, so
this result doesn't apply to hybrid search.

## 7. Exact search

| | |
|---|---|
| Collections | Physical collections at 1k, 3k, 10k, 30k, 100k, 300k and 1M items, plus the 15.3M corpus |
| Arms | Flat index (unquantized) · HNSW index with `exact: true` · HNSW with approximate search |
| Queries | 100 per size (50 at 15.3M). p99 at this n sits near the maximum |
| Metrics | Serial p95 / p99 / mean; peak QPS |

Each size is a real collection with its own indexes. A filtered slice of the 15.3M
corpus would measure a filtered search against a 15.3M-document index, which is a different
thing from searching a small collection.

## 8. Hybrid search and reranking

| | |
|---|---|
| Corpus | BEIR scifact (5,183 documents, 300 test queries, human judgments), embedded with `voyage-3.5-lite` |
| Systems | Lexical (`$search`) · vector (`$vectorSearch`) · hybrid (`$rankFusion`, weighted) · vector + `$rerank` · hybrid + `$rerank` |
| Hybrid weight | Vector weight α from 0.1 to 0.9, chosen by **2-fold cross-validation**: chosen on one half of the queries, scored on the other |
| Reranker | `rerank-3`, at depths 10 (reorders the top 10 only) and 50 |
| Metrics | NDCG@10, MAP, MRR against human judgments |

These metrics measure relevance, not recall against exact search, and the two are never
plotted together.
