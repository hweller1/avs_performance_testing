# Gen 2 methodology

This document describes how the second-generation MongoDB Vector Search benchmark was
measured: what was run, on what, how each number is produced, and what the numbers do and
don't mean. The results are published on the
[MongoDB Vector Search benchmark pages](https://www.mongodb.com/docs/vector-search/benchmark/).
This repository holds the code and the record of how they were produced.

If you only read one section, read [How to read the numbers](#how-to-read-the-numbers).

## Principles

1. **Each metric is its own measurement.** Recall, latency and throughput come from separate
   runs designed for that metric. A chart that pairs recall with latency uses the same
   queries and settings for both, but QPS and p99 are never derived from each other.
2. **Latency is measured at the client.** Every latency number is wall-clock time seen by
   the application, including the network round trip and reading the full result set. The
   client runs in the same cloud region and availability zone as the cluster, and the
   network floor is measured and gated on every run (see [Client](#client)).
3. **Gaps stay gaps.** If a configuration wasn't measured, the results say so. Nothing is
   interpolated, back-filled from an older run, or mixed across server builds.
4. **Every published number passes automated checks first.** Sample counts, failed queries,
   the network floor and server build are checked before a result is exported.

## Environment

### Cluster

| | |
|---|---|
| Deployment | MongoDB Atlas, AWS `us-east-1` |
| Base cluster | M50 replica set |
| Search Nodes | 2 x S80 High-CPU (NVMe) dedicated Search Nodes |
| MongoDB version | 9.0.7 |
| Search version (mongot) | Pre-release build (see [Release state](#release-state-of-measured-features)) |
| Index parameters | Defaults. No HNSW graph parameters were tuned |
| Similarity | Cosine |

The sharding tests use a three-shard cluster with roughly three times the Search Node
hardware of the cluster above. Every sharded vs unsharded comparison states this.

### Release state of measured features

> **Draft. Confirm before publication:** the production state of native scalar-quantized
> scoring, and the release that ships bulk scoring for exact search.

Results are only comparable when every number comes from the same build, so each run
records the exact MongoDB and Search (mongot) versions it measured. The Search version is
read from the cluster itself before any timed run. It is not taken from a label, and a
result from a different build is rejected rather than mixed in.

Results were measured on MongoDB 9.0.7 with a pre-release mongot build. The measured build
includes these performance features:

| Feature | What it does | State in the measured build |
|---|---|---|
| Optimized document lookup after vector search | After `$vectorSearch` returns matching `_id`s, the server reuses one lookup plan and fetches the full documents in batches of up to 100 instead of one at a time. See [Optimizing Document Lookup](https://www.mongodb.com/company/blog/engineering/optimizing-document-lookup-making-atlas-search-vector-search-up-to-5x-faster) | On by default in MongoDB 9.0.7 |
| Native scalar-quantized scoring | Scores scalar-quantized vectors with CPU-specific native code instead of the default Java implementation | Enabled in the measured build. *Confirm the production default before publication* |
| Bulk scoring for exact search | Scores the collection's vectors in bulk during exact search (`exact: true` and flat indexes) | Included in the pre-release build measured here; ships in an upcoming MongoDB Search release |

Each run reads the build and feature state from every cluster (`results/run3/build_probe_*.json`)
and refuses to measure if they disagree between clusters.

| Run | MongoDB | Search (mongot) | Measured |
|---|---|---|---|
| Gen 2, run 3 | 9.0.7 | Pre-release build | November 2026 |

### Client

| | |
|---|---|
| Instance | AWS EC2 `m6i.4xlarge` (16 vCPU, 61 GiB), `us-east-1a` |
| Driver | PyMongo |
| Network floor | Measured before every run as the round-trip time of a trivial command. **Gate: p50 at or below 3 ms.** Measured: 0.3 to 0.6 ms |

The client placement matters more than it looks. A client in a neighbouring region adds
roughly 15 to 20 ms to every query. At single-digit-millisecond query times, that would make
the network most of the number being published.

## Data

### Main corpus: 15.3M items

- **Source:** item metadata from the
  [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
  dataset. **15,313,970 items** that have both a title and a description.
- **Embedding:** `"Item: Title: <title> Description: <description>"` embedded with
  **`voyage-3.5`** at 2048 dimensions, stored as float32 `binData` vectors.
  `save_voyage_embeddings.py` in this repository produced it. *(The gen-1 documentation named
  `voyage-3-large`. The corpus was always `voyage-3.5`, matching that script.)*

### Derived collections

All of these are copies. The main corpus is never modified.

| Collection | How it is derived | Used by |
|---|---|---|
| **Multi-dimensional, 5.5M items** | Each 2048d vector truncated to its first 1024, 512 and 256 dimensions and renormalized (Matryoshka truncation), stored as separate fields. Gen 1 sliced the vectors with a view; under cosine similarity the rankings are identical | Dimensionality |
| **int8 ingestion** | Each float32 vector quantized to int8 with per-vector symmetric scaling (`scale = 127 / max(abs(v))`, round, clip to ±127) and stored as int8 `binData`. Queries use the same transform | int8 and int8 + binary quantization arms |
| **Collection-size series** | Independent uniform random samples of the corpus at 1k, 3k, 10k, 30k, 100k, 300k and 1M items, each a physical collection with its own indexes | Exact search |
| **Range-sharded copy** | The corpus, sharded on the filter field with chunks pinned to one contiguous range per shard | Sharding |

### Quality corpus

- **[BEIR scifact](https://github.com/beir-cellar/beir)**: 5,183 documents, 300 test queries,
  human relevance judgments.
- Embedded with **`voyage-3.5-lite`**. These results compare retrieval strategies (lexical,
  vector, hybrid, reranked) with each other, not embedding models.

## Queries

- **950 shopper-style search queries** (for example *"handmade ceramic mugs for sale"*),
  embedded with `voyage-3.5` as queries. This replaces gen 1's 50 queries.
- **Why 950:** with 50 queries, p99 is effectively the slowest single query, the same few
  hundred result documents stay cached, and recall moves by several points from run to run.
  With 950 queries and three passes, each latency point has 2,850 samples and run-to-run
  recall noise drops below one point.
- Query order is shuffled on every pass.

## Recall

**Recall@k = |approximate top-k ∩ exact top-k| / k**, matched on document `_id`.

- **Ground truth** is computed by exhaustive scan over the same collection, in the same vector
  representation the index stores: float32 for the scalar and binary arms, int8 for the int8
  arms. So recall measures what the approximate search loses relative to exact search on the
  same vectors. It does not include the loss from quantizing the vectors in the first place.
- **One ground-truth set per filter level.** Filtered recall is measured against the exact
  top-k *among documents that pass the filter*.
- **Recall is the mean over 950 queries, averaged over three passes.**
- Gen 1 matched on product title and de-duplicated titles first. Duplicate titles are common
  in this corpus, which inflated recall. Gen 2 matches on `_id`.

**Recall against exact search is not relevance.** A system can retrieve exactly the true
nearest neighbours and still return unhelpful results if the embedding model is a poor fit.
Relevance against human judgments is measured separately ([test 8](TESTS.md#8-hybrid-search-and-reranking))
and the two never share an axis.

## Latency

- **What is timed:** from sending the aggregation to having drained every result document,
  measured at the client.
- **Serial:** one query in flight at a time, so latency reflects one query's cost rather than
  queueing.
- **Warm-up:** before each timed cell, one untimed pass over all queries at *that cell's*
  `numCandidates`. Warming at a narrow setting and then measuring wider ones makes the wide
  settings look slower than they are.
- **Reported:** p50, p95, p99 and mean. **n is stated on every chart.**
- Every query projects out the embedding field, so result size doesn't include vectors.

## Throughput (QPS)

- **Concurrency ladder:** 1, 10, 25, 50 and 100 queries in flight from one client process,
  each held for 30 seconds of sustained load.
- **Peak QPS = the highest sustained rate observed across the ladder.** This is a lower bound
  on what the cluster can serve. The search for a ceiling stops at the top of the ladder.
- **One client process saturates near 2,500 QPS.** That is the client's limit, not the
  cluster's. Measure with several client processes before you conclude that the cluster is
  the limit. The harness includes multi-client scripts; the published results use one client.
- **Never charted:** "QPS" computed as 1,000 / mean serial latency. That is latency restated,
  not throughput.
- p99 is reported at each load level, because peak QPS at a 300 ms p99 is not the same
  operating point as at 10 ms.

## Query and index configuration

```javascript
// Index (per arm: quantization is "scalar", "binary", or omitted)
{
  "fields": [
    { "type": "vector", "path": "vector", "numDimensions": 2048,
      "similarity": "cosine", "quantization": "binary" },
    { "type": "filter", "path": "highCardinalityCategoryInt" }
    // ...other filter fields
  ]
}

// Query
[
  { "$vectorSearch": {
      "index": "<index>", "path": "vector",
      "queryVector": <2048 floats>,     // int8 binData for the int8 arms
      "numCandidates": <grid value>,
      "limit": 10,                      // or 100
      "filter": { ... }                 // filtering tests only
  } },
  { "$project": { "vector": 0 } }
]
```

- **`returnStoredSource` is off** in every published result.
- **`numCandidates` grid:** 20, 50, 100, 200, 400, 1,000, 2,000, 4,000, 10,000 at limit 10;
  200, 500, 1,000, 2,000, 4,000, 10,000 at limit 100.
- **Binary quantization rescores automatically** with full-fidelity vectors. The benchmark
  adds no rescoring of its own.

## How to read the numbers

- **Recall and latency at a given `numCandidates` describe one operating point.** Pick the
  recall you need first, then read latency and throughput at the `numCandidates` that gets
  you there.
- **Throughput tests run at stated recall levels**, which are not always the 90 to 95% used
  elsewhere. Each throughput result states its `numCandidates` and the recall it corresponds to.
- **Peak QPS is a lower bound** and comes with a p99 at that load.
- **p99 from 100 samples or fewer is close to the maximum** and is labelled that way.
- **Sharded results carry about three times the Search Node hardware** of the unsharded results.
- **These are one dataset and one hardware configuration.** Run the scripts on a sample of
  your own data before sizing a deployment.

## Not measured in gen 2

- Search performance **while data is being written**. Every test is read-only.
- **Multi-client saturation and sharded scale-out.** The harness can run them
  (`scripts/saturation_clients.sh`, `scripts/scale_out_clients.sh`); they aren't part of the
  published results.
- Search Node **count** scaling on an unsharded cluster.
- Relevance on corpora other than scifact.
