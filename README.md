# avs_performance_testing

## Gen 2 (2026)

The 2026 refresh of the [MongoDB Vector Search benchmark](https://www.mongodb.com/docs/vector-search/benchmark/)
is documented in [`gen2/`](gen2/README.md): [methodology](gen2/METHODOLOGY.md),
[test definitions](gen2/TESTS.md), the [harness](gen2/harness/README.md) that produced every number,
and the [results](gen2/results/) and [figures](gen2/figures/) behind the published page.
The scripts below are the gen-1 (2025) record and are unchanged.

Run Atlas Vector Search under various conditions to assess performance. 

Configurable parameters include:
- Filtering
- numCandidates
- Limit
- Request concurrency

Future Improvements:
- Factor out test cases into a config file that can be passed to run.py via a CLI
- Implement Hybrid Search query pattern
- Measure horizontal scaling of search nodes
- storedSource for vector search
- 100M+ vector performance testing

## Official Benchmark

All test results provided in the [Atlas Vector Search Benchmark](https://www.mongodb.com/docs/atlas/atlas-vector-search/benchmark/) were produced using the scripts titled run_amazon_ecommerce_voyage_15m.py and run_amazon_ecommerce_voyage_multidim.py.

These run scripts use [this](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) dataset embedded with voyage-3.5 (the 2025 documentation named voyage-3-large in error) assessing scalar and binary quantized indexes produced using save_voyage_embeddings. The multidimensional script issues queries against an index with 4 different dimensionalities of that embedding model, produced by building a view that slices the original embeddings (detailed [here](https://www.mongodb.com/docs/atlas/atlas-vector-search/benchmark/overview/#vector-dimensionality)).


## Original scripts

Original run.py script use [sphere dataset](https://ai.meta.com/blog/introducing-sphere-meta-ais-web-scale-corpus-for-better-knowledge-intensive-nlp/).

Cohere run script uses [cohere wikipedia dataset](https://cohere.com/blog/embedding-archives-wikipedia).

Jina/amazon script uses [this](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) dataset embedded with jina-embeddings-v3(https://huggingface.co/jinaai/jina-embeddings-v3) and an index that is binary quantized, using saved exact results at 1M and 17M vectors. This also uses a range filter instead of a point filter as the sphere dataset tests used.
