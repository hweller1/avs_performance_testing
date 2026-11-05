"""
Shared configuration for the AVS benchmark redux (9.0 optimized-stack refresh).

Single source of truth for corpus shape, index arms, sweep grids, and connection.
Every runner imports from here. Scale via AVS_SCALE:
  dry   -> reduced grid, 1M-doc collection   (Phase 1 validation)
  full  -> published grid, 15M collection    (Phase 3+)
"""
import os
from pathlib import Path

# ── Connection & credentials ─────────────────────────────────────────────────────────
MONGODB_URI = os.environ.get("AVS_BENCH_URI", "")
VOYAGE_API_KEY = os.environ.get("VOYAGE_API_KEY", "")

# ── Corpus ───────────────────────────────────────────────────────────────────────────
# The corpus archive (see scripts/restore_from_s3.sh) restored via
#   mongorestore --nsFrom 'sample_vectors.*' --nsTo 'vector-test.*'
# Field names differ from the gen-1 scripts in the repository root:
#   vector field is `vector` (binData float32), NOT `embedding`.
DB_NAME = os.environ.get("AVS_BENCH_DB", "sample_vectors")
SCALE = os.environ.get("AVS_SCALE", "full")   # dry phase complete; default to 15.3M
COLL_NAME = os.environ.get("AVS_COLL") or {
    "dry": "amazon_1m",
    "full": "amazon_ecommerce_voyage_latest_2048_binData",
}[SCALE]
VECTOR_FIELD = "vector"

# Re-embed targets: one collection per representation, mirroring the source setup so each
# becomes its own dataset and its own cluster. Because a collection holds exactly one
# representation, the vector field is just `vector` — identical to the existing corpus,
# so index definitions and test YAMLs are drop-in with no per-dtype path handling.
#
# NEVER fields added to the source collection: it is the shared source corpus and
# the data behind the currently published benchmark.
TARGET_COLLS = {
    "float":   "amazon_voyage4_2048_f32",    # binData float32,    ~125GB
    "int8":    "amazon_voyage4_2048_int8",   # binData int8,         ~31GB
    "ubinary": "amazon_voyage4_2048_int1",   # binData packed-bit,    ~4GB
}
# Metadata carried across verbatim so the new corpus filters identically to the old.
CARRY_FIELDS = ["id", "title", "description", "category", "price", "average_rating",
                "lowCardinalityCategoryInt", "lowCardinalityCategoryStr",
                "highCardinalityCategoryInt", "highCardinalityCategoryStr"]
TITLE_FIELD = "title"        # lexical field for the $search index (hybrid arm)
# Recall unit. The published harness scored on `title`, but a storedSource include list that
# omits title would silently break recall under returnStoredSource:true — and the Evergreen
# perf-harness index defs include only [_id, lowCardinalityCategoryInt, highCardinalityCategoryInt].
# _id is returned in both modes and is unique, so it is the safer key.
RECALL_FIELD = os.environ.get("AVS_RECALL_FIELD", "_id")
DIMS = 2048

# Embedding model for query vectors — MUST match the corpus embeddings.
# RESOLVED EMPIRICALLY 2026-08-28 via bench.sanity_check against the live 15.3M corpus:
# the corpus is voyage-3.5. voyage-3-large returns semantically unrelated documents
# (scrapbook stickers for "handmade ceramic mugs"); voyage-3.5 returns exact matches
# ("Hand made ceramic pottery mug"). The published docs page claims voyage-3-large in
# both prose and the overview.txt:43 snippet — that is a docs erratum, and a reproducer
# following it would get garbage results with healthy-looking recall, since recall-vs-ENN
# shares the query vector and cannot detect a model mismatch.
QUERY_MODEL = os.environ.get("AVS_QUERY_MODEL", "voyage-3.5")

# ── The 50 published sample queries (verbatim from upstream run_amazon_ecommerce_voyage_15m.py)
SEARCHES = [
    "handmade ceramic mugs for sale", "best acrylic paint brushes set",
    "polymer clay starter kit", "scrapbooking paper 12x12",
    "watercolor palette professional", "knitting needles bamboo set",
    "crafting scissors bulk pack", "crochet hooks ergonomic grip",
    "glue gun sticks mini size", "jewelry making supplies kit",
    "leather crafting tools beginner", "origami paper patterns pack",
    "calligraphy pens set black", "canvas panels bulk 8x10",
    "washi tape decorative pack", "yarn wool merino organic",
    "beading supplies wholesale", "resin molds jewelry silicone",
    "embroidery kit beginners", "chalk paint furniture diy",
    "ribbon spools assorted colors", "stamp pad ink waterproof",
    "mod podge gloss finish", "feltmaking wool roving",
    "sticker paper printable sheets", "drawing pencils professional set",
    "macrame cord natural cotton", "glass beads assorted colors",
    "sewing machine needles universal", "paper quilling strips multicolor",
    "paint markers permanent craft", "wire wrapping tools jewelry",
    "gouache paint set artist", "wood burning kit beginner",
    "adhesive vinyl sheets craft", "art easel tabletop wooden",
    "brush pen markers calligraphy", "craft storage organizer boxes",
    "decoupage paper vintage", "embossing powder heat tool",
    "fabric paint textile permanent", "gemstone beads natural",
    "hot glue gun cordless", "ink pad stamping black",
    "jute twine thick natural", "kraft paper rolls brown",
    "latch hook kit beginner", "metal stamping tools set",
    "needle felting starter kit", "oil pastels professional grade",
]

# ── Indexes ──────────────────────────────────────────────────────────────────────────
# storedSource on every vector index; the published-parity comparison is done by
# framing (returnStoredSource is part of the optimized stack, always on in arm A).
# _id first and non-negotiable: RECALL_FIELD is "_id", and run_titles_query does
# str(doc.get(RECALL_FIELD)) — so an index whose storedSource omits _id yields the
# literal "None" for every hit under returnStoredSource:true, collapsing the result
# set to one element. That surfaces as recall ~0-2%, which reads like a bad arm
# rather than a broken measurement.
# The live v4 indexes shipped without _id; bench/rebuild_indexes.py corrects that.
STORED_SOURCE_FIELDS = ["_id", "id", "title", "category", "price", "average_rating",
                        "lowCardinalityCategoryInt", "highCardinalityCategoryInt"]

# Index names as the Evergreen perf harness actually created them (verified 2026-08-28
# across all four clusters). Each lives on a different cluster — target with
# AVS_BENCH_URI. All carry storedSource include [_id, lowCardinalityCategoryInt,
# highCardinalityCategoryInt] and filter on the two cardinality ints, NOT category/price.
VECTOR_INDEXES = {
    "scalar": "scalar-quantized",      # AVS_URI_BINSCALAR, float32 -> int8
    "binary": "binary-quantized",      # AVS_URI_BINSCALAR, float32 -> int1, rescore vs float32
    "int8": "int8-unquantized",        # AVS_URI_INT8, int8 binData ingress (2050B vectors)
    "int8bq": "int8-binary-quantized", # AVS_URI_INT8, int8 ingress + BQ (rescores vs int8)
    "unquantized": "unquantized",      # AVS_URI_INT1 cluster: HNSW on float32
    "flat": "unquantized",             # AVS_URI_UNQUANT cluster: indexingMethod=flat at 15.3M
    # voyage-4-large ingress arms, AVS_URI_INT1 cluster. Each lives on its OWN
    # collection, so they also need ARM_COLLECTION below — pointing one of these at
    # the v3 corpus would query 2048d voyage-3.5 vectors through a voyage-4 index.
    "v4int8": "v4-int8-ingress",
    "v4int1": "v4-int1-ingress",
}
TEXT_INDEX = "sidx_text"

# Query-vector encoding per arm. MEASURED 2026-09-15: an index over int8 binData returns
# ZERO RESULTS, silently and without error, for a float query vector — whether passed as
# a plain array or as binData float32. It returns correct results only for a binData INT8
# query vector. So the query encoding must match the ingested representation.
# Query-side scaling is immaterial under cosine (the query norm divides out) and under
# dotProduct (positive scaling preserves order), so a symmetric 127/max|v| scale is
# sufficient; Voyage's native int8 query embedding is preferable once available.
QUERY_ENCODING = {
    "scalar": "float", "binary": "float", "unquantized": "float", "flat": "float",
    "int8": "int8", "int8bq": "int8",
    "int1": "packed_bit",
    "v4int8": "int8", "v4int1": "packed_bit",
}

# Arms whose corpus is NOT the default collection. run_sweep resolves through
# collection_for(); everything else keeps COLL_NAME.
# int8/int8bq (added 2026-10-03): the int8 indexes live on the int8-stored DERIVED
# collection (dtype 0x03, 2050 B vectors), not the float32 main corpus — querying
# them through the main collection silently mismatched every ENN/artifact key and
# the probe check refused (SystemExit) rather than measuring the wrong thing.
ARM_COLLECTION = {
    "int8": "amazon_voyage3_int8_derived",
    "int8bq": "amazon_voyage3_int8_derived",
    "v4int8": TARGET_COLLS["int8"],
    "v4int1": TARGET_COLLS["ubinary"],
}

# Arms embedded with a different model than QUERY_MODEL's default. Enforced rather
# than defaulted: querying a voyage-4-large corpus with voyage-3.5 query vectors
# produces plausible-looking recall numbers that are silently meaningless, which is
# exactly how the published benchmark's voyage-3-large claim survived review.
ARM_MODEL = {
    "v4int8": "voyage-4-large",
    "v4int1": "voyage-4-large",
}


def collection_for(arm: str) -> str:
    return ARM_COLLECTION.get(arm, COLL_NAME)


def require_model_for(arm: str) -> None:
    want = ARM_MODEL.get(arm)
    if want and QUERY_MODEL != want:
        raise SystemExit(
            f"arm {arm!r} needs AVS_QUERY_MODEL={want} but QUERY_MODEL is "
            f"{QUERY_MODEL!r}. Re-run with AVS_QUERY_MODEL={want}.")

# cosine throughout — but NOT for the reason previously recorded here.
#
# CORRECTED 2026-09-16. An earlier version of this comment said Voyage embeddings are
# not unit-normalized ("L2 norms ~45"). That measurement came from a misbehaving embedding
# endpoint, not from the corpus.
#
# Ground truth from the published corpus itself (200-doc sample of
# amazon_ecommerce_voyage_latest_2048_binData): L2 mean = 1.0000, std = 0.00000. The
# voyage-3.5 query cache is unit-normalized too. Voyage embeddings ARE unit-normalized.
#
# For unit-normalized vectors cosine and dotProduct induce IDENTICAL rankings, so this
# choice is cosmetic and the published benchmark's dotProduct was correct all along.
# We stay on cosine only because the five live indexes were already rebuilt to it and
# re-rebuilding buys nothing. Do not describe this as "correctness over continuity" —
# that framing rested on the bad measurement.
#
# int1 -> euclidean (SIMILARITY_BY_ARM) is unaffected: that one is forced by the engine.
# Recall is NOT repeatable on this stack. MEASURED 2026-09-17: five identical runs
# of the same cell (same 50 queries, same index, same ENN cache) spread 0.8-2.4
# percentage points, with concurrent segment query both on and off. The 50 queries
# are fixed, so this is the engine returning different result sets run to run, not
# sampling noise.
#
# Practical consequence: any recall difference below ~2.5pp is not a finding. Cells
# are therefore measured RECALL_REPEATS times and averaged, and the observed spread
# is written to recall_spread_pp so a reader can see the noise floor next to the
# number. Set AVS_RECALL_REPEATS=1 for a fast smoke run only.
# Default 1: Decision 2026-09-17 -- one run is fine, no error bars needed.
# The capability stays because the noise floor is real (0.8-2.4pp measured), so
# set AVS_RECALL_REPEATS=3 before publishing any sub-3pp claim.
RECALL_REPEATS = int(os.environ.get("AVS_RECALL_REPEATS", "1"))

SIMILARITY = "cosine"

# Per-arm similarity override. MEASURED 2026-09-16: packed-bit (int1) vectors are
# accepted at index-creation time with cosine, but QUERYING one fails:
#   "Binary vectors can only be used with fields indexed with Euclidean similarity
#    but indexed similarity is COSINE"  (code 65160)
# So create-time acceptance is not proof of a working index — a lesson that applies
# to the whole suite. int1 therefore sits in a different distance space from every
# other arm. That is intrinsic to 1-bit vectors (euclidean on bits is Hamming), not a
# methodology error, but it means int1's recall against float ENN measures how much a
# 1-bit-per-dimension representation preserves the float neighbourhood across metrics.
# State it wherever the ladder is published.
SIMILARITY_BY_ARM = {
    # Forced by the engine, not chosen: packed-bit vectors are rejected against any
    # other similarity ("Binary vectors can only be used with fields indexed with
    # Euclidean similarity", code 65160). State it as a constraint wherever the
    # cosine-everywhere ruling is described, so it doesn't read as inconsistency.
    "int1": "euclidean",
    "v4int1": "euclidean",
}


def similarity_for(arm: str) -> str:
    return SIMILARITY_BY_ARM.get(arm, SIMILARITY)

# Filter fields: the cardinality ints give a clean selectivity sweep (1-in-2, 1-in-100),
# and category/price preserve the published filter semantics. Both, so neither story is
# blocked on a rebuild.
FILTER_FIELDS = ["lowCardinalityCategoryInt", "highCardinalityCategoryInt",
                 "category", "price"]


def vector_index_def(quantization: str = None, path: str = None,
                     similarity: str = None, indexing_method: str = None) -> dict:
    """quantization=None for already-quantized ingress (int8/int1) or plain float32.

    similarity is a parameter so a dotProduct control index can be built without
    flipping the module default (see the P6 similarity control).
    """
    field = {
        "type": "vector",
        "path": path or VECTOR_FIELD,
        "numDimensions": DIMS,
        "similarity": similarity or SIMILARITY,
    }
    if indexing_method:
        field["indexingMethod"] = indexing_method
    if quantization:
        field["quantization"] = quantization
    return {
        "fields": [field] + [{"type": "filter", "path": p} for p in FILTER_FIELDS],
        "storedSource": {"include": STORED_SOURCE_FIELDS},
    }

TEXT_INDEX_DEF = {
    "mappings": {"dynamic": False, "fields": {TITLE_FIELD: {"type": "string"}}},
    "storedSource": {"include": STORED_SOURCE_FIELDS},
}

# ── Optimized-stack knobs ─────────────────────────────────────────────────────────────
# RETURN_STORED_SOURCE defaults OFF (decision 2026-10-02): the suite measures the
# plain path, and storedSource performance is shown SEPARATELY as its own on-vs-off
# comparison rather than baked into every cell. Measured basis: recall is identical
# on/off (pilot, both arms, all deltas <= 0.53 pp) and ON is strictly faster (idLookup
# bypass, up to ~12 ms at limit 100). Pass AVS_STORED_SOURCE=1 for the separate
# storedSource section -- the filename encodes ss{on|off}, so the two cannot clobber.
RETURN_STORED_SOURCE = os.environ.get("AVS_STORED_SOURCE", "0") == "1"
CONCURRENT_SEGMENT_QUERY = os.environ.get("AVS_CONCURRENT", "1") == "1"

# ── Sweep grids ──────────────────────────────────────────────────────────────────────
# Published grid (May 2025): k x mult with numCandidates capped at 10,000.
PUBLISHED = {
    "k_values": [5, 10, 100],
    "mult": [2, 5, 10, 20, 40, 100, 200, 400, 1000, 2000],
    "tests": ["no_filter", "filtered", "concurrency_10", "concurrency_100"],
}
DRY = {
    "k_values": [10],
    "mult": [5, 20, 100],
    "tests": ["no_filter", "filtered", "concurrency_10"],
}
# Run-2 section 2 (Performance vs Recall). Limits 10 and 100 only -- limit 5 was
# run-1 continuity and is not on any run-2 chart. The k x mult product with
# NUMCANDIDATES_CAP reproduces the settled numCandidates grids exactly:
#   limit  10 -> 20/50/100/200/400/1000/2000/4000/10000
#   limit 100 -> 200/500/1000/2000/4000/10000
# (verified 2026-10-01). Deriving them keeps one source of truth; a separate
# hard-coded nc list would be a second one, free to drift from the mult ladder the
# runners actually iterate.
#
# `tests` carries no concurrency rung: run 2 measures QPS with the dedicated
# concurrency ladder {1,10,25,50,100} in run_throughput, and latency serially here.
# Mixing a concurrency test into this grid is what let run 1 publish a cell whose
# QPS and p99 came from the same pass -- the thing VDBBench explicitly separates.
RUN2_PERF_RECALL = {
    "k_values": [10, 100],
    "mult": [2, 5, 10, 20, 40, 100, 200, 400, 1000, 2000],
    "tests": ["no_filter"],
}

# One cell. For proving a wiring change end to end -- query set loads, ENN artifact
# is accepted, self-match exclusion engages, the row reaches CSV with its provenance
# -- without spending a sweep to find out a column was dropped.
SMOKE = {"k_values": [10], "mult": [5], "tests": ["no_filter"]}

GRIDS = {"dry": DRY, "published": PUBLISHED, "run2": RUN2_PERF_RECALL,
         "smoke": SMOKE}

GRID = DRY if SCALE == "dry" else PUBLISHED
NUMCANDIDATES_CAP = 10_000

# Filter for the "filtered" arm. Published: Pet_Supplies + price <= 1000 (~3% of 15.3M).
# EMPIRICAL (2026-08-13, full local restore): `price` is in CENTS ($49 item = 4900),
# so the published $1000 threshold = 100000. Measured selectivity: Pet_Supplies total
# 266,222 docs = 1.74% of 15,313,970 (price clause nearly a no-op at $1000) — below the
# published "~500K ≈ 3%" claim despite the doc count matching exactly. Recorded in memo.
PRICE_MAX = int(os.environ.get("AVS_PRICE_MAX", "100000"))

# The harness indexes do NOT declare category/price as filter fields — only
# lowCardinalityCategoryInt (20 distinct) and highCardinalityCategoryInt (10K distinct).
# Using them gives a real selectivity sweep instead of the published single point, and
# needs no new index. The ~1% cell is the closest analogue to the published 1.74%.
FILTER_SWEEP = {
    "Unfiltered": None,
    "sel_50pct": {"lowCardinalityCategoryInt": {"$lte": 10}},
    "sel_1pct": {"highCardinalityCategoryInt": {"$lte": 100}},
    "sel_0p01pct": {"highCardinalityCategoryInt": {"$lte": 1}},
    # Published semantics. Measured 1.74% on this corpus, not the ~3% the published
    # methodology claims; usable only on indexes that declare category/price as filters.
    "sel_category": {"$and": [{"price": {"$lte": PRICE_MAX}},
                              {"category": {"$eq": "Pet_Supplies"}}]},
}
# ── Run-2 filter levels, keyed by FRACTION EXCLUDED (the Zilliz "Filtering Ratio"
# convention chosen 2026-09-29). highCardinalityCategoryInt has 10,000 distinct
# values over 15,313,970 docs, so $lte N passes roughly N/10000 of the corpus and no
# re-index is needed -- the field is already a declared filter on every index.
#
# Run 1 never counted these: count_documents hit ExecutionTimeout on search-filter fields,
# so the only hard numbers we ever had were run_exact's slice_docs. MEASURE them and stamp
# the result; we were already burned once by an assumed selectivity (published "~3%" vs
# measured 1.74%).
FILTER_SWEEP.update({
    "excl_50":   {"highCardinalityCategoryInt": {"$lte": 5000}},   # ~50% pass
    "excl_80":   {"highCardinalityCategoryInt": {"$lte": 2000}},   # ~20% pass
    "excl_90":   {"highCardinalityCategoryInt": {"$lte": 1000}},   # ~10% pass
    "excl_99":   {"highCardinalityCategoryInt": {"$lte": 100}},    # ~1% pass
    "excl_99p9": {"highCardinalityCategoryInt": {"$lte": 10}},     # ~0.1% pass
})
# Sharding experiment filters (all on highCardinalityCategoryInt, uniform over 1..10000). On the RANGE-sharded
# collection these are SHARD-KEY filters (<=3333 -> one shard, <=6667 -> two shards, ==5000 -> one shard); on the
# HASHED collection and on the unsharded cluster the identical filters are non-shard-key. Selectivities are
# measured and stamped by run_throughput, not assumed.
FILTER_SWEEP.update({
    "shard_lte3333": {"highCardinalityCategoryInt": {"$lte": 3333}},
    "shard_lte6667": {"highCardinalityCategoryInt": {"$lte": 6667}},
    "shard_eq5000":  {"highCardinalityCategoryInt": {"$eq": 5000}},
})
RUN2_FILTER_LEVELS = ["excl_50", "excl_80", "excl_90", "excl_99", "excl_99p9"]
# MEASURED 2026-10-01 on the 15,313,970-doc corpus, counted off idx_highcard. Every level
# lands within 0.1 pp of nominal -- unlike the published benchmark's own filter, which
# claimed "~500K ~ 3%" and measures 266,222 = 1.74%.
RUN2_FILTER_MEASURED = {
    "excl_50":   {"matched": 7_658_971, "pass_pct": 50.013, "excluded_pct": 49.987},
    "excl_80":   {"matched": 3_064_460, "pass_pct": 20.011, "excluded_pct": 79.989},
    "excl_90":   {"matched": 1_531_324, "pass_pct": 10.000, "excluded_pct": 90.000},
    "excl_99":   {"matched":   152_723, "pass_pct":  0.997, "excluded_pct": 99.003},
    "excl_99p9": {"matched":    15_218, "pass_pct":  0.099, "excluded_pct": 99.901},
}
# A mongod index on the filter field is REQUIRED, not an optimisation: without it a
# filtered find() COLLSCANs and reads every 8 KB vector, so a filtered ENN pass costs the
# same as an unfiltered one. Counting excl_50 timed out at 600 s unindexed; 1.8 s hinted.
FILTER_MONGOD_INDEX = "idx_highcard"

FILTER_CLAUSE = FILTER_SWEEP["sel_1pct"]

# ── Hybrid arm (B) ───────────────────────────────────────────────────────────────────
HYBRID_MODES = ["lexical", "vector", "rankfusion", "scorefusion"]
HYBRID_K = 10
HYBRID_NUMCANDIDATES = [100, 500, 2000]
HYBRID_CONCURRENCY = [1, 10]

# ── Rerank arm (C) ───────────────────────────────────────────────────────────────────
RERANK_MODEL = "rerank-2.5"
RERANK_RETRIEVE_K = 50      # retrieve top-50, rerank, cut to top-10
RERANK_FINAL_K = 10
# Labeled datasets per the Voyage rerank-2.5 methodology (BEIR subsets with qrels).
BEIR_DATASETS = ["scifact", "nfcorpus"]

# ── Exact search ─────────────────────────────────────────────────────────────────────
# Tenant-sized collections are out of scope (decision 2026-09-15). Exact search is
# measured at 15.3M instead: flat index vs exact:true on HNSW vs plain HNSW ANN, which
# is what the provisioned clusters already give us.
TENANT_SIZES = [100, 1_000, 10_000]   # retained for run_exact.py; not run
FLATFIT_COLL = "amazon_tenant_{size}"
FLATFIT_INDEXES = {"flat": "vidx_flat", "hnsw": "vidx_hnsw"}

# ── Run parameters ───────────────────────────────────────────────────────────────────
QUERY_TEST_SIZE = 50
WARMUP_QUERIES = 5

# ── Paths & results schema ───────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
RESULTS = ROOT / "results" / "2026_08_runs"
RESULTS.mkdir(parents=True, exist_ok=True)

def enn_cache_path(collection: str, index: str) -> Path:
    """Keyed by the INDEX that produced it, not just corpus+model+dims.

    Without the index in the key, every arm shares one cache file. That is what
    happened on 2026-09-15: all seven arms were scored against exact results built
    from the v3 float32 HNSW index (dotProduct), including the two int8 arms, which
    are cosine — so their "recall" measured agreement with a differently-ranked
    index's answers. The reference index has since been dropped, making those numbers
    unreproducible. Those CSVs were withdrawn and are not published.
    """
    return ROOT / f"exact_results_{collection}_{index}_{QUERY_MODEL}_{DIMS}.json"

# Published CSV columns FIRST (chart remixes stay drop-in), provenance appended.
CSV_COLUMNS = [
    "Test Case", "Dimensions", "Limit", "numCandidates", "Concurrent Requests",
    "Num Test Queries", "Filter Type", "Recall", "Mean Latency (ms)", "p99 Latency",
    "QPS",
    # provenance (appended, new in redux)
    "server_version", "mongot_version", "index_name", "stored_source", "concurrent",
    "arm", "sku", "run_date", "net_floor_ms", "embedding_model",
    # P0: without these, full_armA_flat and full_armA_unquantized were
    # indistinguishable from their own metadata — both recorded index_name
    # 'unquantized' and only the filename separated them.
    "cluster_host", "quant_key", "similarity", "corpus_coll", "enn_source_index",
    "ram_resident",
    # Server-side latency from mongot's own explain stats. The client-observed floor
    # from a laptop is ~54 ms of pure network RTT -- 2-5x a real query -- so
    # "Mean Latency (ms)" above is NOT publishable from off-region. These are.
    # server_agg_mean_ms is the aggregation stage's own estimate; it should track
    # server_mean_ms closely, and a divergence means explain is skipping work.
    "server_mean_ms", "server_p50_ms", "server_p99_ms", "server_agg_mean_ms",
    "warmup_passes", "recall_spread_pp", "recall_passes",
    # dimensionality arm: one collection, one index, a vector path per dim
    "dims",
    # Engineering asked for p95 alongside p99: the concurrency story is as much
    # about tail tightness as about peak throughput.
    "p95 Latency",
    # exact-search arm: which mechanism, and how big the filtered slice was
    "mechanism", "slice_docs",
    # relevance arm: retrieval-quality metrics against human qrels. Distinct from
    # the "Recall" column above, which on every other arm means ANN-vs-ENN
    # approximation fidelity. Same word, different reference point.
    "ndcg10", "map", "mrr", "precision10", "alpha", "mode",
    # Run 2: which queries produced the row, and what "recall" is measured against.
    # query_stratum is never pooled -- corpus_derived is charted, published_50 is the
    # continuity table against the published benchmark. enn_encoding records the
    # representation the ground truth was computed in: the artifact is exact in the
    # collection's STORED representation, so an int8 arm is referenced to int8 space
    # and a scalar/binary arm to float32. Two different references must not land on
    # one recall axis, and this column is what lets export detect that.
    # self_match_excluded counts the corpus-derived queries whose own document was
    # removed from both the ANN and ENN sides; 0 on a corpus_derived row means the
    # exclusion silently did not engage and recall is inflated by up to ~10 pp.
    "query_stratum", "query_source", "enn_artifact", "enn_encoding",
    "self_match_excluded",
    # Run 2 throughput: failed worker queries during the sustained window. A
    # non-zero value invalidates the cell (survivor-biased latency), and
    # write_results drops any column not listed here -- without this entry the
    # number vanishes silently.
    "n_failed_queries",
]
