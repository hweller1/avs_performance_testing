#!/usr/bin/env bash
# Run 3, dedicated EXACT cluster: the exact-search suite. Resumable (.chain_state_exact).
#   sizes : 1k..1M physical collections -- flat, HNSW + exact:true, HNSW + ANN. One untimed pass over the whole
#           series first, so every collection is in cache, then the timed serial p99 pass, then peak QPS.
#   Sizes stop at 1M: at the full 15.3M corpus the float32 vectors exceed Search Node memory, so an exact scan
#   would measure disk reads rather than the exact-search path.
#
# The exact-search path must run bulk scoring. Its feature flag is evaluated only on that path, so the
# build check probes with exact:true and refuses to measure unless the flag evaluated true.
#
#   EXPECT_MONGOT=<probed version> RUN3_LABELS=exact \
#     setsid nohup bash scripts/chain_run3_exact.sh > logs/chain_run3_exact.log 2>&1 < /dev/null &
CHAIN=exact
. "$(dirname "$0")/run3_lib.sh"
export AVS_BENCH_URI="$AVS_V3_URI_EXACT" AVS_RECALL_REPEATS=1
gate exact scalar-quantized float "$EXPECT_MONGOT" exact_n1000
python -m bench.probe_build --label exact_path --index unquantized --collection exact_n1000 --exact \
    --expect-mongot "$EXPECT_MONGOT" --require-flag mongot.featureFlag.enableExactVectorSearchBulkScoring \
    || { log "ABORT: exact-search bulk scoring not engaged"; exit 7; }

U="--uri-var AVS_V3_URI_EXACT --hnsw-uri-var AVS_V3_URI_EXACT"
step sizes_warm  python -m bench.run_exact_sizes      --sku s80-highcpu $U --tag warm     # untimed; not published
step sizes_p99   python -m bench.run_exact_sizes      --sku s80-highcpu $U --tag timed
step sizes_qps   python -m bench.run_exact_throughput --sku s80-highcpu $U --tag sizes

done_banner
