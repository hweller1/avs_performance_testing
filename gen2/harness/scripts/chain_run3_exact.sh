#!/usr/bin/env bash
# Run 3, dedicated EXACT cluster: the exact-search suite. ~6 h. Resumable (.chain_state_exact).
#   sizes : 1k..1M physical collections -- flat, HNSW + exact:true, HNSW + ANN. One untimed pass over the whole
#           series first, so every collection is in cache, then the timed serial p99 pass, then peak QPS.
#   15.3M : HNSW + exact:true and flat over the full corpus, each after a full untimed warm pass. (15.3M HNSW + ANN
#           and the 15.3M QPS run on binscalar, step 4 of chain_run3_binscalar.sh.)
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
# 15.3M HNSW before 15.3M flat: the flat index isn't RAM-resident, and scanning it evicts the HNSW graph.
step full_hnsw   python -m bench.run_exact_sizes      --full --full-warm --sku s80-highcpu $U \
                   --mechanisms "hnsw + exact" --tag hnsw
step full_flat   python -m bench.run_exact_sizes      --full --full-warm --sku s80-highcpu $U \
                   --mechanisms "flat + exact" --tag flat

done_banner
