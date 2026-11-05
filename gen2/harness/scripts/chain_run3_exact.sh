#!/usr/bin/env bash
# Run 3, dedicated EXACT cluster: the whole exact-search suite. ~7.5 h.
#   sizes  : 1k..1M physical collections -- flat, HNSW + exact:true, HNSW + ANN; serial p99, then peak QPS
#   15.3M  : the same three mechanisms over the full corpus (full warm pass), plus the HNSW QPS ladder
#
# The exact-search path must run bulk scoring. Its feature flag is evaluated only on that path, so the
# build check probes with exact:true and refuses to measure unless the flag evaluated true.
# Every output file carries ARM in its tag (the published run is ARM=C) and checkpoints to
# .chain_state_exact_<arm>, so relaunching resumes and never overwrites another launch.
#
#   ARM=C EXPECT_MONGOT=<probed version> RUN3_LABELS=exact \
#     setsid nohup bash scripts/chain_run3_exact.sh > logs/chain_run3_exact_C.log 2>&1 < /dev/null &
ARM=${ARM:-C}
CHAIN="exact_$ARM"
. "$(dirname "$0")/run3_lib.sh"
export AVS_BENCH_URI="$AVS_V3_URI_EXACT" AVS_RECALL_REPEATS=1
gate exact scalar-quantized float "$EXPECT_MONGOT" exact_n1000
python -m bench.probe_build --label "exact_path_arm$ARM" --index unquantized --collection exact_n1000 --exact \
    --expect-mongot "$EXPECT_MONGOT" --require-flag mongot.featureFlag.enableExactVectorSearchBulkScoring \
    || { log "ABORT: exact-search bulk scoring not engaged"; exit 7; }
cp "$RESULTS_DIR/build_probe_exact.json" "$RESULTS_DIR/build_probe_exact_arm$ARM.json"
export AVS_BUILD_PROBE="$RESULTS_DIR/build_probe_exact_arm$ARM.json"

U="--uri-var AVS_V3_URI_EXACT --hnsw-uri-var AVS_V3_URI_EXACT"
# 15.3M HNSW runs before 15.3M flat: the flat index isn't RAM-resident, and scanning it evicts the
# HNSW graph (run 2's 35.7 / 188 ms ANN anomaly). The page's headline 15.3M ANN point still comes from
# binscalar; the ANN leg here is the in-cluster control.
step sizes_p99     python -m bench.run_exact_sizes      --sku s80-highcpu $U --tag "thorough_arm$ARM"
step sizes_qps     python -m bench.run_exact_throughput --sku s80-highcpu $U --tag "arm$ARM"
step full_hnsw     python -m bench.run_exact_sizes      --full --full-warm --sku s80-highcpu $U \
                     --mechanisms "hnsw + ANN,hnsw + exact" --tag "hnswfw_arm$ARM"
step full_hnsw_qps python -m bench.run_exact_throughput --full --sku s80-highcpu $U \
                     --mechanisms "hnsw + ANN,hnsw + exact" --tag "hnsw15m_arm$ARM"
step full_flat     python -m bench.run_exact_sizes      --full --full-warm --sku s80-highcpu $U \
                     --mechanisms "flat + exact" --tag "flatfw_arm$ARM"

done_banner
