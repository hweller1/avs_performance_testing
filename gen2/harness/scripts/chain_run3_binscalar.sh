#!/usr/bin/env bash
# Run 3, binscalar cluster (scalar + binary, 15.3M). Strictly serial: these tests share one cluster.
# Start only after every index is READY and the post-build merges have finished (Search Node CPU idle):
# a sweep that overlaps merges measures the merges.
# Order: perf-vs-recall, QPS, filtering, hybrid quality.
# ~10 h. Relaunch the same command to resume; completed steps are skipped (.chain_state_binscalar).
#   EXPECT_MONGOT=<probed version> RUN3_LABELS=binscalar,unquant,exact,sharded \
#     setsid nohup bash scripts/chain_run3_binscalar.sh > logs/chain_run3_binscalar.log 2>&1 < /dev/null &
CHAIN=binscalar
. "$(dirname "$0")/run3_lib.sh"
export AVS_BENCH_URI="$AVS_V3_URI_BINSCALAR"
gate binscalar scalar-quantized

# 1. Performance vs recall: serial latency + recall, each cell warmed with an untimed pass first
export AVS_RECALL_REPEATS=3
for q in scalar binary; do step sweep_$q $SW --quant $q --tag warmcell; done

# 2. Peak QPS ladder at every perf-vs-recall cell
export AVS_RECALL_REPEATS=1
for q in scalar binary; do step perf_qps_$q $TP --quant $q --cells "$PERF" --tag perf; done

# 3. Filtering: recall + serial p99 at 5 levels, then filtered QPS
export AVS_RECALL_REPEATS=3
for q in scalar binary; do step filt_$q python -m bench.run_filters --quant $q --sku s80-highcpu; done
export AVS_RECALL_REPEATS=1
for q in scalar binary; do step filt_qps_$q $TP --quant $q --cells "$FIL" --filters "$FLEVELS" --tag filt; done

# 4. Hybrid quality (BEIR scifact, human qrels)
step quality python -m bench.run_quality --dataset scifact

done_banner
