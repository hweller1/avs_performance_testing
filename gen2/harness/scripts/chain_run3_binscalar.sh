#!/usr/bin/env bash
# Run 3, binscalar cluster (scalar + binary, 15.3M). Strictly serial: these arms share one cluster.
# Order: perf-vs-recall first (headline), then QPS, saturation, storedSource, filtering, hybrid quality.
# ~13 h. Relaunch the same command to resume; completed steps are skipped (.chain_state_binscalar).
#   EXPECT_MONGOT=1.79.0 RUN3_LABELS=binscalar,int8,unquant,sharded \
#     setsid nohup bash scripts/chain_run3_binscalar.sh > logs/chain_run3_binscalar.log 2>&1 < /dev/null &
CHAIN=binscalar
. "$(dirname "$0")/run3_lib.sh"
export AVS_BENCH_URI="$AVS_V3_URI_BINSCALAR"
gate binscalar scalar-quantized

# 1. Performance vs recall: serial latency + recall, per-cell warm (run 2's pinned "warmcell" files)
export AVS_RECALL_REPEATS=3
for q in scalar binary; do step sweep_$q $SW --quant $q --tag warmcell; done

# 2. Peak QPS ladder at every perf-vs-recall cell
export AVS_RECALL_REPEATS=1
for q in scalar binary; do step perf_qps_$q $TP --quant $q --cells "$PERF" --tag perf; done

# 3. Saturation: 4 and 8 synchronized client processes
step sat_scalar_4 bash scripts/saturation_clients.sh scalar AVS_V3_URI_BINSCALAR 4 sat
step sat_scalar_8 bash scripts/saturation_clients.sh scalar AVS_V3_URI_BINSCALAR 8 sat

# 4. storedSource: sweeps interleaved ON first; then ABBA throughput legs so no leg is always second
export AVS_RECALL_REPEATS=3
step ss_on_1  env AVS_STORED_SOURCE=1 $SW --quant scalar --tag rerun1
step ss_off_1 env AVS_STORED_SOURCE=0 $SW --quant scalar --tag rerun1
step ss_on_2  env AVS_STORED_SOURCE=1 $SW --quant scalar --tag rerun2
step ss_off_2 env AVS_STORED_SOURCE=0 $SW --quant scalar --tag rerun2
export AVS_RECALL_REPEATS=1
for q in scalar binary; do
  step ss_${q}_on_a  env AVS_STORED_SOURCE=1 $TP --quant $q --cells "$LIMS" --tag a1
  step ss_${q}_off_a env AVS_STORED_SOURCE=0 $TP --quant $q --cells "$LIMS" --tag a1
  step ss_${q}_off_b env AVS_STORED_SOURCE=0 $TP --quant $q --cells "$LIMS" --tag b1
  step ss_${q}_on_b  env AVS_STORED_SOURCE=1 $TP --quant $q --cells "$LIMS" --tag b1
done

# 5. Filtering: recall + serial p99 at 5 levels, then filtered QPS
export AVS_RECALL_REPEATS=3
for q in scalar binary; do step filt_$q python -m bench.run_filters --quant $q --sku s80-highcpu; done
export AVS_RECALL_REPEATS=1
for q in scalar binary; do step filt_qps_$q $TP --quant $q --cells "$FIL" --filters "$FLEVELS" --tag filt; done

# 6. Hybrid quality (BEIR scifact, human qrels)
step quality python -m bench.run_quality --dataset scifact

done_banner
