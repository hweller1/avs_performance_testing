#!/usr/bin/env bash
# Run 3, int8 cluster (int8 ingress, int8 ingress + BQ). ~9 h. Resumable (.chain_state_int8).
#   EXPECT_MONGOT=... RUN3_LABELS=... setsid nohup bash scripts/chain_run3_int8.sh > logs/chain_run3_int8.log 2>&1 < /dev/null &
CHAIN=int8
. "$(dirname "$0")/run3_lib.sh"
export AVS_BENCH_URI="$AVS_V3_URI_INT8"
gate int8 int8-unquantized int8 "" "$(python -c "import config;print(config.collection_for('int8'))")"

export AVS_RECALL_REPEATS=3
for q in int8 int8bq; do step sweep_$q $SW --quant $q --tag warmcell; done
export AVS_RECALL_REPEATS=1
for q in int8 int8bq; do step perf_qps_$q $TP --quant $q --cells "$PERF" --tag perf; done
export AVS_RECALL_REPEATS=3
for q in int8 int8bq; do step filt_$q python -m bench.run_filters --quant $q --sku s80-highcpu; done
export AVS_RECALL_REPEATS=1
for q in int8 int8bq; do step filt_qps_$q $TP --quant $q --cells "$FIL" --filters "$FLEVELS" --tag filt; done

done_banner
