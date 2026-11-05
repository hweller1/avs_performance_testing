#!/usr/bin/env bash
# N synced client PROCESSES against one cluster. Staggered windows overstate aggregate QPS (the first
# 8-client run read 9.3k that way), so every process sleeps to a common T0 (--start-at) after its own warmup.
# usage: saturation_clients.sh <quant> <cluster-uri-var> <n-clients> <label> [cells]
set -uo pipefail
Q="$1"; URI_VAR="$2"; N="$3"; LABEL="$4"; CELLS="${5:-10:50}"
cd "$(dirname "$0")/.." && source .venv/bin/activate && set -a && . ./.env && set +a
export AVS_BENCH_URI="${!URI_VAR}" AVS_SCALE=full AVS_RECALL_REPEATS=1 AVS_STORED_SOURCE=0 PYTHONUNBUFFERED=1
T0=$(python3 -c "import time;print(time.time()+180)")
pids=()
for i in $(seq 1 "$N"); do
  python -m bench.run_throughput --quant "$Q" --sku "s80-${LABEL}${N}s${i}" --seconds 30 --concurrency 100 \
      --cells "$CELLS" --start-at "$T0" --tag "${LABEL}${N}c" > "logs/sat_${LABEL}${N}_${i}.log" 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "[$(date -u +%H:%M:%S)] saturation $LABEL clients=$N rc=$rc"
exit $rc
