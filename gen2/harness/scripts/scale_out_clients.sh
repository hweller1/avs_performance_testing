#!/usr/bin/env bash
# One scale-out measurement: N synced client PROCESSES against one (cluster, collection), over every scenario.
# Every process runs the same sequence of windows and starts window i at T0 + i*SLOT, so all clients are inside
# the same window at the same time for every scenario (not just the first).
# usage: scale_out_clients.sh <uri-var> <collection> <n-clients> <label>
set -uo pipefail
URI_VAR="$1"; COLL="$2"; N="$3"; LABEL="$4"
cd "$(dirname "$0")/.." && source .venv/bin/activate && set -a && . ./.env && set +a
export AVS_BENCH_URI="${!URI_VAR}" AVS_SCALE=full AVS_RECALL_REPEATS=1 AVS_STORED_SOURCE=0 PYTHONUNBUFFERED=1
FILTERS="Unfiltered,shard_lte3333,shard_lte6667,shard_eq5000"
CELLS="10:50,10:1000"
# more client processes need longer to count/warm before the shared start (they all warm the same cluster at once)
OFFSET=$(( N > 8 ? 780 : 480 ))
T0=$(python3 -c "import time;print(time.time()+$OFFSET)")
# host CPU every 5 s for the whole run: a client-bound plateau must be distinguishable from a backend one
vmstat -n 5 > "logs/so_${LABEL}_n${N}_cpu.log" 2>&1 &
VMPID=$!
KNOWN_ARGS=()
if [ -n "${KNOWN_COUNTS:-}" ]; then KNOWN_ARGS=(--known-counts "$KNOWN_COUNTS"); [ -n "${VERIFY_COUNTS:-}" ] && KNOWN_ARGS+=(--verify-counts); fi
pids=()
for i in $(seq 1 "$N"); do
  python -m bench.run_throughput --quant binary --collection "$COLL" --sku "s80-${LABEL}-n${N}c${i}" --seconds 30 \
      --concurrency 100 --cells "$CELLS" --filters "$FILTERS" --skip-recall "${KNOWN_ARGS[@]}" --start-at "$T0" --slot 40 \
      --tag "${LABEL}n${N}" > "logs/so_${LABEL}_n${N}_${i}.log" 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
kill "$VMPID" 2>/dev/null
echo "[$(date -u +%H:%M:%S)] scale-out $LABEL clients=$N rc=$rc"
exit $rc
