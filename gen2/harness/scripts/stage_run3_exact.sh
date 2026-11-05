#!/usr/bin/env bash
# Run 3: stage the dedicated EXACT cluster. Runs on an in-region client host, detached. Resumable
# (.chain_state_stage_exact). ~2 h of client work, then the server-side builds run on.
#
#   1. restore the 15.3M corpus from the local archive (no --drop: the cluster is new and empty)
#   2. verify the count
#   3. issue the two full-corpus indexes (scalar HNSW, flat) -- issued early, they take hours
#   4. cut the 7 physical size collections (1k..1M) and their 14 indexes; waits READY
#   5. wait for the full-corpus indexes to be READY
#
#   setsid nohup bash scripts/stage_run3_exact.sh > logs/stage_run3_exact.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
set -a; . ./.env; set +a
: "${AVS_V3_URI_EXACT:?AVS_V3_URI_EXACT missing from .env}"
PY=./.venv/bin/python
ARCHIVE=${AVS_CORPUS_ARCHIVE:-text-embedding-amazon-voyage-129GB.archive.gz}   # local copy of the corpus archive
STATE=.chain_state_stage_exact
touch "$STATE"
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

step() {   # step <name> <command...>; rc captured before anything else runs
  local name="$1"; shift
  if grep -qxF "$name" "$STATE"; then log "SKIP  $name"; return 0; fi
  log "START $name"
  "$@" > "logs/stage_exact_${name}.log" 2>&1
  local rc=$?
  if [ "$rc" -eq 0 ]; then echo "$name" >> "$STATE"; log "OK    $name"; else log "FAIL  $name rc=$rc (logs/stage_exact_${name}.log)"; fi
  return "$rc"
}

restore() {
  mongorestore --uri "$AVS_V3_URI_EXACT" --archive="$ARCHIVE" --gzip \
    --numInsertionWorkersPerCollection=8 --noIndexRestore
}

count_ok() {
  $PY - <<'PY'
import os, sys, pymongo, config
n = pymongo.MongoClient(os.environ["AVS_V3_URI_EXACT"])[config.DB_NAME][
    "amazon_ecommerce_voyage_latest_2048_binData"].count_documents({})
print(f"{n:,}")
sys.exit(0 if n == 15_313_970 else 1)
PY
}

full_ready() {
  $PY - <<'PY'
import os, time, pymongo, config
db = pymongo.MongoClient(os.environ["AVS_V3_URI_EXACT"])[config.DB_NAME]
coll = db["amazon_ecommerce_voyage_latest_2048_binData"]
while True:
    st = {i["name"]: i.get("status") for i in coll.list_search_indexes()}
    print(time.strftime("%H:%M:%S"), st, flush=True)
    if {"scalar-quantized", "unquantized"} <= set(st) and all(v == "READY" for v in st.values()):
        break
    time.sleep(120)
PY
}

[ -s "$ARCHIVE" ] || { log "archive missing at $ARCHIVE"; exit 1; }
step restore      restore                                                     || exit 1
step count        count_ok                                                    || exit 1
step idx_full     $PY -m bench.rebuild_indexes --apply --cluster EXACT        || exit 1
step sizes        $PY -u -m bench.build_exact_sizes --apply --uri-var AVS_V3_URI_EXACT || exit 1
step full_ready   full_ready                                                  || exit 1
log "STAGE exact COMPLETE -- next: python -m bench.verify --live, idle CPU, then chain_run3_exact.sh ARM=A"
