#!/usr/bin/env bash
# Run 3: stage binscalar, int8 and unquant. Runs on an in-region client host, detached, next to
# stage_run3_exact.sh and stage_run3_sharded.sh. Resumable (.chain_state_stage_main).
#
# Two lanes in parallel (~5-6 h of client work, then server-side builds run on):
#   int8 lane      : restore -> derive_int8 (~4.4 h) -> int8 indexes -> idx_highcard
#   binscalar lane : restore -> scalar + binary indexes -> idx_highcard -> derive_multidim into
#                    unquant (~1 h) -> multidim indexes -> sidx_text -> BEIR scifact (+ its indexes)
#
# unquant gets NO corpus restore and NO 15.3M flat index in run 3: the 15.3M exact work moved to the
# dedicated exact cluster, and derive_multidim reads binscalar. unquant holds only the multidim corpus.
# ENN ground truth is reused from run 2 (same corpus, same index definitions).
#
#   setsid nohup bash scripts/stage_run3_main.sh > logs/stage_run3_main.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
set -a; . ./.env; set +a
for v in AVS_V3_URI_BINSCALAR AVS_V3_URI_INT8 AVS_V3_URI_UNQUANT; do
  [ -n "${!v:-}" ] || { echo "$v missing from .env"; exit 1; }
done
PY=./.venv/bin/python
ARCHIVE=${AVS_CORPUS_ARCHIVE:-text-embedding-amazon-voyage-129GB.archive.gz}   # local copy of the corpus archive
STATE=.chain_state_stage_main
touch "$STATE"
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

step() {   # step <name> <command...>
  local name="$1"; shift
  if grep -qxF "$name" "$STATE"; then log "SKIP  $name"; return 0; fi
  log "START $name"
  "$@" > "logs/stage_main_${name}.log" 2>&1
  local rc=$?
  if [ "$rc" -eq 0 ]; then echo "$name" >> "$STATE"; log "OK    $name"; else log "FAIL  $name rc=$rc (logs/stage_main_${name}.log)"; fi
  return "$rc"
}

restore() {   # restore <URI var>; no --drop, the clusters are new and empty
  mongorestore --uri "${!1}" --archive="$ARCHIVE" --gzip --numInsertionWorkersPerCollection=8 --noIndexRestore
}

count_ok() {  # count_ok <URI var> <collection> <expected>
  $PY - "$@" <<'PY'
import os, sys, pymongo, config
var, coll, want = sys.argv[1], sys.argv[2], int(sys.argv[3])
n = pymongo.MongoClient(os.environ[var])[config.DB_NAME][coll].count_documents({})
print(f"{var} {coll}: {n:,} (want {want:,})")
sys.exit(0 if n == want else 1)
PY
}

FULL=amazon_ecommerce_voyage_latest_2048_binData
INT8C=amazon_voyage3_int8_derived

lane_int8() {
  step restore_int8   restore AVS_V3_URI_INT8                                                || return 1
  step count_int8     count_ok AVS_V3_URI_INT8 $FULL 15313970                                || return 1
  step derive_int8    env AVS_BENCH_URI="$AVS_V3_URI_INT8" $PY -u -m bench.derive_int8 --expect-docs 15313970 || return 1
  step count_int8d    count_ok AVS_V3_URI_INT8 $INT8C 15313970                               || return 1
  step idx_int8       $PY -m bench.rebuild_indexes --apply --cluster INT8                    || return 1
  step highcard_int8  $PY scripts/mk_highcard.py INT8 $INT8C                                 || return 1
  log "LANE int8 COMPLETE"
}

lane_binscalar() {
  step restore_binscalar restore AVS_V3_URI_BINSCALAR                                        || return 1
  step count_binscalar   count_ok AVS_V3_URI_BINSCALAR $FULL 15313970                        || return 1
  step idx_binscalar     $PY -m bench.rebuild_indexes --apply --cluster BINSCALAR            || return 1
  step highcard_binscalar $PY scripts/mk_highcard.py BINSCALAR $FULL                         || return 1
  step derive_multidim   env SRC_URI="$AVS_V3_URI_BINSCALAR" AVS_BENCH_URI="$AVS_V3_URI_UNQUANT" \
                           $PY -u -m bench.derive_multidim                                   || return 1
  step idx_multidim      env AVS_BENCH_URI="$AVS_V3_URI_UNQUANT" $PY -u -m bench.build_multidim_indexes --apply || return 1
  step sidx_text         env AVS_BENCH_URI="$AVS_V3_URI_BINSCALAR" $PY -u -m bench.create_indexes --text      || return 1
  step beir_scifact      env AVS_BENCH_URI="$AVS_V3_URI_BINSCALAR" $PY -u -m bench.load_beir --dataset scifact || return 1
  log "LANE binscalar COMPLETE"
}

[ -s "$ARCHIVE" ] || { log "archive missing at $ARCHIVE"; exit 1; }
lane_int8 & P1=$!
lane_binscalar & P2=$!
wait $P1; R1=$?
wait $P2; R2=$?
log "STAGE main COMPLETE (int8 lane rc=$R1, binscalar lane rc=$R2) -- next: bench.verify --live on all clusters"
