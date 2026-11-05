# Shared by scripts/chain_run3_*.sh. Source it; don't run it.
#
# What run 2 taught, encoded once instead of per chain:
#   * rc is captured IMMEDIATELY after each command (an `echo ... rc=$?` reports echo's status,
#     which made every run-1 queue log say rc=0).
#   * The host's sleep schedule stopped it mid-chain on 10-05 and every chain had to be rewritten as
#     a "resume" copy. Now each completed step is recorded in .chain_state_<CHAIN>, and relaunching
#     the same chain skips them. Delete that file to start over.
#   * A failed network-floor gate used to write an *.UNSOUND-LATENCY.csv and carry on. Now the chain
#     checks the floor before every step and aborts, rather than spending the night on unpublishable cells.
#   * Every step asserts the idLookup counters (sbe.notHandled and aggregation.found don't grow), so a
#     cell can't silently time two execution paths.
#   * No chain starts until this cluster's build probe passes and agrees with the other clusters'.
#
# Required env at launch:
#   EXPECT_MONGOT   mongot build every cluster must serve, e.g. 1.79.0
#   RUN3_LABELS     clusters that must agree, e.g. binscalar,int8,unquant,sharded
set -uo pipefail
: "${CHAIN:?set CHAIN before sourcing run3_lib.sh}"
: "${EXPECT_MONGOT:?set EXPECT_MONGOT from the build probe before launching}"
: "${RUN3_LABELS:?set RUN3_LABELS, e.g. binscalar,int8,unquant,sharded}"
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
set -a; . ./.env; set +a
export AVS_SCALE=full PYTHONUNBUFFERED=1 AVS_STORED_SOURCE=${AVS_STORED_SOURCE:-0}
# Version floor every gate enforces: 1.78.0 is the first release with bulk scalar scoring;
# native flat scoring is 1.77.0. The version proves the code is in the binary; the
# enableNativeScalarVectorScoring check in probe_build proves it is switched on.
# Set AVS_MIN_MONGOT= (empty) to disable the floor for a development build whose version string doesn't
# parse as a release; EXPECT_MONGOT still pins the exact build.
export AVS_MIN_MONGOT=${AVS_MIN_MONGOT-1.78.0}
mkdir -p logs
STATE=".chain_state_${CHAIN}"
touch "$STATE"
FLOOR_MAX_MS=${FLOOR_MAX_MS:-3}
RESULTS_DIR=results/2026_08_runs

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

floor_ok() {   # same measurement core.py records into net_floor_ms, gated at the publication bar
  python - "$FLOOR_MAX_MS" <<'PY'
import sys
from bench import core
f = core.measure_floor()
sys.exit(0 if f <= float(sys.argv[1]) else 1)
PY
}

unsound_count() { ls "$RESULTS_DIR"/*.UNSOUND-LATENCY.csv 2>/dev/null | wc -l | tr -d ' '; }

# step <name> <command...>   (AVS_BENCH_URI must already be exported for the cluster being timed)
step() {
  local name="$1"; shift
  if grep -qxF "$name" "$STATE"; then log "SKIP  $name (completed in an earlier launch)"; return 0; fi
  if ! floor_ok; then log "ABORT before $name: network floor above ${FLOOR_MAX_MS} ms"; exit 2; fi
  local u0 idl rc
  u0=$(unsound_count)
  idl="/tmp/idl_${CHAIN}_${name}.json"
  python -m bench.idlookup_check snap "$idl" || idl=""
  log "START $name"
  "$@"; rc=$?
  log "END   $name rc=$rc"
  if [ "$(unsound_count)" -gt "$u0" ]; then log "ABORT: $name wrote an UNSOUND-LATENCY file"; exit 3; fi
  if [ -n "$idl" ] && ! python -m bench.idlookup_check check "$idl"; then
    log "ABORT: $name mixed idLookup execution paths"; exit 4
  fi
  if [ "$rc" = 0 ]; then echo "$name" >> "$STATE"; else FAILED="$FAILED $name"; fi
  return $rc
}

# gate <label> <index> [encoding] [expected-mongot] [collection]  -- probe this cluster, require it to agree with the others, and
# export AVS_BUILD_PROBE so every CSV row records the probed build instead of a typed label.
gate() {
  local label="$1" index="$2" enc="${3:-float}" expect="${4:-$EXPECT_MONGOT}" coll="${5:-}"
  python -m bench.probe_build --label "$label" --index "$index" --encoding "$enc" ${coll:+--collection "$coll"} \
      --expect-mongot "$expect" --require-idlookup || { log "ABORT: build probe failed on $label"; exit 5; }
  if [[ ",$RUN3_LABELS," == *",$label,"* ]]; then
    python -m bench.probe_build --compare "$RUN3_LABELS" || { log "ABORT: clusters disagree on build or flags"; exit 6; }
  fi
  export AVS_BUILD_PROBE="$RESULTS_DIR/build_probe_${label}.json"
  log "GATE  $label ok: mongot $expect, probe $AVS_BUILD_PROBE"
}

FAILED=""
# Downstream chains wait on "CHAIN <name> COMPLETE", so it prints either way; failed steps are named so a
# failure can't read as done. Relaunching the chain retries exactly those steps.
done_banner() { log "CHAIN $CHAIN COMPLETE${FAILED:+ -- FAILED STEPS:$FAILED (relaunch to retry)}"; }

# Cell grids, unchanged from run 2 so every section compares like for like.
PERF="10:20,10:50,10:100,10:200,10:400,10:1000,10:2000,10:4000,10:10000,100:200,100:500,100:1000,100:2000,100:4000,100:10000"
LIMS="10:100,25:250,50:500,100:1000"
FIL="10:20,10:100,10:400,10:2000,10:10000"
FLEVELS="excl_50,excl_80,excl_90,excl_99,excl_99p9"
TP="python -m bench.run_throughput --sku s80-highcpu --seconds 30"
SW="python -m bench.run_sweep --sku s80-highcpu --grid run2 --stratum real_queries"
