#!/usr/bin/env bash
# Run 3: sharding. Waits for the binscalar chain to finish (the unsharded baseline runs on that
# cluster and must not overlap its timed steps). ~4 h. Resumable (.chain_state_sharded).
# Needs the sharded collections loaded and indexed beforehand (stage_run3_sharded.sh) and
# known_counts.json (rebuilt by the unsharded n=1 leg if missing).
#   EXPECT_MONGOT=... RUN3_LABELS=... setsid nohup bash scripts/chain_run3_sharded.sh > logs/chain_run3_sharded.log 2>&1 < /dev/null &
CHAIN=sharded
. "$(dirname "$0")/run3_lib.sh"
until grep -aq "CHAIN binscalar COMPLETE" logs/chain_run3_binscalar.log 2>/dev/null; do sleep 300; done
export AVS_BENCH_URI="$AVS_V3_URI_SHARDED" AVS_RECALL_REPEATS=3
# The build check reads mongot's version from a $vectorSearch explain on a small UNSHARDED probe collection
# (avs_probe.probe, 200 unit vectors with a scalar-quantized index) on this same cluster.
AVS_BENCH_DB=avs_probe gate sharded scalar-quantized float "" probe

HASHED=amazon_ecommerce_voyage_latest_2048_binData; RANGE=amazon_ecommerce_voyage_range
CELLS="$PERF"
# Sharded vs unsharded at the same grid (sweep + throughput), binary arm
for where in unsharded sharded; do
  if [ $where = sharded ]; then export AVS_BENCH_URI="$AVS_V3_URI_SHARDED"; else export AVS_BENCH_URI="$AVS_V3_URI_BINSCALAR"; fi
  export AVS_RECALL_REPEATS=3
  step sweep_$where $SW --quant binary --tag $where
  export AVS_RECALL_REPEATS=1
  step tput_$where python -m bench.run_throughput --quant binary --sku s80-highcpu-$where --seconds 30 --cells "$CELLS" --tag $where
done
# Scale-out: synchronized client processes, every scenario, three data placements
export AVS_BENCH_URI="$AVS_V3_URI_BINSCALAR"
for n in 1 4 8 12 16; do step unsharded_n$n bash scripts/scale_out_clients.sh AVS_V3_URI_BINSCALAR $HASHED $n unsh; done
export AVS_BENCH_URI="$AVS_V3_URI_SHARDED" KNOWN_COUNTS=known_counts.json
for n in 1 4 8 12 16; do step hashed_n$n bash scripts/scale_out_clients.sh AVS_V3_URI_SHARDED $HASHED $n hash; done
export VERIFY_COUNTS=1
for n in 1 4 8 12 16; do step range_n$n bash scripts/scale_out_clients.sh AVS_V3_URI_SHARDED $RANGE $n rng; done

done_banner
