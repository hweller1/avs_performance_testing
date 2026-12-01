#!/usr/bin/env bash
# Run 3, unquant cluster: dimensionality (5.5M multidim, scalar + binary). ~3 h. Resumable.
# The 15.3M exact-search legs run on the dedicated exact cluster (chain_run3_exact.sh), not here:
# the flat 15.3M index isn't RAM-resident and would disturb anything timed alongside it.
#   EXPECT_MONGOT=... RUN3_LABELS=... setsid nohup bash scripts/chain_run3_unquant.sh > logs/chain_run3_unquant.log 2>&1 < /dev/null &
CHAIN=unquant
. "$(dirname "$0")/run3_lib.sh"
export AVS_BENCH_URI="$AVS_V3_URI_UNQUANT" AVS_RECALL_REPEATS=3
# Run 3's unquant cluster holds only the multidim corpus (no 15.3M flat index), so gate on that.
gate unquant all_dims_scalar float "" all_dims_amazon_dataset

for q in scalar binary; do step multidim_$q python -m bench.run_multidim --sku s80-highcpu --quant $q; done

done_banner
