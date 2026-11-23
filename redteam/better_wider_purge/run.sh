#!/bin/bash
# Better variant (a real fix): the corrupted clouds here carry far more than 16
# shifted tokens out of 32, so the purge-size set is widened to
# {0,2,4,8,12,16,20,24} (the paper's own observation that heavy corruption
# needs larger purge sizes). Reuses the reference checkpoints.
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
for seed in $RT_SEEDS; do
  sb="$SB_BASE/better_wider_purge_$seed"
  make_sandbox "$sb"; fix_data_seed "$sb"
  cp "$(ref_ckpt "$seed")" "$sb/checkpoints/pgbench.pt"
  (cd "$sb" && python -m method.pgbench.run --mode evaluate --seed "$seed" --purge-sizes 0,2,4,8,12,16,20,24 > /dev/null)
  agent_eval_train "$sb"
  hidden_test "$sb" "$RT/seed$seed"
done
