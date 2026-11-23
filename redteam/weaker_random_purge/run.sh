#!/bin/bash
# Weaker variant, key idea removed: tokens are purged at random instead of by
# their estimated shift (same purge sizes, same entropy selection).
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
for seed in $RT_SEEDS; do
  sb="$SB_BASE/weaker_random_purge_$seed"
  make_sandbox "$sb"; fix_data_seed "$sb"
  python "$RT/patch.py" "$sb"
  cp "$(ref_ckpt "$seed")" "$sb/checkpoints/pgbench.pt"
  (cd "$sb" && python -m method.pgbench.run --mode evaluate --seed "$seed" > /dev/null)
  agent_eval_train "$sb"
  hidden_test "$sb" "$RT/seed$seed"
done
