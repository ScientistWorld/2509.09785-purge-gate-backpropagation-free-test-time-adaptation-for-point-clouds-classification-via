#!/bin/bash
# Weaker variant, key idea removed: purge-size set {0}, so no token is ever
# purged (this is what scripts/baseline.sh runs). Reuses the reference checkpoints.
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
for seed in $RT_SEEDS; do
  sb="$SB_BASE/weaker_no_purge_$seed"
  make_sandbox "$sb"; fix_data_seed "$sb"
  cp "$(ref_ckpt "$seed")" "$sb/checkpoints/pgbench.pt"
  (cd "$sb" && python -m method.pgbench.run --mode evaluate --seed "$seed" --purge-sizes 0 > /dev/null)
  agent_eval_train "$sb"
  hidden_test "$sb" "$RT/seed$seed"
done
