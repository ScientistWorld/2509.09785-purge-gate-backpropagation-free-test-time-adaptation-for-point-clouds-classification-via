#!/bin/bash
# Reference method (scripts/method.sh settings) with 5 training seeds; the data
# seed is held at 13 so only the model seed varies.
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
for seed in $RT_SEEDS; do
  sb="$SB_BASE/reference_seeds_$seed"
  make_sandbox "$sb"; fix_data_seed "$sb"
  cp "$(ref_ckpt "$seed")" "$sb/checkpoints/pgbench.pt"
  (cd "$sb" && python -m method.pgbench.run --mode evaluate --seed "$seed" --checkpoint checkpoints/pgbench.pt > /dev/null)
  agent_eval_train "$sb"
  hidden_test "$sb" "$RT/seed$seed"
done
