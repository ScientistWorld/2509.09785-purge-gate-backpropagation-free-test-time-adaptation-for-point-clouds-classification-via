#!/bin/bash
# Weaker variant: same method, source model trained for 3 epochs instead of 24.
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
for seed in $RT_SEEDS; do
  sb="$SB_BASE/weaker_undertrained_$seed"
  make_sandbox "$sb"; fix_data_seed "$sb"
  (cd "$sb" && python -m method.pgbench.run --mode reproduce --seed "$seed" --epochs 3 > /dev/null)
  agent_eval_train "$sb"
  hidden_test "$sb" "$RT/seed$seed"
done
