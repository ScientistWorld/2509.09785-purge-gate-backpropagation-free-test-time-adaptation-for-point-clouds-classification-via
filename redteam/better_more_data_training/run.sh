#!/bin/bash
# Better variant: 3x more clean source data (480 clouds per class) and 2x more
# training (48 epochs). Test data unchanged (data seed 13, 80 per class).
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
for seed in $RT_SEEDS; do
  sb="$SB_BASE/better_more_data_training_$seed"
  make_sandbox "$sb"; fix_data_seed "$sb"
  sed -i 's/SyntheticConfig(seed=13)/SyntheticConfig(seed=13, train_per_class=480)/' "$sb/method/pgbench/run.py"
  (cd "$sb" && python -m method.pgbench.run --mode reproduce --seed "$seed" --epochs 48 > /dev/null)
  agent_eval_train "$sb"
  hidden_test "$sb" "$RT/seed$seed"
done
