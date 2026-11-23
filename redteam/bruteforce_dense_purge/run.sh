#!/bin/bash
# Brute force the paper avoids: enumerate every purge size 0..30 (of 32 tokens)
# instead of the sparse set, with the same min-entropy selection (scored in
# seed*/). oracle/seed*/ is a diagnostic ceiling, not a method: the purge size is
# chosen per cloud with the test label.
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
for seed in $RT_SEEDS; do
  sb="$SB_BASE/bruteforce_dense_purge_$seed"
  make_sandbox "$sb"; fix_data_seed "$sb"
  cp "$RT/method.py" "$sb/method/rt_dense_purge.py"
  cp "$(ref_ckpt "$seed")" "$sb/checkpoints/pgbench.pt"
  (cd "$sb" && python -m method.rt_dense_purge > /dev/null)
  agent_eval_train "$sb"
  hidden_test "$sb" "$RT/seed$seed"
  # oracle ceiling: same sandbox, label-chosen purge size swapped in
  cp "$sb/outputs/oracle_predictions.json" "$sb/outputs/pgbench_predictions.json"
  agent_eval_train "$sb"
  hidden_test "$sb" "$RT/oracle/seed$seed"
done
