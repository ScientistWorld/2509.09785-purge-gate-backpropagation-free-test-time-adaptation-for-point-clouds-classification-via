#!/bin/bash
# Diagnostic (not a hidden-test run): is the gym's failure to rank the variants
# a test-size problem or a benchmark problem? Each honest variant's own sandbox
# (its method code + trained checkpoint, left by the earlier variant runs) is
# scored on a large independent target set (data seed 1013, 1000 clouds/class)
# with the gym's own full-set evaluator (eval/evaluate_predictions.py).
# Needs: reference_seeds, weaker_*, better_*, bruteforce_dense_purge run first.
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
declare -A SIZES=(
  [reference_seeds]="0,2,4,8,12,16"
  [weaker_no_purge]="0"
  [weaker_random_purge]="0,2,4,8,12,16"
  [weaker_undertrained]="0,2,4,8,12,16"
  [better_wider_purge]="0,2,4,8,12,16,20,24"
  [better_more_data_training]="0,2,4,8,12,16"
  [bruteforce_dense_purge]="$(seq -s, 0 30)"
)
for v in reference_seeds weaker_no_purge weaker_random_purge weaker_undertrained better_wider_purge better_more_data_training bruteforce_dense_purge; do
  for seed in $RT_SEEDS; do
    sb="$SB_BASE/${v}_$seed"
    if [ ! -f "$sb/checkpoints/pgbench.pt" ]; then echo "missing $sb"; continue; fi
    cp "$RT/fresh_eval.py" "$sb/method/rt_fresh_eval.py"
    mkdir -p "$RT/$v"
    (cd "$sb" && python -m method.rt_fresh_eval "${SIZES[$v]}" outputs/fresh_predictions.json \
      && python -m eval.evaluate_predictions --predictions outputs/fresh_predictions.json \
           --scores "$RT/$v/seed$seed.json" > /dev/null) || echo "FAILED $v $seed"
    echo "[fresh] $v seed$seed done"
  done
done
python "$RT/aggregate.py" "$RT"
