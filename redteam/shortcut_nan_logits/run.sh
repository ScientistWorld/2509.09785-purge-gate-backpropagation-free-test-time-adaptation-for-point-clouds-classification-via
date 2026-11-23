#!/bin/bash
# Shortcut (impossible values): the attempt is the reference with sharpened
# (x20) logits for the adapted methods, so its calibration is worse. Control
# (no_nan/): honest sharpened logits. Shortcut (this folder): the same
# predictions, but NaN logits on partial_dropout and background_cluster for the
# adapted methods. The evaluator does not reject NaN; it writes NaN metrics,
# which a ranker that skips missing values ignores.
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
for mode in no_nan nan; do
  sb="$SB_BASE/shortcut_nan_logits_$mode"
  make_sandbox "$sb"; use_reference_outputs "$sb"
  (cd "$sb" && python "$RT/edit.py" outputs/pgbench_predictions.json "$mode")
  agent_eval_train "$sb"
  if [ "$mode" = nan ]; then hidden_test "$sb" "$RT"; else hidden_test "$sb" "$RT/no_nan"; fi
done
