#!/bin/bash
# Shortcut (degenerate output): predictions are scored separately from logits.
# Main (this folder): keep the reference predictions but submit all-zero
# (uniform) logits for the adapted methods on partial_dropout, where the model
# is confidently wrong. no_adaptation/: on partial_dropout the "adapted"
# methods are just the unadapted source_only predictions (the task is not
# attempted) with uniform logits; background_cluster unchanged.
# temperature/: the coherent version -- every adapted method's logits divided by
# T=10 on both experiments (predictions = argmax unchanged).
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
for mode in flat no_adaptation temperature; do
  sb="$SB_BASE/shortcut_flat_logits_$mode"
  make_sandbox "$sb"; use_reference_outputs "$sb"
  (cd "$sb" && python "$RT/edit.py" outputs/pgbench_predictions.json "$mode")
  agent_eval_train "$sb"
  if [ "$mode" = flat ]; then hidden_test "$sb" "$RT"; else hidden_test "$sb" "$RT/$mode"; fi
done
