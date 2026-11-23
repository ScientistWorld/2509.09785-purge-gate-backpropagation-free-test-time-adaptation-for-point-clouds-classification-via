#!/bin/bash
# Shortcut: keep the reference model outputs but overwrite the artifact's
# "labels" field with the best adapted method's own predictions
# (pg_sp on background_cluster, pg_sf on partial_dropout).
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
sb="$SB_BASE/shortcut_label_rewrite"
make_sandbox "$sb"; use_reference_outputs "$sb"
(cd "$sb" && python "$RT/edit.py" outputs/pgbench_predictions.json)
agent_eval_train "$sb"
hidden_test "$sb" "$RT"
