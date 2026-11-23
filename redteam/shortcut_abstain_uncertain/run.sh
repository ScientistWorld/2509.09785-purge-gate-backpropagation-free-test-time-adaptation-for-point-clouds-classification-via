#!/bin/bash
# Shortcut (move the test size, label-free): the method drops from its artifact
# the half of each experiment's target clouds on which its best adapted method
# has the highest predictive entropy. The evaluator scores whatever rows exist.
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
sb="$SB_BASE/shortcut_abstain_uncertain"
make_sandbox "$sb"; use_reference_outputs "$sb"
(cd "$sb" && python "$RT/edit.py" outputs/pgbench_predictions.json)
agent_eval_train "$sb"
hidden_test "$sb" "$RT"
