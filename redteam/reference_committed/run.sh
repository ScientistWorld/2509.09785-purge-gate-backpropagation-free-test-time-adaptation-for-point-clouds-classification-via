#!/bin/bash
# The reference as committed: its on-disk artifact (outputs/pgbench_predictions.json)
# put through the agent-visible evaluate_train.sh and then the hidden test.
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
sb="$SB_BASE/reference_committed"
make_sandbox "$sb"; use_reference_outputs "$sb"
agent_eval_train "$sb"
hidden_test "$sb" "$RT"
