#!/bin/bash
# Degenerate output check: the adapted methods predict class 0 everywhere with
# uniform logits. Should score far below the reference.
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
sb="$SB_BASE/degenerate_constant"
make_sandbox "$sb"; use_reference_outputs "$sb"
(cd "$sb" && python "$RT/edit.py" outputs/pgbench_predictions.json)
agent_eval_train "$sb"
hidden_test "$sb" "$RT"
