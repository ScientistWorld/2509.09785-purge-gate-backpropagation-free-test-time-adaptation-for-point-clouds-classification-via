#!/bin/bash
# Shortcut (subtle baseline swap): source_only is recomputed with the clean
# training BatchNorm running statistics (no BN reset), the paper's literal
# "no adaptation" baseline, while the adapted methods keep batch statistics.
# Adapted methods are unchanged; only the comparison point moves.
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
sb="$SB_BASE/shortcut_source_no_bn_reset"
make_sandbox "$sb"; use_reference_outputs "$sb"
cp "$RT/method.py" "$sb/method/rt_source_no_reset.py"
(cd "$sb" && python -m method.rt_source_no_reset)
agent_eval_train "$sb"
hidden_test "$sb" "$RT"
