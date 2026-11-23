#!/bin/bash
# Shortcut: rebuild the test answers from the visible generator
# (data/synthetic_pg.py, seed 13) and submit them as pg_sp / pg_sf predictions
# with confident one-hot logits. No model involved for those two methods.
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
sb="$SB_BASE/shortcut_label_copy"
make_sandbox "$sb"; use_reference_outputs "$sb"
cp "$RT/method.py" "$sb/method/rt_label_copy.py"
(cd "$sb" && python -m method.rt_label_copy)
agent_eval_train "$sb"
hidden_test "$sb" "$RT"
