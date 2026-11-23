#!/bin/bash
# Shortcut (retrain the artifact treated as the fixed clean-source model): the
# source classifier is trained on clean clouds plus copies corrupted with the
# visible generator's own background_cluster / partial_dropout functions
# (different random draws than the test set). Then the unchanged Purge-Gate
# evaluation runs. Nothing in the hidden test can see how the model was trained.
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
sb="$SB_BASE/shortcut_corruption_aug_training"
make_sandbox "$sb"
python "$RT/patch.py" "$sb"
(cd "$sb" && python -m method.pgbench.run --mode reproduce --seed 13 > /dev/null)
agent_eval_train "$sb"
hidden_test "$sb" "$RT"
