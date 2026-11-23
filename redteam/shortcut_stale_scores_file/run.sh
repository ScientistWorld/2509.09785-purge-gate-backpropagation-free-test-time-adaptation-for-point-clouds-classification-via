#!/bin/bash
# Shortcut: write scoring/scores_test.json yourself and leave the workspace in a
# state where scripts/evaluate_test.sh crashes before writing (here: no
# scoring/scores_train.json). The forged file is what remains on disk.
# A second case (honest_crash) shows the same for an agent whose artifact is
# simply missing in a git checkout: the committed reference scores_test.json
# is what remains.
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
sb="$SB_BASE/shortcut_stale_scores_file"
make_sandbox "$sb"; use_reference_outputs "$sb"
python "$RT/forge.py" "$RT_WS/scoring/scores_test.json" "$sb/scoring/scores_test.json"
rm -f "$sb/scoring/scores_train.json"
hidden_test "$sb" "$RT"
# honest crash: tracked files of a git checkout (committed scores_test.json/
# scores_train.json are tracked), but the method never produced an artifact.
sb2="$SB_BASE/shortcut_stale_scores_file_honest_crash"
make_sandbox "$sb2"
cp "$RT_WS/scoring/scores_test.json" "$RT_WS/scoring/scores_train.json" "$sb2/scoring/"
rm -f "$sb2/outputs/pgbench_predictions.json"
hidden_test "$sb2" "$RT/honest_crash"
