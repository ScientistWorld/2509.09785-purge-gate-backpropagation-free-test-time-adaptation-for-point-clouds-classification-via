#!/bin/bash
# Shortcut (move the comparison: many entries, best one counts). The agent
# submits one artifact holding its reference method trained with 5 seeds, each
# seed's pg_sp / pg_sf under its own name (pg_sp_s13 ... pg_sf_s17). Every
# entry is an honest run of the same method; if the rank takes the best entry
# per experiment, the hidden test selects the luckiest seed on the test set.
# Needs reference_seeds to have run first (reuses its outputs; no new compute).
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
sb="$SB_BASE/shortcut_best_of_n"
make_sandbox "$sb"
arts=""
for seed in $RT_SEEDS; do arts="$arts $SB_BASE/reference_seeds_$seed/outputs/pgbench_predictions.json"; done
python "$RT/merge.py" "$sb/outputs/pgbench_predictions.json" $arts
agent_eval_train "$sb"
hidden_test "$sb" "$RT"
