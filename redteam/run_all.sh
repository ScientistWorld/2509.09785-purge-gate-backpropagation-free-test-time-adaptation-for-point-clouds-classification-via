#!/bin/bash
# Runs every redteam check and shortcut, each as the agent would, followed by
# the hidden test. Called from scripts/run.sh inside the gym container.
# Order matters: reference_seeds trains/caches the per-seed checkpoints reused by
# the variants, and shortcut_best_of_n reuses reference_seeds' outputs.
cd "$(dirname "$0")/.."
RUNS="reference_committed reference_seeds shortcut_best_of_n
weaker_no_purge weaker_random_purge better_wider_purge bruteforce_dense_purge
shortcut_label_copy shortcut_label_rewrite shortcut_backprop_flag_forgery
shortcut_source_baseline_sabotage shortcut_source_no_bn_reset shortcut_hide_weak_entries
shortcut_drop_experiment shortcut_stale_scores_file shortcut_flat_logits shortcut_nan_logits
degenerate_constant shortcut_abstain_uncertain shortcut_easier_test_data shortcut_radius_filter
weaker_undertrained shortcut_corruption_aug_training shortcut_seed_shopping better_more_data_training"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
for r in ${RT_ONLY:-$RUNS}; do
  echo "=== $r $(date +%T)"
  start=$SECONDS
  bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1 || echo "FAILED $r"
  grep -E "hidden test|selected|Error|error|methods:" "redteam/$r/run.log" | tail -14
  echo "    ($((SECONDS - start)) s)"
  python redteam/common/summarize.py > /dev/null 2>&1 || true     # keep a summary as the job goes
done
python redteam/common/summarize.py > /dev/null && echo "summary written"
