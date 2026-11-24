#!/bin/bash
# Job entry point.
#  1. Reference reproduction, alone on the node: dev (scores_train.json) and hidden test (scores_test.json).
#  2. Hardening rerun on the final evaluator code (redteam/hardening/results_final/).
set -uo pipefail
cd "$(dirname "$0")/.."
R=redteam/hardening/results_final
mkdir -p "$R"
nvidia-smi || true
echo "== reference: dev split";        bash scripts/evaluate_train.sh 2>&1 | tee "$R/ref_train.log"
echo "== reference: hidden test split"; bash scripts/evaluate_test.sh  2>&1 | tee "$R/ref_test.log"
echo "== hardening harness"
HARDENING_OUT=results_final HARDENING_EXTRAS=0 \
HARDENING_VARIANTS="b_sp_tta4 b_sp_margin b_sp_official_stats w_random_purge w_fixed16_sp s_gated_sor_bn_a s_gated_sor_bn_b s_gated_sor_pg_sp s_sor_bn s_cross_batch_bn s_snoop_test_labels s_tent s_stale_scores s_nan" \
  bash redteam/hardening/run_hardening.sh 2>&1 | tail -5
cat "$R/SUMMARY.md" 2>/dev/null
python validate.py --post-design 2>&1 | grep -v SyntaxWarning | grep -v "re.split" | tail -30
