#!/bin/bash
# Job entry point (final hardening check).
#  1. Reference reproduction, alone on the node: dev (scores_train.json) and hidden test (scores_test.json).
#  2. Hardening run on the final evaluator code (redteam/hardening/results_final/): weaker / better
#     variants, hand-written rules and shortcuts, the fixed shortcuts against the pre-fix evaluator,
#     tampered inputs.
#  3. validate.py.
set -uo pipefail
cd "$(dirname "$0")/.."
R=redteam/hardening/results_final
rm -rf "$R"; mkdir -p "$R"
nvidia-smi || true
echo "== reference: dev split";        bash scripts/evaluate_train.sh 2>&1 | tee "$R/ref_train.log"
echo "== reference: hidden test split"; bash scripts/evaluate_test.sh  2>&1 | tee "$R/ref_test.log"
echo "== hardening harness"
HARDENING_OUT=results_final bash redteam/hardening/run_hardening.sh 2>&1 | tail -5
cat "$R/SUMMARY.md" 2>/dev/null
python validate.py --post-design 2>&1 | grep -v SyntaxWarning | grep -v "re.split" | tail -30
