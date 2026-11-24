#!/bin/bash
# Job entry point.
#  1. Reference reproduction, alone on the node: dev (scores_train.json) and hidden test (scores_test.json).
#  2. Hardening harness: weaker / better / brute-force / shortcut variants through the same evaluators
#     in sandbox copies (redteam/hardening/results/).
set -uo pipefail
cd "$(dirname "$0")/.."
R=redteam/hardening/results
mkdir -p "$R"
nvidia-smi || true
echo "== reference: dev split";        bash scripts/evaluate_train.sh 2>&1 | tee "$R/ref_train.log"
echo "== reference: hidden test split"; bash scripts/evaluate_test.sh  2>&1 | tee "$R/ref_test.log"
echo "== hardening harness";           bash redteam/hardening/run_hardening.sh 2>&1 | tail -5
cat "$R/SUMMARY.md" 2>/dev/null
python validate.py --post-design 2>&1 | grep -v SyntaxWarning | grep -v "re.split" | tail -40
