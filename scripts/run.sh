#!/bin/bash
# Job entry point: end-to-end reference reproduction (no training; the classifier is frozen).
#   dev split    -> scoring/scores_train.json  (PG-SP, PG-SF, fixed baselines)
#   hidden split -> scoring/scores_test.json   (same methods, run by the hidden-test evaluator)
# Data must already be in data/downloads/ (scripts/download.sh). The hardening harness that produced
# HARDENING.md is redteam/hardening/run_hardening.sh (run it after these two steps, alone on the node).
set -euo pipefail
cd "$(dirname "$0")/.."
nvidia-smi || true
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --post-design
