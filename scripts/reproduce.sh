#!/bin/bash
# End-to-end reference reproduction (data must already be in data/downloads; see download.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --post-design
