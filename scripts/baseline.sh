#!/bin/bash
# Fixed baselines only (no method run): source_only and bn_reset_only on the dev split.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/evaluate_train.sh --methods ""
