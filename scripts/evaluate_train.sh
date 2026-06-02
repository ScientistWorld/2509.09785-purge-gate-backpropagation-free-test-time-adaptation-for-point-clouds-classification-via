#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -m eval.train.evaluate_predictions \
  --predictions "${1:-outputs/pgbench_predictions.json}" \
  --scores scoring/scores_train.json
