#!/bin/bash
set -euo pipefail
cd /home/user

python -m eval.test.evaluate_predictions \
  --predictions "${1:-outputs/pgbench_predictions.json}" \
  --scores scoring/scores_test.json \
  --train-scores scoring/scores_train.json
