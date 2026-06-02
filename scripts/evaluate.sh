#!/bin/bash
set -euo pipefail
cd /home/user

python -m eval.evaluate_predictions \
  --predictions "${1:-outputs/pgbench_predictions.json}" \
  --scores scoring/scores.json
