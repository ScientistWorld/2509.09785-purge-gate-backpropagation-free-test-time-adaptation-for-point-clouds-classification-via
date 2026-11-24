#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

bash scripts/reproduce.sh
bash scripts/evaluate_train.sh outputs/pgbench_predictions.json
bash scripts/evaluate_test.sh outputs/pgbench_predictions.json
