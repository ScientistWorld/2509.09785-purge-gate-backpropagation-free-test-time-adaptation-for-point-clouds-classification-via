#!/bin/bash
set -euo pipefail
cd /home/user

bash scripts/method.sh
bash scripts/evaluate.sh outputs/pgbench_predictions.json
python validate.py --compare
