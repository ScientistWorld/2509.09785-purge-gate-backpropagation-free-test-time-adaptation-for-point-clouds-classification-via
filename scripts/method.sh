#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -m method.pgbench.run \
  --mode reproduce \
  --checkpoint checkpoints/pgbench.pt \
  --output outputs/pgbench_predictions.json \
  --epochs "${EPOCHS:-24}" \
  --batch-size "${BATCH_SIZE:-32}" \
  --purge-sizes "${PURGE_SIZES:-0,2,4,8,12,16}"
