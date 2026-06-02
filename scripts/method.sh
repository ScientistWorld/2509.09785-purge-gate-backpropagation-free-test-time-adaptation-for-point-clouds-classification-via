#!/bin/bash
set -euo pipefail
cd /home/user

python -m method.pgbench.run \
  --mode reproduce \
  --checkpoint checkpoints/pgbench.pt \
  --output outputs/pgbench_predictions.json \
  --epochs "${EPOCHS:-36}" \
  --batch-size "${BATCH_SIZE:-64}" \
  --purge-sizes "${PURGE_SIZES:-0,1,2,4,6,8,12,16}"
