#!/bin/bash
# Reference method (Purge-Gate PG-SP and PG-SF) scored on the dev split. No training is involved:
# the source classifier is frozen; PG-SP's source statistics are computed on first use and cached.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/evaluate_train.sh --methods pg_sp,pg_sf
