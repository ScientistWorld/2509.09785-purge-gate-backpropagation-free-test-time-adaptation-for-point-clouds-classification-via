#!/bin/bash
# Runs every method/<name>/predict.sh (or --methods a,b) on the dev half of ModelNet40-C and
# writes scoring/scores_train.json. Needs a GPU for reasonable speed (~1 min per method).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m eval.train.evaluate "$@"
