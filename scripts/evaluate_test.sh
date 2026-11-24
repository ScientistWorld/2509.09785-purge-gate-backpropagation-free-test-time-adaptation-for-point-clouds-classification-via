#!/bin/bash
# Hidden test: runs every method/<name>/predict.sh on the hidden half of ModelNet40-C and
# writes scoring/scores_test.json. Takes no arguments.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m eval.test.evaluate
