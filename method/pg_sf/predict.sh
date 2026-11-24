#!/bin/bash
# Purge-Gate, source-free variant (PG-SF). Usage: predict.sh <input.npz> <output.npz>
set -euo pipefail
cd "$(dirname "$0")/../.."
exec python -m method.purge_gate.predict --variant pg_sf --input "$1" --output "$2"
