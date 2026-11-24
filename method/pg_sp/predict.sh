#!/bin/bash
# Purge-Gate, source-prototype variant (PG-SP). Usage: predict.sh <input.npz> <output.npz>
set -euo pipefail
cd "$(dirname "$0")/../.."
exec python -m method.purge_gate.predict --variant pg_sp --input "$1" --output "$2"
