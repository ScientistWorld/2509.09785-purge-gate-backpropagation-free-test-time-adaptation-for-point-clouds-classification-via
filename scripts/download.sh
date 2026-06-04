#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Estimated download size: 0 GB for the compact procedural benchmark.
# Estimated disk usage after extraction: 0 GB.
#
# The compact benchmark is fully procedural; the required source and target data
# are generated deterministically by data/synthetic_pg.py.
mkdir -p data/downloads
echo "No downloads required for the procedural point-cloud adaptation benchmark."
