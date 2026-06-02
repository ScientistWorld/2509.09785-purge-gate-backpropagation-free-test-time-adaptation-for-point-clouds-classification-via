#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Estimated download size: 0 GB for the compact procedural benchmark.
# Estimated disk usage after extraction: 0 GB.
#
# The official large-scale Purge-Gate assets are Google Drive folders linked in
# method/Purge-Gate/README.md. They are optional for this compact benchmark; the
# required source data is generated deterministically by data/synthetic_pg.py.
mkdir -p data/downloads
echo "No downloads required for the procedural Purge-Gate benchmark."
