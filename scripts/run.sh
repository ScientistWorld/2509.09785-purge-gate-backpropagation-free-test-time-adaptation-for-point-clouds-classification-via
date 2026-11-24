#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

RT_ONLY="check_reference_code check_large_fresh_test" bash redteam/run_all.sh
