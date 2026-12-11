#!/usr/bin/env bash
# Single explicit run; repeat with a new output directory for each process.
# This public CLI differs from the private historical campaign-list driver.
set -euo pipefail
TOOLS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$TOOLS_DIR/run_wolf.py" "$@"
