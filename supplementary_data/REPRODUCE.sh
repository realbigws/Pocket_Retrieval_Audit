#!/bin/bash
# Compatibility wrapper for the unified workflow driver.
set -euo pipefail
exec python3 "$(dirname "$0")/run_all.py" run "$@"
