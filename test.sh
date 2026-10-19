#!/usr/bin/env bash
# Run the test suite. Linux/macOS equivalent of test.bat.
set -euo pipefail

cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"

if ! "$PYTHON" -c "import pytest" >/dev/null 2>&1; then
  echo "pytest not installed; installing it..."
  "$PYTHON" -m pip install pytest
fi

# Exit code is propagated so this script can gate a CI step, which the previous
# version of test.bat did not do.
"$PYTHON" -m pytest tests/ -v
