#!/usr/bin/env bash
# Install dependencies and train the models.
# Linux/macOS equivalent of setup.bat.
set -euo pipefail

cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"

echo "=============================================================="
echo "  Ransomware Detection - Setup"
echo "=============================================================="

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "ERROR: $PYTHON not found. Set PYTHON=/path/to/python and retry." >&2
  exit 1
fi

echo "Python: $("$PYTHON" --version)"
echo
echo "Installing dependencies..."
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install -r requirements.txt

echo
echo "Running the full trace-based evaluation..."
echo "Results are written to results/ and are version-controlled."
"$PYTHON" -m ml.train

echo
echo "Setup complete. Start the dashboard with ./run.sh"
