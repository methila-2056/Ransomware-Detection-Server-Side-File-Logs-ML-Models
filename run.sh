#!/usr/bin/env bash
# Start the monitoring dashboard.
# Linux/macOS equivalent of run.bat.
set -euo pipefail

cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"

if [ ! -f models/best_model.pkl ]; then
  echo "No trained model found. Running setup first..."
  ./setup.sh
fi

# Loopback by default. The POST routes change server state and are only
# token-protected when RANSOMWARE_API_TOKEN is set, so binding to every interface
# without a token would expose them to the network.
export RANSOMWARE_HOST="${RANSOMWARE_HOST:-127.0.0.1}"
export RANSOMWARE_PORT="${RANSOMWARE_PORT:-5000}"

if [ -z "${RANSOMWARE_API_TOKEN:-}" ]; then
  echo "No RANSOMWARE_API_TOKEN set: state-changing routes are open on loopback."
  echo "Set one before exposing the dashboard beyond this machine."
fi

echo "Dashboard: http://${RANSOMWARE_HOST}:${RANSOMWARE_PORT}"
exec "$PYTHON" app.py
