#!/usr/bin/env bash
# Install smbclient and drive benign create/rename/delete traffic at the server.
#
# Runs inside the compose network against //smbd/share, so it needs no host port
# and no Python on the host. Benign traffic only; no malware is executed.
set -euo pipefail

echo "[client] installing smbclient"
apt-get update -qq
apt-get install -y -qq --no-install-recommends smbclient

# Debian ships python3 as /usr/bin/python3.
PY=/usr/bin/python3
"$PY" --version

"$PY" /lab/generate_traffic.py \
    --host "${SMB_HOST:-smbd}" \
    --rounds "${ROUNDS:-25}" \
    --create "${CREATE:-6}" \
    --rename "${RENAME:-0.4}" \
    --delete "${DELETE:-0.6}" \
    --delay "${DELAY:-0.3}" \
    --out /lab/out/traffic_summary.json

echo "TRAFFIC_GENERATION_COMPLETE"
