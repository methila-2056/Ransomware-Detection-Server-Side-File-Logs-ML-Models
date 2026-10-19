#!/usr/bin/env bash
# End-to-end verification of the SMB testbed against ml.ingest.
#
# NOT EXECUTED. This script has never been run, because the Docker daemon was
# unavailable on the development machine. It is written to fail loudly: any
# stage that cannot complete exits non-zero, so it cannot be mistaken for a
# passing check.
set -euo pipefail

cd "$(dirname "$0")"

REPO_ROOT="$(cd ../.. && pwd)"
PYTHON="${PYTHON:-python3}"
LOG_FILE="smbd.log"

cleanup() {
  echo
  echo "stopping the stack..."
  docker compose down -v >/dev/null 2>&1 || true
}
trap cleanup EXIT

fail() {
  echo "FAIL: $1" >&2
  exit 1
}

echo "=============================================================="
echo "  SMB testbed verification"
echo "=============================================================="

command -v docker >/dev/null 2>&1 || fail "docker is not installed"
docker info >/dev/null 2>&1 || fail "the docker daemon is not running"

echo "starting the stack..."
docker compose up -d || fail "docker compose up failed"

echo "waiting for smbd..."
for _ in $(seq 1 30); do
  if docker exec ransomware-lab-smbd smbclient -L localhost -N >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
docker exec ransomware-lab-smbd smbclient -L localhost -N >/dev/null 2>&1 \
  || fail "smbd did not become ready"

echo "generating benign traffic over SMB..."
python3 generate_traffic.py --rounds 10 || fail "traffic generation failed"

sleep 3

echo "collecting the audit log..."
docker cp ransomware-lab-smbd:/var/log/samba/audit.log "$LOG_FILE" \
  || fail "could not copy the audit log out of the container"

LINES=$(grep -c "smbd_audit" "$LOG_FILE" 2>/dev/null || echo 0)
echo "  $LINES smbd_audit lines captured"
[ "$LINES" -gt 0 ] || fail "the container produced no smbd_audit lines"

echo
echo "parsing the log with ml.ingest..."
PYTHONPATH="$REPO_ROOT" "$PYTHON" - "$LOG_FILE" <<'EOF'
import sys

from ml.ingest import parse_samba

path = sys.argv[1]
with open(path, encoding="utf-8", errors="replace") as handle:
    lines = handle.readlines()

events, report = parse_samba(lines)

print(f"  total lines : {report.total_lines}")
print(f"  parsed      : {report.parsed}")
print(f"  skipped     : {report.skipped}")
print(f"  operations  : {report.operations}")
print(f"  events      : {len(events)}")

if report.parsed == 0:
    print("\nFAIL: the parser read no events from real container output.")
    print("      The Samba path is synthetic-tested only until this passes.")
    sys.exit(1)

creates = report.operations.get("create", 0)
renames = report.operations.get("rename", 0)
deletes = report.operations.get("delete", 0)

if not (creates and renames and deletes):
    print("\nWARN: not all three operations appeared. The generated traffic")
    print("      should produce create, rename and delete lines; if one is")
    print("      missing, check full_audit:success in smb.conf.")

print("\nPASS: the parser read live container output.")
EOF

echo
echo "=============================================================="
echo "  Verification complete."
echo "  This scaffold is now validated, not merely authored."
echo "=============================================================="
