#!/usr/bin/env bash
# Bring up the Samba file server with vfs_full_audit enabled.
#
# Kept as a file rather than an inline compose command because the YAML folded
# scalar mangled the quoting and produced "smbd: not found" at a point where the
# package had in fact installed. A script is also easier to run standalone:
#   docker run --rm -v "$PWD:/lab" debian:bookworm-slim bash /lab/entrypoint-smbd.sh
set -euo pipefail

echo "[entrypoint] installing samba + smbclient"
apt-get update -qq
apt-get install -y -qq --no-install-recommends samba smbclient

# Debian ships smbd under /usr/sbin, which is not on PATH in a non-login shell.
SMBD=/usr/sbin/smbd
SMBCLIENT=/usr/bin/smbclient
if [ ! -x "$SMBD" ]; then
    echo "[entrypoint] FATAL: $SMBD not found after install" >&2
    exit 1
fi

echo "[entrypoint] samba version: $("$SMBD" --version 2>/dev/null | head -1)"

install -D -m 0644 /lab/smb.conf /etc/samba/smb.conf
mkdir -p /srv/share
chmod 0777 /srv/share

# Seed the share so a client can upload from it and so the audit log is not the
# only thing in the volume.
if [ ! -e /srv/share/canary.docx ]; then
    printf 'canary\n' > /srv/share/canary.docx
    chmod 0666 /srv/share/canary.docx
    echo "[entrypoint] seeded canary.docx"
fi

mkdir -p /var/log/samba
# Follow the audit log so `docker logs` shows what the parser will read.
tail -F /var/log/samba/audit.log &

echo "[entrypoint] smbd listening on 445 (host-mapped port set by compose)"
exec "$SMBD" -F --no-process-group -s /etc/samba/smb.conf
