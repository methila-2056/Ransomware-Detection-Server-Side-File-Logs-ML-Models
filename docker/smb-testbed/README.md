# SMB Testbed — AUTHORED BUT NEVER EXECUTED

> ## ⚠️ This scaffold has not been run
>
> Docker was present on the development machine but the **daemon was not running**,
> so nothing in this directory has been started, verified, or tested. The
> configuration follows the Samba `vfs_full_audit` documentation, but no log line
> has been produced by it, no parser has been fed output from it, and no number in
> `results/` derives from it.
>
> Everything stated in `results/ingest_validation.json` about the Samba parser
> comes from **synthetic lines written to the documented format**, not from this
> stack. Treat the parser as unproven against real logs until someone runs this.
>
> To verify it: start Docker Desktop, then `docker compose up -d` from this
> directory, and follow `verify.sh`.

## What this is for

The base paper's infrastructure is a virtualized SME: a Samba file server on
Debian, two Windows 10 clients over mapped network drives, Fluent Bit forwarding
events to InfluxDB, and a canary file polled once a second to establish
ground truth (Sect. 4.2). Reproducing that environment is what would let this
project claim the same data provenance as the paper rather than an emulated
substitute.

This directory is a Linux-only approximation of the logging half of that setup:

| Paper component | This scaffold | Fidelity |
|---|---|---|
| Samba 4.19.3 on Debian 12.4 | `smbd` service on Debian 12 | Same software, not the paper's exact build |
| Two Windows 10 clients | Linux `smbclient` sessions | **Not equivalent.** Different OS, different audit semantics |
| `vfs_full_audit` with `%u\|%I\|%S` | configured identically | Equivalent |
| Fluent Bit → Unix socket | Fluent Bit → forwarder → stdout/file | **Partial.** No InfluxDB time-series backend |
| InfluxDB | omitted | **Absent.** Would need a second service |
| Canary file `b.docx` polled each second | `canary.sh` using `ml.monitoring.agent.CanaryMonitor` logic in shell | Equivalent in principle |
| Attack traffic from five real samples | `generate_traffic.py` (benign only) | **Not equivalent.** No malware is executed, deliberately |

## Files

| File | Purpose |
|---|---|
| `docker-compose.yml` | smbd + fluent-bit |
| `smb.conf` | share definition with `vfs objects = full_audit` |
| `fluent-bit.conf` | decodes the smbd_audit syslog stream |
| `generate_traffic.py` | drives benign file operations over SMB |
| `verify.sh` | end-to-end check: start, generate traffic, confirm the parser reads it |
| `smbd.log` | written at runtime |

## Running it

```bash
cd docker/smb-testbed
docker compose up -d
./verify.sh          # exercises ml.ingest.parse_samba against real output
docker compose down -v
```

`verify.sh` exits non-zero if the parser cannot read the log the container
produced. Until it has been run and passed, the Samba parser's status is
"synthetic-tested only".
