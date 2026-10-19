"""Drive benign file operations against the SMB testbed.

Generates **benign** traffic only. Nothing here executes, simulates or downloads
malware; the attack side of the evaluation is the labelled emulator in
``ml.attack_sim``, and keeping the two separate is what makes the provenance of
every result in ``results/`` unambiguous.

Runs inside the compose network against ``//smbd/share`` so it needs neither a
host port nor a host Python installation.

Writes a JSON summary of the operations it attempted so the caller can check the
log volume against the traffic that was generated.
"""

import argparse
import json
import random
import string
import subprocess
import sys
import time
from pathlib import Path


def rand_name(prefix, suffix=".docx"):
    token = "".join(random.choices(string.ascii_lowercase, k=8))
    return f"{prefix}_{token}{suffix}"


def ensure_template(path):
    """Write the file that gets uploaded for every create, if it is missing."""
    template = Path(path)
    if template.exists():
        return template
    template.parent.mkdir(parents=True, exist_ok=True)
    # Large enough to be a plausible document, small enough to keep the run fast.
    template.write_text("A" * 4096, encoding="utf-8")
    return template


def generate_smb(host, template, rounds, delay, create, rename, delete, timeout):
    """Perform create/rename/delete operations through the smbclient CLI.

    Operation names match the ``full_audit:success`` list in smb.conf, so each
    successful call produces exactly one audit line the parser can read.
    """
    target = f"//{host}/share"
    attempted = {"create": 0, "rename": 0, "delete": 0}
    succeeded = {"create": 0, "rename": 0, "delete": 0}
    errors = []

    def smb(args):
        return subprocess.run(
            ["smbclient", target, "-N", "-c", args],
            capture_output=True, text=True, timeout=timeout)

    def record(op, result):
        attempted[op] += 1
        if result.returncode == 0:
            succeeded[op] += 1
        else:
            detail = (result.stderr or result.stdout or "").strip()
            if detail:
                errors.append(f"{op}: {detail.splitlines()[-1][:160]}")

    created = []
    for round_index in range(rounds):
        for _ in range(create):
            name = rand_name(f"doc{round_index:03d}")
            record("create", smb(f"put {template} {name}"))
            created.append(name)

        time.sleep(delay)

        # --rename and --delete are per-round probabilities, expressed as
        # fractions of the live file set. They were previously accepted and
        # then ignored in favour of two hard-coded constants, so a caller
        # tuning the workload had no effect on the resulting log.
        if created and random.random() < rename:
            for _ in range(max(1, int(len(created) * rename))):
                if not created:
                    break
                old = random.choice(created)
                new = old.replace(".docx", ".edited.docx")
                record("rename", smb(f"rename {old} {new}"))
                if old in created:
                    created.remove(old)
                    created.append(new)

        if created and random.random() < delete:
            for _ in range(max(1, int(len(created) * delete))):
                if not created:
                    break
                victim = random.choice(created)
                record("delete", smb(f"rm {victim}"))
                if victim in created:
                    created.remove(victim)

    # Drain whatever is left so the log ends cleanly.
    for name in list(created):
        record("delete", smb(f"rm {name}"))

    return attempted, succeeded, errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost",
                        help="Samba host or service name inside the network")
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--delay", type=float, default=0.5)
    parser.add_argument("--create", type=int, default=8,
                        help="files created per round")
    parser.add_argument("--rename", type=float, default=0.4,
                        help="probability of a rename burst per round")
    parser.add_argument("--delete", type=float, default=0.6,
                        help="probability of a delete burst per round")
    parser.add_argument("--template", default="/tmp/payload.docx",
                        help="file uploaded for each create; created if absent")
    parser.add_argument("--out", default=None,
                        help="write a JSON operation summary here")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    random.seed(args.seed)
    template = ensure_template(args.template)

    started = time.perf_counter()
    attempted, succeeded, errors = generate_smb(
        args.host, str(template), args.rounds, args.delay, args.create,
        args.rename, args.delete, args.timeout)
    elapsed = time.perf_counter() - started

    summary = {
        "Host": args.host,
        "Rounds": args.rounds,
        "Seed": args.seed,
        "Elapsed Seconds": round(elapsed, 3),
        "Attempted": attempted,
        "Succeeded": succeeded,
        "Total Attempted": sum(attempted.values()),
        "Total Succeeded": sum(succeeded.values()),
        "Errors": errors[:20],
    }

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print("traffic generation finished")

    # Non-zero exit if almost nothing landed, so a broken share is not mistaken
    # for a successful run that simply produced an empty log.
    if summary["Total Succeeded"] < summary["Total Attempted"] * 0.5:
        print("FAIL: fewer than half the operations succeeded", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
