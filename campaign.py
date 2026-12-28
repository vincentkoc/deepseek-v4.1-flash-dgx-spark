"""Freeze the single-worker, six-block edit experiment for research-swarm."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
from bench import ARMS, HOLDOUT, ORDERS, SEEDS, fixture


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def definition(alias, name, head, hashes):
    if not (re.fullmatch("[a-z][a-z0-9-]{0,62}", alias) and re.fullmatch("[a-z][a-z0-9-]{0,62}", name)
            and re.fullmatch("[0-9a-f]{40}", head)):
        raise ValueError("invalid campaign identity")
    candidates = []
    for seed, order in zip(SEEDS, ORDERS, strict=True):
        for position in order:
            arm = ARMS[int(position)]
            candidates.append({"candidate_id": arm, "params": {"arm": arm}, "seed": seed,
                               "family": "request", "source_revision": head})
    corpus = json.dumps([fixture(seed) for seed in (*SEEDS, *HOLDOUT)], separators=(",", ":")).encode()
    return {
        "project_id": "spark-1214", "campaign_id": name,
        "metric": "elapsed_ms", "direction": "minimize", "task_dir": str(HERE),
        "command": ["python3", "-I", "-B", "bench.py", "warm", alias],
        "resource": "cpu", "evaluation_mode": "direct",
        "max_trials": len(candidates), "max_workers": 1, "min_replicates": len(SEEDS),
        "trial_timeout_seconds": 200, "max_hours": 0.75,
        "max_attempts": 1, "seed": 1214, "fidelity": 1.0,
        "constraints": [{"metric": metric, "op": "==", "threshold": 1, "required": True}
                        for metric in ("correct", "executed")],
        "options": {
            "base_revision": head, "allowed_paths": [], "mutable_parameters": ["arm"],
            "backend": {"warm": True, "slots": 1, "apply_diff": False},
            "artifact_sha256": hashes, "corpus_sha256": hashlib.sha256(corpus).hexdigest(),
            "hardware": "one warm two-rank SM121 server, one client on rank zero",
            "decision": "Require 6/6 correct, no errors, lower nonoverlapping elapsed range vs mia "
                        "and confirmation on three excluded two-edit files.",
            "holdout_seeds": list(HOLDOUT),
        },
        "candidates": candidates,
    }


def freeze(alias, name, output, ranks):
    env = {**os.environ, "GIT_NO_LAZY_FETCH": "1"}

    def git(*cmd):
        return subprocess.check_output(["git", *cmd], cwd=HERE, env=env).decode().strip()

    names = ["bench.py", "campaign.py", "score.py", "exercise.py", "receipt.py", "engine_config.py",
             "rank_runtime.py", "rank_unit.py", "collective.py", "release.py",
             "weights.lock.json", "runtime.lock.json", "transport.py"]
    git("ls-files", "--error-unmatch", "--", *names)
    if git("status", "--porcelain", "--", *names):
        raise ValueError("commit the harness first")
    spec = definition(alias, name, git("rev-parse", "HEAD"), {k: fingerprint(HERE / k) for k in names})
    if len(set(ranks)) != 2 or any(not re.fullmatch("[a-f0-9]{64}", digest) for digest in ranks):
        raise ValueError("two distinct deployed rank digests required")
    spec["options"]["rank_sha256"] = list(ranks)
    parent = output.absolute().parent
    if parent.resolve() != parent or parent.stat().st_uid != os.getuid() or parent.stat().st_mode & 0o077:
        raise ValueError("choose a private output directory")
    # JSON is a YAML 1.2 subset. Keep the resolved workstation path and alias local.
    with os.fdopen(os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o400), "w") as out:
        json.dump(spec, out, sort_keys=True, indent=2)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    print(fingerprint(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("leader")
    p.add_argument("campaign")
    p.add_argument("output", type=Path)
    p.add_argument("--ranks", required=True, nargs=2, metavar=("LEADER_SHA256", "FOLLOWER_SHA256"))
    args = p.parse_args()
    freeze(args.leader, args.campaign, args.output, args.ranks)
