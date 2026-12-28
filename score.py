"""Score the frozen request experiment from a complete campaign snapshot and trial reader."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import ARMS, HOLDOUT, ORDERS, SEEDS, fixture, metric_digest, require


def summary(values):
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def answer_ok(feedback, seed, arm, metrics):
    """Compare the actual output digest to the two allowed byte strings independently."""
    target = fixture(seed)[2].encode()
    expected = {hashlib.sha256(b).hexdigest() for b in (target, target + b"\n")}
    return (feedback.get("case") == seed and feedback.get("arm") == arm
            and feedback.get("metrics_sha256") == metric_digest(metrics)
            and feedback.get("target_sha256") == hashlib.sha256(target).hexdigest()
            and feedback.get("output_sha256") in expected)


def clean(m, arm):
    # Check the work again even when the backend marked an attempt eligible.
    if (m.get("correct") != 1 or m.get("executed") != 1 or m.get("cached_tokens") != 0
            or m.get("reasoning_tokens") != 0 or m.get("draft_mode") != int(arm != "plain")):
        return False
    for key in ("elapsed_ms", "first_text_ms", "server_ttft_ms", "decode_ms",
                "decode_tps", "prompt_tokens", "completion_tokens"):
        if type(m.get(key)) not in (int, float) or not 0 < m[key] < math.inf:
            return False
    for key in ("prompt_tokens", "completion_tokens", "accepted", "drafted", "rounds"):
        if type(m.get(key)) not in (int, float) or not 0 <= m[key] < math.inf or int(m[key]) != m[key]:
            return False
    return (max(m["first_text_ms"], m["server_ttft_ms"], m["decode_ms"]) <= m["elapsed_ms"]
            and m["accepted"] <= m["drafted"]
            and (m["drafted"] > 0) == (arm != "plain")
            and math.isclose((m["completion_tokens"] - 1) * 1000 / m["decode_ms"],
                             m["decode_tps"], rel_tol=0.001))


def compare(rows, cases, arms):
    expected = {(seed, arm) for seed in cases for arm in arms}
    require(set(rows) == expected, "partial cohort")
    report = {}
    for arm in arms:
        valid = [rows[s, arm] for s in cases if clean(rows[s, arm], arm)]
        item = {"attempts": len(cases), "errors": len(cases) - len(valid)}
        if valid:
            for key in ("elapsed_ms", "first_text_ms", "server_ttft_ms", "decode_ms", "decode_tps",
                        "prompt_tokens", "completion_tokens"):
                item[key] = summary([m[key] for m in valid])
            for key in ("accepted", "drafted", "rounds"):
                item[key] = int(sum(m[key] for m in valid))
        report[arm] = item
    candidates = []
    if not report["mia"]["errors"]:
        for arm in arms:
            if arm == "mia" or report[arm]["errors"]:
                continue
            require(all(rows[s, arm]["prompt_tokens"] == rows[s, "mia"]["prompt_tokens"] for s in cases),
                    "mismatched prompt counts")
            base, option = report["mia"]["elapsed_ms"], report[arm]["elapsed_ms"]
            if option["max"] < base["min"]:
                candidates.append((option["median"], arm))
    winner = min(candidates)[1] if candidates else None
    return {"arms": report, "faster_than_mia": winner}


def score(spec, receipt):
    snapshot = receipt["campaign_snapshot"]
    trials = receipt["trials"]["trials"]
    planned = [(s, ARMS[int(i)]) for s, order in zip(SEEDS, ORDERS, strict=True) for i in order]
    n = len(planned)
    require(receipt["queued"] == receipt["running"] == 0, "queue not drained")
    require(spec["campaign_id"] == receipt["trials"]["campaign_id"] == snapshot["campaign_id"]
            and snapshot["campaign_state"] == "completed" and snapshot["evaluation_count"] == n
            and receipt["budget"]["finished_attempts"] == receipt["budget"]["attempts"] == n,
            "campaign incomplete")
    require([(r["seed"], r["candidate_id"]) for r in trials] == planned ==
            [(c["seed"], c["candidate_id"]) for c in spec["candidates"]], "changed trial order")
    evaluations = sorted(snapshot["recent_evaluations"], key=lambda x: x["commit_event"]["sequence"])
    require(len(evaluations) == n and len({t["trial_id"] for t in trials}) == n
            and len({e["id"] for e in evaluations}) == n
            and len({e["commit_event"]["sequence"] for e in evaluations}) == n
            and [r["trial_id"] for r in receipt["observations"]] == [t["trial_id"] for t in trials],
            "incomplete records or ambiguous identity")
    rows = {}
    for trial, evaluation, observed in zip(trials, evaluations, receipt["observations"], strict=True):
        arm, seed = trial["candidate_id"], trial["seed"]
        data = evaluation["data"]
        candidate = trial["candidate"]
        require(trial["attempt_count"] == trial["fidelity"] == 1
                and not candidate["diff"] and candidate["params"] == {"arm": arm}
                and candidate["source_revision"] == spec["options"]["base_revision"]
                and data["trial_id"] == trial["trial_id"] and data["candidate_id"] == arm
                and data["observed_seed"] == seed and evaluation["id"] == observed["attempt_id"],
                "trial identity mismatch")
        # The pinned store sorts keys and the campaign snapshot exposes only
        # the first 12. Check that exact view, then score the full hashed row.
        metrics = observed["metrics"]
        projected = dict(sorted(metrics.items())[:12])
        primary = evaluation["primary_metric"]
        ok = (evaluation["eligible"] and trial["status"] == data["status"] == "ok"
              and data["metrics"] == projected and primary["name"] == "elapsed_ms"
              and primary["direction"] == "minimize"
              and metrics.get("elapsed_ms") == primary["value"] == trial["score"]
              and answer_ok(observed["feedback"], seed, arm, metrics))
        rows[seed, arm] = metrics if ok else {}
    return compare(rows, SEEDS, ARMS)


def holdout(replies, candidate):
    require(candidate in ARMS and candidate != "mia", "invalid holdout comparison")
    arms = ("mia", candidate)
    expected = [(s, a) for i, s in enumerate(HOLDOUT) for a in (arms[::-1] if i % 2 else arms)]
    pairs = [(row["feedback"]["case"], row["feedback"]["arm"]) for row in replies]
    require(pairs == expected, "holdout order")
    rows = {key: row["metrics"] if answer_ok(row["feedback"], *key, row["metrics"]) else {}
            for key, row in zip(pairs, replies, strict=True)}
    return compare(rows, HOLDOUT, arms)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec", type=Path)
    p.add_argument("sha256")
    p.add_argument("receipt", type=Path)
    p.add_argument("--holdout", type=Path)
    args = p.parse_args()
    raw = args.spec.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == args.sha256, "spec digest")
    result = score(json.loads(raw), json.loads(args.receipt.read_bytes()))
    winner = result["faster_than_mia"]
    result["confirmed"] = None
    if args.holdout:
        replies = [json.loads(s) for s in args.holdout.read_text().splitlines()]
        result["holdout"] = holdout(replies, winner)
        result["confirmed"] = result["holdout"]["faster_than_mia"]
    print(json.dumps(result, allow_nan=False, sort_keys=True))
