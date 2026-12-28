"""Recalculate the reported metrics from the shareable synthetic measurements."""
import argparse
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
from bench import ARMS, ORDERS, SEEDS, require
from score import answer_ok, compare, holdout, summary


def prose(records):
    expected = [(n, s) for n in range(1, 7) for s in ((1, 2) if n % 2 else (2, 1))]
    require([(r["rep"], r["streams"]) for r in records] == expected, "prose order")
    hashes = set()
    report = {}
    for n in (1, 2):
        rows = [r for r in records if r["streams"] == n]
        totals, speeds, clients = [], [], []
        for row in rows:
            group = row["clients"]
            require(len(group) == n, "client count")
            spans = [c["last_text_ms"] - c["first_text_ms"] for c in group]
            overlap = row["stream_overlap_ms"]
            require(0 < overlap <= min(spans) + 1e-4, "text overlap")
            # For two intersecting intervals, union = sum of lengths minus their overlap.
            span = sum(spans) - (n - 1) * overlap
            require(0 < span <= row["wall_ms"], "text span")
            for c in group:
                require(c["cached_tokens"] == c["reasoning_tokens"] == 0 and
                        c["completion_tokens"] == 256 and c["draft_mode"] == 1 and c["drafted"] > 0
                        and 0 <= c["accepted"] <= c["drafted"], "wrong prose counters")
                require(0 < c["first_text_ms"] < c["last_text_ms"] <= c["elapsed_ms"] <= row["wall_ms"] + 1e-4
                        and math.isclose(c["decode_tps"] * c["decode_ms"], 255000, rel_tol=0.001),
                        "wrong client timing")
                require(c["output_sha256"] not in hashes, "duplicate prose output")
                hashes.add(c["output_sha256"])
            clients.extend(group)
            speeds.append(255000 * n / span)
            totals.append(256000 * n / row["wall_ms"])
            require(math.isclose(speeds[-1], row["text_tps"], rel_tol=1e-6)
                    and math.isclose(totals[-1], row["aggregate_tps"], rel_tol=1e-6), "rate arithmetic")
        report[n] = {"runs": len(rows), "text_tps": summary(speeds), "aggregate_tps": summary(totals),
                     "first_text_ms": summary([c["first_text_ms"] for c in clients]),
                     "accepted": sum(c["accepted"] for c in clients), "drafted": sum(c["drafted"] for c in clients)}
    return report


def replay(data):
    retrieval = data["retrieval"]
    require([r["target_tokens"] for r in retrieval] == [8192, 32768, 65536, 122880], "input sizes")
    for row in retrieval:
        require(row["correct"] is True and row["cached_tokens"] == 0 and
                -16 <= row["prompt_tokens"] - row["target_tokens"] <= 144 and
                math.isclose(row["prefill_tps"] * row["prefill_ms"], 1000 * row["prompt_tokens"]),
                "retrieval evidence")
    planned = [(s, ARMS[int(i)]) for s, order in zip(SEEDS, ORDERS, strict=True) for i in order]
    cases = [(r["feedback"]["case"], r["feedback"]["arm"]) for r in data["edits"]]
    require(cases == planned, "changed edit order")
    rows = {pair: r["metrics"] if answer_ok(r["feedback"], *pair, r["metrics"]) else {}
            for pair, r in zip(cases, data["edits"], strict=True)}
    edits = compare(rows, SEEDS, ARMS)
    candidate = edits["faster_than_mia"]
    require(bool(data["holdout"]) == bool(candidate), "missing or unexpected confirmation")
    return {"prose": prose(data["prose"]), "edits": edits, "retrieval": retrieval,
            "holdout": holdout(data["holdout"], candidate) if candidate else None}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("measurements", type=Path)
    args = p.parse_args()
    result = replay(json.loads(args.measurements.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
