"""Recalculate the reported metrics from the shareable synthetic measurements."""
import argparse
import json
import math
import re
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
from bench import ARMS, ORDERS, SEEDS, require
from exercise import cross_groups
from score import answer_ok, compare, holdout, summary


def prose(records, draft=True):
    expected = [(n, s) for n in range(1, 7) for s in ((1, 2) if n % 2 else (2, 1))]
    require([(r["rep"], r["streams"]) for r in records] == expected, "prose order")
    return prose_stats(records, draft)


def prose_stats(records, draft):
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
                        c["completion_tokens"] == 256 and c["draft_mode"] == int(draft)
                        and (c["drafted"] > 0) == draft
                        and 0 <= c["accepted"] <= c["drafted"], "wrong prose counters")
                require(0 < c["first_text_ms"] < c["last_text_ms"] <= c["elapsed_ms"] <= row["wall_ms"] + 1e-4
                        and math.isclose(c["decode_tps"] * c["decode_ms"], 255000, rel_tol=0.001),
                        "wrong client timing")
                require(re.fullmatch(r"[0-9a-f]{64}", c["output_sha256"]), "invalid output digest")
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


def draft_pairs(records):
    expected = [(n, s, d) for n in range(1, 7) for s in ((1, 2) if n % 2 else (2, 1))
                for d in ((True, False) if (n + s) % 2 else (False, True))]
    require([(r["rep"], r["streams"], r["draft"]) for r in records] == expected, "pair order")
    require(all(type(r["draft"]) is bool for r in records), "draft flag")
    measurements = {}
    clients = {}
    for mode in (False, True):
        subset = [r for r in records if r["draft"] is mode]
        measurements[mode] = prose(subset, draft=mode)
        clients[mode] = {(r["rep"], r["streams"], i): client for r in subset
                         for i, client in enumerate(r["clients"])}
    report = {}
    for n in (1, 2):
        off, on = (measurements[mode][n] for mode in (False, True))
        matches = 0
        for k in clients[False]:
            if k[1] == n:
                first, second = (clients[mode][k] for mode in (False, True))
                require(first["prompt_tokens"] == second["prompt_tokens"], "prompt count")
                matches += int(first["output_sha256"] == second["output_sha256"])
        a, b = off["aggregate_tps"], on["aggregate_tps"]
        faster = "on" if b["min"] > a["max"] else "off" if a["min"] > b["max"] else None
        report[n] = {"off": off, "on": on, "matches": matches, "pairs": n * 6, "faster": faster}
    return report


def draft_cross(original, swapped, reference):
    """All 18 prompts must have measured responses at both batch sizes and draft settings."""
    prompts = {(r["rep"], r["streams"], i): client for r in reference
               for i, client in enumerate(r["clients"])}
    grid = {k: {} for k in prompts}
    for row in original:
        n = row["streams"]
        for i, client in enumerate(row["clients"]):
            key = (row["rep"], n, i)
            require(client["prompt_tokens"] == prompts[key]["prompt_tokens"], "original prompt size")
            grid[key][n, row["draft"]] = client["output_sha256"]

    groups = list(cross_groups())
    expected = [(group, flag) for i, group in enumerate(groups)
                for flag in ((False, True) if i % 2 else (True, False))]
    require(len(swapped) == len(expected), "missing cross groups")
    for row, (group, flag) in zip(swapped, expected, strict=True):
        require(row["draft"] is flag and row["sources"] == [list(k) for k in group]
                and row["rep"] == group[0][0] and row["streams"] == len(group), "cross identity")
        for key, client in zip(group, row["clients"], strict=True):
            require(client["prompt_tokens"] == prompts[key]["prompt_tokens"], "cross prompt size")
            grid[key][len(group), flag] = client["output_sha256"]
    for flag in (False, True):
        # Validate both timing windows and actual draft counters. The swapped
        # workload has a different mix, so it contributes no throughput estimates.
        prose_stats([row for row in swapped if row["draft"] is flag], flag)
    require(len(grid) == 18 and all(len(values) == 4 for values in grid.values()), "cross coverage")

    def matches(a, b):
        return sum(values[a] == values[b] for values in grid.values())

    return {"prompts": len(grid),
            "default_vs_on": sum(grid[k][k[1], True] == v["output_sha256"] for k, v in prompts.items()),
            "draft_toggle_solo": matches((1, False), (1, True)),
            "draft_toggle_paired": matches((2, False), (2, True)),
            "batch_change_off": matches((1, False), (2, False)),
            "batch_change_on": matches((1, True), (2, True))}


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
            "draft_pairs": draft_pairs(data["draft_pairs"]),
            "draft_cross": draft_cross(data["draft_pairs"], data["draft_cross"], data["prose"]),
            "holdout": holdout(data["holdout"], candidate) if candidate else None}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("measurements", type=Path)
    args = p.parse_args()
    result = replay(json.loads(args.measurements.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
