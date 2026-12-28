"""Summarize only the checked two-layer row reads in TensorFold's built-in Engram probe."""
import argparse
import json
import re
import sys

MODES = ("threads", "aio", "aio-poll", "io_uring")
SHAPES = ((1, False), (32, False), (128, False), (256, False), (128, True), (256, True))
ROW = re.compile(
    r"(threads|aio|aio-poll|io_uring)( \(spinning cores\))?\s+(\d+) rows a layer x 2 layers:"
    r" p50\s+([0-9.]+) ms p90\s+([0-9.]+) ms max\s+([0-9.]+) ms"
    r" \((\d+) trials; (\d+) of (\d+) rows read cold(: NOT all cold)?\)"
)


def parse_probe(output):
    rows = {}
    skipped, direct, spun = set(), {}, None
    for line in output.splitlines():
        if match := re.fullmatch(r"shard layer (1|14): rows \d+ \.\. \d+ \(\d+ rows, [0-9.]+ GiB\), (O_DIRECT|buffered \(O_DIRECT refused\))", line):
            if match[1] in direct:
                raise ValueError("duplicate layer")
            direct[match[1]] = match[2] == "O_DIRECT"
        elif match := ROW.fullmatch(line):
            mode, busy, size, p50, p90, maximum, trials, issued, requested, note = match.groups()
            key = (int(size), bool(busy))
            timings = [float(p50), float(p90), float(maximum)]
            if not (key in SHAPES and key not in rows.setdefault(mode, {})
                    and int(trials) == (200 if int(size) <= 32 else 60)
                    and int(requested) == int(trials) * int(size) * 2
                    and 0 < int(issued) <= int(requested)
                    and bool(note) == (issued != requested)
                    and 0 <= timings[0] <= timings[1] <= timings[2] < 120000):
                raise ValueError("inconsistent pool read")
            rows[mode][key] = [*timings, int(issued)]
        elif match := re.fullmatch(r"(threads|aio|aio-poll|io_uring): not available here \(the reader runs [a-z_-]+\): skipped", line):
            if match[1] in skipped:
                raise ValueError("duplicate skipped mode")
            skipped.add(match[1])
        elif match := re.fullmatch(r"spinning cores: (\d+)", line):
            if spun is not None:
                raise ValueError("duplicate spin count")
            spun = int(match[1])
        elif line.startswith(("threads: ", "device depth ")):
            # The raw depth timing ignores pread's result in the pinned engine.
            # Never infer a verified IOPS rate from that section.
            continue
        else:
            raise ValueError("unknown probe output")
    if (not rows or set(rows) & skipped or set(rows) | skipped != set(MODES)
            or set(direct) != {"1", "14"} or not spun or
            any(set(group) != set(SHAPES) for group in rows.values())):
        raise ValueError("incomplete probe")
    return {"direct": direct, "spinners": spun, "skipped": sorted(skipped),
            "batches": {mode: [group[key] for key in SHAPES] for mode, group in rows.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(parse_probe(sys.stdin.read(65536))))
