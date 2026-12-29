"""Summarize ds41-fast page sorting, expert residency and NVMe reads."""

import argparse
from decimal import Decimal
import json
from pathlib import Path
import re


COMPACT = re.compile(
    r"\[ds41_tp2\] rank=([01]) experts file and resident slots: compact, ([0-9]{1,9}) B \(raw [0-9]+ B\)"
)
READY = re.compile(
    r"\[ds41_tp2\] rank=([01]) \S+ NVMe offload ready: avg_cap=([0-9]{1,3}) \(total_slots=([0-9]{1,5}) "
    r"(routed|tail|entropy), min=([0-9]{1,3}) max=([0-9]{1,3}), slabs=[0-9]+, o_direct=([01])\)"
)
PREFILL = "[ds41_tp2_prefill_nvme]"
PREFILL_SUMMARY = re.compile(
    r"sweeps\(all_hot=([0-9]{1,20}) sparse=([0-9]{1,20}) bulk=([0-9]{1,20})\) chunks=([0-9]{1,20}) "
    r"cold_exp=([0-9]{1,20}) cold_mib=([0-9]{1,20}\.[0-9]) "
    r"nvme_wait_ms=([0-9]{1,20}\.[0-9]{2}) eff_gbps=[0-9]{1,20}\.[0-9]{2}"
)
PROXY = "[ds41_tp2_nvme_proxy]"
COUNTERS = ("reqs", "cold_mib", "nvme_wait_ms", "ahead_mib", "ahead_hit_mib")
MEMORY = re.compile(r"\[ds41_memory\] rank=(\S+) (weights|expert slots): (.*)")
WEIGHTS = re.compile(r"([0-9]{1,9}) MiB, ([0-9]{1,9}) MiB of it sorted by the kind of the memory page,")
POOL = re.compile(r"[0-9]{1,9} MiB of pages (sorted by kind|are of one kind|not sorted by kind: .+)")


def page_report(match, rank, pages):
    source, section, message = match.groups()
    if source != str(rank) or "[ds41_memory]" in message:
        raise ValueError("unexpected memory report rank")
    # One process can report several allocations. Never retain free-form fallback reasons.
    if section == "weights":
        if message.startswith("memory pages are not sorted by kind: "):
            pages["weight_fallbacks"] = pages.get("weight_fallbacks", 0) + 1
        elif "MiB of it sorted" in message:
            sizes = WEIGHTS.match(message)
            if not sizes or int(sizes[2]) > int(sizes[1]):
                raise ValueError("invalid weight page counts")
            pages["weight_mib"] = pages.get("weight_mib", 0) + int(sizes[1])
            pages["sorted_weight_mib"] = pages.get("sorted_weight_mib", 0) + int(sizes[2])
    elif "MiB of pages" in message:
        report = POOL.fullmatch(message.rstrip())
        if not report:
            raise ValueError("invalid expert page report")
        state = {"sorted by kind": "sorted", "are of one kind": "one_kind"}.get(report[1], "unsorted")
        pools = pages.setdefault("slot_pools", {})
        pools[state] = pools.get(state, 0) + 1


def sample(line, rank):
    # These counters are cumulative. A hit can consume data fetched before this interval.
    fields = {}
    for field in line.split():
        name, sep, value = field.partition("=")
        if not sep or not value or name in fields:
            raise ValueError("malformed or duplicate proxy field")
        fields[name] = value
    if fields.get("rank") != str(rank):
        raise ValueError("unexpected proxy rank")
    result = {}
    for name in COUNTERS:
        value = fields.get(name, "")
        pattern = r"[0-9]{1,20}" if name == "reqs" else r"[0-9]{1,20}\.[0-9]{1,2}"
        if not re.fullmatch(pattern, value):
            raise ValueError(f"invalid {name} counter")
        result[name] = Decimal(value)
    return result


def prefill_report(message, stride):
    # One shutdown total per process. This line carries no rank or request ID.
    match = PREFILL_SUMMARY.fullmatch(message.strip())
    if not match:
        raise ValueError("invalid prefill NVMe summary or failed read")
    hot, sparse, bulk, chunks, experts = map(int, match.groups()[:5])
    size = experts * stride
    if f"{size / 2**20:.1f}" != match[6] or chunks > experts or (chunks == 0) != (experts == 0):
        raise ValueError("prefill reads disagree with compact layout or chunk count")
    return {"all_hot": hot, "sparse": sparse, "bulk": bulk, "chunks": chunks,
            "cold_exp": experts, "cold_bytes": size, "nvme_wait_ms": float(match[7])}


def interval(first, last):
    if first is None or first["reqs"] == last["reqs"]:
        return None
    delta = {name: last[name] - first[name] for name in COUNTERS}
    wait = delta["nvme_wait_ms"]
    # MiB/ms to decimal GB/s. Never subtract two cumulative eff_gbps values.
    rate = delta["cold_mib"] * 2**20 / (wait * 10**6) if wait else None
    return {
        "from_reqs": int(first["reqs"]), "to_reqs": int(last["reqs"]),
        **{name: float(delta[name]) for name in COUNTERS if name != "reqs"},
        "demand_gb_s": round(float(rate), 3) if rate is not None else None,
    }


def summarize(stream, rank):
    stride = memory = prefill = first = last = None
    samples = 0
    pages = {}
    for line in stream:
        if PREFILL in line:
            prefix, _, message = line.partition(PREFILL)
            mixed = any(tag in prefix for tag in (PROXY, "[ds41_tp2]", "[ds41_memory]"))
            if not memory or prefill is not None or mixed:
                raise ValueError("misplaced or repeated prefill NVMe summary")
            prefill = prefill_report(message, stride)
        elif report := MEMORY.search(line):
            page_report(report, rank, pages)
        elif "[ds41_tp2]" in line and "resident slots:" in line:
            match = COMPACT.search(line)
            if stride is not None or not match or int(match[1]) != rank:
                raise ValueError("expected one compact layout for this rank")
            stride = int(match[2])
        elif "[ds41_tp2]" in line and "NVMe offload ready:" in line:
            match = READY.search(line)
            if not stride or memory is not None or not match or int(match[1]) != rank:
                raise ValueError("expected one offload configuration for this rank")
            slots, low, high = map(int, (match[3], match[5], match[6]))
            if not (1 <= low <= high <= 384 and 40 * low <= slots <= 40 * high
                    and slots // 40 == int(match[2])):
                raise ValueError("invalid expert slot counts")
            memory = {"profile": match[4], "slots": slots, "min_per_layer": low,
                      "max_per_layer": high, "o_direct": match[7] == "1"}
        elif PROXY in line:
            if not memory:
                raise ValueError("missing compact layout or offload configuration before counters")
            current = sample(line.partition(PROXY)[2], rank)
            if last and any(current[k] < last[k] for k in COUNTERS):
                raise ValueError("proxy counters went backwards")
            first = first or current
            last = current
            samples += 1
    if not memory:
        raise ValueError("missing compact layout or offload configuration")
    return {"rank": rank, "resident": {**memory, "bytes": stride * memory["slots"]},
            "page_sorting": pages, "prefill": prefill, "proxy_samples": samples, "decode": interval(first, last)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs=2, type=Path, metavar="LOG",
                        help="rank 0 then rank 1, one process per log")
    args = parser.parse_args()
    rows = []
    for rank, path in enumerate(args.logs):
        try:
            with path.open(encoding="utf-8", errors="replace") as log:
                rows.append(summarize(log, rank))
        except OSError:
            parser.error(f"cannot read rank {rank} log")
        except ValueError as error:
            parser.error(f"rank {rank}: {error}")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
