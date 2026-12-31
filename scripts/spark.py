"""One controller, two independent SSH routes. All persistent state stays local to each owner."""
import argparse
import contextlib
import fcntl
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
from statistics import median
import subprocess
import sys
import tempfile
import time
import tomllib
import zlib

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE))

import check_rank
import pair_control
import rank_key
import rank_unit
import transfer
from client import LOOKUPS
from node import benchmark_indices
from release import private, require
from transport import ssh_command

STATE = HERE.parent / ".spark"
# Service queries, archive relay and install only need the core worker.
# Keep these groups in sync with the local imports in node and rank_unit.
CORE = ("node.py", "rank_unit.py", "release.py")
RUNTIME = ("collective.py", "rank_runtime.py")
TABLES = ("check_rank.py", "pack_tables.py", "weights.lock.json")
EXTRA_FILES = {
    "check": RUNTIME,
    "pack": TABLES,
    "prepare": RUNTIME + TABLES + ("stage.py",),
    "build": RUNTIME + (
        "bundle.py", "engine_config.py", "sources.py", "offline.py", "stage.py",
        "weights.lock.json", "runtime.lock.json", "nccl_ports.py", "planner.patch",
        "build.sh", "build_nccl.sh", "prepare_aot.sh", "finish_assets.sh",
    ),
}

# Read exactly one bounded frame. A release or a watch command can already
# be buffered on the same stream when the worker starts.
BOOT = """import json,os,sys,tempfile,re,zlib
from pathlib import Path
os.umask(0o077)
stream=sys.stdin.buffer
header=stream.read(4)
size=int.from_bytes(header,"big")
if len(header)!=4 or not 0<size<1<<20: raise SystemExit("invalid recipe size")
frame=stream.read(size)
reader=zlib.decompressobj()
try: data=reader.decompress(frame,1<<20)
except zlib.error: raise SystemExit("invalid compressed recipe") from None
if len(frame)!=size or len(data)>=1<<20 or not reader.eof or reader.unused_data:
    raise SystemExit("incomplete or oversized recipe")
host,action,args,files=json.loads(data)
with tempfile.TemporaryDirectory(dir=Path.home()) as d:
    for name,source in files.items():
        if not re.fullmatch(r'[a-z][a-z0-9_.]+',name): raise SystemExit('invalid filename')
        with (Path(d)/name).open('x') as f: f.write(source)
    sys.path.insert(0,d)
    import node
    try: node.dispatch(host,action,args)
    except Exception as e:
        reason = str(e) if type(e) is ValueError and re.fullmatch(r'[a-zA-Z0-9 /.,_-]{1,96}',str(e)) else type(e).__name__
        raise SystemExit(action+' failed on '+host+' ('+reason+')') from None
"""


def settings(path):
    cfg = tomllib.loads(path.read_text())
    require(set(cfg) in ({"leader", "follower"}, {"leader", "follower", "interface"}), "check local.toml keys")
    hosts = (cfg["leader"], cfg["follower"])
    for host in hosts:
        ssh_command(host, "true")
    nic = cfg.get("interface", "")
    require(hosts[0] != hosts[1] and re.fullmatch(r"[a-zA-Z0-9_.-]{0,15}", nic), "check hosts and interface")
    return hosts, nic


def save(name, data):
    with tempfile.TemporaryDirectory(dir=STATE) as folder:
        tmp = Path(folder) / name
        with tmp.open("xb") as out:
            out.write(json.dumps(data).encode())
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, STATE / name)


def load(name, hosts):
    path = STATE / name
    if not path.exists():
        return None
    private(path)
    data = json.loads(path.read_bytes())
    require(data["hosts"] == list(hosts), "local.toml differs from saved pair")
    return data


def packet(host, action, args):
    leader = action == "warmup" or (action in ("watch", "bench", "snapshot", "before_stop") and args[0])
    names = CORE + EXTRA_FILES.get(action, ())
    if leader:
        names += ("client.py",)
    # Only the named sources go to a rank. Keep settings and keys local.
    files = {name: (HERE / name).read_text() for name in names}
    data = json.dumps([host, action, args, files]).encode()
    require(len(data) < 1 << 20, "recipe packet too large")
    frame = zlib.compress(data, level=3)
    require(len(frame) < 1 << 20, "compressed recipe too large")
    return len(frame).to_bytes(4, "big") + frame


def remote(host):
    return ssh_command(host, "/usr/bin/python3", "-I", "-B", "-c", BOOT)


def call(host, action, *args):
    return json.loads(subprocess.check_output(remote(host), input=packet(host, action, args)))


def relay(hosts, releases):
    """Ask once for missing archives. Only the controller selects the source files."""
    leader, follower = hosts
    kinds = ("engine", "collectives", "assets")
    require(isinstance(releases, dict) and set(releases) == set(kinds)
            and all(type(r["bytes"]) is int and 0 < r["bytes"] < 2 << 30 for r in releases.values()),
            "invalid runtime archives")
    with pair_control.time_limit(7200), pair_control.rank_process(follower, BOOT, 7215, stderr=None) as dst:
        try:
            dst.stdin.write(packet(follower, "receive", [releases]))
            dst.stdin.flush()
            missing = read_report(dst)
            require(type(missing) is list and missing == [k for k in kinds if k in missing],
                    "invalid release request")
            if missing:
                needed = {k: releases[k] for k in missing}
                with pair_control.rank_process(leader, BOOT, 7215, stderr=None) as src:
                    src.stdin.write(packet(leader, "send", [needed]))
                    src.stdin.close()
                    left = sum(item["bytes"] for item in needed.values())
                    while left:
                        chunk = src.stdout.read(min(left, 1 << 20))
                        require(chunk, "short release")
                        dst.stdin.write(chunk)
                        left -= len(chunk)
                    require(not src.stdout.read(1) and src.wait() == 0, "release sender failed")
            # EOF alone could mean that the sender exited with an error.
            dst.stdin.write(b"!")
        finally:
            # A failed sender still owes the receiver EOF to discard its staged files.
            with contextlib.suppress(BrokenPipeError):
                dst.stdin.close()
            with contextlib.suppress(subprocess.TimeoutExpired):
                dst.wait(2)
        require(read_report(dst) is True and not dst.stdout.read(1) and dst.wait() == 0,
                "release receiver failed")


def inspect_pair(hosts, nic, digests=(None, None)):
    nodes = []
    for i, (host, digest) in enumerate(zip(hosts, digests, strict=True)):
        node = call(host, "check", nic, i == 0, digest)
        if digest is not None:
            require(node["program"] == digest, "rank program changed")
        nodes.append(node)
    a, b = nodes
    net = ipaddress.ip_network(a["ip"] + "/30", strict=False)
    require({a["ip"], b["ip"]} == set(map(str, net.hosts())) and a["network"] == b["network"]
            and a["seal"] != b["seal"], "need matching endpoints on one direct /30")
    require(a["key"] == b["key"], "rank key only present on one host, inspect before proceeding")
    for host, node in zip(hosts, nodes):
        print(f"{host} ready, {node['free_gib']} GiB free", flush=True)
    return nodes


def prepare(hosts, nic, check, prefill_4k=False):
    nodes = inspect_pair(hosts, nic)
    if check:
        return
    leader = hosts[0]
    print("1/4  Verify weights and build TensorFold on the leader.", flush=True)
    build = call(leader, "build", prefill_4k)
    require((build["flags"].get("TF_DSV41_PF_4K") == "1") == prefill_4k, "unexpected prefill profile")
    releases = build["releases"]
    print("2/4  Install and check both copies of the runtime.", flush=True)
    relay(hosts, releases)
    for host in hosts:
        call(host, "install", releases)

    def copy(job, files=None):
        item = releases["collectives"]
        code = transfer.prepare(job, hosts, [n["seal"] for n in nodes], *nodes[0]["network"],
                                (item["sha256"], item["bytes"]), files)
        digest = hashlib.sha256(code).hexdigest()
        with tempfile.NamedTemporaryFile(dir=STATE) as worker:
            worker.write(code)
            worker.flush()
            pair_control.run_pair(*hosts, Path(worker.name), digest, 150 if job == "probe" else 7200)

    print("3/4  Test RoCE, copy weights and pack local Engram tables.", flush=True)
    copy("probe")
    copy("model")
    tables = call(leader, "pack", releases)
    copy("tables-r1", tables[1])
    print("4/4  Verify both ranks and install their launchers.", flush=True)
    # The final reads are local to each Spark. Finish both SSH sessions
    # before comparing assets, provisioning a key or saving the pair.
    checks = [(dict(host=host, rank=i, network=node["network"], seal=node["seal"], **build), tables[i])
              for i, (host, node) in enumerate(zip(hosts, nodes, strict=True))]
    ranks = []
    with channels(hosts, "prepare", checks, seconds=7200) as workers:
        for i, (node, proc) in enumerate(zip(nodes, workers, strict=True)):
            result = read_report(proc)
            require(isinstance(result, dict) and set(result) == {"rank", "digest", "assets"}
                    and type(result["rank"]) is int and result["rank"] == i
                    and re.fullmatch("[0-9a-f]{64}", result["digest"]), "invalid prepared rank")
            ranks.append(dict(home=node["home"], seal=node["seal"], digest=result["digest"], assets=result["assets"]))
    check_rank.pair(*(dict(rank=i, assets=rank["assets"],
                           tables={f["name"]: f["sha256"] for f in tables[i] if f["name"].endswith(".bin")})
                      for i, rank in enumerate(ranks)))
    if not nodes[0]["key"]:
        rank_key.create(*hosts)
    save("pair.json", dict(hosts=hosts, ranks=ranks, prefill_4k=prefill_4k))
    print("Prepared. Run ./start.sh")


def admin(host, *argv):
    sudo = ["/usr/bin/sudo"]
    if not sys.stdin.isatty():
        sudo.append("-n")
    cmd = ssh_command(host, *sudo, "--", *argv)
    if sys.stdin.isatty():
        cmd[1] = "-t"
    subprocess.run(cmd, check=True)


def owned(unit, activation, rank):
    require(unit and activation and unit["Description"] == activation["description"]
            and unit["ActiveState"] == "active" and unit["LoadState"] == "loaded"
            and int(unit["MainPID"]) > 1 and re.fullmatch("[0-9a-f]{32}", unit["InvocationID"]),
            "unrecognized service, inspect systemctl status " + rank_unit.UNIT)
    require(unit["digest"] == activation["digests"][rank], "rank program changed")
    identity = [unit["InvocationID"], unit["MainPID"]]
    old = activation["units"][rank]
    require(old is None or identity == old, "service was replaced")
    return identity


def stop(hosts):
    activation = load("active.json", hosts)

    def identity(rank, unit):
        return None if unit is None else owned(unit, activation, rank)

    # Check both owners before asking for a fresh leader identity and idle
    # state. Both read-only channels must exit cleanly before either stop.
    with channels(hosts, "before_stop", seconds=120) as ranks:
        initial = [identity(i, read_report(proc)) for i, proc in enumerate(ranks)]
        advance(ranks[0])
        leader = identity(0, read_report(ranks[0]))
        if leader is not None:
            require(leader == initial[0], "service changed")
            advance(ranks[0])
            health = check_health(read_report(ranks[0]))
            require(health["ready"] and health["idle"], "leader is busy or warming, check status first")

    command = ("/usr/bin/systemctl", "stop", rank_unit.UNIT)
    if leader is not None:
        admin(hosts[0], *command)
    follower = identity(1, call(hosts[1], "status"))
    if follower is not None:
        require(follower == initial[1], "service changed")
        admin(hosts[1], *command)
    require(all(call(host, "status") is None for host in hosts), "service still present")
    if activation:
        (STATE / "active.json").unlink()
    print("Both ranks stopped.")


def verify_ranks(hosts, activation, units, *, startup=False, benchmark=False):
    for i, (host, unit) in enumerate(zip(hosts, units, strict=True)):
        owned(unit, activation, i)
        require(unit["roce"] is True, f"{host} has no native RoCE evidence")
        if activation.get("prefill_4k"):
            require(unit.get("prefill") != "fallback", f"{host} fell back to 2K prefill")
            if benchmark:
                require(unit.get("prefill") == "4k", f"{host} has no 4K workspace evidence")
        if not startup:
            require(unit["engram"] is True, f"{host} has no local Engram reads after inference")


def read_report(proc):
    line = proc.stdout.readline(4096)
    require(line.endswith(b"\n"), "incomplete rank response")
    return json.loads(line)


@contextlib.contextmanager
def channels(hosts, action, arguments=((True,), (False,)), *, seconds=1800):
    with pair_control.time_limit(seconds), contextlib.ExitStack() as stack:
        ranks = []
        complete = False
        try:
            stderr = None if action == "prepare" else subprocess.DEVNULL
            for host, args in zip(hosts, arguments, strict=True):
                proc = stack.enter_context(pair_control.rank_process(host, BOOT, seconds + 15, stderr=stderr))
                proc.stdin.write(packet(host, action, args))
                proc.stdin.flush()
                ranks.append(proc)
            yield ranks
            complete = True
        finally:
            # Give each worker EOF and time to remove its temporary sources
            # even if the controller rejects a report before the next request.
            for proc in ranks:
                with contextlib.suppress(BrokenPipeError):
                    proc.stdin.close()
            for proc in ranks:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(20 if complete else 2)
        for proc in ranks:
            require(proc.returncode == 0 and not proc.stdout.read(1), "rank channel failed")


def check_health(health):
    require(isinstance(health, dict) and type(health.get("ready")) is bool
            and type(health.get("idle")) is bool, "invalid pair health")
    return health


def reports(ranks, index, activation):
    pair = [read_report(proc) for proc in ranks]
    for i, (step, unit, _) in enumerate(pair):
        require(type(step) is int and step == index, "out-of-order rank status")
        owned(unit, activation, i)
    require(pair[1][2] is None, "unexpected follower health")
    return [unit for _, unit, _ in pair], check_health(pair[0][2])


def advance(proc):
    proc.stdin.write(b"?")
    proc.stdin.flush()


def wait_ready(hosts, activation):
    with channels(hosts, "watch") as ranks:
        for index in range(180):
            _, health = reports(ranks, index, activation)
            if health["ready"]:
                require(health["idle"], "need an idle leader for the startup check")
                break
            time.sleep(10)
            for proc in ranks:
                advance(proc)
        else:
            raise TimeoutError("ranks did not become ready in 30 minutes")

        # Journal evidence must follow readiness. Recheck both invocations
        # and the actual SSH exits before sending the warmup prompt.
        for proc in ranks:
            proc.stdin.write(b"!")
            proc.stdin.close()
        proofs = [read_report(proc) for proc in ranks]
    verify_ranks(hosts, activation, proofs, startup=True)


def start(hosts, nic):
    pair = load("pair.json", hosts)
    require(pair, "run ./prepare.sh first")
    ranks = pair["ranks"]
    require(len(ranks) == len(hosts), "incomplete pair")
    commands = [rank_unit.service_argv(Path(r["home"]) / "models/deepseek-1214", r["digest"]) for r in ranks]
    digests = [cmd[-1] for cmd in commands]
    nodes = inspect_pair(hosts, nic, digests)
    for node, rank in zip(nodes, ranks, strict=True):
        require(node["key"] and node["seal"] == rank["seal"] and node["home"] == rank["home"],
                "rank key missing or host changed")
    label = "DeepSeek-1214-" + secrets.token_hex(16)
    activation = dict(hosts=hosts, description=label, units=[None, None], digests=digests,
                      prefill_4k=pair.get("prefill_4k", False))
    save("active.json", activation)

    def launch(i):
        argv = commands[i]
        print("Starting", hosts[i], flush=True)
        admin(hosts[i], argv[0], "--description=" + label, *argv[1:])
        activation["units"][i] = owned(call(hosts[i], "status"), activation, i)
        save("active.json", activation)

    try:
        launch(1)
        follower_started = time.monotonic()
        launch(0)
        print("Waiting for both ranks. First load can take several minutes.", flush=True)
        wait_ready(hosts, activation)
        # TensorFold can open the Engram tables lazily on the first forward pass.
        with channels(hosts[:1], "warmup", [()], seconds=145) as (leader,):
            answer = read_report(leader)
            require(isinstance(answer, dict) and answer.get("correct") is True, "smoke test failed")
            warmup_seconds = time.monotonic() - follower_started
            advance(leader)
            proof = read_report(leader)
        verify_ranks(hosts, activation, [proof, call(hosts[1], "status", True)])
        print(f"Warmup passed {warmup_seconds:.1f} s after follower start.")
        print("Ready. The leader serves http://127.0.0.1:8888/v1")
    except (Exception, KeyboardInterrupt):
        print("Startup interrupted. Check ./start.sh status before ./stop.sh.", file=sys.stderr)
        raise


def rank_summary(hosts, activation, units):
    lines = []
    verified = True
    for i, (host, unit) in enumerate(zip(hosts, units, strict=True)):
        if unit is None:
            verified = False
            lines.append(f"{host} stopped")
            continue
        owned(unit, activation, i)
        if unit.get("prefill") == "fallback":
            verified = False
            lines.append(f"{host} using 2K prefill after a 4K allocation failure")
        elif unit["roce"] and unit["engram"]:
            detail = ""
            if activation.get("prefill_4k"):
                detail = ", 4K workspace ready" if unit.get("prefill") == "4k" else ", 4K workspace pending"
            reader = "Engram via io_uring" if unit["engram_uring"] else "Engram reader unconfirmed"
            lines.append(f"{host} active{detail}, {reader}")
        else:
            verified = False
            reason = "Engram reads" if unit["roce"] else "native RoCE"
            lines.append(f"{host} waiting for {reason}")
    return verified, lines


def status(hosts, bench, repeat=1, *, offset=0, warmup=False):
    activation = load("active.json", hosts)
    if not bench:
        with channels(hosts, "snapshot", seconds=120) as ranks:
            verified, lines = rank_summary(hosts, activation, [read_report(proc) for proc in ranks])
            if verified:
                advance(ranks[0])
                health = check_health(read_report(ranks[0]))
                state = "ready, idle" if health["idle"] else "ready, idle unconfirmed"
                lines.append("API " + (state if health["ready"] else "warming or unavailable"))
        print(*lines, sep="\n")
        return

    require(activation and len(activation["units"]) == len(hosts) and all(activation["units"]),
            "need both recorded service identities before benchmarking")
    indices = benchmark_indices(offset, repeat, warmup)
    samples = []
    started_us = time.time_ns() // 1000
    args = [(leader, offset, repeat, warmup) for leader in (True, False)]
    with channels(hosts, "bench", args) as ranks:
        units, health = reports(ranks, 0, activation)
        verified, lines = rank_summary(hosts, activation, units)
        print(*lines, sep="\n")
        require(verified and health["ready"] and health["idle"], "need an idle, verified pair")
        print("API ready")
        for index, lookup in enumerate(indices):
            # One lookup per acknowledgement. Sample the follower only after
            # the response, so its journal also covers this request.
            advance(ranks[0])
            step, sample = read_report(ranks[0])
            require(type(step) is int and step == index and isinstance(sample, dict)
                    and sample.get("correct") is True, "incorrect 32K response")
            if lookup is None:
                require("seed" not in sample, "unexpected seed on quick lookup")
            else:
                require(type(sample.get("seed")) is int and sample["seed"] == LOOKUPS[lookup][0],
                        "wrong benchmark seed")
            advance(ranks[1])
            units, health = reports(ranks, index + 1, activation)
            verify_ranks(hosts, activation, units, benchmark=True)
            require(health["ready"] and health["idle"], "pair became busy during benchmark")
            if activation.get("prefill_4k"):
                sample["workspace_rows"] = 4096
            samples.append(sample)

    # Publish timings only after both channels have closed successfully.
    if repeat == 1:
        print(json.dumps(samples[0]))
    else:
        finished_us = time.time_ns() // 1000
        require(0 < started_us < finished_us, "controller clock moved backwards during benchmark")
        result = {"started_us": started_us, "finished_us": finished_us}
        if warmup:
            result["warmup"] = samples.pop(0)
        print(json.dumps(dict(result, samples=samples, first_text_ms=timing(samples))))


def timing(samples):
    times = [s["first_text_ms"] for s in samples]
    return {"min": min(times), "median": median(times), "max": max(times)}


def read_block(path, index):
    # A saved bench run has rank status lines followed by a single JSON result.
    with path.open("rb") as stream:
        data = stream.read(16385)
    lines = data.splitlines()
    require(len(data) <= 16384 and lines and lines[-1].startswith(b"{")
            and not any(line.startswith(b"{") for line in lines[:-1]), "save one complete block per file")
    result = json.loads(lines[-1])
    rows = result["samples"]
    require(isinstance(rows, list) and len(rows) == 3, "expected three lookups per block")
    for i, row in enumerate(rows):
        seed, _ = LOOKUPS[3 * index + i]
        require(type(row["seed"]) is int and row["seed"] == seed and row["correct"] is True,
                "wrong lookup or incorrect answer")
        require(type(row["prompt_tokens"]) is int and 32768 <= row["prompt_tokens"] <= 32896
                and type(row["first_text_ms"]) is int and type(row["total_ms"]) is int
                and 0 < row["first_text_ms"] <= row["total_ms"] <= 1800000, "invalid lookup measurement")
    require(timing(rows) == result["first_text_ms"], "block timing mismatch")
    return result


def compare(paths):
    require(all(p.is_file() for p in paths) and len({(s.st_dev, s.st_ino) for s in map(Path.stat, paths)}) == 4,
            "save the four runs in separate files")
    blocks = [read_block(p, i // 2) for i, p in enumerate(paths)]
    # Both profiles use the same seeds. Check the controller's interval for
    # each block so swapping two files cannot reverse the comparison.
    timed = any("started_us" in b or "finished_us" in b for b in blocks)
    if timed:
        previous = 0
        for block in blocks:
            start, end = block.get("started_us"), block.get("finished_us")
            require(type(start) is int and type(end) is int and previous < start < end,
                    "need four complete, non-overlapping blocks in run order A0 B0 B1 A1")
            previous = end
    a0, b0, b1, a1 = (block["samples"] for block in blocks)
    a, b = a0 + a1, b0 + b1
    for profile in (a, b):
        widths = [s["workspace_rows"] for s in profile if "workspace_rows" in s]
        if widths:
            # ArcFlash calls its 8,064-row preset 8K. Both blocks must agree.
            require(len(widths) == len(profile) and widths[0] in (4096, 8064)
                    and all(type(n) is int and n == widths[0] for n in widths),
                    "expected the same workspace on all six samples of a profile (4096 or 8064 rows)")
    require([s["prompt_tokens"] for s in a] == [s["prompt_tokens"] for s in b], "input length mismatch")
    before, after = timing(a), timing(b)
    changes = [x["first_text_ms"] - y["first_text_ms"] for x, y in zip(a, b, strict=True)]
    return {"first_text_ms": {"A": before, "B": after}, "block_order_checked": timed,
            "b_reduction_percent": round(100 * (before["median"] - after["median"]) / before["median"], 2),
            "b_faster_pairs": sum(d > 0 for d in changes), "ties": changes.count(0)}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare", prog="./prepare.sh",
                               description="Set both SSH aliases in local.toml. Run ./prepare.sh --check first.")
    prep.add_argument("--prefill-4k", action="store_true", help="build for 4,096-row prompt processing")
    prep.add_argument("--check", action="store_true", help="check prerequisites only")
    launch = commands.add_parser("start", prog="./start.sh",
                                 description="Start the prepared pair and verify the first reply.")
    launch.add_argument("mode", nargs="?", choices=("status", "restart", "bench"),
                        help="Check both ranks and the API (status), restart an idle pair (restart) "
                             "or time uncached 32K lookups (bench).")
    series = launch.add_mutually_exclusive_group()
    series.add_argument("--repeat", type=int, choices=(3, 6),
                        help="bench only, time three or six distinct 32K lookups and report the median")
    series.add_argument("--block", type=int, choices=(0, 1),
                        help="bench only, run the first (0) or last (1) three lookups from the six-prompt series")
    series.add_argument("--compare", nargs=4, type=Path, metavar=("A0", "B0", "B1", "A1"),
                        help="bench only, compare four saved blocks offline in run order")
    launch.add_argument("--warmup", action="store_true",
                        help="run one unscored 32K lookup before --repeat or --block on the same connections")
    commands.add_parser("stop", prog="./stop.sh", description="Stop an idle pair, leader first.")
    args = parser.parse_args()
    if args.action == "start":
        if args.warmup and (args.mode != "bench" or (args.repeat is None and args.block is None)):
            launch.error("--warmup requires bench with --repeat or --block")
        if args.mode != "bench" and (args.repeat or args.block is not None or args.compare):
            launch.error("--repeat, --block and --compare require bench")
        if args.compare:
            try:
                print(json.dumps(compare(args.compare)))
            except (OSError, KeyError, TypeError, ValueError) as exc:
                launch.error(str(exc) if type(exc) is ValueError else "could not read benchmark blocks")
            return
    path = HERE.parent / "local.toml"
    require(path.is_file(), "copy scripts/local.example.toml to local.toml and set both hosts")
    hosts, nic = settings(path)
    STATE.mkdir(mode=0o700, exist_ok=True)
    private(STATE, directory=True)
    lock = os.open(STATE, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "prepare":
            prepare(hosts, nic, args.check, args.prefill_4k)
        elif args.action == "stop":
            stop(hosts)
        elif args.mode in ("status", "bench"):
            count = 3 if args.block is not None else args.repeat or 1
            status(hosts, args.mode == "bench", count, offset=3 * (args.block or 0), warmup=args.warmup)
        else:
            if args.mode == "restart":
                stop(hosts)
            start(hosts, nic)
    finally:
        os.close(lock)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(f"Remote command failed (exit {exc.returncode}).")
    except TimeoutError as exc:
        sys.exit(str(exc))
    except (OSError, subprocess.TimeoutExpired) as exc:
        sys.exit(f"Operation interrupted ({type(exc).__name__}). Check the SSH route and controller state.")
    except (ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
    except (TypeError, IndexError, KeyError):
        sys.exit("Invalid settings or incomplete remote reply. Check both ranks.")
