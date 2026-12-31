"""Per-host operations for prepare.sh and start.sh. Runs as the Spark user."""
import contextlib
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import platform
import pwd
import re
import select
import signal
import shutil
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import rank_unit
from release import install, private, require, sha_file

HERE = Path(__file__).resolve().parent
ROOT = Path.home() / "models/deepseek-1214"
WEIGHTS = HERE / "weights.lock.json"
KINDS = ("engine", "collectives", "assets")


def read(*args):
    return subprocess.check_output(args, text=True, timeout=12).strip()


def link(interface):
    from collective import cable

    choices = []
    for path in Path("/sys/class/infiniband").glob("*/ports/1/gids/*"):
        try:
            ip = ipaddress.IPv6Address(path.read_text().strip()).ipv4_mapped
            if not ip or not ip.is_private or ip.is_loopback:
                continue
            port, gid = path.parents[1], int(path.name)
            nic = (port / "gid_attrs/ndevs" / path.name).read_text().strip()
            if interface and nic != interface:
                continue
            mac = (Path("/sys/class/net") / nic / "address").read_text().strip()
            seal = hashlib.sha256(f"{ip}/{mac}".encode()).hexdigest()
            network = [nic, port.parents[1].name, gid]
            cable(*network, seal)
            choices.append(dict(network=network, seal=seal, ip=str(ip)))
        except (OSError, ValueError, subprocess.CalledProcessError):
            continue
    require(len(choices) == 1, "expected one private /30 RoCE v2 link, check interface and GID")
    return choices[0]


def runtime_checks(log):
    events = {json.loads(line[7:])["event"] for line in log.splitlines() if line.startswith("tf1214 ")}
    # A generic read still proves Engram opened, but mixed evidence cannot
    # identify a single reader for this invocation.
    readers = events & {"engram-uring", "engram-read"}
    checks = {"roce": {"native-ib", "native-adapter", "tp-roce", "roce-gid"} <= events,
              "engram": bool(readers), "engram_uring": readers == {"engram-uring"}}
    if "prefill-4k-fallback" in events:
        checks["prefill"] = "fallback"
    elif "prefill-4k-workspace" in events:
        checks["prefill"] = "4k"
    return checks


def status(prove=False):
    fields = "LoadState,ActiveState,Description,MainPID,InvocationID"
    result = subprocess.run(["systemctl", "show", "--all", "--property=" + fields, rank_unit.UNIT],
                            text=True, stdout=subprocess.PIPE, timeout=12)
    unit = dict(line.split("=", 1) for line in result.stdout.splitlines())
    if unit.get("LoadState") == "not-found" and result.returncode in (0, 4):
        return None
    result.check_returncode()
    require(set(unit) == set(fields.split(",")), "incomplete service status")
    if unit["ActiveState"] == "active":
        pid = int(unit["MainPID"])
        process = Path("/proc") / str(pid)
        argv = (process / "cmdline").read_bytes().split(b"\0")[:-1]
        digest = argv[-1].decode()
        expected = rank_unit.service_argv(ROOT, digest)[-7:]
        require(process.stat().st_uid == 1000 and argv == list(map(os.fsencode, expected))
                and ("0::/system.slice/" + rank_unit.UNIT) in (process / "cgroup").read_text().splitlines(),
                "service ownership changed")
        unit["digest"] = digest
        if prove:
            log = read("journalctl", "--quiet", "--no-pager", "-o", "cat",
                       "_SYSTEMD_INVOCATION_ID=" + unit["InvocationID"])
            unit.update(runtime_checks(log))
    return unit


def snapshot(leader, *, stopping=False):
    # A stop needs a second leader check after both owners are known.
    # It must also work during recovery when journal evidence is missing.
    for _ in range(2 if stopping else 1):
        print(json.dumps(status(prove=not stopping)), flush=True)
        if not leader:
            return
        channel = sys.stdin.buffer
        require(select.select([channel], [], [], 90)[0], "status controller stopped responding")
        request = channel.read(1)
        if not request:
            return
        require(request == b"?", "invalid status request")
    from client import health

    print(json.dumps(health()), flush=True)


def watch(leader):
    if leader:
        from client import health

    # One outstanding observation per rank. The controller can ask only for
    # another sample or the final journal proof. EOF ends this launch's watch.
    channel = sys.stdin.buffer
    for index in range(180):
        unit = status()
        print(json.dumps([index, unit, health() if leader and unit else None]), flush=True)
        require(select.select([channel], [], [], 90)[0], "startup controller stopped responding")
        request = channel.read(1)
        if not request:
            return
        if request == b"!":
            print(json.dumps(status(True)), flush=True)
            return
        require(request == b"?", "invalid startup request")
    raise TimeoutError("startup timed out")


def warmup():
    from client import smoke

    print(json.dumps(smoke()), flush=True)
    # The controller stops the startup timer before we read the journal.
    channel = sys.stdin.buffer
    require(select.select([channel], [], [], 90)[0] and channel.read(1) == b"?",
            "warmup controller stopped responding")
    print(json.dumps(status(True)))


def benchmark_indices(offset, count, warmup):
    require(type(offset) is type(count) is int and type(warmup) is bool
            and (offset, count) in ((0, 1), (0, 3), (3, 3), (0, 6))
            and not (warmup and count == 1), "invalid benchmark block")
    # None selects the quick lookup. It must never displace a fixed seed.
    if count == 1:
        return [None]
    return ([None] if warmup else []) + list(range(offset, offset + count))


def benchmark(leader, offset, count, warmup=False):
    require(type(leader) is bool, "invalid benchmark rank")
    indices = benchmark_indices(offset, count, warmup)
    if leader:
        from client import bench, health

    def expire(_signum, _frame):
        raise TimeoutError("benchmark request timed out")

    channel = sys.stdin.buffer
    for step in range(len(indices) + 1):
        unit = status(True)
        print(json.dumps([step, unit, health() if leader and unit else None]), flush=True)
        if step == len(indices):
            return
        # EOF or a missing acknowledgement must never trigger another prompt.
        require(select.select([channel], [], [], 240)[0] and channel.read(1) == b"?",
                "benchmark controller stopped responding")
        if leader:
            previous = signal.signal(signal.SIGALRM, expire)
            signal.alarm(145)
            try:
                sample = bench(indices[step])
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, previous)
            print(json.dumps([step, sample]), flush=True)


def program_hash(digest):
    require(re.fullmatch("[a-f0-9]{64}", digest), "bad rank digest")
    program = ROOT / "runtime" / ("serve-" + digest + ".py")
    require(private(program).st_size < 100000, "rank program too large")
    return sha_file(program)


def inspect_host(interface, leader, digest):
    from rank_runtime import available

    preparing = digest is None
    require(sys.version_info >= (3, 11), "Python 3.11 or newer required")
    require(platform.machine() == "aarch64" and platform.system() == "Linux", "Linux arm64 required")
    require(ROOT.resolve() == ROOT and Path.home().stat().st_dev == Path("/").stat().st_dev,
            "home must use local root storage")
    require(not status(), "service exists, check status first")
    require(not Path("/etc/nccl.conf").exists(), "unexpected system NCCL configuration")
    require("GB10" in read("nvidia-smi", "--query-gpu=name", "--format=csv,noheader"), "GB10 required")
    require(not read("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"), "busy GPU")
    require(available() >= 110 * 1024, "free at least 110 GiB of memory per Spark")
    if preparing and leader:
        require(all(shutil.which(n) for n in ("git", "curl", "bash", "docker")), "missing build tool")
        read("docker", "version", "--format", "{{.Server.Version}}")
    if os.path.lexists(ROOT):
        private(ROOT, directory=True)
    disk = shutil.disk_usage(Path.home()).free
    require(disk > 135 << 30, "not enough room for prepared weights")
    if preparing and not ROOT.exists():
        require(disk >= (900 if leader else 650) << 30, "check first-build disk budget")
    key = ROOT / "runtime/rank-secret"
    if os.path.lexists(key):
        require(private(key).st_size == 45 and key.stat().st_mode & 0o777 == 0o600, "rank key metadata")
    info = dict(**link(interface), home=str(Path.home()), key=key.exists(), free_gib=disk >> 30)
    if not preparing:
        info["program"] = program_hash(digest)
    return info


def build(prefill_4k):
    import bundle
    import engine_config
    import offline
    import sources
    import stage
    from rank_runtime import PROFILE, PROFILE_4K

    # Stage and verify all weights before packing or distributing anything.
    stage.run(ROOT, WEIGHTS.read_bytes(), stage.GROUPS, False, 4)
    profile = PROFILE_4K if prefill_4k else PROFILE
    receipt = ROOT / ("build-" + profile[:16] + ".json")
    if receipt.exists():
        private(receipt)
        result = json.loads(receipt.read_bytes())
        raw = json.dumps(result["flags"], sort_keys=True, separators=(",", ":")).encode()
        require(hashlib.sha256(raw).hexdigest() == profile, "cached build profile mismatch")
        for kind in KINDS:
            item = result["releases"][kind]
            path = archive(kind, item)
            require(private(path).st_size == item["bytes"] and sha_file(path) == item["sha256"],
                    "cached release changed")
        return result
    lock = json.loads(bundle.LOCK.read_bytes())
    subprocess.run(["docker", "pull", "--platform", lock["platform"], lock["base"]], check=True,
                   stdout=sys.stderr)
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        scratch = Path(directory)
        inputs = scratch / "inputs"
        sources.fetch(inputs)
        flags = engine_config.render((inputs / "mia/scripts/config.sh").read_bytes(), prefill_4k=prefill_4k)
        artifacts = {}
        for kind in ("engine", "collectives", "aot", "assets"):
            print("Building", kind, flush=True)
            opts = SimpleNamespace(kind=kind, out=scratch, flags=None, aot=None, model=None)
            if kind in ("engine", "collectives"):
                opts.source = scratch / (kind + ".tar.gz")
                opts.sha256 = bundle.pack(inputs, opts.source, kind == "collectives")
            else:
                opts.flags = scratch / "flags.json"
                opts.flags.write_text(json.dumps(flags))
                opts.source = scratch / artifacts["engine"]["file"]
                opts.sha256 = artifacts["engine"]["sha256"]
                if kind == "assets":
                    opts.model = ROOT / "model"
                    opts.aot = (scratch / artifacts["aot"]["file"], artifacts["aot"]["sha256"])
            artifacts[kind] = offline.build(opts)
        for kind in KINDS:
            item = artifacts[kind]
            name = item.pop("file")
            item.pop("kind")
            if not os.path.lexists(ROOT / name):
                os.link(scratch / name, ROOT / name)
                # Drop the staging name before sha_file requires a single private link.
                (scratch / name).unlink()
            require(sha_file(ROOT / name) == item["sha256"], "release collision")
        result = dict(flags=flags, releases={k: artifacts[k] for k in KINDS})
        tmp = scratch / "receipt"
        tmp.write_text(json.dumps(result))
        os.link(tmp, receipt)
    return result


def archive(kind, item):
    require(kind in KINDS and re.fullmatch("[a-f0-9]{64}", item["sha256"])
            and type(item["bytes"]) is int and 0 < item["bytes"] < 2 << 30, "bad archive")
    prefix = "assets" if kind == "assets" else "release"
    return ROOT / (prefix + "-" + item["sha256"] + ".tar.gz")


def send_releases(releases):
    for kind, item in releases.items():
        path = archive(kind, item)
        require(private(path).st_size == item["bytes"], "wrong archive size")
        with path.open("rb") as source:
            shutil.copyfileobj(source, sys.stdout.buffer, 1 << 20)


def receive_releases(releases):
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    private(ROOT, directory=True)
    missing = {}
    for kind in KINDS:
        item = releases[kind]
        dest = archive(kind, item)
        if os.path.lexists(dest):
            require(private(dest).st_size == item["bytes"] and sha_file(dest) == item["sha256"],
                    "cached release changed")
        else:
            missing[kind] = dest
    print(json.dumps(list(missing)), flush=True)
    with contextlib.ExitStack() as stack:
        staged = {}
        for kind in missing:
            item = releases[kind]
            tmp = stack.enter_context(tempfile.NamedTemporaryFile(dir=ROOT))
            left = item["bytes"]
            while left:
                chunk = sys.stdin.buffer.read(min(left, 1 << 20))
                require(chunk, "short release")
                tmp.write(chunk)
                left -= len(chunk)
            tmp.flush()
            os.fsync(tmp.fileno())
            staged[kind] = Path(tmp.name)
            require(sha_file(staged[kind]) == item["sha256"], "corrupt transfer")
        # Publish only after all digests, the sender exit and the final EOF.
        require(sys.stdin.buffer.read(2) == b"!", "incomplete release transfer")
        for kind, dest in missing.items():
            os.link(staged[kind], dest)
    print("true")


def install_all(releases):
    for kind in KINDS:
        item = releases[kind]
        info = install(ROOT, kind, item["sha256"], item["bytes"])
        require(info == item["verified"], "release differs from build")


def pack(releases):
    import pack_tables

    engine = ROOT / "runtime" / ("engine-" + releases["engine"]["sha256"])
    return pack_tables.pack_tables(ROOT, engine, WEIGHTS.read_bytes())


def prepare(plan, expected):
    code, assets = rank_unit.prepare_local(ROOT, plan, expected)
    digest = hashlib.sha256(code).hexdigest()
    rank_unit.publish(ROOT, code, digest)
    return dict(rank=plan["rank"], digest=digest, assets=assets)


def dispatch(host, action, args):
    require(socket.gethostname() == host and os.getuid() == os.getgid() == 1000
            and Path(pwd.getpwuid(1000).pw_dir) == Path.home(), "wrong Spark or user")
    if action in ("snapshot", "before_stop"):
        snapshot(*args, stopping=action == "before_stop")
        return
    if action == "watch":
        watch(*args)
        return
    if action == "warmup":
        warmup(*args)
        return
    if action == "bench":
        benchmark(*args)
        return
    if action == "send":
        send_releases(*args)
        return
    if action == "receive":
        receive_releases(*args)
        return
    actions = {"check": inspect_host, "build": build,
               "install": install_all, "pack": pack, "prepare": prepare, "status": status}
    with contextlib.redirect_stdout(sys.stderr):
        result = actions[action](*args)
    print(json.dumps(result))
