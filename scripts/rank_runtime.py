"""Run exactly one verified native TensorFold rank as an unprivileged service."""
import fcntl
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import pwd
import re
import resource
import selectors
import shutil
import signal
import socket
import stat
import subprocess
import time

from collective import cable, environment, listener_addresses
from release import install, private, require

PROFILE = "f2776db0b3ed2d8ca5aac656e9b68d20efc6893af2b9164511ae95f4ec6fd968"
PROFILE_4K = "f0fa117672de37ae7c377b107ddf9fa0c3850d575d73b3d6cc8139a99cd71a48"
MODEL_NAME = "DeepSeek-V4.1-Flash-1214"
API_PORT = 8888
PLAN_PORT = 29578
MIB = 1 << 20


def weight_stamp(directory, files):
    """Recheck a full offline verification's file identities before consuming them."""
    device = private(directory, directory=True).st_dev
    require({p.name for p in directory.iterdir()} == {f["name"] for f in files}, "input set changed")
    summary = []
    for entry in files:
        status = private(directory / entry["name"])
        require(status.st_dev == device and status.st_size == entry["bytes"], "file changed")
        summary.append((status.st_dev, status.st_ino, status.st_size, status.st_ctime_ns, status.st_mtime_ns))
    return hashlib.sha256(json.dumps(summary).encode()).hexdigest()


def check_assets(folder, flags):
    # A 4K rank needs both the long-segment AOT programs and the 2K fallback.
    marker = folder / "prefill-4k"
    if flags.get("TF_DSV41_PF_4K") == "1":
        require(os.path.lexists(marker) and private(marker).st_size == 65
                and marker.read_text() == PROFILE_4K + "\n", "need matching 4K assets")
    else:
        require(not os.path.lexists(marker), "unexpected 4K assets")


def command(root, cache, rank, network, local, paths, flags):
    require(type(rank) is int and rank in (0, 1), "bad rank")
    policy = json.dumps(flags, sort_keys=True, separators=(",", ":")).encode()
    require(hashlib.sha256(policy).hexdigest() in (PROFILE, PROFILE_4K), "settings differ from the AOT build")
    interface, hca, gid = network
    address = ipaddress.IPv4Address(local)
    net = ipaddress.ip_network(f"{local}/30", strict=False)
    require(address in net.hosts() and address.is_private and not address.is_loopback, "wrong link")
    peer, = (ip for ip in net.hosts() if ip != address)
    master = str(address if rank == 0 else peer)
    engine, assets = paths["engine"], paths["assets"]
    key = root / "runtime/rank-secret"
    mailbox = engine / "share/tp_mailbox.fatbin"
    binary = engine / "bin" / ("tf-dsv41" if rank else "tensorfold-dsv41")
    env = {
        **flags, **environment(interface, hca, gid, local),
        "HOME": str(cache), "LANG": "C", "PATH": f"{engine}/bin:/usr/bin:/bin",
        "LD_LIBRARY_PATH": str(engine / "lib"), "TMPDIR": str(cache / "tmp"),
        "CUDA_VISIBLE_DEVICES": "0", "CUDA_CACHE_PATH": str(cache / "cuda"),
        "NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,NET",
        # NCCL line-buffers an explicit file. Keep startup proof on the child's
        # private stderr pipe so a block-buffered stdout cannot hide the backend.
        "NCCL_DEBUG_FILE": "/proc/self/fd/2",
        "TF_DSV41_ASSETS": str(assets), "TF_DSV41_ENGRAM_DIR": str(root / f"tables-r{rank}"),
        "TF_DSV41_CALIB_DIR": str(cache / "calib"), "TF_DSV41_PREPARED": str(cache / "prepared"),
        "TF_DSV41_BOOT_TRACE": "1", "TF_TP_KERNEL_IMAGE": str(mailbox),
        "TF_NCCL_LIB": str(paths["collectives"] / "lib/libnccl.so.2"),
        "TF_TP_MASTER": master, "TF_TP_LISTEN": master, "TF_TP_PLAN_PORT": str(PLAN_PORT),
        "TF_TP_PORT": str(PLAN_PORT - 7), "TF_TP_RANK": str(rank), "TF_TP_DEVICE": "0",
        "TF_TP_ROCE_WIRE": "verbs", "TF_TP_ROCE_FALLBACK": "error",
        "TF_TP_ROCE_HCAS": "1", "TF_TP_ROCE_HCA": f"{hca}:{gid}", "TF_RANK_SECRET_FILE": str(key),
    }
    if rank:
        argv = [str(binary), "follow", str(root / "model"), str(assets)]
    else:
        argv = [str(binary), "serve", str(root / "model"), "--host", "127.0.0.1",
                "--port", str(API_PORT), "--name", MODEL_NAME, "--context", flags["TF_DSV41_CONTEXT"],
                "--parallel", flags["TF_DSV41_SLOTS"], "--max-tokens", "16384",
                "--reasoning-effort", "high"]
    return argv, env


def available():
    match = re.search(r"(?m)^MemAvailable:\s+(\d+)\s+kB$", Path("/proc/meminfo").read_text())
    require(match, "missing memory accounting")
    return int(match[1]) // 1024


def pressure(mib, now, low_since):
    """The hard floor acts immediately. Four continuous seconds below the soft floor stop the pair."""
    if mib >= 2048:
        return None, False
    since = low_since if low_since is not None else now
    return since, mib < 1024 or now - since >= 4.0


def inspect_ports(pid, rank, local):
    """Check only this child. An unrelated service cannot satisfy readiness."""
    api, plan, collective_count = False, False, 0
    for ip, port in listener_addresses(pid):
        if not rank and (ip, port) == ("127.0.0.1", API_PORT):
            api = True
        elif not rank and (ip, port) == (local, PLAN_PORT):
            plan = True
        elif ip == local and 50000 <= port <= 50255:
            collective_count += 1
        else:
            raise ValueError("listener outside plan")
    return api, plan, collective_count


def evidence(line, rank, hca, gid):
    """Record fixed events only. Neither prompts nor arbitrary engine log lines enter the journal."""
    if "Using network Socket" in line or "synthetic index rows" in line or "RoCE unavailable" in line:
        raise ValueError("unexpected transport or synthetic data")
    if f"tp: rank {rank} of 2 up (roce, NCCL 23207" in line:
        return "tp-roce"
    if f"tp roce: {hca} GID {gid} (" in line:
        return "roce-gid"
    if "Using network IB" in line:
        return "native-ib"
    if "NET/IB : Using" in line and hca + ":1" in line:
        return "native-adapter"
    if "engram: rows from " in line and f"/tables-r{rank} " in line:
        return "engram-uring" if "io_uring on" in line else "engram-read"
    if "serve knobs:" in line and "prefill rows 4096 (4K:" in line:
        return "prefill-4k-configured"
    if f"prefill 4K: rank {rank}: workspace " in line and "allocated and zeroed" in line:
        return "prefill-4k-workspace"
    if "prefill workspace:" in line and "2,048-row segments (fallback" in line:
        return "prefill-4k-fallback"
    if "dsv41 lookup:" in line and ", prediction" in line:
        return "prediction-armed"
    for marker, tag in (
        ("tp bootstrap: rank 0 listens", "plan-listen"),
        ("boot trace: buffer plan", "buffers"),
        ("engram wkv: output-column sharded", "engram-sharded"),
        ("dsv41 draft costs:", "draft-costs"),
        ("dsv41 depth:", "draft-depth"),
        ("dsv41 lookup:", "lookup"),
        ("not written (", "prepared-write-error"),
        ("cannot load", "load-error"),
        ("No such file or directory", "file-error"),
        ("OutOfMemory", "oom"),
        ("out of memory", "oom"),
        ("wrong ELF", "loader-error"),
        ("CUDA_ERROR_", "cuda-error"),
        ("ibv_reg_mr", "registration-error"),
        ("did not prove the group's key", "peer-auth-error"),
        ("failed:", "failed"),
        ("error:", "error"),
    ):
        if marker in line:
            return tag
    return None


def report(event, **values):
    print("tf1214 " + json.dumps({"event": event, **values}, separators=(",", ":")), flush=True)


def monitor(proc, rank, network, local):
    start = time.monotonic()
    low = None
    last = None
    checked = 0
    minimum = reported = available()
    next_report = start + 10
    pending = b""
    seen = set()
    with selectors.DefaultSelector() as poll:
        poll.register(proc.stdout, selectors.EVENT_READ)
        eof = False
        while proc.poll() is None or not eof:
            now = time.monotonic()
            mib = available()
            minimum = min(minimum, mib)
            if now >= next_report and minimum < reported:
                report("memory", seconds=int(now - start), available_mib=mib, min_available_mib=minimum)
                reported = minimum
                next_report = now + 30
            low, stop = pressure(mib, now, low)
            if stop:
                report("memory-stop", available_mib=mib)
                raise MemoryError
            if proc.returncode is None and now >= checked:
                try:
                    current = inspect_ports(proc.pid, rank, local)
                except FileNotFoundError:
                    if proc.poll() is None:
                        raise
                else:
                    if current != last:
                        report("ports", api=current[0], plan=current[1], collective=current[2])
                        last = current
                checked = now + (1 if now - start < 600 else 15)
            if not poll.select(0.25):
                continue
            chunk = os.read(proc.stdout.fileno(), 65536)
            if not chunk:
                poll.unregister(proc.stdout)
                eof = True
                chunk = b"\n"
            lines = (pending + chunk).split(b"\n")
            pending = lines.pop()[-65536:]
            for raw in lines:
                line = raw.decode("utf-8", errors="replace")
                tag = evidence(line, rank, network[1], network[2])
                if tag and tag not in seen:
                    report(tag, seconds=int(now - start), available_mib=mib)
                    seen.add(tag)
                if "failure-class" not in seen:
                    match = re.search(r"(?:error: |error\.|cannot load [^()\n]* \()([A-Z][a-zA-Z0-9_]{2,55})(?:\)|\s|$)", line)
                    if match:
                        report("failure-class", name=match[1])
                        seen.add("failure-class")
    report("exit", status=proc.returncode, min_available_mib=minimum)
    return proc.returncode


def stop_owned(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def run(plan):
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    require(os.getuid() == os.getgid() == 1000 and socket.gethostname() == plan["host"], "wrong user or host")
    require(resource.getrlimit(resource.RLIMIT_MEMLOCK)[0] == resource.RLIM_INFINITY, "memlock")
    stack = resource.getrlimit(resource.RLIMIT_STACK)[0]
    require(stack == resource.RLIM_INFINITY or stack >= 64 * MIB, "stack")
    os.environ.clear()
    root = Path(pwd.getpwuid(1000).pw_dir) / "models/deepseek-1214"
    device = private(root, directory=True).st_dev
    require(device == Path("/").stat().st_dev, "unexpected volume")
    rank = plan["rank"]
    require(type(rank) is int and rank in (0, 1), "wrong rank")
    network = plan["network"]
    local, _ = cable(*network, plan["seal"])
    require(not os.path.lexists("/etc/nccl.conf"), "external NCCL configuration")
    require(available() >= 110 * 1024, "insufficient starting memory")
    key = private(root / "runtime/rank-secret")
    require(key.st_size == 45 and stat.S_IMODE(key.st_mode) == 0o600, "rank key")
    paths = {}
    for kind in ("engine", "collectives", "assets"):
        entry = plan["releases"][kind]
        info = install(root, kind, entry["sha256"], entry["bytes"], verify_only=True)
        require(info == entry["verified"], "release changed")
        paths[kind] = root / "runtime" / (kind + "-" + entry["sha256"])
    check_assets(paths["assets"], plan["flags"])
    for name, count in (("model", 48), (f"tables-r{rank}", 3)):
        proof = plan["inputs"][name]
        require(len(proof["files"]) == count and private(root / name, directory=True).st_dev == device,
                "wrong weight set")
        require(weight_stamp(root / name, proof["files"]) == proof["stamp"], "rehash changed inputs")
    cache = root / "cache"
    require(private(cache, directory=True).st_dev == device, "cache device")
    lock = os.open(cache, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return serve(root, cache, plan, local, paths)
    finally:
        os.close(lock)


def serve(root, cache, plan, local, paths):
    rank, network = plan["rank"], plan["network"]
    device = cache.stat().st_dev
    # Keep prepared images and calibration tied to the immutable model, build and rank.
    label = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:24]
    cache = cache / label
    for folder in (cache, cache / "tmp", cache / "cuda", cache / "calib",
                   cache / "prepared", cache / ".cache", cache / ".cache/tensorfold",
                   cache / ".cache/tensorfold/file-digests"):
        folder.mkdir(mode=0o700, exist_ok=True)
        require(private(folder, directory=True).st_dev == device, "wrong cache volume")
    argv, env = command(root, cache, rank, network, local, paths, plan["flags"])
    require(private(Path(argv[0])).st_mode & 0o100, "binary mode")
    require(private(Path(env["TF_TP_KERNEL_IMAGE"])).st_size > 0, "missing transport kernel")
    require(shutil.disk_usage(cache).free > 135 << 30, "insufficient prepared space")

    def stop(signum, frame):
        for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, signal.SIG_IGN)
        raise InterruptedError

    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    report("start", rank=rank, available_mib=available())
    with subprocess.Popen(argv, cwd=cache, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, bufsize=0) as proc:
        try:
            return monitor(proc, rank, network, local)
        finally:
            stop_owned(proc)
