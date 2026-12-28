"""Build and run a digest-bound, foreground TensorFold rank via a transient systemd unit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import shlex
import socket
import sys

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
from check_rank import SPANS, ROWSIZE, assets
from pack_tables import inventory
from rank_runtime import PROFILE, weight_stamp
from release import private, require, sha_file
from stage import manifest, run as stage_files

UNIT = "tf-deepseek-1214.service"


def validate(plan):
    rank = plan["rank"]
    require(type(rank) is int and rank in (0, 1), "rank")
    require(re.fullmatch("[a-z][a-z0-9-]{0,62}", plan["host"]), "host")
    require(re.fullmatch("[0-9a-f]{64}", plan["seal"]), "link identity")
    require(hashlib.sha256(json.dumps(plan["flags"], sort_keys=True, separators=(",", ":")).encode()
                           ).hexdigest() == PROFILE, "unqualified profile")
    interface, device, gid = plan["network"]
    require(all(re.fullmatch("[a-zA-Z0-9_.-]{1,15}", name) for name in (device, interface))
            and type(gid) is int and 0 < gid <= 255, "network")
    require(set(plan["releases"]) == {"engine", "collectives", "assets"}, "release set")
    for item in plan["releases"].values():
        require(set(item) == {"sha256", "bytes", "verified"} and 0 < item["bytes"] < 2 << 30
                and set(item["verified"]) == {"entrypoint", "files", "bytes"} and
                all(re.fullmatch("[0-9a-f]{64}", value)
                    for value in (item["sha256"], item["verified"]["entrypoint"])), "release receipt")
    table = f"tables-r{rank}"
    require(set(plan["inputs"]) == {"model", table}, "input set")
    for item in plan["inputs"].values():
        require(set(item) == {"stamp", "files"} and re.fullmatch("[0-9a-f]{64}", item["stamp"]), "stamp")
    model = manifest((HERE / "weights.lock.json").read_bytes())["model"]["files"]
    require(plan["inputs"]["model"]["files"] == model, "wrong model")
    files = plan["inputs"][table]["files"]
    names = {"engram-manifest.json"}
    for layer, (split, total) in SPANS.items():
        name = f"engram-l{layer}-r{rank}of2.bin"
        names.add(name)
        rows = split if rank == 0 else total - split
        require(any(f["name"] == name and f["bytes"] == 4096 + rows * ROWSIZE for f in files), "rank geometry")
    require(len(files) == 3 and {f["name"] for f in files} == names and
            all(re.fullmatch("[0-9a-f]{64}", f["sha256"]) for f in files), "table receipt")
    require(set(plan) == {"rank", "host", "network", "seal", "releases", "inputs", "flags"}, "unexpected settings")


def render(plan):
    """Use the same standard-library-only sources on both offline ranks."""
    validate(plan)
    parts = ['__name__ = "native_rank"']
    for name in ("release", "collective", "rank_runtime"):
        part = (HERE / (name + ".py")).read_text()
        parts.append(re.sub(r"^from (?:release|collective) import .+$", "", part, flags=re.M))
    parts.append("plan = json.loads(" + repr(json.dumps(plan, separators=(",", ":"), sort_keys=True)) + ")")
    parts.append('''try:
    raise SystemExit(run(plan))
except InterruptedError:
    report("interrupted")
    raise SystemExit(130)
except Exception as exc:
    reason = str(exc) if type(exc) is ValueError and re.fullmatch("[a-zA-Z0-9 -]{1,64}", str(exc)) else "runtime"
    report("failure", kind=type(exc).__name__, reason=reason, errno=getattr(exc, "errno", None))
    raise SystemExit(1) from None
''')
    text = "\n".join(parts)
    compile(text, "rank", "exec")
    return text.encode()


def publish(root, source, digest):
    require(os.getuid() == 1000 and hashlib.sha256(source).hexdigest() == digest, "payload")
    device = private(root, directory=True).st_dev
    folder = root / "runtime"
    require(private(folder, directory=True).st_dev == device, "release device")
    cache = root / "cache"
    cache.mkdir(mode=0o700, exist_ok=True)
    require(private(cache, directory=True).st_dev == device, "cache device")
    name = "serve-" + digest + ".py"
    directory = os.open(folder, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        if not os.path.lexists(folder / name):
            fd = os.open(".", os.O_TMPFILE | os.O_RDWR, 0o600, dir_fd=directory)
            with os.fdopen(fd, "w+b") as out:
                out.write(source)
                out.flush()
                os.fsync(fd)
                out.seek(0)
                require(hashlib.file_digest(out, "sha256").hexdigest() == digest, "readback")
                os.link(f"/proc/self/fd/{fd}", name, dst_dir_fd=directory, follow_symlinks=True)
                os.fsync(directory)
        require(sha_file(folder / name) == digest, "installed payload")
    finally:
        os.close(directory)


# Only system utilities run before systemd sets the service UID. Hash and
# execute exactly the same bytes after dropping privileges. No shell or PATH lookup.
BOOT = """import hashlib,os,pathlib,sys
if os.getuid()!=1000 or os.getgid()!=1000:raise SystemExit(61)
path=pathlib.Path(sys.argv[1])
s=path.lstat()
if path.resolve()!=path or s.st_uid!=1000 or s.st_mode&0o077 or s.st_nlink!=1 or not path.is_file() or s.st_size>100000:raise SystemExit(62)
with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW),"rb") as f:data=f.read(100001)
if hashlib.sha256(data).hexdigest()!=sys.argv[2]:raise SystemExit(63)
exec(compile(data,"rank","exec"))
"""


def service_argv(root, digest):
    require(len(root.parts) == 5 and root.parts[:2] == ("/", "home")
            and re.fullmatch("[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", root.parts[2])
            and root.parts[3:] == ("models", "deepseek-1214")
            and re.fullmatch("[a-f0-9]{64}", digest), "unit input")
    path = root / "runtime" / ("serve-" + digest + ".py")
    properties = [
        "Type=exec", "Restart=no", "KillMode=control-group", "TimeoutStopSec=25s", "UMask=0077",
        "LimitCORE=0", "LimitMEMLOCK=infinity", "LimitSTACK=67108864", "TasksMax=2048",
        "NoNewPrivileges=yes", "CapabilityBoundingSet=", "ProtectSystem=strict", "ProtectHome=tmpfs",
        f"BindPaths={root}", f"ReadOnlyPaths={root}", f"ReadWritePaths={root}/cache",
        "InaccessiblePaths=-/run/docker.sock -/run/containerd -/run/user", "PrivateTmp=yes",
        "ProtectControlGroups=yes", "ProtectKernelModules=yes", "ProtectKernelTunables=yes",
        "StandardInput=null", "StandardOutput=journal", "StandardError=journal",
    ]
    return ["/usr/bin/systemd-run", "--unit=" + UNIT, "--collect", "--no-ask-password",
            "--expand-environment=no", "--uid=1000", "--gid=1000",
            *("--property=" + value for value in properties), "--",
            "/usr/bin/python3", "-I", "-B", "-c", BOOT, str(path), digest]


def prepare_local(root, plan, expected):
    """Rehash the inputs on this rank. Expected tables come from the leader's verified packer."""
    rank = plan["rank"]
    require(os.getuid() == 1000 and socket.gethostname() == plan["host"]
            and type(rank) is int and rank in (0, 1), "wrong host")
    raw = (HERE / "weights.lock.json").read_bytes()
    files = manifest(raw)["model"]["files"]
    table = f"tables-r{rank}"
    before = weight_stamp(root / "model", files)
    packed = weight_stamp(root / table, expected)
    stage_files(root, raw, ["model"], True, 4)
    require(before == weight_stamp(root / "model", files), "model changed")
    require(inventory(root / table, rank) == expected and packed == weight_stamp(root / table, expected),
            "packed rows changed")
    entry = plan["releases"]["assets"]
    report = assets(root / "runtime" / ("assets-" + entry["sha256"]), 131072, raw)
    plan["inputs"] = {"model": {"files": files, "stamp": before}, table: {"files": expected, "stamp": packed}}
    payload = render(plan)
    return payload, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", type=Path)
    parser.add_argument("tables", type=Path)
    parser.add_argument("--publish", metavar="REVIEWED_SHA256")
    args = parser.parse_args()
    os.umask(0o077)
    root = Path(pwd.getpwuid(1000).pw_dir) / "models/deepseek-1214"
    for path in (args.settings, args.tables):
        require(private(path.absolute()).st_size <= 1 << 20, "receipt too large")
    plan = json.loads(args.settings.read_bytes())
    entries = json.loads(args.tables.read_bytes())["tables"][plan["rank"]]
    payload, summary = prepare_local(root, plan, entries)
    digest = hashlib.sha256(payload).hexdigest()
    if args.publish:
        publish(root, payload, args.publish)
    print(json.dumps({"sha256": digest, "assets": summary, "installed": bool(args.publish)}))
    print(shlex.join(service_argv(root, digest)))


if __name__ == "__main__":
    main()
