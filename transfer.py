"""Prepare a reviewable, self-contained worker, then run it on the two selected ranks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
from check_rank import SPANS, ROWSIZE
from collective import exchange
from distribute import distribute
from pair_control import run_pair
from release import install, private, require, snapshot
from stage import manifest


def worker(job, aliases, seals, interface, hca, gid, library, files):
    """Runs only inside the single-file worker. Keep the NCCL handle on private pipes."""
    import pwd
    import resource
    import socket

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    host = socket.gethostname()
    rank = aliases.index(host)
    require(host == sys.argv[1] and os.getuid() == 1000, "wrong target")
    os.umask(0o077)
    os.environ.clear()
    os.environ.update(PATH="/usr/bin:/bin", LANG="C", HOME=pwd.getpwuid(1000).pw_dir)
    root = Path.home() / "models/deepseek-1214"
    require(private(root, directory=True).st_dev == Path("/").stat().st_dev, "unexpected volume")

    def publish(pair):
        return distribute(pair, root, job, files)

    phase = "release"
    try:
        sha, size = library
        info = install(root, "collectives", sha, size, True)
        path = root / "runtime" / ("collectives-" + sha) / "lib/libnccl.so.2"
        phase = "snapshot"
        with snapshot(path, info["entrypoint"], private(path).st_size) as trusted:
            exchange(rank, Path("/proc/self/fd") / str(trusted.fileno()), interface, hca, gid,
                     seals[rank], None if job == "probe" else publish)
    except Exception as error:
        print("E" + json.dumps({"rank": rank, "stage": phase, "error": type(error).__name__}), flush=True)
        sys.exit(1)


def rank_one_files(items):
    sizes = {f"engram-l{n}-r1of2.bin": 4096 + (end - split) * ROWSIZE
             for n, (split, end) in SPANS.items()}
    meta = "engram-manifest.json"
    require(len(items) == 3 and {i["name"] for i in items} == set(sizes) | {meta}, "wrong rank")
    for entry in items:
        name, size = entry["name"], entry["bytes"]
        require(set(entry) == {"name", "bytes", "sha256"} and type(size) is int
                and (0 < size <= 32 << 20 if name == meta else size == sizes[name])
                and re.fullmatch(r"[a-f0-9]{64}", entry["sha256"]), "bad rank receipt")
    return items


def prepare(job, aliases, seals, interface, hca, gid, library, receipts=None):
    import inspect

    require(job in ("probe", "model", "tables-r1"), "job")
    require(len(aliases) == len(seals) == 2 and aliases[0] != aliases[1]
            and all(re.fullmatch("[a-z][a-z0-9-]{0,62}", x) for x in aliases), "rank aliases")
    require(seals[0] != seals[1] and all(re.fullmatch("[0-9a-f]{64}", x) for x in (*seals, library[0]))
            and 0 < library[1] < 2 << 30, "bad seals")
    require(all(re.fullmatch("[a-zA-Z0-9_.-]{1,15}", x) for x in (hca, interface))
            and 0 < gid <= 255, "bad link")
    require((job == "tables-r1") == (receipts is not None), "missing or unexpected table receipt")
    files = []
    if job == "model":
        files = manifest((HERE / "weights.lock.json").read_bytes())["model"]["files"]
    elif job == "tables-r1":
        files = rank_one_files(receipts)
    # One Python program travels over each verified route. No checkout, SSH
    # identity, NCCL ID or writable library search path is shared between ranks.
    modules = [(HERE / (name + ".py")).read_text() for name in ("release", "collective", "distribute")]
    modules[-1] = modules[-1].replace("from release import private, require, sha_file", "")
    arguments = (job, aliases, seals, interface, hca, gid, library, files)
    code = "\n".join(['__name__ = "worker"', "import sys", *modules, inspect.getsource(worker),
                      "worker(*" + repr(arguments) + ")", ""])
    compile(code, "worker", "exec")
    return code.encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("job", choices=("probe", "model", "tables-r1"))
    prep.add_argument("--seals", nargs=2, required=True)
    prep.add_argument("--interface", required=True)
    prep.add_argument("--hca", required=True)
    prep.add_argument("--gid", type=int, required=True)
    prep.add_argument("--library", nargs=2, required=True, metavar=("SHA256", "BYTES"))
    prep.add_argument("--rank-one", type=Path)
    run = sub.add_parser("run")
    run.add_argument("--sha256", required=True)
    run.add_argument("--seconds", type=int, default=150)
    for p in (prep, run):
        p.add_argument("leader")
        p.add_argument("follower")
        p.add_argument("path", type=Path)
    args = parser.parse_args()
    path = args.path.absolute()
    private(path.parent, directory=True)
    if args.action == "prepare":
        records = json.loads(args.rank_one.read_bytes()) if args.rank_one else None
        src = prepare(args.job, [args.leader, args.follower], args.seals, args.interface, args.hca,
                      args.gid, (args.library[0], int(args.library[1])), records)
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb") as out:
            out.write(src)
        print(hashlib.sha256(src).hexdigest())
    else:
        private(path)
        print(json.dumps(run_pair(args.leader, args.follower, path, args.sha256, args.seconds)))


if __name__ == "__main__":
    main()
