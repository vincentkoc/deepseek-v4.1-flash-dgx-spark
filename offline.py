"""Build one checked release on the arm64 host. Everything crosses stdin/stdout."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
from rank_runtime import PROFILE
from release import KINDS, private, require, sha_file, snapshot, unpack
from stage import manifest

BUILD = """set -euo pipefail
umask 022
cd /work
tar --no-same-owner -xzf - >&2
bash /work/build.sh </dev/null >&2
tar -czf - --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 -C /work release
"""


def command(kind, flags):
    spec = json.loads((HERE / "runtime.lock.json").read_bytes())
    args = ["docker", "run", "--rm", "--pull", "never", "--platform", spec["platform"], "-i",
            "--runtime", "runc", "--user", "1000:1000", "--network", "none", "--ipc", "private",
            "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--cpus", "6", "--memory", "32g", "--memory-swap", "32g", "--pids-limit", "768",
            "--log-driver", "none", "-e", "NVIDIA_VISIBLE_DEVICES=void",
            "--tmpfs", "/tmp:rw,nosuid,nodev,size=512m,mode=1777"]
    if kind in ("engine", "collectives"):
        require(flags is None, "unexpected engine configuration")
        args.extend(["--tmpfs", "/work:rw,exec,nosuid,nodev,size=22g,mode=1777"])
        script = BUILD
    else:
        require(kind in ("aot", "assets") and isinstance(flags, dict), "engine flags required")
        raw = json.dumps(flags, sort_keys=True, separators=(",", ":")).encode()
        require(hashlib.sha256(raw).hexdigest() == PROFILE, "profile differs from native runtime")
        args.extend(["--tmpfs", "/opt/tensorfold:rw,exec,nosuid,nodev,size=1g,mode=1777",
                     "--tmpfs", "/assets:rw,nosuid,nodev,size=6g,mode=1777",
                     "--tmpfs", "/work:rw,exec,nosuid,nodev,size=16g,mode=1777"])
        for key, value in sorted(flags.items()):
            args.extend(["-e", key + "=" + value])
        script = (HERE / ("prepare_aot.sh" if kind == "aot" else "finish_assets.sh")).read_text()
    return args + ["--entrypoint", "/usr/bin/timeout", spec["base"], "--kill-after=30s", "3400s",
                   "/bin/bash", "--noprofile", "--norc", "-c", script]


def add(archive, name, stream):
    entry = tarfile.TarInfo(name)
    entry.size = os.fstat(stream.fileno()).st_size
    entry.mode = 0o600
    archive.addfile(entry, stream)


@contextmanager
def inputs(opts):
    finish = opts.kind == "assets"
    require((finish and opts.aot and opts.model) or
            (not finish and opts.aot is None and opts.model is None), "assets require AOT and model")
    source = opts.source.absolute()
    with snapshot(source, opts.sha256, private(source).st_size) as primary:
        if not finish:
            yield primary
            return
        entries = manifest((HERE / "weights.lock.json").read_bytes())["model"]["files"]
        aot = Path(opts.aot[0]).absolute()
        with tempfile.TemporaryFile(dir=opts.out) as stream:
            with tarfile.open(fileobj=stream, mode="w|") as archive:
                add(archive, "engine.tar.gz", primary)
                with snapshot(aot, opts.aot[1], private(aot).st_size) as data:
                    add(archive, "aot.tar.gz", data)
                for name in ("config.json", "tokenizer.json"):
                    item, = (entry for entry in entries if entry["name"] == name)
                    with snapshot(opts.model.absolute() / name, item["sha256"], item["bytes"]) as data:
                        add(archive, name, data)
            stream.seek(0)
            yield stream


def build(opts):
    out = opts.out.absolute()
    private(out, directory=True)
    argv = command(opts.kind, json.loads(opts.flags.read_bytes()) if opts.flags else None)
    # Keep partial output invisible and refuse to replace a previous result.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp) / "built.tar.gz"
        with inputs(opts) as data, path.open("xb") as target:
            subprocess.run(argv, stdin=data, stdout=target, check=True)
            target.flush()
            os.fsync(target.fileno())
        size = private(path).st_size
        require(0 < size < 2 << 30, "unexpected archive size")
        digest = sha_file(path)
        check = Path(tmp) / "check"
        check.mkdir(mode=0o700)
        with path.open("rb") as body:
            proof = unpack(body, check, opts.kind)
        prefix = opts.kind if opts.kind in ("aot", "assets") else "release"
        name = f"{prefix}-{digest}.tar.gz"
        os.link(path, out / name)
        path.unlink()
        fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return {"kind": opts.kind, "file": name, "sha256": digest, "bytes": size, "verified": proof}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("source", type=Path, help="input bundle, or engine release for aot and assets")
    parser.add_argument("sha256", help="previously recorded source digest")
    parser.add_argument("out", type=Path, help="existing private output directory")
    parser.add_argument("--flags", type=Path, help="engine_config.py output for aot and assets")
    parser.add_argument("--aot", nargs=2, metavar=("ARCHIVE", "SHA256"))
    parser.add_argument("--model", type=Path, help="verified model directory for the assets phase")
    os.umask(0o077)
    print(json.dumps(build(parser.parse_args())))
