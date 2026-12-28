"""Pack verified, already patched public sources for the offline arm64 build."""
import argparse
from contextlib import contextmanager
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
LOCK = HERE / "runtime.lock.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def files(base):
    for sub, prefix in (
        ("tf", "tf"),
        ("tfref/src", "ref/src"),
        ("jayref/engine/zig/tools/zig", "tools"),
        ("dlpack", "dlpack"),
    ):
        root = base / sub
        require(root.is_dir() and root.resolve() == root, "missing source")
        for item in sorted(root.rglob("*")):
            rel = item.relative_to(root)
            require(not item.is_symlink() and ".git" not in rel.parts, "unsafe source")
            if not item.is_dir():
                yield item, f"{prefix}/{rel.as_posix()}"
    gitdir = base / "xgrammar-release.git"
    for ext in ("pack", "idx"):
        item, = (gitdir / "objects/pack").glob(f"pack-*.{ext}")
        yield item, "xgobjects/" + item.name
    yield gitdir / "shallow", "xgobjects/shallow"
    for name in ("webp.tar.gz", "jpeg.tar.gz", "zig.tar.xz"):
        yield base / name, name
    yield HERE / "build.sh", "build.sh"
    yield LOCK, "runtime.lock.json"


def add(archive, name, data):
    entry = tarfile.TarInfo(name)
    entry.size = len(data)
    entry.mode = 0o644
    archive.addfile(entry, io.BytesIO(data))


def nccl_files(base):
    yield HERE / "nccl_ports.py", "nccl_ports.py"
    yield HERE / "build_nccl.sh", "build.sh"
    root = base / "nccl"
    for name in ("LICENSE.txt", "ThirdPartyNotices.txt", "Makefile", "src", "makefiles"):
        part = root / name
        for item in [part] if part.is_file() else sorted(part.rglob("*")):
            require(not item.is_symlink(), "unsafe NCCL input")
            if not item.is_dir():
                yield item, item.relative_to(base).as_posix()


def inputs(base, nccl=False):
    for item, name in nccl_files(base) if nccl else files(base):
        require(item.is_file() and item.resolve() == item, "unsafe input")
        require(not any(c in name for c in "\r\n\\"), "ambiguous filename")
        data = item.read_bytes()
        yield name, data, hashlib.sha256(data).hexdigest()


@contextmanager
def exclusive(output):
    with output.open("xb") as raw:
        try:
            yield raw
            raw.flush()
            os.fsync(raw.fileno())
        except BaseException:
            if os.path.samestat(output.lstat(), os.fstat(raw.fileno())):
                output.unlink()
            raise


def pack(base, output, nccl=False):
    spec = json.loads(LOCK.read_bytes())
    expected = ("882b9a7484b63501ec2d5a6c5b621c8ee5928ad6fad8b0d416b5f323e64a61ee"
                if nccl else spec["patched_tree_sha256"])
    with exclusive(output) as raw:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=2, fileobj=raw, mtime=0) as stream:
            with tarfile.open(mode="w|", fileobj=stream) as archive:
                checksums, source = [], hashlib.sha256()
                for name, data, digest in inputs(base, nccl):
                    line = f"{digest}  {name}\n".encode()
                    if name in spec["downloads"]:
                        require(spec["downloads"][name]["sha256"] == digest, "download mismatch")
                    elif (name not in ("runtime.lock.json", "build.sh", "nccl_ports.py")
                          and not name.startswith("xgobjects/")):
                        source.update(line)
                    checksums.append(line)
                    add(archive, name, data)
                require(source.hexdigest() == expected, "patched tree mismatch")
                add(archive, "SHA256SUMS", b"".join(checksums))
    with output.open("rb") as result:
        print(hashlib.file_digest(result, "sha256").hexdigest(), output.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--nccl", action="store_true", help="build the private NCCL input instead")
    opts = parser.parse_args()
    pack(opts.source.resolve(), opts.output, opts.nccl)
