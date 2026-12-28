"""Install a pinned release privately on local NVMe, without root or host changes."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tarfile
import tempfile

KINDS = {
    "engine": ("release", "SHA256SUMS", "bin/tensorfold-dsv41"),
    "collectives": ("release", "SHA256SUMS", "lib/libnccl.so.2"),
    "aot": ("assets", "AOTSUMS", "aot/aot.json"),
    "assets": ("assets", "ASSETSUMS", "aot/aot.json"),
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def private(path, directory=False):
    require(path.resolve() == path, "unsafe path")
    mode = path.lstat()
    require(mode.st_uid == os.getuid() and not mode.st_mode & 0o077, "not private")
    if directory:
        require(stat.S_ISDIR(mode.st_mode), "invalid directory")
    else:
        require(stat.S_ISREG(mode.st_mode) and mode.st_nlink == 1, "invalid file")
    return mode


def sha_file(path):
    private(path)
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


@contextmanager
def snapshot(archive, digest, size):
    """Parse exactly the bytes verified against the independent build receipt."""
    require(re.fullmatch("[a-f0-9]{64}", digest) and 0 < size < 2 << 30, "invalid receipt")
    require(private(archive).st_size == size, "wrong archive length")
    with os.fdopen(os.memfd_create("release", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING), "w+b") as data:
        with os.fdopen(os.open(archive, os.O_RDONLY | os.O_NOFOLLOW), "rb") as src:
            remaining = size
            while remaining:
                part = src.read(min(4 << 20, remaining))
                require(part, "short archive")
                data.write(part)
                remaining -= len(part)
            require(not src.read(1), "archive grew")
        data.flush()
        fcntl.fcntl(data, fcntl.F_ADD_SEALS, fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW |
                    fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL)
        data.seek(0)
        require(hashlib.file_digest(data, "sha256").hexdigest() == digest, "archive digest mismatch")
        data.seek(0)
        yield data


def unpack(stream, folder, kind, verify=False):
    """Allow only normal directories and files. Never follow archive links."""
    top, sums, required = KINDS[kind]
    total, seen, digests = 0, set(), {}
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            name = member.name
            path = Path(name)
            require(path.parts and path.parts[0] == top and ".." not in path.parts
                    and path.as_posix() == name and not any(c in name for c in "\r\n\\")
                    and name not in seen and len(seen) < 75000, "unsafe archive path")
            seen.add(name)
            total += member.size
            require(0 <= member.size and total < 6 << 30 and not member.mode & 0o7000, "bad size or mode")
            rel = path.relative_to(top)
            dest = folder / rel
            if member.isdir():
                if not verify and path != Path(top):
                    dest.mkdir(mode=0o700)
                private(dest, directory=True)
            else:
                require(member.isfile() and dest != folder, "unexpected member type")
                private(dest.parent, directory=True)
                source = archive.extractfile(member)
                if verify:
                    digest = hashlib.file_digest(source, "sha256").hexdigest()
                    require(sha_file(dest) == digest, "installed bytes changed")
                else:
                    mode = 0o700 if member.mode & 0o100 else 0o600
                    with os.fdopen(os.open(dest, os.O_EXCL | os.O_CREAT | os.O_WRONLY |
                                           os.O_NOFOLLOW, mode), "wb") as out:
                        shutil.copyfileobj(source, out, 4 << 20)
                        out.flush()
                        os.fsync(out.fileno())
                    digest = sha_file(dest)
                require(private(dest).st_size == member.size and
                        bool(dest.stat().st_mode & 0o100) == bool(member.mode & 0o100), "file mismatch")
                digests[rel.as_posix()] = digest
    require(required in digests and sums in digests and private(folder / sums).st_size < 16 << 20,
            "missing release files")
    digests.pop(sums)
    lines = (folder / sums).read_text().splitlines()
    expected = {f"{v}  {k}" for k, v in digests.items()}
    require(len(lines) == len(expected) and set(lines) == expected, "checksum set mismatch")
    installed = {str(Path(top) / p.relative_to(folder)) for p in folder.rglob("*")}
    require(({top} | installed) == seen,
            "unexpected installed paths")
    return {"files": len(digests), "bytes": total, "entrypoint": digests[required]}


def install(root, kind, digest, size, verify_only=False):
    require(os.getuid() != 0 and kind in KINDS, "user installation only")
    device = private(root, directory=True).st_dev
    parent = root / "runtime"
    if not verify_only:
        parent.mkdir(mode=0o700, exist_ok=True)
    require(private(parent, directory=True).st_dev == device, "different output volume")
    prefix = kind if kind in ("aot", "assets") else "release"
    require(re.fullmatch("[a-f0-9]{64}", digest), "invalid digest")
    archive = root / f"{prefix}-{digest}.tar.gz"
    target = parent / f"{kind}-{digest}"
    fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with snapshot(archive, digest, size) as stream:
            if verify_only or os.path.lexists(target):
                require(private(target, directory=True).st_dev == device, "wrong volume")
                return unpack(stream, target, kind, verify=True)
            with tempfile.TemporaryDirectory(dir=parent) as tmp:
                stage = Path(tmp) / "staged"
                stage.mkdir(mode=0o700)
                info = unpack(stream, stage, kind)
                require(not os.path.lexists(target), "concurrent install")
                stage.rename(target)
                os.fsync(fd)
                return info
    finally:
        os.close(fd)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("kind", choices=KINDS)
    p.add_argument("sha256")
    p.add_argument("bytes", type=int)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    print(json.dumps(install(args.root, args.kind, args.sha256, args.bytes, args.verify)))
