"""Broadcast already published public files through an initialized two-GPU pair."""
import fcntl
import hashlib
import os
import re
import shutil
import time

from release import private, require, sha_file


def consensus(pair, values):
    """Sum a small byte vector on both ranks, preserving each rank's half."""
    size = len(values)
    require(0 < size <= len(pair.host), "bad handshake")
    pair.host[:size] = values
    pair.copy(pair.buffer, pair.host_ptr, size, 1)
    pair.reduce(pair.buffer, pair.buffer, size, 1, 0, pair.comm, None)
    pair.sync()
    pair.copy(pair.host_ptr, pair.buffer, size, 2)
    return bytes(pair.host[:size])


def select(pair, directory, files):
    """Take a snapshot. The source may still be downloading other shards."""
    flags = bytearray(2 * len(files))
    for i, item in enumerate(files):
        path = directory / item["name"]
        if not pair.rank and os.path.lexists(path.with_name(path.name + ".partial")):
            continue
        exists = os.path.lexists(path)
        if exists:
            require(private(path).st_size == item["bytes"], "unexpected final size")
        if pair.rank and exists:
            require(not os.path.lexists(path.with_name(path.name + ".relay-partial")),
                    "ambiguous destination")
        flags[2 * i + pair.rank] = (not exists) if pair.rank else exists
    mask = consensus(pair, flags)
    require(len(mask) == len(flags) and all(bit in (0, 1) for bit in mask), "invalid file mask")
    return [item for i, item in enumerate(files) if mask[2*i:2*i+2] == b"\x01\x01"]


def send_file(pair, path, size):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as src:
        require(os.path.samestat(os.fstat(src.fileno()), private(path)), "source changed")
        while size:
            n = min(len(pair.host), size)
            require(src.readinto(memoryview(pair.host)[:n]) == n, "short read")
            pair.send(n)
            size -= n
        require(not src.read(1), "source grew")


def receive_file(pair, dest, size, digest):
    """Keep an exact resumable prefix. Publish only a full file verified from disk."""
    partial = dest.with_name(dest.name + ".relay-partial")
    flags = os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW
    if os.path.lexists(partial):
        existing = private(partial).st_size
        require(existing <= size, "oversized partial")
    else:
        existing = 0
        flags |= os.O_CREAT | os.O_EXCL
    with os.fdopen(os.open(partial, flags, 0o600), "r+b", buffering=0) as out:
        status = os.fstat(out.fileno())
        require(status.st_size == existing and os.path.samestat(status, private(partial)),
                "partial changed")
        while size:
            n = min(len(pair.host), size)
            pair.send(n)
            data = memoryview(pair.host)[:n]
            if existing:
                prefix = min(existing, n)
                # read() returns at most prefix bytes. Matching the full slice
                # rejects short reads and compares the buffer in one pass.
                require(out.read(prefix).startswith(data[:prefix]), "resume prefix differs")
                data = data[prefix:]
                existing -= prefix
            while data:
                written = out.write(data)
                require(written, "short write")
                data = data[written:]
            size -= n
        os.fsync(out.fileno())
        require(sha_file(partial) == digest and os.path.samestat(status, private(partial)),
                "file digest mismatch")
        os.link(partial, dest, follow_symlinks=False)
        partial.unlink()


def distribute(pair, root, group, files):
    require(group in ("model", "tables-r1") and 0 < len(files) <= 48, "wrong group")
    require(len({item["name"] for item in files}) == len(files), "duplicate names")
    for item in files:
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", item["name"])
                and re.fullmatch("[a-f0-9]{64}", item["sha256"])
                and 0 < item["bytes"] < 60 << 30, "invalid receipt")
    require(sum(item["bytes"] for item in files) < 200 << 30, "oversized group")
    device = private(root, directory=True).st_dev
    directory = root / group
    # Only the receiver takes the HTTP/SSH staging lock. The source publishes
    # verified immutable files under the same lock as its active downloader.
    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        if pair.rank:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            directory.mkdir(mode=0o700, exist_ok=True)
        require(private(directory, directory=True).st_dev == device, "wrong data volume")
        batch = select(pair, directory, files)
        size = sum(f["bytes"] for f in batch)
        require(not pair.rank or shutil.disk_usage(root).free > size + (8 << 30), "insufficient disk")
        start = time.monotonic_ns()
        proof = hashlib.sha256()
        for item in batch:
            path = directory / item["name"]
            if pair.rank:
                receive_file(pair, path, item["bytes"], item["sha256"])
            else:
                send_file(pair, path, item["bytes"])
            proof.update(bytes.fromhex(item["sha256"]))
        if pair.rank:
            os.fsync(fd)
            data_fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
            try:
                os.fsync(data_fd)
            finally:
                os.close(data_fd)
        # Rank zero cannot report success until rank one's digest checks are complete.
        require(consensus(pair, b"\x01") == b"\x02", "missing publication acknowledgement")
        return {"copied": size, "files": len(batch), "batch": proof.hexdigest(),
                "copy_ns": time.monotonic_ns() - start}
    finally:
        os.close(fd)
