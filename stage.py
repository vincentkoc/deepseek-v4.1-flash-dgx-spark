#!/usr/bin/env python3
"""Fetch the public 1214 model and just the two official Engram shards."""
import argparse
import concurrent.futures
import fcntl
import hashlib
from http.client import HTTPSConnection, IncompleteRead
import json
import os
from pathlib import Path
import re
import shutil
import socket
import ssl
import stat
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, ProxyHandler, Request, build_opener

LOCK = "8fd4665dabca5275011502b24c0bfb0deda636e45e6e49e3c3574ab27a460abd"
BLOCK = 512 << 20
BUFFER = 4 << 20
GROUPS = ("model", "engram")
PRINT = threading.Lock()


def emit(**fields):
    with PRINT:
        print(json.dumps(fields, separators=(",", ":")), flush=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def manifest(data):
    require(hashlib.sha256(data).hexdigest() == LOCK, "unexpected manifest")
    return json.loads(data)


def ipv4_connect(address, timeout, source_address):
    # The pair permits public IPv4. Unroutable AAAA answers otherwise consume
    # a full connect timeout per address before each HTTPS attempt.
    host, port = address
    choices = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM)
    deadline = time.monotonic() + timeout
    for _, _, _, _, peer in choices:
        left = deadline - time.monotonic()
        if left <= 0:
            break
        try:
            return socket.create_connection(peer, min(left, 12), source_address)
        except OSError:
            continue
    raise ConnectionError("public IPv4 connection failed")


class PublicHTTPS(HTTPSConnection):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Keep the original hostname for TLS, SNI and the HTTP Host header.
        self._create_connection = ipv4_connect

    def connect(self):
        super().connect()
        self.sock.settimeout(self.timeout)


class IPv4Handler(HTTPSHandler):
    def https_open(self, req):
        return self.do_open(PublicHTTPS, req)


class PublicRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        u = urlsplit(newurl)
        require(u.scheme == "https" and u.hostname and u.port in (None, 443)
                and u.username is None and u.password is None
                and any(u.hostname == h or u.hostname.endswith("." + h)
                        for h in ("huggingface.co", "hf.co")), "unexpected CDN")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def check_dir(path):
    require(path.is_absolute() and path.resolve() == path, "unsafe directory")
    t = path.stat(follow_symlinks=False)
    require(stat.S_ISDIR(t.st_mode) and t.st_uid == os.getuid()
            and t.st_mode & 0o077 == 0, "directory must be private and owned")


def checked_file(path):
    try:
        t = path.lstat()
    except FileNotFoundError:
        return None
    require(stat.S_ISREG(t.st_mode) and t.st_uid == os.getuid()
            and t.st_nlink == 1 and t.st_mode & 0o077 == 0, "unsafe file")
    return t.st_size


def verify(path, spec, cancel):
    require(checked_file(path) == spec["bytes"], "length mismatch")
    digest = hashlib.sha256()
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
        while block := f.read(BUFFER):
            require(not cancel.is_set(), "peer job failed")
            digest.update(block)
    require(digest.hexdigest() == spec["sha256"], "digest mismatch")


def read_range(client, url, out, size, start, stop, cancel):
    headers = {"Accept-Encoding": "identity"}
    if start or stop != size:
        headers["Range"] = f"bytes={start}-{stop-1}"
    request = Request(url, headers=headers)
    with client.open(request, timeout=90) as r:
        if r.status == 206:
            require(r.headers.get("Content-Range") == f"bytes {start}-{stop-1}/{size}",
                    "wrong byte range")
        else:
            require(r.status == 200 and start == 0 and stop == size,
                    "range unsupported")
        length = r.headers.get("Content-Length")
        require(length is None or int(length) == stop-start, "unexpected length")
        require(r.headers.get("Content-Encoding", "identity") == "identity",
                "unexpected encoding")
        remaining = stop-start
        while remaining:
            require(not cancel.is_set(), "peer job failed")
            data = r.read(min(remaining, BUFFER))
            if not data:
                raise ConnectionError("short read")
            out.write(data)
            remaining -= len(data)
        require(not r.read(1), "unexpected trailing data")


def download(url, out, name, size, cancel):
    client = build_opener(ProxyHandler({}), IPv4Handler(), PublicRedirect())
    last = time.monotonic()
    retries = 0
    while out.tell() < size:
        require(not cancel.is_set(), "peer job failed")
        start = out.tell()
        stop = min(size, start+BLOCK)
        try:
            read_range(client, url, out, size, start, stop, cancel)
        except (HTTPError, URLError, IncompleteRead, ConnectionError, TimeoutError, ssl.SSLError) as e:
            code = getattr(e, "code", 0)
            if (code and code not in (408, 429, 500, 502, 503, 504)) or retries >= 5:
                raise
            retries += 1
            emit(file=name, retry=retries, offset=out.tell(), status=code)
            cancel.wait(2 ** retries)
            continue
        retries = 0
        if time.monotonic() - last >= 60:
            emit(file=name, offset=out.tell(), total=size)
            last = time.monotonic()


def stage(root, group, info, spec, offline, cancel):
    require(not cancel.is_set(), "peer job failed")
    name = spec["name"]
    dest = root / group / name
    partial = dest.with_name(name + ".partial")
    size = spec["bytes"]
    if checked_file(dest) is not None or offline:
        verify(dest, spec, cancel)
    else:
        url = f"https://huggingface.co/{info['repo']}/resolve/{info['revision']}/{name}"
        old = checked_file(partial)
        require(old is None or old <= size, "oversized partial")
        flags = os.O_WRONLY | os.O_NOFOLLOW | os.O_APPEND
        if old is None:
            flags |= os.O_CREAT | os.O_EXCL
        with os.fdopen(os.open(partial, flags, 0o600), "ab") as out:
            out.seek(0, os.SEEK_END)
            download(url, out, name, size, cancel)
            out.flush()
            os.fsync(out.fileno())
        verify(partial, spec, cancel)
        # Publish without ever replacing an existing artifact.
        os.link(partial, dest, follow_symlinks=False)
        partial.unlink()
    emit(group=group, verified=name, bytes=size)
    return size


def run(root, data, groups, offline, workers):
    doc = manifest(data)
    require(root.is_absolute() and root.resolve() == root, "unsafe root")
    if not offline:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    check_dir(root)
    fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = []
        needed = 0
        for key in groups:
            folder = root / key
            if not offline:
                folder.mkdir(mode=0o700, exist_ok=True)
            check_dir(folder)
            info = doc[key]
            for spec in info["files"]:
                name = spec["name"]
                require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]+", name), "bad name")
                if checked_file(folder / name) is None:
                    n = checked_file(folder / (name + ".partial")) or 0
                    require(n <= spec["bytes"], "oversized partial")
                    needed += spec["bytes"] - n
                jobs.append((root, key, info, spec, offline))
        if not offline:
            require(shutil.disk_usage(root).free > needed + (8 << 30), "insufficient disk")
        jobs.sort(key=lambda j: -j[3]["bytes"])
        emit(files=len(jobs), remaining=needed, workers=workers)
        then = time.monotonic()
        cancel = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(stage, *job, cancel) for job in jobs]
            total = 0
            try:
                for future in concurrent.futures.as_completed(futures):
                    total += future.result()
            finally:
                cancel.set()
                for future in futures:
                    future.cancel()
        emit(verified_files=len(jobs), verified_bytes=total, seconds=round(time.monotonic()-then, 2))
    finally:
        os.close(fd)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--group", choices=GROUPS)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    p.add_argument("--verify", action="store_true", help="no writes or network")
    p.add_argument("--stdin-lock", action="store_true")
    a = p.parse_args()
    data = sys.stdin.buffer.read(16384) if a.stdin_lock else Path(__file__).with_name("weights.lock.json").read_bytes()
    try:
        run(a.root, data, [a.group] if a.group else GROUPS, a.verify, a.workers)
    except Exception as exc:
        # Signed CDN URLs from urllib exceptions must never reach logs.
        emit(error=type(exc).__name__, status=getattr(exc, "code", 0),
             reason="stage failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
