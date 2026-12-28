"""Provision one pair-specific TensorFold rank key over two verified SSH connections."""
import argparse
import base64
from contextlib import ExitStack, contextmanager
import inspect
import os
from pathlib import Path
import re
import resource
import secrets
import signal
import stat
import subprocess
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from transport import ssh_command


@contextmanager
def interruptions():
    signals = (signal.SIGHUP, signal.SIGINT, signal.SIGTERM)

    def stop(signum, frame):
        for sig in signals:
            signal.signal(sig, signal.SIG_IGN)
        raise InterruptedError("rank provisioning stopped")

    previous = {sig: signal.signal(sig, stop) for sig in signals}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def provision(root, source, reply):
    """Never replace a key. If either side is unready, EOF abandons this creation."""
    runtime = root / "runtime"
    for folder in (root, runtime):
        status = folder.lstat()
        if (folder.resolve() != folder or not stat.S_ISDIR(status.st_mode) or
                status.st_uid != os.getuid() or status.st_mode & 0o077):
            raise ValueError("private runtime required")
    payload = source.read(45)
    if len(payload) != 45 or payload[-1:] != b"\n" or len(base64.b64decode(payload[:-1], validate=True)) != 32:
        raise ValueError("invalid frame")
    path = runtime / "rank-secret"
    parent = os.open(runtime, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        if os.path.lexists(path):
            raise FileExistsError("rank key exists")
        # Only give the inode a name on commit. Even a lost SSH route or SIGKILL
        # before confirmation cannot leave an uncommitted key in the runtime.
        fd = os.open(".", os.O_TMPFILE | os.O_RDWR, 0o600, dir_fd=parent)
        with os.fdopen(fd, "r+b", buffering=0) as out:
            if out.write(payload) != len(payload):
                raise OSError("short write")
            os.fsync(fd)
            check = os.fstat(fd)
            if (stat.S_IMODE(check.st_mode) != 0o600 or check.st_nlink or
                    os.pread(fd, 46, 0) != payload):
                raise ValueError("key readback")
            reply.write(b"R")
            reply.flush()
            if source.read(1) != b"C" or source.read(1):
                raise InterruptedError("no pair confirmation")
            os.link(f"/proc/self/fd/{fd}", path.name, dst_dir_fd=parent, follow_symlinks=True)
            os.fsync(parent)
            if not os.path.samestat(check, path.lstat()) or os.fstat(fd).st_nlink != 1:
                raise ValueError("unknown pair commit state")
    finally:
        os.close(parent)
    reply.write(b"D")
    reply.flush()


def receiver():
    import pwd
    import socket

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.umask(0o077)
    if os.getuid() != 1000 or socket.gethostname() != sys.argv[1]:
        raise ValueError("wrong target")
    root = Path(pwd.getpwuid(1000).pw_dir) / "models/deepseek-1214"
    if root.stat().st_dev != Path("/").stat().st_dev:
        raise ValueError("unexpected volume")
    with interruptions():
        provision(root, sys.stdin.buffer, sys.stdout.buffer)


@contextmanager
def route(alias, code):
    cmd = ssh_command(alias, "/usr/bin/timeout", "--kill-after=10s", "120s",
                      "/usr/bin/python3", "-I", "-B", "-c", code, alias)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          start_new_session=True) as proc:
        try:
            yield proc
        finally:
            try:
                if not proc.stdin.closed:
                    proc.stdin.close()
            finally:
                proc.wait()


def create(leader, follower):
    if leader == follower or not all(re.fullmatch(r"[a-z][a-z0-9-]{0,62}", x) for x in (leader, follower)):
        raise ValueError("invalid aliases")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    code = "\n".join(("import base64, os, resource, signal, stat, sys", "from pathlib import Path",
                      "from contextlib import contextmanager", inspect.getsource(interruptions),
                      inspect.getsource(provision), inspect.getsource(receiver), "receiver()"))
    with interruptions(), ExitStack() as stack:
        children = []
        key = base64.b64encode(secrets.token_bytes(32)) + b"\n"
        for alias in (leader, follower):
            child = stack.enter_context(route(alias, code))
            children.append(child)
            child.stdin.write(key)
            child.stdin.flush()
            if child.stdout.read(1) != b"R":
                raise RuntimeError("pair preparation stopped")
        del key
        for child in children:
            child.stdin.write(b"C")
            child.stdin.close()
        for child in children:
            if child.stdout.read(2) != b"D" or child.wait() != 0:
                raise RuntimeError("unknown pair commit state")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("leader")
    parser.add_argument("follower")
    args = parser.parse_args()
    try:
        create(args.leader, args.follower)
    except (OSError, ValueError, RuntimeError, KeyboardInterrupt):
        sys.exit("Rank key provisioning incomplete. Inspect both file identities before proceeding.")
    print("Pair key installed and checked on both ranks.")
