"""Coordinate NCCL jobs and readiness checks via independent SSH routes."""
import contextlib
import hashlib
import json
import os
import re
import signal
import subprocess

from transport import ssh_command


@contextlib.contextmanager
def rank_process(alias, code, seconds, *, stderr=subprocess.DEVNULL):
    command = ssh_command(alias, "/usr/bin/timeout", "--kill-after=12s", f"{seconds}s",
                          "/usr/bin/python3", "-I", "-B", "-c", code, alias)
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=stderr, start_new_session=True) as proc:
        try:
            yield proc
        finally:
            if proc.poll() is None:
                # Close just this route. The independent remote bound also covers lost SSH.
                proc.terminate()
                try:
                    proc.wait(5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def receive(stream, rank, prefix=None):
    status = prefix if prefix is not None else stream.read(1)
    if status not in (b"R", b"E"):
        raise RuntimeError(f"rank {rank} protocol stopped")
    data = stream.readline(4096)
    if not data.endswith(b"\n"):
        raise RuntimeError("truncated status")
    value = json.loads(data)
    if type(value) is not dict or type(value.get("rank")) is not int or value["rank"] != rank:
        raise RuntimeError("wrong rank")
    if status == b"E":
        fields = {"stage", "rank", "error", "function", "code"}
        safe = {k: v for k, v in value.items() if k in fields and
                (type(v) is int or (isinstance(v, str) and re.fullmatch("[A-Za-z0-9_-]{1,40}", v)))}
        proof = value.get("proof")
        if isinstance(proof, dict):
            safe["proof"] = {k: proof.get(k) is True for k in ("network", "adapter", "fallback")}
        raise RuntimeError("rank failed", safe)
    fields = {"rank", "transport", "bytes", "nanoseconds", "counter_words", "listeners"}
    batch = {"files", "copied", "copy_ns", "batch"}
    if set(value) != fields:
        if (set(value) != fields | batch or not isinstance(value["batch"], str) or
                not re.fullmatch(r"[0-9a-f]{64}", value["batch"]) or
                any(type(value[k]) is not int for k in ("files", "copied", "copy_ns")) or
                not (0 <= value["files"] <= 48 and 0 <= value["copied"] < 200 << 30) or
                bool(value["files"]) != bool(value["copied"]) or value["copy_ns"] <= 0):
            raise RuntimeError("malformed batch")
    if (value["transport"] != "IB" or type(value["bytes"]) is not int or value["bytes"] != 1 << 30 or
            any(type(value[k]) is not int or value[k] <= 0 for k in ("nanoseconds", "counter_words"))
            or type(value["listeners"]) is not int or value["listeners"] < 0):
        raise RuntimeError("missing transfer proof")
    return value


@contextlib.contextmanager
def time_limit(seconds):
    def interrupt(signum, frame):
        signal.alarm(0)
        for sig in signals:
            signal.signal(sig, signal.SIG_IGN)
        if signum == signal.SIGALRM:
            raise TimeoutError("pair operation timed out")
        raise InterruptedError("pair interrupted")

    signals = (signal.SIGHUP, signal.SIGINT, signal.SIGTERM, signal.SIGALRM)
    previous = {s: signal.signal(s, interrupt) for s in signals}
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        for sig, old in previous.items():
            signal.signal(sig, old)


def run_pair(leader, follower, path, digest, seconds=150):
    if leader == follower or not all(re.fullmatch("[a-z][a-z0-9-]{0,62}", h) for h in (leader, follower)):
        raise ValueError("invalid aliases")
    if path.resolve() != path.absolute() or not path.is_file() or path.stat().st_uid != os.getuid():
        raise ValueError("untrusted worker")
    code = path.read_bytes()
    if hashlib.sha256(code).hexdigest() != digest:
        raise ValueError("wrong worker digest")
    if not 30 <= seconds <= 7200:
        raise ValueError("invalid timeout")

    with time_limit(seconds + 180):
        # Forward only a fixed-size fresh communicator ID, never log it or pass it in argv.
        with rank_process(leader, code.decode(), seconds) as first:
            first.stdin.close()
            initial = first.stdout.read(1)
            if initial != b"I":
                receive(first.stdout, 0, initial)
                raise RuntimeError("missing communicator")
            identity = first.stdout.read(128)
            if len(identity) != 128:
                raise RuntimeError("truncated communicator")
            with rank_process(follower, code.decode(), seconds) as second:
                second.stdin.write(identity)
                second.stdin.close()
                del identity
                results = []
                failures = []
                for index, child in enumerate((first, second)):
                    try:
                        results.append(receive(child.stdout, index))
                    except (RuntimeError, KeyError, TypeError, ValueError) as exc:
                        failures.append(exc.args if type(exc) is RuntimeError else ("invalid reply", index))
                for child in (first, second):
                    if child.wait(30) != 0 or child.stdout.read(1):
                        failures.append(("route failed", child.returncode))
                if failures:
                    raise RuntimeError("incomplete pair", failures)
                # Both directions must have completed the same publication handshake.
                keys = ("files", "copied", "batch")
                if any(results[0].get(k) != results[1].get(k) for k in keys):
                    raise RuntimeError("different transfer batches")
                return results
