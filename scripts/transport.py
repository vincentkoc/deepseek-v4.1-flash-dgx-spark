"""Open one host-key-checked SSH channel with a binary-clean stdin/stdout pair."""
import re
import shlex


def ssh_command(host, *args):
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,62}", host):
        raise ValueError("expected an SSH alias matching the short hostname")
    if not args or not all(isinstance(s, str) and "\0" not in s for s in args):
        raise ValueError("invalid remote command")
    # OpenSSH joins remote arguments with spaces before passing them to the login
    # shell. Quote the whole argv once so Python programs survive that round trip.
    return ["ssh", "-T", "-S", "none", "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=yes", "-o", "ForwardAgent=no",
            "-o", "ClearAllForwardings=yes", "-o", "RemoteCommand=none",
            "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3", "--", host, shlex.join(args)]
