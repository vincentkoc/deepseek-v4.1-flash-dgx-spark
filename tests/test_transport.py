import shlex
import subprocess
import sys
import unittest

from transport import ssh_command


class TransportTest(unittest.TestCase):
    def test_ssh_single_command_with_stdin(self):
        script = "import sys\nprint('literal', repr(sys.argv[1:]))\nprint(sys.stdin.buffer.read().hex())"
        argv = [sys.executable, "-I", "-B", "-c", script, "a b", "x'\n\"$PATH", ""]
        command = ssh_command("leader", *argv)
        self.assertEqual(command[-3:-1], ["--", "leader"])
        self.assertEqual(shlex.split(command[-1]), argv)
        for option in ("-T", "StrictHostKeyChecking=yes", "ClearAllForwardings=yes", "ForwardAgent=no"):
            self.assertIn(option, command)
        data = bytes(range(256))
        expected = subprocess.check_output(argv, input=data)
        self.assertEqual(subprocess.check_output(["/bin/sh", "-c", command[-1]], input=data), expected)

    def test_host_and_argv_validation(self):
        for host in ("", "bad host", "-V", "account@host", "host\n", "a" * 64):
            with self.assertRaises(ValueError):
                ssh_command(host, "true")
        for args in ((), ("bad\0data",), (123,)):
            with self.assertRaises(ValueError):
                ssh_command("leader", *args)
