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

    def test_client_programs_compile_on_a_clean_rank(self):
        from pathlib import Path
        import runpy
        from unittest.mock import patch

        for filename, argv in (("bench.py", ["warm", "leader"]),
                               ("exercise.py", ["leader", "ready", "tool"])):
            path = Path(__file__).with_name(filename)

            class Started(Exception):
                pass

            with patch.object(sys, "argv", [str(path), *argv]), patch.object(sys, "path", sys.path[:]), \
                    patch("os.execvp", side_effect=Started) as execute:
                with self.assertRaises(Started):
                    runpy.run_path(str(path), run_name="__main__")
            binary, command = execute.call_args.args
            self.assertEqual((binary, command[-2]), ("ssh", "leader"))
            remote = shlex.split(command[-1])
            self.assertEqual(remote[:4], ["/usr/bin/python3", "-I", "-B", "-c"])
            self.assertEqual(remote[5:], argv)
            # Execute up to argument parsing without contacting a model or an SSH daemon.
            reply = subprocess.check_output([sys.executable, *remote[1:5], "--help"], text=True)
            self.assertIn("usage:", reply)
