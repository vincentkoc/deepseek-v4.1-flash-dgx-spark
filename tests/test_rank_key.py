import base64
import io
import os
from pathlib import Path
import signal
import stat
import tempfile
import unittest
from unittest.mock import patch

import rank_key


class RankKeyTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.runtime = self.root / "runtime"
        self.runtime.mkdir(mode=0o700)
        self.path = self.runtime / "rank-secret"
        self.frame = base64.b64encode(os.urandom(32)) + b"\n"
        self.reply = io.BytesIO()

    def send(self, command):
        rank_key.provision(self.root, io.BytesIO(self.frame + command), self.reply)

    @unittest.skipUnless(hasattr(os, "O_TMPFILE"), "Linux inode publication")
    def test_commit_and_no_duplicate(self):
        self.send(b"C")
        self.assertEqual(self.reply.getvalue(), b"RD")
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        self.assertTrue(self.path.read_bytes() == self.frame)
        with self.assertRaises(FileExistsError):
            self.send(b"C")

    @unittest.skipUnless(hasattr(os, "O_TMPFILE"), "Linux inode publication")
    def test_unconfirmed_creation_discarded(self):
        for command in (b"", b"X", b"CX"):
            with self.assertRaises(InterruptedError):
                self.send(command)
            self.assertFalse(self.path.exists())

    def test_bad_directory_and_preexisting_link(self):
        self.runtime.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "private"):
            self.send(b"C")
        self.runtime.chmod(0o700)
        self.path.symlink_to(self.root / "absent")
        with self.assertRaises(FileExistsError):
            self.send(b"C")
        self.assertTrue(self.path.is_symlink())
        self.assertFalse((self.root / "absent").exists())

    @unittest.skipUnless(hasattr(os, "O_TMPFILE"), "Linux inode publication")
    def test_competing_file_on_commit_is_preserved(self):
        def created_on_flush():
            self.assertFalse(self.path.exists())
            self.path.touch(mode=0o600)

        with patch.object(self.reply, "flush", side_effect=created_on_flush):
            with self.assertRaises(FileExistsError):
                self.send(b"C")
        self.assertEqual(self.path.stat().st_size, 0)

    def test_signals_unwind_once_before_restoring(self):
        before = signal.getsignal(signal.SIGTERM)
        with self.assertRaises(InterruptedError):
            with rank_key.interruptions():
                try:
                    signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
                finally:
                    self.assertIs(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)
        self.assertIs(signal.getsignal(signal.SIGTERM), before)

    @unittest.skipUnless(hasattr(os, "O_TMPFILE"), "Linux inode publication")
    def test_termination_before_confirmation(self):
        def stop_on_flush():
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)

        with patch.object(self.reply, "flush", side_effect=stop_on_flush):
            with self.assertRaises(InterruptedError), rank_key.interruptions():
                self.send(b"C")
        self.assertFalse(self.path.exists())

    def test_invalid_alias_refuses_before_routing(self):
        with patch.object(rank_key, "route") as route:
            for pair in (("first", "first"), ("first", "-second")):
                with self.assertRaises(ValueError):
                    rank_key.create(*pair)
            route.assert_not_called()
