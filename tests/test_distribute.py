import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import distribute


class Remote:
    rank = 1

    def __init__(self, stream):
        self.stream = bytearray(stream)
        self.host = bytearray(5)

    def send(self, count):
        if len(self.stream) < count:
            raise EOFError
        self.host[:count] = self.stream[:count]
        del self.stream[:count]


class TransferTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.folder = self.root / "model"
        self.folder.mkdir(mode=0o700)
        self.path = self.folder / "sample"
        self.partial = self.folder / "sample.relay-partial"
        self.data = b"abcdefghijklm"
        self.digest = hashlib.sha256(self.data).hexdigest()
        self.file = {"name": self.path.name, "bytes": len(self.data), "sha256": self.digest}

    def receive(self):
        distribute.receive_file(Remote(self.data), self.path, len(self.data), self.digest)

    def test_resume_partial_across_chunk(self):
        with self.assertRaises(EOFError):
            distribute.receive_file(Remote(self.data[:10]), self.path, len(self.data), self.digest)
        self.assertEqual(self.partial.read_bytes(), self.data[:10])
        self.assertFalse(self.path.exists())
        self.partial.write_bytes(self.data[:7])
        self.receive()
        self.assertEqual(self.path.read_bytes(), self.data)
        self.assertFalse(self.partial.exists())

    def test_resume_exact_block_tail_and_complete_file(self):
        for length in (1, 5, 6, 12, len(self.data)):
            with self.subTest(length=length):
                self.partial.touch(mode=0o600)
                self.partial.write_bytes(self.data[:length])
                self.receive()
                self.assertEqual(self.path.read_bytes(), self.data)
                self.assertFalse(self.partial.exists())
                self.path.unlink()

    def test_resume_rejects_corruption(self):
        for length in (1, 5, 6, 12, len(self.data)):
            with self.subTest(length=length):
                saved = self.data[:length - 1] + b"\x00"
                self.partial.touch(mode=0o600)
                self.partial.write_bytes(saved)
                with self.assertRaisesRegex(ValueError, "prefix"):
                    self.receive()
                self.assertEqual(self.partial.read_bytes(), saved)
                self.assertFalse(self.path.exists())

    def test_resume_rejects_short_read_before_append(self):
        self.partial.touch(mode=0o600)
        self.partial.write_bytes(self.data[:4])
        pair = Remote(self.data)
        send = pair.send

        def truncate(count):
            send(count)
            os.truncate(self.partial, 3)

        with patch.object(pair, "send", truncate), self.assertRaisesRegex(ValueError, "prefix"):
            distribute.receive_file(pair, self.path, len(self.data), self.digest)
        self.assertEqual(self.partial.read_bytes(), self.data[:3])
        self.assertFalse(self.path.exists())

    def test_rejects_digest_mismatch(self):
        with self.assertRaisesRegex(ValueError, "digest"):
            distribute.receive_file(Remote(self.data), self.path, len(self.data), "0" * 64)
        self.assertFalse(self.path.exists())

    def test_never_replace_existing(self):
        self.path.touch(mode=0o600)
        self.path.write_bytes(b"owned")
        with self.assertRaises(FileExistsError):
            self.receive()
        self.assertEqual(self.path.read_bytes(), b"owned")

    def test_model_receipt_and_acknowledgement(self):
        # Exercise both sides of the actual reserve boundary even on a tiny test volume.
        minimum = len(self.data) + (8 << 30)
        with patch.object(distribute.shutil, "disk_usage", return_value=SimpleNamespace(free=minimum + 1)), \
                patch.object(distribute, "consensus", side_effect=[b"\x01\x01", b"\x02"]) as calls:
            result = distribute.distribute(Remote(self.data), self.root, "model", [self.file])
        self.assertEqual(calls.call_args_list[0].args[1], b"\x00\x01")
        self.assertEqual(result["batch"], hashlib.sha256(bytes.fromhex(self.digest)).hexdigest())
        self.assertEqual(result["copied"], len(self.data))

    def test_insufficient_space_precedes_data_and_ack(self):
        minimum = len(self.data) + (8 << 30)
        pair = Remote(self.data)
        with patch.object(distribute.shutil, "disk_usage", return_value=SimpleNamespace(free=minimum)), \
                patch.object(distribute, "consensus", return_value=b"\x01\x01") as calls, \
                self.assertRaisesRegex(ValueError, "insufficient disk"):
            distribute.distribute(pair, self.root, "model", [self.file])
        self.assertEqual(calls.call_count, 1)
        self.assertEqual(pair.stream, self.data)
        self.assertFalse(self.partial.exists())
        self.assertFalse(self.path.exists())

    def test_link_or_wrong_path(self):
        self.partial.symlink_to(self.folder)
        with self.assertRaisesRegex(ValueError, "unsafe path"):
            self.receive()
        with self.assertRaisesRegex(ValueError, "invalid receipt"):
            distribute.distribute(Remote(self.data), self.root, "model", [dict(self.file, name="../escape")])

    def test_pending_publication_excluded(self):
        source = Remote(self.data)
        source.rank = 0
        self.path.touch(mode=0o600)
        self.path.write_bytes(self.data)
        os.link(self.path, self.folder / "sample.partial")
        with patch.object(distribute, "consensus", return_value=b"\x00\x01") as calls:
            self.assertEqual(distribute.select(source, self.folder, [self.file]), [])
        self.assertEqual(calls.call_args.args[1], b"\x00\x00")
