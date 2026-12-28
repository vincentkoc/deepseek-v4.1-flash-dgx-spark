from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pack_tables


class PackTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.exe = self.root / "pack"
        self.call = self.enterContext(patch.object(pack_tables.subprocess, "Popen"))
        self.child = self.call.return_value.__enter__.return_value
        self.child.returncode = 0
        self.child.poll.return_value = 0

    def run_pack(self, reply, verify=False):
        self.child.communicate.return_value = (None, reply)
        pack_tables.pack_one(self.exe, self.root, self.root, 1, verify)
        return self.call.call_args.args[0]

    def test_rows_include_first_and_last_on_each_layer(self):
        ok = b"PASS: 200004 rows read back through engram_rows, 0 differ\n"
        self.assertEqual(self.run_pack(ok)[1], "pack")
        check = self.run_pack(ok, verify=True)
        self.assertEqual(check[1], "verify")
        self.assertEqual(check[4:8], ["--rank", "1", "--world", "2"])
        for bad in (ok.replace(b"004", b"003"), ok.replace(b"0 differ", b"1 differ"), ok + b"failure"):
            with self.assertRaisesRegex(ValueError, "sampled"):
                self.run_pack(bad)
        self.child.returncode = 1
        with self.assertRaisesRegex(ValueError, "sampled"):
            self.run_pack(ok)

    def test_bad_directory_stops_before_reading_tables(self):
        (self.root / "unrelated").touch(mode=0o600)
        with self.assertRaisesRegex(ValueError, "unexpected table directory"):
            pack_tables.inventory(self.root, 1)
        self.call.assert_not_called()
