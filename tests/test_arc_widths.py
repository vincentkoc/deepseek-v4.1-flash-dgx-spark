from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import arc_widths as widths


class TestArcWidths(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.family = self.root / widths.FAMILY
        self.family.mkdir(parents=True)
        rules = {}
        for name, (_, _, edits) in widths.RULES.items():
            before = "".join(old + "\n" for old, _ in edits).encode()
            after = "".join(new + "\n" for _, new in edits).encode()
            (self.family / name).write_bytes(before)
            rules[name] = sha256(before).hexdigest(), sha256(after).hexdigest(), edits.copy()
        self.enterContext(patch.object(widths, "RULES", rules))

    def test_build_variants(self):
        for experts, fixed, files in ((256, False, ["config.zig"]),
                                      (384, True, ["block.zig", "gm2pf.zig"]),
                                      (256, True, ["config.zig", "block.zig", "gm2pf.zig"])):
            with self.subTest(experts=experts, fixed=fixed):
                diff = widths.make_patch(self.root, experts, fixed)
                self.assertEqual([s for s in diff.splitlines() if s.startswith("+++ ")],
                                 [f"+++ b/{widths.FAMILY}/{f}" for f in files])
                self.assertEqual(diff, widths.make_patch(self.root, experts, fixed))

    def test_untouched_file_drift(self):
        (self.family / "gm2pf.zig").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "pinned"):
            widths.make_patch(self.root, 256, False)

    def test_wrong_output(self):
        widths.RULES["block.zig"][2].clear()
        with self.assertRaisesRegex(ValueError, "unexpected result"):
            widths.make_patch(self.root, 384, True)

    def test_linked_file(self):
        path = self.family / "block.zig"
        path.rename(self.root / "original")
        path.symlink_to(self.root / "original")
        with self.assertRaisesRegex(ValueError, "without links"):
            widths.make_patch(self.root, 384, True)
