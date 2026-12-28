import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import unittest

import sources


class SourcesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.rev = {"repo": "example/project", "commit": "a" * 40}
        self.prefix = "project-" + self.rev["commit"] + "/"

    def snapshot(self, names, link=False):
        path = self.root / "archive.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            for name in names:
                info = tarfile.TarInfo(self.prefix + name)
                if link:
                    info.type = tarfile.SYMTYPE
                    info.linkname = "elsewhere"
                else:
                    info.size = 2
                archive.addfile(info, io.BytesIO(b"ok"))
        return path

    def test_select_one_reference_directory(self):
        path = self.snapshot(["ignored", "engine/zig/tools/zig/file", "engine/zig/tools/zig-other/file"])
        output = self.root / "jayref"
        sources.unpack(path, output, self.rev)
        files = [p for p in output.rglob("*") if p.is_file()]
        self.assertEqual(files, [output / "engine/zig/tools/zig/file"])
        self.assertEqual(files[0].read_bytes(), b"ok")

    def test_invalid_members_are_never_extracted(self):
        for i, (name, link) in enumerate((("../escape", False), (".git/config", False), ("link", True))):
            with self.assertRaises(ValueError):
                sources.unpack(self.snapshot([name], link), self.root / str(i), self.rev)
        self.assertFalse((self.root / "escape").exists())

    def test_patch_order_and_bytes_are_pinned(self):
        changes = []
        digest = hashlib.sha256()
        for name in ("0001.patch", "0003.patch"):
            path = self.root / name
            path.write_bytes(b"content")
            digest.update(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n".encode())
            changes.append(path)
        self.assertEqual(sources.stack(self.root, 2, digest.hexdigest()), changes)
        changes[0].write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "contents"):
            sources.stack(self.root, 2, digest.hexdigest())
        changes[1].unlink()
        with self.assertRaisesRegex(ValueError, "count"):
            sources.stack(self.root, 2, digest.hexdigest())

    def test_apply_to_export_under_enclosing_git_directory(self):
        dest = self.root / "tf"
        dest.mkdir()
        target = dest / "file"
        target.write_text("old\n")
        patch = self.root / "test.patch"
        patch.write_text("--- a/file\n+++ b/file\n@@ -1 +1 @@\n-old\n+new\n")
        sources.git(dest, "apply", "--whitespace=nowarn", str(patch))
        self.assertEqual(target.read_text(), "new\n")
