import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import unittest

import release


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.data = b"sample"
        self.name = "lib/libnccl.so.2"
        self.digest = hashlib.sha256(self.data).hexdigest()
        self.line = f"{self.digest}  {self.name}\n".encode()

    def archive(self, extra=None, sums=None, top="release", listing="SHA256SUMS"):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w:gz") as tar:
            for name in (top, top + "/" + self.name.split("/")[0]):
                e = tarfile.TarInfo(name)
                e.type = tarfile.DIRTYPE
                e.mode = 0o755
                tar.addfile(e)
            for name, raw in ((self.name, self.data), (listing, sums or self.line)):
                e = tarfile.TarInfo(top + "/" + name)
                e.size = len(raw)
                e.mode = 0o644
                tar.addfile(e, io.BytesIO(raw))
            if extra is not None:
                tar.addfile(extra)
        stream.seek(0)
        return stream

    def unpack(self, **kwargs):
        return release.unpack(self.archive(**kwargs), self.root, "collectives")

    def test_manifest_and_installed_bytes(self):
        self.assertEqual(self.unpack()["entrypoint"], self.digest)
        release.unpack(self.archive(), self.root, "collectives", verify=True)
        (self.root / self.name).write_bytes(b"tamper")
        with self.assertRaisesRegex(ValueError, "bytes changed"):
            release.unpack(self.archive(), self.root, "collectives", verify=True)

    def test_finished_assets_require_the_full_manifest(self):
        self.name = "aot/aot.json"
        self.line = f"{self.digest}  {self.name}\n".encode()
        full = self.archive(top="assets", listing="ASSETSUMS")
        self.assertEqual(release.unpack(full, self.root, "assets")["entrypoint"], self.digest)
        with tempfile.TemporaryDirectory() as stage, self.assertRaisesRegex(ValueError, "missing"):
            release.unpack(self.archive(top="assets", listing="AOTSUMS"),
                           Path(stage).resolve(), "assets")

    def test_refuse_link(self):
        link = tarfile.TarInfo("release/ref")
        link.type, link.linkname = tarfile.SYMTYPE, "lib"
        with self.assertRaisesRegex(ValueError, "member type"):
            self.unpack(extra=link)

    def test_refuse_escape(self):
        with self.assertRaisesRegex(ValueError, "unsafe archive path"):
            self.unpack(extra=tarfile.TarInfo("release/../other"))
        self.assertFalse((self.root / "other").exists())

    def test_no_duplicate_checksum(self):
        with self.assertRaisesRegex(ValueError, "checksum set"):
            self.unpack(sums=self.line + self.line)

    def test_extra_installed_file(self):
        self.unpack()
        (self.root / "orphan").touch(mode=0o600)
        with self.assertRaisesRegex(ValueError, "unexpected installed paths"):
            release.unpack(self.archive(), self.root, "collectives", verify=True)

    def test_reject_sticky_tmpfs_metadata(self):
        folder = tarfile.TarInfo("release/staging")
        folder.type = tarfile.DIRTYPE
        folder.mode = 0o1777
        with self.assertRaisesRegex(ValueError, "size or mode"):
            self.unpack(extra=folder)

    def test_refuse_unknown_directory(self):
        with self.assertRaisesRegex(ValueError, "unsafe archive path"):
            self.unpack(extra=tarfile.TarInfo("foreign/test"))
