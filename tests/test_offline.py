from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import offline
from release import KINDS


class OfflineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.flags = {"TF_TP_WORLD": "2"}
        self.pin = hashlib.sha256(json.dumps(self.flags, separators=(",", ":")).encode()).hexdigest()
        self.opts = SimpleNamespace(kind="collectives", out=self.root, flags=None, source=self.root / "input",
                                    sha256="0" * 64, aot=None, model=None)
        self.opts.source.write_bytes(b"input")
        self.opts.source.chmod(0o600)

    def test_build_policy(self):
        with patch.object(offline, "PROFILE", self.pin):
            for kind in KINDS:
                use_flags = kind in ("assets", "aot")
                args = offline.command(kind, self.flags if use_flags else None)
                for flag, value in (("--network", "none"), ("--user", "1000:1000"), ("--cap-drop", "ALL"),
                                    ("--runtime", "runc"), ("--pull", "never")):
                    self.assertEqual(args[args.index(flag) + 1], value)
                self.assertIn("--read-only", args)
                self.assertIn("--rm", args)
                self.assertFalse(set(args) & {"--volume", "--mount", "--privileged", "--gpus", "-v"})
                self.assertEqual("TF_TP_WORLD=2" in args, use_flags)
                subprocess.run(["/bin/bash", "-n", "-c", args[-1]], check=True)
        with self.assertRaisesRegex(ValueError, "profile"):
            offline.command("aot", {"UNEXPECTED": "1"})

    def test_no_publication_on_failed_build(self):
        with patch.object(offline, "inputs", return_value=io.BytesIO()), \
                patch.object(offline.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "docker")):
            with self.assertRaises(subprocess.CalledProcessError):
                offline.build(self.opts)
        self.assertEqual(list(self.root.iterdir()), [self.opts.source])

    @staticmethod
    @contextmanager
    def checked_file(path, digest, size):
        data = path.read_bytes()
        if size != len(data) or digest != hashlib.sha256(data).hexdigest():
            raise ValueError("fixture mismatch")
        with path.open("rb") as src:
            yield src

    def test_asset_tar_uses_locked_model_metadata(self):
        self.opts.kind = "assets"
        self.opts.model = self.root
        self.opts.sha256 = hashlib.sha256(b"input").hexdigest()
        self.opts.aot = (str(self.opts.source), self.opts.sha256)
        items = []
        for name in ("tokenizer.json", "config.json"):
            (self.root / name).write_bytes(b"{}")
            items.append({"name": name, "bytes": 2, "sha256": hashlib.sha256(b"{}").hexdigest()})
        with patch.object(offline, "snapshot", self.checked_file), \
                patch.object(offline, "manifest", return_value={"model": {"files": items}}):
            with offline.inputs(self.opts) as data, tarfile.open(fileobj=data) as archive:
                self.assertEqual(archive.getnames(), ["engine.tar.gz", "aot.tar.gz", "config.json", "tokenizer.json"])
                self.assertEqual(archive.extractfile("config.json").read(), b"{}")
            (self.root / "config.json").write_bytes(b"[]")
            with self.assertRaises(ValueError), offline.inputs(self.opts):
                self.fail("wrong config accepted")

    @unittest.skipUnless(hasattr(os, "memfd_create"), "Linux sealed inputs")
    def test_bad_input_stops_before_docker(self):
        with patch.object(offline.subprocess, "run") as docker:
            with self.assertRaisesRegex(ValueError, "digest"):
                offline.build(self.opts)
            docker.assert_not_called()
