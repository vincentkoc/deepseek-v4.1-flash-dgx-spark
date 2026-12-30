import hashlib
import json
from types import SimpleNamespace
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import plus


class ProjectionCopy(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.mia, self.stock, self.output = (root / name for name in ("mia", "stock", "result"))
        self.mia.mkdir(mode=0o700)
        self.stock.mkdir(mode=0o700)
        self.source = {}
        expected = {}
        fields = {k: (dtype, [1, 2]) for k, (dtype, _) in plus.FIELDS.items()}
        for layer in (1, 14):
            raw, entries = b"", {}
            file = f"layer{layer}.safetensors"
            for i, (slot, (dtype, shape)) in enumerate(fields.items()):
                key = f"layers.{layer}.engram.{slot}"
                part = bytes([layer, 0, i, 255])
                expected[key] = file
                entries[key] = dict(dtype=dtype, shape=shape, data_offsets=[len(raw), len(raw) + 4])
                self.source[key] = part
                raw += part
            header = json.dumps(entries).encode()
            self.write(self.mia / file, len(header).to_bytes(8, "little") + header + raw)
        self.write(self.mia / plus.INDEX, json.dumps({"weight_map": expected}).encode())
        name = "main.safetensors"
        self.write(self.stock / name, b"stock")
        for file in plus.SUPPORT:
            self.write(self.stock / file, file.encode())
        index = self.stock / plus.INDEX
        self.write(index, json.dumps({"metadata": {"total_size": 5}, "weight_map": {"kept": name}}).encode())
        checks = "".join(f"{plus.digest(p)}  {p.name}\n" for p in sorted(self.stock.iterdir()))
        lock = {"model": {"revision": "sample", "files": [
            {"name": p.name, "bytes": p.stat().st_size, "sha256": plus.digest(p)}
            for p in self.mia.iterdir()]}}
        self.enterContext(patch.object(plus, "manifest", return_value=lock))
        self.enterContext(patch.multiple(plus, FIELDS=fields, PLUS_INDEX_BYTES=index.stat().st_size,
                                         PLUS_INDEX=plus.digest(index), PLUS=hashlib.sha256(checks.encode()).hexdigest()))
        self.enterContext(patch.object(plus.shutil, "disk_usage", return_value=SimpleNamespace(free=2**32)))

    @staticmethod
    def write(path, data):
        path.write_bytes(data)
        path.chmod(0o600)

    def run_copy(self):
        return plus.prepare(self.mia, self.stock, self.output)

    def test_exact_shard_and_untouched_sources(self):
        roots = (self.mia, self.stock)
        before = {p: plus.digest(p) for root in roots for p in root.iterdir()}
        receipt = self.run_copy()
        dest = self.output / "model"
        self.assertEqual(receipt["projection_bytes"], 24)
        self.assertEqual({p: plus.digest(p) for root in roots for p in root.iterdir()}, before)
        self.assertFalse((dest / "main.safetensors").samefile(self.stock / "main.safetensors"))
        index = json.loads((dest / plus.INDEX).read_bytes())
        self.assertEqual(index["metadata"]["total_size"], 29)
        self.assertEqual(index["weight_map"].pop("kept"), "main.safetensors")
        self.assertEqual(index["weight_map"], dict.fromkeys(self.source, plus.EXTRA))
        raw = (dest / plus.EXTRA).read_bytes()
        start = 8 + int.from_bytes(raw[:8], "little")
        self.assertEqual(start % 8, 0)
        header = json.loads(raw[8:start])
        self.assertEqual(set(header), set(self.source))
        for key, spec in header.items():
            self.assertEqual(spec["shape"], [1, 2])
            self.assertEqual(spec["dtype"], "F16" if key.endswith(".weight") else "BF16")
            a, b = spec["data_offsets"]
            self.assertEqual(raw[start+a:start+b], self.source[key])
        with self.assertRaisesRegex(ValueError, "exists"):
            self.run_copy()

    def test_rejects_altered_inputs(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            plus.prepare(self.mia, self.stock, self.stock / "out")
        self.write(self.mia / "layer1.safetensors", b"short")
        with self.assertRaisesRegex(ValueError, "length"):
            self.run_copy()
        self.assertFalse(self.output.exists())

    def test_bad_copy_is_never_published(self):
        self.write(self.stock / "main.safetensors", b"wrong")
        with self.assertRaisesRegex(ValueError, "copy mismatch"):
            self.run_copy()
        self.assertEqual(list(self.output.iterdir()), [])

    def test_concurrent_readback_failure_discards_staged_files(self):
        # Force the first two checks to overlap. A worker error must reach
        # the caller only after the pool releases the staging directory.
        readers = threading.Barrier(2, timeout=5)
        digest = plus.digest

        def readback(path):
            if path.name in ("LICENSE", "chat_template.jinja"):
                readers.wait()
                if path.name == "LICENSE":
                    raise OSError("readback failed")
            return digest(path)

        with patch.object(plus, "digest", readback), self.assertRaisesRegex(OSError, "readback failed"):
            self.run_copy()
        self.assertEqual(list(self.output.iterdir()), [])

    def test_refuses_malformed_layout_or_link(self):
        with patch.object(plus, "FIELDS", dict(plus.FIELDS, q_weight=("F16", [1, 2]))):
            with self.assertRaisesRegex(ValueError, "unexpected tensor"):
                self.run_copy()
        path = self.stock / "main.safetensors"
        path.unlink()
        path.symlink_to("LICENSE")
        with self.assertRaisesRegex(ValueError, "unsafe file"):
            self.run_copy()
        self.assertFalse(self.output.exists())
