import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import check_rank as c


class RankTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.lock = Path(c.__file__).with_name("weights.lock.json").read_bytes()
        self.assets = self.root / "assets"
        self.assets.mkdir()
        self.pins = {f["name"]: f["sha256"] for f in json.loads(self.lock)["model"]["files"]}
        self.context = 32

    def write_assets(self):
        cfg = self.pins["config.json"]
        tok = self.pins["tokenizer.json"]
        blob = (struct.pack("<8s6I", b"DSENGR01", 129280, 99092, 2, 4, 8, 2)
                + bytes.fromhex(tok + cfg)).ljust(517680, b"\0")
        (self.assets / "engram-token-map.bin").write_bytes(blob)
        (self.assets / "engram-token-map.bin.json").write_text(json.dumps({
            "config_sha256": cfg, "tokenizer_sha256": tok, "pad": 2,
            "packed_sha256": hashlib.sha256(blob).hexdigest()}))
        rows = self.context + 2048
        (self.assets / "rope.bin").write_bytes(
            struct.pack("<8sII", b"DSV41RP1", rows, 64) + bytes(2 * rows * 64 * 4))
        for name in ["sigs.json", "needs-r0.json", "needs-r1.json"]:
            (self.assets / name).write_text('{"kernels":[{}]}')
        aot = self.assets / "aot"
        (aot / "cubins").mkdir(parents=True)
        (aot / "aot.json").write_text('{"kernels":[{"hash":"TRITON1234"}]}')
        (aot / "cubins/TRITON1234.cubin").write_bytes(b"\x7fELFtest")

    def write_tables(self, rank):
        folder = self.root / str(rank)
        folder.mkdir()
        entries = []
        for layer in (1, 14):
            start, end = (0, 2) if rank == 0 else (2, 5)
            name = f"engram-l{layer}-r{rank}of2.bin"
            data = struct.pack("<8s5Q", b"DSV1EN41", layer, start, end, 5, 264)
            data = data.ljust(4096, b"\0") + bytes([layer]) * ((end-start)*264)
            (folder / name).write_bytes(data)
            entries.append({"layer": layer, "file": name, "lo": start, "hi": end,
                            "total": 5, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        (folder / "engram-manifest.json").write_text(json.dumps({
            "version": 1, "format": "dsv41-engram-manifest", "row_bytes": 264,
            "values": 256, "tables": entries}))
        return folder

    def test_1214_span_arithmetic(self):
        # Release rows sum to the payload bytes of the two Engram tables.
        self.assertEqual(sum(t for _, t in c.SPANS.values()) * c.ROWSIZE, 202758032400)
        for split, total in c.SPANS.values():
            self.assertNotEqual(2 * split, total)

    @patch.dict(c.SPANS, {1: (2, 5), 14: (2, 5)})
    def test_both_ranks_and_corruption(self):
        self.write_assets()
        results = []
        for rank in (0, 1):
            tables = self.write_tables(rank)
            with self.assertRaises(ValueError):
                c.tables(tables, 1-rank)
            results.append({"rank": rank, "tables": c.tables(tables, rank),
                            "assets": c.assets(self.assets, self.context, self.lock)})
        self.assertEqual(c.pair(*results)["tables"], 4)
        with self.assertRaises(ValueError):
            c.pair(results[0], results[0])
        (self.assets / "aot/cubins/TRITON1234.cubin").write_bytes(b"\x7fELFother")
        results[1]["assets"] = c.assets(self.assets, self.context, self.lock)
        with self.assertRaisesRegex(ValueError, "different assets"):
            c.pair(*results)
        shard = self.root / "1/engram-l14-r1of2.bin"
        shard.write_bytes(shard.read_bytes()[:-1] + b"\xff")
        with self.assertRaisesRegex(ValueError, "digest"):
            c.tables(shard.parent, 1)

    def test_missing_or_wrong_context(self):
        self.write_assets()
        with self.assertRaises(ValueError):
            c.assets(self.assets, 64, self.lock)
        (self.assets / "engram-token-map.bin").unlink()
        with self.assertRaises(FileNotFoundError):
            c.assets(self.assets, self.context, self.lock)

    def test_bad_kernel_paths_and_links(self):
        self.write_assets()
        aot = self.assets / "aot/aot.json"
        aot.write_text('{"kernels":[{"hash":"../escape"}]}')
        with self.assertRaisesRegex(ValueError, "kernel id"):
            c.assets(self.assets, self.context, self.lock)
        aot.unlink()
        aot.symlink_to(self.assets / "sigs.json")
        with self.assertRaisesRegex(ValueError, "unsafe"):
            c.assets(self.assets, self.context, self.lock)


if __name__ == "__main__":
    unittest.main()
