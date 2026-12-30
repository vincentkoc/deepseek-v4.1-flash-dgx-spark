from contextlib import redirect_stderr
import hashlib
import io
from itertools import combinations, permutations
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
import unittest
from unittest.mock import patch

import reap


def pack(entries):
    header = {}
    body = bytearray()
    for key, dtype, shape, data in entries:
        offset = len(body)
        body.extend(data)
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[offset, len(body)])
    raw = json.dumps(header).encode() + b"   "
    return len(raw).to_bytes(8, "little") + raw + body


def model(ids, *, target=False, stale=False, reshape=False):
    root = "layers.0.ffn."
    bias = b"".join(n.to_bytes(2, "little") for n in ids)
    vision = b"".join(n.to_bytes(4, "little") for n in ids)
    count = len(ids)
    entries = [(root + "gate.weight", "F16", [count, 5120], bytes(10240 * count)),
               (root + "gate.bias", "F16", [count], bias),
               (root + "gate.bias_vl", "F32", [count], bytes(4 * count) if stale else vision),
               ("shared", "F16", [1, 1] if reshape else [1], b"xy")]
    entries.extend((root + f"experts.{i}.w3.mul1", "F16", [1], n.to_bytes(2, "little"))
                   for i, n in enumerate(ids))
    return pack(reversed(entries) if target else entries)


def reader(raw):
    return lambda name, a, b: raw[a:b]


def assemble(layer, src, dest, length):
    with TemporaryFile() as f:
        f.write(src)
        f.flush()
        spans = list(reap.projection(layer, "shard", reader(src), reader(dest), length))
        return b"".join(reap.parts(spans, f))


class TestRebuild(unittest.TestCase):
    def test_renumbered_experts_reordered_tensors_and_header_padding(self):
        src = model(range(384))
        dest = model(range(1, 257), target=True)
        with patch.object(reap, "BUFFER", 1):
            rebuilt = assemble(0, src, dest, len(dest))
        self.assertEqual(rebuilt, dest)

    def test_wrong_bias_row_order_or_shape(self):
        src = model(range(384))
        for dest in (model(range(256), stale=True), model(range(256), reshape=True),
                     model(range(255, -1, -1))):
            with self.assertRaises(ValueError):
                assemble(0, src, dest, len(dest))

    def test_draft_and_truncation(self):
        raw = pack([("mtp.0.ffn.experts.0.w2.suh", "F16", [1], b"xy")])
        self.assertEqual(assemble(40, raw, raw, len(raw)), raw)
        for src, dest, size in ((raw[:-1], raw, len(raw)), (raw, raw[:8], len(raw)), (raw, raw, len(raw) + 1)):
            with self.assertRaises(ValueError):
                assemble(40, src, dest, size)

    def test_forward_path_maximizes_bytes_with_reordered_tensors(self):
        tensors = [slice(0, 1), slice(1, 4), slice(4, 12), slice(12, 13), slice(13, 16)]
        for order in permutations(tensors):
            items = [b"header", *order, b"router"]
            selected = [items[i] for i in sorted(reap.forward_spans(items))]
            self.assertEqual(selected, sorted(selected, key=lambda s: s.start))
            # A tiny exhaustive reference also covers ties and skipping a
            # group of small tensors in favor of one large tensor.
            best = max(sum(s.stop - s.start for s in subset)
                       for size in range(len(order) + 1) for subset in combinations(order, size)
                       if all(a.stop <= b.start for a, b in zip(subset, subset[1:])))
            self.assertEqual(sum(s.stop - s.start for s in selected), best)

    def test_compare_covers_gaps_once_and_reuses_forward_reads(self):
        parent = b"0123456789abcd"
        items = [b"H", slice(6, 7), slice(1, 6), b"G", slice(8, 12)]
        target = b"H612345G89ab"
        spec = {"bytes": len(parent), "sha256": hashlib.sha256(parent).hexdigest()}
        with TemporaryFile() as src, patch.object(reap, "BUFFER", 2):
            src.write(parent)
            src.flush()
            with patch.object(reap.os, "pread", wraps=os.pread) as read:
                actual = reap.compare_shard(items, src, io.BytesIO(target), spec)
            self.assertEqual(actual, hashlib.sha256(target).hexdigest())
            self.assertEqual(sum(call.args[1] for call in read.call_args_list), len(parent) + 1)
            for i in (0, 3, 6, 7, 13):
                src.seek(0)
                src.write(parent[:i] + b"x" + parent[i + 1:])
                src.flush()
                with self.assertRaisesRegex(ValueError, "wrong Mia"):
                    reap.compare_shard(items, src, io.BytesIO(target), spec)
            src.seek(0)
            src.write(parent)
            src.flush()
            for wrong in (target[:-1], target + b"x", target.replace(b"6", b"x")):
                with self.assertRaises(ValueError):
                    reap.compare_shard(items, src, io.BytesIO(wrong), spec)

    def test_compare_local_shards(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        mia, reference = root / "mia", root / "reap"
        name = "model-00001-of-00041.safetensors"
        parent = model(range(384))
        target = model(range(128, 384), target=True)
        for folder, data in ((mia, parent), (reference, target)):
            folder.mkdir(mode=0o700)
            (folder / name).write_bytes(data)
            (folder / name).chmod(0o600)
        spec = dict(name=name, bytes=len(parent), sha256=hashlib.sha256(parent).hexdigest())
        lock = {"model": {"files": [spec, {"name": "config.json"}]}}
        pin = reap.inventory_hash([(name, len(target), hashlib.sha256(target).hexdigest())])
        self.enterContext(patch.object(reap, "manifest", return_value=lock))
        self.enterContext(patch.object(reap, "catalog", side_effect=AssertionError("network")))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(patch.object(reap, "SHARDS", pin))
        before = [reap.identity(p / name) for p in (mia, reference)]
        self.assertEqual(reap.compare(mia, reference), {"matched_shards": 1})
        self.assertEqual(before, [reap.identity(p / name) for p in (mia, reference)])
        self.assertEqual(sorted(root.rglob("*")), sorted([mia, reference, mia / name, reference / name]))
        # A valid subset may still differ from the published selection.
        (reference / name).write_bytes(model(range(256), target=True))
        with self.assertRaisesRegex(ValueError, "release mismatch"):
            reap.compare(mia, reference)
        (reference / name).write_bytes(target.replace(b"xy", b"ab", 1))
        with self.assertRaisesRegex(ValueError, "projected bytes"):
            reap.compare(mia, reference)
        (reference / name).write_bytes(target)
        (mia / name).write_bytes(parent[:-1] + b"x")
        with self.assertRaisesRegex(ValueError, "wrong Mia"):
            reap.compare(mia, reference)

    def test_only_publish_a_complete_copy(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        src = root / "mia"
        src.mkdir(mode=0o700)
        name = "model-00001-of-00041.safetensors"
        parent = model(range(384))
        target = model(range(128, 384), target=True)
        support = {k: k.encode() for k in (*reap.SHARED, "config.json", reap.INDEX)}
        files = {**{k: support[k] for k in reap.SHARED}, name: parent}
        for k, data in files.items():
            (src / k).write_bytes(data)
            (src / k).chmod(0o600)
        lock = {"model": {"files": [{"name": k, "bytes": len(v)} for k, v in files.items()]}}
        checksum = hashlib.sha256(target).hexdigest()
        listing = {name: {"size": len(target), "lfs": {"sha256": checksum}}}
        ranges = []

        def fetch(key, start=0, stop=None):
            if key == name:
                ranges.append((start, stop))
                return target[start:stop]
            return support[key]

        self.enterContext(patch.object(reap, "manifest", return_value=lock))
        self.enterContext(patch.object(reap, "catalog", return_value=(listing, fetch)))
        self.enterContext(patch.object(reap.shutil, "disk_usage")).return_value.free = 200 << 30
        self.enterContext(patch.object(reap, "SHARDS", reap.inventory_hash([(name, len(target), checksum)])))
        meta = [(k, len(v), hashlib.sha256(v).hexdigest()) for k, v in support.items()]
        self.enterContext(patch.object(reap, "METADATA", reap.inventory_hash(meta)))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.addCleanup(os.umask, os.umask(0o077))
        out = root / "rebuilt"
        self.assertTrue(reap.rebuild(src, out)["verified"])
        self.assertEqual((out / "model" / name).read_bytes(), target)
        # All three gate tensors touch in this fixture, in reverse fingerprint order.
        self.assertEqual(len(ranges), 3)
        self.assertEqual(ranges[-1], (len(target) - 256 * (10240 + 2 + 4), len(target)))
        self.assertLess(sum(b - a for a, b in ranges), len(target))
        self.assertEqual((src / name).read_bytes(), parent)
        with self.assertRaisesRegex(ValueError, "new output"):
            reap.rebuild(src, out)
        (src / name).write_bytes(parent[:-2] + b"xx")
        with self.assertRaisesRegex(ValueError, "shard mismatch"):
            reap.rebuild(src, root / "bad")
        self.assertFalse((root / "bad" / "model").exists())
