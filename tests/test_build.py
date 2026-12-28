"""Small provenance, reproducibility and refusal fixtures without a GPU."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import bundle
import engine_config
import nccl_ports
import node
import spark


def sha(data):
    return hashlib.sha256(data).hexdigest()


class BuildTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.output = self.root / "output.gz"
        self.inputs = [("tf/code", b"sample"), ("zig.tar.xz", b"archive")]
        self.lock = self.root / "fixture.json"
        self.lock.write_text(json.dumps({
            "downloads": {"zig.tar.xz": {"sha256": sha(b"archive")}},
            "patched_tree_sha256": sha(f"{sha(b'sample')}  tf/code\n".encode()),
        }))

    def pack(self):
        items = [(k, v, sha(v)) for k, v in self.inputs]
        with patch.object(bundle, "LOCK", self.lock), patch.object(bundle, "inputs", return_value=items):
            with contextlib.redirect_stdout(io.StringIO()):
                bundle.pack(self.root, self.output)

    def test_new_build_publishes_single_link_archives_before_reuse(self):
        def fetch(inputs):
            config = inputs / "mia/scripts/config.sh"
            config.parent.mkdir(parents=True)
            config.touch()

        def compile_fixture(opts):
            blob = opts.kind.encode()
            item = {"kind": opts.kind, "bytes": len(blob), "sha256": sha(blob)}
            path = opts.out / ("kernels" if opts.kind == "aot" else node.archive(opts.kind, item).name)
            path.write_bytes(blob)
            path.chmod(0o600)
            return dict(item, file=path.name)

        flags = {"TF_TP_WORLD": "2"}
        previous = os.umask(0o077)
        self.addCleanup(os.umask, previous)
        with patch.object(node, "ROOT", self.root), patch.object(node.stage, "run"), \
                patch.object(node.subprocess, "run") as docker, patch.object(node.sources, "fetch", fetch), \
                patch.object(node.bundle, "pack"), patch.object(node.offline, "build", compile_fixture), \
                patch.object(node.engine_config, "render", return_value=flags), \
                patch.object(node.rank_unit, "PROFILE", sha(json.dumps(flags, separators=(",", ":")).encode())), \
                contextlib.redirect_stdout(io.StringIO()):
            result = node.build(False)
            self.assertEqual(set(result["releases"]), set(node.KINDS))
            for kind, item in result["releases"].items():
                path = node.archive(kind, item)
                self.assertEqual(path.stat().st_nlink, 1)
                self.assertEqual(path.read_bytes(), kind.encode())
            self.assertEqual(result, node.build(False))
            docker.assert_called_once()
            os.link(path, self.root / "unowned")
            with self.assertRaisesRegex(ValueError, "invalid file"):
                node.build(False)

    def test_reproducible_and_exclusive(self):
        self.pack()
        raw = self.output.read_bytes()
        with self.assertRaises(FileExistsError):
            self.pack()
        self.assertEqual(self.output.read_bytes(), raw)
        with tarfile.open(self.output) as archive:
            self.assertEqual(archive.getnames(), ["tf/code", "zig.tar.xz", "SHA256SUMS"])
            for item in archive:
                self.assertTrue(item.isfile())
                self.assertEqual((item.uid, item.gid, item.mtime, item.mode), (0, 0, 0, 0o644))
            self.assertEqual(archive.extractfile("SHA256SUMS").read(),
                             "".join(f"{sha(v)}  {k}\n" for k, v in self.inputs).encode())
        self.output = self.root / "other.gz"
        self.pack()
        self.assertEqual(self.output.read_bytes(), raw)

    def test_mismatched_tree_or_download_leaves_no_partial(self):
        for i, reason in enumerate(("patched tree", "download mismatch")):
            before = self.inputs[i]
            self.inputs[i] = (before[0], b"changed")
            with self.assertRaisesRegex(ValueError, reason):
                self.pack()
            self.assertFalse(self.output.exists())
            self.inputs[i] = before

    def test_planner_patch_is_pinned_separately_from_the_source_tree(self):
        self.assertIn("planner.patch", spark.FILES)
        data = (bundle.HERE / "planner.patch").read_bytes()
        pin = json.loads(bundle.LOCK.read_bytes())["planner_patch_sha256"]
        self.assertEqual(sha(data), pin)
        lock = json.loads(self.lock.read_bytes())
        self.lock.write_text(json.dumps(dict(lock, planner_patch_sha256=pin)))
        self.inputs.append(("planner.patch", data + b" "))
        with self.assertRaisesRegex(ValueError, "planner patch mismatch"):
            self.pack()
        self.assertFalse(self.output.exists())
        self.inputs[-1] = ("planner.patch", data)
        self.pack()
        with tarfile.open(self.output) as archive:
            self.assertEqual(archive.extractfile("planner.patch").read(), data)

    def test_source_symlinks_refused(self):
        tree = self.root / "tf"
        tree.mkdir()
        (tree / "item").symlink_to(self.lock)
        with self.assertRaisesRegex(ValueError, "unsafe source"):
            next(bundle.inputs(self.root))

    def test_no_shell_for_unknown_config(self):
        with patch.object(engine_config.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "unexpected Mia"):
                engine_config.render(b"unknown config")
            run.assert_not_called()

    def test_library_range_and_pins(self):
        self.assertEqual(f"{nccl_ports.LOW}-{nccl_ports.HIGH}", "50000-50255")
        with self.assertRaisesRegex(ValueError, "unrecognized NCCL"):
            nccl_ports.patch(b"unexpected")
        with self.assertRaisesRegex(ValueError, "layout"):
            nccl_ports.insert_once("listen listen", "listen", "")

    def test_library_check_precedes_listen(self):
        raw = (b"#include <mutex>\n  // addr port should be 0 (Any port)\n"
               b"  SYSCHECK(listen(sock->socketDescriptor, 16384), \"listen\");\n")
        with patch.object(nccl_ports, "BEFORE", sha(raw)):
            code = nccl_ports.patch(raw)
        self.assertLess(code.index(b"IP_LOCAL_PORT_RANGE"), code.index(b"// addr port"))
        self.assertLess(code.index(b"assigned > last"), code.index(b"SYSCHECK(listen"))
        self.assertIn(b"assigned < first", code)
        self.assertIn(b"rankIp.s_addr == INADDR_ANY", code)
