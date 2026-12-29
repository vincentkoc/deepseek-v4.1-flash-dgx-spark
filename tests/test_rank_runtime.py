import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import rank_runtime as rank
import rank_unit as unit


class NativeTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.network = ("link0", "hca0", 3)
        self.paths = {item: self.root / item for item in ("engine", "collectives", "assets")}
        self.flags = {"TF_DSV41_CONTEXT": "131072", "TF_DSV41_SLOTS": "2"}
        self.pin = hashlib.sha256(json.dumps(self.flags, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def command(self, index, local):
        return rank.command(self.root, self.root / "cache", index, self.network, local, self.paths, self.flags)

    def test_exact_roles_and_network(self):
        with patch.object(rank, "PROFILE", self.pin), patch.dict(os.environ, {"NCCL_COMM_ID": "stale"}):
            leader, first = self.command(0, "192.0.2.2")
            worker, second = self.command(1, "192.0.2.1")
        self.assertEqual(leader[1:7], ["serve", str(self.root / "model"), "--host", "127.0.0.1", "--port", "8888"])
        self.assertEqual(worker[1:], ["follow", str(self.root / "model"), str(self.root / "assets")])
        self.assertEqual((first["TF_RANK_IPV4"], second["TF_RANK_IPV4"]), ("192.0.2.2", "192.0.2.1"))
        for index, env in enumerate((first, second)):
            self.assertNotIn("NCCL_COMM_ID", env)
            self.assertEqual(env["NCCL_DEBUG_FILE"], "/proc/self/fd/2")
            self.assertEqual(env["TF_TP_LISTEN"], "192.0.2.2")
            self.assertEqual(env["TF_TP_MASTER"], "192.0.2.2")
            self.assertEqual(env["TF_TP_PLAN_PORT"], "29578")
            self.assertEqual(env["TF_TP_ROCE_FALLBACK"], "error")
            self.assertEqual(env["TF_TP_ROCE_HCA"], "hca0:3")
            self.assertEqual((env["NCCL_IB_HCA"], env["NCCL_NET"]), ("=hca0:1", "IB"))
            self.assertEqual(env["TF_DSV41_ENGRAM_DIR"], str(self.root / f"tables-r{index}"))

    def test_refuse_config_drift_or_invalid_endpoints(self):
        with self.assertRaisesRegex(ValueError, "settings"):
            self.command(0, "192.0.2.1")
        with patch.object(rank, "PROFILE", self.pin):
            for invalid in ("192.0.2.0", "192.0.2.3", "127.0.0.1"):
                with self.assertRaisesRegex(ValueError, "link"):
                    self.command(0, invalid)

    def test_per_role_ports(self):
        cable = "192.0.2.1"

        def inspect(index, *sockets):
            with patch.object(rank, "listener_addresses", return_value=sockets):
                return rank.inspect_ports(77, index, cable)

        loop = ("127.0.0.1", 8888)
        self.assertEqual(inspect(0, loop, (cable, 29578), (cable, 50255)), (True, True, 1))
        self.assertEqual(inspect(1, (cable, 50000)), (False, False, 1))
        for index, endpoint in ((1, loop), (1, (cable, 29578)), (0, (cable, 8888)),
                                (0, ("0.0.0.0", 8888)), (0, (cable, 50256))):
            with self.assertRaisesRegex(ValueError, "listener"):
                inspect(index, endpoint)

    def test_soft_and_immediate_memory_stop(self):
        self.assertEqual(rank.pressure(1023, 0, None), (0, True))
        self.assertEqual(rank.pressure(1024, 2, None), (2, False))
        self.assertEqual(rank.pressure(2047, 5.9, 2), (2, False))
        self.assertEqual(rank.pressure(2047, 6, 2), (2, True))
        self.assertEqual(rank.pressure(2048, 6, 2), (None, False))

    def test_only_fixed_evidence(self):
        labels = {"tp: rank 0 of 2 up (roce, NCCL 23207, fail-fast on)": "tp-roce",
                  "NET/IB : Using [0]hca0:1/RoCE": "native-adapter",
                  "engram: rows from /example/tables-r0 (io_uring on, 524288 records a layer cached)": "engram-uring",
                  "engram: rows from /example/tables-r0 (io_uring off, 524288 records a layer cached)": "engram-read",
                  "engram: rows from /example/tables-r1 (io_uring on, 524288 records a layer cached)": None,
                  "dsv41 lookup: test, prediction": "prediction-armed", "arbitrary prompt": None}
        for line, label in labels.items():
            self.assertEqual(rank.evidence(line, 0, "hca0", 3), label)
        for line in ("Using network Socket", "RoCE unavailable", "using synthetic index rows"):
            with self.assertRaisesRegex(ValueError, "unexpected"):
                rank.evidence(line, 0, "hca0", 3)

    def test_4k_assets_and_fallback(self):
        flags = {"TF_DSV41_PF_4K": "1"}
        rank.check_assets(self.root, {})
        with self.assertRaisesRegex(ValueError, "matching"):
            rank.check_assets(self.root, flags)
        marker = self.root / "prefill-4k"
        marker.touch(mode=0o600)
        marker.write_text(rank.PROFILE + "\n")
        with self.assertRaisesRegex(ValueError, "matching"):
            rank.check_assets(self.root, flags)
        marker.write_text(rank.PROFILE_4K + "\n")
        rank.check_assets(self.root, flags)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            rank.check_assets(self.root, {})
        lines = {"serve knobs: pf_dense fused, prefill rows 4096 (4K: one x3gm block)": "configured",
                 "prefill 4K: rank 1: workspace 2150 MiB allocated and zeroed in 3.5 ms": "workspace",
                 "prefill workspace: this prompt piece runs 2,048-row segments (fallback 1)": "fallback"}
        for line, kind in lines.items():
            self.assertEqual(rank.evidence(line, 1, "hca0", 3), "prefill-4k-" + kind)

    def test_detect_same_size_replacement_and_extras(self):
        path = self.root / "model"
        path.touch(mode=0o600)
        path.write_bytes(b"123")
        files = [{"name": "model", "bytes": 3}]
        before = rank.weight_stamp(self.root, files)
        temp = self.root / "replacement"
        temp.touch(mode=0o600)
        temp.write_bytes(b"456")
        with self.assertRaisesRegex(ValueError, "set"):
            rank.weight_stamp(self.root, files)
        temp.replace(path)
        self.assertNotEqual(before, rank.weight_stamp(self.root, files))

    def test_real_owned_child_is_reaped_on_failure(self):
        cmd = [sys.executable, "-I", "-B", "-c", 'print("Using network Socket", flush=True); import time; time.sleep(15)']
        with patch.object(rank, "available", return_value=10000), patch.object(rank, "report"), \
                patch.object(rank, "inspect_ports", return_value=(False, False, 0)):
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=0) as child:
                try:
                    with self.assertRaisesRegex(ValueError, "unexpected"):
                        rank.monitor(child, 1, self.network, "192.0.2.2")
                finally:
                    rank.stop_owned(child)
            self.assertNotEqual(child.returncode, 0)

    def test_systemd_contract(self):
        root = Path("/", "home", "operator", "models", "deepseek-1214")
        argv = unit.service_argv(root, "f" * 64)
        self.assertEqual(argv[0], "/usr/bin/systemd-run")
        self.assertIn("--property=Restart=no", argv)
        self.assertIn("--property=NoNewPrivileges=yes", argv)
        self.assertIn("--property=ReadWritePaths=" + str(root / "cache"), argv)
        self.assertIn("--property=ProtectHome=tmpfs", argv)
        self.assertIn("--uid=1000", argv)
        self.assertIn("--gid=1000", argv)
        self.assertIn("--expand-environment=no", argv)
        self.assertEqual(argv[-7:-3], ["/usr/bin/python3", "-I", "-B", "-c"])
        compile(argv[-3], "trampoline", "exec")
        for path in (self.root, Path("/", "home", "..", *root.parts[3:]), Path(str(root) + ":elsewhere")):
            with self.assertRaises(ValueError):
                unit.service_argv(path, "f" * 64)
