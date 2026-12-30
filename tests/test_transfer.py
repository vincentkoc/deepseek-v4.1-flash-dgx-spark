import ast
import hashlib
import subprocess
import sys
import unittest
from unittest.mock import patch

import rank_unit
from stage import manifest
import transfer


class WorkerTest(unittest.TestCase):
    def setUp(self):
        self.args = (["leader", "follower"], ["a" * 64, "b" * 64], "link0", "hca0", 3, ("c" * 64, 80))
        self.items = [{"name": "engram-manifest.json", "sha256": "e" * 64, "bytes": 100}]
        for layer, (split, total) in transfer.SPANS.items():
            self.items.append({"name": f"engram-l{layer}-r1of2.bin", "sha256": "f" * 64,
                               "bytes": 4096 + (total - split) * 264})

    def check_standalone(self, code, dispatch, names):
        # The controller can import sibling modules. A Spark receives just these bytes.
        source = b"".join(code.splitlines(keepends=True)[:dispatch.lineno - 1])
        probe = f"print(all(map(callable, ({names}))))\n".encode()
        result = subprocess.run([sys.executable, "-I", "-B", "-S", "-"], input=source + probe,
                                capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertEqual(result.stdout, b"True\n")

    def test_self_contained_worker(self):
        for job, data, count in (("probe", None, 0), ("model", None, 48), ("tables-r1", self.items, 3)):
            code = transfer.prepare(job, *self.args, data)
            dispatch = ast.parse(code).body[-1]
            self.assertEqual(dispatch.value.func.id, "worker")
            arguments = ast.literal_eval(dispatch.value.args[0].value)
            self.assertEqual(arguments[:7], (job, *self.args))
            self.assertEqual(len(arguments[-1]), count)
            self.check_standalone(code, dispatch, "worker, exchange, distribute, install, snapshot")
            self.assertNotIn("ssh_command", code.decode())
            self.assertLess(len(code), 60000)
            self.assertEqual(hashlib.sha256(code).digest(),
                             hashlib.sha256(transfer.prepare(job, *self.args, data)).digest())

    def test_self_contained_rank(self):
        model = manifest((rank_unit.HERE / "weights.lock.json").read_bytes())["model"]["files"]
        inputs = {name: dict(stamp="a" * 64, files=files)
                  for name, files in (("model", model), ("tables-r1", self.items))}
        verified = dict(entrypoint="b" * 64, files=1, bytes=100)
        releases = {name: dict(sha256="c" * 64, verified=verified, bytes=100)
                    for name in ("engine", "collectives", "assets")}
        plan = dict(rank=1, host="follower", network=["link0", "hca0", 3], seal="d" * 64,
                    flags={}, inputs=inputs, releases=releases)
        # Pin only the fixture flags. Let the renderer validate the full rank plan.
        with patch("rank_runtime.PROFILE", hashlib.sha256(b"{}").hexdigest()):
            code = rank_unit.render(plan)
        dispatch = ast.parse(code).body[-1]
        self.assertIsInstance(dispatch, ast.Try)
        self.assertEqual(ast.unparse(dispatch.body[0]), "raise SystemExit(run(plan))")
        self.check_standalone(code, dispatch, "run, cable, environment, listener_addresses, install, private, require")

    def test_no_alias_or_seal_reuse(self):
        for index in (0, 1):
            args = list(self.args)
            args[index] = args[index][:1] * 2
            with self.assertRaises(ValueError):
                transfer.prepare("probe", *args)

    def test_no_wrong_rank_or_size(self):
        with self.assertRaises(ValueError):
            transfer.prepare("model", *self.args, self.items)
        with self.assertRaises(ValueError):
            transfer.prepare("tables-r1", *self.args)
        self.items[-1]["bytes"] -= 1
        with self.assertRaisesRegex(ValueError, "receipt"):
            transfer.prepare("tables-r1", *self.args, self.items)
        self.items[-1]["name"] = "engram-l14-r0of2.bin"
        with self.assertRaisesRegex(ValueError, "rank"):
            transfer.prepare("tables-r1", *self.args, self.items)
