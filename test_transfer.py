import ast
import hashlib
import unittest

import transfer


class WorkerTest(unittest.TestCase):
    def setUp(self):
        self.args = (["leader", "follower"], ["a" * 64, "b" * 64], "link0", "hca0", 3, ("c" * 64, 80))
        self.items = [{"name": "engram-manifest.json", "sha256": "e" * 64, "bytes": 100}]
        for layer, (split, total) in transfer.SPANS.items():
            self.items.append({"name": f"engram-l{layer}-r1of2.bin", "sha256": "f" * 64,
                               "bytes": 4096 + (total - split) * 264})

    def test_self_contained_worker(self):
        for job, data, count in (("probe", None, 0), ("model", None, 48), ("tables-r1", self.items, 3)):
            code = transfer.prepare(job, *self.args, data)
            tree = ast.parse(code)
            arguments = ast.literal_eval(tree.body.pop().value.args[0].value)
            self.assertEqual(arguments[:7], (job, *self.args))
            self.assertEqual(len(arguments[-1]), count)
            namespace = {}
            exec(compile(tree, "worker", "exec"), namespace)
            for name in ("worker", "exchange", "distribute", "install", "snapshot"):
                self.assertTrue(callable(namespace[name]))
            self.assertNotIn("ssh_command", code.decode())
            self.assertLess(len(code), 60000)
            self.assertEqual(hashlib.sha256(code).digest(),
                             hashlib.sha256(transfer.prepare(job, *self.args, data)).digest())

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
