import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

import client
import prompts


class StreamingPrompts(unittest.TestCase):
    def test_export_matches_both_recorded_workloads(self):
        # Each digest covers the ordered requests, expected answers, token counts and schedule.
        def export(options, digest):
            raw = subprocess.check_output([sys.executable, "-I", "-B", prompts.__file__, *options],
                                          cwd=Path(prompts.__file__).resolve().parent.parent)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)
            return [json.loads(line) for line in raw.splitlines()]

        regular = export([], "0e3e2c6cf647bef2d82455881923005429d1f8d69af75e57bd3841a9e9e3c858")
        native = export(["--native"], "cb67001dbecef7fe7b74f29d3b42d71e68d123028e3180aa4b116495d3c4e40c")
        self.assertEqual(len(regular), 52)
        self.assertEqual(sum(len(item["requests"]) for item in regular), 60)
        for item in regular:
            self.assertEqual(len(item["requests"]), 2 if item["case"] == "dual" else 1)
            for body in item["requests"]:
                self.assertIs(body.pop("draft"), True)
        self.assertEqual(regular, native)

    def test_disjoint_checks_and_common_lookups(self):
        groups = list(prompts.groups())
        measured = [r for r in groups if r["phase"] == "measure"]
        self.assertEqual(len(measured), 30)
        held = [r for r in groups if r["phase"] == "holdout"]
        self.assertEqual(len(held), 12)
        self.assertTrue({r["seed"] for r in held}.isdisjoint(r["seed"] for r in measured))
        for r in held:
            self.assertTrue(r["expected"])
        rows = [r for r in measured if r["case"] == "lookup32768"]
        self.assertEqual([r["seed"] for r in rows], [seed for seed, _ in client.LOOKUPS])
        for r, (seed, n) in zip(rows, client.LOOKUPS):
            body, seal = client.lookup(seed, n, paired=True)
            self.assertEqual(r["requests"], [body])
            self.assertEqual(r["expected"], seal)
