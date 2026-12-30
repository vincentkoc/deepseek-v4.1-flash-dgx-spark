import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

import client
import prompts


class StreamingPrompts(unittest.TestCase):
    def export(self, options, digest):
        raw = subprocess.check_output([sys.executable, "-I", "-B", prompts.__file__, *options],
                                      cwd=Path(prompts.__file__).resolve().parent.parent)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)
        return [json.loads(line) for line in raw.splitlines()]

    def test_export_matches_both_recorded_workloads(self):
        regular = self.export([], "0e3e2c6cf647bef2d82455881923005429d1f8d69af75e57bd3841a9e9e3c858")
        native = self.export(["--native"], "cb67001dbecef7fe7b74f29d3b42d71e68d123028e3180aa4b116495d3c4e40c")
        self.assertEqual(len(regular), 52)
        self.assertEqual(sum(len(item["requests"]) for item in regular), 60)
        for item in regular:
            self.assertEqual(len(item["requests"]), 2 if item["case"] == "dual" else 1)
            for body in item["requests"]:
                self.assertIs(body.pop("draft"), True)
        self.assertEqual(regular, native)

    def test_draft_pairs_replay_the_same_prompts_at_both_client_counts(self):
        # Reconstructed independently from the recorded group order, draft flags and input tags.
        groups = self.export(["--draft-pairs"], "81a8b051e5b0f5a23ead75b413793799124584d2bd6b021dab11e8c4755b22d4")
        self.assertEqual([g["phase"] for g in groups], ["warmup"] * 4 + ["measure"] * 24 + ["cross"] * 30)
        seen = {}
        for a, b in zip(groups[::2], groups[1::2], strict=True):
            self.assertEqual(a["phase"], b["phase"])
            clients = len(a["requests"])
            for left, right in zip(a["requests"], b["requests"], strict=True):
                self.assertIs(left.pop("draft"), not right.pop("draft"))
                self.assertEqual(left, right)
                if a["phase"] != "warmup":
                    text = left["messages"][0]["content"]
                    seen.setdefault(text, []).append(clients)
        self.assertEqual(len(seen), 18)
        for counts in seen.values():
            self.assertCountEqual(counts, [1, 2])

    def test_native_has_no_draft_toggle(self):
        proc = subprocess.run([sys.executable, "-I", "-B", prompts.__file__, "--native", "--draft-pairs"],
                              capture_output=True)
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(proc.stdout, b"")
        self.assertIn(b"--draft-pairs", proc.stderr)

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
