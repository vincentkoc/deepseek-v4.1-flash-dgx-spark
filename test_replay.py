"""Replay the shareable observations without needing GPU hardware or private logs."""
import json
from pathlib import Path
import unittest

from replay import replay


class ReplayTest(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).with_name("measurements") / "one-link.json"
        self.rows = json.loads(path.read_bytes())

    def test_measured_work(self):
        report = replay(self.rows)
        self.assertEqual(len(self.rows["edits"]), 18)
        self.assertEqual(len(report["retrieval"]), 4)
        self.assertEqual(round(report["prose"][1]["text_tps"]["median"], 2), 55.46)
        self.assertEqual(round(report["prose"][2]["text_tps"]["median"], 2), 85.52)
        for record in report["edits"]["arms"].values():
            self.assertEqual(record["attempts"], 6)
            self.assertEqual(record["errors"], 0)

    def test_cannot_promote_unobserved_work(self):
        self.rows["edits"][0]["metrics"]["prefill_ms"] += 0.1
        result = replay(self.rows)
        self.assertEqual(result["edits"]["arms"]["plain"]["errors"], 1)
        self.rows["edits"].pop()
        with self.assertRaisesRegex(ValueError, "order"):
            replay(self.rows)

    def test_reject_wrong_text_window(self):
        self.rows["prose"][1]["stream_overlap_ms"] -= 10
        with self.assertRaisesRegex(ValueError, "arithmetic"):
            replay(self.rows)

    def test_reject_prompt_cache(self):
        self.rows["retrieval"][0]["cached_tokens"] = 10
        with self.assertRaisesRegex(ValueError, "retrieval"):
            replay(self.rows)
