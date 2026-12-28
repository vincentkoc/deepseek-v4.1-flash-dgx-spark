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

    def test_paired_drafting(self):
        pairs = replay(self.rows)["draft_pairs"]
        for n, expected in ((1, 0), (2, 12)):
            self.assertEqual(pairs[n]["pairs"], n * 6)
            self.assertEqual(pairs[n]["matches"], expected)
            self.assertEqual(pairs[n]["off"]["drafted"], 0)
            self.assertGreater(pairs[n]["on"]["drafted"], 0)
        self.assertEqual(pairs[1]["faster"], "on")
        self.assertEqual(pairs[2]["faster"], "on")

    def test_pairs_require_matching_input_size(self):
        self.rows["draft_pairs"][0]["clients"][0]["prompt_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "prompt count"):
            replay(self.rows)

    def test_reject_bad_pair_evidence(self):
        first = self.rows["draft_pairs"][0]
        client = first["clients"][0]
        for row, field, bad, reason in (
            (first, "draft", int(first["draft"]), "draft flag"),
            (client, "output_sha256", "unknown", "output digest"),
            (client, "draft_mode", 1 - client["draft_mode"], "prose counters"),
            (first, "rep", 0, "pair order"),
        ):
            with self.subTest(field=field):
                old = row[field]
                row[field] = bad
                with self.assertRaisesRegex(ValueError, reason):
                    replay(self.rows)
                row[field] = old

    def test_cross_has_four_responses_per_prompt(self):
        result = replay(self.rows)["draft_cross"]
        self.assertEqual(result, {
            "prompts": 18, "default_vs_on": 18,
            "draft_toggle_solo": 0, "draft_toggle_paired": 16,
            "batch_change_off": 0, "batch_change_on": 1,
        })

    def test_cross_rejects_swapped_clients_or_missing_groups(self):
        cross = self.rows["draft_cross"]
        cross[0]["sources"].reverse()
        with self.assertRaisesRegex(ValueError, "cross identity"):
            replay(self.rows)
        cross[0]["sources"].reverse()
        cross.pop()
        with self.assertRaisesRegex(ValueError, "missing cross groups"):
            replay(self.rows)

    def test_cross_requires_the_same_prompt_size_and_real_overlap(self):
        first = self.rows["draft_cross"][0]
        first["clients"][0]["prompt_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "cross prompt size"):
            replay(self.rows)
        first["clients"][0]["prompt_tokens"] -= 1
        first["stream_overlap_ms"] = 0
        with self.assertRaisesRegex(ValueError, "text overlap"):
            replay(self.rows)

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
