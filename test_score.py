from copy import deepcopy
import hashlib
import unittest

from bench import ARMS, SEEDS, HOLDOUT, fixture
from campaign import definition
from score import compare, holdout, score


def proof(case, arm):
    digest = hashlib.sha256(fixture(case)[2].encode()).hexdigest()
    return {"case": case, "arm": arm, "output_sha256": digest, "target_sha256": digest}


def valid(arm, elapsed):
    drafts = int(arm != "plain")
    return {
        "correct": 1, "executed": 1, "draft_mode": drafts, "drafted": drafts * 15,
        "accepted": drafts * 9, "reasoning_tokens": 0, "cached_tokens": 0,
        "first_text_ms": 20, "server_ttft_ms": 17, "decode_ms": 1000,
        "completion_tokens": 16, "prompt_tokens": 72, "decode_tps": 15, "rounds": 4, "elapsed_ms": elapsed,
    }


class ScoreTest(unittest.TestCase):
    def setUp(self):
        self.rows = {(s, arm): valid(arm, base + i) for i, s in enumerate(SEEDS)
                     for arm, base in zip(ARMS, (2500, 1700, 1400), strict=True)}

    def test_reject_overlapping_ranges(self):
        report = compare(self.rows, SEEDS, ARMS)
        self.assertEqual(report["faster_than_mia"], "prediction")
        self.assertEqual(report["arms"]["prediction"]["elapsed_ms"]["median"], 1402.5)
        self.rows[11, "prediction"]["elapsed_ms"] = 1700
        self.assertIsNone(compare(self.rows, SEEDS, ARMS)["faster_than_mia"])

    def test_bad_or_missing_work(self):
        for name in ("correct", "executed", "cached_tokens", "drafted", "decode_tps", "elapsed_ms"):
            rows = deepcopy(self.rows)
            rows[11, "prediction"][name] = 1 if name == "cached_tokens" else 0
            report = compare(rows, SEEDS, ARMS)
            self.assertEqual(report["arms"]["prediction"]["errors"], 1)
            self.assertIsNone(report["faster_than_mia"])
        self.rows.pop((11, "prediction"))
        with self.assertRaises(ValueError):
            compare(self.rows, SEEDS, ARMS)

    def test_mismatched_prompt_counts(self):
        self.rows[11, "prediction"]["prompt_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "prompt counts"):
            compare(self.rows, SEEDS, ARMS)

    def test_check_actual_execution_order_and_revision(self):
        spec = definition("leader", "example", "b" * 40, {})
        trials, evaluations = [], []
        for i, c in enumerate(spec["candidates"]):
            s, arm = c["seed"], c["candidate_id"]
            metrics = self.rows[s, arm]
            trials.append({"trial_id": str(i), "attempt_count": 1, "candidate_id": arm, "seed": s,
                           "candidate": dict(c, diff=None), "status": "ok", "fidelity": 1, "score": metrics["elapsed_ms"]})
            evaluations.append({"data": {"trial_id": str(i), "candidate_id": arm, "observed_seed": s,
                                         "metrics": metrics, "status": "ok"},
                                "commit_event": {"sequence": i + 1}, "eligible": True})
        observations = [{"trial_id": t["trial_id"], "feedback": proof(t["seed"], t["candidate_id"]),
                         "metrics": self.rows[t["seed"], t["candidate_id"]]} for t in trials]
        receipt = {"queued": 0, "running": 0, "observations": observations,
                   "trials": {"campaign_id": "example", "trials": trials},
                   "campaign_snapshot": {"campaign_id": "example", "campaign_state": "completed",
                                         "evaluation_count": 18, "recent_evaluations": evaluations},
                   "budget": {"attempts": 18, "finished_attempts": 18}}
        self.assertEqual(score(spec, receipt)["faster_than_mia"], "prediction")
        observations[2]["feedback"]["output_sha256"] = "0" * 64
        self.assertIsNone(score(spec, receipt)["faster_than_mia"])
        observations[2]["feedback"] = proof(SEEDS[0], "prediction")
        receipt["queued"] = 1
        with self.assertRaisesRegex(ValueError, "drained"):
            score(spec, receipt)
        receipt["queued"] = 0
        trials[0]["candidate"]["source_revision"] = "c" * 40
        with self.assertRaisesRegex(ValueError, "identity"):
            score(spec, receipt)
        trials[0]["candidate"]["source_revision"] = "b" * 40
        evaluations[0]["commit_event"]["sequence"] = 3
        with self.assertRaisesRegex(ValueError, "identity"):
            score(spec, receipt)

    def test_holdout_confirmation(self):
        pairs = (("mia", "prediction"), ("prediction", "mia"), ("mia", "prediction"))
        data = [{"feedback": proof(s, arm), "metrics": valid(arm, 1700 if arm == "mia" else 1400)}
                for s, arms in zip(HOLDOUT, pairs, strict=True) for arm in arms]
        self.assertEqual(holdout(data, "prediction")["faster_than_mia"], "prediction")
        data[1]["metrics"]["correct"] = 0
        self.assertIsNone(holdout(data, "prediction")["faster_than_mia"])
        with self.assertRaisesRegex(ValueError, "order"):
            holdout(data[::-1], "prediction")
