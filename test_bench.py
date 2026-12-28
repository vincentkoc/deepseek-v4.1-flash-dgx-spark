import io
import json
import unittest
from unittest.mock import patch

import bench


def stream(tokens=40, cached=0, accepted=4, speed=19.5, done=True):
    data = [
        {"choices": [{"index": 0, "delta": {"role": "assistant"}}]},
        {"choices": [{"index": 0, "delta": {"content": "code"}}]},
        {"choices": [{"index": 0, "finish_reason": "stop", "delta": {}}],
         "tensorfold": {"enable_thinking": False, "sampling": "greedy", "drafts": True,
                        "seconds": 2, "tokens_per_second": speed, "time_to_first_token": 0.03},
         "speculative": {"drafted": 5, "rounds": 20, "accepted": accepted}},
        {"choices": [], "usage": {"completion_tokens": tokens, "prompt_tokens": 70,
                                  "total_tokens": tokens + 70, "prompt_tokens_details": {"cached_tokens": cached},
                                  "completion_tokens_details": {"reasoning_tokens": 0}}},
    ]
    buf = b"".join(b"data: " + json.dumps(d).encode() + b"\n\n" for d in data)
    return io.BytesIO(buf + (b"data: [DONE]\n\n" if done else b""))


class BenchTest(unittest.TestCase):
    def test_no_target_leak(self):
        for seed in (*bench.SEEDS, *bench.HOLDOUT):
            before, prompt, target = bench.fixture(seed)
            self.assertIn(before, prompt)
            self.assertNotEqual(before, target)
            reference = []
            for arm in bench.ARMS:
                request, answer = bench.request(arm, seed)
                self.assertNotIn("cache_salt", request)
                self.assertEqual(answer, target)
                self.assertNotIn(target, request["messages"][0]["content"])
                self.assertEqual(request.pop("draft"), arm != "plain")
                if arm == "prediction":
                    self.assertEqual(request.pop("prediction"), {"type": "content", "content": before})
                reference.append(request)
            self.assertTrue(all(body == reference[0] for body in reference))
        self.assertFalse(set(bench.SEEDS) & set(bench.HOLDOUT))

    def test_worker_hash_survives_numeric_round_trip(self):
        a = {"first_text_ms": 0.17, "tokens": 3}
        self.assertEqual(bench.metric_digest(a), bench.metric_digest({"tokens": 3.0, "first_text_ms": 0.17}))
        self.assertNotEqual(bench.metric_digest(a), bench.metric_digest({**a, "tokens": 4}))
        with self.assertRaises(ValueError):
            bench.metric_digest({"tokens": True})

    def test_balanced_order(self):
        self.assertEqual(len(bench.ORDERS), len(bench.SEEDS))
        for position in range(3):
            self.assertEqual(sorted(order[position] for order in bench.ORDERS), list("001122"))

    def test_exact_edit_gate(self):
        case = bench.SEEDS[0]
        _, _, target = bench.fixture(case)
        for actual, correct in ((target, 1), (target + "\n", 1), (target + " ", 0), (target + "\n\n", 0)):
            counters = {"draft_mode": 0, "drafted": 0, "prompt_tokens": 1, "completion_tokens": 1}
            with patch.object(bench, "run_request", return_value=(actual, counters)):
                metrics = bench.evaluate("plain", case)["metrics"]
            self.assertEqual(metrics["correct"], correct)
            self.assertEqual(metrics["executed"], 1)

    def test_timings_and_separate_usage(self):
        with patch.object(bench.time, "perf_counter_ns", side_effect=[30_000_000, 2_030_000_000]):
            text, metrics = bench.parse(stream(), 0)
        self.assertEqual(text, "code")
        self.assertEqual(metrics["elapsed_ms"], 2030)
        self.assertEqual(metrics["first_text_ms"], 30)
        self.assertEqual(metrics["server_ttft_ms"], 30)
        self.assertEqual(metrics["decode_tps"], 19.5)

    def test_prose_length_cannot_pass_an_edit(self):
        data = stream().read().replace(b'"stop"', b'"length"')
        with self.assertRaises(ValueError):
            bench.parse(io.BytesIO(data), 0)
        self.assertEqual(bench.parse(io.BytesIO(data), 0, finish="length")[0], "code")
        with self.assertRaises(ValueError):
            bench.parse(stream(), 0, finish="length")

    def test_bad_telemetry(self):
        for bad in ({"cached": 1}, {"accepted": 6}, {"speed": 40}, {"speed": float("inf")},
                    {"tokens": -1}, {"done": False}):
            with self.assertRaises(ValueError):
                bench.parse(stream(**bad), 0)
