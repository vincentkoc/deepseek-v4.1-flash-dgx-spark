import json
from pathlib import Path
import re
import unittest
from unittest.mock import patch

import bench
import campaign
import exercise


class ChecksTest(unittest.TestCase):
    def test_ready_requires_both_indicators(self):
        models = {"data": [{"id": bench.MODEL}]}
        with patch.object(exercise, "nonstream", side_effect=[{"status": "ok"}, models]):
            self.assertTrue(exercise.ready()["ready"])
        for reply in ([{"ok": True, "warming": True}, models], [{"ok": True}, {"data": []}]):
            with patch.object(exercise, "nonstream", side_effect=reply), self.assertRaises(ValueError):
                exercise.ready()

    def test_tool_validates_exact_typed_arguments(self):
        for amount in (17, 17.0, 42):
            call = {"type": "function", "function": {"name": "mark_box", "arguments": json.dumps({"count": amount, "color": "amber"})}}
            reply = {"model": bench.MODEL, "usage": {"completion_tokens": 5},
                     "choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [call]}}]}
            with patch.object(exercise, "nonstream", return_value=reply):
                if type(amount) is int and amount == 17:
                    self.assertTrue(exercise.tool()["arguments_correct"])
                else:
                    with self.assertRaises(ValueError):
                        exercise.tool()

    def test_messages_accounts_for_cached_tokens(self):
        data = {"model": bench.MODEL, "role": "assistant", "content": [{"type": "text", "text": "41"}],
                "stop_reason": "end_turn", "usage": {"input_tokens": 14, "cache_read_input_tokens": 6, "output_tokens": 2}}
        with patch.object(exercise, "nonstream", side_effect=[{"input_tokens": 20}, data]):
            self.assertEqual(exercise.messages()["counted"], 20)
        with patch.object(exercise, "nonstream", side_effect=[{"input_tokens": 15}, data]):
            with self.assertRaises(ValueError):
                exercise.messages()

    def test_reasoning_requires_hidden_and_visible_tokens(self):
        for n in (0, 12, 15):
            reply = {"model": bench.MODEL, "choices": [{"message": {"content": "437"}, "finish_reason": "stop"}],
                     "usage": {"completion_tokens": 15, "completion_tokens_details": {"reasoning_tokens": n}}}
            with patch.object(exercise, "nonstream", return_value=reply):
                if n == 12:
                    self.assertEqual(exercise.reasoning(), {"correct": True, "reasoning_tokens": 12, "output_tokens": 15})
                else:
                    with self.assertRaises(ValueError):
                        exercise.reasoning()

    def test_counted_retrieval(self):
        def tokenize(route, obj):
            self.assertEqual(route, "/v1/tokenize")
            n = 40 + obj["messages"][0]["content"].count(" seal ") * 16
            return {"count": n, "tokens": [0] * n, "max_model_len": 131072}

        def decode(obj):
            text = obj["messages"][0]["content"]
            identity = re.search(r"seal for box (\d+)", text)[1]
            answer = re.search(rf"^box {identity} seal (\w+)$", text, re.M)[1]
            return answer, {"prompt_tokens": tokenize("/v1/tokenize", obj)["count"],
                            "cached_tokens": 0, "first_text_ms": 4000,
                            "server_ttft_ms": 3900, "prefill_ms": 3800}

        with patch.object(exercise, "nonstream", side_effect=tokenize):
            with patch.object(exercise, "run_request", side_effect=decode):
                result = exercise.retrieval(8192)
                self.assertTrue(8192 <= result["prompt_tokens"] <= 8320)
            for answer, length in (("wrong", 8192), ("wrong", 4096)):
                with patch.object(exercise, "run_request", return_value=(answer, {"prompt_tokens": length})):
                    with self.assertRaises(ValueError):
                        exercise.retrieval(8192)

    def test_remote_program_has_only_standard_library_imports(self):
        base = Path(bench.__file__).read_text()
        extra = re.sub(r"^from bench import .+$", "", Path(exercise.__file__).read_text(), flags=re.M)
        namespace = {}
        exec("__name__='checks'\n" + base + "\n" + extra, namespace)
        self.assertEqual(namespace["MODEL"], bench.MODEL)
        self.assertEqual(namespace["ledger"](111, 8192), exercise.ledger(111, 8192))

    def test_distinct_prose_and_stopwatch_boundaries(self):
        with self.assertRaises(ValueError):
            exercise.prose_prompt(b"raise RuntimeError()")
        seen = []

        def serve(body, *, barrier, finish):
            self.assertEqual(finish, "length")
            self.assertNotIn("prediction", body)
            self.assertNotIn("cache_salt", body)
            seen.append(body["messages"][0]["content"])
            barrier.wait()
            return 500, "print " + " ".join(map(str, range(100))), {
                "completion_tokens": 256, "first_text_ms": 25, "last_text_ms": 1025,
                "elapsed_ms": 1250, "draft_mode": 1, "drafted": 230,
            }

        with patch.object(exercise, "timed_request", side_effect=serve):
            result = exercise.generate("test", 1, 2)
        self.assertEqual(len(set(seen)), 2)
        self.assertEqual(result["text_tps"], 510.0)
        self.assertAlmostEqual(result["aggregate_tps"], 409.6)
        self.assertFalse(result["warmup"])
        # The response still being open for usage does not prove simultaneous generation.
        with self.assertRaisesRegex(ValueError, "serialized"):
            exercise.group_metrics([(0, result["clients"][0]), (1050, result["clients"][1])])

    def test_prose_draft_pair_order(self):
        with patch.object(exercise, "generate", return_value={}) as run, patch("builtins.print"):
            exercise.draft_pairs("prompt")
        calls = [c.args for c in run.call_args_list]
        self.assertEqual(len(calls), 28)
        for clients in (1, 2):
            cases = [c for c in calls if c[2] == clients and c[1] > 0]
            self.assertEqual(sum(c[3] for c in cases[::2]), 3)
            for i, (first, second) in enumerate(zip(cases[::2], cases[1::2], strict=True), 1):
                self.assertEqual(first[:3], ("prompt", i, clients))
                self.assertEqual(second, (*first[:3], not first[3]))

    def test_draft_toggle_changes_no_other_request_parameter(self):
        bodies = []

        def serve(body, *, barrier, finish):
            enabled = body.pop("draft")
            bodies.append(body)
            return 500, "print " + " ".join(map(str, range(100))), {
                "completion_tokens": 256, "first_text_ms": 25, "last_text_ms": 1025,
                "elapsed_ms": 1250, "draft_mode": int(enabled), "drafted": 120 * int(enabled),
            }

        with patch.object(exercise, "timed_request", side_effect=serve):
            exercise.generate("prompt", 1, 1, True)
            exercise.generate("prompt", 1, 1, False)
        self.assertEqual(bodies[0], bodies[1])

    def test_cross_prompts_change_only_concurrency(self):
        calls = []

        def serve(body, *, barrier, finish):
            enabled = body.pop("draft")
            calls.append((barrier.parties, enabled, body["messages"][0]["content"]))
            return 500, "print " + " ".join(map(str, range(100))), {
                "completion_tokens": 256, "first_text_ms": 25, "last_text_ms": 1025,
                "elapsed_ms": 1250, "draft_mode": int(enabled), "drafted": 120 * int(enabled),
            }

        with patch.object(exercise, "timed_request", side_effect=serve), patch("builtins.print"):
            exercise.draft_cross("prompt")
        expected = [(3 - n, mode, "prompt" + exercise.prose_suffix(rep, n, i))
                    for n in (1, 2) for rep in range(1, 7) for i in range(n) for mode in (True, False)]
        self.assertCountEqual(calls, expected)
        self.assertEqual(len(set(calls)), 36)

    def test_frozen_queue(self):
        spec = campaign.definition("leader", "synthetic", "a" * 40, {})
        self.assertEqual(spec["options"]["backend"], {"warm": True, "slots": 1, "apply_diff": False})
        self.assertEqual(spec["options"]["allowed_paths"], [])
        expected = [(seed, bench.ARMS[int(idx)]) for seed, order in zip(bench.SEEDS, bench.ORDERS) for idx in order]
        trials = [(c["seed"], c["candidate_id"]) for c in spec["candidates"]]
        self.assertEqual(expected, trials)
        self.assertFalse({seed for seed, _ in trials} & set(bench.HOLDOUT))
