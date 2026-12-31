import contextlib
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zlib

import client
import node
import spark
import transport

HOSTS = ("spark-a", "spark-b")
PROGRAMS = [hashlib.sha256(host.encode()).hexdigest() for host in HOSTS]


def node_info(i):
    return dict(home="/home/operator", ip=f"192.0.2.{i + 1}", key=True, free_gib=950,
                network=["nic", "hca", 3], seal=str(i) * 64)


class Transport(unittest.TestCase):
    def test_isolated_guest_packet_imports_every_dependency(self):
        for action, modules in (
            ("status", ""), ("install", ""), ("check", "rank_runtime collective"),
            ("pack", "pack_tables"), ("prepare", "rank_runtime stage pack_tables check_rank"),
            ("build", "bundle engine_config offline sources stage rank_runtime"),
        ):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as directory:
                data = spark.packet(HOSTS[0], action, [])
                self.assertEqual(int.from_bytes(data[:4], "big"), len(data) - 4)
                plain = zlib.decompress(data[4:])
                self.assertLess(len(data), len(plain) // 2)
                files = json.loads(plain)[3]
                self.assertNotIn("local.toml", files)
                self.assertNotIn("spark.py", files)
                if action in ("build", "pack", "prepare"):
                    self.assertEqual(files["weights.lock.json"].encode(), node.WEIGHTS.read_bytes())
                else:
                    self.assertNotIn("weights.lock.json", files)
                if action == "build":
                    for name in ("runtime.lock.json", "nccl_ports.py", "planner.patch", "build.sh",
                                 "build_nccl.sh", "prepare_aot.sh", "finish_assets.sh"):
                        self.assertIn(name, files)
                # Import the deferred modules from the extracted frame in a fresh interpreter.
                imports = ", ".join(["rank_unit", *modules.split()])
                probe = f"import {imports}; print(node.rank_unit.UNIT)"
                boot = spark.BOOT.replace("node.dispatch(host,action,args)", probe)
                p = subprocess.check_output([sys.executable, "-I", "-B", "-S", "-c", boot], input=data,
                                            env={**os.environ, "HOME": directory})
                self.assertEqual(p.strip().decode(), spark.rank_unit.UNIT)
                self.assertFalse(list(Path(directory).iterdir()))

    def test_control_packets_exclude_build_inputs_and_only_leader_uses_client(self):
        core = {"node.py", "rank_unit.py", "release.py"}
        for action in ("status", "install", "send", "receive", "watch", "bench", "snapshot", "before_stop", "warmup"):
            for i, host in enumerate(HOSTS):
                if i and action == "warmup":
                    continue
                args = [i == 0] if action in ("watch", "bench", "snapshot", "before_stop") else []
                with self.subTest(host=host, action=action):
                    data = spark.packet(host, action, args)
                    files = json.loads(zlib.decompress(data[4:]))[3]
                    client = i == 0 and action in ("watch", "bench", "snapshot", "before_stop", "warmup")
                    self.assertEqual(set(files), core | {"client.py"} if client else core)

    def test_release_stream_starts_after_recipe(self):
        tail = b"\x00\xff\n?" * 4096
        data = spark.packet(HOSTS[1], "receive", [])
        boot = spark.BOOT.replace("node.dispatch(host,action,args)",
                                  "sys.stdout.buffer.write(sys.stdin.buffer.read())")
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.check_output([sys.executable, "-I", "-B", "-c", boot], input=data + tail,
                                             env={**os.environ, "HOME": directory})
            self.assertEqual(result, tail)
            self.assertFalse(list(Path(directory).iterdir()))

    def test_invalid_recipe_is_rejected_before_extraction(self):
        frame = spark.packet(HOSTS[0], "status", [])[4:]
        big = zlib.compress(b" " * (1 << 20) + b"[]")
        # Exercise the wire limit and the decoded limit independently.
        for raw in (b"", b"\0" * 3, b"\0" * 4, (1 << 20).to_bytes(4, "big"),
                    len(frame).to_bytes(4, "big") + frame[:-1],
                    len(frame).to_bytes(4, "big") + frame[:-1] + bytes([frame[-1] ^ 1]),
                    (len(frame) + 1).to_bytes(4, "big") + frame,
                    (len(frame) * 2).to_bytes(4, "big") + frame * 2,
                    len(big).to_bytes(4, "big") + big):
            with self.subTest(size=len(raw)), tempfile.TemporaryDirectory() as directory:
                result = subprocess.run([sys.executable, "-I", "-B", "-c", spark.BOOT], input=raw,
                                        env={**os.environ, "HOME": directory}, capture_output=True, timeout=5)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(result.stderr.strip(), (b"invalid recipe size", b"invalid compressed recipe",
                                                      b"incomplete or oversized recipe"))
                self.assertFalse(list(Path(directory).iterdir()))

    def test_shell_entry_points(self):
        hints = {"prepare": "local.toml", "start": "32K", "stop": "idle"}
        for name, hint in hints.items():
            cmd = spark.HERE.parent / (name + ".sh")
            help_text = subprocess.check_output([cmd, "--help"], cwd=spark.HERE, text=True)
            self.assertIn(f"./{name}.sh", help_text)
            self.assertIn(hint, help_text)
            self.assertNotIn("spark.py", help_text)

    def test_repeat_is_bench_only(self):
        for args in (["status", "--repeat", "3"], ["bench", "--repeat", "2"],
                     ["status", "--compare", "a", "b", "c", "d"]):
            run = subprocess.run([spark.HERE.parent / "start.sh", *args], capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn("--repeat", run.stderr)

    def test_ssh_quoting_and_noninteractive_sudo(self):
        with mock.patch("spark.sys.stdin.isatty", return_value=False), mock.patch("spark.subprocess.run") as run:
            spark.admin(HOSTS[0], "program", "exact quote ' and\nnewline")
            cmd = run.call_args.args[0]
            self.assertEqual(shlex.split(cmd[-1]), ["/usr/bin/sudo", "-n", "--", "program",
                                                    "exact quote ' and\nnewline"])
            self.assertIn("ForwardAgent=no", cmd)

    def test_settings(self):
        self.assertEqual(spark.settings(spark.HERE / "local.example.toml"), (HOSTS, ""))
        for cfg in ('leader="aa"\nfollower="aa"', 'leader="-O"\nfollower="ok"',
                    'leader="aa"\nfollower="bb"\nunknown=1'):
            with self.assertRaises(ValueError):
                spark.settings(mock.Mock(read_text=lambda: cfg))

    def test_systemd_absent_and_unreachable_are_different(self):
        with mock.patch("node.subprocess.run", return_value=subprocess.CompletedProcess(
                [], 4, "LoadState=not-found\n")):
            self.assertIsNone(node.status())
        with mock.patch("node.subprocess.run", return_value=subprocess.CompletedProcess([], 1, "")):
            with self.assertRaises(subprocess.CalledProcessError):
                node.status()

    def test_program_check_hashes_installed_bytes(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(node, "ROOT", Path(directory).resolve()):
            digest = hashlib.sha256(b"launch").hexdigest()
            path = node.ROOT / "runtime" / ("serve-" + digest + ".py")
            path.parent.mkdir()
            path.write_bytes(b"launch")
            path.chmod(0o600)
            self.assertEqual(node.program_hash(digest), digest)
            path.write_bytes(b"changed")
            self.assertEqual(node.program_hash(digest), hashlib.sha256(b"changed").hexdigest())
            path.write_bytes(bytes(100000))
            with self.assertRaisesRegex(ValueError, "too large"):
                node.program_hash(digest)

    def test_runtime_checks_follow_first_forward(self):
        def journal(*events):
            return "\n".join("tf1214 " + json.dumps({"event": tag}) for tag in events)

        boot = ("native-ib", "native-adapter", "tp-roce", "roce-gid", "buffers", "engram-sharded")
        self.assertEqual(node.runtime_checks(journal(*boot)), dict(roce=True, engram=False, engram_uring=False))
        self.assertEqual(node.runtime_checks(journal("engram-uring")), dict(roce=False, engram=True, engram_uring=True))
        good = (*boot, "prefill-4k-workspace")
        self.assertEqual(node.runtime_checks(journal(*good))["prefill"], "4k")
        self.assertEqual(node.runtime_checks(journal(*good, "prefill-4k-fallback"))["prefill"], "fallback")
        for reads, confirmed in ((("engram-read",), False), (("engram-uring",), True),
                                 (("engram-uring", "engram-read"), False)):
            self.assertEqual(node.runtime_checks(journal(*boot, *reads)),
                             dict(roce=True, engram=True, engram_uring=confirmed))

    def test_chat_must_match(self):
        response = dict(model=client.MODEL, choices=[dict(message=dict(content="42"), finish_reason="stop")],
                        usage=dict(prompt_tokens=10, completion_tokens=2))
        with mock.patch("client.api", return_value=response):
            self.assertTrue(client.ask("example", "42")["correct"])
            with self.assertRaises(ValueError):
                client.ask("example", "41")

    def test_stream_timing_starts_on_text(self):
        def event(**val):
            return b"data: " + json.dumps({"choices": [], **val}).encode()

        def delta(text=None, stop=None):
            return event(choices=[dict(index=0, delta=dict(content=text), finish_reason=stop)])

        def usage(cache=0, seconds=10, reasoning=0, total=32808):
            return event(usage=dict(prompt_tokens=32800, completion_tokens=8, total_tokens=total,
                                    completion_tokens_details=dict(reasoning_tokens=reasoning),
                                    prompt_tokens_details=dict(cached_tokens=cache)),
                         tensorfold=dict(prefill_seconds=seconds))

        chunks = [b": waiting", delta(), b"", delta("test"), delta("seal"), delta(stop="stop")]
        done = b"data: [DONE]"
        with mock.patch("client.time.monotonic", side_effect=[11, 11.2]):
            stats = client.read_seal(chunks + [usage(), done], "testseal", 32800, 1)
        self.assertEqual(stats, dict(correct=True, prompt_tokens=32800, output_tokens=8, first_text_ms=10000,
                                     prefill_tokens_per_s=3280, total_ms=10200))
        for tail in ([usage()], [done], [usage(1), done], [usage(seconds=0), done], [usage(), usage(), done],
                     [usage(reasoning=1), done], [usage(total=32800), done], [usage(cache=False), done],
                     [event(model="other"), usage(), done]):
            with self.assertRaises(ValueError):
                client.read_seal(chunks + tail, "testseal", 32800, 1)
        with self.assertRaises(ValueError):
            client.read_seal(chunks + [usage(), done], "wrong", 32800, 1)
        for key in ("reasoning_content", "tool_calls"):
            extra = event(choices=[dict(index=0, delta={key: "hidden"})])
            with self.assertRaises(ValueError):
                client.read_seal([extra] + chunks + [usage(), done], "testseal", 32800, 1)

    def test_quick_bench_starts_with_the_calibrated_prompt(self):
        with mock.patch("client.api", side_effect=[{"count": 32849}, {"correct": True}]) as api:
            client.bench()
        check, generate = api.call_args_list
        self.assertEqual([check.args[0], generate.args[0]], ["/v1/tokenize", "/v1/chat/completions"])
        expected, answer = client.lookup(101, 2374, paired=False)
        self.assertEqual(check.args[1]["messages"], expected["messages"])
        self.assertEqual(generate.args[1], expected)
        self.assertEqual(generate.kwargs["seal"], (answer, 32849))

    def test_bench_uses_tokenizer_before_generation(self):
        with mock.patch("client.api", side_effect=[{"count": 28000}, {"count": 32806}, {"correct": True}]) as api:
            self.assertTrue(client.bench()["correct"])
        self.assertEqual([c.args[0] for c in api.call_args_list],
                         ["/v1/tokenize", "/v1/tokenize", "/v1/chat/completions"])
        seal, tokens = api.call_args.kwargs["seal"]
        self.assertEqual(api.call_args.args[1]["messages"][0]["content"].count(seal), 1)
        self.assertEqual(tokens, 32806)
        with mock.patch("client.api", return_value={"count": 1}), self.assertRaises(ValueError):
            client.bench()

    def test_paired_inputs_are_fixed(self):
        output = subprocess.check_output([sys.executable, "-I", "-B", client.__file__, "--export-lookups"])
        fixtures = [json.loads(line) for line in output.splitlines()]
        self.assertEqual(len(fixtures), 6)
        digest = hashlib.sha256()
        for index, seed in enumerate((11, 19, 23, 31, 37, 47)):
            with mock.patch("client.api", side_effect=[{"count": 32800}, {"correct": True}]) as api:
                self.assertEqual(client.bench(index)["seed"], seed)
            payload = api.call_args.args[1]
            self.assertEqual(payload["seed"], seed)
            self.assertEqual(fixtures[index], {"request": payload, "expected": api.call_args.kwargs["seal"][0]})
            for value in (payload["messages"][0]["content"], api.call_args.kwargs["seal"][0]):
                digest.update(hashlib.sha256(value.encode()).hexdigest().encode())
        # Anchor the order, all six prompts and their exact answers to the tokenizer run.
        self.assertEqual(digest.hexdigest(), "11ae8207d08c5bcf7d740cc6d7f2884c2f61478787d4bda4e9e77618b4c5e5fd")
        with mock.patch("client.api", return_value={"count": 28000}) as api, self.assertRaises(ValueError):
            client.bench(0)
        api.assert_called_once()

    def test_health_requires_explicit_idle(self):
        for live, idle in (({}, False), (dict(connections=1, waiting=0), False),
                           (dict(connections=0, waiting=1), False),
                           (dict(connections=False, waiting=0), False),
                           (dict(connections=0, waiting=0.0), False),
                           (dict(connections=0, waiting=0, failure="unhealthy"), False),
                           (dict(connections=0, waiting=0), True)):
            responses = [dict(status="ok", live=live), dict(data=[dict(id=client.MODEL)])]
            with mock.patch("client.api", side_effect=responses):
                self.assertEqual(client.health(), dict(ready=True, idle=idle))


class ReleaseRelay(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.contents = dict(engine=b"binary\n\x00", collectives=b"\xff" * ((1 << 20) + 1), assets=b"!")
        self.items = {k: dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
                      for k, data in self.contents.items()}
        self.data = b"".join(self.contents.values())

    def test_cold_partial_and_cached(self):
        # Launch the real framed workers locally. Substitute only the Spark dispatch
        # (hostname and uid checks) and each worker's home directory.
        def local(host, *args):
            self.assertIn(spark.BOOT, args)
            boot = spark.BOOT.replace("node.dispatch(host,action,args)",
                                      "getattr(node, action + '_releases')(*args)")
            home = self.root / host
            home.mkdir(exist_ok=True)
            return [sys.executable, "-I", "-B", "-c",
                    f"import os\nos.environ['HOME'] = {str(home)!r}\n" + boot]

        leader, follower = [self.root / host / "models/deepseek-1214" for host in HOSTS]
        leader.mkdir(parents=True, mode=0o700)
        with mock.patch.object(node, "ROOT", leader):
            paths = {k: node.archive(k, item) for k, item in self.items.items()}
        for k, path in paths.items():
            path.write_bytes(self.contents[k])
            path.chmod(0o600)
        for missing in (3, 1, 0):
            with self.subTest(missing=missing), mock.patch.object(spark.pair_control, "ssh_command", local):
                with mock.patch.object(spark, "packet", wraps=spark.packet) as packet:
                    spark.relay(HOSTS, self.items)
                self.assertEqual(packet.call_count, 2 if missing else 1)
                targets = {k: follower / path.name for k, path in paths.items()}
                self.assertEqual(set(follower.iterdir()), set(targets.values()))
                for k, path in targets.items():
                    self.assertEqual(path.read_bytes(), self.contents[k])
                    self.assertEqual(path.stat().st_nlink, 1)
                if missing == 3:
                    targets["assets"].unlink()
                    paths["engine"].unlink()
                    paths["collectives"].unlink()

    def test_uncommitted_or_corrupt_batch_leaves_no_archives(self):
        for stream in (self.data[:-1], self.data, self.data + b"!x", self.data + b"?!",
                       self.data[:-1] + b"z!", b"z" + self.data[1:] + b"!"):
            with mock.patch.object(node, "ROOT", self.root), contextlib.redirect_stdout(io.StringIO()), \
                    mock.patch.object(sys, "stdin", io.TextIOWrapper(io.BytesIO(stream))):
                with self.assertRaises(ValueError):
                    node.receive_releases(self.items)
            self.assertEqual(list(self.root.iterdir()), [])

    def test_bad_cached_copy_stops_before_request(self):
        with mock.patch.object(node, "ROOT", self.root), contextlib.redirect_stdout(io.StringIO()) as reply:
            dest = node.archive("assets", self.items["assets"])
            dest.write_bytes(b"?")
            dest.chmod(0o600)
            with self.assertRaisesRegex(ValueError, "cached release"):
                node.receive_releases(self.items)
            self.assertEqual(reply.getvalue(), "")
            self.assertEqual(dest.read_bytes(), b"?")

    def test_invalid_size_cannot_start_a_route(self):
        with mock.patch.object(spark.pair_control, "rank_process") as worker:
            for size in (True, -1, 0, 3.0, 2 << 30):
                with self.subTest(size=size), self.assertRaisesRegex(ValueError, "runtime archives"):
                    spark.relay(HOSTS, {**self.items, "assets": dict(bytes=size)})
            worker.assert_not_called()

    def test_controller_rejects_invalid_requests_and_broken_streams(self):
        for request in (["unknown"], ["engine", "engine"], ["assets", "engine"], "engine", None):
            with self.subTest(request=request), self.assertRaisesRegex(ValueError, "release request"):
                self.simulate(request)
        for payload, code in ((self.data[:-1], 0), (self.data + b"!", 0), (self.data, 1)):
            with self.subTest(size=len(payload), code=code), self.assertRaises(ValueError):
                self.simulate(list(self.items), payload, code)
        for reply, code in ((b"", 0), (b"1\n", 0), (b"true\nx", 0), (b"true\n", 1)):
            with self.subTest(reply=reply, code=code), self.assertRaises(ValueError):
                self.simulate([], reply=reply, receiver=code)

    def simulate(self, request, payload=None, sender=0, reply=b"true\n", receiver=0):
        @contextlib.contextmanager
        def worker(host, *args, **kwargs):
            if host == HOSTS[0]:
                self.assertIsNotNone(payload)
                data, code = payload, sender
            else:
                data, code = json.dumps(request).encode() + b"\n" + reply, receiver
            with io.BytesIO(data) as out, io.BytesIO() as inp:
                stream = mock.Mock(wraps=inp)
                try:
                    yield mock.Mock(stdin=stream, stdout=out, wait=lambda *args: code)
                finally:
                    if host == HOSTS[1] and payload is not None:
                        self.assertNotIn(mock.call(b"!"), stream.write.call_args_list)

        with mock.patch.object(spark.pair_control, "rank_process", worker):
            spark.relay(HOSTS, self.items)


class Compare(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = [Path(tmp.name) / name for name in ("a0", "b0", "b1", "a1")]
        self.blocks = []
        for i, times in enumerate(((100, 110, 1200), (100, 170, 220), (210, 220, 250), (290, 300, 310))):
            rows = []
            for j, ms in enumerate(times):
                seed, _ = client.LOOKUPS[3 * (i // 2) + j]
                row = dict(seed=seed, first_text_ms=ms, total_ms=ms + 20, correct=True, prompt_tokens=32800 + j)
                if i in (1, 2):
                    row["workspace_rows"] = 4096
                rows.append(row)
            self.blocks.append(dict(samples=rows, first_text_ms=dict(min=times[0], median=times[1], max=times[2])))
            self.save(i)

    def save(self, i):
        self.paths[i].write_text("spark-a active\nspark-b active\nAPI ready\n" + json.dumps(self.blocks[i]) + "\n")

    def test_offline_run_uses_six_samples_and_counts_ties_separately(self):
        cmd = [spark.HERE.parent / "start.sh", "bench", "--compare", *self.paths]
        result = json.loads(subprocess.check_output(cmd, cwd=self.paths[0].parent, text=True))
        self.assertEqual(result, dict(first_text_ms={"A": dict(min=100, median=295, max=1200),
                                                    "B": dict(min=100, median=215, max=250)},
                                      block_order_checked=False, b_reduction_percent=27.12, b_faster_pairs=4, ties=1))
        a0, b0, b1, a1 = self.paths
        self.assertEqual(spark.compare([b0, a0, a1, b1])["b_reduction_percent"], -37.21)

    def stamp(self):
        for i, block in enumerate(self.blocks):
            block.update(started_us=10 * i + 1, finished_us=10 * i + 9)
            self.save(i)

    def test_arcflash_workspace_must_match_across_both_blocks_of_a_profile(self):
        for i, width in enumerate((4096, 8064, 8064, 4096)):
            for row in self.blocks[i]["samples"]:
                row["workspace_rows"] = width
        self.stamp()
        self.assertEqual(spark.compare(self.paths)["b_faster_pairs"], 4)

        for width in (4096, 8064.0, None):
            with self.subTest(width=width):
                for row in self.blocks[2]["samples"]:
                    if width is None:
                        del row["workspace_rows"]
                    else:
                        row["workspace_rows"] = width
                self.save(2)
                with self.assertRaisesRegex(ValueError, "workspace"):
                    spark.compare(self.paths)

    def test_rejects_consistently_unsupported_workspace(self):
        for i in (1, 2):
            for row in self.blocks[i]["samples"]:
                row["workspace_rows"] = 8192
            self.save(i)
        with self.assertRaisesRegex(ValueError, "workspace"):
            spark.compare(self.paths)

    def test_only_chronological_order_passes_with_identical_workspaces(self):
        for block in self.blocks:
            for row in block["samples"]:
                row["workspace_rows"] = 4096
        self.stamp()
        for order in itertools.permutations(range(4)):
            with self.subTest(order=order):
                paths = [self.paths[i] for i in order]
                if paths == self.paths:
                    result = spark.compare(paths)
                    self.assertIs(result["block_order_checked"], True)
                    self.assertEqual(result["b_reduction_percent"], 27.12)
                else:
                    with self.assertRaises(ValueError):
                        spark.compare(paths)

    def test_rejects_incomplete_or_overlapping_intervals(self):
        self.stamp()
        with mock.patch.dict(self.blocks[0], {"started_us": True}):
            self.save(0)
            with self.assertRaisesRegex(ValueError, "run order"):
                spark.compare(self.paths)
        self.save(0)
        for key, value in (("started_us", 8), ("started_us", 9), ("started_us", 19),
                           ("finished_us", 10), ("finished_us", 21), ("started_us", 11.0),
                           ("finished_us", None)):
            with self.subTest(key=key, value=value), mock.patch.dict(self.blocks[1], {key: value}):
                self.save(1)
                with self.assertRaisesRegex(ValueError, "run order"):
                    spark.compare(self.paths)
        for key in ("started_us", "finished_us"):
            del self.blocks[1][key]
            self.save(1)
            with self.assertRaisesRegex(ValueError, "run order"):
                spark.compare(self.paths)

    def test_rejects_mismatched_or_incomplete_runs(self):
        a0, b0, b1, a1 = self.paths
        for group in ([a0, a0, b1, a1], [a0, b1, b0, a1], [a0, b0, a1, b1]):
            with self.assertRaises(ValueError):
                spark.compare(group)
        row = self.blocks[1]["samples"][0]
        for field, value in (("seed", 19), ("correct", 1), ("prompt_tokens", 32801), ("total_ms", 80),
                             ("first_text_ms", 0), ("first_text_ms", 99), ("workspace_rows", 2048)):
            with self.subTest(field=field), mock.patch.dict(row, {field: value}):
                self.save(1)
                with self.assertRaises(ValueError):
                    spark.compare(self.paths)
        self.save(1)
        for bad in ("API ready\n", b1.read_text() * 2, " " * 16384 + "\n" + b1.read_text()):
            b1.write_text(bad)
            with self.assertRaises(ValueError):
                spark.compare(self.paths)


class TwoSparks(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        directory = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        stack.enter_context(mock.patch("spark.STATE", directory))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.events, self.units = [], [None, None]
        self.nodes = [node_info(0), node_info(1)]
        self.faults = {}
        self.warmup_fault = None
        self.warming = 0
        self.watch = stack.enter_context(mock.patch("spark.pair_control.ssh_command", side_effect=self.watch_command))
        self.idle = True
        self.roce = [True, True]
        self.engram = [False, False]
        self.after_inference = [True, True]
        stack.enter_context(mock.patch("spark.call", side_effect=self.call))
        self.admin = stack.enter_context(mock.patch("spark.admin", side_effect=self.sudo))
        self.direct = stack.enter_context(mock.patch("spark.ssh_command", side_effect=self.validate_host))
        self.relay = stack.enter_context(mock.patch("spark.relay"))
        self.key = stack.enter_context(mock.patch("spark.rank_key.create"))
        self.copy = stack.enter_context(mock.patch("spark.pair_control.run_pair"))
        stack.enter_context(mock.patch("spark.transfer.prepare", return_value=b"worker"))

    def validate_host(self, host, *args):
        self.assertEqual(args, ("true",))
        return transport.ssh_command(host, *args)

    def call(self, host, action, *args):
        i = HOSTS.index(host)
        self.events.append((host, action))
        if action == "check":
            if self.units[i]:
                raise ValueError("already running")
            self.assertEqual(args[1], i == 0)
            if args[2] is not None:
                self.assertEqual(args[2], PROGRAMS[i])
                return {"program": PROGRAMS[i], **self.nodes[i]}
            return self.nodes[i]
        if action == "build":
            flags = {"TF_DSV41_PF_4K": "1"} if args == (True,) else {}
            return dict(flags=flags, releases={k: dict(sha256="a" * 64, bytes=100) for k in node.KINDS})
        if action == "pack":
            return [[dict(name=f"engram-l{layer}-r{rank}of2.bin", sha256="c" * 64)
                     for layer in (1, 14)] for rank in (0, 1)]
        if action == "status":
            return self.proof(i) if args == (True,) else self.units[i]
        self.assertEqual(action, "install")

    def proof(self, i):
        if self.units[i]:
            return dict(self.units[i], roce=self.roce[i], engram=self.engram[i], engram_uring=i == 0)

    def sudo(self, host, binary, *args):
        i = HOSTS.index(host)
        if binary.endswith("systemd-run"):
            self.assertEqual(args[-1], PROGRAMS[i])
            self.units[i] = dict(digest=args[-1], Description=args[0].split("=", 1)[1], ActiveState="active",
                                 LoadState="loaded", InvocationID=str(i + 1) * 32, MainPID=str(i + 10))
            self.events.append((host, "start"))
        else:
            self.assertEqual(args, ("stop", spark.rank_unit.UNIT))
            self.units[i] = None
            self.events.append((host, "stop"))

    def watch_command(self, host, *args):
        self.assertIn(args[2], ("1815s", "135s", "7215s", "160s"))
        self.assertEqual(args, ("/usr/bin/timeout", "--kill-after=12s", args[2],
                                "/usr/bin/python3", "-I", "-B", "-c", spark.BOOT, host))
        rank = HOSTS.index(host)
        fault = self.faults.get(host)
        unit = None if fault == "missing" else self.units[rank]
        if args[2] == "160s":
            self.assertEqual(rank, 0)
            fault = self.warmup_fault
            self.events.append((host, "smoke"))
            self.engram = list(self.after_inference)
            proof = self.proof(rank)
        else:
            proof = self.call(host, "status", True)
        if fault == "replaced":
            proof["InvocationID"] = "c" * 32

        # Exercise the real pipes, packet, watch loop and controller with
        # local workers. Stand in for systemd and the leader's loopback API.
        fixture = f"""    import node
    assert host == {host!r}
    timeouts = {{"prepare": "7215s", "snapshot": "135s", "before_stop": "135s", "warmup": "160s"}}
    assert {args[2]!r} == timeouts.get(action, "1815s")
    if action == "warmup":
        assert not args and {rank} == 0
    elif action != "prepare":
        assert args[0] is {rank == 0!r}
    node.socket.gethostname = lambda: host
    node.os.getuid = node.os.getgid = lambda: 1000
    node.pwd.getpwuid = lambda uid: node.SimpleNamespace(pw_dir=str(Path.home()))
    node.status = lambda prove=False: {proof!r} if prove else {unit!r}
    if action == "prepare":
        def local(root, plan, files):
            assert plan["host"] == host and plan["rank"] == {rank}
            assert all(item["name"].endswith("-r{rank}of2.bin") for item in files)
            if {fault!r} == "meet":
                import time
                (Path.home() / host).touch()
                end = time.monotonic() + 5
                while not (Path.home() / {HOSTS[1-rank]!r}).exists():
                    assert time.monotonic() < end
                    time.sleep(0.01)
            if {fault!r} == "swap":
                plan["rank"] = {1-rank}
            return host.encode(), dict(files=8, sha256=("c" if {fault!r} == "assets" else "b") * 64)
        node.rank_unit.prepare_local = local
        node.rank_unit.publish = lambda *args: None
    elif action == "warmup":
        import client
        def ask(prompt, expected):
            assert "17 + 25" in prompt and expected == "42"
            return dict(correct="false" if {fault!r} == "bad-answer" else True)
        client.ask = ask
    elif args[0]:
        import client
        checks = iter([False] * {self.warming} + [True])
        client.health = lambda: dict(ready=next(checks), idle={self.idle})
    if action == "snapshot" and args[0]:
        def summary():
            (Path.home() / "health.check").touch(exist_ok=False)
            return dict(ready=not {self.warming}, idle={self.idle}) if {fault!r} != "bad-health" else dict(ready=True)
        client.health = summary
    if action == "before_stop":
        original = {unit!r}
        updated = dict(original, MainPID="999") if {fault!r} == "changed" else original
        observations = iter((original, updated))
        def inspect(prove=False):
            assert not prove
            return next(observations)
        node.status = inspect
        if args[0]:
            def idle():
                (Path.home() / "stop.health").touch()
                return dict(ready={fault!r} != "warming", idle=1 if {fault!r} == "bad-health" else {self.idle})
            client.health = idle
    if action == "bench":
        log = Path.home() / (host + ".checks")
        log.write_text("")
        fault = {fault!r}
        def trace(event):
            with log.open("a") as out:
                print(event, file=out)
        def prove(journal):
            assert journal is True
            trace("status")
            result = {proof!r}
            if fault == "changed" and log.read_text().count("status") == 2:
                result["MainPID"] = "999"
            return result
        node.status = prove
        if args[0]:
            def health():
                trace("health")
                return dict(ready=True, idle={self.idle} and not (fault == "busy" and log.read_text().count("lookup") == 2))
            def bench(i):
                trace("lookup")
                if fault == "timeout":
                    import signal
                    signal.raise_signal(signal.SIGALRM)
                if i is None:
                    return dict(correct=fault != "wrong-warmup", first_text_ms=900)
                seed = 0 if fault == "seed" else client.LOOKUPS[i][0]
                return dict(correct=True, first_text_ms=(30, 10, 20, 40, 50, 60)[i], seed=seed)
            client.bench, client.health = bench, health
"""
        entry = {"partial": "sys.stdout.write('[')", "sequence": "print('[1, null, null]')"}
        tail = {"exit": "raise SystemExit(1)", "extra": "print('extra')"}
        code = spark.BOOT.replace("    import node\n", fixture)
        if fault in entry:
            code = code.replace("node.dispatch(host,action,args)", entry[fault])
        home = f"import os\nos.environ['HOME'] = {str(spark.STATE)!r}\n"
        return [sys.executable, "-I", "-B", "-c", home + code + "\n" + tail.get(fault, "")]

    def test_status_uses_only_two_connections_and_reports_idle(self):
        spark.prepare(HOSTS, "", False)
        spark.start(HOSTS, "")
        for self.warming, self.idle, detail in ((0, True, "ready, idle"), (0, False, "ready, idle unconfirmed"),
                                               (1, False, "warming or unavailable")):
            self.watch.reset_mock()
            with contextlib.redirect_stdout(io.StringIO()) as log:
                spark.status(HOSTS, False)
            self.direct.assert_not_called()
            self.assertEqual([c.args[0] for c in self.watch.call_args_list], list(HOSTS))
            self.assertEqual(log.getvalue().splitlines()[-1], "API " + detail)
            (spark.STATE / "health.check").unlink()

    def test_status_skips_api_for_an_incomplete_pair(self):
        spark.prepare(HOSTS, "", False)
        with contextlib.redirect_stdout(io.StringIO()) as log:
            spark.status(HOSTS, False)
        self.assertEqual(log.getvalue(), "spark-a stopped\nspark-b stopped\n")
        spark.start(HOSTS, "")
        self.engram[1] = False
        with contextlib.redirect_stdout(io.StringIO()) as log:
            spark.status(HOSTS, False)
        self.assertIn("spark-b waiting for Engram reads", log.getvalue())
        self.assertNotIn("API", log.getvalue())
        self.assertFalse((spark.STATE / "health.check").exists())

    def test_status_rejects_partial_or_untrusted_results(self):
        spark.prepare(HOSTS, "", False)
        spark.start(HOSTS, "")
        for rank, fault, reason in ((1, "replaced", "replaced"), (0, "partial", "incomplete"),
                                    (0, "bad-health", "pair health"), (1, "extra", "channel failed"),
                                    (0, "exit", "channel failed")):
            with self.subTest(fault=fault), contextlib.redirect_stdout(io.StringIO()) as log:
                self.faults = {HOSTS[rank]: fault}
                with self.assertRaisesRegex(ValueError, reason):
                    spark.status(HOSTS, False)
                self.assertEqual(log.getvalue(), "")
                check = spark.STATE / "health.check"
                if fault in ("replaced", "partial"):
                    self.assertFalse(check.exists())
                check.unlink(missing_ok=True)
                self.assertFalse(any(p.is_dir() for p in spark.STATE.iterdir()))

    def test_two_watch_channels_and_one_warmup_channel_regardless_of_load_time(self):
        spark.prepare(HOSTS, "", False)
        self.watch.reset_mock()
        self.warming = 20
        samples = []
        timestamps = iter((10.0, 214.23))

        def sample():
            samples.append(self.events[-1])
            return next(timestamps)

        log = io.StringIO()
        with mock.patch("spark.time", spec=["sleep", "monotonic"]) as clock, contextlib.redirect_stdout(log):
            clock.monotonic.side_effect = sample
            spark.start(HOSTS, "")
        self.assertEqual(samples, [(HOSTS[1], "status"), (HOSTS[0], "smoke")])
        self.assertIn("Warmup passed 204.2 s after follower start.", log.getvalue())
        self.assertEqual(clock.sleep.call_args_list, [mock.call(10)] * 20)
        self.assertEqual([c.args[0] for c in self.watch.call_args_list], [*HOSTS, HOSTS[0]])
        self.assertEqual(self.events.count((HOSTS[0], "smoke")), 1)
        self.assertEqual(sorted(p.name for p in spark.STATE.iterdir()), ["active.json", "pair.json"])

    def test_timeout_stops_both_checks_before_smoke(self):
        spark.prepare(HOSTS, "", False)
        self.watch.reset_mock()
        self.warming = 1
        previous = signal.getsignal(signal.SIGALRM)

        def expire(_seconds):
            signal.getsignal(signal.SIGALRM)(signal.SIGALRM, None)

        with mock.patch("spark.time", sleep=expire), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(TimeoutError, "timed out"):
                spark.start(HOSTS, "")
        self.assertEqual(signal.getsignal(signal.SIGALRM), previous)
        self.assertNotIn((HOSTS[0], "smoke"), self.events)
        self.assertEqual(self.watch.call_count, 2)
        spark.stop(HOSTS)

    def test_failure_on_either_channel_prevents_first_prompt(self):
        spark.prepare(HOSTS, "", False)
        for host in HOSTS:
            for fault, reason in (("partial", "incomplete"), ("sequence", "out-of-order"),
                                  ("missing", "unrecognized service"), ("replaced", "replaced"),
                                  ("exit", "channel failed"), ("extra", "channel failed")):
                with self.subTest(host=host, fault=fault):
                    self.faults = {host: fault}
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaisesRegex(ValueError, reason):
                        spark.start(HOSTS, "")
                    self.assertNotIn((HOSTS[0], "smoke"), self.events)
                    self.assertFalse(any(p.is_dir() for p in spark.STATE.iterdir()))
                    self.faults.clear()
                    spark.stop(HOSTS)

    def test_open_tables_on_first_inference(self):
        spark.prepare(HOSTS, "", False)
        self.events.clear()
        spark.start(HOSTS, "")
        # The leader now reads its own proof on the warmup channel. Only
        # the follower requires a new status connection after the prompt.
        self.assertEqual(self.events[-4:], [(HOSTS[0], "status"), (HOSTS[1], "status"),
                                           (HOSTS[0], "smoke"), (HOSTS[1], "status")])
        self.assertEqual(self.events.count((HOSTS[0], "smoke")), 1)

    def test_opt_in_benchmark_requires_both_workspaces(self):
        spark.prepare(HOSTS, "", False, prefill_4k=True)
        spark.start(HOSTS, "")
        with self.assertRaisesRegex(ValueError, "4K workspace"):
            spark.status(HOSTS, True)
        self.units[0]["prefill"] = "4k"
        with self.assertRaisesRegex(ValueError, "spark-b has no 4K workspace"):
            spark.status(HOSTS, True)
        with contextlib.redirect_stdout(io.StringIO()) as log:
            spark.status(HOSTS, False)
        self.assertIn("spark-a active, 4K workspace ready, Engram via io_uring", log.getvalue())
        self.assertIn("spark-b active, 4K workspace pending, Engram reader unconfirmed", log.getvalue())
        self.units[1]["prefill"] = "4k"
        with contextlib.redirect_stdout(io.StringIO()) as log:
            spark.status(HOSTS, True)
        self.assertEqual(json.loads(log.getvalue().splitlines()[-1])["workspace_rows"], 4096)
        self.units[1]["prefill"] = "fallback"
        with self.assertRaisesRegex(ValueError, "idle, verified"):
            spark.status(HOSTS, True)
        spark.stop(HOSTS)

    def test_blocks_reproduce_the_full_series(self):
        previous = os.umask(0o077)
        self.addCleanup(os.umask, previous)
        spark.prepare(HOSTS, "", False)
        spark.start(HOSTS, "")
        (spark.STATE / "local.toml").write_text('leader = "spark-a"\nfollower = "spark-b"\n')

        (spark.STATE / "scripts").symlink_to(spark.HERE, target_is_directory=True)

        def run(*options):
            self.watch.reset_mock()
            with mock.patch("spark.HERE", spark.STATE / "scripts"), contextlib.redirect_stdout(io.StringIO()) as log:
                with mock.patch.object(sys, "argv", ["spark.py", "start", "bench", *options]):
                    spark.main()
            result = json.loads(log.getvalue().splitlines()[-1])
            self.assert_series(len(result["samples"]) + int("--warmup" in options))
            return result

        first = run("--block", "0")
        last = run("--block", "1")
        repeated = run("--repeat", "3")
        for block in (first, last, repeated):
            self.assertLess(block["started_us"], block["finished_us"])
        self.assertEqual(first["samples"], repeated["samples"])
        self.assertEqual(first["first_text_ms"], repeated["first_text_ms"])
        self.assertEqual(last["first_text_ms"], dict(min=40, median=50, max=60))
        full = run("--repeat", "6")
        self.assertEqual(first["samples"] + last["samples"], full["samples"])
        for expected, options in ((first, ["--block", "0"]), (last, ["--block", "1"]), (full, ["--repeat", "6"])):
            warmed = run("--warmup", *options)
            self.assertNotIn("warmup", expected)
            self.assertEqual(warmed["warmup"], dict(correct=True, first_text_ms=900))
            self.assertEqual(warmed["samples"], expected["samples"])
            self.assertEqual(warmed["first_text_ms"], expected["first_text_ms"])

    def test_warmup_requires_a_live_series_before_reading_settings(self):
        previous = os.umask(0o077)
        self.addCleanup(os.umask, previous)
        for args in (["bench"], ["status"], ["restart", "--repeat", "6"], ["bench", "--compare", "a", "b", "c", "d"]):
            argv = ["spark.py", "start", *args, "--warmup"]
            with mock.patch.object(sys, "argv", argv), mock.patch("spark.settings") as settings:
                with contextlib.redirect_stderr(io.StringIO()) as log, self.assertRaises(SystemExit) as error:
                    spark.main()
            self.assertEqual(error.exception.code, 2)
            self.assertIn("--warmup", log.getvalue())
            settings.assert_not_called()

    def test_warmup_rechecks_both_ranks_before_releasing_seeded_lookups(self):
        spark.prepare(HOSTS, "", False, prefill_4k=True)
        spark.start(HOSTS, "")
        self.units[0]["prefill"] = "4k"
        for rank, fault, reason in ((0, "wrong-warmup", "incorrect"), (1, "changed", "replaced"),
                                    (1, None, "spark-b has no 4K workspace")):
            self.faults = {HOSTS[rank]: fault}
            with self.subTest(fault=fault), contextlib.redirect_stdout(io.StringIO()) as log:
                with self.assertRaisesRegex(ValueError, reason):
                    spark.status(HOSTS, True, 3, warmup=True)
                self.assertNotIn("first_text_ms", log.getvalue())
                self.assertEqual((spark.STATE / "spark-a.checks").read_text().splitlines().count("lookup"), 1)
        self.units[1]["prefill"] = "4k"
        self.watch.reset_mock()
        with contextlib.redirect_stdout(io.StringIO()) as log:
            spark.status(HOSTS, True, 3, warmup=True)
        result = json.loads(log.getvalue().splitlines()[-1])
        self.assertEqual(result["warmup"]["workspace_rows"], 4096)
        self.assertEqual([s["workspace_rows"] for s in result["samples"]], [4096] * 3)
        self.assert_series(4)

    def test_block_options_fail_before_settings(self):
        previous = os.umask(0o077)
        self.addCleanup(os.umask, previous)
        for args in (["status", "--block", "0"], ["bench", "--block", "2"],
                     ["bench", "--block", "1", "--repeat", "3"]):
            with mock.patch.object(sys, "argv", ["spark.py", "start", *args]), mock.patch("spark.settings") as settings:
                with contextlib.redirect_stderr(io.StringIO()) as log, self.assertRaises(SystemExit) as error:
                    spark.main()
            self.assertEqual(error.exception.code, 2)
            self.assertIn("--block", log.getvalue())
            settings.assert_not_called()

    def test_series_rechecks_pair_between_requests(self):
        spark.prepare(HOSTS, "", False)
        spark.start(HOSTS, "")
        for count, middle in ((3, 20), (6, 35)):
            self.watch.reset_mock()
            with contextlib.redirect_stdout(io.StringIO()) as log:
                spark.status(HOSTS, True, count)
            result = json.loads(log.getvalue().splitlines()[-1])
            self.assertEqual([s["seed"] for s in result["samples"]], [11, 19, 23, 31, 37, 47][:count])
            self.assertEqual(result["first_text_ms"], dict(min=10, median=middle, max=count * 10))
            self.assert_series(count)

    def assert_series(self, count):
        self.assertEqual([c.args[0] for c in self.watch.call_args_list], list(HOSTS))
        self.assertEqual((spark.STATE / "spark-a.checks").read_text().splitlines(),
                         ["status", "health"] + ["lookup", "status", "health"] * count)
        self.assertEqual((spark.STATE / "spark-b.checks").read_text().splitlines(), ["status"] * (count + 1))

    def test_series_stops_at_first_failure_and_discards_partial_results(self):
        spark.prepare(HOSTS, "", False)
        spark.start(HOSTS, "")
        for i, fault, sent, reason in ((0, "busy", 2, "became busy"), (0, "timeout", 1, "incomplete"),
                                      (0, "seed", 1, "seed"), (1, "changed", 1, "replaced"),
                                      (0, "exit", 3, "channel failed"), (1, "extra", 3, "channel failed")):
            with self.subTest(fault=fault), contextlib.redirect_stdout(io.StringIO()) as log:
                self.faults = {HOSTS[i]: fault}
                with self.assertRaisesRegex(ValueError, reason):
                    spark.status(HOSTS, True, 3)
                self.assertNotIn("first_text_ms", log.getvalue())
                self.assertFalse(any(p.is_dir() for p in spark.STATE.iterdir()))
                self.assertEqual((spark.STATE / "spark-a.checks").read_text().splitlines().count("lookup"), sent)

    def test_benchmark_refuses_partial_start_before_opening_ssh(self):
        spark.save("active.json", dict(hosts=HOSTS, units=[None, ["a" * 32, "18"]]))
        with self.assertRaisesRegex(ValueError, "both recorded"):
            spark.status(HOSTS, True, 3)
        self.watch.assert_not_called()

    def test_benchmark_requires_an_exact_block_and_explicit_request(self):
        for count, warmup in ((1, True), (3, 1), (6, "false")):
            with self.assertRaisesRegex(ValueError, "block"):
                node.benchmark(True, 0, count, warmup)
        for offset, count in ((0, True), (False, 3), (1, 3), (0, 7), (3, 6)):
            with self.assertRaisesRegex(ValueError, "block"):
                node.benchmark(True, offset, count)
        for data in (b"", b"!", b"x"):
            with (mock.patch("node.sys.stdin", buffer=io.BytesIO(data)),
                  mock.patch("node.select.select", return_value=([1], [], [])),
                  mock.patch("node.status", return_value={"ok": True}),
                  mock.patch("client.health", return_value={}),
                  mock.patch("client.bench") as lookup, self.assertRaisesRegex(ValueError, "responding")):
                node.benchmark(True, 0, 3)
            lookup.assert_not_called()


    def test_transport_or_busy_blocks_warmup(self):
        spark.prepare(HOSTS, "", False)
        with contextlib.redirect_stderr(io.StringIO()):
            self.roce[1] = False
            with self.assertRaisesRegex(ValueError, "RoCE"):
                spark.start(HOSTS, "")
            self.assertNotIn((HOSTS[0], "smoke"), self.events)
            spark.stop(HOSTS)
            self.roce[1] = True
            self.idle = False
            with self.assertRaisesRegex(ValueError, "idle"):
                spark.start(HOSTS, "")
        self.assertNotIn((HOSTS[0], "smoke"), self.events)

    def test_warmup_requires_an_explicit_pass_before_reporting_time(self):
        spark.prepare(HOSTS, "", False)
        with contextlib.redirect_stdout(io.StringIO()) as log, contextlib.redirect_stderr(io.StringIO()):
            self.warmup_fault = "bad-answer"
            with self.assertRaisesRegex(ValueError, "smoke test failed"):
                spark.start(HOSTS, "")
        self.assertNotIn("Warmup passed", log.getvalue())
        self.assertNotIn("Ready.", log.getvalue())
        spark.stop(HOSTS)

    def test_no_journal_before_controller_acknowledges_answer(self):
        for data in (b"", b"!", b"x"):
            with (mock.patch("node.sys.stdin", buffer=io.BytesIO(data)),
                  mock.patch("node.select.select", return_value=([1], [], [])),
                  mock.patch("client.smoke", return_value={"correct": True}) as request,
                  mock.patch("node.status") as status, self.assertRaisesRegex(ValueError, "responding")):
                node.warmup()
            request.assert_called_once_with()
            status.assert_not_called()

    def test_failed_warmup_channel_never_publishes_time(self):
        spark.prepare(HOSTS, "", False)
        for fault, reason in (("partial", "incomplete"), ("replaced", "replaced"),
                              ("exit", "channel failed"), ("extra", "channel failed")):
            with self.subTest(fault=fault), contextlib.redirect_stdout(io.StringIO()) as log:
                self.warmup_fault = fault
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaisesRegex(ValueError, reason):
                    spark.start(HOSTS, "")
                self.assertNotIn("Warmup passed", log.getvalue())
                self.assertNotIn("Ready.", log.getvalue())
                self.assertFalse(any(p.is_dir() for p in spark.STATE.iterdir()))
                spark.stop(HOSTS)

    def test_engram_required_on_both_ranks_after_warmup(self):
        spark.prepare(HOSTS, "", False)
        for rank in (0, 1):
            self.after_inference = [i != rank for i in (0, 1)]
            with contextlib.redirect_stdout(io.StringIO()) as log, contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "Engram"):
                    spark.start(HOSTS, "")
            self.assertNotIn("Warmup passed", log.getvalue())
            with self.assertRaisesRegex(ValueError, "verified pair"):
                spark.status(HOSTS, True)
            self.assertNotIn("lookup", (spark.STATE / "spark-a.checks").read_text())
            spark.stop(HOSTS)

    def test_final_checks_overlap_and_keep_rank_order(self):
        self.faults = dict.fromkeys(HOSTS, "meet")
        spark.prepare(HOSTS, "", False)
        self.assertEqual([c.args[0] for c in self.watch.call_args_list], list(HOSTS))
        pair = spark.load("pair.json", HOSTS)
        self.assertEqual([rank["digest"] for rank in pair["ranks"]], PROGRAMS)

    def test_prepare_keeps_previous_pair_until_both_workers_exit_cleanly(self):
        self.nodes[0]["key"] = self.nodes[1]["key"] = False
        saved = {"hosts": list(HOSTS), "ranks": ["prior"]}
        spark.save("pair.json", saved)
        for host in HOSTS:
            for fault, reason in (("partial", "incomplete"), ("swap", "invalid prepared rank"),
                                  ("assets", "different assets"), ("exit", "channel failed"),
                                  ("extra", "channel failed")):
                with self.subTest(host=host, fault=fault):
                    self.faults = {host: fault}
                    with self.assertRaisesRegex(ValueError, reason):
                        spark.prepare(HOSTS, "", False)
                    self.key.assert_not_called()
                    self.assertEqual(spark.load("pair.json", HOSTS), saved)
                    self.assertEqual(list(spark.STATE.iterdir()), [spark.STATE / "pair.json"])

    def test_check_and_full_cycle(self):
        spark.prepare(HOSTS, "", True)
        self.assertEqual([a for _, a in self.events], ["check", "check"])
        self.nodes[0]["key"] = self.nodes[1]["key"] = False
        spark.prepare(HOSTS, "", False)
        self.key.assert_called_once_with(*HOSTS)
        self.nodes[0]["key"] = self.nodes[1]["key"] = True
        self.assertEqual(self.copy.call_count, 3)
        self.relay.assert_called_once_with(HOSTS, {k: dict(sha256="a" * 64, bytes=100) for k in node.KINDS})
        spark.start(HOSTS, "")
        spark.status(HOSTS, True)
        spark.stop(HOSTS)
        changes = [e for e in self.events if e[1] in ("start", "stop")]
        self.assertEqual(changes, [(HOSTS[1], "start"), (HOSTS[0], "start"),
                                   (HOSTS[0], "stop"), (HOSTS[1], "stop")])
        self.assertFalse((spark.STATE / "active.json").exists())
        self.assertTrue((spark.STATE / "pair.json").is_file())

    def test_preflight_checks_both_programs_before_either_launch(self):
        spark.prepare(HOSTS, "", False)
        for i in (0, 1):
            self.nodes[i]["program"] = "f" * 64
            with self.assertRaisesRegex(ValueError, "rank program changed"):
                spark.start(HOSTS, "")
            self.admin.assert_not_called()
            self.assertFalse((spark.STATE / "active.json").exists())
            del self.nodes[i]["program"]
        self.events.clear()
        spark.start(HOSTS, "")
        self.assertEqual(self.events[:3], [(HOSTS[0], "check"), (HOSTS[1], "check"), (HOSTS[1], "start")])

    def test_cable_and_partial_key_refuse_before_writes(self):
        for name, value in (("ip", "192.0.2.6"), ("key", False), ("network", ["wrong", "hca", 3])):
            self.nodes[1] = {**node_info(1), name: value}
            with self.assertRaises(ValueError):
                spark.prepare(HOSTS, "", False)
        self.assertEqual(set(a for _, a in self.events), {"check"})

    def test_stop_uses_seven_connections_including_both_admin_calls(self):
        spark.prepare(HOSTS, "", False)
        spark.start(HOSTS, "")
        self.watch.reset_mock()
        self.events.clear()
        with mock.patch("spark.call", wraps=self.call) as once:
            spark.stop(HOSTS)
        self.assertEqual([c.args[0] for c in self.watch.call_args_list], list(HOSTS))
        self.assertEqual(once.call_args_list, [mock.call(h, "status") for h in (HOSTS[1], *HOSTS)])
        self.assertEqual(self.events[2:], [(HOSTS[0], "stop"), (HOSTS[1], "status"),
                                           (HOSTS[1], "stop"), (HOSTS[0], "status"), (HOSTS[1], "status")])
        self.assertTrue((spark.STATE / "stop.health").is_file())
        self.direct.assert_not_called()

    def test_stop_recheck_requires_a_separate_health_request(self):
        for data, count in ((b"", 1), (b"?", 2), (b"??", 2)):
            with (self.subTest(request=data), mock.patch("node.sys.stdin", buffer=io.BytesIO(data)),
                  mock.patch("node.select.select", return_value=([1], [], [])),
                  mock.patch("node.status", return_value=None) as status,
                  mock.patch("client.health", return_value={}) as health):
                node.snapshot(True, stopping=True)
                self.assertEqual(status.call_args_list, [mock.call(prove=False)] * count)
                self.assertEqual(health.call_count, int(data == b"??"))

    def test_stop_channel_failure_preserves_the_pair(self):
        spark.prepare(HOSTS, "", False)
        spark.start(HOSTS, "")
        self.admin.reset_mock()
        receipt = spark.STATE / "active.json"
        before = receipt.read_bytes()
        for rank, fault, reason in ((0, "changed", "replaced"), (0, "bad-health", "pair health"),
                                    (0, "warming", "busy"), (1, "partial", "incomplete"),
                                    (1, "extra", "channel failed"), (0, "exit", "channel failed")):
            with self.subTest(rank=rank, fault=fault):
                self.faults = {HOSTS[rank]: fault}
                health = spark.STATE / "stop.health"
                health.unlink(missing_ok=True)
                with self.assertRaisesRegex(ValueError, reason):
                    spark.stop(HOSTS)
                if fault in ("changed", "partial"):
                    self.assertFalse(health.exists())
                self.admin.assert_not_called()
                self.assertEqual(receipt.read_bytes(), before)
                self.assertFalse(any(p.is_dir() for p in spark.STATE.iterdir()))

    def test_stop_rechecks_the_follower_after_stopping_the_leader(self):
        spark.prepare(HOSTS, "", False)
        spark.start(HOSTS, "")
        # Even a partial receipt still needs matching observations.
        active = spark.load("active.json", HOSTS)
        active["units"][1] = None
        spark.save("active.json", active)

        def replace(host, *args):
            self.assertEqual(host, HOSTS[0])
            self.sudo(host, *args)
            self.units[1]["MainPID"] = "998"

        self.admin.side_effect = replace
        with self.assertRaisesRegex(ValueError, "service changed"):
            spark.stop(HOSTS)
        self.assertIsNone(self.units[0])
        self.assertIsNotNone(self.units[1])
        self.assertTrue((spark.STATE / "active.json").is_file())

    def test_busy_or_replaced_never_stops(self):
        spark.prepare(HOSTS, "", False)
        self.key.assert_not_called()
        spark.start(HOSTS, "")
        self.idle = False
        with self.assertRaisesRegex(ValueError, "busy"):
            spark.stop(HOSTS)
        self.idle = True
        self.units[1]["InvocationID"] = "c" * 32
        with self.assertRaisesRegex(ValueError, "replaced"):
            spark.stop(HOSTS)
        self.assertEqual(self.admin.call_count, 2)

    def test_only_owned_follower_can_be_recovered(self):
        spark.prepare(HOSTS, "", False)

        def fail(host, *args):
            if host == HOSTS[0]:
                raise OSError
            self.sudo(host, *args)

        self.admin.side_effect = fail
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(OSError):
            spark.start(HOSTS, "")
        spark.stop(HOSTS)
        self.assertEqual(self.units, [None, None])
        self.assertEqual(self.events.count((HOSTS[1], "stop")), 1)
        self.assertFalse((spark.STATE / "stop.health").exists())

    def test_restart_after_reboot_replaces_receipt(self):
        spark.prepare(HOSTS, "", False)
        spark.start(HOSTS, "")
        first = self.units[0]["Description"]
        self.units[:] = [None, None]
        spark.start(HOSTS, "")
        self.assertNotEqual(self.units[0]["Description"], first)
        with self.assertRaises(ValueError):
            spark.stop(HOSTS[::-1])
