"""Warm-worker benchmark for a fixed single-stream code edit on the serving rank."""
import argparse
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import time

MODEL = "DeepSeek-V4.1-Flash-1214"
PORT = 8888
ARMS = ("plain", "mia", "prediction")
ORDERS = ("012", "120", "201", "210", "102", "021")
# Holdouts use a separate function family and two edits, kept out of selection.
SEEDS = (11, 19, 23, 31, 37, 47)
HOLDOUT = (59, 67, 73)


def require(ok, what):
    if not ok:
        raise ValueError(what)


def fixture(seed):
    require(type(seed) is int and seed in (*SEEDS, *HOLDOUT, 5), "unknown case")
    names = ("apricot", "basil", "cedar", "dill", "elm", "fig", "ginger", "hazel")
    functions = []
    for i, name in enumerate(names):
        offset = 10 + (seed * 7 + i * 11) % 79
        if seed in HOLDOUT:
            functions.append(f"def adjust_{name}(items):\n"
                             f"    limit = {offset}\n"
                             f"    return [min(item, limit) for item in items]")
        else:
            functions.append(f"def scale_{name}(value: int) -> int:\n"
                             f"    offset = {offset}\n"
                             f"    return max(0, value + offset)")
    before = "\n\n\n".join(functions)
    if seed in HOLDOUT:
        change = "rename adjust_basil to clip_basil and adjust_ginger to clip_ginger"
        target = before.replace("adjust_basil", "clip_basil").replace("adjust_ginger", "clip_ginger")
    else:
        name = names[1 + seed % 6]
        change = f"rename scale_{name} to shift_{name}"
        target = before.replace(f"scale_{name}", f"shift_{name}")
    prompt = (f"In this Python file, {change}. Return the entire updated file. "
              "Preserve all other bytes, including both blank lines between functions. "
              "Return only raw Python source. Omit Markdown fences, commentary and the final newline.\n\n"
              + before)
    return before, prompt, target


def request(arm, seed):
    require(arm in ARMS, "unknown arm")
    before, prompt, target = fixture(seed)
    payload = {
        "model": MODEL, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "seed": seed, "max_tokens": 768,
        "stream": True, "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        # DeepSeek rejects cache_salt. Require zero cached tokens in the measured response.
        "draft": arm != "plain",
    }
    if arm == "prediction":
        payload["prediction"] = {"type": "content", "content": before}
    return payload, target


def count(obj, name):
    value = obj[name]
    require(type(value) is int and value >= 0, "counter")
    return value


def duration(obj, name):
    value = obj[name]
    require(type(value) in (float, int) and math.isfinite(value) and value > 0, "duration")
    return float(value)


def parse(stream, start, *, finish="stop"):
    first, last, end, stop, done = None, None, None, None, False
    usage = runtime = draft = None
    pieces = []
    for i, line in enumerate(stream):
        require(i < 4096 and len(line) <= 1 << 20, "oversized response")
        if not line.strip() or line.startswith(b":"):
            continue
        require(line.startswith(b"data:"), "non-SSE event")
        raw = line[5:].strip()
        if raw == b"[DONE]":
            end, done = time.perf_counter_ns(), True
            break
        chunk = json.loads(raw)
        require("error" not in chunk and chunk.get("model", MODEL) == MODEL, "wrong responder")
        if chunk.get("usage") is not None:
            require(usage is None, "duplicate usage")
            usage = chunk["usage"]
        if "tensorfold" in chunk:
            require(runtime is None, "duplicate timing")
            runtime, draft = chunk["tensorfold"], chunk["speculative"]
        for choice in chunk["choices"]:
            require(choice["index"] == 0, "wrong choice")
            delta = choice.get("delta", {})
            require(not any(delta.get(k) for k in ("reasoning", "reasoning_content", "tool_calls")),
                    "unexpected channel")
            if delta.get("content"):
                last = time.perf_counter_ns()
                if first is None:
                    first = last
                pieces.append(delta["content"])
            if choice.get("finish_reason"):
                require(stop is None, "two finishes")
                stop = choice["finish_reason"]
    require(done and stop == finish and first is not None and usage and runtime and draft,
            "incomplete generation")
    require(runtime["enable_thinking"] is False and runtime["sampling"] == "greedy", "different decoding")
    prompt, n = count(usage, "prompt_tokens"), count(usage, "completion_tokens")
    cached = count(usage["prompt_tokens_details"], "cached_tokens")
    reasoning = count(usage["completion_tokens_details"], "reasoning_tokens")
    require(count(usage, "total_tokens") == n + prompt and n > 1 and prompt > 0, "token totals")
    require(not cached and not reasoning, "cache hit or thinking")
    require(type(runtime["drafts"]) is bool, "missing draft mode")
    drafted, accepted = count(draft, "drafted"), count(draft, "accepted")
    require(accepted <= drafted, "speculative counters")
    decode = duration(runtime, "seconds")
    speed = duration(runtime, "tokens_per_second")
    # TensorFold times decode from prefill completion and excludes the first token.
    require(math.isclose((n - 1) / decode, speed, rel_tol=0.001), "decode arithmetic")
    metrics = {
        "elapsed_ms": (end - start) / 1e6, "first_text_ms": (first - start) / 1e6,
        "last_text_ms": (last - start) / 1e6,
        "server_ttft_ms": duration(runtime, "time_to_first_token") * 1000,
        "decode_ms": decode * 1000, "decode_tps": speed,
        "prompt_tokens": prompt, "completion_tokens": n, "cached_tokens": cached,
        "reasoning_tokens": reasoning, "draft_mode": int(runtime["drafts"]),
        "drafted": drafted, "accepted": accepted,
        "rounds": count(draft, "rounds"),
    }
    if runtime.get("prefill_seconds") is not None:
        metrics["prefill_ms"] = duration(runtime, "prefill_seconds") * 1000
    return "".join(pieces), metrics


def timed_request(payload, *, finish="stop", barrier=None):
    body = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode()
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=160)
    try:
        if barrier is not None:
            barrier.wait()
        start = time.perf_counter_ns()
        conn.request("POST", "/v1/chat/completions", body,
                     {"Content-Type": "application/json", "Connection": "close"})
        response = conn.getresponse()
        require(response.status == 200 and response.getheader("Content-Type", "").startswith("text/event-stream"),
                "not a successful stream")
        text, metrics = parse(response, start, finish=finish)
        return start / 1e6, text, metrics
    finally:
        conn.close()


def run_request(payload):
    _, text, metrics = timed_request(payload)
    return text, metrics


def metric_digest(metrics):
    # The swarm serializes worker counters as floats. Hash their canonical form
    # on the measuring host so the controller can check even unprojected values.
    require(all(type(v) in (int, float) for v in metrics.values()), "non-numeric metric")
    raw = json.dumps({k: float(v) for k, v in metrics.items()}, sort_keys=True,
                     separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def evaluate(arm, seed):
    payload, target = request(arm, seed)
    text, metrics = run_request(payload)
    # Allow only one optional terminal LF. Whitespace within the file is scored.
    metrics["correct"] = int(text.removesuffix("\n") == target)
    expected = arm != "plain"
    metrics["executed"] = int(metrics["draft_mode"] == expected and (metrics["drafted"] > 0) == expected)
    feedback = {"case": seed, "arm": arm, "metrics_sha256": metric_digest(metrics),
                "output_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "target_sha256": hashlib.sha256(target.encode()).hexdigest()}
    return {"metrics": metrics, "feedback": feedback,
            "input_tokens": metrics["prompt_tokens"], "output_tokens": metrics["completion_tokens"]}


def worker():
    for line in sys.stdin:
        info = json.loads(line)
        attempt = info["attempt_id"]
        try:
            trial = info["trial"]
            seed = trial["seed"]
            candidate = trial["candidate"]
            arm = candidate["params"]["arm"]
            require(seed in SEEDS and candidate["candidate_id"] == arm and candidate["params"] == {"arm": arm}
                    and not candidate.get("diff") and trial["fidelity"] == 1, "unapproved trial")
            result = evaluate(arm, seed)
        except Exception as exc:
            reason = str(exc) if type(exc) is ValueError else type(exc).__name__
            result = {"error": reason[:80], "status": "failed"}
        print(json.dumps({"attempt_id": attempt, **result}, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["warm", "smoke", "holdout"])
    parser.add_argument("host")
    parser.add_argument("--candidate", choices=ARMS, default="prediction")
    args = parser.parse_args()
    require(re.fullmatch(r"[a-z][a-z0-9-]{0,62}", args.host), "invalid alias")
    if __name__ == "__main__":
        # The rank measures loopback HTTP. SSH transports only worker commands and metrics.
        source = Path(__file__).read_text()
        remote = "__name__ = 'rank_worker'\n" + source + "\nmain()\n"
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from transport import ssh_command
        command = ssh_command(args.host, "/usr/bin/python3", "-I", "-B", "-c", remote, *sys.argv[1:])
        os.execvp(command[0], command)
    require(socket.gethostname() == args.host and os.getuid() == 1000, "wrong host")
    if args.operation == "warm":
        worker()
        return
    cases = (5,) if args.operation == "smoke" else HOLDOUT
    for i, seed in enumerate(cases):
        variants = ARMS if args.operation == "smoke" else ("mia", args.candidate)
        for arm in (variants[::-1] if i % 2 else variants):
            result = evaluate(arm, seed)
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
