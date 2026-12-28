"""Exercise the serving rank over loopback without reading or storing user prompts."""
import argparse
import ast
import concurrent.futures
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import threading

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import MODEL, PORT, count, request, require, run_request, timed_request


def nonstream(route, payload=None):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=90)
    try:
        body = json.dumps(payload).encode() if payload is not None else None
        conn.request("GET" if body is None else "POST", route, body,
                     {"Content-Type": "application/json", "Connection": "close"})
        response = conn.getresponse()
        require(response.status == 200, "unsuccessful HTTP request")
        data = response.read(4 << 20)
        require(not response.read(1), "oversized response")
        result = json.loads(data)
        require(isinstance(result, dict) and "error" not in result, "unexpected reply")
        return result
    finally:
        conn.close()


def ready():
    health = nonstream("/health")
    require(not health.get("warming") and (health.get("ok") is True or health.get("status") == "ok"),
            "not ready")
    require(MODEL in {item["id"] for item in nonstream("/v1/models")["data"]}, "wrong model")
    return {"model": MODEL, "ready": True}


def tool():
    # Parse the call as data only. There is no executable function behind it.
    spec = {"name": "mark_box", "description": "Label a box with its color and count.",
            "parameters": {"type": "object", "properties": {"color": {"type": "string"},
                           "count": {"type": "integer"}}, "required": ["color", "count"],
                           "additionalProperties": False}}
    payload = {"model": MODEL, "temperature": 0, "max_tokens": 128,
               "chat_template_kwargs": {"enable_thinking": False},
               "messages": [{"role": "user", "content": "Call mark_box once with color amber and count 17."}],
               "tools": [{"type": "function", "function": spec}],
               "tool_choice": {"type": "function", "function": {"name": spec["name"]}}}
    obj = nonstream("/v1/chat/completions", payload)
    choice, = obj["choices"]
    call, = choice["message"]["tool_calls"]
    args = json.loads(call["function"]["arguments"])
    require(obj["model"] == MODEL and choice["finish_reason"] == "tool_calls"
            and call["type"] == "function" and call["function"]["name"] == spec["name"]
            and args == {"color": "amber", "count": 17} and type(args["count"]) is int,
            "incorrect tool call")
    return {"tool": spec["name"], "arguments_correct": True, "completion_tokens": count(obj["usage"], "completion_tokens")}


def messages():
    body = {"model": MODEL, "temperature": 0, "max_tokens": 32, "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "What is 13 + 28? Reply with only the integer."}]}
    expected = count(nonstream("/v1/messages/count_tokens", body), "input_tokens")
    reply = nonstream("/v1/messages", body)
    usage = reply["usage"]
    measured = count(usage, "input_tokens") + count(usage, "cache_read_input_tokens")
    text = "".join(b["text"] for b in reply["content"] if b["type"] == "text")
    require(reply["role"] == "assistant" and reply["model"] == MODEL and reply["stop_reason"] == "end_turn"
            and text.strip() == "41" and expected == measured > 0 and count(usage, "output_tokens") > 0,
            "messages API mismatch")
    return {"correct": True, "counted": expected, "output_tokens": usage["output_tokens"]}


def reasoning():
    body = {"model": MODEL, "temperature": 0, "max_tokens": 1024,
            "chat_template_kwargs": {"enable_thinking": True},
            "messages": [{"role": "user", "content": "What is 23 times 19? Return only the integer."}]}
    reply = nonstream("/v1/chat/completions", body)
    choice, = reply["choices"]
    usage = reply["usage"]
    n = count(usage["completion_tokens_details"], "reasoning_tokens")
    require(reply["model"] == MODEL and choice["finish_reason"] == "stop"
            and choice["message"]["content"].strip() == "437" and 0 < n < count(usage, "completion_tokens"),
            "reasoning response mismatch")
    return {"correct": True, "reasoning_tokens": n, "output_tokens": usage["completion_tokens"]}


def ledger(rows, size):
    """Stable synthetic record halfway inside a long, varied, machine-checkable input."""
    require(100 <= rows <= 16000, "ledger length")
    labels = [hashlib.sha256(f"stock-{size}-{i}".encode()).hexdigest()[:12] for i in range(rows)]
    needle = rows * 47 // 100
    target = labels[needle]
    body = "\n".join(f"box {i:05d} seal {label}" for i, label in enumerate(labels))
    message = (f"Read this warehouse manifest. Record the seal for box {needle:05d}.\n{body}\n"
               f"Return just the 12 lowercase hexadecimal characters of the seal for box {needle:05d}.")
    require(message.count(target) == 1, "ambiguous fixture")
    return message, target


def retrieval(size):
    require(size in (8192, 32768, 65536, 122880), "unsupported context")
    # Ask the served tokenizer. Count the chat framing and measure the actual prefill separately.
    rows = size // 24
    payload, _ = request("mia", 5)
    payload["max_tokens"] = 64
    for _ in range(4):
        prompt, target = ledger(rows, size)
        payload["messages"][0]["content"] = prompt
        encoded = nonstream("/v1/tokenize", {k: payload[k] for k in ("model", "messages", "chat_template_kwargs")})
        length = count(encoded, "count")
        require(len(encoded["tokens"]) == length and length > 0 and encoded["max_model_len"] >= size + 256,
                "tokenizer limits")
        if size <= length <= size + 128:
            break
        rows = round(rows * (size + 48) / length)
    else:
        raise ValueError("token budget")
    text, metrics = run_request(payload)
    require(size - 16 <= metrics["prompt_tokens"] <= size + 144, "input truncation")
    require(text.strip() == target, "failed retrieval")
    result = {"target_tokens": size, "correct": True, "prompt_tokens": metrics["prompt_tokens"],
              "cached_tokens": metrics["cached_tokens"], "first_text_ms": metrics["first_text_ms"],
              "server_ttft_ms": metrics["server_ttft_ms"]}
    if metrics.get("prefill_ms"):
        result["prefill_ms"] = metrics["prefill_ms"]
        result["prefill_tps"] = result["prompt_tokens"] * 1000 / metrics["prefill_ms"]
    return result


def group_metrics(replies):
    first = [start + m["first_text_ms"] for start, m in replies]
    last = [start + m["last_text_ms"] for start, m in replies]
    duration = max(start + m["elapsed_ms"] for start, m in replies) - min(s for s, _ in replies)
    overlap = min(last) - max(first)
    require(overlap > 0 and math.isfinite(duration), "serialized or empty text streams")
    tokens = [m["completion_tokens"] for _, m in replies]
    # Match Mia's first-to-last text clock. Also keep HTTP time with prefill and final usage.
    return {"tokens": tokens, "first_text_ms": [m["first_text_ms"] for _, m in replies],
            "wall_ms": duration, "stream_overlap_ms": overlap,
            "aggregate_tps": 1000 * sum(tokens) / duration,
            "text_tps": 1000 * (sum(tokens) - len(tokens)) / (max(last) - min(first))}


def concurrent_edits():
    barrier = threading.Barrier(2, timeout=15)

    def edit(i):
        payload, target = request("mia", 5)
        tag = ("copper", "silver")[i]
        msg = payload["messages"][0]
        msg["content"] = msg["content"].replace("scale_", tag + "_")
        target = target.replace("scale_", tag + "_")
        start, text, metrics = timed_request(payload, barrier=barrier)
        require(text.removesuffix("\n") == target, "concurrent response mismatch")
        return start, metrics

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        return {"correct": 2, **group_metrics(list(pool.map(edit, (0, 1))))}


def prose_prompt(source):
    # Read only the pinned prompt literal. No execution of the upstream script or its config.
    require(hashlib.sha256(source).hexdigest() ==
            "bb747a9bea6dee9611b30636eed77e8040ae72c4f5a4464872950b15b6a05d51", "Mia bench revision")
    value, = (node.value for node in ast.parse(source).body if isinstance(node, ast.Assign)
              and getattr(node.targets[0], "id", None) == "DECODE_PROMPT")
    return ast.literal_eval(value)


def prose_suffix(rep, streams, i):
    return f"ed1721ab-{rep}" if streams == 1 else f"ed1721ab-m{streams}-{rep}-{i}"


def generate(prompt, rep, streams, draft=None, *, sources=None):
    gate = threading.Barrier(streams, timeout=15)

    def write(i):
        suffix = prose_suffix(*(sources[i] if sources else (rep, streams, i)))
        payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt + suffix}],
                   "temperature": 0, "seed": 1234, "max_tokens": 256, "stream": True,
                   "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
        if draft is not None:
            payload["draft"] = draft
        start, text, m = timed_request(payload, finish="length", barrier=gate)
        expected = draft is not False
        require(m["completion_tokens"] == 256 and m["draft_mode"] == int(expected)
                and (m["drafted"] > 0) == expected, "generation changed")
        require(len(text.split()) >= 64 and "print" in text.lower() and len(set(text.lower().split())) >= 48,
                "empty or repetitive prose")
        m["output_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        return start, m

    with concurrent.futures.ThreadPoolExecutor(max_workers=streams) as pool:
        rows = list(pool.map(write, range(streams)))
    return {"streams": streams, "rep": rep, "warmup": rep == 0, "clients": [m for _, m in rows],
            **group_metrics(rows)}


def prose(prompt):
    require(isinstance(prompt, str) and prompt, "supply the upstream benchmark source")
    for rep in range(7):
        for streams in ((2, 1) if rep % 2 == 0 else (1, 2)):
            print(json.dumps({"check": "prose", "result": generate(prompt, rep, streams)},
                             allow_nan=False), flush=True)


def draft_pairs(prompt):
    """Interleave identical greedy prompts with only the request's draft flag changed."""
    require(isinstance(prompt, str) and prompt, "supply the upstream benchmark source")
    for rep in range(7):
        for streams in ((2, 1) if rep % 2 == 0 else (1, 2)):
            # Balance which request variant goes first at each concurrency.
            for draft in ((True, False) if (rep + streams) % 2 else (False, True)):
                result = generate(prompt, rep, streams, draft)
                print(json.dumps({"check": "draft-pairs", "draft": draft, "result": result},
                                 allow_nan=False), flush=True)


def cross_groups():
    """Run every measured prompt from draft_pairs at the other concurrency."""
    for rep in range(1, 7):
        if rep % 2:
            yield [(rep, 1, 0), (rep + 1, 1, 0)]
        for i in (0, 1):
            yield [(rep, 2, i)]


def draft_cross(prompt):
    require(isinstance(prompt, str) and prompt, "supply the upstream benchmark source")
    for k, sources in enumerate(cross_groups()):
        for draft in ((False, True) if k % 2 else (True, False)):
            result = generate(prompt, sources[0][0], len(sources), draft, sources=sources)
            print(json.dumps({"check": "draft-cross", "draft": draft, "sources": sources,
                              "result": result}, allow_nan=False), flush=True)


def main(prompt=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host")
    p.add_argument("--mia-bench", type=Path)
    p.add_argument("checks", nargs="+", choices=("ready", "tool", "messages", "reasoning", "8192", "32768",
                                               "65536", "122880", "overlap", "prose", "draft-pairs", "draft-cross"))
    args = p.parse_args()
    require(re.fullmatch(r"[a-z][a-z0-9-]{0,62}", args.host), "alias")
    if __name__ == "__main__":
        bench = Path(__file__).with_name("bench.py").read_text()
        extra = re.sub(r"^from bench import .+$", "", Path(__file__).read_text(), flags=re.M)
        if {"prose", "draft-pairs", "draft-cross"}.intersection(args.checks):
            require(args.mia_bench, "provide --mia-bench for the prose test")
            prompt = prose_prompt(args.mia_bench.read_bytes())
        program = "__name__='checks'\n" + bench + "\n" + extra + "\nmain(" + repr(prompt) + ")"
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from transport import ssh_command
        command = ssh_command(args.host, "/usr/bin/python3", "-I", "-B", "-c", program, args.host, *args.checks)
        os.execvp(command[0], command)
    require(socket.gethostname() == args.host and os.getuid() == 1000, "wrong host")
    methods = {"ready": ready, "tool": tool, "messages": messages, "reasoning": reasoning,
               "overlap": concurrent_edits}
    prose_checks = {"prose": prose, "draft-pairs": draft_pairs, "draft-cross": draft_cross}
    for check in args.checks:
        if check in prose_checks:
            prose_checks[check](prompt)
            continue
        data = methods[check]() if check in methods else retrieval(int(check))
        print(json.dumps({"check": check, "result": data}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
