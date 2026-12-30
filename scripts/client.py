"""Loopback health and synthetic checks. Discard response content before returning."""
import hashlib
import http.client
import json
import math
import os
import socket
import sys
import time

MODEL = "DeepSeek-V4.1-Flash-1214"
# Tokenized on 1214. These inputs are shared between the two three-sample blocks.
LOOKUPS = ((11, 2367), (19, 2367), (23, 2370), (31, 2361), (37, 2366), (47, 2366))


def api(path, payload=None, *, seal=None):
    conn = http.client.HTTPConnection("127.0.0.1", 8888, timeout=120 if payload else 8)
    try:
        start = time.monotonic()
        conn.request("POST" if payload else "GET", path, json.dumps(payload) if payload else None,
                     {"Content-Type": "application/json", "Connection": "close"})
        response = conn.getresponse()
        if response.status != 200:
            raise ConnectionError(f"HTTP {response.status}")
        if seal is not None:
            if not response.getheader("Content-Type", "").startswith("text/event-stream"):
                raise ValueError("expected a stream")
            return read_seal(response, *seal, start)
        data = json.loads(response.read(1 << 20))
        if not isinstance(data, dict) or "error" in data:
            raise ValueError("invalid response")
        return data
    finally:
        conn.close()


def health():
    try:
        h = api("/health")
    except OSError:
        return {"ready": False, "idle": False}
    live = h.get("live", {})
    ready = not h.get("warming") and (h.get("ok") is True or h.get("status") == "ok")
    if ready and MODEL not in {m["id"] for m in api("/v1/models")["data"]}:
        raise ValueError("unexpected model")
    # JSON false also compares equal to zero. Require actual request counts.
    counts = (live.get("connections"), live.get("waiting"))
    idle = ready and not live.get("failure") and all(type(x) is int and x == 0 for x in counts)
    return {"ready": ready, "idle": idle}


def ask(prompt, expected):
    payload = {"model": MODEL, "temperature": 0, "max_tokens": 64,
               "messages": [{"role": "user", "content": prompt}],
               "chat_template_kwargs": {"enable_thinking": False}}
    start = time.monotonic()
    result = api("/v1/chat/completions", payload)
    elapsed = round(1000 * (time.monotonic() - start))
    choice, = result["choices"]
    if (choice["message"]["content"].strip() != expected or result["model"] != MODEL
            or choice["finish_reason"] != "stop"):
        raise ValueError("answer failed")
    usage = result["usage"]
    return {"correct": True, "prompt_tokens": usage["prompt_tokens"],
            "output_tokens": usage["completion_tokens"], "total_ms": elapsed}


def smoke():
    return ask("What is 17 + 25? Reply with only the integer.", "42")


def read_seal(stream, expected, tokens, start):
    """Time actual text. A keepalive or a role announcement can arrive much earlier."""
    text, first, stop = "", None, None
    usage = seconds = None
    for i, line in enumerate(stream):
        if i > 512 or len(line) > 1 << 20:
            raise ValueError("oversized benchmark response")
        if not line.strip() or line.startswith(b":"):
            continue
        if not line.startswith(b"data:"):
            raise ValueError("invalid event")
        raw = line[5:].strip()
        if raw == b"[DONE]":
            break
        part = json.loads(raw)
        if "error" in part or part.get("model", MODEL) != MODEL:
            raise ValueError("unexpected benchmark response")
        if part.get("usage") is not None:
            if usage is not None:
                raise ValueError("duplicate usage")
            usage = part["usage"]
        if "tensorfold" in part:
            if seconds is not None:
                raise ValueError("duplicate timing")
            seconds = part["tensorfold"]["prefill_seconds"]
        for choice in part["choices"]:
            if choice["index"] != 0 or stop is not None:
                raise ValueError("unexpected choice")
            delta = choice.get("delta", {})
            if any(delta.get(key) for key in ("reasoning", "reasoning_content", "tool_calls")):
                raise ValueError("expected text only")
            content = delta.get("content")
            if content:
                if first is None:
                    first = time.monotonic()
                text += content
            if choice.get("finish_reason"):
                stop = choice["finish_reason"]
    else:
        raise ValueError("incomplete stream")
    if not usage or stop != "stop" or text.strip() != expected or first is None:
        raise ValueError("incorrect or incomplete retrieval")
    n = usage["prompt_tokens"]
    out = usage["completion_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    reasoning = usage["completion_tokens_details"]["reasoning_tokens"]
    if (type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0
            or type(n) is not int or abs(n - tokens) > 16 or not 32768 <= n <= 32896
            or type(out) is not int or not 0 < out <= 64
            or type(usage["total_tokens"]) is not int or usage["total_tokens"] != n + out
            or type(cached) is not int or cached != 0 or type(reasoning) is not int or reasoning != 0):
        raise ValueError("need an uncached request with valid TensorFold timing")
    return {"correct": True, "prompt_tokens": n, "output_tokens": usage["completion_tokens"],
            "first_text_ms": round(1000 * (first - start)), "prefill_tokens_per_s": round(n / seconds, 1),
            "total_ms": round(1000 * (time.monotonic() - start))}


def manifest(salt, rows):
    labels = [hashlib.sha256(f"stock-{salt}-{i}".encode()).hexdigest()[:12] for i in range(rows)]
    body = "\n".join(f"box {i:05d} seal {label}" for i, label in enumerate(labels))
    target = rows * 47 // 100
    prompt = (f"Read this warehouse manifest. Record the seal for box {target:05d}.\n{body}\n"
              f"Return just the 12 lowercase hexadecimal characters of the seal for box {target:05d}.")
    if prompt.count(labels[target]) != 1:
        raise ValueError("ambiguous lookup")
    return prompt, labels[target]


def lookup(seed, rows, *, paired):
    prompt, expected = manifest(32768000 + seed if paired else seed, rows)
    payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
               "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0, "max_tokens": 64,
               "seed": seed, "draft": True, "stream": True, "stream_options": {"include_usage": True}}
    return payload, expected


def bench(index=None):
    # Seed 101 gives 32,849 tokens with the 1214 chat template. Check the
    # live count and adjust only this quick lookup. Paired inputs stay fixed.
    seed, rows = (101, 2374) if index is None else LOOKUPS[index]
    for _ in range(4):
        payload, expected = lookup(seed, rows, paired=index is not None)
        prompt = {k: payload[k] for k in ("model", "messages", "chat_template_kwargs")}
        tokens = api("/v1/tokenize", prompt)["count"]
        if type(tokens) is int and 32768 <= tokens <= 32896:
            sample = api("/v1/chat/completions", payload, seal=(expected, tokens))
            if index is not None:
                sample["seed"] = seed
            return sample
        if index is not None or type(tokens) is not int or tokens <= 0:
            break
        rows = round(rows * 32816 / tokens)
        if not 100 <= rows <= 16000:
            break
    raise ValueError("could not construct a 32K request")


if __name__ == "__main__":
    if sys.argv[1:] == ["--export-lookups"]:
        for seed, rows in LOOKUPS:
            request, answer = lookup(seed, rows, paired=True)
            print(json.dumps({"request": request, "expected": answer}, separators=(",", ":")))
        raise SystemExit(0)
    if len(sys.argv) not in (3, 4) or socket.gethostname() != sys.argv[1] or os.getuid() != 1000:
        raise SystemExit("wrong Spark or user")
    index = int(sys.argv[3]) if len(sys.argv) == 4 else None
    if index is not None and (sys.argv[2] != "bench" or not 0 <= index < len(LOOKUPS)):
        raise SystemExit("invalid sample")
    actions = {"health": health, "bench": lambda: bench(index), "smoke": smoke}
    print(json.dumps(actions[sys.argv[2]]()))
