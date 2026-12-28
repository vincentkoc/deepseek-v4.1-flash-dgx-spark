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
    idle = ready and not live.get("failure") and live.get("connections") == live.get("waiting") == 0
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
            content = choice.get("delta", {}).get("content")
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
    if (type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0
            or type(n) is not int or abs(n - tokens) > 16 or usage["completion_tokens"] <= 0
            or usage["prompt_tokens_details"]["cached_tokens"] != 0):
        raise ValueError("need an uncached request with valid TensorFold timing")
    return {"correct": True, "prompt_tokens": n, "output_tokens": usage["completion_tokens"],
            "first_text_ms": round(1000 * (first - start)), "prefill_tokens_per_s": round(n / seconds, 1),
            "total_ms": round(1000 * (time.monotonic() - start))}


def bench():
    rows = 1365
    for _ in range(4):
        labels = [hashlib.sha256(f"stock-101-{i}".encode()).hexdigest()[:12] for i in range(rows)]
        body = "\n".join(f"box {i:05d} seal {label}" for i, label in enumerate(labels))
        target = rows * 47 // 100
        prompt = (f"Read this warehouse manifest. Record the seal for box {target:05d}.\n{body}\n"
                  f"Return just the 12 lowercase hexadecimal characters of the seal for box {target:05d}.")
        payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                   "chat_template_kwargs": {"enable_thinking": False}}
        tokens = api("/v1/tokenize", payload)["count"]
        if type(tokens) is int and 32768 <= tokens <= 32896:
            payload.update(temperature=0, max_tokens=64, seed=101, draft=True,
                           stream=True, stream_options={"include_usage": True})
            return api("/v1/chat/completions", payload, seal=(labels[target], tokens))
        if type(tokens) is not int or tokens <= 0:
            break
        rows = round(rows * 32816 / tokens)
        if not 100 <= rows <= 16000:
            break
    raise ValueError("could not construct a 32K request")


if __name__ == "__main__":
    if socket.gethostname() != sys.argv[1] or os.getuid() != 1000:
        raise SystemExit("wrong Spark or user")
    actions = {"health": health, "bench": bench,
               "smoke": lambda: ask("What is 17 + 25? Reply with only the integer.", "42")}
    print(json.dumps(actions[sys.argv[2]]()))
