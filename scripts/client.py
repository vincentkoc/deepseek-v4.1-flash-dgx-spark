"""Loopback health and synthetic checks. Discard response content before returning."""
import hashlib
import http.client
import json
import os
import socket
import sys
import time

MODEL = "DeepSeek-V4.1-Flash-1214"


def api(path, payload=None):
    conn = http.client.HTTPConnection("127.0.0.1", 8888, timeout=120 if payload else 8)
    try:
        conn.request("POST" if payload else "GET", path, json.dumps(payload) if payload else None,
                     {"Content-Type": "application/json", "Connection": "close"})
        response = conn.getresponse()
        if response.status != 200:
            raise ConnectionError(f"HTTP {response.status}")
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


def bench():
    labels = [hashlib.sha256(f"stock-{i}".encode()).hexdigest()[:12] for i in range(500)]
    body = "\n".join(f"box {i:05d} seal {label}" for i, label in enumerate(labels))
    return ask(f"Find box 00235.\n{body}\nReturn only the 12-character seal for box 00235.", labels[235])


if __name__ == "__main__":
    if socket.gethostname() != sys.argv[1] or os.getuid() != 1000:
        raise SystemExit("wrong Spark or user")
    actions = {"health": health, "bench": bench,
               "smoke": lambda: ask("What is 17 + 25? Reply with only the integer.", "42")}
    print(json.dumps(actions[sys.argv[2]]()))
