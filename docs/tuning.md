# Tuning

Start with [our results](results.md) and [Mia's settings](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/scripts/config.sh).
Change one setting at a time and keep the model, prompt set, concurrency
and clocks fixed. Measure long-input latency separately from decode.

## Long prompts

On our pair, 4K reduced median time to first text by **12.64%** at 32K.
The [4K comparison](results.md#4k-prefill) uses the 4,096-row
kernels from [Mia's C1 preset](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/scripts/local.sh.c1-example)
with both client slots still available. The context limit stays at
131,072 tokens per slot.

Try this for workloads with long, fresh prompts. If the pair is
running, let requests finish and run `./stop.sh`. Each new profile used
about 100 GiB per Spark for prepared weights. Keep more than 135 GiB free
on each host after that. Preparation checks the weights again and builds
matching kernels.

```sh
./prepare.sh --prefill-4k
./start.sh
./start.sh bench
```

A short startup request can leave the 4K workspace pending. The
benchmark checks that both GPUs allocated it and reports `workspace_rows`
when both succeed.

If either falls back, stop the pair and run `./prepare.sh` without the
flag, then `./start.sh`. Keep the original files for this switch.
A new profile has its own cache. The first launch can take several minutes.

## Two questions about one document

If one caller needs both answers now, send the document once. Our
[32K test](results.md#two-questions-about-one-document) took **11.50 s**
to get both answers, down from 22.69 s with two parallel requests.
Keep separate requests for different callers, permissions or deadlines.

Run this smaller example from the repository root with the leader's
[port forwarded](setup.md#remote-clients). It checks both codes in order
and fails if the server reports cached input. Look for `'correct': True`
and about 8,200 prompt tokens.

```sh
python3 -B - <<'PY'
import hashlib
from scripts.client import MODEL, api, health

if not health()["idle"]:
    raise SystemExit("Wait for an idle pair.")
seed, rows = 11, 586
labels = [hashlib.sha256(f"stock-{seed}-{i}".encode()).hexdigest()[:12] for i in range(rows)]
a, b = rows * 31 // 100, rows * 71 // 100
body = "\n".join(f"box {i:05d} seal {code}" for i, code in enumerate(labels))
prompt = (f"Look up the requested seal codes in this warehouse manifest.\n{body}\n"
          f"Return only the seals for boxes {a:05d} and {b:05d} in that order, separated by one space.")
data = dict(model=MODEL, messages=[dict(role="user", content=prompt)],
            chat_template_kwargs=dict(enable_thinking=False))
n = api("/v1/tokenize", data)["count"]
data.update(temperature=0, seed=seed, max_tokens=64, draft=True,
            stream=True, stream_options=dict(include_usage=True))
print(api("/v1/chat/completions", data, seal=(f"{labels[a]} {labels[b]}", n)))
PY
```

## Repeated turns

Both ranks already read [Engram rows](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/engram_rows_linux.zig)
from local NVMe. The portable launcher keeps saved sessions off.

In [a separate CLI trial](results.md#session-replay-from-nvme), three
chats competed for two slots. TensorFold restored all six follow-ups
from disk. At least one reply changed. [Snapshots](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/session_snapshot.zig)
can retain prompt data. Use synthetic conversations to test them.
They do not raise the active context limit.

## Expert routing

Both launcher profiles [use full routing](../scripts/engine_config.py).
We tested [a 0.85 threshold](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/cuda_model.zig#L319-L322) in a separate build.
It ran faster, but [all 18 prose outputs changed](results.md#expert-routing).
The launcher offers no switch for this experiment.

Check answer quality after changing prompts too. In our [stock test](results.md#exact-answers),
asking for a shorter reply produced three wrong counts.

[REAP pruning](https://github.com/Libertai/deepseek-v41-flash-reap/blob/210ccebac92172fb58655c7b95f6a6776f57a641/README.md)
produces different weights. It needs a compatible loader and its own
quality tests. We used the original expert set in every run.

[Check packs, transfer sizes and engine guides](checkpoints.md) ·
[Earlier reference list](https://github.com/vincentkoc/deepseek-v4.1-flash-dgx-spark/blob/f6c2a39120878047428f9dd41ff6637f6d0c97b4/TUNING.md)
