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
We also saved [59–67% on three two-step lookups](results.md#three-questions-that-each-need-two-lookups)
compared with three sequential requests. Keep separate requests for
different callers, permissions or deadlines.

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

## Other engines on two Sparks

For a first comparison, keep Mia’s weights and full routing. Try
[ArcFlash Quality](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/c4135f8086f42e7cf541e05848d87a01aa18484a/scripts/config.sh)
with snapshots off. Match the current pool, slots and prefill batch
before testing a larger workspace. For original
weights, follow [ds41-fast TP=2](https://github.com/knapcio/ds41-fast/blob/99d4f8d4084ae444ba27bc0db1cffb5ef5d97197/docs/tp2.md) and log cold expert
reads alongside time to first text. Check the [projection formats](checkpoints.md#check-the-engram-projections)
before switching packs.

<details>
<summary>Match our request limits in ArcFlash</summary>

Use these overrides in ArcFlash’s `scripts/local.sh` with a clean
environment and the stock Mia pack. Keep host and model paths local.

```sh
PROFILE=quality DERISKED=0 EXPERT_TOPP="" PF_EXPERT_TOPP=0
PARALLEL=2 CONTEXT=131072 POOL_TOKENS=262144 KV_SPLIT=0
VISION=0 SESSIONS=0 SESSION_DISK=0 DRAFTS=1
PF_4K=1 PF_8K=0
```

For the second run, change the last line to `PF_4K=0 PF_8K=1`.
We checked the generated settings offline. The two configurations request
4,096 and 8,064 rows. The 8K preset also enables Engram workspace reuse.
Compare them as profiles. Verify both ranks allocate the requested rows,
stay above the memory floor and return the expected answers before timing.

</details>

**Community results.** These are selected [Spark Model Bench](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/README.md)
runs in the 28 December 2026 snapshot, including alternate profiles.
Each name opens the raw run card. See [our local decode results](results.md#spark-model-bench)
for the same protocol on one rail. The prompts and deployments differ.

| Pack and profile | Code tok/s | Prose tok/s | Cold 32K first token | Decode checks | Tasks | Short NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Plus-Ten 2.8 · Turbo](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/runs/deepseek-v41-flash-1214-arcflash-v150-plusten-turbo-4m-p5-tp2/CARD.md) | 102.18 | 67.99 | 5.115 s | 15/15 | 12/12 | 1.3057 |
| [Plus-Ten 2.8 · Sprint](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/runs/deepseek-v41-flash-1214-arcflash-v150-plusten-sprint-p5-tp2/CARD.md) | 105.42 | 66.84 | 5.150 s | 14/15 | 12/12 | 1.3057 |
| [BeastLlama 3.0 · Quality](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/runs/deepseek-v41-flash-1214-arcflash-v150-beastllama-quality-4m-p5-tp2/CARD.md) | 91.22 | 53.63 | 6.393 s | 15/15 | 12/12 | 1.2988 |
| [Native · ds41-fast](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/runs/deepseek-v41-flash-1214-knapcio-ds41-fast-v0200-tp2/CARD.md) | 78.91 | 53.81 | 3.943 s | 15/15 | 11/12 | 1.2963 |

The first three runs use ArcFlash v1.5.0 on two ASUS GX10s. Both Plus-Ten runs
trim experts at 0.85. Sprint’s [fourth code answer](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/runs/deepseek-v41-flash-1214-arcflash-v150-plusten-sprint-p5-tp2/rigmark.json)
hit the 8,192-token limit. Quality keeps all six selected experts.
The native run uses ds41-fast v0.20.0 on two DGX Sparks. It missed the
statement-redaction task. Lower prompt negative log likelihood (NLL)
means the model assigned higher probability to the reference text.

<details>
<summary>How we selected the runs</summary>

We rebuilt the [board](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/site/data/leaderboard.json) with its
[pinned tools](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/build.py) and matched the file byte for byte.
Of 304 entries, 30 used DeepSeek V4.1 Flash in the two-device class.
Thirteen used [Protocol 5](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/protocol.json) and the 1214 model.
Ten specified low effort. All ten had complete matching checksums.
We selected two builds with their named presets from that group. Code and prose each use the median of five streams,
including reasoning. The decode checks cover normal completion and
structured output. They do not compile or test the generated code.
Hardware, clocks, quantization, routing, cache and prompts differ.

</details>

### One cable can carry two rails

Both stacks above report two RDMA rails. Our pair uses one at MTU 1500.
The [TP=2 cable guide](https://github.com/knapcio/ds41-fast/blob/99d4f8d4084ae444ba27bc0db1cffb5ef5d97197/docs/tp2.md) maps two RDMA devices to
one physical port. Check which devices carry traffic on both ends before
buying another cable. Compare payload rate and end-to-end latency
separately. Changing the network can interrupt serving.

[The switchless ring](https://github.com/knapcio/ds41-fast/blob/99d4f8d4084ae444ba27bc0db1cffb5ef5d97197/docs/switchless-ring.md) relays traffic
between opposite ranks on four machines. Keep two ranks directly connected.
[artik777’s experiments](https://github.com/artik777/DeepSeek-V4.1-Flash-1214-4x-DGX-Spark/blob/083215f4fc862b3e8a467eabd38003b208002436/docs/EXPERIMENTS.md) show why buffer
sizing needs a local sweep. On that ring, 16 MiB buffers made cold 128K
prefill slower than 4 MiB. Those settings belong to the four-node engine.

[Check packs, transfer sizes and engine guides](checkpoints.md) ·
[Earlier reference list](https://github.com/vincentkoc/deepseek-v4.1-flash-dgx-spark/blob/f6c2a39120878047428f9dd41ff6637f6d0c97b4/TUNING.md)
