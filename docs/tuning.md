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
./start.sh bench --warmup --repeat 6
```

A short startup request can leave the 4K workspace pending. The
benchmark checks that both GPUs allocated it and reports `workspace_rows`
when both succeed.

The command sends one 32K warmup, checks both ranks, then runs six
different 32K manifests in a fixed order. The final JSON keeps `warmup`
separate from `samples`. Only the six samples count toward the minimum,
median and maximum time to first text in milliseconds. Skip `--warmup`
if the pair is already warm. A wrong answer, cache hit, busy pair or
failed rank check cancels the series.

### Compare two profiles

Run the first three lookups on A then B. Reverse the order for the last
three so each profile goes first once. Use an idle pair and keep the clocks
and model fixed. The commands below warm up each new start. Step 3
continues on the same running pair.

Save each successful run in its own file. The status lines include
hostnames, so keep the files in a private directory on the controller.

```sh
WORK=$(mktemp -d "$HOME/spark-bench.XXXXXXXX")
```

| Step | Profile | Command | Seeds |
| --- | --- | --- | --- |
| 1 | A | `./start.sh bench --warmup --block 0 > "$WORK/a0"` | 11, 19, 23 |
| 2 | B | `./start.sh bench --warmup --block 0 > "$WORK/b0"` | 11, 19, 23 |
| 3 | B, still running | `./start.sh bench --block 1 > "$WORK/b1"` | 31, 37, 47 |
| 4 | A, restored | `./start.sh bench --warmup --block 1 > "$WORK/a1"` | 31, 37, 47 |

Compare the files in run order. This runs offline without `local.toml`.

```sh
./start.sh bench --compare "$WORK/a0" "$WORK/b0" "$WORK/b1" "$WORK/a1"
```

A positive `b_reduction_percent` means B reached the first text sooner
at the median. `b_faster_pairs` counts the seeds where B won. Ties count
separately. The command checks the seed order, answer flags and paired
input lengths. If any sample reports `workspace_rows`, all six samples
for that profile must report the same size. You supply the profile labels.

Use one controller for all four runs. It records each block’s start and
finish in Unix microseconds. The comparison rejects overlapping blocks,
swapped files and incomplete timestamps. Four older files without
timestamps still work. In that case `block_order_checked` is `false`.
Check their order against your run notes. Keep old and new files separate.

Each median uses all six samples. Averaging the two block medians can
give a different answer. Block 0 is the same as `--repeat 3`. These
prompts use fresh manifests with the same seeds as the [original 4K test](results.md#4k-prefill).

<details>
<summary>Use the same six prompts with another engine</summary>

Set `WORK` to an empty directory, then run this offline. Each line
contains a streaming Chat Completions `request` and its `expected` answer.

```sh
python3 -I -B scripts/client.py --export-lookups > "$WORK/lookups.jsonl"
```

Send just `request` to the other server, one at a time, in file order.
For ds41-fast, remove the TensorFold-only `draft` field. Start timing
before each request and stop at the first nonempty text delta. Read to
the end. Require the exact seal after trimming whitespace, a normal
stop, 32,768–32,896 input tokens, zero cached tokens and no reasoning
tokens. Check both ranks separately.

To compare saved [ArcFlash Quality runs](#other-engines-on-two-sparks),
check the workspace allocation on both ranks before recording
`workspace_rows` in each sample. Use `4096` for 4K and
[`8064` for 8K](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/a8d74737df4cdeff7cd7095ec65791cba918db50/scripts/config.sh).
Discard a run if either rank falls back. The offline comparison checks
the recorded values. It can't inspect the running engine.

</details>

If either rank falls back, stop the pair and run `./prepare.sh` without
the flag, then `./start.sh`. Keep the original files for this switch.
A new profile has its own cache. The first launch can take several minutes.

<details>
<summary>Compare retrieval, edits and prose on the same inputs</summary>

[Export the full set of streaming prompts](../scripts/prompts.py) without
contacting a server. Use an empty `WORK` directory. The ds41-fast version
omits `draft`. The two files otherwise contain the same requests and answers.

```sh
python3 -I -B scripts/prompts.py > "$WORK/tensorfold.jsonl"
python3 -I -B scripts/prompts.py --native > "$WORK/ds41-fast.jsonl"
```

Read in file order. Each line is a group. Send only the bodies in
`requests` to `/v1/chat/completions`. Start both requests in a `dual`
group together and finish the group before starting the next one.

In the export, `prompt_tokens` counts the user text for each lookup.
The [pinned tokenizer](../scripts/weights.lock.json) reproduced all 15
distinct counts. With thinking off, the 1214 chat template added four
tokens to each of the six 32K prompts. The first went from 32,800 to
32,804. Use the server’s input count to calculate prefill speed.

- Exclude `warmup` and `workspace`. Confirm the workspace on both ranks.
- On `measure`, compare the same seeds across two blocks of three.
  Track time to first text at 8K and 32K. Check input length within
  16 tokens of `prompt_tokens`. Reject cache hits and reasoning tokens.
- For `prose` and `dual`, require 256 output tokens per stream and
  overlapping text in the two-client case. Divide total output tokens
  minus one per stream by seconds from earliest first to latest last text.
- Check exact answers for edits, lookups and the twelve `holdout` tasks.
  Trim surrounding whitespace on seals. Elsewhere allow one final newline.
  Treat generated code as text. The last two `long` examples test
  retrieval with 65,558 and 122,922 tokens of user text.

This gives 60 requests in 52 groups. The exporter leaves timing, server
health and tool checks to the caller.

</details>

### Mia v1.7.2

For two people sharing the pair, test `PREFILL_FAST=1` with
`PREFILL_PIECES=1` first. This lets a short request run during a long
prefill. [Mia measured](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/308cad0fea33d3fddb29c8f4a483b84fa8ae1882/CHANGELOG.md#L3-L19)
4,121 tokens/s on a cold 32K prompt and 4,389 with pieces off.
Her run used two rails and the DERISKED checkpoint. We checked settings
offline on Linux ARM64. We haven't timed this version on our pair.

<details>
<summary>Match our two slots in Mia’s launcher</summary>

Use a separate [v1.7.2 checkout](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/308cad0fea33d3fddb29c8f4a483b84fa8ae1882/README.md).
In its `scripts/local.sh`, keep the worker and model paths and use
these settings. Clear any exported overrides first. Our launcher uses
[134 pinned patches](../scripts/sources.py) and ignores these settings.
Mia added 63 patches, including [changes to kernel planning](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/308cad0fea33d3fddb29c8f4a483b84fa8ae1882/zig/patches-upstream/0171-dsv41-0171-prune-Layer-39-CED-decoder-replay-and-enu.patch#L13-L36).

```sh
HOST=127.0.0.1 NCCL_RAILS=1 DERISKED=0
PARALLEL=2 CONTEXT=131072 POOL_TOKENS=262144 MAX_TOKENS=16384
VISION=0 SESSIONS=0 SESSION_DISK=0 DRAFTS=1 EXPERT_TOPP=''
KV_SPLIT=0 PF_4K=0 GM_GU2=0
PREFILL_FAST=1 PREFILL_PIECES=1
```

Compare `PREFILL_FAST=0` and `1` on this same build using the
[six fresh lookups](#compare-two-profiles). In a separate run, time a
short request during a long prefill. Level 1 splits rows across both
GPUs and adds 16 Engram reader threads per rank. Level 2 also
[rounds expert outputs and prunes experts during prefill](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/308cad0fea33d3fddb29c8f4a483b84fa8ae1882/scripts/config.sh#L659-L667),
even with `EXPERT_TOPP=''`.

Leave `KV_SPLIT=0`. The shell accepts `1` but the
[planner rejects split KV](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/308cad0fea33d3fddb29c8f4a483b84fa8ae1882/zig/patches-upstream/0200-dsv41-0200-prefill-split-pairs-kernels.patch#L2918-L2921).
The [4K preset and async Engram workers](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/308cad0fea33d3fddb29c8f4a483b84fa8ae1882/scripts/config.sh#L434-L456)
also conflict with fast prefill. Keep the default FP8 KV for this test.
An [FP4 KV run on a 2.53 bpw pack](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/395)
passed short prompts and crashed on longer ones.

</details>

<details>
<summary>Which DSpark changes can two slots use?</summary>

The [distributed top-k draft path](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/308cad0fea33d3fddb29c8f4a483b84fa8ae1882/zig/patches-upstream/0169-dsv41-0169-exact-distributed-top_k-draft-fast-path-a.patch#L645-L657)
requires every active row to sample with `top_k` from 1 to 64.
The greedy lookups won't exercise it. From our repository root, export
a separate [drafting comparison](results.md#speculative-decoding) with
the same sampling settings for both draft modes.

```sh
python3 -I -B scripts/prompts.py --draft-pairs |
  jq -c '.requests[] |= (.temperature = 1 | .top_k = 20)'
```

Compare drafting on and off within each build. To isolate the effect
of the upgrade, compare the two builds with drafting on and fast
prefill off. Track accepted drafts per round and time to first text.

Skip `DS_COMPACT_ADAPT=1` with two slots. Its [adaptive choice](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/308cad0fea33d3fddb29c8f4a483b84fa8ae1882/zig/patches-upstream/0174-dsv41-0174-adaptive-code-j3-dspark-and-r13-15-calib.patch#L68-L71)
needs at least three active slots and a sampled request.

[Single-Spark v2.0.0](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/126bd562b63e1f36eb77335e8a48c2bf59fee9c7/README.md)
uses a different 1.55 bpw quantization. Its [level 1](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/126bd562b63e1f36eb77335e8a48c2bf59fee9c7/scripts/config.sh)
enables the index kernel alone. It also defaults to `EXPERT_TOPP=0.85`.

</details>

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

## Two independent requests

Use both slots when two jobs are ready and the goal is to finish the
pair sooner. On three fresh pairs, [two callers](results.md#two-clients)
finished in 10.86 s together and 15.90 s sequentially. Median time from
dispatch to an individual answer rose from 7.89 to 10.63 s.

<details>
<summary>Send two separate requests and check all 100 records</summary>

From the repository root, [forward the port](setup.md#remote-clients)
and wait for both slots. This non-streaming example prints `[50, 50]`
and elapsed seconds. The timing study used streaming requests.

```sh
python3 -B - <<'PY'
from concurrent.futures import ThreadPoolExecutor
import json
from time import monotonic
from scripts.client import MODEL, api, health

def fields(items):
    if sorted(k for k, v in items) != ["n", "square"] or any(type(v) is not int for k, v in items):
        raise ValueError("Expected two integer fields")
    return dict(items)

def table(start):
    prompt = (f"Use integers {start} through {start + 49}. Return only a JSON array in order. "
              "Each item must have exactly two integer fields, n and square, where square is n*n.")
    data = api("/v1/chat/completions", dict(
        model=MODEL, messages=[dict(role="user", content=prompt)],
        temperature=0, reasoning_effort="low", max_tokens=8192))
    choice, = data["choices"]
    rows = json.loads(choice["message"]["content"], object_pairs_hook=fields)
    expected = [dict(n=i, square=i*i) for i in range(start, start + 50)]
    if data["model"] != MODEL or choice["finish_reason"] != "stop" or rows != expected:
        raise ValueError("Incomplete or incorrect table")
    return len(rows)

if not health()["idle"]:
    raise SystemExit("Wait for an idle pair.")
begin = monotonic()
with ThreadPoolExecutor(max_workers=2) as pool:
    counts = list(pool.map(table, [5, 75]))
print(counts, round(monotonic() - begin, 2))
PY
```

</details>

## KV memory per Spark

**Keep FP8 replicated for two 128K slots.** At our 262,144-token pool
size, splitting the compressed rows across both GPUs saves only
182 MiB per Spark. Each rank [sends selected rows](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/kv/split.zig)
to its peer. Measure that cost before enabling the split. With a
1,048,576-token pool the saving grows to about 730 MiB per Spark.

<details>
<summary>Check the pool size before increasing context</summary>

We ran TensorFold’s [layout code](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/kv/layout.zig#L99-L123)
and [pool accounting](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/sessions/pool.zig#L403-L421)
on ARM64 with Zig 0.17.0. We checked both ranks with the upstream
and ArcFlash sources. The table shows MiB of KV tensors **per rank**,
including the extra pages for null and discarded writes. Allow separate
space for weights, workspace, allocator overhead and the OS.

| Compressed rows | Bytes/token | 262,144 tokens | 1,048,576 tokens | 4,194,304 tokens |
| --- | ---: | ---: | ---: | ---: |
| FP8 replicated | 1,790 | 447.94 | 1,790.44 | 7,160.44 |
| FP8 split | 1,060 | 265.79 | 1,060.79 | 4,240.79 |
| FP4 replicated | 1,290 | 322.81 | 1,290.31 | 5,160.31 |
| FP4 split | 810 | 203.05 | 810.55 | 3,240.55 |

For 1214, layers 2, 8 and 14 store a row every two tokens. Layer 20
stores one per token. Multiply that total of 2.5 by the compressed
row size (584 or 384 bytes) plus the 132-byte index row. Splitting
halves only the compressed part. Bytes/token excludes the extra pages.

The [CUDA path](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/cuda_kv.zig#L190-L204)
uses FP8 by default. FP4 here is a sizing calculation. We haven't served
FP4 KV or tested million-token requests on this pair.

From the [pinned TensorFold checkout](../scripts/runtime.lock.json),
run the layout assertions without loading the model.

```sh
zig test -O ReleaseSafe --dep sessions \
  -Mroot=zig/src/families/deepseek_v41/kv/layout.zig \
  -Msessions=zig/src/sessions/pool.zig
```

</details>

[Mia’s optional display memory](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/README.md#L204)
uses [spark-attic](https://github.com/bertholomus/spark-attic/blob/47c6d47aab3c59ad832ba3add5f8aafd51ed4d49/README.md#L29-L52) on supported headless systems.
Our [launcher](../scripts/engine_config.py) disables it. A driver setting
alone won’t put the pool there. Check driver support and, if installed,
run `atticd --probe-display` to see whether a display is active.
Stop the borrowing engine before reconnecting a monitor. Moving our
entire pool would save at most 448 MiB per rank.

## Repeated turns

Both ranks already read [Engram rows](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/engram_rows_linux.zig)
from local NVMe. Run `./start.sh status` after startup. Look for
`Engram via io_uring` on **each** rank. `Engram reader unconfirmed` means
the tables opened but the startup log cannot confirm that reader. The
[reader comparison](results.md#engram-reads-from-nvme) covers four modes.

The portable launcher keeps saved sessions off.

In [a separate CLI trial](results.md#session-replay-from-nvme), three
chats competed for two slots. TensorFold restored all six follow-ups
from disk. At least one reply changed. [Snapshots](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/session_snapshot.zig)
can retain prompt data. Use synthetic conversations to test them.
They do not raise the active context limit.

<details>
<summary>Find the first changed reply after a restore</summary>

Use TensorFold’s [session CLI](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/session_slots_cli.zig#L62-L101)
on an isolated pair with three synthetic chats and two slots.
Set `TF_DSV41_SESSION_SLOTS_TURNS=3` and `TF_DSV41_SESSION_SLOTS_STEPS=14`.
Each reference needs at least 14 answer tokens.

1. Run with storage off, then RAM only, NVMe only and off again. Keep
   the references, order, seed and engine settings fixed. Give each
   run a new private output directory. On the leader, set
   `TF_DSV41_SESSION_SLOTS_FRESH="$fresh/replies.jsonl"` for the last
   three runs, where `fresh` is the first run’s output directory.
2. Check all nine replies. The [CLI comparison](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/session_slots_cli.zig#L116-L141)
   reports changes by chat and turn. Start with the first change in
   each chat. Later prompts include earlier answers. For each cache run,
   check `stats.json` for six hits on the chosen tier and zero on the other
   (`hits_ram` and `hits_disk`). Leave `TF_DSV41_SESSION_SLOTS_TIERS`
   unset. Setting it to `1` requires hits on both tiers.
3. If the fresh runs disagree, resolve that first. If both caches
   agree with each other but differ from fresh, check the shared
   restore path. If only NVMe differs, check disk save and restore.

Compare replies **within each message length**. We timed only 48-token
messages. The table shows how many of the 127 replay rows would come
from the previous snapshot for each chat (4,720, 4,704 and 4,721 initial
tokens, respectively).

| `TF_DSV41_SESSION_SLOTS_MSG` | Turn 2 | Turn 3 |
| ---: | ---: | ---: |
| 48 | 50, 50, 65 | 52, 52, 51 |
| 112 | 0, 0, 1 | 0, 0, 0 |
| 113 or 128 | 0, 0, 0 | 0, 0, 0 |

These counts assume a hit at the [last 16-token boundary before the prompt ends](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/kv/sched.zig#L7-L21).
The next prompt adds the 14-token reply and a new message. The decoder
[replays the last 127 prefilled rows](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/ced.zig#L34-L39)
before the final token.

To test a single row, use **112**. For the 4,721-token prompt, the snapshot ends at
row 4,719 (counting from zero). Turn 2 has 4,847 tokens, so replay starts
at that same row. With **113** new tokens, replay starts one row later.
Even with zero overlap, older KV pages can affect the answer.

</details>

## Expert routing

Both launcher profiles [use full routing](../scripts/engine_config.py).
We tested [a 0.85 threshold](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/cuda_model.zig#L319-L322) in a separate build.
It ran faster, but [all 18 prose outputs changed](results.md#expert-routing).
The launcher offers no switch for this experiment.

On a different checkpoint, RAD v0.102.0 on two Sparks reported median
code speeds of
[74.65 tok/s with six experts](https://github.com/enntity/sparkmodelbench/blob/fb9f0114f227e7ba0ab38466ac7e56e584fd03be/leaderboard/runs/deepseek-v41-flash-1214-rad-v01020-quality-tp2/rigmark.json)
and [84.08 tok/s with Turbo at 0.85](https://github.com/enntity/sparkmodelbench/blob/fb9f0114f227e7ba0ab38466ac7e56e584fd03be/leaderboard/runs/deepseek-v41-flash-1214-rad-v01020-turbo-tp2/rigmark.json).
All 15 user prompts differed even after removing the nonce. Both runs
had partial cache hits on 12 streams. [Turbo](https://github.com/enntity/sparkmodelbench/blob/fb9f0114f227e7ba0ab38466ac7e56e584fd03be/leaderboard/runs/deepseek-v41-flash-1214-rad-v01020-turbo-tp2/entry.json)
kept all six experts during fidelity scoring. To isolate the routing
change, replay identical requests against empty caches and check the
generated answers. Prompt NLL alone cannot measure this change.

Check answer quality after changing prompts too. In our [stock test](results.md#exact-answers),
asking for a shorter reply produced three wrong counts.

[REAP pruning](https://github.com/Libertai/deepseek-v41-flash-reap/blob/210ccebac92172fb58655c7b95f6a6776f57a641/README.md)
produces different weights. It needs a compatible loader and its own
quality tests. The [0.85 routing test](results.md#expert-routing) kept
all the original experts. We [verified the pruned weights](checkpoints.md#make-a-reap-copy-from-mia)
but have yet to measure answer quality with them.

## Other engines on two Sparks

Start with Mia’s weights and full routing in [ArcFlash Quality](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/a8d74737df4cdeff7cd7095ec65791cba918db50/scripts/config.sh).
Match the slots, context and prefill batch. Leave sessions off and
use a fresh prompt for every timing. Change one profile at a time.

| Trial | Check before timing |
| --- | --- |
| Quality 4K → 8K | Same Mia weights. Verify the workspace size on both ranks. |
| [Plus-Ten + Turbo](checkpoints.md#prepare-a-plus-ten-copy-for-arcflash) | Check both Engram projections. This trial changes the weights and sets the decode expert threshold to 0.85. |
| [REAP](checkpoints.md#build-for-reap-or-test-fixed-widths) | Use the 256-expert model and a matching engine and kernel build. The draft still uses 128. |
| [ds41-fast](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/docs/tp2.md) | Pack the original checkpoint for two ranks. Check local disk reads separately for experts and Engram. |

<details>
<summary>Match our request limits in ArcFlash</summary>

Use these overrides in ArcFlash’s `scripts/local.sh` with a clean
environment and the stock Mia pack. Keep host and model paths local.

```sh
PROFILE=quality DERISKED=0 EXPERT_TOPP="" PF_EXPERT_TOPP=0
PARALLEL=2 CONTEXT=131072 POOL_TOKENS=262144 KV_SPLIT=0
VISION=0 SESSIONS=0 SESSION_DISK=0 SESSION_MARKS=0 DRAFTS=1
CED_DEVICE=0 CED_DRAFT_VALID=0
PF_4K=1 PF_8K=0
```

Keep `CED_DEVICE=0` for this test. [ArcFlash v1.5.0](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/a8d74737df4cdeff7cd7095ec65791cba918db50/scripts/config.sh#L727-L728)
enables device replay even with sessions off. The engine
[requires a session store](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/a8d74737df4cdeff7cd7095ec65791cba918db50/zig/patches-upstream/0274-dsv41-opt-in-device-side-CED-terminal-ring-reuse-for.patch#L337-L346)
and [accepts one or eight replay slots](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/a8d74737df4cdeff7cd7095ec65791cba918db50/zig/patches-upstream/0274-dsv41-opt-in-device-side-CED-terminal-ring-reuse-for.patch#L132-L136).
Leaving replay on can stop startup with `TerminalFailed`.
[v1.6.1](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/36bad31b8f8447598755eded3dbd400ae613ef6d/scripts/config.sh#L700-L709)
supports two slots and skips device replay when sessions are off.
`DRAFTS=1` keeps speculative decoding on in both versions.

For the second run, change the last line to `PF_4K=0 PF_8K=1`.
We checked the generated settings offline. The two configurations request
4,096 and 8,064 rows. The 8K preset also enables Engram workspace reuse.
The leader’s `serve knobs` line shows the requested size. Send an
uncached prompt longer than 8,064 tokens and check both rank logs for
`prefill 4K` or `prefill 8K` followed by the workspace allocation.
Discard the run if either rank falls back to smaller segments.

If testing bulk RoCE, look for `tp roce bulk: active` on the leader.
ArcFlash’s [bulk probe](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/a8d74737df4cdeff7cd7095ec65791cba918db50/zig/patches-upstream/0011-fabric-tp-wire-opt-in-dual-HCA-BulkChannel-for-large.patch#L817-L841)
can leave large gathers on NCCL even when the main RoCE link is up.
This message confirms the probe. Use traffic counters to measure bytes.

</details>

<a id="arcflash-prefill"></a>

<details>
<summary>Test prefill and NVMe read-ahead in ArcFlash 1.7.1</summary>

Build [1.7.1](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/releases/tag/v1.7.1)
separately from the 1.5.0 builds. Use the same Quality overrides,
choose one prefill size and start with all four [runtime switches](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/aa0783b911d95de9c8e82933720779e7bf9b291f/scripts/config.sh#L1852-L1863)
off. Change one at a time in `scripts/local.sh`. Replay the same uncached
text prompts and compare time to first token, disk reads and exact answers.

| Setting to try | What to check |
| --- | --- |
| [`PF_SEARCH_SPLIT=all`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/aa0783b911d95de9c8e82933720779e7bf9b291f/zig/patches-upstream/0313-dsv41-prefill-row-split.patch#L507-L545) | Splits search rows between ranks on eligible blocks that have no existing owner. Keep `KV_SPLIT=0`. |
| [`PF_ROUTER_SPLIT=1`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/aa0783b911d95de9c8e82933720779e7bf9b291f/zig/patches-upstream/0313-dsv41-prefill-row-split.patch#L519-L539) | Splits routing for text batches of at least 128 rows. Both splits need two EXL3 ranks, replicated KV and `PF_TBO=0`. |
| [`ENGRAM_BULK=16`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/aa0783b911d95de9c8e82933720779e7bf9b291f/zig/patches-upstream/0314-dsv41-engram-bulk.patch#L57-L70) | Look for [`16 bulk readers`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/aa0783b911d95de9c8e82933720779e7bf9b291f/zig/patches-upstream/0314-dsv41-engram-bulk.patch#L436-L445). Only nonurgent `io_uring` read-ahead above 512 disk extents uses them. Sixteen is the [upstream test value](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/aa0783b911d95de9c8e82933720779e7bf9b291f/scripts/test_v171_knobs.py#L44-L51). |
| [`PF_IX=1`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/aa0783b911d95de9c8e82933720779e7bf9b291f/zig/patches-upstream/0315-dsv41-prefill-ix.patch#L437-L441) | Enables a CUDA path for [eligible paged FP8 calls](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/aa0783b911d95de9c8e82933720779e7bf9b291f/zig/patches-upstream/0315-dsv41-prefill-ix.patch#L364-L379) only with `STREAM_RB=2`. |

**Give `PF_IX` its own baseline.** Quality defaults to
[`STREAM_RB=4`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/aa0783b911d95de9c8e82933720779e7bf9b291f/scripts/config.sh#L415).
Switching to 2 also drops [`STREAM_LAYOUT=4`](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/aa0783b911d95de9c8e82933720779e7bf9b291f/scripts/config.sh#L804-L814)
from the kernel build settings. Prepare matching kernels with
`STREAM_RB=2`, then compare `PF_IX=0` and `PF_IX=1` on that same build.
The [CUDA availability message](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/aa0783b911d95de9c8e82933720779e7bf9b291f/zig/patches-upstream/0315-dsv41-prefill-ix.patch#L298-L302)
alone cannot tell you which kernel ran.

We checked all 16 on/off combinations at both 4,096 and 8,064 rows
offline. At a fixed width and default `STREAM_RB`, only the requested
runtime flags changed. Run `python3 -B scripts/test_v171_knobs.py` in a
clean ArcFlash checkout to check upstream’s flag handling without a GPU.

</details>

<a id="native-server"></a>

<details>
<summary>Use the prebuilt ds41-fast server on two Sparks</summary>

Use [v0.20.3](https://github.com/knapcio/ds41-fast/releases/tag/v0.20.3) to match
the version in our [packaging test](results.md#packaging-ds41-fast).
For long prompts, try [v0.21.0](https://github.com/knapcio/ds41-fast/releases/tag/v0.21.0)
with the same native packs and Engram tables. We haven’t timed inference
with either version.

Download the Linux ARM64 server and the SM121a CUDA 13.5 library for a
direct cable. Copy both files to each Spark. Set the same version below
on both machines and run this from each download directory.

```sh
(
  set -eu
  version=v0.20.3
  case "$version" in
    v0.20.3)
      server=98d236c2e739a2a7a93e9b3f4cf7ab6c278aa438b275d59a2a30ac91518b6ad7
      library=7e3229bbb56fbac7f5dbe13fb57c165b7d5e0868babbb424bb2a23b6a82b085f
      ;;
    v0.21.0)
      server=de4d42ca297cc5a7014c296d72523a2b3f1c5f98494080156f278c724ab92e86
      library=ba5621e0bba4f3f883f4fbb924db7cdde38beeb000acfdd12b2472fddfc53423
      ;;
    *) exit 1 ;;
  esac
  bin="ds41-serve-$version-linux-arm64"
  lib="libds41_fast-$version-sm121a-cuda135.so"
  printf '%s  %s\n' "$server" "$bin" "$library" "$lib" | sha256sum -c -
  mkdir -m 700 "ds41-$version"
  install -m 755 "$bin" "ds41-$version/ds41-serve"
  install -m 644 "$lib" "ds41-$version/libds41_fast.so"
)
```

Use the launcher from the same release
([v0.20.3](https://github.com/knapcio/ds41-fast/tree/41d62cd9e425e62bd2451160ff98dc830745b694/scripts)
or [v0.21.0](https://github.com/knapcio/ds41-fast/tree/8d356776ea2e5e7976ac6053281351bd7718d70f/scripts)).
Stop both ranks before switching. In `cluster.conf`, point `DS41_SERVE_BIN`
and `DS41_LIB` at the absolute paths in the new folder. Switch both back
to roll back. The [startup protocols](https://github.com/knapcio/ds41-fast/blob/8d356776ea2e5e7976ac6053281351bd7718d70f/docs/running.md#upgrading-from-an-earlier-version)
differ across v0.20.3 (28), v0.20.4 (29) and v0.21.0 (30).

On kernel 7.0 with driver 580, compare the `[ds41_memory]` lines at startup.
The [v0.20.4 page sorting change](https://github.com/knapcio/ds41-fast/blob/2dc58b28b95ed6dd900ae706dc76ae9b6d1b7564/include/ds41_page_kinds.hpp#L119-L131)
allows up to 2% unmatched pages. Record startup time separately from decode.

Set `DS41_CUDA_LIB_DIR` to a directory with matching `libcublasLt.so.13`
and `libcublas.so.13`. Mixing versions can crash image requests.
[Upstream tested](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/docs/running.md#optional-side-by-side-cuda-13579-build-ptx-9192)
13.1.1.3 and 13.11.0.59. If using 13.11.0.59, keep it separate
from system CUDA and off `LD_LIBRARY_PATH`.

</details>

<a id="native-scale-packing"></a>

<details>
<summary>Speed up compact expert packing in ds41-fast</summary>

The [optional patch](../scripts/native_scales.patch) uses NumPy to encode
all rows in a scale table together. A TP2 expert has 7,424 rows. Rows with
a range above three still go into the original wide pool, in order.
TensorFold preparation is unchanged.

Use a clean [v0.20.3 checkout](https://github.com/knapcio/ds41-fast/tree/41d62cd9e425e62bd2451160ff98dc830745b694)
or [v0.21.0 checkout](https://github.com/knapcio/ds41-fast/tree/8d356776ea2e5e7976ac6053281351bd7718d70f).
We checked that both releases have the same `pack/pack_model_1214.py`.
Set `RECIPE` to the absolute path of this recipe. Run the following from
the ds41-fast root with NumPy installed. No weights are needed for the check.

```sh
(
  set -eu
  patch="$RECIPE/scripts/native_scales.patch"
  echo 'a9223a6d9fe95b5c88e67246d61fb8c663d2a93b4b24a578b2426aede0a8755a  pack/pack_model_1214.py' | sha256sum -c -
  git apply --check "$patch"
  git apply "$patch"
  echo '5757a589a852d36277ffd371692924f62968fa87c8b127b1205b5dad97c3239f  pack/pack_model_1214.py' | sha256sum -c -
  python3 -B pack/check_compact_scales.py
)
```

The check compares every byte with the scalar encoder and decodes back to
the input. If it passes, pack as usual. To undo the change, run
`git apply -R "$RECIPE/scripts/native_scales.patch"` in the same checkout.

| Synthetic TP2 input | Scalar median | NumPy median |
| --- | ---: | ---: |
| 184 wide rows | 7.7703 ms | 0.2465 ms |
| All narrow | 7.8961 ms | 0.2159 ms |
| 64 bytes left in the wide pool | 8.1096 ms | 0.2730 ms |
| 184 wide rows, new seeds | 7.9860 ms | 0.2531 ms |

We used a Linux ARM64 container with a two-CPU limit, Python 3.11.2 and
NumPy 2.1.0. Each seed ran scalar, NumPy, NumPy, scalar after a warmup.
The mixed sets used 12 seeds each and the other sets used six each.
Each timing covers one 200,704-byte scale region in memory. Full checkpoint
packing, SSD I/O and inference were outside the timer.

</details>

<a id="native-expert-io"></a>

<details>
<summary>Check a native ds41-fast pack and measure cold reads</summary>

Use [the TP2 packer](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/docs/tp2.md#pack-the-model) in a separate
checkout. Point `MODEL` at the [original 1214 checkpoint](checkpoints.md#what-the-files-contain)
with all 48 shards. The dry run reads headers without writing a pack.

```sh
python3 pack/pack_model_1214.py --model-dir "$MODEL" --world-size 2 \
  --all-ranks --dry-run
```

On the original 1214 headers, `shards_touched` is **48** and
`tensors_packable` is **3,921**. Shards 47 and 48 contain projections
as well as the four embedding tensors the packer leaves external.
With `split_experts_bin` enabled, `experts_bin_est` reports 15,360
experts and 138,979,311,616 bytes per rank for the compact expert file.

Check the tokenizer before packing hundreds of GB. With the
[exporter’s Python dependencies](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/pack/export_engram_hash_1214.py)
installed, run this in the ds41-fast checkout.

```sh
(
  set -eu
  check=$(mktemp -d)
  trap 'rm -f "$check/host" "$check/engram_hash_meta_1214.bin" && rmdir "$check"' EXIT
  c++ -std=c++17 -O2 -I include -I kernels tests/test_engram_exact_host.cpp -o "$check/host"
  python3 pack/export_engram_hash_1214.py --tokenizer "$MODEL/tokenizer.json" \
    --out-dir "$check" --self-test --host-test "$check/host"
  (cd "$check" && echo 'f599529a0e72e25c66644add5b3d7966600246d3c90e3fd2b6f061fc3183dbd7  engram_hash_meta_1214.bin' | sha256sum -c -)
)
```

On ARM64 CPU we matched all 48 row IDs in each of 40 cases against the
Python reference. We also compared all 129,280 token mappings and both
layers’ hash parameters with ArcFlash for Mia, Plus-Ten and REAP. They
agree. The file formats differ, so use each engine’s own exporter.
[Build the 256-expert binary](checkpoints.md#build-for-reap-or-test-fixed-widths)
before running the map generator on REAP. The 384-expert build rejects it.

Follow the packer guide to build both ranks. Keep the compact expert
files, run the auxiliary exporter with `--split-engram --cert-int8`,
then create the tokenizer hash table in the pack directory. Each rank
needs its five data files and the five shared files listed in the guide.

For uncached prompts, set `DS41_PREFIX_PARK=0`, `DS41_PREFIX_INFLIGHT_SHARE=0`
and `DS41_NVME_KV=0` on both ranks. Enable
[`DS41_TP2_PROFILE_NVME=1`](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/docs/tuning.md) for diagnostics.
Check both logs for `NVMe offload ready`, `o_direct=1` and both
Engram layers with `uring=1`. Save a separate log per rank through
clean shutdown. The [prefill summary](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/include/ds41_tp2_nvme_proxy.hpp#L2675-L2693)
has no rank field. It can be [absent after an all-hot run](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/include/ds41_tp2_nvme_proxy.hpp#L2421-L2429).
Report missing samples as inconclusive.

Pass one complete log per rank from v0.20.3, v0.20.4 or v0.21.0.
Use the compact pack with one server start per log. Keep raw logs private.

```sh
python3 scripts/expert_io.py rank0.log rank1.log
```

The command prints a JSON summary for each rank. `resident.bytes` is the
[compact slot size](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/src/runtime/22_init_lifecycle.cuh#L2588-L2590)
times the [number of resident slots](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/src/runtime/22_init_lifecycle.cuh#L3533-L3539).
At 9,048,064 bytes per slot, 9,600 slots use **80.90 GiB per Spark**
before staging buffers, KV and other weights. All 40 × 384 slots would
need **129.43 GiB** per Spark. Slot count alone cannot predict hit rate.

Check `page_sorting` on both ranks before comparing decode speed.
The [weight reports](https://github.com/knapcio/ds41-fast/blob/2dc58b28b95ed6dd900ae706dc76ae9b6d1b7564/src/ds41_page_kinds.cu#L264-L295)
give the size of each allocation that used sorting. The script adds
those sizes (`weight_mib`) and the portion sorted (`sorted_weight_mib`).
`weight_fallbacks` counts attempts that skipped sorting. Those lines
omit the allocation size.

The [expert-slot pool](https://github.com/knapcio/ds41-fast/blob/2dc58b28b95ed6dd900ae706dc76ae9b6d1b7564/src/ds41_page_kinds.cu#L356-L372)
has its own result. `slot_pools` counts reports of `sorted`, `one_kind`
(only one page type) and `unsorted`. A missing field means no matching
report. Keep these startup totals separate from resident bytes and
decode reads. Compare both ranks even when their slot counts match.

**Prefill.** `prefill` reports the cold expert bank’s totals at shutdown.
[Each sweep](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/include/ds41_tp2_nvme_proxy.hpp#L2517-L2547) used resident experts only (`all_hot`),
fetched the missing experts it needed (`sparse`) or requested all
nonresident experts in that layer (`bulk`). `cold_exp` counts completed
expert reads, including repeats. `cold_bytes` is that count times
the file stride. `nvme_wait_ms` measures [time waiting for reads](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/include/ds41_tp2_nvme_proxy.hpp#L2640-L2659).
It excludes work done while the reads were in flight.

A missing summary gives `null`. It doesn't establish zero reads.
The tool rejects repeated summaries, failed reads and totals that
disagree with the compact file layout. Keep these process totals
separate from the sampled decode interval.

**Decode.** `decode` covers the first through last proxy sample in each log.
It stays `null` until the request counter advances between samples.
Check `from_reqs` and `to_reqs` before comparing runs. Each rank
reports its own interval. `demand_gb_s` uses the change in logged
MiB and wait time, so short intervals lose precision to rounding.

The counters are cumulative. The proxy logs every 4,000
internal requests and [again on shutdown](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/include/ds41_tp2_nvme_proxy.hpp#L587-L594).
Use the change in `cold_mib` to measure how much data [demand reads](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/include/ds41_tp2_nvme_proxy.hpp#L2086-L2091)
still needed after read-ahead. `ahead_mib` measures the MiB submitted
in advance. `ahead_hit_mib` measures how much of that data the engine
used. Keep hits out of the read total. A hit can use data read earlier.

For example, if `cold_mib` rises from 600 to 856 and `nvme_wait_ms`
from 250 to 378, that rank needed 256 MiB during 128 ms of read wait.
The [engine's rate calculation](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/include/ds41_tp2_nvme_proxy.hpp#L2212-L2228)
for `eff_gbps` uses bytes per nanosecond. The interval rate is **2.10 GB/s**
(`256 × 2²⁰ / (128 × 10⁶)`). Skip the rate if the wait delta is zero.
For MiB per token, use the API's generated token count for that same
interval. `reqs` counts internal requests.

</details>

<details>
<summary>Test ds41-fast’s NVMe KV cache with a synthetic conversation</summary>

The [optional KV tier](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/docs/running.md#nvme-tier-optional)
stores conversation tokens and KV state **unencrypted on both drives**.
Keep it off for shared service and cold benchmarks. This test uses the
native v0.20.3 server on an isolated pair. Engram and expert reads work
without this cache.

Use a fresh private directory on local NVMe at the same path on each
Spark. Allow **96 GiB free per host** with the [defaults](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/include/ds41_nvme_kv_tier.hpp#L61-L78)
(32 GiB file plus 64 GiB reserve). In the [upstream launcher](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/scripts/cluster_start.sh),
merge these settings into the existing one-line `DS41_ENV` array in
`cluster.conf`. Replace the example directory and any duplicate keys.

```sh
DS41_ENV=(DS41_PREFIX_PARK=1 DS41_KV_PACKED_ONLY=1 DS41_NVME_KV=1 DS41_NVME_KV_DIR=/path/to/private-test)
```

1. Look for [`nvme_kv ON` on both ranks](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/src/engine/10b_nvme_kv.cuh#L201-L216).
   The server can start even if the tier stays off.
2. From this recipe, extract one synthetic 32K lookup from the
   [native export](../scripts/prompts.py). Send the JSON body to
   `/v1/chat/completions`. Expect `adfb3cbfa495` and zero cached tokens.
   Record the time to first text.

   ```sh
   python3 -I -B scripts/prompts.py --native | python3 -I -B -c '
   import json, sys
   group, = (g for g in map(json.loads, sys.stdin)
             if g["case"] == "lookup32768" and g["seed"] == 11)
   print(json.dumps(group["requests"][0], separators=(",", ":")))
   '
   ```

3. Give the service at least a minute idle. On each Spark check
   `python3 scripts/nvme_kv_ctl.py status --dir /path/to/private-test`
   from the ds41-fast checkout. Wait for the [stored entry](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/scripts/nvme_kv_ctl.py).
4. Restart both ranks cleanly with identical weights, library and settings.
   Send the same request before any other traffic. Require matching
   [restore records](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/src/engine/10b_nvme_kv.cuh#L890-L903)
   on both ranks, a positive `usage.prompt_tokens_details.cached_tokens`
   and the same answer. Report time to first text after restore separately.
   Timing alone cannot prove a disk hit.

Before returning to shared use, follow the upstream cleanup instructions
for **only the two test directories**. Check both with `status`.
Turning the feature off leaves stored conversations on disk.

</details>

**Community results.** These are selected [Spark Model Bench](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/README.md)
runs in the 28 December 2026 snapshot, including alternate profiles.
Each name opens the raw run card. See [our local decode results](results.md#spark-model-bench)
for the same protocol on one rail. The prompts and deployments differ.

| Pack and profile | Code tok/s | Visible code | Prose tok/s | Cold 32K | Decode | Go tests | Tasks | Short NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Plus-Ten 2.8 · Turbo](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/runs/deepseek-v41-flash-1214-arcflash-v150-plusten-turbo-4m-p5-tp2/CARD.md) | 102.18 | [38.94 s](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/runs/deepseek-v41-flash-1214-arcflash-v150-plusten-turbo-4m-p5-tp2/rigmark.json) | 67.99 | 5.115 s | 15/15 | 5/5 | 12/12 | 1.3057 |
| [Plus-Ten 2.8 · Sprint](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/runs/deepseek-v41-flash-1214-arcflash-v150-plusten-sprint-p5-tp2/CARD.md) | 105.42 | [42.85 s](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/runs/deepseek-v41-flash-1214-arcflash-v150-plusten-sprint-p5-tp2/rigmark.json) | 66.84 | 5.150 s | 14/15 | 4/5 | 12/12 | 1.3057 |
| [BeastLlama 3.0 · Quality](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/runs/deepseek-v41-flash-1214-arcflash-v150-beastllama-quality-4m-p5-tp2/CARD.md) | 91.22 | [61.35 s](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/runs/deepseek-v41-flash-1214-arcflash-v150-beastllama-quality-4m-p5-tp2/rigmark.json) | 53.63 | 6.393 s | 15/15 | 4/5 | 12/12 | 1.2988 |
| [Native · ds41-fast](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/runs/deepseek-v41-flash-1214-knapcio-ds41-fast-v0200-tp2/CARD.md) | 78.91 | [57.20 s](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/runs/deepseek-v41-flash-1214-knapcio-ds41-fast-v0200-tp2/rigmark.json) | 53.81 | 3.943 s | 15/15 | 4/5 | 11/12 | 1.2963 |
| [JANGHT 2.97 · Ocean’s 12](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/runs/deepseek-v41-flash-1214-oceans12-3bpw-tp2/CARD.md) | 94.05 | [47.18 s](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/runs/deepseek-v41-flash-1214-oceans12-3bpw-tp2/rigmark.json) | 66.97 | 6.644 s | 15/15 | 4/5 | 12/12 | 1.3173 |

**Only Turbo passed all three checks in the table.**
All 15 streams finished, all five Go packages passed and all 12 tasks succeeded.
Sprint had the highest code rate. Turbo showed code **3.92 s earlier**.
Median time to finish was 48.42 s for Turbo and 52.70 s for Sprint.
Sprint’s fourth code stream hit the 8,192-token cap. Both use
a 0.85 expert threshold. Quality keeps all six selected experts.
All three ran ArcFlash v1.5.0 on two ASUS GX10s.

The other two rows used DGX Sparks. Native ds41-fast v0.20.0 missed the
statement-redaction task. [Ocean’s 12](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/runs/deepseek-v41-flash-1214-oceans12-3bpw-tp2/entry.json)
uses a different fine-tune and skips experts. Lower prompt negative log
likelihood (NLL) means higher probability on the reference text.

A separate [Sprint v1.6.0 run](https://github.com/enntity/sparkmodelbench/blob/b177e248c215bd1c56dc94495f16d536ff14866e/leaderboard/runs/deepseek-v41-flash-1214-arcflash-v160-plusten-sprint-p5-tp2/CARD.md)
on two GX10s also passed all three checks. All five Go packages passed
their 11 generated tests under `go test -race`. At 100.87 code tokens/s,
the [median first token](https://github.com/enntity/sparkmodelbench/blob/b177e248c215bd1c56dc94495f16d536ff14866e/leaderboard/runs/deepseek-v41-flash-1214-arcflash-v160-plusten-sprint-p5-tp2/rigmark.json)
arrived at 0.30 s, visible code at **41.88 s** and the stream finished
at 52.98 s. The [32K prompt](https://github.com/enntity/sparkmodelbench/blob/b177e248c215bd1c56dc94495f16d536ff14866e/leaderboard/runs/deepseek-v41-flash-1214-arcflash-v160-plusten-sprint-p5-tp2/prefill-32768.json)
took 5.125 s cold and 0.050 s on replay with 32,767 tokens cached.
Use the cold number for a new document.

<details>
<summary>Which measurements can I compare?</summary>

We rebuilt the 28 December [board](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/site/data/leaderboard.json) with its
[pinned tools](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/build.py) and matched the published file byte for byte.
Of 304 entries, 30 used DeepSeek V4.1 Flash in the two-device class.
Thirteen used [Protocol 5](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/protocol.json) and 1214.
Ten specified low effort. We show five of those ten. All 13 sets of
listed checksums matched.

Code and prose rates are medians of five streams including reasoning. Visible code
measures time to first content. Cold 32K uses time to first token.
The decode checks cover normal completion and structured output.
Separately, we ran each Go answer against the tests it generated under
Go 1.26.4 with the race detector in an offline Linux ARM64 container.
We saved the two code blocks as implementation and tests without fixes.
Of 50 low-effort answers, 44 passed, two failed to build, three failed
their own tests and one stopped early. The third Quality answer failed
to build. We isolated the five build and test failures. Both compiler
errors reproduced and all three failing tests failed on three more runs.
These checks do not affect the board’s score. Passing tests
written by the same model cannot establish full correctness.

Save a run’s `rigmark.json` and run this beside it to see median seconds
to first token, visible text and finish. Prompt details, clocks, hardware and weights vary.

```sh
python3 -I -B - <<'PY'
import json
from statistics import median

with open("rigmark.json", encoding="utf-8") as data:
    groups = json.load(data)["decode"]
for task, group in groups.items():
    runs = group["runs"]
    times = {}
    for key in ("ttft_seconds", "time_to_first_visible_seconds", "wall_seconds"):
        values = [row.get(key) for row in runs]
        if not values or None in values:
            raise SystemExit(f"{task} lacks {key}")
        times[key] = round(median(values), 2)
    print(task, group["completion_gate"], times)
PY
```

</details>

### One cable can carry two rails

Our pair uses one rail at MTU 1500. Nine of ten low-effort runs in the
28 December snapshot report two RDMA rails. Ocean’s 12 leaves the count
unspecified. The [TP=2 cable guide](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/docs/tp2.md)
shows how two RDMA devices can share one physical port.

Our [TensorFold launcher](../scripts/rank_runtime.py) selects one device
per Spark. If you test a dual-rail build, compare counters on both devices
during a large transfer. For each RoCE post, Mia’s [sender and receiver](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/zig/patches-upstream/0025-roce-single-hca-32kb.patch)
use one rail up to [4,096 padded bytes](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/zig/patches-upstream/0029-roce-single-hca-4kb.patch).
With two rails configured, 4,112 bytes use both. A short reply alone
can give a misleading picture of the link.

An explicit [TensorFold device list](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/fabric/tp/roce_pick.zig#L147-L163)
takes precedence over the automatic rail count. The verbs transport reads a [GID index per device](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/fabric/tp/roce_verbs.zig#L109-L123)
and uses the [smaller active MTU](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/fabric/tp/roce_verbs.zig#L367-L374)
of each matched pair.

For **ds41-fast with two ranks and one cable**, run `rdma link` and
`show_gids` on each Spark. Match each device to the RoCE v2 row for
its cable address. Check the GID indices before starting either rank.

| Build | What `DS41_VERBS=hca0:3,hca1:7` selects |
| --- | --- |
| [v0.20.3](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/src/engine/04_net_helpers.cuh#L45-L75) and [v0.21.0](https://github.com/knapcio/ds41-fast/blob/8d356776ea2e5e7976ac6053281351bd7718d70f/src/engine/04_net_helpers.cuh#L45-L75) | Index 3 on [both rails](https://github.com/knapcio/ds41-fast/blob/8d356776ea2e5e7976ac6053281351bd7718d70f/src/rdma_direct4.cpp#L1065-L1066). Use these builds only if the two rows share an index. |
| [Source at `c7c8608`](https://github.com/knapcio/ds41-fast/blob/c7c86085204c53e0ac4afb53ccc80f115e7b34a4/src/engine/06_cluster_mesh.cuh#L604-L609) | Index 3 on the first device and 7 on the second. The [transport](https://github.com/knapcio/ds41-fast/blob/c7c86085204c53e0ac4afb53ccc80f115e7b34a4/src/rdma_direct4.cpp#L1191-L1212) keeps them separate. |

Replace the example names and numbers with your own. Even on that newer
build the [launcher](https://github.com/knapcio/ds41-fast/blob/c7c86085204c53e0ac4afb53ccc80f115e7b34a4/scripts/cluster_start.sh#L383-L391)
requires numeric indices and [passes the same list to both Sparks](https://github.com/knapcio/ds41-fast/blob/c7c86085204c53e0ac4afb53ccc80f115e7b34a4/scripts/cluster_start.sh#L1153-L1157).
If the mapping differs across hosts, stop before launch. The engine
[understands `:auto`](https://github.com/knapcio/ds41-fast/blob/c7c86085204c53e0ac4afb53ccc80f115e7b34a4/tests/test_roce_gid_host.cpp#L116-L128),
but `cluster_start.sh` rejects it. Changing the launcher alone leaves
the older engine’s GID selection unchanged.

Check for two distinct devices in each rank’s mesh log and verify traffic
on both during the same transfer. The direct transport in
[v0.20.3](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/src/rdma_direct4.cpp#L385-L495) and
[v0.21.0](https://github.com/knapcio/ds41-fast/blob/8d356776ea2e5e7976ac6053281351bd7718d70f/src/rdma_direct4.cpp#L400-L497) sets the RDMA path MTU
to 1,024 bytes. Raising the interface MTU alone leaves it unchanged.

[The switchless ring](https://github.com/knapcio/ds41-fast/blob/41d62cd9e425e62bd2451160ff98dc830745b694/docs/switchless-ring.md) relays traffic
between opposite ranks on four machines. Keep two ranks directly connected.
[artik777’s experiments](https://github.com/artik777/DeepSeek-V4.1-Flash-1214-4x-DGX-Spark/blob/083215f4fc862b3e8a467eabd38003b208002436/docs/EXPERIMENTS.md) show why buffer
sizing needs a local sweep. On that ring, 16 MiB buffers made cold 128K
prefill slower than 4 MiB.

Two four-Spark runs from Spark Model Bench show why topology alone can’t
predict speed. These are medians of three cold prompts and five code prompts.

| Four-Spark setup | First token at 32K | Code tokens/s |
| --- | ---: | ---: |
| [artik777 v1.2.0](https://github.com/enntity/sparkmodelbench/blob/b1a1fea8ff02efbc9060209cb4bac4415c4bde00/leaderboard/runs/deepseek-v41-flash-1214-artik777-w42b-v120-tp4/CARD.md) · switch, modified W42B | 1.48 s | 173.36 |
| [BlackfoldX v1.0.0](https://github.com/enntity/sparkmodelbench/blob/b1a1fea8ff02efbc9060209cb4bac4415c4bde00/leaderboard/runs/deepseek-v41-flash-1214-blackfoldx-v100-tp4/CARD.md) · mesh, stock 1214 weights | 1.85 s | 139.95 |

One idea worth testing on two Sparks is [BlackfoldX’s routing policy](https://github.com/enntity/sparkmodelbench/blob/b1a1fea8ff02efbc9060209cb4bac4415c4bde00/leaderboard/runs/deepseek-v41-flash-1214-blackfoldx-v100-tp4/entry.json).
During decode in layers 2–38, a batch of one keeps at least three
experts below 65K tokens and all six from 65K onward. A batch of two
or more keeps at least two. Test each case against six experts on
identical prompts. Check answers as well as speed. The run’s
log-probability test disables this shortcut.

[Check packs, transfer sizes and engine guides](checkpoints.md) ·
[Earlier reference list](https://github.com/vincentkoc/deepseek-v4.1-flash-dgx-spark/blob/f6c2a39120878047428f9dd41ff6637f6d0c97b4/TUNING.md)
