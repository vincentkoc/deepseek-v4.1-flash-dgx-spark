# Measured on one link

Two 128 GB DGX Sparks, one 200 Gb/s RoCE v2 rail, MTU 1500, 580-series
drivers and stock clocks. We used 1214 EXL3 with DSpark, two slots,
a 262,144-token pool and local Engram tables. Unless a section says
otherwise, tests used 2K prefill, full routing and no saved sessions.
Thinking was off unless a test specifies a reasoning effort.

[Speculative decoding](#speculative-decoding) · [Spark Model Bench](#spark-model-bench) · [4K prefill](#4k-prefill) · [Paired lookups](#two-questions-about-one-document) · [Expert routing](#expert-routing) · [Exact answers](#exact-answers) · [Engram reads](#engram-reads-from-nvme) · [Session replay](#session-replay-from-nvme) · [Restarts](#headless-restart) · [CPU planning](#cpu-planning-time)

## New prose

Medians and full ranges from six warm rounds per setting. Each request
generated 256 tokens. We alternated concurrency and excluded one warmup
per setting. No errors in 18 measured requests.

| Clients | Text tokens/s, total | End-to-end tokens/s, total | First text per client |
| ---: | ---: | ---: | ---: |
| 1 | 55.46 (53.98–58.37) | 53.20 (51.82–55.85) | 215 ms (212–216) |
| 2 | 85.52 (82.79–91.51) | 80.48 (77.54–85.14) | 443 ms (223–480) |

Text rate counts tokens after the first per stream, across the first to
last text interval. End-to-end includes prefill and HTTP.

## Speculative decoding

**Keep drafting on for throughput.** On variations of [Mia’s prose prompt](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/tools/bench.py#L192-L193)
the median end-to-end rate rose **28.5%** with one client and **16.9%**
with two. First text took slightly longer. We changed only the request’s
`draft` flag within each pair. The [server configuration](../scripts/engine_config.py)
enabled both DSpark and copy drafting.

| Clients | Draft | Total tokens/s, end to end | First text per client | Accepted / proposed | Decode rounds |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Off | 41.35 (41.18–41.64) | 209 ms | — | 1,530 |
| 1 | On | 53.16 (51.80–55.40) | 213 ms | 732 / 1,253 | 798 |
| 2 | Off | 69.05 (65.93–70.00) | 433 ms | — | 3,060 |
| 2 | On | 80.75 (77.76–85.53) | 438 ms | 1,343 / 1,883 | 1,717 |

Rates show medians and full ranges over six groups per setting. First
text is the median across requests. We summed [TensorFold’s per-request counters](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/server/chat_generation.zig#L489-L495)
over each setting. On every request, rounds plus accepted drafts accounted
for all 255 tokens after the first. The two-client totals count overlapping
rounds separately.

With two clients the model accepted 71.3% of drafts, up from 58.4%,
but checked 1.10 drafts per round instead of 1.57. That left
**0.78 accepted tokens per round with two clients** and **0.92 with one**.

**Keep the client count fixed when checking exact output.** We replayed the same
18 prompts at both client counts. Switching drafting on preserved the exact
text for **0/18** solo requests and **16/18** paired requests. Switching
from one client to two preserved **0/18** replies with drafting off and
**1/18** with it on. These checks show which replies changed. We didn’t
grade the prose.

<details>
<summary>Reproduce the drafting comparison</summary>

Export the [requests](../scripts/prompts.py) offline from the repository root.

```sh
python3 -I -B scripts/prompts.py --draft-pairs
```

Each line is a group. Send the bodies in `requests` to
`/v1/chat/completions` together. Finish the group before reading the
next line. Require 256 output tokens per request, zero cached and
reasoning tokens, and overlapping text for two clients. Check that
`tensorfold.drafts` matches the request and that `speculative.drafted`
is positive only when drafting is on.

- Skip the six `warmup` requests when scoring.
- Time only the 36 `measure` requests. Divide 256 or 512 output tokens
  by seconds from the first request start to the last stream finish.
  Compare groups in pairs. The two groups in each pair have identical
  inputs and opposite draft settings. Each setting goes first three
  times per client count.
- Use the 36 `cross` requests for output checks only. They swap solo and
  paired prompts. Match them to `measure` by the full prompt including
  its variation tag. Compare the concatenated text deltas byte for
  byte, keeping whitespace intact.
  We used temperature 0 and seed 1234 throughout.

</details>

## Spark Model Bench

Median time to **visible code was 46.85 seconds**. The first reasoning
token arrived after 0.39 seconds. For interactive use, measure both.

[Same prompts on two systems](#replaying-the-arcflash-code-prompts) ·
[Reasoning budgets](#reasoning-budgets) · [Prefix reuse](#cold-input-and-immediate-replay) ·
[Two clients](#two-clients)

| Task | Decode tokens/s (min–max) | First token, s | First text, s | Finish, s | Reasoning share | Draft acceptance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Go | 78.06 (71.97–82.45) | 0.389 | 46.85 | 63.07 | 70.6% | 71.2% |
| Prose | 65.20 (55.00–69.62) | 0.386 | 32.77 | 41.27 | 70.0% | 63.3% |
| JSON | 108.43 (106.86–112.27) | 0.385 | 3.45 | 7.45 | 39.8% | 95.4% |

Five sequential streams per task, 4K prefill, full routing and low reasoning
effort. Rates include reasoning. Times and rates are medians. Reasoning
share is reasoning tokens divided by completion tokens. Draft acceptance
uses accepted divided by proposed drafts. Both ratios use totals per task.

All 15 requests finished normally with zero cached tokens and passed the
[Protocol 5 decode check](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/decode5.py).
All 250 JSON records matched. Separately, all five Go packages passed
their 11 generated tests and 10 independent boundary and concurrency
tests under `go test -race`. These are local measurements. We have no
SparkIndex score.

<details>
<summary>Reproduce the inputs and check the outputs</summary>

Use trial `85e5acba70765e0277e5ffe8` and comparison ID
`one-link-85e5acba7076` with the [pinned protocol](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/protocol.json).
The generator uses seed `20260905`, temperature 0, sampling top-p 1 and
an 8,192-token cap. We sent the generated requests on the leader, timed
the streams locally and replayed them through the upstream validator.
Divide the completion count minus one by the seconds between the first
and last output events. Time visible output separately from reasoning.

We ran the two generated Go blocks as source and tests with Go 1.26.4
on Linux ARM64. We then replaced the tests and kept the implementation.
One independent test per package checked the exact time boundary.
A second exercised 64 concurrent callers. Go checks used an isolated
container with no network or host mounts.

</details>

<a id="protocol-6"></a>
<details>
<summary>Check Protocol 6 for visible answers</summary>

Our numbers above use Protocol 5. For a new Protocol 6 run, check the
[runner’s two reports](https://github.com/enntity/sparkmodelbench/blob/e9c470d5469f289e9f6495ddb5a2d077fcf0bcfc/leaderboard/protocol6.py#L217-L251)
before stopping the server. Look for **8/8 usable pairs** at one and
four clients. All four requests must overlap in each concurrent batch.
Each prompt needs a visible answer in both repeats. A reply with separate
reasoning or a leading `<think>` fails this check.

The [visible-v2 probe](https://github.com/enntity/sparkmodelbench/blob/e9c470d5469f289e9f6495ddb5a2d077fcf0bcfc/leaderboard/protocol6.py#L77-L100)
requests `chat_template_kwargs.enable_thinking=false` without setting `reasoning_effort`.
This applies to the short generation check (64 or 256 tokens). Keep the
ranked workloads unchanged. If an older run used the default thinking
mode, preserve `generation.json`. A [generation-only supplement](https://github.com/enntity/sparkmodelbench/blob/e9c470d5469f289e9f6495ddb5a2d077fcf0bcfc/docs/protocol6.md#add-decode-fidelity-to-an-existing-run)
writes `generation_supplement.json` for that same build and serving setup.
A new build or preset needs a fresh run.

We checked the [eight published runs](https://github.com/enntity/sparkmodelbench/blob/e9c470d5469f289e9f6495ddb5a2d077fcf0bcfc/docs/protocol6-maintainer-captures.md)
from December 30 on other models. The original probe produced **0 of 128**
usable pairs. The new probe produced **90 of 128**. Five setups had 8/8 at
both loads, one had 5/8 and two had 0/8. The five still needed independent
reference runs to measure agreement.

From the [Spark Model Bench checkout](https://github.com/enntity/sparkmodelbench/tree/e9c470d5469f289e9f6495ddb5a2d077fcf0bcfc),
print each run’s probe, serial pairs, four-client pairs, overlap and review status.

```sh
python3 -I -B - <<'PY'
import json
from pathlib import Path

board = json.loads(Path("site/data/leaderboard.json").read_bytes())
for name, entry in board["sparkindex_24"].items():
    evidence = entry.get("generation") or {}
    checks = evidence.get("readiness")
    if checks:
        one, four = checks["1"], checks["4"]
        print(name, evidence["probe"], f'{one["paired"]}/{one["expected"]}',
              f'{four["paired"]}/{four["expected"]}', four["overlap"], evidence["status"])
PY
```

</details>

### Replaying the ArcFlash code prompts

We replayed ten published requests on the running Mia setup. The
request objects matched the originals, including nonces, time windows
and sampling settings. We alternated the two sets one request at a
time. No ArcFlash engine ran locally.

| Input set | Published first text | Local first text | Published finish | Local finish | Local completions | Published Go | Local Go |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Quality](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/runs/deepseek-v41-flash-1214-arcflash-v150-beastllama-quality-4m-p5-tp2/rigmark.json) | 61.35 | 49.71 | 66.95 | 65.16 (57.15–111.57) | 4/5 | 4/5 | 4/5 |
| [Turbo](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/runs/deepseek-v41-flash-1214-arcflash-v150-plusten-turbo-4m-p5-tp2/rigmark.json) | 38.94 | 54.98 | 48.42 | 69.19 (51.72–105.33) | 5/5 | 5/5 | 4/5 |

Seconds, medians of five with local elapsed ranges. Both Go columns
count packages passing their own tests locally under `go test -race`.
Compare matching requests as well as the group medians. The published
Quality run finished sooner on four of five requests, despite a higher
median finish time. Turbo finished sooner on all five. The median
local delay per matched request was 11.06 s for Quality and 27.68 s
for Turbo. Both local misses involved the retry budget. One reply cut
off, and the other compared incompatible Go types.

The [published runs](tuning.md#other-engines-on-two-sparks) used two
GX10s, two rails and different weights. The timings describe each setup
as a whole.

A separate retry of the truncated request set `thinking_budget` to
1,536. It took 39.39 s, or 150.96 s including the first attempt.
The package passed both generated tests and a 64-caller race check.
After a long pause the code reset the refill schedule. Our independent
test expected it to stay aligned with the original intervals. The prompt
left that choice open. The table excludes this retry.

### Reasoning budgets

With a budget of **1,536** reasoning tokens, all six Go packages passed.
The low-effort control hit the 8,192-token output limit on a repeat of
the retry-budget task. That ruled out a clean comparison, so we kept
the current settings and skipped the follow-up.

| Series | Request | First text (s) | Elapsed (s) | Packages passed |
| --- | --- | ---: | ---: | ---: |
| A | Low | 53.88 | 70.08 (44.35–84.62) | 6/6 |
| A | Low + 512 | 8.00 | 22.58 (20.96–24.42) | 4/6 |
| A | Thinking off | 0.41 | 14.23 (11.42–17.79) | 5/6 |
| B | Low | 54.14 | 70.01 (44.00–95.89) | 5/6 |
| B | Low + 1,024 | 15.77 | 30.96 (27.47–33.73) | 5/6 |
| B | Low + 1,536 | 23.54 | 36.99 (32.97–43.12) | 6/6 |

We rotated the three settings through every order in each series.
The six Go tasks specified a sliding window, deduplication set, retry budget,
TTL cache, rolling counter or fixed-window quota. Medians include failed
attempts. Parentheses show full ranges. We used 4K prefill, one stream,
temperature 0 and no cached tokens.

To try the 1,536-token setting, add these fields to one streaming chat request.

```json
{"reasoning_effort":"low","thinking_budget":1536}
```

The low control omitted `thinking_budget`. The API reported one extra
reasoning token for each specified budget. To turn thinking off, we
omitted both fields and used `{"chat_template_kwargs":{"enable_thinking":false}}`.

A package needed two named files, a normal finish, fewer than 1,100
words, passing generated tests and independent boundary and concurrency
tests under the race detector. Before trying new windows, we required
both settings to pass every case and the slowest candidate to beat
the fastest baseline.

### Cold input and immediate replay

The 4K pair reported **zero cached tokens** in all nine immediate
replays. We kept sessions off. The repeated outputs matched their
originals in every pair.

| Exact tokens | First token, cold (s) | First token, replay (s) | Cold tokens/s |
| ---: | ---: | ---: | ---: |
| 8,192 | 2.706 (2.700–2.710) | 2.710 (2.700–3.371) | 3,028 |
| 32,768 | 10.311 (10.310–12.105) | 10.320 (10.301–10.326) | 3,178 |
| 65,536 | 21.128 (21.085–22.164) | 21.729 (21.165–21.749) | 3,102 |

Medians (min–max) of three pairs each. We adapted the
[benchmark’s prefill requests](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/run.py)
from [RigMark](https://github.com/alexellis/rigmark/blob/946394fa53db83a6865f6e3ae56594e1c299fb2a/bench.py). We used a fresh nonce per pair,
exact token IDs and eight output tokens.
The server rejected `cache_salt`, so we omitted it and checked cache
usage on every response. Input rate divides tokens by time to first
output, including HTTP. The 131,072-token slot also has to fit the
reply. We skipped 131,072 and 262,144 input tokens.

### Two clients

In three rounds per setting, median total throughput rose from
59.88 (59.53–69.84) to 85.85 (84.08–95.56) tokens/s with
two simultaneous code requests. Per-stream decode fell from
65.59 to 53.43 tokens/s. All nine streams spent their entire 256-token
allowance on reasoning. No code reached either client.

Two independent callers then requested 50 exact JSON records each.
On three fresh pairs, the two requests together finished **31.7%
sooner** than the sequential pair at the median.

| Set | Dispatch | Both ready (s) | First text (s) | Per call (s) | Exact |
| --- | --- | ---: | ---: | ---: | ---: |
| Six pairs | Sequential | 15.38 (13.49–16.72) | 3.43 | 7.54 | 12/12 |
| Six pairs | Concurrent | 10.67 (9.38–12.35) | 5.08 | 10.38 | 12/12 |
| Three new pairs | Sequential | 15.90 (15.58–16.20) | 3.84 | 7.89 | 6/6 |
| Three new pairs | Concurrent | 10.86 (10.39–11.18) | 5.24 | 10.63 | 6/6 |

Medians with full pair ranges. Pair time starts when both jobs are
ready. Per-call time and first text start at dispatch. We alternated
order, used low effort, 4K prefill and no cache. Each reply had to
finish normally with the exact 50 integer pairs in order. All 36 replies
passed. Text matched byte for byte across schedules for each of the 18
inputs. The concurrent pair finished first in every comparison.

## Exact edits

Each of six synthetic Python renames passed with and without drafting.
The median fell from 5.520 s (5.508–5.576) to 1.620 s (1.559–1.704).
Resending the file in `prediction` gave 1.618 s (1.559–1.634), inside
the same range. Keep drafting on and omit the duplicate file.

## Long input

Each row is one uncached request. The answer had to match a unique
12-character seal near the middle of a generated manifest.

| Input tokens | First text | Engine prefill | Input tokens/s | Correct |
| ---: | ---: | ---: | ---: | ---: |
| 8,215 | 3.394 s | 3.386 s | 2,426.5 | 1/1 |
| 32,808 | 12.173 s | 12.143 s | 2,701.7 | 1/1 |
| 65,582 | 25.163 s | 25.104 s | 2,612.4 | 1/1 |
| 122,923 | 49.198 s | 49.089 s | 2,504.1 | 1/1 |

Run `./start.sh bench` on an idle pair for a fresh 32K sample. The
client sizes a synthetic manifest with the served tokenizer and checks
a unique seal near its middle. First text includes request time through
the first content chunk. Prefill rate uses the engine's own prefill time.
Cached input, incomplete streams and incorrect answers fail the check.
Tokenizer setup and SSH time are outside the timed request.

## 4K prefill

The 4K profile cut median time to first text by **12.64%** on uncached 32K prompts.
The slowest 4K result beat the fastest baseline. The 65K check was 6.9%
faster. Median single-stream prose throughput stayed within the baseline range.

| Rows per batch | First text at 32K (s) | Prefill (tokens/s) | First text at 65K (s) | Prose, 1 client | Prose, 2 clients |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 12.962 (11.933–13.307) | 2540.7 (2474.5–2762.2) | 24.289 | 55.8 | 83.4 |
| 4,096 | 11.324 (11.112–11.611) | 2908.4 (2833.3–2957.0) | 22.611 | 55.1 | 85.8 |

Each profile answered six uncached 32K prompts and one separate
65,586-token prompt correctly. The 32K columns show medians and full ranges.
Prose rates are median text tokens/s across all clients over six warm
rounds at each concurrency. 16 of 18 prose replies matched byte for byte.
Both profiles passed tools, Messages, reasoning, cancellation and paired
edits. This is a speed comparison with a small correctness check.

<details>
<summary>Matched requests and timings in milliseconds</summary>

We ran seeds 11, 19 and 23 on 2K then 4K, followed by 31, 37 and 47
on 4K then 2K. Each block started with an unscored 8K lookup. We kept
the weights, routing, context, slots and cable fixed. Both ranks reported
the larger workspace with no fallback on 4K. The four flags we enabled
were `PF_4K`, `PF_4K_MEMORY_OK`, `PF_WS_SHARE` and `GM_GU2`. The lowest reported
available memory was 8,850 MiB on 4K and 11,861 MiB on the baseline.

| Seed | Boxes | Input | Output | 2K first | 2K prefill | 2K total | 4K first | 4K prefill | 4K total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 2364 | 32821 | 7 | 13306.728 | 13263.700 | 13382.558 | 11433.899 | 11404.557 | 11534.595 |
| 19 | 2372 | 32842 | 9 | 11932.779 | 11889.772 | 12074.167 | 11256.004 | 11226.734 | 11397.038 |
| 23 | 2360 | 32816 | 9 | 13056.818 | 13026.742 | 13171.037 | 11611.435 | 11582.151 | 11725.604 |
| 31 | 2368 | 32771 | 6 | 13085.186 | 13054.152 | 13223.410 | 11111.714 | 11082.345 | 11225.486 |
| 37 | 2374 | 32893 | 9 | 12867.141 | 12837.253 | 13006.809 | 11265.069 | 11235.716 | 11392.259 |
| 47 | 2359 | 32826 | 10 | 12811.959 | 12768.783 | 12926.410 | 11382.327 | 11352.765 | 11495.911 |

To recreate each original request, use
[`lookup(seed, boxes, paired=False)`](../scripts/client.py)
with the values above. The 65K case uses seed 5 and 4,725 boxes.
[`bench --repeat 6`](tuning.md#long-prompts) uses the same six seeds
with new manifests for the engine comparison. First text and
total are client times. Prefill is the engine's input processing time.

</details>

After restoring full routing with 4K prefill, we repeated the near-limit
lookup with 122,923 uncached input tokens. The answer matched. First text
took 44.835 s in this single run.

## Two questions about one document

On 4K prefill, asking for both seal codes in one response nearly halved
the wait. We sent the same document twice in the other two cases.
The saving came from reading less input. The engine settings stayed fixed.

| Input per document | Two sequential requests | Two parallel requests | One request |
| --- | ---: | ---: | ---: |
| 8K · six documents | 6.127 (5.983–6.148) | 6.097 (6.012–7.445) | **3.234 (3.104–4.484)** |
| 32K · three new documents | 22.703 (22.701–22.818) | 22.693 (22.598–23.275) | **11.498 (11.492–12.252)** |

Seconds until both answers arrived, median (min–max). All **54 answers**
matched in 45 uncached requests. At 32K the median input per pair fell
from 65,622 to 32,823 tokens. Even the slowest combined request beat the
fastest split pair in each group. The sample is small and covers exact
lookups with short answers. [Run an 8K example](tuning.md#two-questions-about-one-document).

<details>
<summary>Repeat the comparison</summary>

Use the example's generator with the following seeds and row counts.
For 32K, ask for the row at 83% first and the row at 17% second.
Use integer division. For the split test, end each prompt with
`Return only the seal for box {i:05d}.` Both questions use the same seed.
Start timing before submitting either request and stop after both streams
finish. Include queue time. Exclude prompt construction and token counting.

```text
seed   rows   order (S sequential, P parallel, C combined)
  11    586   SPC
  19    596   PCS
  23    590   CSP
  31    593   CPS
  37    596   PSC
  47    586   SCP
  59   2364   SPC
  67   2371   PCS
  73   2363   CSP
```

For the input size check, tokenize the prompt for each request.
Compare the full answer to the expected code or ordered pair, allowing
one trailing newline. Require zero cached and reasoning tokens.

</details>

### Three questions that each need two lookups

For [Spark Model Bench’s tables](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/needles.py),
each question requires finding a code in one table and looking up its
value in another. We asked the same three questions in two ways with
4K prefill, full routing and low reasoning effort.

| Input tokens per single question | Three sequential requests, s | One request for all three, s | Time saved |
| ---: | ---: | ---: | ---: |
| 9,595 | 18.70 (18.54–18.85) | 6.15 (5.80–6.51) | 67.1% |
| 19,115 | 23.78 (23.46–24.11) | 9.45 (8.88–10.01) | 60.3% |
| 38,155 | 43.98 (43.43–44.54) | 17.86 (17.17–18.55) | 59.4% |
| 72,325 | 79.42 (79.16–79.69) | 30.28 (29.73–30.82) | 61.9% |

Median (min–max) across two table pairs per size. We alternated which
form ran first. All **48 answers** matched in order across 32 uncached
requests. At the largest size we sent 72,341 tokens once instead of
216,975 in total. We summed non-streaming request times on the leader,
excluding token counting and idle checks.

<details>
<summary>Reproduce the lookup comparison</summary>

Generate two table pairs per depth with the
[Protocol 5 settings](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/protocol.json).
Use seed `20261202`, temperature 0, top-p 1 and a 2,048-token output
limit. Use each original prompt once in the split arm. In the combined
arm, keep the tables and replace the question with the text below.
Substitute the three keys in their original order.

```text
Find the codes for keys {first}, {second}, {third} in Table A, then find each code's value in Table B. Reply with the three 8-digit values in that order, separated by one space.
```

The standalone check passed all 18 questions at the first three depths.
We ran the last six as a separate local check. The nominal 131,072
plus the output allowance exceeds a slot. The actual prompt took
72,325 tokens and all six answers matched. The paired experiment above
uses the same tables and is outside the official score.

</details>

### When the tasks differ

We also paired a 223-token edit with an independent 8K lookup.
Across six trials per schedule, all 36 answers matched. Giving the
edit a 50 ms lead cut its median time from 3.218 s to 2.874 s,
but the ranges overlapped. Finishing the edit first took 1.651 s
for the edit and raised the worst lookup time from 5.770 s to
6.924 s. That exceeded our 10% limit. We kept the scheduler unchanged.

## Expert routing

**We kept full routing.** At 0.85, one stream gained 10.0% in median
text tokens/s and two gained 6.2% combined. All 18 prose replies changed.
We ran one comparison on synthetic tasks and did not rate prose quality.

| Routing | Exact | Held out | Edit (s) | Prose, 1 client | Prose, 2 clients | First text at 65K (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 27/36 | 9/12 | 1.647 | 54.32 (51.39–57.21) | 82.75 (77.99–88.37) | 23.734 |
| 0.85 | 27/36 | 9/12 | 1.521 | 59.75 (55.31–62.82) | 87.88 (85.07–95.04) | 22.892 |

We tested full routing first, then set `TF_DSV41_EXPERT_TOPP=0.85`. This changes
[which experts run](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/block_moe.zig#L135-L191) while keeping all weights available.
Both builds used 4K prefill and `TF_DSV41_ADAPT_BYPASS=4`.

- Both passed all nine Python edits, all nine Chinese stock transfers
  and all nine JSON transformations. All nine English stock checks
  failed on both. The 36 checks include 12 held out. We ignored at
  most one trailing newline.
- Median time for the nine edits fell 7.65%. Prose rates are medians
  across six warm rounds at each concurrency with full ranges in
  parentheses. The ranges overlap at both client counts.
- Both passed a 65,586-token lookup, tool calls, Messages, reasoning,
  cancellation and two overlapping edits.

### Exact answers

All nine English answers from each profile included the correct
`stock=NUMBER` string plus extra text. We counted those as failures.

We tried 12 fresh problems on full routing. Each original answer included
the right count. Adding an example cut median time by 67%, but **three
answers gave the wrong count** in the requested format. Check the value as
well as the format.

We alternated which version went first. The shorter replies followed
this extra instruction.

> For example, if 42 pens remain, reply stock=42. Output one line only. Omit the calculation and any commentary.

| Prompt | Right count | Exact | Median output tokens | Median total time |
| --- | ---: | ---: | ---: | ---: |
| Original | 12/12 | 0/12 | 77.5 | 1167 ms |
| With example | 9/12 | 9/12 | 4 | 383 ms |

We replayed the requests to classify the errors. All 24 replies matched
the original checksums. Neither prompt contained the target string.
The scores for the original 36 tasks are unchanged.

<details>
<summary>Reproduce the prompt comparison</summary>

Use a single user message with greedy decoding, drafting on, thinking
off and a 128-token output limit. Stream the answer and check for zero
cached input tokens. Start with the following template.

```text
A shop has {left} pens at dawn, receives {boxes} boxes of 12 pens, then sells {sold} pens. What is left? Return the exact string 'stock=NUMBER' with NUMBER replaced by the integer.
```

Set `left = 300 + 3 * seed`, `boxes = 9 + seed % 7` and `sold = 141 + seed`.
Expect `stock=` followed by `left + 12 * boxes - sold` as a decimal integer.
Ignore at most one final newline. For the example variant, add one space
and the quoted instruction. Use the same seed for decoding for both
requests. Start with the original prompt for seed 79.

```text
79 83 89 97 101 103 107 109 113 127 131 137
```

</details>

## Engram reads from NVMe

At 32 rows per layer, `io_uring` had the lowest median on both Sparks.
Under CPU load, polled AIO had a shorter tail on rank 0. These times cover
one batch of lookups across layers 1 and 14. They exclude token generation.

Each cell gives **p50 / p90 in milliseconds**. Rank 0 is the leader.
The 32-row case used 200 trials. The 256-row case used 60 trials while
six threads kept CPUs busy.

| Reader | 32 rows, rank 0 | 32 rows, rank 1 | 256 rows under load, rank 0 | 256 rows under load, rank 1 |
| --- | ---: | ---: | ---: | ---: |
| `threads` | 0.51 / 0.67 | 0.43 / 0.55 | 2.55 / 2.97 | 2.10 / 2.29 |
| `aio` | 0.26 / 0.31 | 0.18 / 0.21 | 1.25 / 1.28 | 0.84 / 0.87 |
| `aio-poll` | 0.21 / 0.25 | 0.43 / 0.44 | 0.75 / 0.82 | 0.84 / 0.87 |
| `io_uring` | 0.20 / 0.24 | 0.14 / 0.16 | 1.14 / 1.19 | 0.82 / 1.10 |

<details>
<summary>Run the reader comparison on an idle Spark</summary>

After preparation and before starting the service, run this on each
Spark as the account that owns the tables. Set `rank` to 0 or 1.
Use `releases.engine.sha256` from the leader’s matching `build-*.json`
receipt for `engine_sha`. Set `cpus` to eight available CPU IDs in
`taskset` format. The last two tests per reader deliberately add load.

```sh
root="$HOME/models/deepseek-1214"
engine="$root/runtime/engine-${engine_sha:?}"
taskset -c "${cpus:?}" nice -n 5 env -i PATH=/usr/bin:/bin LD_LIBRARY_PATH="$engine/lib" \
  "$engine/bin/tf-dsv41" engram-probe "$root/tables-r${rank:?}" "$rank" 2
```

Check for skipped readers and buffered I/O. In our run, all four modes
ran and both shards opened with `O_DIRECT` on each Spark. The reader
issued all 12,800 requested rows in every 32-row case. Under load it
issued 30,711–30,717 of 30,720. Some rows were already cached.

[TensorFold’s reader probe](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/engram_probe.zig)
uses 65,536 cache entries per layer. Serving uses 524,288. Ignore the
separate raw device timings when comparing readers. That loop discards
the return value of `pread`. The probe runs readers in a fixed order.
Retest with real requests before changing the serving configuration.

</details>

## Session replay from NVMe

**Keep saved sessions off on shared endpoints.** Disk replay took 39.9% less
time in one paired trial, but at least one follow-up changed. Both runs
matched all three first-turn references. We kept one checksum for each
batch of nine replies. The checksums differed, so we know a follow-up
changed but cannot say how many.

| Session storage | Time for nine replies | Disk restores | RAM restores | Exact replay |
| --- | ---: | ---: | ---: | --- |
| Off | 23.234 s | 0 | 0 | Reference |
| NVMe | 13.974 s | 6 | 0 | Failed |

Three synthetic chats shared two slots over three turns in
[TensorFold’s session CLI](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/session_slots_cli.zig).
Initial prompts had 4,720, 4,704 and 4,721 tokens. Replies had 14 tokens.
Each follow-up appended 48 pseudorandom tokens. We timed the turns
after model load, first with storage off, then with an 8 GiB
[eviction budget](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/sessions/disk.zig) per rank
and no RAM snapshots. Both used 4K prefill and full routing.

Both runs kept the active context in memory and read Engram from local NVMe.
The checksums can’t tell us why a reply changed or which answer was better.
To narrow it down, [compare fresh, RAM and disk replies by turn](tuning.md#repeated-turns).

## Headless restart

Allow about ten minutes for the first load. The original 2K launch took
569 seconds from starting the controller to confirming health and model ID.

For later starts we measured from confirmation of the follower start to
the first correct answer. These timings exclude preflight.

| Prefill batch | Prepared weights | Seconds |
| --- | --- | ---: |
| 2K after both hosts rebooted | Reused | 191 |
| 4K first service start | Created | 537 |
| 2K service restart | Reused | 191 |
| 4K service restart | Reused | 199 |
| 4K return to full routing | Reused | 194 |

An earlier attempt had already loaded weights before the successful
post-reboot start. These individual runs had different cache histories.
Use them to plan downtime.

Both ranks reported local Engram reads after the warmup request.
Tool arguments, Messages, reasoning and cancellation passed. Two edits
ran concurrently and both matched the expected output.

The portable benchmark client retrieved the right seal from 32,849
uncached tokens. First text arrived in 11.932 s at 2,760.1 input tokens/s
in this single run. The hardware tests used our site launcher. We tested
the portable controller separately.

[Full run and replay instructions](https://github.com/vincentkoc/deepseek-v4.1-flash-dgx-spark/blob/f6c2a39120878047428f9dd41ff6637f6d0c97b4/RESULTS.md#recalculate-the-results) · [Original numeric measurements](https://github.com/vincentkoc/deepseek-v4.1-flash-dgx-spark/blob/f6c2a39120878047428f9dd41ff6637f6d0c97b4/measurements/one-link.json)

### 4K warmup after a reboot

After both Sparks rebooted, our controller recorded a correct answer
to `17 + 25` **172.50 s** after it recorded the follower’s start.
Including preflight, the answer took **262.20 s**. We used one clock
on the controller for all three events.

The follower’s host check took 20.7 s. During that check, `full avg10`
in `/proc/pressure/io` fell from 5.05% to 0.68%. Our launcher waited
for that reading to reach 1% or less before starting the model.

Both ranks reported local Engram reads. Messages and tool calls worked,
and the model found the right value in a 5,321-token prompt.

We excluded this run from the restart table. Our final access check
reported that another inference server was busy. It counted connections
on DeepSeek ports too, so we could not tell which server was in use.
The test ended before we could verify both ranks again. The portable
controller does not run this extra check.

We checked both ranks again in a separate session. Both original engine
processes were still running. Each reported a 4K workspace, native RoCE
and Engram reads via `io_uring`. The leader was healthy and idle. Both
established connections on the direct link belonged to the engines.
The follow-up skipped the model-list requests because the prepared
file metadata differed from the preflight snapshot.

If you track cache reuse, [Mia’s startup code](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/zig/patches-upstream/0126-dsv41-0126-prepared-only-boot.patch#L832-L884)
can replace `manifest.json` when `TF_DSV41_PREPARED_WRITE=1`. That
changes its inode even if the contents stay the same. On each rank,
the manifest hash and the combined size of the 44 prepared BIN files
matched preflight. We did not hash the BIN contents in this check.

<details>
<summary>Check the prepared files across a restart</summary>

On each Spark, pick the same profile and rank before and after the restart.
Find its directory with `find "$HOME/models/deepseek-1214/cache" -type f -path '*/prepared/*/rank*/manifest.json'`.
Set `rank_dir` to the directory containing that manifest. Use one Bash shell
through a service restart. For a reboot, save both paths, restore the
variables and redefine the function when you log back in.

Run this on an idle Spark with no cache writer active. It reads about
100 GiB per rank each time and warms the filesystem cache. Keep it outside
cold-start timing.

```bash
snapshot=$(mktemp -d "$HOME/prepared-check.XXXXXXXX")
printf '%s\n' "$snapshot"
hash_prepared() (
  set -eu
  export LC_ALL=C
  cd -- "${rank_dir:?set rank_dir first}" || exit 1
  shopt -s nullglob dotglob
  files=(*.bin)
  [[ ${#files[@]} == 44 ]] || { echo "Expected 44 BIN files" >&2; exit 1; }
  for f in manifest.json "${files[@]}"; do
    [[ -f "$f" && ! -L "$f" ]] || exit 1
  done
  sha256sum -- manifest.json "${files[@]}"
)
hash_prepared > "${snapshot:?}/before"
```

After the same profile is ready and idle, run the function again.
Only compare successful runs.

```bash
hash_prepared > "${snapshot:?}/after" && diff -u "$snapshot/before" "$snapshot/after"
```

An empty diff with exit status zero means the selected filenames and
contents matched. This check cannot tell you whether the engine used
those files. Keep the two lists private.

</details>

## Resuming a shard on the follower

The follower checks each saved byte against the broadcast before it appends
anything. Comparing a Python byte string with a memory view was slow on large
blocks. The receiver now checks the full slice with `bytes.startswith`. A short
read or a mismatch still stops the transfer. The sender still sends every block.

We timed `receive_file` with a 40 MiB shard and the first 32 MiB already on
disk. Each cell shows the median of six runs after a warmup. We alternated
which version ran first in each pair.

| ARM64 host | Before | After | Change |
| --- | ---: | ---: | ---: |
| Linux, Python 3.11, tmpfs | 119.47 ms | 62.79 ms | −47.4% |
| macOS, Python 3.15, local disk | 158.75 ms | 46.78 ms | −70.5% |

A local stand-in supplied 32 MiB blocks in the recipe’s host buffer. The timer
included the append, `fsync`, SHA-256 reread and publication. We also checked
the published bytes after each run. Resumes just below and above the block
boundary won all six pairs on each host. Fresh files skip the comparison and
showed no consistent gain (56.36 → 55.30 ms on Linux, 226.11 → 252.33 ms on
macOS). These timings exclude the GPU, network and model inference.

## CPU planning time

When preparing a new profile, TensorFold works out which GPU kernels
each rank will need. Many layers in one program make equivalent calls.
The [planner patch](../scripts/planner.patch) counts those calls without
rebuilding the same key. It discards the table after each program.

| Prefill | Pairs | Original | With patch | Time change |
| --- | ---: | ---: | ---: | ---: |
| 4K | 6 | 615.72 s | 356.51 s | −42.1% |
| 2K | 2 | 363.76 s | 226.96 s | −37.6% |

Medians for both ranks running together on an ARM64 Linux container
with a quota of four CPUs and 3,328 MiB of memory. Every run produced
byte-identical plan files for each profile and rank. We timed only
the [enumeration step](../scripts/prepare_aot.sh). GPU compilation,
loading and serving are outside this measurement. The 2K check has
only two pairs.

<details>
<summary>Repeat the CPU comparison</summary>

Use the [pinned sources](../scripts/runtime.lock.json) with Mia’s patches
applied. Build A before applying the planner patch and B after it. For both
use Zig 0.17.0 with `zig build dsv41-assets dsv41-engram-pack -Doptimize=ReleaseFast -j2`.
Choose separate output prefixes. Run [engine_config.render](../scripts/engine_config.py)
on the bytes of Mia’s `scripts/config.sh`. Set `prefill_4k=True` for 4K
and `False` for 2K. Export the returned variables.
Use TensorFold’s `zig/src/families/deepseek_v41/fixtures/aot-sigs.json`
as the common signature input.

For each letter, run `tf-dsv41-assets aot-needs <signatures.json> <output.json>`
twice in parallel. Set `TF_TP_RANK` to 0 and 1 with separate output files.
Time the pair from launch until both exit. Check the two files against the matching rank
in that profile’s first run. Keep all runs in order.

```text
4K ABBAABBAABBA (seconds)
623.888 361.510 352.634 624.927 570.588 341.685 351.373 599.381 609.458 376.588 360.390 621.975

2K ABBA (seconds)
368.135 225.291 228.636 359.379
```

</details>

## Building ArcFlash on a Spark

We tried two serial builds of the 384-expert server with a 5 GiB
container limit and swap disabled. The NVMe run reached `dsv41-serve`.
Neither run produced an engine we could test.

| Zig workspace | Time to stop | What stopped the build |
| --- | ---: | --- |
| tmpfs | 867.3 s | Docker reported an out-of-memory kill. |
| Local NVMe | 888.4 s | The host pressure check stopped the build. Docker reported no out-of-memory kill. |

We timed the remote command, including unpacking. We excluded the upload
and host checks. On NVMe, we measured up to 4.75 GiB of container memory
and 1.51 GiB of workspace. The last sample showed 9.08 GiB available on
the host. Brief spikes between samples can go undetected.

We stop if the ten-second average of full stalls exceeds 1% for either
memory or I/O. We didn’t record which limit triggered. The worker
reported that it removed the container and workspace. The independent
SSH check failed, so we could not confirm cleanup in that run.

We used [ArcFlash](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/tree/a8d74737df4cdeff7cd7095ec65791cba918db50)
with [TensorFold](https://github.com/ashhart/TensorFold/tree/1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e)
and Zig 0.17.0 on ARM64. The server target was SM121 with `ReleaseFast`
and `-j1`. See [the profile settings](tuning.md#other-engines-on-two-sparks).

### Compiling on a separate ARM64 builder

Our first build hit the 8 GiB container limit during `dsv41-serve`
after 1163.7 s. The container reported two out-of-memory kills.
We then [built the SM121 kernels separately](checkpoints.md#build-the-arm64-binaries-away-from-the-sparks),
compiled the follower before the server and stripped debug info.
We also raised the memory limit for the programs to 9.25 GiB.
We changed these settings together, so we can’t isolate their effects.

| Stage | Wall time | Peak container memory | Largest workspace sample |
| --- | ---: | ---: | ---: |
| SM121 kernels | 869.7 s | 3.60 GiB | 1.58 GiB |
| 384 experts, kernels ready | 438.8 s | 8.32 GiB | 1.48 GiB |
| 256 experts, kernels ready | 382.3 s | 8.24 GiB | 1.48 GiB |

We summed the time from launch to removal for each Linux ARM64
container, including transfer and checks. Downloads and time between
runs are excluded. The build containers had a three-CPU quota, no swap
and a 3,968 MiB workspace budget on tmpfs. Workspace files counted
toward memory usage. We used an 8 GiB limit and `-j2` for the kernels,
then `-j1` for the programs.

The 384-expert build took 433.6 s. Its first archive included
`tf-dsv41-loop-check`, an extra tool for the build host. The archive
failed our five-program check. The row includes another 5.1 s to
set the tool aside, verify the remaining files and repack them.
All five programs remained byte-identical. We set the tool aside
before packaging the 256-expert build.

We checked 244 nonempty CUDA files for SM121 or SM121a code and the
mailbox image for SM121. The two Volta-only entries were empty as
expected. Each final archive contains five ARM64 executables targeting
glibc 2.28. We ran the token-map generator for Mia, Plus-Ten and REAP.
The lookup tables matched across all 129,280 input IDs and 99,092 keys.
The files still carry separate hashes for each model configuration.

Both TensorFold config readers accepted Mia and Plus-Ten at 384 experts
and REAP at 256. They rejected the opposite expert counts. These CPU
checks used the configs and tokenizer without loading the weights.

### Packaging ArcFlash on a Spark

The leader combined 32 new files with 854 it kept from the base
archive. We checked the running service before and after packaging
and confirmed it was unchanged.

| Experts | Input (bytes) | Upload | Packaging | Total | Archive (bytes) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 384 | 48,363,520 | 3.05 s | 14.08 s | 313.22 s | 152,044,898 |

One run per build. Upload and packaging each include SSH authorization
and startup. The total runs from controller launch through exit, including
checks on both ranks and cleanup. It excludes opening the SSH session
and checks that run before launch or after exit. We verified both
executable hashes in the archive. Packaging doesn’t run the compiler
or start the model.

<details>
<summary>Where did the rest of the time go?</summary>

We timed 11 SSH commands per job from authorization to exit. One
uploaded the input and another ran the job. The other nine checked
the pair and access before upload, before work and after work.
Time outside SSH includes local checks and controller shutdown.
Totals use unrounded times.

| Job | Upload | Remote work | SSH checks | Outside SSH | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Package 384 | 3.05 s | 14.08 s | 62.12 s | 233.97 s | 313.22 s |
| Quality 4K | 2.53 s | 39.19 s | 62.23 s | 260.41 s | 364.36 s |
| Quality 8K | 4.33 s | 37.95 s | 74.96 s | 637.94 s | 755.17 s |

In the Quality 8K run, 637.94 s of 755.17 s fell outside SSH.
We used a newer controller version. We measured 208.88 s before
the first command and 183.13 s between the second round of checks
and the build command. The build itself took about as long as 4K.

</details>

### Do the four profiles need different Triton kernels?

The saved CPU plans for [Quality 4K, Quality 8K, Turbo and REAP](tuning.md#other-engines-on-two-sparks)
each requested the same 106 variants on each rank. We compared the
function, constants and runtime parameters in all eight plans. Across
the 4,096- and 8,064-row plans, 66 variants had different launch counts.

[The compiler](https://github.com/jayleaton/deepseek-v41-tensorfold-spark/blob/c2ff5c723979b258dd40dbbc8177d19b2911ee45/engine/zig/tools/zig/triton_fill.py#L544-L583)
can skip a variant already present in its output. Matching requests
alone don’t prove that the compiled files are interchangeable.
Keep the rank reports and verify kernel coverage for each profile.

### Preparing ArcFlash assets

We prepared each bundle on the leader with a four-CPU quota, a 5 GiB
memory limit, no swap and no GPU access. Each build used the matching
engine archive. We checked the profile, the engine hash and the asset
inventory at a 131,072-token context.

The build compiles Triton kernels for SM121 and generates the Engram
token map and rotary position tables. It can reuse saved kernel plans
when the planner and signatures match. The saved results don’t show which
path ran. We [timed CPU planning separately](#cpu-planning-time).

| Profile | Variants | Files | Archive (bytes) | Build | Total | Available (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quality 4K | 106 | 118 | 62,275,911 | 39.19 s | 364.36 s | 11,369 |
| Quality 8K (8,064 rows) | 106 | 118 | 62,275,920 | 37.95 s | 755.17 s | 11,280 |

One run per profile. Build covers the remote command, including SSH
authorization and startup. Total uses the same controller clock as
packaging. The file count excludes the checksum list. Available is the
lowest host `MemAvailable` sample on the leader, rounded down to MiB.
We sampled at startup and about every three seconds during the build.
These checks don’t measure first-token latency or decode speed.

## Packaging ds41-fast

On one DGX Spark we packaged an ARM64 server built from
[ds41-fast v0.20.3](https://github.com/knapcio/ds41-fast/tree/41d62cd9e425e62bd2451160ff98dc830745b694)
with the [CUDA 13.5 release library](https://github.com/knapcio/ds41-fast/releases/tag/v0.20.3)
for SM121a. Both files were ready before timing started.

| Step | One run |
| --- | ---: |
| Upload the 42,086,400-byte input | 3.87 s |
| Run the packaging command over SSH | 5.87 s |
| Start to finish, including both steps and checks on both Sparks | 115.02 s |

The output archive was 42,079,393 bytes. We verified its contents and
checked that the existing service still responded. We timed packaging and checks
only. Compilation and GPU inference were outside this run.

The [two-Spark setup guide](tuning.md#native-server) uses the release
server for convenience. Our server was built separately at the same
revision and has a different checksum. Use the checksums in the guide
for those downloads.
