# Measure one warm pair

Use a quiet, [verified serving pair](SERVICE.md). Run the commands from this
directory on the controller. Keep the SQLite database, frozen spec, report
and raw receipts in a private controller directory. They contain local paths
and routing metadata.

## Check the service

Set `leader` to the OpenSSH alias matching the short hostname of rank
zero. Confirm the expected rank digests, activation IDs, cache state, GPU
clocks, temperatures, free memory and RoCE counters on both hosts. Stop on
unexpected listeners, another workload, a rank restart or memory pressure.

```sh
python3 -I -B exercise.py "$leader" ready tool messages reasoning
python3 -I -B exercise.py "$leader" 8192 32768 overlap
python3 -I -B exercise.py "$leader" 65536 122880
```

The Messages test compares counted input tokens with actual usage including
cached input. The reasoning test checks the final answer and token counts.
The checks return metrics without user prompts. Run longer checks with
sufficient headroom. The retrieval cases
measure the served tokenizer's actual input length, check a synthetic seal
near the middle of the prompt, and reject cached inputs. Record reported
prefill time and time to first text separately. A single correct retrieval
establishes that case only. The two-client check requires two distinct,
correct outputs with overlapping text streams. It reports the total output
tokens divided by the entire wall interval, including both prefills.

The pinned [DeepSeek backend](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/serve_engine.zig)
does not support `cache_salt`. Supplying it returns HTTP 400. Leave sessions
disabled in the serving profile and reject any measured stream reporting
nonzero cached input. Identical edit prompts must stay identical across arms.

## Measure new prose separately

Use the [pinned Mia benchmark](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/tools/bench.py)
as the prompt source. The controller checks its digest, reads a single
literal and sends the prompt to the leader. It never imports the script.

```sh
python3 -I -B exercise.py "$leader" prose --mia-bench "$mia/tools/bench.py"
```

This is a local adaptation of Mia's decode and multi tests. The warmup
is repetition zero. Use all six subsequent runs at each concurrency,
alternating the order of one and two clients. Keep seed 1234, temperature
zero, 256 completion tokens, no thinking, no prediction, distinct variation
tags and a cold prompt cache. Each stream must reach its limit and report
actual drafts, varied text on topic and no cached tokens. That is a throughput
sanity check. It does not establish factual accuracy.

Compare `text_tps` with the upstream first-to-last text window, excluding
one token per stream. `aggregate_tps` includes both HTTP and prefill time.
Keep the engine's individual decode rates separate. Require actual text
overlap for two clients and report any failures before interpreting results.

## Isolate drafting on new prose

```sh
python3 -I -B exercise.py "$leader" draft-pairs --mia-bench "$mia/tools/bench.py"
```

Use the same six prompt variations as the prose run with one additional
warmup per setting. Each pair changes only the request's `draft` flag.
Alternate which concurrency runs first and which flag goes first at that
concurrency. Require the reported mode, proposal count, 256 output tokens,
zero cached input and the original text checks. Count exact output digest
matches between members of each pair. Greedy decoding alone cannot
establish byte equality across different GPU execution paths.

The primary metric is total end-to-end output tokens per second for each
concurrency. Report median and min–max for the six groups per setting.
A speed claim requires nonoverlapping ranges and all 36 measured responses
to pass. Any unmatched output limits the comparison to throughput at
fixed length and settings. Do not claim equal quality on that evidence.

### Check whether output follows concurrency

If hash agreement differs between the one- and two-client tests, first
control for the different prompt suffixes. Run the same 18 inputs at
the opposite concurrency with each draft mode.

```sh
python3 -I -B exercise.py "$leader" draft-cross --mia-bench "$mia/tools/bench.py"
```

Each `sources` entry is the original round, client count and zero-based
client index. Match the request by that triple and the draft flag. Check
the prompt length and compare the output SHA-256 across the four settings
for each input. Require actual overlap in every two-client group. Treat
this as an output comparison only. The batches differ in size, and this
test has no independent latency warmups or factual grading.

## Freeze and run the edit test

Use Python 3.12 and the locked environment for
[autoresearch-swarm](https://github.com/vincentkoc/autoresearch-swarm/tree/f355bd1954695ddf70b4c0f1cc890367aa68675f).
The client agent stays warm over a single SSH connection. It
measures the leader's loopback HTTP interface. SSH setup and internet latency
are outside the clock. The service stays loaded throughout.

If the controller does not already have the pinned package, prepare its
environment outside this checkout. This step uses the upstream lockfile.
The model hosts need no benchmarking package.

```bash
set -eu
: "${swarm:?set swarm to the absolute path of the pinned source tree}"
umask 077
state="$HOME/spark-1214-runs"
mkdir -m 700 "$state"
# Point swarm at your verified checkout of the revision linked above.
test "$(GIT_NO_LAZY_FETCH=1 git -C "$swarm" rev-parse HEAD)" = f355bd1954695ddf70b4c0f1cc890367aa68675f
(cd "$swarm" && uv export --frozen --no-dev --no-emit-project) >"$state/requirements.txt"
uv venv --python 3.12 "$state/env"
uv pip install --python "$state/env/bin/python" --require-hashes -r "$state/requirements.txt"
. "$state/env/bin/activate"
export PYTHONPATH="$swarm/src"
python3 -B -m research_swarm --help
```

Set `rank0` and `rank1` to the lowercase SHA-256 hashes of the programs
installed by [rank_unit.py](rank_unit.py).

1. Inspect one unscored warmup per request type using seed 5. Require exact
   edits and verified execution in all three. If a warmup fails, diagnose it
   and make a new revision before freezing a scored run.
2. Set `state` to an existing private directory and choose a fresh campaign
   name. Record the digest printed by `campaign.py`. It binds both deployed
   programs, the recipe revision, workload, harness and budget. Run once
   without editing the checkout, scorer or spec.
3. Capture the queue and compare it with the recorded observations.
   [receipt.py](receipt.py) reads the swarm MCP projections and obtains
   full observations from the same queue. The pinned
   [store](https://github.com/vincentkoc/autoresearch-swarm/blob/f355bd1954695ddf70b4c0f1cc890367aa68675f/src/research_swarm/swarm/store.py#L38-L39)
   sorts keys. The [snapshot](https://github.com/vincentkoc/autoresearch-swarm/blob/f355bd1954695ddf70b4c0f1cc890367aa68675f/src/research_swarm/swarm/report/__init__.py#L548-L555)
   includes the first 12 metrics. Check the projected values, attempt,
   primary latency and worker digest of the full metric set before scoring.
   Use the named `elapsed_ms` field in the report. The CLI progress line
   can display another counter. The reader records failures and regressions
   with the swarm's negative memory ledger. An empty pivot list does not
   establish a hardware ceiling.

```sh
umask 077
name=edit-01
base="$state/$name"
python3 -I -B bench.py smoke "$leader"
digest=$(python3 -I -B campaign.py "$leader" "$name" "$base.yaml" --ranks "$rank0" "$rank1")
printf '%s\n' "$digest"
python3 -B -m research_swarm run "$base.yaml" --warm --db "$base.sqlite"
python3 -B receipt.py "$base.sqlite" "$name" "$base-receipt.json"
python3 -I -B score.py "$base.yaml" "$digest" "$base-receipt.json"
python3 -B -m research_swarm report view --db "$base.sqlite" --campaign "$name" \
  --metric elapsed_ms --direction minimize --title 'Warm code edits (ms)' --output "$base.html"
```

The only mutable parameter is the request type. The CPU slot represents
the single benchmark worker. That worker exercises both GPUs. No code
diff, model edit, network change or service restart is allowed in a run.

| Request | Drafting | Prior file |
| --- | --- | --- |
| `plain` | Disabled | In prompt |
| `mia` | Enabled | In prompt |
| `prediction` | Enabled | Also supplied as `prediction.content` |

The prior file is always the unedited input. No candidate receives the
answer. Request-level prediction may add no value when prompt lookup
already finds the text. A request containing this field alone does not
prove which internal drafter produced any particular token.

## Decide

[bench.py](bench.py) uses six distinct one-edit files, each with all three
requests in a different order. One worker, 18 attempts, no retry, 200 seconds
per trial, 45 minutes maximum. Use greedy decoding, no thinking, no prompt
hits and no tools. The clock starts just before HTTP submission and stops at
the final SSE marker. The engine's decode rate excludes the first token.
Check that the draft mode and actual counters agree. Preserve all text
except for a single optional final LF. [score.py](score.py) checks the hashes
again and rejects incomplete or reordered evidence.

Report median and range, sample count, errors, accepted and proposed tokens,
time to first text and end-to-end latency. A candidate must pass every case
and its slowest request must beat the fastest baseline request. Only then set
`winner` to the reported candidate and test three previously excluded files
with two edits each, in alternating order.

```sh
python3 -I -B bench.py holdout "$leader" --candidate "$winner" > "$base-holdout.jsonl"
python3 -I -B score.py "$base.yaml" "$digest" "$base-receipt.json" --holdout "$base-holdout.jsonl"
```

Require the same separation and zero errors on the holdout before
recommending a change for this workload. Overlap leaves the incumbent in
place. A ranking in the browser is exploratory. Keep the raw queue and
the scorer decision together. This test says nothing about general model
quality, sampled chat, vision or sustained multi-user throughput.
