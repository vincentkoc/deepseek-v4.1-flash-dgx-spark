# One cable, two Sparks, DeepSeek 1214

Measured on 28 December 2026 with two 128 GB DGX Sparks, one direct
200 Gb/s link, MTU 1500 and one IPv4 RoCE v2 rail. The host drivers
were from the 580 series. We left GPU clocks unchanged.
The upstream [Mia measurements](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/README.md)
use two rails and a different routing policy.

The run used the same pinned model and engine inputs as this repository.
The controller used site-specific SSH and service management. This
repository uses ordinary OpenSSH and operator-reviewed systemd commands.
We reconstructed both build input bundles from fresh upstream source
exports and the same pinned toolchain, codec files and grammar objects.
Both matched the input archives used on the Sparks byte for byte.
The portable Docker wrapper has separate tests. The production build
used the same inner scripts with a different container launcher.

## New prose

We used the [pinned Mia prompt](BENCHMARK.md#measure-new-prose-separately)
with a different suffix per request, greedy decoding, 256 output tokens
per stream, DSpark enabled, no supplied prediction and thinking disabled.
We excluded one warmup at each concurrency and alternated the order for
six measured rounds. Each request hit its output limit, used zero cached
tokens and passed the on-topic and diversity checks. All 18 measured outputs
had distinct hashes. The checks measure throughput. Factual
accuracy needs a separate evaluation.

| Clients | Runs | Text tokens/s, total | End-to-end tokens/s, total | First text per client (ms) | Errors |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6 | **55.46** (53.98–58.37) | 53.20 (51.82–55.85) | 215 (212–216) | 0 |
| 2 | 6 | **85.52** (82.79–91.51) | 80.48 (77.54–85.14) | 443 (223–480) | 0 |

Each value is a median with the full observed range. Text rate counts
tokens after each stream's first token across the first-to-last text
interval. End-to-end rate counts all tokens from submission to final SSE
completion, including prefill. The two streams overlapped for at least
5.118 seconds in every measured round. Individual server decode at two
clients was 42.80 tokens/s median (40.97–49.82).

The server accepted 732 of 1,253 drafted tokens in the single-client
runs and 1,343 of 1,880 in the two-client runs. Two clients delivered
more total output at the cost of higher first-text latency per client.
Use one slot at a time for latency-sensitive chat and allow overlap for
independent background requests.

### Drafting on the same prose prompts

We then [isolated the draft switch](BENCHMARK.md#isolate-drafting-on-new-prose)
on the same live deployment. We submitted each input twice with only
the draft flag changed. We alternated which version ran first,
excluded a warmup for each configuration and measured six groups per
setting. The 36 measured responses each generated 256 uncached,
non-reasoning tokens. All met the text and timing checks.

| Clients | Draft | End-to-end tokens/s | Text tokens/s | First text ms | Errors / requests |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | off | 41.35 (41.18–41.64) | 42.63 (42.46–42.93) | 209 (207–211) | 0 / 6 |
| 1 | on | 53.16 (51.80–55.40) | 55.41 (53.99–57.83) | 213 (212–246) | 0 / 6 |
| 2 | off | 69.05 (65.93–70.00) | 73.03 (69.56–74.11) | 433 (429–434) | 0 / 12 |
| 2 | on | 80.75 (77.76–85.53) | 86.43 (83.02–91.92) | 438 (436–441) | 0 / 12 |

The table uses medians and full ranges. Exact output hashes matched for
0/6 single-client and 12/12 two-client pairs.
With one client, drafting increased median end-to-end throughput by 28.5%.
With two clients, drafting increased median end-to-end throughput by 16.9%.
The different outputs limit this comparison to throughput. Equal
quality would need a separate evaluation.

### Does batching change the output?

The two concurrency levels originally used different prompt suffixes.
We [swapped all 18 inputs](BENCHMARK.md#check-whether-output-follows-concurrency)
between the two settings and repeated both draft modes. This gave four
outputs per input. Each two-client group showed overlapping generation.
All 36 additional responses passed the original checks. These extra
requests do not contribute to the speed estimates.

| Change on the same input | Output hashes that matched |
| --- | ---: |
| Default to explicit drafting at the original client count | 18/18 |
| Toggle drafting with one client | 0/18 |
| Toggle drafting with two clients | 16/18 |
| Change from one to two clients with drafting off | 0/18 |
| Change from one to two clients with drafting on | 1/18 |

With the same prompts, the two-client runs agreed more often across
draft settings. For a regression test, keep the batch size, draft flag
and sampling settings fixed. A hash difference shows the generated text
changed. It does not tell us which answer is better or why it changed.

## Exact file edits

Keep drafting on. Median request time fell from **5.520 s to 1.620 s**
on the synthetic rename task, a 70.7% reduction. Providing the original
file again as a prediction saved 1.5 ms at the median. The ranges overlap
and the counters are identical, so the extra field has no demonstrated
benefit here. The incumbent stays in place.

| Request | Correct | End-to-end ms | First text ms | Server decode tokens/s | Accepted / proposed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Drafting off | 6/6 | 5,520 (5,508–5,576) | 372 (369–386) | 43.15 (42.65–43.23) | 0 / 0 |
| Mia drafting | 6/6 | 1,620 (1,559–1,704) | 376 (375–446) | 178.57 (176.48–187.67) | 1,220 / 1,329 |
| Mia plus prediction | 6/6 | 1,618 (1,559–1,634) | 375 (374–377) | 178.55 (176.51–187.51) | 1,220 / 1,329 |

We kept the same live pair and used six different generated Python files,
one rename per file, all six orders of the three requests and one warm
worker. Each request processed 280 uncached input tokens and emitted 223
tokens with thinking disabled. [The scorer](score.py) checks the hash
of the entire edited file, allowing only an optional final newline. None
of the requests received the answer. Both drafting modes accepted 91.8%
of proposals across 112 rounds each. Most of the file can be copied, so
this workload cannot predict free-form coding speed.

The first campaign's scorer rejected all 18 trials. Its summary exposed
12 of the 17 fields that the scorer expected. We preserved that rejection,
[fixed the comparison](BENCHMARK.md#freeze-and-run-the-edit-test), repeated
the three warmups and ran a fresh campaign. Only the second run is scored.
All 18 attempts completed with no retries, errors, missing or queued work.
The worker's full metric digest, output hash, snapshot projection, objective,
attempt and trial identities matched. The search recorded drafting off as
a regression and signaled no ceiling. Neither alternative separated fully from the
incumbent latency range, so the excluded two-edit files remain unused.

Before and after the scored run, both service identities and listener
sets matched. Hardware counters rose by about 7.60 GB in each direction.
Minimum sampled available memory through the run was 11,344 MiB and
11,532 MiB on the two hosts. These are OS samples across startup and
testing. The counters cover the interval around the run, including the
measurement setup. They do not establish sustained link saturation.

## Correctness and prefill

The [functional checks](exercise.py) passed the exact JSON tool call
with an integer argument, a Messages completion whose token count
matched the counting endpoint and a reasoning request that produced
the correct integer with 15 reasoning tokens. A separate chat completion
through a loopback SSH forward returned 42 for 17 + 25.

At first the server rejected a request with `cache_salt` (HTTP 400).
[The DeepSeek backend](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/serve_engine.zig)
does not support that field. Removing the field fixed the request.
Sessions stayed off throughout, and the benchmark checks the usage
counters for cached tokens.

Each retrieval used a generated manifest with a unique target near
the middle. Each answer matched exactly. These are single observations
per length using the served tokenizer. First text includes prompt
processing. Prefill throughput uses the engine's prefill timer alone.

| Actual input tokens | Cached | First text (s) | Prefill (s) | Input tokens/s | Errors / runs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8,215 | 0 | 3.394 | 3.386 | 2426.5 | 0 / 1 |
| 32,808 | 0 | 12.173 | 12.143 | 2701.7 | 0 / 1 |
| 65,582 | 0 | 25.163 | 25.104 | 2612.4 | 0 / 1 |
| 122,923 | 0 | 49.198 | 49.089 | 2504.1 | 0 / 1 |

The largest input tested was 122,923 tokens. This is a retrieval check
within the configured context, with room for output. It says nothing
about accuracy at a million tokens or sustained concurrent prefill.

A separate two-client smoke test returned two correct edits of 223 tokens
each. Text overlapped for 1.588 s within a 2.345 s wall interval. These
requests copy most of the input. Treat them separately from new prose.

## Startup and memory

The first cold start took **569 seconds** from the start of the pair
controller to a verified health response and matching model ID. Both
engines reported native IB on the selected device, the expected RoCE GID,
two-rank transport and `io_uring` on their own Engram tables. Each process
had three scoped collective listeners. Only the leader had a model API
listener, bound to IPv4 loopback. Prediction lookup was armed.

On the first independent health check the operating systems reported
12,544 and 11,684 MiB available respectively. Each host wrote 44 prepared
images totaling 107,576,315,904 bytes plus one manifest. The images live
under the engine's [nested rank directory](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/prepared.zig).
This is an inventory check. Warm restart speed and prepared-only boot
remain unmeasured. Retain the original model and checked tables.

## Transport and inputs

- The [NCCL pilot](collective.py) validated a 32 MiB reduction and a
  separate nonuniform transfer. A single train of 32 broadcasts of 32 MiB
  took 81.65 ms at the slower end, **105.2 Gb/s of GPU payload**. Both
  ranks selected IB, saw three scoped TCP listeners and recorded increasing
  adapter counters. This measures the transport in isolation.
- The last three [file batches](distribute.py) carried 31.34, 31.34 and
  35.09 GB in 39.54, 39.08 and 53.50 seconds respectively. These include
  local storage and verification work. The receiver and sender agreed on
  the batch digests. These times exclude the initial file relay.
- The source completed all 53 SHA-256 checks, 416,030,890,441 bytes.
  The [model manifest](weights.lock.json) has 48 files totaling
  212,950,338,176 bytes. An independent offline read on each host
  verified all 48 in 115.45 and 96.38 seconds respectively.
- The [native installation](RUNTIME.md) matched on both machines.
  The final assets included both ranks' kernel needs, 133,120 RoPE
  rows and the token map derived from this tokenizer. All 129 installed
  files matched, 79,825,437 bytes. The geometry check covers 127 files.

## Settings

The [profile](engine_config.py) uses two parallel slots, a 131,072-token
per-request limit and a shared 262,144-token pool. It keeps the checkpoint's
normal routing, enables DSpark and copy drafting, and leaves disk sessions
and the vision sidecar off. The empty recipe setting `EXPERT_TOPP` keeps
the engine's [optional truncation](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/block.zig#L93-L96)
unset. [Engram completion batching](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/engram_io.zig#L394-L397)
uses the similarly named `ENGRAM_REAP_BATCH` setting. No experts were removed.

## Engram on local NVMe

The [packer](pack_tables.py) compared 200,004 rows per rank with the
official source. All 400,008 comparisons matched. Rank 0 retained
101,378,321,380 bytes, including its manifest. Rank 1 received
101,379,730,628 bytes over the direct connection in 118.21 seconds.
Full independent inventory checks on both hosts matched the four table
hashes and two manifests. The tables stay local to the rank that uses them.

The following [reader measurements](RUNTIME.md#measure-the-engram-reader)
use the native two-layer probe with eight CPUs available and a 65,536-row
cache. Each cell is p50 / p90 milliseconds for the pair of reads. The
small batch includes 200 trials of 32 rows per layer. The loaded case
includes 60 trials of 256 rows per layer with six CPU spinners.

| Reader | Rank 0, 32 | Rank 1, 32 | Rank 0, 256 loaded | Rank 1, 256 loaded |
| --- | ---: | ---: | ---: | ---: |
| `threads` | 0.51 / 0.67 | 0.43 / 0.55 | 2.55 / 2.97 | 2.10 / 2.29 |
| `aio` | 0.26 / 0.31 | 0.18 / 0.21 | 1.25 / 1.28 | 0.84 / 0.87 |
| `aio-poll` | 0.21 / 0.25 | 0.43 / 0.44 | 0.75 / 0.82 | 0.84 / 0.87 |
| `io_uring` | 0.20 / 0.24 | 0.14 / 0.16 | 1.14 / 1.19 | 0.82 / 1.10 |

All four modes ran on both hosts. Both layers initially opened with
`O_DIRECT`. At 32 rows all 12,800 requested rows were issued in each
cell. In the loaded case the range was 30,711–30,717 of 30,720. The
probe does not establish fully cold reads in that case or a verified
IOPS ceiling. The small-batch result supports starting with `io_uring`.
Rank 0's loaded tail favors polled AIO. Measure the effect on actual
requests before switching the serving backend, which uses a 524,288-row
cache.

## Recalculate the results

[The measurements](measurements/one-link.json) contain synthetic output
digests and numeric observations. No user content, addresses, service
identifiers or private campaign databases are included. Recalculate the
text windows, cache checks, prefill rates and exact edit scores locally.

```sh
python3 -I -B replay.py measurements/one-link.json
python3 -B -m unittest test_replay
```

This replays the calculations on the recorded data. To reproduce the
hardware run, follow [the benchmark guide](BENCHMARK.md). The complete
private queue includes additional checks on attempt order and provenance.
