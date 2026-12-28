# Measured on one link

Two 128 GB DGX Sparks, one 200 Gb/s RoCE v2 rail, MTU 1500, 580-series
drivers and stock clocks. The 1214 EXL3 model used full routing, DSpark,
two slots, a 262,144-token pool and local Engram tables. Disk sessions
and thinking were off for the speed tests.

## New prose

Medians and full ranges from six warm rounds per setting. Each request
generated 256 tokens. We alternated concurrency and excluded one warmup
per setting. No errors in 18 measured requests.

| Clients | Text tokens/s, total | End-to-end tokens/s, total | First text per client |
| ---: | ---: | ---: | ---: |
| 1 | 55.46 (53.98–58.37) | 53.20 (51.82–55.85) | 215 ms (212–216) |
| 2 | 85.52 (82.79–91.51) | 80.48 (77.54–85.14) | 443 ms (223–480) |

Text rate counts tokens after the first per stream, across the first to
last text interval. End-to-end includes prefill and HTTP. Enabling drafts
in a separate matched test improved median end-to-end throughput by 28.5%
at one client and 16.9% at two. Some outputs changed. These numbers
measure speed only.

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

The prompts follow [the benchmark](../scripts/client.py). Set both
the stock label seed and sampling seed to the listed value in place of
101. The 65K case uses seed 5 and 4,725 boxes. First text and
total are client times. Prefill is the engine's input processing time.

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

This test checks repeatability. It cannot tell us which reply was better
or why the tokens changed. The active context stayed in memory. Both
runs read Engram from local NVMe.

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
