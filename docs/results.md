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

## Headless restart

The first cold launch took 569 seconds. After rebooting each host once,
we started the pair manually with prepared weights. The successful
attempt took **191 seconds** from follower start confirmation to the
first correct answer. An earlier launch had already loaded the weights,
so these timings cannot isolate the benefit of the cache.

Both ranks reported local Engram reads after that first request.
Tool arguments, Messages, reasoning and cancellation passed. Two edits
ran concurrently and both matched the expected output.

The portable benchmark client retrieved the right seal from 32,849
uncached tokens. First text arrived in 11.932 s at 2,760.1 input tokens/s
in this single run. The hardware tests used our site launcher. We tested
the portable controller separately.

[Full run and replay instructions](https://github.com/vincentkoc/deepseek-v4.1-flash-dgx-spark/blob/f6c2a39120878047428f9dd41ff6637f6d0c97b4/RESULTS.md#recalculate-the-results) · [Original numeric measurements](https://github.com/vincentkoc/deepseek-v4.1-flash-dgx-spark/blob/f6c2a39120878047428f9dd41ff6637f6d0c97b4/measurements/one-link.json)
