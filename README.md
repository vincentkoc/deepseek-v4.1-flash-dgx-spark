![A hand holds a pocket ocean with two blue whales in dappled sunlight](docs/pocket-ocean.jpg)

# DeepSeek V4.1 Flash 1214 · 2× DGX Spark

Serve DeepSeek from two 128 GB Sparks over one ConnectX cable, with a single OpenAI-compatible endpoint. [See measured performance](#measured-performance).

[![Python 3.11+](docs/badges/python.svg)](docs/setup.md#before-the-first-run) [![License: Apache 2.0](docs/badges/license.svg)](LICENSE) [![Sponsor on GitHub](docs/badges/sponsor.svg)](https://github.com/sponsors/vincentkoc)

**English** · [简体中文](docs/i18n/README.zh-CN.md) · [日本語](docs/i18n/README.ja.md) · [한국어](docs/i18n/README.ko.md) · [Español](docs/i18n/README.es.md) · [Français](docs/i18n/README.fr.md) · [Deutsch](docs/i18n/README.de.md) · [Русский](docs/i18n/README.ru.md)

TensorFold splits the model across both GPUs. Each Spark reads its half of the Engram tables from its own NVMe drive. Text and tool calls share two slots of 131,072 tokens each. Vision and saved sessions are off.

This version of [Mia’s two-Spark recipe](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/README.md) uses one RoCE rail, the **2.92 bpw EXL3** checkpoint, full expert routing and DSpark.

## Quick start

- [Set up the Sparks and the direct link](docs/setup.md). Use a Mac or Linux controller with Python 3.11+ and SSH keys for both Sparks.
- Leave **900 GiB free on the leader** and **650 GiB on the follower** for the first build.
- Both GPUs must be idle. Each Spark needs at least 110 GiB of available memory.

From the repository root on the controller, copy the example once:

```sh
cp scripts/local.example.toml local.toml
```

In `local.toml`, set `leader` and `follower` to the SSH aliases. Each alias must match that Spark’s short hostname. Check the pair before downloading the weights:

```sh
./prepare.sh --check
```

Once the check passes, prepare the pair and start the server. The leader downloads the weights, builds the engine and sends the model over the cable.

```sh
./prepare.sh
./start.sh
```

The first load took about 9½ minutes on our pair. The controller starts the follower first and checks RoCE on both ranks. It asks the model for 17 + 25 to open the Engram tables, then checks for local reads on both ranks.

Wait for `Ready. The leader serves http://127.0.0.1:8888/v1`. After a stop or reboot, run only `./start.sh` from the same checkout.

For long prompts, use `./prepare.sh --prefill-4k` at the preparation step.
[Check the space needed for a second profile](docs/tuning.md#long-prompts) before switching.

## Send a request

Run this on the leader, or [forward the port](docs/setup.md#remote-clients) and run it on the controller:

```sh
curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "DeepSeek-V4.1-Flash-1214",
    "messages": [{"role": "user", "content": "Write a Python function to reverse a list."}],
    "max_tokens": 256,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

Look for the Python function in `choices[0].message.content`.

## Daily commands

| Command | What it does |
| --- | --- |
| `./start.sh status` | Check both ranks, Engram reads and whether the API is idle. |
| `./start.sh bench` | Check a 32K lookup on an idle pair. Add `--warmup --repeat 6` to time six lookups after warmup or [compare saved blocks offline](docs/tuning.md#compare-two-profiles). |
| `./stop.sh` | Stop an idle pair, leader first. |
| `./start.sh` | Start again after a stop or reboot. |
| `./start.sh restart` | Restart both ranks without rebooting either host. |

## Measured performance

**4K prefill cut the wait for text by 12.64%** on uncached 32K lookups.
Both profiles found all six answers. The lowest available memory we saw
was 11,861 MiB on 2K and 8,850 MiB on 4K.

| Mia profile | First text at 32K | Prefill (tokens/s) | Prose, 1 client (tokens/s) | Prose, 2 clients (total tokens/s) |
| --- | ---: | ---: | ---: | ---: |
| 2K default | 12.962 s | 2,541 | 55.8 | 83.4 |
| 4K | **11.324 s** | **2,908** | 55.1 | **85.8** |

[Medians over six rounds](docs/results.md#4k-prefill) on one 200 Gb/s rail,
full routing and DSpark, thinking off. We timed prose from first to last
text. We used our own launcher and tested the portable controller separately
with the same model and engine inputs.

For [Mia’s v1.7.2](docs/tuning.md#mia-v172), start with `PREFILL_FAST=1`
on 2K. It conflicts with the 4K profile above. We checked the new
settings offline and still use the pinned version for both rows.

- **Code with reasoning.** On [five Go prompts from Protocol 5](docs/results.md#spark-model-bench),
  4K prefill and low effort reached a median 78.06 tokens/s including reasoning.
  Median wait was 0.39 s for the first token and 46.85 s for visible code.
  For [Protocol 6](docs/results.md#protocol-6), check visible replies and
  four-client overlap before comparing answers.
- **Edits.** Drafting cut the median from 5.520 to 1.620 s.
  [All six Python renames](docs/results.md#exact-edits) passed both ways.
- **Long input.** The model found the right code in a single uncached
  [122,923-token prompt](docs/results.md#long-input). First text took 49.20 s.

<details>
<summary>Drafting, routing, NVMe, startup and build results</summary>

- **[Speculative decoding](docs/results.md#speculative-decoding).** Drafting raised
  median end-to-end prose throughput by **28.5%** with one client and **16.9%**
  with two. On the same 18 prompts, switching drafting on changed all
  18 solo replies and two of the paired replies.
- **Routing.** We kept full top-six routing. [Top-p 0.85](docs/results.md#expert-routing)
  raised one stream’s text rate by 10% but changed all 18 prose replies.
  [REAP 256](docs/checkpoints.md#where-pruning-saves-space) saves 61.38 GiB
  of expert weights. We [checked all 131,017 tensors](docs/checkpoints.md#make-a-reap-copy-from-mia).
  The [online lineage check](docs/checkpoints.md#check-the-retained-experts)
  used **288 shard reads instead of 448** for the same bytes.
- **NVMe.** For 32 rows per layer, median [Engram reads](docs/results.md#engram-reads-from-nvme)
  with `io_uring` took 0.20 ms on the leader and 0.14 ms on the follower.
  In one [session replay test](docs/results.md#session-replay-from-nvme), six disk restores
  cut the time for nine replies from 23.234 to 13.974 s. At least one
  follow-up changed, so saved sessions stay off.
- **Warmup.** We saw the first correct answer [172.50 s after follower start](docs/results.md#4k-warmup-after-a-reboot).
  We excluded this 4K run from restart results because an access check failed.
- **Preparation.** [4K kernel planning](docs/results.md#cpu-planning-time)
  fell from 615.72 to 356.51 s on ARM64 with a four-CPU quota. On a Mac,
  [checking both ranks together](docs/setup.md#final-checks-on-both-sparks)
  cut the median from 394.1 to 200.8 ms for a 384 MiB test.
  On Linux ARM64, [checking the Engram inputs](docs/setup.md#checking-the-engram-inputs)
  took 52.06 ms instead of 97.36 ms for 263 MiB of synthetic files in memory.
  [Resuming a 40 MiB shard](docs/results.md#resuming-a-shard-on-the-follower)
  with 32 MiB saved took 62.79 ms instead of 119.47 ms in a local Linux ARM64
  receiver test. This excludes network time.
- **ArcFlash.** We [built the 384- and 256-expert versions of 1.5.0](docs/results.md#compiling-on-a-separate-arm64-builder)
  in 28 min 11 s on a separate ARM64 machine, compiling the SM121 kernels
  once. [Packaging on a Spark](docs/results.md#packaging-arcflash-on-a-spark) took
  14.08 s for 384 experts, 313.22 s with upload and checks.
  [Building the kernel bundles](docs/results.md#preparing-arcflash-assets) took
  39.19 s for Quality 4K and 37.95 s for Quality 8K. Both had 106 variants.
  On Linux ARM64, two workers cut [Plus-Ten preparation](docs/checkpoints.md#prepare-a-plus-ten-copy-for-arcflash)
  from 26.26 to 16.85 ms for 45 synthetic 1 MiB shards in memory.
  You can [compare saved 4K and 8K runs](docs/tuning.md#compare-two-profiles).
  For [ArcFlash 1.7.1](docs/tuning.md#arcflash-prefill), `PF_IX=1` needs
  `STREAM_RB=2`. We checked the settings offline. Inference timings are pending.
- **Native.** [Packaging ds41-fast](docs/results.md#packaging-ds41-fast)
  took 5.87 s on a Spark, 115.02 s with upload and checks.
  [Scale packing](docs/tuning.md#native-scale-packing) fell from 7.77 to
  0.25 ms per synthetic region on Linux ARM64. We still need to time
  [native expert reads](docs/tuning.md#native-expert-io) during inference.
  [Try v0.21.0](docs/tuning.md#native-server) with the same native packs.
  [Check both RoCE indices](docs/tuning.md#one-cable-can-carry-two-rails) first.
  This release uses the first index for both devices.
- **Controller.** [Copying the runtime](docs/setup.md#copying-runtime-archives)
  used two SSH sessions instead of six in local tests. With a full cache,
  the follower verified the archives in one session with no retransmission.
  [Readiness checks](docs/setup.md#startup-checks) took two sessions for
  20 pending polls, down from 63. The warmup prompt and both final checks
  took two more, down from three. [Six lookups](docs/setup.md#benchmark-sessions)
  used two sessions, down from 27. Adding a 32K warmup now uses those
  same two sessions, down from four with separate commands.
  [Stopping an idle pair](docs/setup.md#stop-an-idle-pair) took seven sessions, down from nine.
  Sending only the files each command needs cut the compressed input by
  57% for preflight and 74% for status and the six lookups.
  The 32K check used one tokenizer call instead of two.

</details>

[Results and limits](docs/results.md) · [Troubleshooting](docs/setup.md#troubleshooting) · [Upstream code and tuning](docs/tuning.md)

## Credits

[MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) provides the configuration,
[EXL3 pack](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/deadcf390b3057d7d4b359ba26dc42fb9a071635)
and patches. [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
provides Engram. The runtime combines [TensorFold](https://github.com/ashhart/TensorFold),
[jayleaton's Spark work](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)
and [NVIDIA NCCL](https://github.com/NVIDIA/nccl). See [NOTICE](NOTICE) and [LICENSE](LICENSE).
