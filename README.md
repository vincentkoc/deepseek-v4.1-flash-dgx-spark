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
| `./start.sh bench` | Check a 32K lookup on an idle pair. Add `--repeat 6` for a median or [check run order and compare saved blocks offline](docs/tuning.md#compare-two-profiles). |
| `./stop.sh` | Stop an idle pair, leader first. |
| `./start.sh` | Start again after a stop or reboot. |
| `./start.sh restart` | Restart both ranks without rebooting either host. |

## Measured performance

**4K prefill cut the wait for text by 12.64%** on uncached 32K lookups.
Both profiles found the correct answer on all six prompts. Prose throughput
stayed close to the default.

| Mia profile | First text at 32K | Prefill (tokens/s) | Prose, one client (tokens/s) | Prose, two clients (total tokens/s) |
| --- | ---: | ---: | ---: | ---: |
| 2K default | 12.962 s | 2,541 | 55.8 | 83.4 |
| 4K | **11.324 s** | **2,908** | 55.1 | **85.8** |

[Medians over six rounds](docs/results.md#4k-prefill) on one 200 Gb/s rail,
with full routing and DSpark enabled. Thinking was off. We timed prose from the
first to the last text chunk. We ran these tests with our own launcher. We tested the portable
controller separately with the same model and engine inputs.

- **Code with reasoning.** With 4K prefill and low effort, [five Go prompts](docs/results.md#spark-model-bench)
  had a median rate of 78.06 tokens/s including reasoning. Median wait
  was 0.39 s for the first token and 46.85 s for visible code.
- **Long input.** The model found the right 12-character code in a
  [122,923-token prompt](docs/results.md#long-input) in one uncached test.
- **Preparation.** With a four-CPU quota on ARM64, [4K kernel planning](docs/results.md#cpu-planning-time)
  fell from 615.72 to 356.51 s (−42.1%). In a 384 MiB test on a Mac,
  [checking both ranks together](docs/setup.md#final-checks-on-both-sparks)
  cut the median from 394.1 to 200.8 ms (−49.0%). We haven’t timed the full check on Sparks.
- **Native alternative.** On one Spark, [packaging ds41-fast](docs/results.md#packaging-ds41-fast)
  took 5.87 s. The full run with transfer and checks took 115.02 s.
  We haven’t measured inference with this package yet.
- **Warmup after reboot.** In a [4K test](docs/results.md#4k-warmup-after-a-reboot),
  the first correct answer arrived 172.50 s after the follower reported
  a successful start. Both ranks were still running at a later check.
  We excluded this run from the restart table because the original
  access check failed.
- **Controller.** Local tests used 2 SSH sessions for [20 pending polls](docs/setup.md#startup-checks)
  (down from 63) and 2 for [six lookups](docs/setup.md#benchmark-sessions)
  (down from 27). Compression cut preflight input by 66.6%. The quick 32K
  check used one tokenizer call instead of two for the same chat request.
- **NVMe.** [Engram reads](docs/results.md#engram-reads-from-nvme) with `io_uring`
  took 0.20 ms on the leader and 0.14 ms on the follower at the median
  for a batch of 32 rows per layer. For native ds41-fast, [check page sorting
  and measure expert reads](docs/tuning.md#native-expert-io) separately for
  prefill and decode on each rank.
  [Saved sessions](docs/tuning.md#repeated-turns) stay off. The trial recorded
  six disk hits, but at least one reply changed.
- **Native packing.** The [optional ds41-fast patch](docs/tuning.md#native-scale-packing)
  cut median time per synthetic expert scale region from 7.77 to 0.25 ms
  (−96.8%) on Linux ARM64. The full model pack remains untimed.
- **Pruning.** [REAP 256](docs/checkpoints.md#where-pruning-saves-space) saves
  61.38 GiB of expert weights per checkpoint. With six routed experts per layer,
  Mia and REAP each select 2.877 GiB per token. We [verified all 131,017 tensors](docs/checkpoints.md#make-a-reap-copy-from-mia)
  in the smaller pack.

[Results and limits](docs/results.md) · [Troubleshooting](docs/setup.md#troubleshooting) · [Upstream code and tuning](docs/tuning.md)

## Credits

[MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) provides the configuration,
[EXL3 pack](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/deadcf390b3057d7d4b359ba26dc42fb9a071635)
and patches. [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
provides Engram. The runtime combines [TensorFold](https://github.com/ashhart/TensorFold),
[jayleaton's Spark work](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)
and [NVIDIA NCCL](https://github.com/NVIDIA/nccl). See [NOTICE](NOTICE) and [LICENSE](LICENSE).
