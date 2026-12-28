![A hand holds a pocket ocean with two blue whales in dappled sunlight](docs/pocket-ocean.jpg)

# DeepSeek V4.1 Flash 1214 · 2× DGX Spark

Serve DeepSeek from two 128 GB Sparks over one ConnectX cable, with a single OpenAI-compatible endpoint.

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
[4K prefill](docs/tuning.md#long-prompts) cut our median time to first text
by **12.64%** at 32K.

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
| `./start.sh status` | Check both ranks and the leader’s API. |
| `./start.sh bench` | Check a 32K lookup on an idle pair. Report the answer check, time to first text, prefill rate and total time. |
| `./stop.sh` | Stop an idle pair, leader first. |
| `./start.sh` | Start again after a stop or reboot. |
| `./start.sh restart` | Restart both ranks without rebooting either host. |

## Measured performance

On one 200 Gb/s link we measured **55.46 tokens/s** for one prose stream and **85.52 tokens/s total** for two. Both are medians over six warm rounds, timed from first to last text. In a separate test, the model found the correct 12-character code in a 122,923-token input.

We used our site launcher for these hardware runs. The portable scripts use the same model and engine inputs with standard OpenSSH. We tested the portable controller separately.

[Results and limits](docs/results.md) · [Troubleshooting](docs/setup.md#troubleshooting) · [Upstream code and tuning](docs/tuning.md)

## Credits

[MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) provides the configuration,
[EXL3 pack](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/deadcf390b3057d7d4b359ba26dc42fb9a071635)
and patches. [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
provides Engram. The runtime combines [TensorFold](https://github.com/ashhart/TensorFold),
[jayleaton's Spark work](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)
and [NVIDIA NCCL](https://github.com/NVIDIA/nccl). See [NOTICE](NOTICE) and [LICENSE](LICENSE).
