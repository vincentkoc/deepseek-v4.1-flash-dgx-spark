# DeepSeek V4.1 Flash 1214 · 2× DGX Spark

One ConnectX cable, two 128 GB Sparks, one OpenAI-compatible endpoint.
TensorFold splits the model across both GPUs. Each Spark reads its half of
Engram from its own NVMe drive.

Based on [Mia's two-Spark recipe](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/README.md).
This version uses **one RoCE rail**, the **2.92 bpw EXL3** checkpoint,
full expert routing and DSpark. Text and tools share two slots, each with
a 131,072-token limit. Vision and saved sessions are off.

## Quick start

Run these commands on a Mac or Linux controller with Python 3.11+ and
key-based SSH to both Sparks. Set up the [direct link](docs/setup.md)
first. The SSH aliases must match the Sparks' short hostnames.

```sh
cp scripts/local.example.toml local.toml
# Edit leader and follower in local.toml.
./prepare.sh --check
./prepare.sh
./start.sh
```

Prepare once. Allow **900 GiB free on the leader** and **650 GiB on the
follower**. The leader downloads the weights, builds the engine and sends
the model over the cable. Both GPUs need to be idle with at least 110 GiB
of available memory each. The first load took about 9½ minutes on our pair.

Start launches the follower first and checks RoCE on both ranks. It asks
for 17 + 25 to open the local Engram tables, then checks both ranks for
those reads. Wait for `Ready`.

For long prompts, use `./prepare.sh --prefill-4k` at the preparation step.
[4K prefill](docs/tuning.md#long-prompts) cut our median time to first text
by **12.64%** at 32K.

## Send a request

On the leader, or on your controller after [forwarding the port](docs/setup.md#remote-clients),
run this example.

```sh
curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1214","messages":[{"role":"user","content":"Write a Python function to reverse a list."}],"max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
```

## Daily commands

| Command | What it does |
| --- | --- |
| `./start.sh status` | Check both ranks and the leader's API. |
| `./start.sh bench` | Time a 32K lookup. Check the answer, first text, prefill rate and total time. |
| `./stop.sh` | Stop an idle pair, leader first. |
| `./start.sh` | Start again after a stop or reboot. |
| `./start.sh restart` | Stop and start both ranks without rebooting either host. |

## What to expect

On one 200 Gb/s link we measured **55.46 tokens/s** for one prose stream
and **85.52 tokens/s total** for two. Both are warm medians over six
rounds, timed from first to last text. A 122,923-token input returned the
correct seal. [Results and limits](docs/results.md) · [Setup and troubleshooting](docs/setup.md) · [Upstream code and tuning](docs/tuning.md)

Those measurements used our site launcher. The portable scripts here use
the same model and engine inputs with standard OpenSSH. We test the new
controller separately from the hardware runs.

## Credits

[MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) provides the configuration,
[EXL3 pack](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/deadcf390b3057d7d4b359ba26dc42fb9a071635)
and patches. [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
provides Engram. The runtime combines [TensorFold](https://github.com/ashhart/TensorFold),
[jayleaton's Spark work](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)
and [NVIDIA NCCL](https://github.com/NVIDIA/nccl). See [NOTICE](NOTICE) and [LICENSE](LICENSE).
