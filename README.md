# DeepSeek V4.1 Flash on two DGX Sparks

Run the 1214 checkpoint on a pair of 128 GB Sparks joined by one direct
ConnectX cable. The GPUs share the compute. Each rank reads its own
Engram rows from local NVMe. The model API listens on the leader's
loopback interface.

This is an independent adaptation of [Mia's two-Spark recipe](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/README.md).
It uses the [2.92 bpw EXL3 pack](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/deadcf390b3057d7d4b359ba26dc42fb9a071635),
the [official Engram shards](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
and [TensorFold](https://github.com/ashhart/TensorFold/tree/83b5b7f186570f74066f31454b43f499d54a8628)
with Mia's matching patches. The first profile keeps all experts, enables
DSpark and uses two slots, a 131,072-token context and a 262,144-token
shared pool. It targets text and tools. Active KV stays in unified
memory. Disk sessions and the vision sidecar are off.

## What the pair delivered

With the model warm, one cable and all experts retained, these were the
medians on [our measured pair](RESULTS.md). The text window excludes
the first token per stream. End-to-end includes prefill and HTTP time.

| Workload | Text tokens/s | End-to-end tokens/s | First text |
| --- | ---: | ---: | ---: |
| One prose stream | **55.46** | 53.20 | 215 ms |
| Two simultaneous streams, total | **85.52** | 80.48 | 443 ms per client |

[Matched prose tests](RESULTS.md#drafting-on-the-same-prose-prompts)
showed **28.5%** more end-to-end throughput with drafting at one client
and **16.9%** more at two. [Output hashes differed](RESULTS.md#does-batching-change-the-output)
for some prompts. These gains measure speed only.

All four retrieval tests passed up to **122,923 uncached input tokens**.
The 32,808-token run processed 2,702 input tokens/s. For small file edits
that mostly copy existing text, drafting cut median latency from 5.52 s
to 1.62 s. Supplying the file twice with `prediction` showed no additional
gain. See the [trial ranges and limitations](RESULTS.md#exact-file-edits)
or [replay the arithmetic](RESULTS.md#recalculate-the-results).

## Start here

Use two Linux arm64 hosts with a single GB10 GPU each, CUDA 13,
a matched RoCE v2 link and local NVMe. The service profile assumes a
standard first user with UID and GID 1000, a home directory on the root
volume, systemd with transient units, and Linux support for unnamed
temporary files. It needs 110 GiB of available memory on **each** host
at launch. Free the GPUs before starting. The first cold start took
9 minutes 29 seconds. The two transient services survive SSH logout
and require a fresh start after reboot.

1. [Stage the weights](#stage-the-weights) once on the leader.
2. [Build TensorFold and NCCL](BUILD.md) once in an offline arm64 container.
3. [Install, test the link and distribute the model](RUNTIME.md). Put
   the shared kernels on both ranks, pack Engram and verify the four
   tables.
4. [Start the two services and try a completion](SERVICE.md). Only the
   leader serves requests. Use an SSH forward for remote clients.
5. [Validate tools, long input and decode throughput](BENCHMARK.md).
   Compare the same synthetic edits with and without drafting.
6. [Choose the next experiment](TUNING.md). Follow the upstream code for
   expert pruning, KV storage, prefix reuse and hot or cold expert placement.

The controller uses Python 3.11+, Bash 4.3+, Git, jq and OpenSSH. On both
Sparks, use a short Linux hostname that matches its SSH alias. Keep the
same recipe revision on the controller and both ranks during setup. Keep
passwords, keys and machine-specific settings outside the checkout.

## Stage the weights

Start on the leader with Python 3.11 or newer on Linux. Use a local NVMe
directory outside the repository. Plan for at least 900 GiB of free space
on the leader and 650 GiB on the follower during the build. These are
conservative working budgets, including the packed and prepared files.

```sh
umask 077
root="$HOME/models/deepseek-1214"
python3 -I -B stage.py "$root" --workers 4
python3 -I -B stage.py "$root" --verify
```

[stage.py](stage.py) fetches only the public files in the
[weight manifest](weights.lock.json) over IPv4 HTTPS. An interrupted
download resumes with the same command. Each file must pass a full
SHA-256 check before publication. A mismatch stops the run. Inspect the
failed file first. The second command rehashes the files offline.

| Source | Files | Bytes | Where needed |
| --- | ---: | ---: | --- |
| Mia EXL3 | 48 | 212,950,338,176 | Both hosts |
| Official Engram source and metadata | 5 | 203,080,552,265 | Leader for packing |
| Download total | 53 | 416,030,890,441 | Once |

Each rank needs its own packed tables. The follower can verify its
model independently with `python3 -I -B stage.py "$root" --verify --group model`.

## Contributing

Run `python3 -B -m unittest discover` before sending a change. Include the
hardware, revision, workload, correctness check, error count and measured
range with performance claims. Keep private paths, network identifiers,
prompts from real users, credentials and machine-specific configuration
out of patches and reports.

## Credits

[MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)
provides the reference configuration, weight pack and patch stack.
[ashhart and the TensorFold contributors](https://github.com/ashhart/TensorFold)
provide the runtime. [jayleaton's Spark work](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)
supplies additional pinned patch inputs. [NVIDIA NCCL](https://github.com/NVIDIA/nccl)
provides GPU collectives. See the [exact versions](runtime.lock.json),
[license](LICENSE) and [attribution](NOTICE). Weights, container images,
compiled binaries and upstream source trees are fetched separately.
