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
shared pool. It targets text and tools.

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
