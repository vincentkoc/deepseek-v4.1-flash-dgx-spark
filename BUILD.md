# Build the two-rank engine offline

Use one arm64 build and share the checked result. Keep both rank launchers on the
same revision and the same [engine settings](engine_config.py). These steps stage a
text model. They do not start a web service or change a firewall.

## Build commands

Use a Linux arm64 builder with Docker, Bash 4.3+, Python 3.11+, Git, curl
and jq. Choose an absolute `work` directory outside this checkout on local
storage with at least 12 GiB free for sources, temporary verification and
outputs. The larger model budget is separate. Create a fresh directory
and stage the pinned image before going offline.

```bash
set -euo pipefail
umask 077
work="$HOME/spark-1214-build"
mkdir -m 700 "$work"
inputs="$work/inputs"
artifacts="$work/out"
mkdir -m 700 "$artifacts"
docker pull --platform linux/arm64 "$(jq -er .base runtime.lock.json)"
python3 -I -B sources.py "$inputs"
python3 -I -B engine_config.py "$inputs/mia/scripts/config.sh" >"$artifacts/engine.json"
python3 -I -B bundle.py "$inputs" "$artifacts/engine-input.tar.gz" >"$artifacts/engine-input.sha"
python3 -I -B bundle.py --nccl "$inputs" "$artifacts/nccl-input.tar.gz" >"$artifacts/nccl-input.sha"
```

[sources.py](sources.py) fetches public snapshots, checks both patch
lists before applying them and pins the grammar tag. The 134 Mia patches
are numbered through 0135. The pinned stack skips 0089. The final
[bundle checks](bundle.py) cover the patched trees and compiler inputs.
Use an empty path for another attempt. For existing exports or a custom
mirror, see [manual input preparation](#manual-input-preparation).

The next four commands run serially on the builder. [offline.py](offline.py)
uses private, sealed inputs and a separate network-disabled container
per step. The last step reads only `config.json` and `tokenizer.json` from
the leader's verified [model directory](README.md#stage-the-weights).
Set `model` to that directory or a private copy of those two files.

```bash
read -r engine_in _ <"$artifacts/engine-input.sha"
read -r nccl_in _ <"$artifacts/nccl-input.sha"
model="$HOME/models/deepseek-1214/model"
python3 -I -B offline.py engine "$artifacts/engine-input.tar.gz" "$engine_in" "$artifacts" >"$artifacts/engine-build.json"
python3 -I -B offline.py collectives "$artifacts/nccl-input.tar.gz" "$nccl_in" "$artifacts" >"$artifacts/collectives-build.json"
engine="$artifacts/$(jq -er .file "$artifacts/engine-build.json")"
engine_sha=$(jq -er .sha256 "$artifacts/engine-build.json")
python3 -I -B offline.py aot "$engine" "$engine_sha" "$artifacts" \
    --flags "$artifacts/engine.json" >"$artifacts/aot-build.json"
aot="$artifacts/$(jq -er .file "$artifacts/aot-build.json")"
aot_sha=$(jq -er .sha256 "$artifacts/aot-build.json")
python3 -I -B offline.py assets "$engine" "$engine_sha" "$artifacts" \
    --flags "$artifacts/engine.json" --model "$model" --aot "$aot" "$aot_sha" >"$artifacts/assets-build.json"
```

Keep the three final receipts `engine-build.json`, `collectives-build.json`
and `assets-build.json` separately from the archives. Copy the archives
identified by their `file` fields to both hosts for [installation](RUNTIME.md).
Keep the generated `engine.json` for both service configurations. The AOT
archive is an intermediate result. The full assets archive includes it.

## Manual input preparation

Start with an empty, private scratch directory outside source control. Check
space and bandwidth on the controller and on each receiving volume first.
[The lock](runtime.lock.json) identifies each repository, revision, compiler
and codec digest. Use a controller with Git, Python 3.11+ and Bash 4.3+.

1. Export each named source tree at the pinned revision, with its key as
   directory name. Exclude Git metadata, local configuration, unrelated files
   and generated caches. For `jayref` only `engine/zig/tools/zig` is needed.
   For `jaypatch` use the three named reference patches below. Verify Git
   blob identities against the pinned trees before applying patches.
2. In `tf`, apply all 134 numbered patches in
   [Mia's patch directory](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/1035d447827b390a0c5e188dbb744d1b74265940/zig/patches-upstream)
   in bytewise lexical order with `git apply --whitespace=nowarn`. In `tfref`,
   apply the following from `jaypatch/patches` in order.

   - `0001-spark-stack-060.patch`
   - `0002-deepseek-v41-family.patch`
   - `0003-dsv41-literal-added-tokens.patch`

3. Keep one shallow bare dependency store named `xgrammar-release.git`. Fetch
   only the annotated tag `refs/tags/v0.2.8` at depth one, verify the peeled
   commit against the lock, and run `git fsck --strict`. The bundle uses the
   single pack/index pair and shallow boundary. The build verifies the tag
   and the DLPack commit again. No Git configuration, remotes or hooks are sent.
4. Save the three downloads with the exact filenames in the lock. The JPEG
   release asset needs an octet-stream response. If the official Zig server
   is slow, use [Mia's pinned mirror](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/zig/Dockerfile).
   The same SHA-256 is mandatory.
5. For the cable-restricted library used on this pair, add
   [NCCL 2.32.7-1](https://github.com/NVIDIA/nccl/tree/351f33fd087e0c4d0cfb99f1c61dc13da7996c28)
   under `nccl`. Only `src`, `makefiles`, `Makefile`, `LICENSE.txt` and
   `ThirdPartyNotices.txt` enter its build.

Run these from the recipe directory. Choose fresh output filenames.
[The packer](bundle.py) rejects changes to the source trees used for the builds.

```sh
umask 077
python3 -I -B bundle.py "$inputs" "$artifacts/engine-input.tar.gz"
python3 -I -B bundle.py --nccl "$inputs" "$artifacts/nccl-input.tar.gz"
python3 -I -B engine_config.py "$inputs/mia/scripts/config.sh" >"$artifacts/engine.json"
```

## How compilation works

Use the locked arm64 NVIDIA image. Run the two builds serially as an
unprivileged user in a disposable container, with its own network and IPC
disabled or isolated, a read-only root filesystem, no host mounts, no GPU,
no capabilities and no new privileges. Allocate 6 CPUs, 32 GiB memory,
22 GiB of executable tmpfs at `/work` and a 512 MiB tmpfs at `/tmp`.
Verify the full input SHA before handing it to the container. Track the
exact container ID for cleanup.

For either archive, the container command below consumes the verified
bytes from standard input and writes only the release archive to standard
output. Keep diagnostic output separate. [The main build](build.sh) includes
the Engram packer, token map and AOT tools, SM121 mailbox, codecs and grammar.
[The NCCL build](build_nccl.sh) produces a separate library and notices.

```sh
set -euo pipefail
cd /work
tar --no-same-owner -xzf -
bash /work/build.sh </dev/null >&2
tar -czf - --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 -C /work release
```

Check exit status, exact archive digest at both destinations, member paths,
types, sizes and the internal `SHA256SUMS`. Keep the two releases separate,
read-only and private. Paths starting with `/opt` below are container
paths. [The native launcher](rank_runtime.py) uses the verified release
paths under the user's model directory. Preserve the upstream licenses. Do not install
either over a system library.

## Restrict the direct link

The patched DeepSeek backend uses the
[TensorFold session](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/fabric/tp/tp.zig).
Verify the exact patched source and live listeners with every revision.
The role settings below assume one addressed physical cable with a verified
IPv4 RoCE v2 GID. Substitute the actual local values on each rank.

| Setting | Value |
| --- | --- |
| `TF_TP_RANK`, `TF_TP_WORLD`, `TF_TP_DEVICE` | `0` or `1`, `2`, `0` |
| `TF_TP_MASTER`, `TF_TP_LISTEN` | Numeric rank-zero cable IPv4 |
| `TF_TP_PORT`, `TF_TP_PLAN_PORT` | `29571`, `29578` |
| `TF_RANK_SECRET_FILE` | Same fresh owner-only file on both ranks |
| `TF_COMM_BACKEND`, `TF_TP_ROCE_WIRE`, `TF_TP_ROCE_FALLBACK` | `roce`, `verbs`, `error` |
| `TF_TP_ROCE_HCAS`, `TF_TP_ROCE_HCA` | `1`, `<device>:<gid-index>` |
| `TF_NCCL_LIB`, `TF_RANK_IPV4` | `/opt/collectives/lib/libnccl.so.2`, numeric local cable IPv4 |
| `NCCL_SOCKET_IFNAME`, `NCCL_SOCKET_FAMILY` | `=<interface>`, `AF_INET` |
| `NCCL_IB_HCA`, `NCCL_IB_GID_INDEX` | `=<device>:1`, verified local GID index |
| `NCCL_NET`, `NCCL_NET_PLUGIN` | `IB`, `none` |
| `NCCL_RAS_ENABLE`, `NCCL_OOB_NET_ENABLE` | `0`, `0` |

Leave `NCCL_COMM_ID` unset. The leading equals sign is part of each exact
[NCCL device selector](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html).
The [local patch](nccl_ports.py) limits the [listener path](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/misc/socket.cc)
to one explicit IPv4 address and ports 50000–50255. It checks the address
and assigned port before listening. Ensure the global ephemeral range includes
the whole interval. This relies on the Linux
[per-socket range option](https://man7.org/linux/man-pages/man2/IP_LOCAL_PORT_RANGE.2const.html).
Keep RAS off because its client listener has a separate implementation.

Limit traffic to the two direct-link addresses on the cable interface.
Allow TCP port 29578 from the follower to the leader for plan exchange
and TCP ports 50000–50255 between the two ranks in both directions.
Leave management and routing policy in place. Verify the physical peer,
addressing, RoCE counters and local listeners before copying weights.
The API stays on loopback. These scripts never change any firewall.
