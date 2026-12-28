# Install and verify the native pair

Start from the [pinned build](BUILD.md), [link requirements](BUILD.md#restrict-the-direct-link) and
[staging manifest](weights.lock.json). Run the published Python files from
the same checked revision. Keep the controller's aliases, address proofs
and private working paths outside Git.

## Install the engine without replacing system libraries

On each host use a private directory on the root NVMe volume.
Create the follower's empty directory with `mkdir -p -m 700 "$HOME/models/deepseek-1214"`.
Copy the three archives named by the build receipts into this directory
on each host. Keep their original names, mode 0600 and owner UID 1000.
The engine and NCCL filenames start with `release-`. The asset bundle
starts with `assets-`. The rank verifies all three at every startup.
Keep them even after unpacking.

Run as UID 1000. Set `artifacts` to the private directory containing
the builder's JSON receipts, including the original hashes and sizes.

```sh
umask 077
root="$HOME/models/deepseek-1214"
engine_sha=$(jq -er .sha256 "$artifacts/engine-build.json")
engine_bytes=$(jq -er .bytes "$artifacts/engine-build.json")
nccl_sha=$(jq -er .sha256 "$artifacts/collectives-build.json")
nccl_bytes=$(jq -er .bytes "$artifacts/collectives-build.json")
assets_sha=$(jq -er .sha256 "$artifacts/assets-build.json")
assets_bytes=$(jq -er .bytes "$artifacts/assets-build.json")
python3 -I -B release.py "$root" engine "$engine_sha" "$engine_bytes"
python3 -I -B release.py "$root" collectives "$nccl_sha" "$nccl_bytes"
python3 -I -B release.py "$root" assets "$assets_sha" "$assets_bytes"
python3 -I -B release.py "$root" assets "$assets_sha" "$assets_bytes" --verify
python3 -I -B release.py "$root" engine "$engine_sha" "$engine_bytes" --verify
python3 -I -B release.py "$root" collectives "$nccl_sha" "$nccl_bytes" --verify
```

[The installer](release.py) checks sealed archive bytes, rejects links and
special permissions, checks the complete checksum inventory and publishes
one directory per digest under `runtime`. Compare both reports across ranks.
An existing installation is verified in place. A discrepancy stops the run.

## Prove the cable before copying data

On the controller, set `private` to an absolute, owner-only directory. Both
OpenSSH aliases must match their targets' short names. For each rank
compute the SHA-256 of the exact UTF-8 string `<cable IPv4>/<lowercase MAC>`
without a trailing newline. Use the previously verified link identities.
Configure key-based access from the controller to each host, verify the
two SSH host keys independently and use a POSIX-compatible login shell.
The [SSH adapter](transport.py) requires batch login and disables forwarding
for these worker sessions. The two hosts need the same interface name,
HCA name and GID index. The selected GID must map to the expected IPv4 address on the
point-to-point /30. Keep each receipt and worker private. Run this locally on
each host after selecting the cable interface and checking its address.

```bash
ip -4 -br address show dev "$interface"
ibdev2netdev
show_gids
mac=$(cat "/sys/class/net/$interface/address")
printf '%s/%s' "$cable_ipv4" "$mac" | sha256sum
```

Use the two digests for `leader_seal` and `follower_seal` on the controller.
Set `leader` and `follower` to the short hostnames. On the controller,
read `nccl_sha` and `nccl_bytes` from the same build receipt as above.
The transfer uses that NCCL release and CUDA 13 on each host.

```bash
link=(--seals "$leader_seal" "$follower_seal" --interface "$interface"
      --hca "$hca" --gid "$gid" --library "$nccl_sha" "$nccl_bytes")
python3 -I -B transfer.py prepare probe "$leader" "$follower" "$private/probe.py" "${link[@]}"
# Inspect the generated source. Use its reviewed SHA-256 below.
python3 -I -B transfer.py run "$leader" "$follower" "$private/probe.py" --sha256 "$probe_sha"
```

[The controller](pair_control.py) passes an ephemeral NCCL identifier through
two independent SSH pipes. [The probe](collective.py) requires native IB
on the selected HCA, checks the process's TCP listeners and reads hardware
counters. It verifies a 32 MiB sum across different rank inputs, times 32
broadcasts of 32 MiB and validates a separate nonuniform, unaligned transfer
byte for byte. Both ranks must exit successfully. Divide `8 * bytes` by the
larger `nanoseconds` for decimal Gbit/s. This measures GPU broadcast payload.
Storage, checksum verification and model inference have separate timings.

After both ranks pass, stop any existing destination writer and confirm the
staging lock is free. Check both disk budgets. To copy the published model
files over the cable, use a second reviewed worker.

```bash
python3 -I -B transfer.py prepare model "$leader" "$follower" "$private/model.py" "${link[@]}"
python3 -I -B transfer.py run "$leader" "$follower" "$private/model.py" \
    --sha256 "$model_worker_sha" --seconds 1900
```

[Each batch](distribute.py) selects complete source files absent on the
receiver. It compares an interrupted SSH relay's prefix before appending,
hashes the entire receiving file from disk and publishes without replacement.
The receiver acknowledges the batch only after syncing the directories.
Repeat the reviewed worker only when more files have been published.
`copied` counts whole files including compared prefixes. `copy_ns` includes
disk and checksum time. Matching batch hashes identify the selected files.
Verify all 48 files independently on **both** hosts after the last batch.

```sh
python3 -I -B stage.py "$root" --group model --verify
```

## Prepare shared kernels and rank-local tables

If you completed [the four build steps](BUILD.md#build-commands) and
installed the resulting assets above, go straight to **packing the tables**.
For manual asset builds, use the build image and the environment from
`engine_config.py`. Run each script inside a fresh non-root container using the
[offline build restrictions](BUILD.md). Use `runc`, no network, no GPU,
no host mounts, and executable tmpfs at `/work` (16 GiB) and
`/opt/tensorfold` (1 GiB). Add 6 GiB at `/assets` and 512 MiB at `/tmp`.
Pass each reviewed script as the Bash command. Leave stdin for its input
and capture only stdout as a private archive. Check the exit code and
hash the complete output before using it.

1. [Prepare AOT](prepare_aot.sh) consumes the verified engine archive.
   It enumerates both ranks and compiles their combined SM121 kernel set.
2. [Finish assets](finish_assets.sh) consumes an uncompressed tar stream
   with exactly `engine.tar.gz`, `aot.tar.gz`, and the locked model's
   `config.json` and `tokenizer.json`. It generates the token map and
   133,120 RoPE rows. The new manifest covers the complete asset set.
3. Put the verified result on both hosts as
   `$root/assets-<sha256>.tar.gz`. Run `release.py` with kind `assets`
   and verify it as above. The intermediate `aot` archive is insufficient.

**Packing the tables** requires all five official inputs on the leader.
Wait for the leader's download to finish, verify both groups and confirm
room for **both** packed ranks. Keep the source shards on the leader.

```sh
python3 -I -B stage.py "$root" --verify
python3 -I -B pack_tables.py "$root" "$engine_sha" "$engine_bytes" >"$private/tables.json"
```

[The packer wrapper](pack_tables.py) checks the five official inputs, runs
the engine's 200,004 sampled row checks per rank and hashes all four tables.
It validates the unequal layer splits and headers before atomic publication.
Copy the full `tables.json` to the controller and the follower using
the verified SSH routes. Keep it private on both ranks for startup.
On the controller, use only the second array for the transfer.

```bash
jq -e '.tables[1] | select(length == 3)' "$private/tables.json" >"$private/worker.json"
python3 -I -B transfer.py prepare tables-r1 "$leader" "$follower" "$private/tables.py" \
    "${link[@]}" --rank-one "$private/worker.json"
python3 -I -B transfer.py run "$leader" "$follower" "$private/tables.py" \
    --sha256 "$table_worker_sha" --seconds 1900
```

## Check both ranks before serving

Run [check_rank.py](check_rank.py) separately on each host with `rank` set
to 0 or 1. Copy both reports to one private directory and run the pair
check there.

```sh
python3 -I -B check_rank.py "$rank" "$root/tables-r$rank" \
    "$root/runtime/assets-$assets_sha" --context 131072 >"$private/check-$rank.json"
# On the controller
python3 -I -B check_rank.py --pair "$private/check-0.json" "$private/check-1.json"
```

Compare all table
digests with the pack receipt as well as checking agreement on assets.
Do not start a rank with an incomplete or mixed set.

## Measure the Engram reader

When both disks are idle and the packed rows have been verified, run the
[engine's read-only probe](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/engram_probe.zig)
on each rank before loading the model. Use eight available CPUs and low
priority. Its contended section briefly occupies six of those CPUs.

```bash
set -o pipefail
taskset -c "$eight_allowed_cpus" nice -n 5 \
    "$root/runtime/engine-$engine_sha/bin/tf-dsv41" engram-probe \
    "$root/tables-r$rank" "$rank" 2 | python3 -I -B engram_io.py
```

[The parser](engram_io.py) records separate layers' direct-read status and
identifies any skipped reader. For each reader, the six arrays correspond to
1, 32, 128 and 256 rows **per layer**, then 128 and 256 with CPU contention.
Each contains p50, p90 and maximum milliseconds per two-layer batch followed
by the number of cold reads issued. The two smallest cases use 200 trials,
the rest use 60. The probe has a 65,536-row cache per layer. The serving
profile uses 524,288. The raw device-depth loop discards the return value
of `pread`, so its timings are excluded.

## Give the pair a shared bootstrap key

Run [the one-time provisioner](rank_key.py) from the controller only after
the artifacts pass. Both targets need the verified Linux filesystem support
for unnamed temporary files. This key is only for the TensorFold peer
protocol. Operator login and SSH permissions stay unchanged.

```sh
python3 -I -B rank_key.py "$leader" "$follower"
```

The controller sends fresh random bytes over the two SSH pipes.
Each process reads back its private unnamed inode. Only after both acknowledge
does the controller authorize the final links to `runtime/rank-secret`.
Publishing the pair requires two separate filesystem operations. On any
uncertain outcome, stop. Inspect only owner, mode, link count, size and
creation identity on both machines before deciding how to recover. Never
print, copy to the controller, overwrite or retry an existing key.
