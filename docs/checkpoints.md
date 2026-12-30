# Compare checkpoints before a download

The [launcher](../README.md) uses Mia’s 1214 pack. Run this optional
check on a workstation to see what changes in other packs. It reads
public metadata, the tensor index and a single shard header over HTTPS.
It leaves the deployment and weight lock alone. Add `--routers` to
check the router weight, text bias and vision bias shapes on every
backbone layer. That reads up to 40 more headers per model.
With `--headers`, the checker reads every indexed header once. It also
checks all router shapes. The seven 1214 packs below took about 200 MiB
in indexes, configs and headers.

Use `--lineage reap` to [check the retained experts](#check-the-retained-experts)
against Mia. It reads about 357 MiB over HTTPS and keeps the samples in memory.

```sh
python3 -I -B scripts/inspect_pack.py mia jay plus beast sfx reap native
python3 -I -B scripts/inspect_pack.py legacy256 legacy272
python3 -I -B scripts/inspect_pack.py --routers reap
python3 -I -B scripts/inspect_pack.py --headers mia jay plus beast sfx reap native
python3 -I -B scripts/inspect_pack.py --lineage reap
```

## What the files contain

We checked each pinned revision below. GiB counts indexed weight shards
present in that repository. **Match** counts bytes whose published SHA-256
and size agree with the [recipe lock](../scripts/weights.lock.json).
Verify your local copies before counting them toward the transfer budget.

| Pack | Backbone / draft | Experts per layer | GiB | Match GiB |
| --- | --- | ---: | ---: | ---: |
| [`mia`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/deadcf390b3057d7d4b359ba26dc42fb9a071635) | mul1 / mul1 | 384 | 198.24 | 198.24 |
| [`jay`](https://huggingface.co/jayleaton/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw/tree/41c972505348cffc34892f03d19af5aa9225d496) | mul1 / mul1 | 384 | 154.54 | 0.00 |
| [`plus`](https://huggingface.co/Plus-Ten/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw/tree/3953ff76ef9b44de9ec3006c05ede2810848dfc4) | mul1 / mul1 | 384 | 189.19 | 0.00 |
| [`beast`](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama/tree/3f033ea0bcae86349da7a6f783637d8817987d77) | mul1 / mul1 | 384 | 199.06 | 0.00 |
| [`sfx`](https://huggingface.co/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3/tree/72eafca558ce82ae241ee81e9937a64e843ce26c) | mcg / native | 384 | 382.87 | 189.13 |
| [`reap`](https://huggingface.co/kryat/DeepSeek-V4.1-Flash-1214-REAP-256E-EXL3-2.9bpw/tree/3c36b03fb951ac360c862c2aeeb808341bc3e94e) | mul1 / mul1 | 256 | 136.81 | 0.00 |
| [`native`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) | native / native | 384 | 475.25 | 189.13 |
| [`legacy256`](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-REAP-256E/tree/76ced425f1b8200e0aae6f9a926d23396275e210) | native / native | 256 | 196.42 | 0.00 |
| [`legacy272`](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-REAP-272E/tree/f792019bcb369768220f01088f0f7af230786982) | native / native | 272 | 207.64 | 0.00 |

`mia`, `jay`, `plus`, `beast` and `reap` require the two raw 1214 Engram
shards separately, even though their indexes report no missing files.

All nine indexes cover 40 backbone layers, three 128-expert draft layers
and 259 vision keys. The [check](../scripts/inspect_pack.py) verifies
all three projections per routed expert and compares a sample header
against the index. On `reap`, all 40 router matrices had shape
`[256, 5120]` and both sets of biases had shape `[256]` per layer.

### Check the retained experts

All **10,240 retained router rows** matched unique rows in Mia, including
the text and vision biases. The `--lineage` check follows two of these
matches through all three expert projections. In layer 5, slot 127 maps to
Mia slot 186. In layer 34, slot 255 maps to Mia slot 382. All 24 sampled
tensors matched.

On the pinned releases, `--lineage reap` made **288 shard range requests**,
down from 448 (−35.7%). We fetched the samples once and replayed those
bytes through the previous reader. Both covered exactly 348,526,423 shard
bytes. The counts exclude redirects, model listings, indexes and configs.

| Shard data | Previous reads | Current reads |
| --- | ---: | ---: |
| Header lengths and headers | 160 | 160 |
| Router weights and both biases | 240 | 120 |
| Two experts from each pack | 48 | 8 |

The reader combines adjacent tensors up to 16 MiB, then splits them at
the original offsets. In REAP layer 5, the text bias sits next to the router
weights. The vision bias needs a separate read. The same code reads the
routers when [rebuilding the pack](#make-a-reap-copy-from-mia).

To compare the full selection, check `mapping_sha256`. We hashed the original
Mia slot IDs in layer order, then in REAP slot order within each layer. Each
ID uses two little-endian bytes. For the pinned releases, expect
`c0d811a9452ec75d0b9fde3e168502add5ae87e3e7bb8b396a88175d77eb782b`.

We also [verified every retained weight](#make-a-reap-copy-from-mia) on a
Spark. Measure answer quality and inference speed separately.

### Where pruning saves space

To keep both checkpoints, budget **335.21 GiB per Spark** before
Engram, engines and build caches. Each checkpoint has 41 shards and
seven support files. Their sizes total 198.33 GiB for Mia and 136.88 GiB
for REAP on each Spark.

The 256-expert pack saves **61.38 GiB** in routed backbone tensors
alone. It keeps the draft model at 128 experts. The table counts tensor
payloads, including scales, from all 306 headers. Values are in GiB.
The table excludes headers, Engram embeddings and the extra Plus-Ten
projection copy.

| Pack | Routed experts | Draft | Other tensors | Uniform gate/up | Uniform down |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mia | 184.15 | 6.75 | 7.33 | 40/40 | 32/40 |
| Jay | 140.68 | 6.75 | 7.10 | 0/40 | 0/40 |
| Plus-Ten | 176.41 | 6.75 | 6.02 | 5/40 | 2/40 |
| BeastLlama | 186.68 | 3.58 | 8.78 | 23/40 | 22/40 |
| sfxnz | 176.56 | 7.39 | 10.07 | 0/40 | 0/40 |
| REAP | 122.77 | 6.75 | 7.28 | 40/40 | 32/40 |
| Original | 268.95 | 7.39 | 10.07 | — | — |

In the original and sfxnz packs, `payload_bytes.engram` counts **188.83 GiB**
of lookup weights and scales across shards 47 and 48. Those shards also
hold 300.45 MiB of projections and scales, included under **Other tensors**.
The remaining packs store the lookup tables externally. A zero in
`engram` means the indexed pack excludes those tables.

For a full pass with six experts per layer, how much data is selected?
`--headers` sums the six smallest and six largest expert payloads in
each layer. It adds those bounds across 40 layers and reports them in
`top_six_bytes`.

| Pack | Minimum (GiB) | Maximum (GiB) |
| --- | ---: | ---: |
| Mia | 2.877 | 2.877 |
| Jay | 1.592 | 4.017 |
| Plus-Ten | 2.647 | 3.604 |
| BeastLlama | 2.811 | 3.155 |
| sfxnz | 1.987 | 3.907 |
| REAP | 2.877 | 2.877 |
| Original | 4.202 | 4.202 |

Mia and REAP both select exactly **3,089,574,720 bytes**. Pruning frees
space for other work while leaving the size of the six selected experts
unchanged. Jay has a smaller checkpoint but its six-expert total ranges
from 1.592 to 4.017 GiB. A threshold that uses fewer experts
changes this calculation. The bounds count stored tensors once and
exclude shared experts, attention, batching and speculative reuse. Measure
device traffic and tokens per second separately.

Why check widths? [ArcFlash’s fixed-width kernels](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/a8d74737df4cdeff7cd7095ec65791cba918db50/zig/patches-upstream/0262-dsv41-gm-fixed.patch#L89-L101)
can skip a per-expert width choice during prefill. The last two columns
count layers where every routed expert uses the same supported tile
width. Gate and up must agree at 40 or 48 words. Down needs 48.
`--headers` reports those counts under `uniform_layers` for EXL3.

A matching shape alone cannot predict speed. The [dispatch check](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/a8d74737df4cdeff7cd7095ec65791cba918db50/zig/patches-upstream/0262-dsv41-gm-fixed.patch#L185-L193)
also requires 384 experts, so changing the model configuration to 256
leaves REAP on the general kernels.

### Planned weight storage per Spark

We ran the [ArcFlash](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/tree/a8d74737df4cdeff7cd7095ec65791cba918db50)
weight planner on the CPU for both ranks.

| Pack | First check | Path | Planned weights per rank |
| --- | --- | --- | ---: |
| Mia | Passed | 384 experts | 99.56 GiB |
| Jay | Passed | 384 experts | 77.38 GiB |
| Plus-Ten | Missing layer 1 Engram projection | [Add six projections](#prepare-a-plus-ten-copy-for-arcflash) | 95.31 GiB |
| BeastLlama | Passed | 384 experts | 99.73 GiB |
| REAP | 384-expert build rejected the config | Rebuild for 256 backbone experts | 68.75 GiB |
| sfxnz | Missing EXL3 version | Use the [vLLM recipe](#which-path-to-try) | — |
| Original | Passed | Weight plan exceeds Spark memory | 143.37 GiB |

The original checkpoint needs more than 128 GiB per rank even with
Engram embeddings on disk. For that pack, try [ds41-fast’s expert
offload](tuning.md#other-engines-on-two-sparks). The sfxnz config
omits `quantization_config.version`, which [this TensorFold reader
requires](https://github.com/ashhart/TensorFold/blob/1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e/zig/src/families/deepseek_v41/checkpoint_metadata.zig#L5-L14).
Use the loader that matches the pack.

We checked index ownership with TensorFold’s [shard reader](https://github.com/ashhart/TensorFold/blob/1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e/zig/src/families/deepseek_v41/pack.zig)
and passed all 40 backbone and three draft layers to
[`plan.build`](https://github.com/ashhart/TensorFold/blob/1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e/zig/src/families/deepseek_v41/plan.zig)
with `world=2`, `top=true`, `dspark=true` and `float_linear=true`.
The build includes [ArcFlash’s name mapping](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/a8d74737df4cdeff7cd7095ec65791cba918db50/zig/patches-upstream/0164-mia-0002-exl3-v2-markov-and-ape.patch)
for the two draft head layouts. The Plus-Ten run used the expected
header for the six added tensors. Both ranks reported zero unclaimed
tensors in each successful plan. `Plan.bytes()` counts the weights.
Budget separately for the KV pool, kernels and workspace. A header
check cannot verify tensor values or GPU execution.

### Make a REAP copy from Mia

Already have both packs? Compare the 41 pairs of weight shards offline.

```sh
python3 -I -B scripts/reap.py --compare "$MIA_DIR" "$REAP_DIR"
```

Point it at the directories containing the shards. It checks both
sets of pinned hashes and compares the projected bytes in memory.
Budget up to about 472 GiB of reads. The check finds large tensors
that appear in the same order in both packs. One Mia read feeds both
the shard hash and the comparison for each of those tensors. The hash
still covers all the discarded weights. The tool skips support files
and writes no weights.

On scaled copies of the tensor layouts from layers 1, 11 and 30, the
comparison requested 21–22% fewer bytes. We used synthetic payloads at
1/16 scale and excluded header and router lookups. Elapsed time in memory
varied across 14 paired trials. We have no full-pack NVMe timing for this change.

If you already have the pinned Mia files, [rebuild kryat’s 256-expert pack](../scripts/reap.py)
in a new directory. Allow **138 GiB of free space**. The script requests
about **122 MiB** of file data from Hugging Face, plus catalog and HTTP
overhead. It reuses local experts, the draft and five support files.

```sh
python3 -I -B scripts/reap.py "$MIA_DIR" "$WORK/reap"
```

Use absolute paths and private directories you own. The input stays
unchanged. The script reads the target headers, index, config and
router rows before writing weights. It matches each row and both
biases to a unique original slot. For each output tensor, it then
copies the corresponding bytes in the order the new header specifies.

In a separate streaming check on a Spark, we read all 41 pairs of pinned
shards (359,757,018,836 bytes). After matching router rows and both biases
in 120 gate tensors, we compared data type, shape and SHA-256 for all
122,880 retained expert tensors and 8,017 other tensors. All matched.
That covers all 131,017 tensors in the target.

We tested the copy step on synthetic data. We have yet to build a full
copy with this script. The script publishes `$WORK/reap/model` only after all 41
shards and seven support files match the pinned hashes. It uses
[kryat’s selection](https://huggingface.co/kryat/DeepSeek-V4.1-Flash-1214-REAP-256E-EXL3-2.9bpw/tree/3c36b03fb951ac360c862c2aeeb808341bc3e94e).
It does not calibrate a new selection. Keep the packed Engram tables
separate and rebuild the engine for 256 experts.

### Build for REAP or test fixed widths

The stock ArcFlash build expects 384 experts. For the 256-expert
REAP pack, change only the backbone count. Keep the 128-expert draft.

An optional second change extends [ArcFlash’s fixed-width prefill](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/a8d74737df4cdeff7cd7095ec65791cba918db50/zig/patches-upstream/0262-dsv41-gm-fixed.patch#L70)
to all 40 backbone layers. The original table stops at 20 and both
width checks require 384 experts. With `--fixed-widths`, the planner
can also select a specialized kernel for a uniform group of 256.
Mixed widths still use the general kernel.

<details>
<summary>Generate a patch and compare the CPU plans</summary>

Use fresh, disposable source trees. Set `ARC` to the absolute path of
[ArcFlash a8d7473](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/tree/a8d74737df4cdeff7cd7095ec65791cba918db50)
and `TF` to [TensorFold 1ce28b9](https://github.com/ashhart/TensorFold/tree/1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e).
Run from this recipe. `WORK` is an empty scratch directory.

```sh
set -eu
export LC_ALL=C
for p in "$ARC"/zig/patches-upstream/*.patch; do
  git -C "$TF" apply --check "$p"
  git -C "$TF" apply "$p"
done
python3 -I -B scripts/arc_widths.py "$TF" --experts 256 > "$WORK/0900-widths.patch"
git -C "$TF" apply --check "$WORK/0900-widths.patch"
```

[The generator](../scripts/arc_widths.py) checks the three input files
and the resulting edits. For the experiment, add `--fixed-widths` to
the Python command. Use `--experts 384 --fixed-widths` for Mia.
For stock Mia, skip the extra patch.

Place the generated patch last in the disposable ArcFlash tree’s
`zig/patches-upstream/` before [building the engine](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/a8d74737df4cdeff7cd7095ec65791cba918db50/zig/Dockerfile#L113-L122).
Rebuild the matching assets. Keep both ranks on the same build.
Preserve upstream notices and record the changes if distributing it.

We compared the CPU planner with `TF_DSV41_GM_FIXED` off and on
for each build. The table counts specialized calls per rank in a
4,096-row FP8 v2 prefill plan. Both ranks agreed.

| Pack | Original width checks | Extended checks |
| --- | ---: | ---: |
| Mia, 384 experts | 38 | 72 |
| Jay, 384 experts | 0 | 0 |
| BeastLlama, 384 experts | 36 | 45 |
| REAP, 256 experts | 0 | 72 |

At 1,024 rows the counts matched the table. At 512 they were all zero.
Skip the width patch on Jay. All 40 layers mix widths, so no calls
changed. Where the flag had an effect, only kernel names changed in
the serialized plans.
The runtime can fall back to general kernels. Measure actual prefill
time and check answers before choosing a build.

</details>

### Build the ARM64 binaries away from the Sparks

Compile the GPU kernels once, then reuse them for the 384- and
256-expert builds. The expert count changes in Zig. Both builds use
the same CUDA source. You can use a Linux ARM64 machine without
a GPU or model weights. [See build times and memory](results.md#compiling-on-a-separate-arm64-builder).

<details>
<summary>Build SM121 kernels, the server, follower and three CPU tools</summary>

Start with the [patched TensorFold tree above](#build-for-reap-or-test-fixed-widths)
before applying the expert count change. Use absolute paths for `TF`
and `WORK`. Run both blocks in Bash from the recipe root.

We used Zig 0.17.0, GCC 12.2 and CUDA 13.5.37. The [NVIDIA archives](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.5.0.json)
were the `linux-sbsa` packages for `cuda_nvcc`, `cuda_crt`,
`cuda_cudart`, `cccl`, `libnvvm` and `cuda_cuobjdump`.

**1. Build the kernels.** Keep this directory private. Start fresh
if you change the source, CUDA toolchain or GPU target.

```bash
set -euo pipefail
gpu="$WORK/sm121"
nvcc=$(command -v nvcc)
mkdir -m 700 "$gpu"
mkdir "$gpu/share"
(
  cd "$TF"
  "$nvcc" -fatbin -O3 -std=c++17 -gencode=arch=compute_121,code=sm_121 \
    -o "$gpu/share/tp_mailbox.fatbin" zig/src/fabric/tp/mailbox.cu
  zig build fatbins fatbins-dsv41 -Dtarget=aarch64-linux-gnu.2.28 -Dcpu=baseline \
    -Dnvcc="$nvcc" -Ddsv41-nvcc="$nvcc" -Dtp-fatbin="$gpu/share/tp_mailbox.fatbin" \
    -Dsm=121 -Doptimize=ReleaseFast -j2 --prefix "$gpu"
)
(
  cd "$gpu"
  images=(fatbin/*.fatbin)
  test "${#images[@]}" -eq 246
  sha256sum "${images[@]}" share/tp_mailbox.fatbin > SHA256SUMS
)
```

Inspect the images with `cuobjdump --list-elf`. Only
`prefill_attention_volta.fatbin` and `qmm_volta.fatbin` should be empty.
Each other image needs SM121 or SM121a code. The mailbox needs SM121.
The checksums catch changes between builds. They don’t verify the GPU target.

**2. Build the programs.** For REAP, set `experts=256` and use the
256-expert patch generated above. To build both, repeat this block
on a fresh copy of the patched 384-expert tree. Keep `WORK` unchanged.

```bash
set -euo pipefail
experts=384
gpu="$WORK/sm121"
out="$WORK/arm64-$experts"
patch="$PWD/scripts/arc_arm64.patch"
(cd "$gpu" && sha256sum -c --quiet SHA256SUMS)
mkdir -m 700 "$out"
mkdir "$out/share" "$out/build-only"
cp "$gpu/share/tp_mailbox.fatbin" "$out/share/"
(
  cd "$TF"
  case "$experts" in
    384) ;;
    256) git apply "$WORK/0900-widths.patch" ;;
    *) exit 2 ;;
  esac
  grep -Fxq "    experts: u32 = $experts," zig/src/families/deepseek_v41/config.zig
  git apply --check "$patch"
  git apply "$patch"
  flags=(-Dtarget=aarch64-linux-gnu.2.28 -Dcpu=baseline -Doptimize=ReleaseFast -j1)
  zig build dsv41-serve "${flags[@]}" -Dsm=121 -Dstrip=true -Dprebuilt-sm121=true \
    -Dfatbins="$gpu/fatbin" -Ddsv41-fatbins="$gpu/fatbin" \
    -Dtp-fatbin="$out/share/tp_mailbox.fatbin" --prefix "$out"
  (cd "$out" && sha256sum bin/tensorfold-dsv41 bin/tf-dsv41 > "$WORK/server-$experts.sums")
  zig build dsv41-assets dsv41-engram-pack "${flags[@]}" --prefix "$out"
  (cd "$out" && sha256sum -c "$WORK/server-$experts.sums")
  test -x "$out/bin/tf-dsv41-loop-check"
  mv "$out/bin/tf-dsv41-loop-check" "$out/build-only/"
  for tool in tensorfold-dsv41 tf-dsv41 tf-dsv41-assets tf-dsv41-token-map tf-dsv41-engram-pack; do
    test -x "$out/bin/$tool"
  done
)
```

Use `-Dprebuilt-sm121=true` only with the kernels you just built and
verified. The [patch](../scripts/arc_arm64.patch) keeps the SM121
compatibility check when loading prebuilt kernels. It builds the
follower first, strips debug info from both programs and the planner,
and targets baseline ARM64 with glibc 2.28 for the three CPU tools.
The extra loop adapter checker targets the build host. Copy only
the five programs in `bin/`. Leave `build-only/` on the builder.

Keep the matching libraries, reference code, tools, dense plan and
notices when packaging. Build the AOT assets for each profile and
check answers on the Sparks before comparing throughput.

</details>

### Check the Engram projections

The tables and their `wkv` projections are separate. Read the
`engram_wkv` result for layers 1 and 14 before changing checkpoints.

- `mia` has a 300 MiB FP16 matrix per layer. Its 41 shard hashes match
  [the earlier Mia revision](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/8aa45ea4118eefed38765e226634c1ea4e34279a)
  used by ArcFlash. Check the tokenizer and config separately.
- `plus` lists no such matrices. Its [model card](https://huggingface.co/Plus-Ten/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw/blob/3953ff76ef9b44de9ec3006c05ede2810848dfc4/README.md)
  points to the original FP8 weights and scales in shards 47 and 48.
  The [ArcFlash Turbo report](https://github.com/enntity/sparkmodelbench/blob/98a1cad0ece8218c6ace644c77577b85cfbce779/leaderboard/runs/deepseek-v41-flash-1214-arcflash-v150-plusten-turbo-4m-p5-tp2/result.json)
  lists Mia’s two FP16 projections. Its metadata omits
  the Plus-Ten revision. The table pins the stock pack we inspected.
- `jay` and `beast` use packed projections with an integer trellis. Check the
  [ArcFlash settings](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/c4135f8086f42e7cf541e05848d87a01aa18484a/scripts/config.sh)
  before enabling `ENGRAM_X8`. That path expects Mia’s float matrices.

### Prepare a Plus-Ten copy for ArcFlash

Skip this step for the default Mia launch. [ArcFlash Turbo](https://github.com/wojo/ArcFlash-DSV41-1214-4M-2x-Spark/blob/a8d74737df4cdeff7cd7095ec65791cba918db50/AGENTS.md#plus-ten-weights)
needs six tensors absent from the pinned Plus-Ten index. For each of
layers 1 and 14, take `k_weight` and `q_weight` in BF16 and `wkv.weight`
in FP16 from Mia. The separate Engram tables still have to be packed.

Run [the copy tool](../scripts/plus.py) on the machine holding both
pinned checkpoints. Allow **191 GiB extra**. Use private directories
(mode 700) and regular files (mode 600) you own, without links. The
output directory must be new and outside both inputs.

```sh
python3 -I -B scripts/plus.py "$MIA_DIR" "$PLUS_DIR" "$WORK/plus-trial"
```

The tool checks the Mia index and both source shards. Two workers copy
Plus-Ten files and hash each copy as it finishes. Once all 51 files pass,
the tool adds one shard, reads it back and updates the copy's index.
Keep the printed SHA-256 values for the new shard and index. Use
`$WORK/plus-trial/model` as ArcFlash's `MODEL_DIR` on success.
The normal launcher keeps using Mia.

<details>
<summary>How much time did the second worker save?</summary>

| Synthetic shards | [One worker](https://github.com/vincentkoc/deepseek-v4.1-flash-dgx-spark/blob/4661eb9ac741f2d379c9804487de021c6f67ae63/scripts/plus.py#L118-L123), ms | Two workers, ms | Median reduction |
| --- | ---: | ---: | ---: |
| 45 × 1 MiB | 26.26 (25.25–31.41) | 16.85 (14.85–24.02) | 35.9% |
| 8 × 8 MiB | 35.69 (33.05–37.27) | 19.51 (18.63–22.05) | 45.3% |

We timed the full `prepare` call, including the projection and index
checks, on Linux ARM64 with two CPUs and Python 3.11.2. Both directories
were on tmpfs. The files used synthetic bytes and the [small projection
fixture](../tests/test_plus.py). The full checkpoint on NVMe may behave
differently.

Each cell shows the median (minimum–maximum) over 16 runs. After warmup
we alternated ABBA and BAAB blocks, starting with one worker. Each run
used a fresh output directory. All output hashes matched, all source
files stayed unchanged and all 64 timed runs passed.

</details>

## Which path to try

- **More room for concurrent requests.** [Jay’s setup](https://github.com/jayleaton/deepseek-v41-tensorfold-spark/blob/5e5598003aba781f2a272eb8b93c9ca9317ae58c/docs/INSTALL.md)
  saves 43.71 GiB of weight files. It uses a different shard layout.
  Its [8K profile](https://github.com/jayleaton/deepseek-v41-tensorfold-spark/blob/5e5598003aba781f2a272eb8b93c9ca9317ae58c/config/prod-zig-flash1214.env.example)
  needs matching kernels. Compare 4K first, then 8K at the same slot count.
- **Fewer experts.** The 1214 `reap` pack drops 128 of 384 routed experts
  per layer. Top-six routing stays in place. Test held-out text, tool calls
  and images before using it. [Cerebras](https://github.com/CerebrasResearch/reap/blob/1970473c51ca3caeb98c10392f15b3a08a672974/src/reap/main.py)
  describes the method. LibertAI provides [vision-aware calibration](https://github.com/Libertai/deepseek-v41-flash-reap/blob/210ccebac92172fb58655c7b95f6a6776f57a641/scripts/reap_calibrate.py),
  [conversion](https://github.com/Libertai/deepseek-v41-flash-reap/blob/210ccebac92172fb58655c7b95f6a6776f57a641/scripts/prune_experts.py) and [checks](https://github.com/Libertai/deepseek-v41-flash-reap/blob/210ccebac92172fb58655c7b95f6a6776f57a641/scripts/verify_prune.py).
  Its two `legacy` packs target the earlier model. Their indexes reference
  external shards 47 and 48. Use [the earlier base](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
  with [the 256E deployment](https://github.com/Reederey87/deepseek-v41-flash-reap-2x-dgx-spark/blob/4ccddc8801757e3f26b162688ddd6bcdd0668bdb/README.md)
  for that comparison. Matching filenames alone cannot establish compatibility.
- **vLLM.** [sfxnz](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark/blob/4e0707f5ac43c33c3e3d530d51fcbc68cda2b3f8/README.md) uses MCG experts and native draft weights.
  Read the [recipe](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark/blob/4e0707f5ac43c33c3e3d530d51fcbc68cda2b3f8/recipe.yaml) and [KV audit](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark/blob/4e0707f5ac43c33c3e3d530d51fcbc68cda2b3f8/docs/KV_CAPACITY_AUDIT.md).
  [Mia’s earlier vLLM path](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-EXL3-2x-DGX-Sparks/blob/6f7d1590ad49a2b8995188e45d7b9db31e677452/README.md) and [0xSero](https://github.com/0xSero/DeepSeek-V4.1-Flash-Two-Sparks/blob/ee688184827e50f296bfdaf4215e04d3a4f942c3/README.md)
  use different packs. Keep those results separate.
- **Original weights.** [ds41-fast on two Sparks](https://github.com/knapcio/ds41-fast/blob/99d4f8d4084ae444ba27bc0db1cffb5ef5d97197/docs/tp2.md)
  keeps hot experts in memory and [streams misses](https://github.com/knapcio/ds41-fast/blob/99d4f8d4084ae444ba27bc0db1cffb5ef5d97197/src/tp2_expert_offload.cpp).
  Both this checkpoint and `sfx` contain the same two raw Engram shards
  as our lock. With those verified locally, the remaining weight files
  total **286.12 GiB** for native or **193.75 GiB** for `sfx`.
  Allow extra space for packing and rank copies. Measure SSD reads per
  token separately from [parked sessions](https://github.com/knapcio/ds41-fast/blob/99d4f8d4084ae444ba27bc0db1cffb5ef5d97197/scripts/nvme_kv_ctl.py).
  For one Spark, see [0xBakeer’s keep sets](https://github.com/0xBakeer/deepseek-v41-flash-spark/blob/45a0caffc8f080f8fd32d22f4e3d4e9122e25e5f/docs/keep-sets.md)
  and [AgentSparko’s 1017 notes](https://github.com/AgentSparko/DSV4.1-Flash-1017-REXL3-Spark-vision-experts-offload/blob/fbea348190f30a10839e20fe8a4abdef45d38ff7/docs/ENGINEERING_NOTES.md).
