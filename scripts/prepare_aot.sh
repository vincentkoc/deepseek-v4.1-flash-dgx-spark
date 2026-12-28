#!/bin/bash
# Input is the verified engine release. The image and flags must match both ranks.
set -euo pipefail
umask 022
stage() { printf 'build-stage %s\n' "$1" >&2; }
test "$(id -u)" -ne 0
test "$(uname -m)" = aarch64
test "$TF_TP_WORLD" = 2
test "$TF_DSV41_ASSETS" = /assets
test -z "${TF_DSV41_EXPERT_TOPP:-}"
cd /opt/tensorfold
stage release
tar --no-same-owner --strip-components=1 -xzf -
sha256sum --quiet -c SHA256SUMS >&2
export PATH="/opt/tensorfold/bin:$PATH"
export LD_LIBRARY_PATH="/opt/tensorfold/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HOME=/work/home TMPDIR=/work/tmp TRITON_CACHE_DIR=/work/triton
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir "$HOME" "$TMPDIR" "$TRITON_CACHE_DIR" /assets/aot

# triton_fill.py uses CPU stand-ins and an explicit Blackwell target.
export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
export TRITON_PTXAS_BLACKWELL_PATH="$TRITON_PTXAS_PATH"
test -x "$TRITON_PTXAS_PATH"

stage signatures
python3 tools/triton_fill.py sigs --py /opt/tensorfold/ref/src --out /assets/sigs.json >&2
# Parallel enumeration is CPU-only. Join both children even if one rank fails.
stage enumerate
TF_TP_RANK=0 tf-dsv41-assets aot-needs /assets/sigs.json /assets/needs-r0.json >&2 &
first=$!
TF_TP_RANK=1 tf-dsv41-assets aot-needs /assets/sigs.json /assets/needs-r1.json >&2 &
second=$!
status=0
wait "$first" || status=$?
wait "$second" || status=$?
test "$status" = 0

for rank in 0 1; do
    stage "compile-rank-$rank"
    python3 tools/triton_fill.py compile \
        --py /opt/tensorfold/ref/src --needs "/assets/needs-r$rank.json" \
        --options tools/dsv41_triton_options.json --arch 121 \
        --have /assets/aot --out /assets/aot >"/work/compile-r$rank.json"
done
stage verify
cd /assets
test -z "$(find . ! -type d ! -type f -print -quit)"
for file in sigs.json needs-r0.json needs-r1.json aot/aot.json; do test -s "$file"; done
files=(aot sigs.json needs-r0.json needs-r1.json)
if [[ "${TF_DSV41_PF_4K:-0}" == 1 ]]; then
    test "$TF_DSV41_PF_4K_MEMORY_OK" = 1
    test "$TF_DSV41_PF_WS_SHARE" = 1
    test "$TF_DSV41_GM_GU2" = 1
    test "$TF_DSV41_GM_V2" = 1
    test "$TF_DSV41_PREFILL" = replay
    test "$TF_DSV41_PREFILL_PIECES" = 1
    test "$TF_DSV41_PREFILL_DECODE_ROWS" = 512
    printf '%s\n' 'f0fa117672de37ae7c377b107ddf9fa0c3850d575d73b3d6cc8139a99cd71a48' >prefill-4k
    for rank in 0 1; do
        cp "/work/compile-r$rank.json" .
        files+=("compile-r$rank.json")
    done
    files+=(prefill-4k)
fi
find "${files[@]}" -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >AOTSUMS
sha256sum --quiet -c AOTSUMS >&2
# The /assets tmpfs root has mode 1777. Do not preserve special bits in the release.
tar -czf - --mode=a-s,a-t --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 -C / assets
stage complete
