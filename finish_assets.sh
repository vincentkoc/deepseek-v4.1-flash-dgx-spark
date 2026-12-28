#!/bin/bash
# Input tar includes exactly engine.tar.gz, aot.tar.gz, config.json and tokenizer.json.
set -euo pipefail
umask 077
stage() { printf 'build-stage %s\n' "$1" >&2; }
test "$(id -u)" -ne 0
test "$(uname -m)" = aarch64
test "$TF_DSV41_CONTEXT" = 131072
test "$TF_DSV41_ASSETS" = /assets
stage inputs
cd /work
tar --no-same-owner -xf -
tar --no-same-owner --strip-components=1 -C /opt/tensorfold -xzf /work/engine.tar.gz
tar --no-same-owner --strip-components=1 -C /assets -xzf /work/aot.tar.gz
(cd /opt/tensorfold && sha256sum --quiet -c SHA256SUMS) >&2
(cd /assets && sha256sum --quiet -c AOTSUMS) >&2
export HOME=/work/home TMPDIR=/work/tmp PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir "$HOME" "$TMPDIR"
stage token-map
/opt/tensorfold/bin/tf-dsv41-token-map --tokenizer tokenizer.json --config config.json \
    --output /assets/engram-token-map.bin >&2
stage rope
rows=$((TF_DSV41_CONTEXT + 2048))
PYTHONPATH=/opt/tensorfold/ref/src python3 -B /opt/tensorfold/tools/dsv41_rope_tables.py \
    --config config.json --rows "$rows" --out /assets/rope.bin >&2
stage verify
cd /assets
test "$(stat -c %s rope.bin)" -eq "$((16 + 2 * rows * 64 * 4))"
test -s engram-token-map.bin
test -s engram-token-map.bin.json
test -z "$(find . ! -type d ! -type f -print -quit)"
# Build the manifest outside the asset directory to avoid including itself.
find . -type f -printf '%P\0' | LC_ALL=C sort -z | xargs -0 sha256sum >/work/ASSETSUMS
cp /work/ASSETSUMS .
sha256sum --quiet -c ASSETSUMS >&2
tar -czf - --mode=a-s,a-t --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 -C / assets
stage complete
