#!/bin/bash
# Run only in an empty, disposable, network-disabled arm64 build container.
set -euo pipefail
umask 022
cd /work
test "$(uname -m)" = aarch64
test "$(id -u)" -ne 0
export HOME=/work/home TMPDIR=/work/tmp GIT_CONFIG_NOSYSTEM=1 GIT_NO_LAZY_FETCH=1
export ZIG_GLOBAL_CACHE_DIR=/work/global-cache ZIG_LOCAL_CACHE_DIR=/work/local-cache
export LC_ALL=C
out=/work/release
mkdir "$HOME" "$TMPDIR" "$out" compiler
mkdir -p "$out/lib" "$out/share/doc/tensorfold"
stage() { printf 'build-stage %s\n' "$1"; }

stage prerequisites
for tool in git make cmake tar xz g++ sha256sum /usr/local/cuda/bin/nvcc; do
    command -v "$tool" || { echo "missing tool $tool"; exit 1; }
done
sha256sum -c SHA256SUMS --quiet
echo '9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8  zig.tar.xz' | sha256sum -c -
tar -xJf zig.tar.xz -C compiler --strip-components=1
test "$(compiler/zig version)" = 0.17.0
stage grammar-source
git init -q --template= xgrammar
cp xgobjects/*.pack xgobjects/*.idx xgrammar/.git/objects/pack/
cp xgobjects/shallow xgrammar/.git/
git -C xgrammar update-ref refs/tags/v0.2.8 520e25b19c6296bd45e763626618551fb898fef9
test "$(git -C xgrammar rev-parse 'v0.2.8^{commit}')" = 97787376faee5ed8466cfad57c99855e4ce2f6aa
git -C xgrammar checkout -q --detach v0.2.8
test "$(git -C xgrammar describe --tags --exact-match)" = v0.2.8
test "$(git -C xgrammar rev-parse HEAD:3rdparty/dlpack)" = bbd2f4d32427e548797929af08cfe2a9cbb3cf12
cp -R dlpack/. xgrammar/3rdparty/dlpack/
stage codecs
echo "ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022  jpeg.tar.gz" | sha256sum -c -
tar -xzf jpeg.tar.gz
cmake -S "libjpeg-turbo-3.1.4.1" -B jpeg-build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/work/jpeg-turbo -DCMAKE_INSTALL_LIBDIR=lib -DENABLE_STATIC=OFF
cmake --build jpeg-build -j4 --target install

echo "e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564  webp.tar.gz" | sha256sum -c -
tar -xzf webp.tar.gz
cmake -S "libwebp-1.6.0" -B webp-build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DCMAKE_INSTALL_PREFIX=/work/webp -DCMAKE_INSTALL_LIBDIR=lib -DWEBP_BUILD_ANIM_UTILS=OFF \
  -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF \
  -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF
cmake --build webp-build -j4 --target install
cp -L jpeg-turbo/lib/libturbojpeg.so.0 webp/lib/libwebpdecoder.so.3 "$out/lib/"
cp libjpeg-turbo-3.1.4.1/LICENSE.md "$out/share/doc/jpeg-LICENSE.md"
cp libwebp-1.6.0/COPYING "$out/share/doc/webp-COPYING"
cd /work/tf
nvcc=/usr/local/cuda/bin/nvcc
build() { /work/compiler/zig build "$@" -Doptimize=ReleaseFast -j4; }
stage mailbox
"$nvcc" -fatbin -O3 -std=c++17 -gencode=arch=compute_121,code=sm_121 \
    -o "$out/share/tp_mailbox.fatbin" zig/src/fabric/tp/mailbox.cu
stage engine
build dsv41-serve -Dnvcc="$nvcc" -Ddsv41-nvcc="$nvcc" \
    -Dtp-fatbin="$out/share/tp_mailbox.fatbin" -Dsm=121 --prefix "$out"
stage assets
# Build the server from the pinned tree. Only the CPU planner reuses layer calls.
sha256sum "$out/bin/tensorfold-dsv41" "$out/bin/tf-dsv41" > /work/server.sums
sha256sum -c --quiet - <<'BEFORE'
f81afff4b61388967282800711467164a092aed3dad9c34fa58bfd651a4ced52  zig/src/families/deepseek_v41/aot_needs.zig
4c4ca24d83a7fdfae8f8c2bfa5995a364546093438491d48c171649b92b2c8d6  zig/src/families/deepseek_v41/aot_sweep.zig
BEFORE
git apply --whitespace=error-all /work/planner.patch
sha256sum -c --quiet - <<'AFTER'
185e6f8ff369f52b29712b7471341fd6fc193e8f32e297a0cd78ecb72c31edbc  zig/src/families/deepseek_v41/aot_needs.zig
628b791aab4b7de05e45d93b808a14912e415b464d7f34bf35a6aba51a209141  zig/src/families/deepseek_v41/aot_sweep.zig
AFTER
build dsv41-assets dsv41-engram-pack --prefix "$out"
sha256sum -c --quiet /work/server.sums
for tool in tensorfold-dsv41 tf-dsv41 tf-dsv41-token-map tf-dsv41-assets tf-dsv41-engram-pack; do
    test -x "$out/bin/$tool"
done
stage grammar
build grammar -Dxgrammar=/work/xgrammar --prefix /work/grammar
cp -L /work/grammar/native/lib/libtfgrammar.so "$out/lib/"
for f in LICENSE NOTICE THIRD_PARTY_NOTICES.md LICENSES; do
    if test -e "$f"; then cp -R "$f" "$out/share/doc/tensorfold/"; fi
done
if test -d /work/grammar/native/LICENSES; then
    cp -R /work/grammar/native/LICENSES "$out/share/doc/grammar"
fi
cd /work
mv ref tools "$out/"
cp runtime.lock.json "$out/"
stage verify
cd "$out"
test -z "$(find . ! -type d ! -type f -print -quit)"
find bin lib share ref tools runtime.lock.json -type f -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS
sha256sum -c --quiet SHA256SUMS
stage complete
