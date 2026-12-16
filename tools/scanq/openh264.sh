#!/bin/sh
# Fetches and builds OpenH264 (Cisco, BSD 2-clause), the H.264 decoder scanq links through cgo,
# into tools/scanq/third_party/openh264: include/wels/*.h and lib/libopenh264.a.
# Usage: tools/scanq/openh264.sh [make arguments, e.g. ARCH=x86_64 OS=mingw_nt]
set -eu
VERSION=v2.7.0
COMMIT=1bca62311e447fd9c39fc93de2c4b96cd5ce971c
cd "$(dirname "$0")"
dest=$PWD/third_party/openh264
src=$dest/src
if [ ! -d "$src/.git" ]; then
  rm -rf "$src"
  git clone -q --depth 1 --branch "$VERSION" https://github.com/cisco/openh264.git "$src"
fi
[ "$(git -C "$src" rev-parse HEAD)" = "$COMMIT" ] || { echo "openh264: $src is not $VERSION ($COMMIT)" >&2; exit 1; }
jobs=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
make -C "$src" clean >/dev/null 2>&1 || true
make -C "$src" -j"$jobs" "$@" libopenh264.a
mkdir -p "$dest/include/wels" "$dest/lib"
cp "$src"/codec/api/wels/*.h "$dest/include/wels/"
cp "$src/libopenh264.a" "$dest/lib/"
cp "$src/LICENSE" "$dest/LICENSE"
echo "openh264 $VERSION: $dest/lib/libopenh264.a"
