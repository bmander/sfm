#!/bin/sh
# Builds scanq for every platform into DIR (default dist/): scanq-OS-ARCH[.exe] and SHA256SUMS.
# Usage: tools/scanq/build-release.sh [VERSION] [DIR]
set -eu
cd "$(dirname "$0")"
version=${1:-dev}
out=${2:-dist}
mkdir -p "$out"
for target in darwin/amd64 darwin/arm64 linux/amd64 linux/arm64 windows/amd64 windows/arm64; do
  os=${target%/*}
  arch=${target#*/}
  exe=""
  [ "$os" = windows ] && exe=.exe
  echo "scanq-$os-$arch$exe"
  CGO_ENABLED=0 GOOS=$os GOARCH=$arch go build -trimpath -ldflags "-s -w -X main.version=$version" \
    -o "$out/scanq-$os-$arch$exe" .
done
cd "$out"
if command -v sha256sum >/dev/null; then sha256sum scanq-* > SHA256SUMS; else shasum -a 256 scanq-* > SHA256SUMS; fi
cat SHA256SUMS
