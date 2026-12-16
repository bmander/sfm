#!/bin/sh
# Builds scanq with the H.264 decoder (OpenH264, through cgo) for one platform:
#   tools/scanq/build.sh OUT [VERSION]
# For this machine by default. GOOS/GOARCH and CC choose another target the C compiler can make
# (e.g. on an arm64 Mac: GOARCH=amd64 CC="clang -arch x86_64" OPENH264_ARGS="ARCH=x86_64").
# OPENH264_ARGS goes to make for OpenH264 (tools/scanq/openh264.sh).
set -eu
# Empty settings (the CI matrix passes them for every target) mean "not set": an empty CC would
# also blank make's compiler for OpenH264.
for v in CC CXX GOARCH GOOS; do eval "[ -n \"\${$v:-}\" ] || unset $v"; done
out=$1
version=${2:-dev}
cd "$(dirname "$0")"
# shellcheck disable=SC2086
./openh264.sh ${OPENH264_ARGS:-}
goos=${GOOS:-$(go env GOOS)}
case $goos in
  linux | windows) ext="-extldflags=-static" ;;  # no libstdc++/libgcc to find at run time
  *) ext="" ;;
esac
CGO_ENABLED=1 go build -trimpath -ldflags "-s -w -X main.version=$version $ext" -o "$out" .
echo "built $out"
