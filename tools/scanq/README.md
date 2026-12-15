# scanq

The query tool for capture bundles (`tools/bundle/README.md` says what a bundle holds and how to
measure with scanq). One self-contained program per platform, written in Go with no cgo, so an
agent or a person can download it and run it with nothing else installed.

## Getting it

Each release at https://github.com/bmander/sfm/releases has `scanq-OS-ARCH` for darwin, linux and
windows on amd64 and arm64, plus `SHA256SUMS`. The newest is always at
`https://github.com/bmander/sfm/releases/latest/download/scanq-OS-ARCH` (`.exe` on Windows).

## Building

```sh
cd tools/scanq
go build              # ./scanq for this machine
go test ./...
./build-release.sh v1.2.3 dist   # all six platforms and SHA256SUMS into dist/
```

## Releasing

Push a tag `scanq-vX.Y.Z`. The `scanq` workflow (`.github/workflows/scanq.yml`) tests, builds the
six binaries and publishes them as the latest GitHub release.
