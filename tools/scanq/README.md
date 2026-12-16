# scanq

The query tool for capture bundles (`tools/bundle/README.md` says what a bundle holds and how to
measure with scanq). One self-contained program per platform, so an agent or a person can download
it and run it with nothing else installed. It is written in Go; to read a bundle's video it links
OpenH264 (Cisco's H.264 decoder, BSD 2-clause) through cgo.

## Getting it

Each release at https://github.com/bmander/sfm/releases has `scanq-OS-ARCH` for darwin, linux and
windows on amd64 and arm64, plus `SHA256SUMS`. The newest is always at
`https://github.com/bmander/sfm/releases/latest/download/scanq-OS-ARCH` (`.exe` on Windows).

## Building

```sh
cd tools/scanq
./build.sh ./scanq          # fetches and builds OpenH264 (third_party/), then scanq for this machine
go test ./...
```

`CGO_ENABLED=0 go build` makes a scanq without the decoder: everything works except reading
frames from a video. `SCANQ_TEST_VIDEO=video.mp4 SCANQ_TEST_FRAMES=dir go test -run VideoFrames`
checks a video's frames against the JPEGs they were made from.

## Releasing

Push a tag `scanq-vX.Y.Z`. The `scanq` workflow (`.github/workflows/scanq.yml`) builds and tests
scanq on each platform's own GitHub runner (cgo needs each platform's C toolchain) and publishes the
six binaries and `SHA256SUMS` as the latest GitHub release.
