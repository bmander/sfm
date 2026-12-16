//go:build !cgo

package main

import (
	"fmt"
	"image"
)

const videoSupport = false

// DecodeVideoFrame: this scanq was built without cgo, so without the H.264 decoder.
func DecodeVideoFrame(path string, v *Mp4Video, i int) (image.Image, error) {
	return nil, fmt.Errorf("this scanq was built without the video decoder; download a release build " +
		"(https://github.com/bmander/sfm/releases/latest) or build with cgo and OpenH264 (tools/scanq/README.md)")
}
