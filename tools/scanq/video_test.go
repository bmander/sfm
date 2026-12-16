package main

import (
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// TestVideoFrames checks that frame i decoded from a video is the i-th image (not a neighbour):
// SCANQ_TEST_VIDEO=video.mp4 SCANQ_TEST_FRAMES=dir/of/NNNNNN.jpg go test -run VideoFrames. The
// video may be an integer multiple of the images' size.
func TestVideoFrames(t *testing.T) {
	path, dir := os.Getenv("SCANQ_TEST_VIDEO"), os.Getenv("SCANQ_TEST_FRAMES")
	if path == "" || dir == "" {
		t.Skip("SCANQ_TEST_VIDEO and SCANQ_TEST_FRAMES not set")
	}
	if !videoSupport {
		t.Skip("built without the decoder")
	}
	v, err := OpenMp4Video(path)
	if err != nil {
		t.Fatal(err)
	}
	files, _ := filepath.Glob(filepath.Join(dir, "*.jpg"))
	if len(files) != len(v.Order) {
		t.Fatalf("%d images, %d video frames", len(files), len(v.Order))
	}
	n := len(files)
	for _, i := range []int{0, 1, 2, 3, 29, 30, 31, n / 2, n - 2, n - 1} {
		img, err := DecodeVideoFrame(path, v, i)
		if err != nil {
			t.Fatal(err)
		}
		best, bestD, own := -1, math.Inf(1), 0.0
		for j := max(0, i-2); j <= min(n-1, i+2); j++ {
			ref, err := decodeImageFile(files[j])
			if err != nil {
				t.Fatal(err)
			}
			d := meanAbsDiff(img, ref)
			if j == i {
				own = d
			}
			if d < bestD {
				best, bestD = j, d
			}
		}
		if best != i {
			t.Errorf("video frame %d looks like image %d (diff %.2f against %.2f)", i, best, bestD, own)
		}
		fmt.Printf("frame %4d: mean abs difference %.2f grey levels\n", i, own)
	}
}

// meanAbsDiff compares a with b, a being k times b's size (box-averaged down).
func meanAbsDiff(a, b image.Image) float64 {
	k := a.Bounds().Dx() / b.Bounds().Dx()
	W, H := b.Bounds().Dx(), b.Bounds().Dy()
	sum := 0.0
	for y := 0; y < H; y += 2 {
		for x := 0; x < W; x += 2 {
			var s [3]float64
			for dy := 0; dy < k; dy++ {
				for dx := 0; dx < k; dx++ {
					r, g, bb, _ := a.At(x*k+dx, y*k+dy).RGBA()
					s[0], s[1], s[2] = s[0]+float64(r>>8), s[1]+float64(g>>8), s[2]+float64(bb>>8)
				}
			}
			r, g, bb, _ := b.At(x, y).RGBA()
			q := float64(k * k)
			sum += math.Abs(s[0]/q-float64(r>>8)) + math.Abs(s[1]/q-float64(g>>8)) + math.Abs(s[2]/q-float64(bb>>8))
		}
	}
	return sum / float64(3*(W/2)*(H/2))
}
