package main

import (
	"image"
	"math"
	"testing"
)

// testdata/frames12.mp4: 12 frames of 96x64, H.264 High profile with B-frames and a sync sample
// every 5 frames (made with Apple's encoder). Frame i is grey level 20+16i with a white 16x16
// square at x = 4+6i, y = 24.
func TestFixtureVideo(t *testing.T) {
	v, err := OpenMp4Video("testdata/frames12.mp4")
	if err != nil {
		t.Fatal(err)
	}
	if v.Width != 96 || v.Height != 64 || len(v.Order) != 12 {
		t.Fatalf("%dx%d, %d frames", v.Width, v.Height, len(v.Order))
	}
	reordered, syncs := false, 0
	for s, smp := range v.Samples {
		if v.Order[s] != s {
			reordered = true
		}
		if smp.Sync {
			syncs++
		}
	}
	if !reordered || syncs < 2 {
		t.Logf("note: fixture reordered %v, %d sync samples", reordered, syncs)
	}
	if !videoSupport {
		t.Skip("built without the decoder")
	}
	for _, i := range []int{0, 1, 2, 4, 5, 6, 9, 10, 11, 3, 7, 8} {
		img, err := DecodeVideoFrame("testdata/frames12.mp4", v, i)
		if err != nil {
			t.Fatalf("frame %d: %v", i, err)
		}
		bg := grey(img, 80, 8)
		want := 20 + 16*float64(i)
		if math.Abs(bg-want) > 6 {
			t.Errorf("frame %d: background %.1f, want %.0f", i, bg, want)
		}
		if sq := grey(img, 12+6*i, 32); sq < 230 {
			t.Errorf("frame %d: the square is %.1f, not white", i, sq)
		}
	}
}

func grey(img image.Image, x, y int) float64 {
	r, g, b, _ := img.At(x, y).RGBA()
	return (float64(r>>8) + float64(g>>8) + float64(b>>8)) / 3
}
