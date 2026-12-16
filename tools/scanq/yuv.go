package main

import "image"

// planarToRGB converts 4:2:0 planar YUV to RGB. matrix: 1 BT.709, otherwise BT.601 (ISO/IEC
// 23091-2 codes; 0 = unknown takes BT.709 at 720 rows and above, as encoders do). full: full-range
// samples rather than 16-235.
func planarToRGB(Y, U, V []byte, ys, cs, w, h int, full bool, matrix int) *image.RGBA {
	bt709 := matrix == 1 || (matrix == 0 || matrix == 2) && h >= 720
	// R = Y + a V, G = Y - b U - c V, B = Y + d U (U, V centred).
	a, b, c, d := 1.402, 0.344136, 0.714136, 1.772
	if bt709 {
		a, b, c, d = 1.5748, 0.187324, 0.468124, 1.8556
	}
	ys0, ysc, csc := 0.0, 1.0, 1.0
	if !full {
		ys0, ysc, csc = 16, 255.0/219, 255.0/224
	}
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for j := 0; j < h; j++ {
		for i := 0; i < w; i++ {
			yy := (float64(Y[j*ys+i]) - ys0) * ysc
			uu := (float64(U[(j/2)*cs+i/2]) - 128) * csc
			vv := (float64(V[(j/2)*cs+i/2]) - 128) * csc
			o := img.PixOffset(i, j)
			img.Pix[o] = clip8(yy + a*vv)
			img.Pix[o+1] = clip8(yy - b*uu - c*vv)
			img.Pix[o+2] = clip8(yy + d*uu)
			img.Pix[o+3] = 255
		}
	}
	return img
}

func clip8(x float64) uint8 {
	if x <= 0 {
		return 0
	}
	if x >= 255 {
		return 255
	}
	return uint8(x + 0.5)
}
