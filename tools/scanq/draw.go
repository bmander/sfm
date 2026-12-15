package main

import (
	"bufio"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strings"

	xdraw "golang.org/x/image/draw"
	"golang.org/x/image/font"
	"golang.org/x/image/font/gofont/goregular"
	"golang.org/x/image/font/opentype"
	"golang.org/x/image/math/fixed"
	"golang.org/x/image/vector"
)

// Image output: a canvas with antialiased lines, ellipses, polygons and outlined text, rulers,
// markers, and where the pictures go.

type RGB [3]uint8

var Palette = []RGB{{255, 64, 64}, {64, 200, 255}, {255, 210, 0}, {80, 255, 120}, {255, 90, 255}, {255, 150, 40}, {180, 140, 255}, {255, 255, 255}}

var (
	white  = RGB{255, 255, 255}
	black  = RGB{0, 0, 0}
	yellow = RGB{255, 230, 120}
)

type Canvas struct {
	Img *image.RGBA
	W   int
	H   int
}

func NewCanvas(w, h int, bg RGB) *Canvas {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for i := 0; i < len(img.Pix); i += 4 {
		img.Pix[i], img.Pix[i+1], img.Pix[i+2], img.Pix[i+3] = bg[0], bg[1], bg[2], 255
	}
	return &Canvas{img, w, h}
}

func CanvasFrom(src image.Image) *Canvas {
	r := src.Bounds()
	img := image.NewRGBA(image.Rect(0, 0, r.Dx(), r.Dy()))
	xdraw.Draw(img, img.Bounds(), src, r.Min, xdraw.Src)
	return &Canvas{img, r.Dx(), r.Dy()}
}

// Resized is the w x h picture of src's rectangle r: nearest-neighbour when `nearest`, else bicubic.
func Resized(src image.Image, r image.Rectangle, w, h int, nearest bool) *Canvas {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	var s xdraw.Interpolator = xdraw.CatmullRom
	if nearest {
		s = xdraw.NearestNeighbor
	}
	s.Scale(img, img.Bounds(), src, r, xdraw.Src, nil)
	return &Canvas{img, w, h}
}

func (c *Canvas) Set(x, y int, col RGB) {
	if x < 0 || y < 0 || x >= c.W || y >= c.H {
		return
	}
	i := c.Img.PixOffset(x, y)
	c.Img.Pix[i], c.Img.Pix[i+1], c.Img.Pix[i+2], c.Img.Pix[i+3] = col[0], col[1], col[2], 255
}

func (c *Canvas) Get(x, y int) RGB {
	i := c.Img.PixOffset(x, y)
	return RGB{c.Img.Pix[i], c.Img.Pix[i+1], c.Img.Pix[i+2]}
}

type pt = [2]float64

// fill paints the polygons (closed, nonzero winding: reversed ones cut holes) with alpha a
// (0..255), rasterising only their bounding box.
func (c *Canvas) fill(col RGB, a uint8, polys [][]pt) {
	x0, y0, x1, y1 := math.Inf(1), math.Inf(1), math.Inf(-1), math.Inf(-1)
	for _, p := range polys {
		for _, q := range p {
			x0, y0 = math.Min(x0, q[0]), math.Min(y0, q[1])
			x1, y1 = math.Max(x1, q[0]), math.Max(y1, q[1])
		}
	}
	r := image.Rect(int(math.Floor(x0)), int(math.Floor(y0)), int(math.Ceil(x1))+1, int(math.Ceil(y1))+1).Intersect(c.Img.Bounds())
	if r.Empty() {
		return
	}
	z := vector.NewRasterizer(r.Dx(), r.Dy())
	z.DrawOp = xdraw.Over
	ox, oy := float32(r.Min.X), float32(r.Min.Y)
	for _, p := range polys {
		if len(p) < 3 {
			continue
		}
		z.MoveTo(float32(p[0][0])-ox, float32(p[0][1])-oy)
		for _, q := range p[1:] {
			z.LineTo(float32(q[0])-ox, float32(q[1])-oy)
		}
		z.ClosePath()
	}
	src := image.NewUniform(color.NRGBA{col[0], col[1], col[2], a})
	z.Draw(c.Img, r, src, image.Point{})
}

func okPt(p pt) bool {
	return !math.IsNaN(p[0]) && !math.IsNaN(p[1]) && math.Abs(p[0]) < 1e6 && math.Abs(p[1]) < 1e6
}

// Line draws a polyline of the given width (pixels, as PIL: 1 is one pixel wide).
func (c *Canvas) Line(p []pt, col RGB, a uint8, width float64) {
	h := math.Max(width, 1) / 2
	var polys [][]pt
	for i := 0; i+1 < len(p); i++ {
		p0, p1 := p[i], p[i+1]
		if !okPt(p0) || !okPt(p1) {
			continue
		}
		dx, dy := p1[0]-p0[0], p1[1]-p0[1]
		L := math.Hypot(dx, dy)
		if L < 1e-9 {
			continue
		}
		// Extend by h at both ends so joints close; the same winding for every segment, so
		// overlaps do not cancel.
		ux, uy := dx/L*h, dy/L*h
		nx, ny := -uy, ux
		a0 := pt{p0[0] - ux, p0[1] - uy}
		a1 := pt{p1[0] + ux, p1[1] + uy}
		polys = append(polys, []pt{{a0[0] + nx, a0[1] + ny}, {a1[0] + nx, a1[1] + ny}, {a1[0] - nx, a1[1] - ny}, {a0[0] - nx, a0[1] - ny}})
	}
	c.fill(col, a, polys)
}

func ellipsePts(cx, cy, rx, ry float64, n int, reverse bool) []pt {
	out := make([]pt, n)
	for i := 0; i < n; i++ {
		t := 2 * math.Pi * float64(i) / float64(n)
		if reverse {
			t = -t
		}
		out[i] = pt{cx + rx*math.Cos(t), cy + ry*math.Sin(t)}
	}
	return out
}

// Disc fills the circle of radius r about (x, y).
func (c *Canvas) Disc(x, y, r float64, col RGB, a uint8) {
	if okPt(pt{x, y}) {
		c.fill(col, a, [][]pt{ellipsePts(x, y, r, r, 24, false)})
	}
}

// Ring draws the circle of radius r about (x, y), width w, inside the radius as PIL does.
func (c *Canvas) Ring(x, y, r, w float64, col RGB, a uint8) {
	if okPt(pt{x, y}) {
		c.fill(col, a, [][]pt{ellipsePts(x, y, r, r, 40, false), ellipsePts(x, y, r-w, r-w, 40, true)})
	}
}

func (c *Canvas) Polygon(p []pt, col RGB, a uint8) {
	for _, q := range p {
		if !okPt(q) {
			return
		}
	}
	c.fill(col, a, [][]pt{p})
}

// ---- text ----

var faces = map[int]font.Face{}

func face(size int) font.Face {
	if f, ok := faces[size]; ok {
		return f
	}
	ft, err := opentype.Parse(goregular.TTF)
	if err != nil {
		panic(err)
	}
	f, err := opentype.NewFace(ft, &opentype.FaceOptions{Size: float64(size), DPI: 72, Hinting: font.HintingFull})
	if err != nil {
		panic(err)
	}
	faces[size] = f
	return f
}

// Text writes s with a dark outline, readable on any background. anchor as PIL's: the first
// letter l, m or r (left, middle, right), the second a, t, m, s, b or d (ascender, top, middle,
// baseline, bottom, descender).
func (c *Canvas) Text(x, y float64, s string, col RGB, size int, anchor string) {
	if !okPt(pt{x, y}) || s == "" {
		return
	}
	f := face(size)
	m := f.Metrics()
	asc, desc := float64(m.Ascent)/64, float64(m.Descent)/64
	w := float64(font.MeasureString(f, s)) / 64
	switch anchor[0] {
	case 'm':
		x -= w / 2
	case 'r':
		x -= w
	}
	base := y
	switch anchor[1] {
	case 'a', 't':
		base = y + asc
	case 'm':
		base = y + (asc-desc)/2
	case 'b', 'd':
		base = y - desc
	}
	d := &font.Drawer{Dst: c.Img, Face: f}
	draw := func(ox, oy float64, cc RGB) {
		d.Src = image.NewUniform(color.RGBA{cc[0], cc[1], cc[2], 255})
		d.Dot = fixed.Point26_6{X: fixed.Int26_6((x + ox) * 64), Y: fixed.Int26_6((base + oy) * 64)}
		d.DrawString(s)
	}
	for oy := -2; oy <= 2; oy++ {
		for ox := -2; ox <= 2; ox++ {
			if ox*ox+oy*oy <= 5 && (ox != 0 || oy != 0) {
				draw(float64(ox), float64(oy), black)
			}
		}
	}
	draw(0, 0, col)
}

// Marker is a ring with a cross-hair gap at xy, and its label.
func (c *Canvas) Marker(x, y float64, label string, col RGB) {
	r := 7.0
	c.Ring(x, y, r, 3, black, 255)
	c.Ring(x, y, r, 1, col, 255)
	c.Line([]pt{{x - r - 4, y}, {x - 2, y}}, col, 255, 1)
	c.Line([]pt{{x + 2, y}, {x + r + 4, y}}, col, 255, 1)
	c.Line([]pt{{x, y - r - 4}, {x, y - 2}}, col, 255, 1)
	c.Line([]pt{{x, y + 2}, {x, y + r + 4}}, col, 255, 1)
	if label != "" {
		c.Text(x+r+3, y-r-3, label, col, 13, "ld")
	}
}

// ---- rulers ----

func niceStep(span float64, target int) float64 {
	raw := span / math.Max(float64(target), 1)
	e := math.Pow(10, math.Floor(math.Log10(raw)))
	for _, m := range []float64{1, 2, 5, 10} {
		if m*e >= raw {
			return m * e
		}
	}
	return 10 * e
}

func fmtNum(v, step float64) string {
	dec := int(math.Max(0, -math.Floor(math.Log10(step)+1e-9)))
	s := ff(v, dec)
	if s == "-"+ff(0, dec) {
		s = ff(0, dec)
	}
	return s
}

// Rulers frames c (enlarged by a margin) with ticks and labels: x along the top and bottom, y down
// the sides. toX, toY: a value to a pixel of c, before the margin.
func Rulers(c *Canvas, toX, toY func(float64) float64, xr, yr [2]float64, xName, yName string, grid bool) *Canvas {
	const margin = 34
	W, H := c.W, c.H
	out := NewCanvas(W+2*margin, H+2*margin, RGB{24, 24, 24})
	xdraw.Draw(out.Img, image.Rect(margin, margin, margin+W, margin+H), c.Img, image.Point{}, xdraw.Src)
	tick := RGB{220, 220, 220}
	M := float64(margin)
	for axis := 0; axis < 2; axis++ {
		rng, to, horiz := xr, toX, true
		if axis == 1 {
			rng, to, horiz = yr, toY, false
		}
		lo, hi := math.Min(rng[0], rng[1]), math.Max(rng[0], rng[1])
		n := W
		if !horiz {
			n = H
		}
		step := niceStep(hi-lo, max(4, n/70))
		for v := math.Ceil(lo/step) * step; v <= hi+1e-9; v += step {
			p := to(v)
			label := fmtNum(v, step)
			if horiz && p >= 0 && p <= float64(W) {
				X := M + p
				if grid {
					out.Line([]pt{{X, M}, {X, M + float64(H)}}, white, 40, 1)
				}
				out.Line([]pt{{X, M - 6}, {X, M}}, tick, 255, 1)
				out.Line([]pt{{X, M + float64(H)}, {X, M + float64(H) + 6}}, tick, 255, 1)
				out.Text(X, M-8, label, white, 11, "mb")
				out.Text(X, M+float64(H)+8, label, white, 11, "mt")
			}
			if !horiz && p >= 0 && p <= float64(H) {
				Y := M + p
				if grid {
					out.Line([]pt{{M, Y}, {M + float64(W), Y}}, white, 40, 1)
				}
				out.Line([]pt{{M - 6, Y}, {M, Y}}, tick, 255, 1)
				out.Line([]pt{{M + float64(W), Y}, {M + float64(W) + 6, Y}}, tick, 255, 1)
				out.Text(M-8, Y, label, white, 11, "rm")
				out.Text(M+float64(W)+8, Y, label, white, 11, "lm")
			}
		}
	}
	out.Text(M+float64(W), 2, xName, yellow, 11, "ra")
	out.Text(2, M+float64(H)+M-2, yName, yellow, 11, "ld")
	return out
}

// Ellipse2 draws the k-sigma ellipse of a 2x2 pixel covariance.
func (c *Canvas) Ellipse2(x, y float64, C Mat2, col RGB, k float64) {
	a, b, d := C[0][0], C[0][1], C[1][1]
	tr, det := a+d, a*d-b*b
	disc := math.Sqrt(math.Max(tr*tr/4-det, 0))
	l1, l2 := tr/2+disc, tr/2-disc
	th := 0.5 * math.Atan2(2*b, a-d)
	r1, r2 := k*math.Sqrt(math.Max(l1, 0)), k*math.Sqrt(math.Max(l2, 0))
	p := make([]pt, 49)
	for i := range p {
		t := 2 * math.Pi * float64(i) / 48
		u, v := r1*math.Cos(t), r2*math.Sin(t)
		p[i] = pt{x + u*math.Cos(th) - v*math.Sin(th), y + u*math.Sin(th) + v*math.Cos(th)}
	}
	c.Line(p, col, 255, 1)
}

// Save writes the picture to out: a path (.png, or .jpg/.jpeg), "-" for PNG on stdout, or "" for a
// new temporary file. It returns the path written, or "" for stdout.
func (c *Canvas) Save(out, stem string) (string, error) {
	if out == "-" {
		w := bufio.NewWriter(os.Stdout)
		if err := png.Encode(w, c.Img); err != nil {
			return "", err
		}
		return "", w.Flush()
	}
	var fh *os.File
	var err error
	if out == "" {
		fh, err = os.CreateTemp("", stem+"-*.png")
		if err != nil {
			return "", err
		}
		out = fh.Name()
	} else {
		if err := os.MkdirAll(filepath.Dir(out), 0o755); err != nil {
			return "", err
		}
		if fh, err = os.Create(out); err != nil {
			return "", err
		}
	}
	defer fh.Close()
	w := bufio.NewWriter(fh)
	lo := strings.ToLower(out)
	if strings.HasSuffix(lo, ".jpg") || strings.HasSuffix(lo, ".jpeg") {
		err = jpeg.Encode(w, c.Img, &jpeg.Options{Quality: 92})
	} else {
		err = png.Encode(w, c.Img)
	}
	if err != nil {
		return "", err
	}
	if err := w.Flush(); err != nil {
		return "", err
	}
	return out, nil
}

// Colormap maps 0..1 to blue, cyan, green, yellow, red.
func Colormap(x float64) RGB {
	stops := [][3]float64{{48, 18, 160}, {30, 140, 255}, {40, 220, 120}, {250, 220, 30}, {230, 40, 30}}
	if math.IsNaN(x) {
		x = 0
	}
	x = clamp(x, 0, 1) * float64(len(stops)-1)
	i := min(int(x), len(stops)-2)
	t := x - float64(i)
	var c RGB
	for k := 0; k < 3; k++ {
		c[k] = uint8(stops[i][k]*(1-t) + stops[i+1][k]*t)
	}
	return c
}
