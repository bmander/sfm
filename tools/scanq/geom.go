package main

import "math"

// Geometry: projection, triangulation with uncertainty, rays, patch matching.

// Project gives the pixel and depth of world point X.
func Project(K Mat3, R Mat3, t Vec3, X Vec3) ([2]float64, float64) {
	p := R.MulV(X).Add(t)
	z := p[2]
	return [2]float64{K[0][0]*p[0]/z + K[0][2], K[1][1]*p[1]/z + K[1][2]}, z
}

type M23 [2][3]float64
type M26 [2][6]float64

// ProjectJac is the pixel of X and its Jacobians with respect to X (2x3) and to the pose (2x6:
// rotation in camera axes, centre in world) for R <- Exp(phi) R; and the depth.
func ProjectJac(K Mat3, R Mat3, t Vec3, X Vec3) ([2]float64, M23, M26, float64) {
	p := R.MulV(X).Add(t)
	iz := 1 / p[2]
	uv := [2]float64{K[0][0]*p[0]*iz + K[0][2], K[1][1]*p[1]*iz + K[1][2]}
	Jp := M23{{K[0][0] * iz, 0, -K[0][0] * p[0] * iz * iz}, {0, K[1][1] * iz, -K[1][1] * p[1] * iz * iz}}
	JX := mul23(Jp, R)
	A := mul23(Jp, Skew(p).Scale(-1))
	B := mul23(Jp, R.Scale(-1))
	var Jpose M26
	for i := 0; i < 2; i++ {
		for j := 0; j < 3; j++ {
			Jpose[i][j], Jpose[i][j+3] = A[i][j], B[i][j]
		}
	}
	return uv, JX, Jpose, p[2]
}

func mul23(a M23, m Mat3) M23 {
	var r M23
	for i := 0; i < 2; i++ {
		for j := 0; j < 3; j++ {
			for k := 0; k < 3; k++ {
				r[i][j] += a[i][k] * m[k][j]
			}
		}
	}
	return r
}

// Ray is the camera centre and the unit world direction through pixel uv.
func Ray(K Mat3, R Mat3, t Vec3, uv [2]float64) (Vec3, Vec3) {
	Rt := R.T()
	d := Rt.MulV(Vec3{(uv[0] - K[0][2]) / K[0][0], (uv[1] - K[1][2]) / K[1][1], 1})
	return Rt.MulV(t).Scale(-1), d.Unit()
}

type Obs struct {
	K, R    Mat3
	T       Vec3
	UV      [2]float64
	PoseCov [36]float64
	Refined bool
}

// jtSj adds JX^T S^-1 JX to H, and with g non-nil adds JX^T S^-1 r to g.
func addNormal(H *Mat3, g *Vec3, JX M23, Sinv Mat2, r [2]float64) {
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			s := 0.0
			for a := 0; a < 2; a++ {
				for c := 0; c < 2; c++ {
					s += JX[a][i] * Sinv[a][c] * JX[c][j]
				}
			}
			H[i][j] += s
		}
		if g != nil {
			s := 0.0
			for a := 0; a < 2; a++ {
				for c := 0; c < 2; c++ {
					s += JX[a][i] * Sinv[a][c] * r[c]
				}
			}
			g[i] += s
		}
	}
}

// poseNoise is Jpose C Jpose^T.
func poseNoise(J M26, C [36]float64) Mat2 {
	var S Mat2
	for a := 0; a < 2; a++ {
		for b := 0; b < 2; b++ {
			s := 0.0
			for i := 0; i < 6; i++ {
				for j := 0; j < 6; j++ {
					s += J[a][i] * C[i*6+j] * J[b][j]
				}
			}
			S[a][b] = s
		}
	}
	return S
}

// Triangulate gives the point seen at obs (each pick with its own pixel sigma), its covariance
// (which includes the poses' uncertainty), and the per-pick residuals (px) and depths.
func Triangulate(obs []Obs, sig []float64) (Vec3, Mat3, [][2]float64, []float64, error) {
	// Start: the point closest to all rays.
	var A Mat3
	var b Vec3
	for _, o := range obs {
		c, d := Ray(o.K, o.R, o.T, o.UV)
		P := Eye3().Add(Outer(d, d).Scale(-1))
		A = A.Add(P)
		b = b.Add(P.MulV(c))
	}
	Ai, ok := A.Inv()
	if !ok {
		return Vec3{}, Mat3{}, nil, nil, bundleErr("the rays are parallel: pick the point in frames seen from different places")
	}
	X := Ai.MulV(b)
	gn := func(w func(i int) float64, iters int, tol float64) error {
		for it := 0; it < iters; it++ {
			var H Mat3
			var g Vec3
			for i, o := range obs {
				uv, JX, _, _ := ProjectJac(o.K, o.R, o.T, X)
				s := w(i)
				addNormal(&H, &g, JX, Mat2{{s, 0}, {0, s}}, [2]float64{uv[0] - o.UV[0], uv[1] - o.UV[1]})
			}
			Hi, ok := H.Inv()
			if !ok {
				return bundleErr("triangulation failed (degenerate geometry)")
			}
			dx := Hi.MulV(g).Scale(-1)
			X = X.Add(dx)
			if dx.Norm() < tol {
				break
			}
		}
		return nil
	}
	// As the Python version: Gauss-Newton at unit sigma, then weighted by each pick's sigma.
	if err := gn(func(int) float64 { return 1 }, 10, 1e-9); err != nil {
		return Vec3{}, Mat3{}, nil, nil, err
	}
	if err := gn(func(i int) float64 { return 1 / (sig[i] * sig[i]) }, 5, 0); err != nil {
		return Vec3{}, Mat3{}, nil, nil, err
	}
	var H Mat3
	res := make([][2]float64, len(obs))
	depth := make([]float64, len(obs))
	for i, o := range obs {
		uv, JX, Jp, z := ProjectJac(o.K, o.R, o.T, X)
		S := poseNoise(Jp, o.PoseCov)
		S[0][0] += sig[i] * sig[i]
		S[1][1] += sig[i] * sig[i]
		Si, ok := S.Inv()
		if !ok {
			return Vec3{}, Mat3{}, nil, nil, bundleErr("triangulation failed (singular pick noise)")
		}
		addNormal(&H, nil, JX, Si, [2]float64{})
		res[i] = [2]float64{uv[0] - o.UV[0], uv[1] - o.UV[1]}
		depth[i] = z
	}
	cov, ok := H.Inv()
	if !ok {
		return Vec3{}, Mat3{}, nil, nil, bundleErr("triangulation failed (the point is not fixed by these picks)")
	}
	return X, cov, res, depth, nil
}

// MaxRayAngle is the widest angle, degrees, between the directions from the centres to X.
func MaxRayAngle(centers []Vec3, X Vec3) float64 {
	best := 0.0
	for i := range centers {
		for j := i + 1; j < len(centers); j++ {
			a, b := X.Sub(centers[i]).Unit(), X.Sub(centers[j]).Unit()
			best = math.Max(best, deg(math.Acos(clamp(a.Dot(b), -1, 1))))
		}
	}
	return best
}

// Ellipsoid gives the principal 1-sigma semi-axes, longest first, and their directions (columns).
func Ellipsoid(C Mat3) (Vec3, Mat3) {
	w, V := Eigh3(C)
	for i := range w {
		w[i] = math.Sqrt(math.Max(w[i], 0))
	}
	return w, V
}

// MatchPatch finds where the patch of ref around `at` best matches img near `guess` (normalised
// cross correlation, subpixel). ok is false when off the image.
func MatchPatch(ref *GrayF, at [2]float64, img *GrayF, guess [2]float64, half, search int) ([2]float64, float64, bool) {
	ax, ay := int(math.Round(at[0])), int(math.Round(at[1]))
	if !(half <= ax && ax < ref.W-half-1 && half <= ay && ay < ref.H-half-1) {
		return [2]float64{}, 0, false
	}
	n := 2*half + 1
	T := samplePatch(ref, at[0], at[1], half)
	tm, ts := meanStd(T)
	for i := range T {
		T[i] = (T[i] - tm) / (ts + 1e-9)
	}
	gx, gy := int(math.Round(guess[0])), int(math.Round(guess[1]))
	x0, y0 := gx-search-half, gy-search-half
	x1, y1 := gx+search+half+1, gy+search+half+1
	if x0 < 0 || y0 < 0 || x1 > img.W || y1 > img.H {
		return [2]float64{}, 0, false
	}
	m := 2*search + 1
	S := make([]float64, m*m)
	P := make([]float64, n*n)
	for j := 0; j < m; j++ {
		for i := 0; i < m; i++ {
			for y := 0; y < n; y++ {
				for x := 0; x < n; x++ {
					P[y*n+x] = img.At(x0+i+x, y0+j+y)
				}
			}
			pm, ps := meanStd(P)
			s := 0.0
			for k := range P {
				s += (P[k] - pm) / (ps + 1e-9) * T[k]
			}
			S[j*m+i] = s / float64(n*n)
		}
	}
	bi, bj := 0, 0
	for k, v := range S {
		if v > S[bj*m+bi] {
			bi, bj = k%m, k/m
		}
	}
	best := S[bj*m+bi]
	dx, dy := 0.0, 0.0
	if 0 < bi && bi < m-1 {
		a, b, c := S[bj*m+bi-1], best, S[bj*m+bi+1]
		if a-2*b+c < 0 {
			dx = 0.5 * (a - c) / (a - 2*b + c)
		}
	}
	if 0 < bj && bj < m-1 {
		a, b, c := S[(bj-1)*m+bi], best, S[(bj+1)*m+bi]
		if a-2*b+c < 0 {
			dy = 0.5 * (a - c) / (a - 2*b + c)
		}
	}
	if bi == 0 || bi == m-1 || bj == 0 || bj == m-1 {
		best = math.Min(best, 0) // on the edge of the search: not a peak
	}
	return [2]float64{float64(gx-search+bi) + dx, float64(gy-search+bj) + dy}, best, true
}

func meanStd(v []float64) (float64, float64) {
	m := 0.0
	for _, x := range v {
		m += x
	}
	m /= float64(len(v))
	s := 0.0
	for _, x := range v {
		s += (x - m) * (x - m)
	}
	return m, math.Sqrt(s / float64(len(v)))
}

// samplePatch is the bilinear (2half+1)^2 patch centred on (x, y).
func samplePatch(img *GrayF, x, y float64, half int) []float64 {
	n := 2*half + 1
	out := make([]float64, n*n)
	for j := 0; j < n; j++ {
		yy := y + float64(j-half)
		y0 := int(math.Floor(yy))
		fy := yy - float64(y0)
		for i := 0; i < n; i++ {
			xx := x + float64(i-half)
			x0 := int(math.Floor(xx))
			fx := xx - float64(x0)
			a := img.At(x0, y0)*(1-fx) + img.At(x0+1, y0)*fx
			b := img.At(x0, y0+1)*(1-fx) + img.At(x0+1, y0+1)*fx
			out[j*n+i] = a*(1-fy) + b*fy
		}
	}
	return out
}
