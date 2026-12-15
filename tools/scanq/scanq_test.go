package main

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func near(a, b, tol float64) bool { return math.Abs(a-b) <= tol }

func TestEigh3(t *testing.T) {
	R := ExpSO3(Vec3{0.3, -0.7, 0.2})
	D := Mat3{{9, 0, 0}, {0, 4, 0}, {0, 0, 1}}
	C := R.Mul(D).Mul(R.T())
	w, V := Eigh3(C)
	for i, want := range []float64{9, 4, 1} {
		if !near(w[i], want, 1e-9) {
			t.Fatalf("eigenvalue %d: %g, want %g", i, w[i], want)
		}
		v := Vec3{V[0][i], V[1][i], V[2][i]}
		if d := C.MulV(v).Sub(v.Scale(w[i])).Norm(); d > 1e-9 {
			t.Fatalf("eigenvector %d off by %g", i, d)
		}
	}
}

func TestPercentile(t *testing.T) {
	v := []float64{5, 1, 3, 2, 4}
	if p := Percentile(v, 50); p != 3 {
		t.Fatalf("median %g", p)
	}
	if p := Percentile(v, 2); !near(p, 1.08, 1e-12) { // numpy: 1 + 0.02*4*(2-1)
		t.Fatalf("2nd percentile %g", p)
	}
}

// Triangulating exact projections returns the point.
func TestTriangulate(t *testing.T) {
	K := Mat3{{500, 0, 320}, {0, 500, 240}, {0, 0, 1}}
	X := Vec3{0.3, -0.2, 2.5}
	var obs []Obs
	for i, c := range []Vec3{{0, 0, 0}, {0.5, 0, 0.1}, {-0.3, 0.4, 0}} {
		R := ExpSO3(Vec3{0.05 * float64(i), -0.1 * float64(i), 0})
		tv := R.MulV(c).Scale(-1)
		uv, _ := Project(K, R, tv, X)
		var C [36]float64
		for j := 0; j < 6; j++ {
			C[j*6+j] = 1e-8
		}
		obs = append(obs, Obs{K: K, R: R, T: tv, UV: uv, PoseCov: C})
	}
	got, cov, res, _, err := Triangulate(obs, []float64{1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	if d := got.Sub(X).Norm(); d > 1e-9 {
		t.Fatalf("off by %g m", d)
	}
	for _, r := range res {
		if math.Hypot(r[0], r[1]) > 1e-6 {
			t.Fatalf("residual %v", r)
		}
	}
	if cov[2][2] <= 0 {
		t.Fatalf("covariance %v", cov)
	}
}

func TestReadNpy(t *testing.T) {
	header := "{'descr': '<f8', 'fortran_order': False, 'shape': (2, 3), }"
	for (10+len(header)+1)%64 != 0 {
		header += " "
	}
	header += "\n"
	b := append([]byte("\x93NUMPY\x01\x00"), byte(len(header)), byte(len(header)>>8))
	b = append(b, header...)
	for i := 0; i < 6; i++ {
		b = binary.LittleEndian.AppendUint64(b, math.Float64bits(float64(i)+0.5))
	}
	p := filepath.Join(t.TempDir(), "a.npy")
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	v, shape, err := readNpy(p)
	if err != nil {
		t.Fatal(err)
	}
	if len(shape) != 2 || shape[0] != 2 || shape[1] != 3 || v[5] != 5.5 {
		t.Fatalf("shape %v values %v", shape, v)
	}
}

func TestArgs(t *testing.T) {
	var view *Command
	for _, c := range commands {
		if c.Name == "view" {
			view = c
		}
	}
	a := view.Parse([]string{"--clip", "z=0.6:0.8", "front", "--clip=x=:1.5", "--path", "-o", "-"})
	if a.Pos1("view") != "front" || len(a.List("clip")) != 2 || !a.Flag("path") || a.Str("out") != "-" || a.Str("size") != "900" {
		t.Fatalf("parsed %+v %+v", a.vals, a.pos)
	}
	if c := parseClip(view, "x=:1.5"); c.Axis != 0 || !math.IsInf(c.Lo, -1) || c.Hi != 1.5 {
		t.Fatalf("clip %+v", c)
	}
	if v := view.Parse(nil); v.Pos1("view") != "top" {
		t.Fatalf("default view %q", v.Pos1("view"))
	}
}
