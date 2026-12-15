package main

import (
	"fmt"
	"image"
	"math"
	"sort"
	"strconv"
	"strings"
)

// ---------------------------------------------------------------- info

func cmdInfo(b *Bundle, a *Args) error {
	m, acc, f := b.Meta, b.Acc, b.Frames()
	c := m.Camera
	pts := b.Points().XYZ
	var lo, hi Vec3
	for ax := 0; ax < 3; ax++ {
		col := make([]float64, len(pts))
		for i, p := range pts {
			col[i] = p[ax]
		}
		lo[ax], hi[ax] = Percentile(col, 2), Percentile(col, 98)
	}
	counts := map[string]int{}
	refined := 0
	cmin, cmax := Vec3{math.Inf(1), math.Inf(1), math.Inf(1)}, Vec3{math.Inf(-1), math.Inf(-1), math.Inf(-1)}
	for k := 0; k < f.N; k++ {
		counts[f.Status[k]]++
		if f.Refined[k] {
			refined++
		}
		if f.Status[k] == "vision" {
			for ax := 0; ax < 3; ax++ {
				if !math.IsNaN(f.Center[k][ax]) {
					cmin[ax] = math.Min(cmin[ax], f.Center[k][ax])
					cmax[ax] = math.Max(cmax[ax], f.Center[k][ax])
				}
			}
		}
	}
	var scalePct any
	if acc.ScaleSigma != nil {
		scalePct = 100 * *acc.ScaleSigma
	}
	planes := []any{}
	for _, P := range b.Planes() {
		planes = append(planes, obj{{"id", P.ID}, {"normal", P.Normal}, {"d", P.D}, {"centroid", P.Centroid}, {"points", P.Points},
			{"rms_mm", P.RmsMm}, {"tilt_deg", P.TiltDeg}, {"area_m2", P.AreaM2}})
	}
	untracked := acc.Untracked
	if untracked == nil {
		untracked = [][2]float64{}
	}
	info := obj{
		{"bundle", b.Dir},
		{"recording", m.Recording},
		{"duration_s", m.Duration},
		{"frames", f.N},
		{"frames_by_status", obj{{"vision", counts["vision"]}, {"inertial", counts["inertial"]}, {"none", counts["none"]}}},
		{"frames_refined", refined},
		{"camera", obj{{"width", c.Width}, {"height", c.Height}, {"fx", c.Fx}, {"fy", c.Fy}, {"cx", c.Cx}, {"cy", c.Cy},
			{"rolling_shutter_readout_s", ptr(c.Readout)}}},
		{"world", m.World},
		{"metric", acc.Metric},
		{"scale_sigma_pct", scalePct},
		{"pixel_sigma_map", ptr(acc.PixelSigma)},
		{"covariance_calibration", ptr(acc.CovarianceCalibration)},
		{"frame_sigma_pos_mm_median", ptr(acc.FrameSigmaPosMm)},
		{"points", len(pts)},
		{"point_sigma_max_mm_median", ptr(acc.PointSigmaMaxMm)},
		{"extent_2_98pct", obj{{"min", roundV(lo[:], 3)}, {"max", roundV(hi[:], 3)}}},
		{"camera_path_extent", obj{{"min", roundV(cmin[:], 3)}, {"max", roundV(cmax[:], 3)}}},
		{"untracked_stretches_s", untracked},
		{"planes", planes},
	}
	if a.Flag("json") {
		return printJSON(info)
	}
	opt := func(p *float64, d int) string {
		if p == nil {
			return "?"
		}
		return ff(*p, d)
	}
	fmt.Printf("bundle %s  (recording %s)\n", b.Dir, m.Recording)
	fmt.Printf("  %.1f s, %d frames %dx%d: %d vision, %d inertial, %d none; %d refined\n", m.Duration, f.N, c.Width, c.Height,
		counts["vision"], counts["inertial"], counts["none"], refined)
	fmt.Printf("  camera fx %.2f fy %.2f cx %.2f cy %.2f, pinhole, rolling shutter %.1f ms\n", c.Fx, c.Fy, c.Cx, c.Cy, 1e3*b.Readout)
	fmt.Printf("  world: %s; metres\n", m.World)
	if acc.ScaleSigma != nil {
		fmt.Printf("  metric: %s, scale sigma %.2f%% (every length shares this error)\n", pyBool(acc.Metric), 100**acc.ScaleSigma)
	} else {
		fmt.Printf("  metric: %s\n", pyBool(acc.Metric))
	}
	fmt.Printf("  map points %d, median worst-axis sigma %s mm (covariances already x%s for the scatter seen on flat areas)\n",
		len(pts), opt(acc.PointSigmaMaxMm, 1), opt(acc.CovarianceCalibration, 2))
	fmt.Printf("  points span (2-98%%): x %.2f..%.2f  y %.2f..%.2f  z %.2f..%.2f m\n", lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
	fmt.Printf("  camera path: x %.2f..%.2f  y %.2f..%.2f  z %.2f..%.2f m\n", cmin[0], cmax[0], cmin[1], cmax[1], cmin[2], cmax[2])
	if len(acc.Untracked) > 0 {
		s := []string{}
		for _, u := range acc.Untracked {
			s = append(s, fmt.Sprintf("%.1f-%.1f s", u[0], u[1]))
		}
		fmt.Printf("  untracked (no pose or IMU-only): %s\n", strings.Join(s, ", "))
	}
	fmt.Printf("  flat areas (%d):\n", len(b.Planes()))
	for _, P := range b.Planes() {
		n := P.Normal
		kind := "sloped"
		switch {
		case n[2] > 0.95:
			kind = "horizontal, faces up"
		case n[2] < -0.95:
			kind = "horizontal, faces down"
		case math.Abs(n[2]) < 0.1:
			kind = "vertical"
		}
		es := ""
		if len(P.Outlines) > 1 {
			es = "es"
		}
		fmt.Printf("    %4s: normal (%s) %s, at (%s), %d points, rms %.1f mm, %d patch%s %.2f m^2\n", P.ID, fv(n[:], 3), kind,
			fv(P.Centroid[:], 3), P.Points, P.RmsMm, len(P.Outlines), es, P.AreaM2)
	}
	return nil
}

func pyBool(v bool) string {
	if v {
		return "True"
	}
	return "False"
}

// ---------------------------------------------------------------- frames

// seenIn lists the frames with a pose whose image holds X: frames, pixels, depths.
func seenIn(b *Bundle, X Vec3, margin float64) ([]int, [][2]float64, []float64) {
	f := b.Frames()
	var ks []int
	var uvs [][2]float64
	var zs []float64
	for k := 0; k < f.N; k++ {
		if f.Status[k] == "none" {
			continue
		}
		uv, z := Project(b.K, f.R[k], f.Tvec[k], X)
		if z > 0.05 && uv[0] >= margin && uv[0] < float64(b.Width)-margin && uv[1] >= margin && uv[1] < float64(b.Height)-margin {
			ks, uvs, zs = append(ks, k), append(uvs, uv), append(zs, z)
		}
	}
	return ks, uvs, zs
}

// spreadPick chooses `count` of frames ks that see X from directions as different as possible,
// preferring refined frames, nearer ones and ones that have it away from the image's edges (uv:
// its pixels there); greedy, starting from the best. It returns indices into ks.
func spreadPick(b *Bundle, X Vec3, ks []int, count int, uv [][2]float64) []int {
	f := b.Frames()
	if len(ks) == 0 {
		return nil
	}
	d := make([]Vec3, len(ks))
	score := make([]float64, len(ks))
	for j, k := range ks {
		v := X.Sub(f.Center[k])
		dist := v.Norm()
		d[j] = v.Scale(1 / dist)
		w := 0.5
		if f.Refined[k] {
			w = 1
		}
		score[j] = w / dist
		if uv != nil {
			edge := math.Min(math.Min(uv[j][0], float64(b.Width)-uv[j][0]), math.Min(uv[j][1], float64(b.Height)-uv[j][1]))
			score[j] *= 0.2 + 0.8*clamp(edge/(0.25*float64(b.Height)), 0, 1)
		}
	}
	chosen := []int{argmax(score)}
	for len(chosen) < min(count, len(ks)) {
		val := make([]float64, len(ks))
		for j := range ks {
			ang := math.Inf(1)
			for _, c := range chosen {
				ang = math.Min(ang, deg(math.Acos(clamp(d[j].Dot(d[c]), -1, 1))))
			}
			val[j] = math.Min(ang, 40) * score[j]
		}
		for _, c := range chosen {
			val[c] = -1
		}
		j := argmax(val)
		if val[j] <= 0 {
			break
		}
		chosen = append(chosen, j)
	}
	return chosen
}

func argmax(v []float64) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

func cmdFrames(b *Bundle, a *Args) error {
	f := b.Frames()
	rows := []any{}
	var lines []string
	if a.Has("sees") {
		X, _ := parseXYZ(a.cmd, a.Str("sees"))
		ks, uv, z := seenIn(b, X, 8)
		order := make([]int, len(ks))
		for i := range order {
			order[i] = i
		}
		if a.Has("best") {
			order = spreadPick(b, X, ks, a.Int("best"), uv)
		}
		for _, j := range order {
			k := ks[j]
			rows = append(rows, obj{{"frame", k}, {"t", round(f.T[k], 3)}, {"status", f.Status[k]}, {"refined", f.Refined[k]},
				{"px", []float64{round(uv[j][0], 1), round(uv[j][1], 1)}}, {"distance_m", round(z[j], 3)}})
			lines = append(lines, fmt.Sprintf("%6d  t %7.2f  %-8s%s  px %7.1f,%6.1f  distance %.2f m", k, f.T[k], f.Status[k],
				refTag(f.Refined[k]), round(uv[j][0], 1), round(uv[j][1], 1), round(z[j], 3)))
		}
		if !a.Flag("json") {
			best := ""
			if a.Has("best") {
				best = " (most different directions first)"
			}
			fmt.Printf("%d frames see (%s)%s; occlusion is not checked: look at the image\n", len(rows), fv(X[:], 3), best)
		}
	} else {
		lo, hi := 0, f.N
		if r := a.Str("range"); r != "" {
			s0, s1, ok := strings.Cut(r, ":")
			var e0, e1 error
			lo, e0 = strconv.Atoi(s0)
			hi, e1 = strconv.Atoi(s1)
			if !ok || e0 != nil || e1 != nil {
				usageFail(a.cmd, fmt.Sprintf("--range: '%s' is not A:B", r))
			}
		}
		every := a.Int("every")
		if every < 1 {
			usageFail(a.cmd, "--every must be at least 1")
		}
		for k := max(lo, 0); k < min(hi, f.N); k += every {
			r := obj{{"frame", k}, {"t", round(f.T[k], 3)}, {"status", f.Status[k]}, {"refined", f.Refined[k]}}
			extra := ""
			if f.Status[k] != "none" {
				look := f.R[k].Row(2)
				r = append(r, kv{"center", roundV(f.Center[k][:], 4)}, kv{"looking", roundV(look[:], 3)})
				extra = fmt.Sprintf("  at (%s) looking (%s)", fv(roundV(f.Center[k][:], 4), 3), fv(roundV(look[:], 3), 2))
				if f.Refined[k] {
					r = append(r, kv{"sigma_pos_mm", round(f.SigmaPos[k], 2)})
					extra += fmt.Sprintf("  sigma %.1f mm", round(f.SigmaPos[k], 2))
				}
			}
			rows = append(rows, r)
			lines = append(lines, fmt.Sprintf("%6d  t %7.2f  %-8s%s%s", k, round(f.T[k], 3), f.Status[k], refTag(f.Refined[k]), extra))
		}
	}
	if a.Flag("json") {
		return printJSON(rows)
	}
	for _, l := range lines {
		fmt.Println(l)
	}
	return nil
}

func refTag(r bool) string {
	if r {
		return " refined"
	}
	return "        "
}

// ---------------------------------------------------------------- image

// visiblePoints lists the map points in frame k's view that are not behind nearer ones: indices,
// pixels and depths.
func visiblePoints(b *Bundle, k int) ([]int, [][2]float64, []float64) {
	R, t, err := b.Pose(k, -1)
	if err != nil {
		return nil, nil, nil
	}
	const cell = 8
	X := b.Points().XYZ
	var idx []int
	var uvs [][2]float64
	var zs []float64
	var cells []int
	near := map[int]float64{}
	for i, x := range X {
		uv, z := Project(b.K, R, t, x)
		if !(z > 0.05 && uv[0] >= 0 && uv[0] < float64(b.Width) && uv[1] >= 0 && uv[1] < float64(b.Height)) {
			continue
		}
		c := int(math.Floor(uv[1]/cell))*10000 + int(math.Floor(uv[0]/cell))
		if n, ok := near[c]; !ok || z < n {
			near[c] = z
		}
		idx, uvs, zs, cells = append(idx, i), append(uvs, uv), append(zs, z), append(cells, c)
	}
	var oi []int
	var ouv [][2]float64
	var oz []float64
	for j := range idx {
		if zs[j] <= 1.25*near[cells[j]] {
			oi, ouv, oz = append(oi, idx[j]), append(ouv, uvs[j]), append(oz, zs[j])
		}
	}
	return oi, ouv, oz
}

func geomspace(a, b float64, n int) []float64 {
	out := make([]float64, n)
	la, lb := math.Log(a), math.Log(b)
	for i := range out {
		out[i] = math.Exp(la + (lb-la)*float64(i)/float64(n-1))
	}
	return out
}

func cmdImage(b *Bundle, a *Args) error {
	k, err := strconv.Atoi(a.Pos1("frame"))
	if err != nil {
		usageFail(a.cmd, fmt.Sprintf("FRAME: '%s' is not a frame number", a.Pos1("frame")))
	}
	if k, err = b.FrameIndex(k); err != nil {
		return err
	}
	src, err := b.Image(k)
	if err != nil {
		return err
	}
	x0, y0, x1, y1 := 0, 0, b.Width, b.Height
	crop := a.Str("crop")
	if crop != "" {
		p := strings.Split(crop, ",")
		if len(p) != 4 {
			usageFail(a.cmd, "--crop wants X0,Y0,X1,Y1")
		}
		v := make([]int, 4)
		for i, s := range p {
			f, err := strconv.ParseFloat(strings.TrimSpace(s), 64)
			if err != nil {
				usageFail(a.cmd, "--crop wants X0,Y0,X1,Y1")
			}
			v[i] = int(math.RoundToEven(f))
		}
		x0, y0, x1, y1 = max(0, v[0]), max(0, v[1]), min(b.Width, v[2]), min(b.Height, v[3])
		if x1-x0 < 4 || y1-y0 < 4 {
			return bundleErr("--crop X0,Y0,X1,Y1 is empty")
		}
	}
	zoom := 1.0
	if a.Has("zoom") {
		zoom = a.Float("zoom")
	} else if crop != "" {
		zoom = math.Min(4, math.Max(1, 640/float64(max(x1-x0, y1-y0))))
	}
	r0 := src.Bounds().Min
	cv := Resized(src, image.Rect(r0.X+x0, r0.Y+y0, r0.X+x1, r0.Y+y1), int(float64(x1-x0)*zoom), int(float64(y1-y0)*zoom), zoom >= 3)
	toImg := func(p [2]float64) (float64, float64) {
		return (p[0]-float64(x0)+0.5)*zoom - 0.5, (p[1]-float64(y0)+0.5)*zoom - 0.5
	}
	var notes []string
	if a.Flag("points") {
		if !b.HasPose(k) {
			notes = append(notes, "no pose: --points skipped")
		} else {
			_, uv, z := visiblePoints(b, k)
			if len(z) > 0 {
				lo, hi := Percentile(z, 3), Percentile(z, 97)
				for j := range uv {
					u, v := uv[j][0], uv[j][1]
					if float64(x0) <= u && u < float64(x1) && float64(y0) <= v && v < float64(y1) {
						X, Y := toImg(uv[j])
						cv.Disc(X, Y, 1.5, Colormap((z[j]-lo)/math.Max(hi-lo, 1e-6)), 230)
					}
				}
				notes = append(notes, fmt.Sprintf("map points coloured by distance: blue %.2f m .. red %.2f m", lo, hi))
			}
		}
	}
	for i, s := range a.List("pick") {
		pk := parsePick(a.cmd, s)
		color := Palette[i%len(Palette)]
		label := fmt.Sprintf("%d:%.0f,%.0f", pk.F, pk.UV[0], pk.UV[1])
		if pk.F == k {
			X, Y := toImg(pk.UV)
			cv.Marker(X, Y, label, color)
			continue
		}
		if !(b.HasPose(pk.F) && b.HasPose(k)) {
			notes = append(notes, fmt.Sprintf("pick %d: no pose, no epipolar line", pk.F))
			continue
		}
		RF, tF, _ := b.Pose(pk.F, pk.UV[1])
		c, d := Ray(b.K, RF, tF, pk.UV)
		R, t, _ := b.Pose(k, -1)
		var line []pt
		for _, D := range geomspace(0.05, 30, 400) {
			p, zc := Project(b.K, R, t, c.Add(d.Scale(D)))
			if zc > 0.02 {
				X, Y := toImg(p)
				line = append(line, pt{X, Y})
			}
		}
		if len(line) >= 2 {
			cv.Line(line, color, 200, 1)
			var last *pt
			for _, D := range []float64{0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.5, 2, 3, 5, 8} {
				p, zz := Project(b.K, R, t, c.Add(d.Scale(D)))
				if zz > 0.02 {
					X, Y := toImg(p)
					if last != nil && math.Hypot(X-last[0], Y-last[1]) < 22 {
						continue
					}
					last = &pt{X, Y}
					cv.Disc(X, Y, 2, color, 255)
					cv.Text(X+4, Y+2, pyg(D)+"m", color, 10, "la")
				}
			}
			e := line[len(line)-1]
			cv.Text(e[0], e[1], "from "+label, color, 11, "la")
		} else {
			notes = append(notes, fmt.Sprintf("pick %d: its ray is behind this camera", pk.F))
		}
	}
	for i, s := range a.List("point") {
		if !b.HasPose(k) {
			break
		}
		X, label := parseXYZ(a.cmd, s)
		name := label
		if name == "" {
			name = fv(X[:], 3)
		}
		R, t, _ := b.Pose(k, -1)
		p, z := Project(b.K, R, t, X)
		if z > 0 {
			ml := label
			if ml == "" {
				ml = "(" + fv(X[:], 3) + ")"
			}
			px, py := toImg(p)
			cv.Marker(px, py, ml, Palette[(i+3)%len(Palette)])
			inside := ""
			if !(0 <= p[0] && p[0] < float64(b.Width) && 0 <= p[1] && p[1] < float64(b.Height)) {
				inside = " (outside the frame)"
			}
			notes = append(notes, fmt.Sprintf("%s -> %.1f,%.1f at %.2f m%s", name, p[0], p[1], z, inside))
		} else {
			notes = append(notes, name+" is behind the camera")
		}
	}
	for i, s := range a.List("mark") {
		uv, label := parseXY(a.cmd, s)
		if label == "" {
			label = fmt.Sprintf("%.0f,%.0f", uv[0], uv[1])
		}
		X, Y := toImg(uv)
		cv.Marker(X, Y, label, Palette[(i+5)%len(Palette)])
	}
	if !a.Flag("no-rulers") {
		to := func(o int) func(float64) float64 {
			return func(v float64) float64 { return (v-float64(o)+0.5)*zoom - 0.5 }
		}
		cv = Rulers(cv, to(x0), to(y0), [2]float64{float64(x0), float64(x1)}, [2]float64{float64(y0), float64(y1)}, "x px", "y px", a.Flag("grid"))
		f := b.Frames()
		cv.Text(34, 2, fmt.Sprintf("frame %d  t %.2f s  %s", k, f.T[k], f.Status[k]), yellow, 12, "la")
	}
	path, err := cv.Save(a.Str("out"), fmt.Sprintf("scanq-frame%d", k))
	if err != nil {
		return bundleErr("%v", err)
	}
	outLine(path, "image")
	if path != "" {
		for _, n := range notes {
			fmt.Println("  " + n)
		}
	}
	return nil
}

// ---------------------------------------------------------------- view

var views = map[string][3]Vec3{ // right, up, into the screen
	"top":    {{1, 0, 0}, {0, 1, 0}, {0, 0, -1}},
	"bottom": {{1, 0, 0}, {0, -1, 0}, {0, 0, 1}},
	"front":  {{1, 0, 0}, {0, 0, 1}, {0, 1, 0}},
	"back":   {{-1, 0, 0}, {0, 0, 1}, {0, -1, 0}},
	"left":   {{0, -1, 0}, {0, 0, 1}, {1, 0, 0}},
	"right":  {{0, 1, 0}, {0, 0, 1}, {-1, 0, 0}},
}

func axisName(v Vec3) string {
	i := 0
	for j := 1; j < 3; j++ {
		if math.Abs(v[j]) > math.Abs(v[i]) {
			i = j
		}
	}
	s := string("xyz"[i])
	if v[i] < 0 {
		return "-" + s
	}
	return s
}

func lookAt(eye, at Vec3) (Mat3, Vec3) {
	fwd := at.Sub(eye).Unit()
	up := Vec3{0, 0, 1}
	if math.Abs(fwd.Dot(up)) > 0.99 {
		up = Vec3{0, 1, 0}
	}
	right := fwd.Cross(up).Unit()
	down := fwd.Cross(right)
	R := Mat3{right, down, fwd}
	return R, R.MulV(eye).Scale(-1)
}

// splat draws points nearest-wins into a dark image.
func splat(W, H int, uv [][2]float64, depth []float64, rgb []RGB, radius int) *Canvas {
	cv := NewCanvas(W, H, RGB{18, 18, 18})
	zb := make([]float64, W*H)
	for i := range zb {
		zb[i] = math.Inf(1)
	}
	type off struct{ dx, dy int }
	var offs []off
	for dx := -radius; dx <= radius; dx++ {
		for dy := -radius; dy <= radius; dy++ {
			if dx*dx+dy*dy <= radius*radius+radius {
				offs = append(offs, off{dx, dy})
			}
		}
	}
	for i, p := range uv {
		if math.IsNaN(p[0]) || math.IsNaN(p[1]) || math.Abs(p[0]) > 1e7 || math.Abs(p[1]) > 1e7 {
			continue
		}
		u, v := int(math.RoundToEven(p[0])), int(math.RoundToEven(p[1]))
		for _, o := range offs {
			x, y := u+o.dx, v+o.dy
			if x < 0 || y < 0 || x >= W || y >= H {
				continue
			}
			if depth[i] < zb[y*W+x] {
				zb[y*W+x] = depth[i]
				cv.Set(x, y, rgb[i])
			}
		}
	}
	return cv
}

func cmdView(b *Bundle, a *Args) error {
	which, view := a.Str("cloud"), a.Pos1("view")
	color := a.Str("color")
	size := a.Int("size")
	Xall, rgbAll, err := b.Cloud(which)
	if err != nil {
		return err
	}
	var clips []Clip
	for _, s := range a.List("clip") {
		clips = append(clips, parseClip(a.cmd, s))
	}
	keep := make([]bool, len(Xall))
	for i, x := range Xall {
		keep[i] = true
		for _, c := range clips {
			if !(x[c.Axis] >= c.Lo && x[c.Axis] <= c.Hi) {
				keep[i] = false
			}
		}
	}
	var X []Vec3
	var rgb [][3]uint8
	var keptIdx []int
	var tri [][3]Vec3
	var tcol [][3]float64
	if which == "surface" {
		for t := 0; t+2 < len(Xall); t += 3 {
			if keep[t] && keep[t+1] && keep[t+2] {
				tri = append(tri, [3]Vec3{Xall[t], Xall[t+1], Xall[t+2]})
				var c [3]float64
				for q := 0; q < 3; q++ {
					c[q] = (float64(rgbAll[t][q]) + float64(rgbAll[t+1][q]) + float64(rgbAll[t+2][q])) / 3
				}
				tcol = append(tcol, c)
				X = append(X, Xall[t], Xall[t+1], Xall[t+2])
			}
		}
	} else {
		for i := range Xall {
			if keep[i] {
				X, rgb, keptIdx = append(X, Xall[i]), append(rgb, rgbAll[i]), append(keptIdx, i)
			}
		}
	}
	if len(X) == 0 {
		return bundleErr("nothing left after --clip")
	}
	var at *Vec3
	if a.Has("at") {
		v, _ := parseXYZ(a.cmd, a.Str("at"))
		at = &v
	}
	W, H := size, size
	var notes []string
	var bg *Canvas
	ortho := false
	var toPx func(P Vec3) ([2]float64, float64)
	var r, u Vec3
	var lo_u, hi_u, lo_v, hi_v, s float64
	if vw, ok := views[view]; ok { // orthographic, fitted
		ortho = true
		var d Vec3
		r, u, d = vw[0], vw[1], vw[2]
		pu, pv := make([]float64, len(X)), make([]float64, len(X))
		for i, x := range X {
			pu[i], pv[i] = x.Dot(r), x.Dot(u)
		}
		lo_u, hi_u = Percentile(pu, 0.5), Percentile(pu, 99.5)
		lo_v, hi_v = Percentile(pv, 0.5), Percentile(pv, 99.5)
		if at != nil {
			half := 1.0
			if a.Has("half") {
				half = a.Float("half")
			}
			cu, cvv := at.Dot(r), at.Dot(u)
			lo_u, hi_u, lo_v, hi_v = cu-half, cu+half, cvv-half, cvv+half
		}
		pad := 0.04 * math.Max(math.Max(hi_u-lo_u, hi_v-lo_v), 1e-3)
		lo_u, hi_u, lo_v, hi_v = lo_u-pad, hi_u+pad, lo_v-pad, hi_v+pad
		s = math.Min(float64(size)/(hi_u-lo_u), float64(size)/(hi_v-lo_v))
		W, H = int(math.Ceil((hi_u-lo_u)*s)), int(math.Ceil((hi_v-lo_v)*s))
		toPx = func(P Vec3) ([2]float64, float64) {
			return [2]float64{(P.Dot(r) - lo_u) * s, (hi_v - P.Dot(u)) * s}, P.Dot(d)
		}
		notes = append(notes, fmt.Sprintf("orthographic from %s: right is %s, up is %s, %.0f px per metre", view, axisName(r), axisName(u), s))
	} else { // perspective
		var R Mat3
		var t Vec3
		var K Mat3
		switch {
		case strings.HasPrefix(view, "frame:"):
			k, err := strconv.Atoi(view[6:])
			if err != nil {
				return bundleErr("unknown view '%s': frame:F wants a frame number", view)
			}
			if k, err = b.FrameIndex(k); err != nil {
				return err
			}
			if R, t, err = b.Pose(k, -1); err != nil {
				return err
			}
			sc := float64(size) / float64(max(b.Width, b.Height))
			W, H = int(math.RoundToEven(float64(b.Width)*sc)), int(math.RoundToEven(float64(b.Height)*sc))
			K = b.K
			for i := 0; i < 2; i++ {
				for j := 0; j < 3; j++ {
					K[i][j] *= sc
				}
			}
			if a.Flag("over") {
				img, err := b.Image(k)
				if err != nil {
					return err
				}
				bg = Resized(img, img.Bounds(), W, H, false)
			}
			notes = append(notes, fmt.Sprintf("perspective from frame %d's camera, scaled x%.2f (frame pixel = image pixel / %.2f)", k, sc, sc))
		case strings.HasPrefix(view, "eye:"):
			p := strings.Split(view[4:], ",")
			var eye Vec3
			if len(p) != 3 {
				return bundleErr("unknown view '%s': eye:X,Y,Z", view)
			}
			for i := range p {
				v, err := strconv.ParseFloat(p[i], 64)
				if err != nil {
					return bundleErr("unknown view '%s': eye:X,Y,Z", view)
				}
				eye[i] = v
			}
			var look Vec3
			if at != nil {
				look = *at
			} else {
				for ax := 0; ax < 3; ax++ {
					col := make([]float64, len(X))
					for i, x := range X {
						col[i] = x[ax]
					}
					look[ax] = Percentile(col, 50)
				}
			}
			R, t = lookAt(eye, look)
			fov := a.Float("fov")
			f := 0.5 * float64(size) / math.Tan(rad(fov)/2)
			K = Mat3{{f, 0, float64(W) / 2}, {0, f, float64(H) / 2}, {0, 0, 1}}
			notes = append(notes, fmt.Sprintf("perspective from (%s) at (%s), %s deg field of view", fv(eye[:], 2), fv(look[:], 2), pyg(fov)))
		default:
			return bundleErr("unknown view '%s': top, bottom, front, back, left, right, frame:F, eye:X,Y,Z", view)
		}
		toPx = func(P Vec3) ([2]float64, float64) { return Project(K, R, t, P) }
	}
	// In front: everything in an orthographic view; ahead of the camera in a perspective one.
	front := func(z float64) bool { return ortho || z > 0.02 }

	var cv *Canvas
	if tri == nil {
		col, err := cloudColors(b, color, which, X, rgb, keptIdx)
		if err != nil {
			return err
		}
		var uv [][2]float64
		var zs []float64
		var cs []RGB
		for i, x := range X {
			p, z := toPx(x)
			if front(z) {
				uv, zs, cs = append(uv, p), append(zs, z), append(cs, col[i])
			}
		}
		if ortho {
			// Nearest wins: depth along the view direction, any sign.
			lo := math.Inf(1)
			for _, z := range zs {
				lo = math.Min(lo, z)
			}
			for i := range zs {
				zs[i] -= lo
			}
		}
		cv = splat(W, H, uv, zs, cs, a.Int("radius"))
		if bg != nil {
			for y := 0; y < H; y++ {
				for x := 0; x < W; x++ {
					p, q := cv.Get(x, y), bg.Get(x, y)
					var o RGB
					if int(p[0])+int(p[1])+int(p[2]) > 3*18 {
						for c := 0; c < 3; c++ {
							o[c] = uint8(0.6*float64(p[c]) + 0.4*float64(q[c]))
						}
					} else {
						for c := 0; c < 3; c++ {
							o[c] = uint8(float64(q[c]) * 0.75)
						}
					}
					cv.Set(x, y, o)
				}
			}
		}
	} else {
		if bg != nil {
			cv = bg
		} else {
			cv = NewCanvas(W, H, RGB{18, 18, 18})
		}
		n := len(tri)
		uv := make([][3][2]float64, n)
		zs := make([][3]float64, n)
		allZ := make([]float64, 0, 3*n)
		zmin, zmax := math.Inf(1), math.Inf(-1)
		for i, T := range tri {
			for c := 0; c < 3; c++ {
				uv[i][c], zs[i][c] = toPx(T[c])
				allZ = append(allZ, T[c][2])
				zmin, zmax = math.Min(zmin, T[c][2]), math.Max(zmax, T[c][2])
			}
		}
		p2 := Percentile(allZ, 2)
		light := Vec3{0.3, -0.5, 0.8}.Unit()
		order := make([]int, n)
		meanZ := make([]float64, n)
		for i := range order {
			order[i] = i
			meanZ[i] = (zs[i][0] + zs[i][1] + zs[i][2]) / 3
		}
		sort.SliceStable(order, func(p, q int) bool { return meanZ[order[p]] > meanZ[order[q]] })
		alpha := uint8(255)
		if bg != nil {
			alpha = 170
		}
		for _, i := range order {
			if !(front(zs[i][0]) && front(zs[i][1]) && front(zs[i][2])) {
				continue
			}
			T := tri[i]
			nrm := T[1].Sub(T[0]).Cross(T[2].Sub(T[0]))
			nrm = nrm.Scale(1 / (nrm.Norm() + 1e-12))
			shade := 0.45 + 0.55*math.Abs(nrm.Dot(light))
			var base [3]float64
			if color == "rgb" {
				base = tcol[i]
			} else {
				c := Colormap(((T[0][2]+T[1][2]+T[2][2])/3 - p2) / math.Max(zmax-zmin, 1e-6))
				base = [3]float64{float64(c[0]), float64(c[1]), float64(c[2])}
			}
			var c RGB
			for q := 0; q < 3; q++ {
				c[q] = uint8(clamp(base[q]*shade, 0, 255))
			}
			cv.Polygon([]pt{uv[i][0], uv[i][1], uv[i][2]}, c, alpha)
		}
	}
	if a.Flag("path") {
		f := b.Frames()
		var ks []int
		for k := 0; k < f.N; k++ {
			if f.Status[k] == "vision" {
				ks = append(ks, k)
			}
		}
		P := make([][2]float64, len(ks))
		z := make([]float64, len(ks))
		for j, k := range ks {
			P[j], z[j] = toPx(f.Center[k])
		}
		var seg []pt
		flush := func() {
			if len(seg) > 1 {
				cv.Line(seg, white, 150, 1)
			}
		}
		for j := range ks {
			joined := j > 0 && ks[j]-ks[j-1] < 15 && f.Center[ks[j]].Sub(f.Center[ks[j-1]]).Norm() < 0.15
			if front(z[j]) && (joined || len(seg) == 0) {
				seg = append(seg, P[j])
			} else {
				flush()
				seg = nil
				if front(z[j]) {
					seg = []pt{P[j]}
				}
			}
		}
		flush()
		step := max(1, len(ks)/12)
		for j := 0; j < len(ks); j += step {
			if front(z[j]) {
				cv.Disc(P[j][0], P[j][1], 2, white, 255)
				cv.Text(P[j][0]+3, P[j][1], strconv.Itoa(ks[j]), white, 10, "la")
			}
		}
	}
	if a.Flag("planes") {
		for i, Pl := range b.Planes() {
			col := Palette[i%len(Palette)]
			for _, o := range Pl.Outlines {
				P := make([]pt, len(o))
				all := true
				for j, x := range o {
					var z float64
					P[j], z = toPx(x)
					all = all && front(z)
				}
				if all && len(P) > 2 {
					cv.Line(append(P, P[0]), col, 220, 2)
					var c pt
					for _, p := range P {
						c[0] += p[0] / float64(len(P))
						c[1] += p[1] / float64(len(P))
					}
					cv.Text(c[0], c[1], Pl.ID, col, 12, "la")
				}
			}
		}
	}
	for i, s := range a.List("point") {
		P3, label := parseXYZ(a.cmd, s)
		p, z := toPx(P3)
		if front(z) {
			if label == "" {
				label = fv(P3[:], 2)
			}
			cv.Marker(p[0], p[1], label, Palette[i%len(Palette)])
		}
	}
	if ortho {
		sr, su := sign(r[0]+r[1]+r[2]), sign(u[0]+u[1]+u[2])
		xr := [2]float64{math.Min(lo_u*sr, hi_u*sr), math.Max(lo_u*sr, hi_u*sr)}
		yr := [2]float64{math.Min(lo_v*su, hi_v*su), math.Max(lo_v*su, hi_v*su)}
		cv = Rulers(cv, func(v float64) float64 { return (v*sr - lo_u) * s }, func(v float64) float64 { return (hi_v - v*su) * s },
			xr, yr, strings.TrimPrefix(axisName(r), "-")+" (m)", strings.TrimPrefix(axisName(u), "-")+" (m)", a.Flag("grid"))
	}
	var cl []string
	for _, c := range clips {
		lo, hi := "", ""
		if !math.IsInf(c.Lo, 0) {
			lo = pyg(c.Lo)
		}
		if !math.IsInf(c.Hi, 0) {
			hi = pyg(c.Hi)
		}
		cl = append(cl, fmt.Sprintf("%c=%s:%s", "xyz"[c.Axis], lo, hi))
	}
	title := which + " " + view
	if len(cl) > 0 {
		title += "  clip " + strings.Join(cl, " ")
	}
	cv.Text(4, 2, title, yellow, 12, "la")
	path, err := cv.Save(a.Str("out"), "scanq-"+strings.ReplaceAll(view, ":", ""))
	if err != nil {
		return bundleErr("%v", err)
	}
	outLine(path, "image")
	if path != "" {
		for _, n := range notes {
			fmt.Println("  " + n)
		}
	}
	return nil
}

func sign(v float64) float64 {
	switch {
	case v > 0:
		return 1
	case v < 0:
		return -1
	}
	return 0
}

func cloudColors(b *Bundle, color, which string, X []Vec3, rgb [][3]uint8, kept []int) ([]RGB, error) {
	out := make([]RGB, len(X))
	switch color {
	case "rgb":
		for i := range X {
			out[i] = RGB(rgb[i])
		}
	case "height":
		z := make([]float64, len(X))
		for i, x := range X {
			z[i] = x[2]
		}
		lo, hi := Percentile(z, 2), Percentile(z, 98)
		for i := range X {
			out[i] = Colormap((z[i] - lo) / math.Max(hi-lo, 1e-6))
		}
	case "sigma":
		if which != "points" {
			return nil, bundleErr("--color sigma needs --cloud points")
		}
		cov := b.Points().Cov
		for i, j := range kept {
			w, _ := Eigh3(cov[j])
			s := math.Sqrt(math.Max(w[0], 0)) * 1e3
			out[i] = Colormap(math.Log10(clamp(s, 1, 100)) / 2) // 1 mm blue .. 100 mm red
		}
	default:
		return nil, bundleErr("unknown --color %s", color)
	}
	return out, nil
}

// ---------------------------------------------------------------- triangulate

func cmdTriangulate(b *Bundle, a *Args) error {
	var picks []Pick
	for _, s := range a.PosL("picks") {
		picks = append(picks, parsePick(a.cmd, s))
	}
	if len(picks) < 2 {
		return bundleErr("give at least two picks FRAME:X,Y of the same point")
	}
	for _, p := range picks {
		if _, err := b.FrameIndex(p.F); err != nil {
			return err
		}
		if !b.HasPose(p.F) {
			return bundleErr("frame %d has no pose; choose another (scanq frames --sees ...)", p.F)
		}
	}
	pxSigma := a.Float("px-sigma")
	uvs := make([][2]float64, len(picks))
	sig := make([]float64, len(picks))
	for i, p := range picks {
		uvs[i], sig[i] = p.UV, pxSigma
	}
	var refine []any
	var refineLines []string
	if a.Flag("refine") {
		ref, err := b.Gray(picks[0].F)
		if err != nil {
			return err
		}
		for i := 1; i < len(picks); i++ {
			img, err := b.Gray(picks[i].F)
			if err != nil {
				return err
			}
			m, score, found := MatchPatch(ref, picks[0].UV, img, picks[i].UV, a.Int("patch"), a.Int("search"))
			ok := found && score >= a.Float("min-score")
			var moved any
			movedS := "None"
			if found {
				mv := round(math.Hypot(m[0]-picks[i].UV[0], m[1]-picks[i].UV[1]), 2)
				moved, movedS = mv, pyg(mv)
			}
			refine = append(refine, obj{{"pick", i}, {"frame", picks[i].F}, {"score", round(score, 3)}, {"moved_px", moved}, {"used", ok}})
			used := "NOT used"
			if ok {
				used = "used"
				uvs[i] = m
				sig[i] = math.Min(pxSigma, 0.7)
			}
			refineLines = append(refineLines, fmt.Sprintf("  refine pick %d: match score %.2f, moved %s px, %s", i, round(score, 3), movedS, used))
		}
	}
	obs := make([]Obs, len(picks))
	centers := make([]Vec3, len(picks))
	for i, p := range picks {
		R, t, err := b.Pose(p.F, uvs[i][1])
		if err != nil {
			return err
		}
		C, refined := b.PoseCov(p.F)
		obs[i] = Obs{K: b.K, R: R, T: t, UV: uvs[i], PoseCov: C, Refined: refined}
		centers[i], _ = Ray(b.K, R, t, uvs[i])
	}
	X, cov, res, depth, err := Triangulate(obs, sig)
	if err != nil {
		return err
	}
	maxAngle := MaxRayAngle(centers, X)
	ax, V := Ellipsoid(cov)
	chi2 := 0.0
	normRes := make([]float64, len(obs))
	for i := range res {
		normRes[i] = math.Hypot(res[i][0], res[i][1]) / sig[i]
		chi2 += normRes[i] * normRes[i]
	}
	dof := 2*len(obs) - 3
	warnings := []string{}
	if maxAngle < 3 {
		warnings = append(warnings, fmt.Sprintf("the rays meet at only %.1f deg: depth is poorly fixed; add a pick from a frame further round", maxAngle))
	}
	for i, n := range normRes {
		if n > 3 {
			warnings = append(warnings, fmt.Sprintf("pick %d (%d:%.1f,%.1f) is %.1f sigma off: not the same point?", i, picks[i].F, uvs[i][0], uvs[i][1], n))
		}
	}
	for _, d := range depth {
		if d <= 0 {
			warnings = append(warnings, "the point is behind a camera: the picks do not match")
			break
		}
	}
	for i, o := range obs {
		if !o.Refined {
			warnings = append(warnings, fmt.Sprintf("frame %d has no refined pose (IMU only or few tracks): loose pose assumed", picks[i].F))
		}
	}
	sigmaMm := []float64{round(1e3*math.Sqrt(cov[0][0]), 2), round(1e3*math.Sqrt(cov[1][1]), 2), round(1e3*math.Sqrt(cov[2][2]), 2)}
	axMm := ax.Scale(1e3)
	ellMm := roundV(axMm[:], 2)
	axes := []any{}
	for c := 0; c < 3; c++ {
		axes = append(axes, roundV([]float64{V[0][c], V[1][c], V[2][c]}, 4))
	}
	covRows := []any{cov[0][:], cov[1][:], cov[2][:]}
	pickRows := []any{}
	for i, p := range picks {
		pickRows = append(pickRows, obj{{"frame", p.F}, {"px", roundV(uvs[i][:], 2)}, {"residual_px", roundV(res[i][:], 2)},
			{"sigma_px", sig[i]}, {"distance_m", round(depth[i], 3)}})
	}
	var scale any
	if b.Acc.ScaleSigma != nil {
		scale = round(100**b.Acc.ScaleSigma, 2)
	}
	result := obj{
		{"xyz", roundV(X[:], 5)},
		{"sigma_mm", sigmaMm},
		{"ellipsoid_mm", ellMm},
		{"ellipsoid_axes", axes},
		{"cov_m2", covRows},
		{"max_ray_angle_deg", round(maxAngle, 2)},
		{"chi2", round(chi2, 2)}, {"dof", dof},
		{"picks", pickRows},
		{"scale_sigma_pct", scale},
		{"warnings", warnings},
	}
	if refine != nil {
		result = append(result, kv{"refine", refine})
	}
	if a.Flag("json") {
		return printJSON(result)
	}
	fmt.Printf("point (%s) m\n", fv(X[:], 4))
	fmt.Printf("  1-sigma x %.1f  y %.1f  z %.1f mm; ellipsoid %.1f x %.1f x %.1f mm, longest along (%s)\n",
		sigmaMm[0], sigmaMm[1], sigmaMm[2], ellMm[0], ellMm[1], ellMm[2], fv([]float64{V[0][0], V[1][0], V[2][0]}, 2))
	extra := ""
	if b.Acc.ScaleSigma != nil && *b.Acc.ScaleSigma != 0 {
		extra = fmt.Sprintf("; lengths also carry the %.1f%% scale sigma", 100**b.Acc.ScaleSigma)
	}
	fmt.Printf("  rays meet at up to %.1f deg; chi2 %.1f on %d dof%s\n", maxAngle, chi2, dof, extra)
	for i, p := range picks {
		px, rr := roundV(uvs[i][:], 2), roundV(res[i][:], 2)
		fmt.Printf("  pick %d: %d:%.1f,%.1f  residual %+.2f,%+.2f px (sigma %.2f)  %.2f m away\n", i, p.F, px[0], px[1], rr[0], rr[1], sig[i], round(depth[i], 3))
	}
	for _, l := range refineLines {
		fmt.Println(l)
	}
	for _, w := range warnings {
		fmt.Println("  WARNING " + w)
	}
	return nil
}

// ---------------------------------------------------------------- project / locate

func cmdProject(b *Bundle, a *Args) error {
	X, _ := parseXYZ(a.cmd, a.Pos1("xyz"))
	var ks []int
	if fr := a.Str("frames"); fr != "" {
		for _, s := range strings.Split(fr, ",") {
			k, err := strconv.Atoi(strings.TrimSpace(s))
			if err != nil {
				usageFail(a.cmd, fmt.Sprintf("--frames: '%s' is not F,F,...", fr))
			}
			ks = append(ks, k)
		}
	} else {
		cand, cuv, _ := seenIn(b, X, 8)
		for _, j := range spreadPick(b, X, cand, a.Int("best"), cuv) {
			ks = append(ks, cand[j])
		}
	}
	rows := []any{}
	var lines, list []string
	for _, k := range ks {
		if !b.HasPose(k) {
			rows = append(rows, obj{{"frame", k}, {"error", "no pose"}})
			lines = append(lines, fmt.Sprintf("%6d  no pose", k))
			continue
		}
		R, t, _ := b.Pose(k, -1)
		uv, z := Project(b.K, R, t, X)
		// The row's own time (rolling shutter): two passes.
		for it := 0; it < 2; it++ {
			R, t, _ = b.Pose(k, uv[1])
			uv, z = Project(b.K, R, t, X)
		}
		inside := z > 0 && 0 <= uv[0] && uv[0] < float64(b.Width) && 0 <= uv[1] && uv[1] < float64(b.Height)
		px := roundV(uv[:], 2)
		rows = append(rows, obj{{"frame", k}, {"px", px}, {"distance_m", round(z, 3)}, {"in_image", inside}})
		out := ""
		if !inside {
			out = "  (outside the image)"
		} else {
			list = append(list, fmt.Sprintf("%d:%.0f,%.0f", k, px[0], px[1]))
		}
		lines = append(lines, fmt.Sprintf("%6d  px %7.1f,%6.1f  %.2f m%s", k, px[0], px[1], round(z, 3), out))
	}
	if a.Flag("json") {
		return printJSON(rows)
	}
	for _, l := range lines {
		fmt.Println(l)
	}
	if len(rows) > 0 {
		fmt.Println("pick list for triangulate: " + strings.Join(list, " "))
	}
	return nil
}

func cmdLocate(b *Bundle, a *Args) error {
	pk := parsePick(a.cmd, a.Pos1("pick"))
	F, uv := pk.F, pk.UV
	R, t, err := b.Pose(F, uv[1])
	if err != nil {
		return err
	}
	c, d := Ray(b.K, R, t, uv)
	radius := a.Float("radius")
	type cand struct {
		source   string
		xyz      Vec3
		dist     float64
		alongRay float64
	}
	var found []cand
	// Flat areas the ray meets inside their outline.
	for _, P := range b.Planes() {
		n := P.Normal
		den := n.Dot(d)
		if math.Abs(den) < 1e-6 {
			continue
		}
		s := (P.D - n.Dot(c)) / den
		if s <= 0.05 {
			continue
		}
		X := c.Add(d.Scale(s))
		ref := Vec3{1, 0, 0}
		if math.Abs(n[2]) < 0.9 {
			ref = Vec3{0, 0, 1}
		}
		e1 := n.Cross(ref).Unit()
		e2 := n.Cross(e1)
		q := pt{X.Sub(P.Centroid).Dot(e1), X.Sub(P.Centroid).Dot(e2)}
		inside := false
		for _, o := range P.Outlines {
			poly := make([]pt, len(o))
			for j, v := range o {
				poly[j] = pt{v.Sub(P.Centroid).Dot(e1), v.Sub(P.Centroid).Dot(e2)}
			}
			if pointInPoly(q, poly) {
				inside = true
				break
			}
		}
		if inside {
			found = append(found, cand{"plane " + P.ID, X, s, 1e3 * math.Max(P.RmsMm*1e-3/math.Max(math.Abs(den), 0.2), 1e-4)})
		}
	}
	// Map points near the pick.
	_, puv, z := visiblePoints(b, F)
	var near []float64
	for j := range puv {
		if math.Hypot(puv[j][0]-uv[0], puv[j][1]-uv[1]) < radius {
			near = append(near, z[j])
		}
	}
	if len(near) >= 3 {
		sort.Float64s(near)
		var fr []float64
		for _, v := range near {
			if v <= 1.15*near[0]+0.02 { // the nearest surface among them
				fr = append(fr, v)
			}
		}
		dist := Percentile(fr, 50)
		spread := 0.02 * dist
		if len(fr) > 1 {
			_, spread = meanStd(fr)
		}
		s := dist / d.Dot(R.Row(2))
		found = append(found, cand{fmt.Sprintf("%d map points within %s px", len(fr), pyg(radius)), c.Add(d.Scale(s)), s, 1e3 * math.Max(spread, 0.005*dist)})
	}
	sort.SliceStable(found, func(i, j int) bool { return found[i].dist < found[j].dist })
	out := []any{}
	var lines []string
	for _, r := range found {
		ks, kuv, _ := seenIn(b, r.xyz, 8)
		var fks []int
		var fuv [][2]float64
		for j, k := range ks {
			if abs(k-F) > 5 {
				fks, fuv = append(fks, k), append(fuv, kuv[j])
			}
		}
		sugg := []string{}
		for _, j := range spreadPick(b, r.xyz, fks, 3, fuv) {
			k := fks[j]
			Rk, tk, _ := b.Pose(k, -1)
			p, _ := Project(b.K, Rk, tk, r.xyz)
			sugg = append(sugg, fmt.Sprintf("%d:%.0f,%.0f", k, p[0], p[1]))
		}
		across := round(1e3*a.Float("px-sigma")/b.K[0][0]*r.dist, 1)
		out = append(out, obj{{"source", r.source}, {"xyz", roundV(r.xyz[:], 4)}, {"distance_m", round(r.dist, 3)},
			{"sigma_along_ray_mm", round(r.alongRay, 1)}, {"sigma_across_mm", across}, {"look_in", sugg}})
		lines = append(lines, fmt.Sprintf("  %s: (%s) at %.2f m, sigma ~%.0f mm along the ray", r.source, fv(roundV(r.xyz[:], 4), 4), round(r.dist, 3), round(r.alongRay, 1)))
		if len(sugg) > 0 {
			lines = append(lines, fmt.Sprintf("    expected in: %s  (check those, then triangulate)", strings.Join(sugg, " ")))
		}
	}
	if a.Flag("json") {
		return printJSON(obj{{"pick", []any{F, uv[:]}}, {"ray_origin", roundV(c[:], 4)}, {"ray_dir", roundV(d[:], 5)}, {"candidates", out}})
	}
	fmt.Printf("ray from frame %d at (%s) along (%s)\n", F, fv(c[:], 3), fv(d[:], 3))
	if len(out) == 0 {
		fmt.Println("  nothing found along it (no flat area, too few map points nearby): pick it in another frame and triangulate")
	}
	for _, l := range lines {
		fmt.Println(l)
	}
	fmt.Println("  locate guesses from surroundings; triangulate measures")
	return nil
}

func abs(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

func pointInPoly(q pt, poly []pt) bool {
	inside := false
	n := len(poly)
	for i := 0; i < n; i++ {
		a, c := poly[i], poly[(i+1)%n]
		if (a[1] > q[1]) != (c[1] > q[1]) {
			x := a[0] + (q[1]-a[1])*(c[0]-a[0])/(c[1]-a[1])
			if x > q[0] {
				inside = !inside
			}
		}
	}
	return inside
}
