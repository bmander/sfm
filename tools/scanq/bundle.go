package main

import (
	"bufio"
	"encoding/binary"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	_ "image/jpeg"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// BundleError is a problem with the bundle or the request: printed as "scanq: ..." with exit 1.
type BundleError struct{ msg string }

func (e *BundleError) Error() string { return e.msg }

func bundleErr(format string, a ...any) error { return &BundleError{fmt.Sprintf(format, a...)} }

// findBundle: the bundle at path, else $SCANQ_BUNDLE, else the current directory or one above
// it, else the directory scanq's executable sits in or one above it (a copy inside a bundle).
func findBundle(path string) (string, error) {
	cands := []string{}
	if path != "" {
		if isBundle(path) {
			return path, nil
		}
		return "", bundleErr("%s is not a bundle (no bundle.json there)", path)
	}
	if e := os.Getenv("SCANQ_BUNDLE"); e != "" {
		cands = append(cands, e)
	}
	if wd, err := os.Getwd(); err == nil {
		cands = append(cands, ancestors(wd, 3)...)
	}
	if exe, err := os.Executable(); err == nil {
		if r, err := filepath.EvalSymlinks(exe); err == nil {
			exe = r
		}
		cands = append(cands, ancestors(filepath.Dir(exe), 3)...)
	}
	for _, c := range cands {
		if isBundle(c) {
			return c, nil
		}
	}
	return "", bundleErr("no bundle found (give -b DIR, a directory holding bundle.json, or set SCANQ_BUNDLE)")
}

func ancestors(d string, n int) []string {
	out := []string{d}
	for i := 0; i < n; i++ {
		p := filepath.Dir(d)
		if p == d {
			break
		}
		out = append(out, p)
		d = p
	}
	return out
}

func isBundle(d string) bool {
	st, err := os.Stat(filepath.Join(d, "bundle.json"))
	return err == nil && !st.IsDir()
}

type Camera struct {
	Width   int      `json:"width"`
	Height  int      `json:"height"`
	Fx      float64  `json:"fx"`
	Fy      float64  `json:"fy"`
	Cx      float64  `json:"cx"`
	Cy      float64  `json:"cy"`
	Readout *float64 `json:"rolling_shutter_readout_s"`
}

type Meta struct {
	Format    string  `json:"format"`
	Version   int     `json:"version"`
	Recording string  `json:"recording"`
	World     string  `json:"world"`
	Camera    Camera  `json:"camera"`
	Frames    int     `json:"frames"`
	Duration  float64 `json:"duration_s"`
	Video     *struct {
		File string `json:"file"`
	} `json:"video"`
}

type Accuracy struct {
	Metric                bool         `json:"metric"`
	ScaleSigma            *float64     `json:"scale_sigma"`
	PixelSigma            *float64     `json:"pixel_sigma"`
	CovarianceCalibration *float64     `json:"covariance_calibration"`
	FrameSigmaPosMm       *float64     `json:"frame_sigma_pos_mm_median"`
	PointSigmaMaxMm       *float64     `json:"point_sigma_max_mm_median"`
	Untracked             [][2]float64 `json:"untracked_stretches_s"`
}

type Plane struct {
	ID       string   `json:"id"`
	Normal   Vec3     `json:"normal"`
	D        float64  `json:"d"`
	Centroid Vec3     `json:"centroid"`
	Points   int      `json:"points"`
	RmsMm    float64  `json:"rms_mm"`
	TiltDeg  float64  `json:"tilt_deg"`
	AreaM2   float64  `json:"area_m2"`
	Outlines [][]Vec3 `json:"outlines"`
}

type Frames struct {
	N          int
	Image      []string
	VideoFrame []int // the frame's index in the bundle's video, or -1
	T          []float64
	Status     []string
	Refined    []bool
	Tracks     []float64
	RmsPx      []float64
	Center     []Vec3
	SigmaPos   []float64
	SigmaRot   []float64
	W, V       []Vec3
	R          []Mat3
	Tvec       []Vec3
	Cov        [][36]float64
}

type Points struct {
	XYZ      []Vec3
	Cov      []Mat3
	RGB      [][3]uint8
	ObsPoint []int
	ObsFrame []int
	ObsPx    [][2]float64
}

type Bundle struct {
	Dir           string
	Meta          Meta
	Acc           Accuracy
	K             Mat3
	Width, Height int
	Readout       float64
	frames        *Frames
	video         *Mp4Video
	points        *Points
	planes        []Plane
	clouds        map[string]cloud
}

type cloud struct {
	xyz []Vec3
	rgb [][3]uint8
}

func OpenBundle(path string) (*Bundle, error) {
	dir, err := findBundle(path)
	if err != nil {
		return nil, err
	}
	b := &Bundle{Dir: dir, clouds: map[string]cloud{}}
	if err := readJSON(b.p("bundle.json"), &b.Meta); err != nil {
		return nil, err
	}
	if err := readJSON(b.p("accuracy.json"), &b.Acc); err != nil {
		return nil, err
	}
	c := b.Meta.Camera
	b.K = Mat3{{c.Fx, 0, c.Cx}, {0, c.Fy, c.Cy}, {0, 0, 1}}
	b.Width, b.Height = c.Width, c.Height
	if c.Readout != nil {
		b.Readout = *c.Readout
	}
	return b, nil
}

func (b *Bundle) p(name string) string { return filepath.Join(b.Dir, name) }

func readJSON(path string, v any) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return bundleErr("%v", err)
	}
	if err := json.Unmarshal(data, v); err != nil {
		return bundleErr("%s: %v", path, err)
	}
	return nil
}

// ---- frames ----

func (b *Bundle) Frames() *Frames {
	if b.frames == nil {
		f, err := b.loadFrames()
		if err != nil {
			fail(err)
		}
		b.frames = f
	}
	return b.frames
}

func (b *Bundle) loadFrames() (*Frames, error) {
	fh, err := os.Open(b.p("frames.csv"))
	if err != nil {
		return nil, bundleErr("%v", err)
	}
	defer fh.Close()
	r := csv.NewReader(bufio.NewReader(fh))
	rows, err := r.ReadAll()
	if err != nil || len(rows) < 1 {
		return nil, bundleErr("frames.csv: %v", err)
	}
	col := map[string]int{}
	for i, h := range rows[0] {
		col[h] = i
	}
	need := []string{"image", "t", "status", "refined", "tracks", "rms_px", "cx", "cy", "cz", "sigma_pos_mm", "sigma_rot_deg", "wx", "wy", "wz", "vx", "vy", "vz"}
	for _, k := range need {
		if _, ok := col[k]; !ok {
			return nil, bundleErr("frames.csv has no column %s", k)
		}
	}
	rows = rows[1:]
	n := len(rows)
	f := &Frames{N: n}
	num := func(r []string, k string) float64 {
		s := r[col[k]]
		if s == "" {
			return math.NaN()
		}
		v, err := strconv.ParseFloat(s, 64)
		if err != nil {
			return math.NaN()
		}
		return v
	}
	vcol, hasVideo := col["video_frame"]
	for _, r := range rows {
		f.Image = append(f.Image, r[col["image"]])
		vf := -1
		if hasVideo && r[vcol] != "" {
			if v, err := strconv.Atoi(r[vcol]); err == nil {
				vf = v
			}
		}
		f.VideoFrame = append(f.VideoFrame, vf)
		f.T = append(f.T, num(r, "t"))
		f.Status = append(f.Status, r[col["status"]])
		f.Refined = append(f.Refined, r[col["refined"]] == "1")
		f.Tracks = append(f.Tracks, num(r, "tracks"))
		f.RmsPx = append(f.RmsPx, num(r, "rms_px"))
		f.Center = append(f.Center, Vec3{num(r, "cx"), num(r, "cy"), num(r, "cz")})
		f.SigmaPos = append(f.SigmaPos, num(r, "sigma_pos_mm"))
		f.SigmaRot = append(f.SigmaRot, num(r, "sigma_rot_deg"))
		f.W = append(f.W, Vec3{num(r, "wx"), num(r, "wy"), num(r, "wz")})
		f.V = append(f.V, Vec3{num(r, "vx"), num(r, "vy"), num(r, "vz")})
	}
	rt, shape, err := readNpy(b.p("frames_Rt.npy"))
	if err != nil {
		return nil, err
	}
	if len(shape) != 3 || shape[0] != n || shape[1] != 3 || shape[2] != 4 {
		return nil, bundleErr("frames_Rt.npy has shape %v, expected (%d, 3, 4)", shape, n)
	}
	cov, shape, err := readNpy(b.p("frames_cov.npy"))
	if err != nil {
		return nil, err
	}
	if len(shape) != 3 || shape[0] != n || shape[1] != 6 || shape[2] != 6 {
		return nil, bundleErr("frames_cov.npy has shape %v, expected (%d, 6, 6)", shape, n)
	}
	f.R = make([]Mat3, n)
	f.Tvec = make([]Vec3, n)
	f.Cov = make([][36]float64, n)
	for k := 0; k < n; k++ {
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ {
				f.R[k][i][j] = rt[k*12+i*4+j]
			}
			f.Tvec[k][i] = rt[k*12+i*4+3]
		}
		copy(f.Cov[k][:], cov[k*36:k*36+36])
	}
	return f, nil
}

func (b *Bundle) FrameIndex(k int) (int, error) {
	n := b.Frames().N
	if k < 0 || k >= n {
		return 0, bundleErr("frame %d out of range 0..%d", k, n-1)
	}
	return k, nil
}

func (b *Bundle) HasPose(k int) bool {
	if _, err := b.FrameIndex(k); err != nil {
		return false
	}
	return b.Frames().Status[k] != "none"
}

// Pose is frame k's world-to-camera (R, t); at image row `row` when row >= 0 (rolling shutter).
func (b *Bundle) Pose(k int, row float64) (Mat3, Vec3, error) {
	if _, err := b.FrameIndex(k); err != nil {
		return Mat3{}, Vec3{}, err
	}
	f := b.Frames()
	if f.Status[k] == "none" {
		return Mat3{}, Vec3{}, bundleErr("frame %d has no pose (status none: tracking was lost)", k)
	}
	R, t := f.R[k], f.Tvec[k]
	if row < 0 || b.Readout == 0 {
		return R, t, nil
	}
	dt := (row/float64(b.Height) - 0.5) * b.Readout
	w, v := nan0(f.W[k]), nan0(f.V[k])
	Rr := ExpSO3(w.Scale(-dt)).Mul(R)
	c := R.T().MulV(t).Scale(-1).Add(v.Scale(dt))
	return Rr, Rr.MulV(c).Scale(-1), nil
}

func nan0(v Vec3) Vec3 {
	for i := range v {
		if math.IsNaN(v[i]) {
			v[i] = 0
		}
	}
	return v
}

// PoseCov is the 6x6 covariance of (rotation in camera axes, centre in world), or a loose stand-in
// (0.2 deg, 5 mm) for a frame that was not refined.
func (b *Bundle) PoseCov(k int) ([36]float64, bool) {
	f := b.Frames()
	if f.Refined[k] {
		return f.Cov[k], true
	}
	var C [36]float64
	for i := 0; i < 3; i++ {
		C[i*6+i] = math.Pow(rad(0.2), 2)
		C[(i+3)*6+i+3] = 0.005 * 0.005
	}
	return C, false
}

func (b *Bundle) ImagePath(k int) string {
	if b.Frames().Image[k] == "" {
		return ""
	}
	return b.p(b.Frames().Image[k])
}

// Image is frame k: its image file when the bundle has one, else decoded from the bundle's video.
func (b *Bundle) Image(k int) (image.Image, error) {
	if p := b.ImagePath(k); p != "" {
		if _, err := os.Stat(p); err == nil || b.Meta.Video == nil {
			return decodeImageFile(p)
		}
	}
	if b.Meta.Video == nil {
		return nil, bundleErr("frame %d has no image", k)
	}
	vf := b.Frames().VideoFrame[k]
	if vf < 0 {
		return nil, bundleErr("frame %d is not in the video", k)
	}
	path := b.p(b.Meta.Video.File)
	if b.video == nil {
		v, err := OpenMp4Video(path)
		if err != nil {
			return nil, bundleErr("%v", err)
		}
		b.video = v
	}
	img, err := DecodeVideoFrame(path, b.video, vf)
	if err != nil {
		return nil, bundleErr("frame %d: %v", k, err)
	}
	if r := img.Bounds(); r.Dx() != b.Width || r.Dy() != b.Height {
		return nil, bundleErr("the video is %dx%d, the camera %dx%d", r.Dx(), r.Dy(), b.Width, b.Height)
	}
	return img, nil
}

func decodeImageFile(p string) (image.Image, error) {
	fh, err := os.Open(p)
	if err != nil {
		return nil, bundleErr("%v", err)
	}
	defer fh.Close()
	img, _, err := image.Decode(fh)
	if err != nil {
		return nil, bundleErr("%s: %v", p, err)
	}
	return img, nil
}

// Gray is frame k as grey levels (ITU-R 601 luma, as PIL's "L"), row-major.
func (b *Bundle) Gray(k int) (*GrayF, error) {
	img, err := b.Image(k)
	if err != nil {
		return nil, err
	}
	r := img.Bounds()
	g := &GrayF{W: r.Dx(), H: r.Dy(), Pix: make([]float64, r.Dx()*r.Dy())}
	for y := 0; y < g.H; y++ {
		for x := 0; x < g.W; x++ {
			R, G, B, _ := img.At(r.Min.X+x, r.Min.Y+y).RGBA()
			g.Pix[y*g.W+x] = float64((R>>8)*299+(G>>8)*587+(B>>8)*114+500) / 1000
		}
	}
	return g, nil
}

type GrayF struct {
	W, H int
	Pix  []float64
}

func (g *GrayF) At(x, y int) float64 { return g.Pix[y*g.W+x] }

// ---- map ----

func (b *Bundle) Points() *Points {
	if b.points == nil {
		p, err := b.loadPoints()
		if err != nil {
			fail(err)
		}
		b.points = p
	}
	return b.points
}

func (b *Bundle) loadPoints() (*Points, error) {
	xyz, s1, err := readNpy(b.p("points_xyz.npy"))
	if err != nil {
		return nil, err
	}
	cov, s2, err := readNpy(b.p("points_cov.npy"))
	if err != nil {
		return nil, err
	}
	rgb, s3, err := readNpy(b.p("points_rgb.npy"))
	if err != nil {
		return nil, err
	}
	obs, s4, err := readNpy(b.p("observations.npy"))
	if err != nil {
		return nil, err
	}
	n := s1[0]
	if s2[0] != n || s3[0] != n || len(s4) != 2 || s4[1] != 4 {
		return nil, bundleErr("points_*.npy and observations.npy do not agree (%v %v %v %v)", s1, s2, s3, s4)
	}
	p := &Points{XYZ: make([]Vec3, n), Cov: make([]Mat3, n), RGB: make([][3]uint8, n)}
	for i := 0; i < n; i++ {
		for a := 0; a < 3; a++ {
			p.XYZ[i][a] = xyz[i*3+a]
			p.RGB[i][a] = uint8(rgb[i*3+a])
			for c := 0; c < 3; c++ {
				p.Cov[i][a][c] = cov[i*9+a*3+c]
			}
		}
	}
	for i := 0; i < s4[0]; i++ {
		p.ObsPoint = append(p.ObsPoint, int(obs[i*4]))
		p.ObsFrame = append(p.ObsFrame, int(obs[i*4+1]))
		p.ObsPx = append(p.ObsPx, [2]float64{obs[i*4+2], obs[i*4+3]})
	}
	return p, nil
}

func (b *Bundle) Planes() []Plane {
	if b.planes == nil {
		if err := readJSON(b.p("planes.json"), &b.planes); err != nil {
			fail(err)
		}
		if b.planes == nil {
			b.planes = []Plane{}
		}
	}
	return b.planes
}

func (b *Bundle) Plane(id string) (*Plane, error) {
	for i, P := range b.Planes() {
		if strings.EqualFold(P.ID, id) || P.ID[1:] == id {
			return &b.Planes()[i], nil
		}
	}
	return nil, bundleErr("no plane %s (scanq info lists them)", id)
}

// Cloud is the xyz and rgb of "points", "dense" or "surface" (3 corners per triangle).
func (b *Bundle) Cloud(which string) ([]Vec3, [][3]uint8, error) {
	if c, ok := b.clouds[which]; ok {
		return c.xyz, c.rgb, nil
	}
	var c cloud
	switch which {
	case "points":
		p := b.Points()
		c = cloud{p.XYZ, p.RGB}
	case "dense", "surface":
		name := which + ".ply"
		if _, err := os.Stat(b.p(name)); err != nil {
			return nil, nil, bundleErr("this bundle has no %s", name)
		}
		x, rgb, err := readPly(b.p(name))
		if err != nil {
			return nil, nil, err
		}
		c = cloud{x, rgb}
	default:
		return nil, nil, bundleErr("unknown cloud %s", which)
	}
	b.clouds[which] = c
	return c.xyz, c.rgb, nil
}

var npyShape = regexp.MustCompile(`'shape':\s*\(([^)]*)\)`)

// readNpy reads a .npy (version 1 or 2) of little-endian float64 in C order.
func readNpy(path string) ([]float64, []int, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, bundleErr("%v", err)
	}
	if len(data) < 10 || string(data[1:6]) != "NUMPY" {
		return nil, nil, bundleErr("%s is not a .npy file", path)
	}
	var hl, off int
	switch data[6] {
	case 1:
		hl, off = int(binary.LittleEndian.Uint16(data[8:10])), 10
	default:
		hl, off = int(binary.LittleEndian.Uint32(data[8:12])), 12
	}
	h := string(data[off : off+hl])
	if !strings.Contains(h, "'<f8'") || strings.Contains(h, "'fortran_order': True") {
		return nil, nil, bundleErr("%s: only little-endian float64 in C order is read (%s)", path, strings.TrimSpace(h))
	}
	m := npyShape.FindStringSubmatch(h)
	if m == nil {
		return nil, nil, bundleErr("%s: no shape in the header", path)
	}
	var shape []int
	count := 1
	for _, s := range strings.Split(m[1], ",") {
		s = strings.TrimSpace(s)
		if s == "" {
			continue
		}
		v, err := strconv.Atoi(s)
		if err != nil {
			return nil, nil, bundleErr("%s: bad shape %q", path, m[1])
		}
		shape = append(shape, v)
		count *= v
	}
	body := data[off+hl:]
	if len(body) < 8*count {
		return nil, nil, bundleErr("%s is cut short", path)
	}
	out := make([]float64, count)
	for i := range out {
		out[i] = math.Float64frombits(binary.LittleEndian.Uint64(body[8*i:]))
	}
	return out, shape, nil
}

// readPly reads the vertices of a binary little-endian PLY with float xyz and uchar rgb, as the
// bundle writes them.
func readPly(path string) ([]Vec3, [][3]uint8, error) {
	fh, err := os.Open(path)
	if err != nil {
		return nil, nil, bundleErr("%v", err)
	}
	defer fh.Close()
	r := bufio.NewReaderSize(fh, 1<<20)
	n := 0
	for {
		line, err := r.ReadString('\n')
		if err != nil {
			return nil, nil, bundleErr("%s: no end_header", path)
		}
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, "element vertex") {
			n, _ = strconv.Atoi(strings.Fields(line)[2])
		}
		if line == "end_header" {
			break
		}
	}
	buf := make([]byte, 15*n)
	if _, err := io.ReadFull(r, buf); err != nil {
		if errors.Is(err, io.ErrUnexpectedEOF) {
			return nil, nil, bundleErr("%s is cut short", path)
		}
		return nil, nil, bundleErr("%s: %v", path, err)
	}
	xyz := make([]Vec3, n)
	rgb := make([][3]uint8, n)
	for i := 0; i < n; i++ {
		o := buf[15*i:]
		for a := 0; a < 3; a++ {
			xyz[i][a] = float64(math.Float32frombits(binary.LittleEndian.Uint32(o[4*a:])))
		}
		rgb[i] = [3]uint8{o[12], o[13], o[14]}
	}
	return xyz, rgb, nil
}
