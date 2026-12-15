// scanq: command-line queries on a capture bundle (see the bundle's README.md).
// `scanq -h`, `scanq COMMAND -h`.
package main

import (
	"errors"
	"fmt"
	"os"
	"strings"
	"syscall"
)

// version is set at release builds: -ldflags "-X main.version=v1.2.3".
var version = "dev"

const epilog = `Coordinates: metres, world z up (against gravity), origin at the first keyframe's camera.
Pixels: frame images as stored, x right, y down, (0,0) the top-left pixel's centre.
Pictures go to -o PATH (.png or .jpg), to stdout as PNG with -o -, else to a new temporary file
whose path is printed. Add --json to the text commands for machine-readable output.
The bundle: -b DIR, else $SCANQ_BUNDLE, else the one scanq is run in (the current directory or
up to three above it), else the one scanq sits in.`

var jsonOpt = Opt{Long: "json", Help: "machine-readable output", Kind: flagOpt}
var outOpt = Opt{Long: "out", Short: "o", Metavar: "FILE", Help: "output file (.png or .jpg), '-' for PNG on stdout (default: a temporary file)", Kind: valueOpt}
var gridOpt = Opt{Long: "grid", Help: "grid lines at the ruler ticks", Kind: flagOpt}

var commands = []*Command{
	{Name: "info", Help: "what the bundle holds, how accurate it is, its flat areas", Opts: []Opt{jsonOpt}, Run: cmdInfo},
	{Name: "frames", Help: "list frames, or the frames that see a 3D point", Run: cmdFrames, Opts: []Opt{
		{Long: "sees", Metavar: "X,Y,Z", Help: "only frames whose image holds this point", Kind: valueOpt},
		{Long: "best", Metavar: "N", Help: "with --sees: N frames seeing it from directions as different as possible", Kind: valueOpt},
		{Long: "every", Metavar: "N", Help: "every Nth frame (default 30, about 1 s)", Kind: valueOpt, Default: "30"},
		{Long: "range", Metavar: "A:B", Help: "frames A to B-1", Kind: valueOpt},
		jsonOpt,
	}},
	{Name: "image", Help: "a frame, with pixel rulers and overlays", Run: cmdImage,
		Pos: []Pos{{Name: "frame", Help: "the frame number", Nargs: "1"}},
		Opts: []Opt{
			outOpt,
			{Long: "crop", Metavar: "X0,Y0,X1,Y1", Help: "this part of the frame only, enlarged (frame pixels)", Kind: valueOpt},
			{Long: "zoom", Metavar: "Z", Help: "enlargement (default 1, or up to 4 with --crop)", Kind: valueOpt},
			{Long: "mark", Metavar: "X,Y[=LABEL]", Help: "mark a pixel of this frame", Kind: listOpt},
			{Long: "pick", Metavar: "F:X,Y", Help: "a pick in another frame, drawn here as its epipolar line with distance ticks (in this frame: a mark)", Kind: listOpt},
			{Long: "point", Metavar: "X,Y,Z[=LABEL]", Help: "a 3D point projected into the frame", Kind: listOpt},
			{Long: "points", Help: "the map points in view, coloured by distance", Kind: flagOpt},
			gridOpt,
			{Long: "no-rulers", Help: "the bare frame", Kind: flagOpt},
		}},
	{Name: "view", Help: "a picture of the 3D model", Run: cmdView,
		Pos: []Pos{{Name: "view", Nargs: "?", Default: "top",
			Help: "top, bottom, front, back, left, right (orthographic with metre rulers), frame:F (as frame F's camera), eye:X,Y,Z (perspective, see --at)"}},
		Opts: []Opt{
			outOpt,
			{Long: "cloud", Metavar: "C", Help: "dense points (default), map points, or the draft surface", Kind: valueOpt, Default: "dense", Choices: []string{"dense", "points", "surface"}},
			{Long: "clip", Metavar: "AXIS=LO:HI", Help: "keep only this slab, e.g. z=0.70:0.75", Kind: listOpt},
			{Long: "at", Metavar: "X,Y,Z", Help: "orthographic: centre the view here (with --half); eye: look here", Kind: valueOpt},
			{Long: "half", Metavar: "M", Help: "orthographic with --at: half the width shown, metres (default 1)", Kind: valueOpt},
			{Long: "fov", Metavar: "DEG", Help: "eye: field of view in degrees (default 70)", Kind: valueOpt, Default: "70"},
			{Long: "size", Metavar: "PX", Help: "longest side in pixels (default 900)", Kind: valueOpt, Default: "900"},
			{Long: "radius", Metavar: "PX", Help: "point size in pixels (default 1)", Kind: valueOpt, Default: "1"},
			{Long: "color", Metavar: "C", Help: "rgb (default), height, or sigma: map points' worst-axis sigma, 1 mm blue to 100 mm red", Kind: valueOpt, Default: "rgb", Choices: []string{"rgb", "height", "sigma"}},
			{Long: "point", Metavar: "X,Y,Z[=LABEL]", Help: "mark a 3D point", Kind: listOpt},
			{Long: "path", Help: "the camera path, labelled with frame numbers", Kind: flagOpt},
			{Long: "planes", Help: "the flat areas' outlines and ids", Kind: flagOpt},
			{Long: "over", Help: "frame:F: over the frame's image", Kind: flagOpt},
			gridOpt,
		}},
	{Name: "triangulate", Help: "a 3D point, with its uncertainty, from picks of it in several frames", Run: cmdTriangulate,
		Pos: []Pos{{Name: "picks", Help: "F:X,Y picks of the same point in two or more frames", Nargs: "+"}},
		Opts: []Opt{
			{Long: "px-sigma", Metavar: "PX", Help: "how well each pick is placed, pixels (default 1.5)", Kind: valueOpt, Default: "1.5"},
			{Long: "refine", Help: "move picks 2.. onto the best match of the image patch around pick 1 (searching --search px)", Kind: flagOpt},
			{Long: "search", Metavar: "PX", Help: "--refine: search this far (default 8)", Kind: valueOpt, Default: "8"},
			{Long: "patch", Metavar: "PX", Help: "--refine: half the patch size (default 10)", Kind: valueOpt, Default: "10"},
			{Long: "min-score", Metavar: "S", Help: "--refine: least correlation to accept a match (default 0.75)", Kind: valueOpt, Default: "0.75"},
			jsonOpt,
		}},
	{Name: "project", Help: "where a 3D point appears in frames", Run: cmdProject,
		Pos: []Pos{{Name: "xyz", Help: "X,Y,Z in metres", Nargs: "1"}},
		Opts: []Opt{
			{Long: "frames", Metavar: "F,F,...", Help: "these frames", Kind: valueOpt},
			{Long: "best", Metavar: "N", Help: "without --frames: this many frames that see it from different directions (default 4)", Kind: valueOpt, Default: "4"},
			jsonOpt,
		}},
	{Name: "locate", Help: "a first guess of the 3D point under one pick (flat areas, nearby map points)", Run: cmdLocate,
		Pos: []Pos{{Name: "pick", Help: "F:X,Y", Nargs: "1"}},
		Opts: []Opt{
			{Long: "radius", Metavar: "PX", Help: "map points within this many pixels count (default 15)", Kind: valueOpt, Default: "15"},
			{Long: "px-sigma", Metavar: "PX", Help: "pick placement, pixels (default 1.5)", Kind: valueOpt, Default: "1.5"},
			jsonOpt,
		}},
}

func mainUsage() string {
	var b strings.Builder
	b.WriteString("usage: scanq [-b DIR] COMMAND [options]\n\nQueries on a capture bundle from the SfM Scan app (or sfm_host export).\n\ncommands:\n")
	for _, c := range commands {
		fmt.Fprintf(&b, "  %-12s %s\n", c.Name, c.Help)
	}
	b.WriteString("  version      print scanq's version\n\noptions:\n  -b, --bundle DIR  the bundle directory\n\n")
	b.WriteString(epilog + "\n\n`scanq COMMAND -h` lists a command's options.\n")
	return b.String()
}

func main() {
	args := os.Args[1:]
	bundle := ""
	var rest []string
	var cmd *Command
	for i := 0; i < len(args); i++ {
		t := args[i]
		switch {
		case t == "-b" || t == "--bundle":
			if i+1 >= len(args) {
				usageFail(nil, t+" needs a directory")
			}
			i++
			bundle = args[i]
		case strings.HasPrefix(t, "--bundle="):
			bundle = t[len("--bundle="):]
		case cmd == nil && (t == "-h" || t == "--help"):
			fmt.Print(mainUsage())
			return
		case cmd == nil && (t == "version" || t == "--version"):
			fmt.Println("scanq " + version)
			return
		case cmd == nil && !strings.HasPrefix(t, "-"):
			for _, c := range commands {
				if c.Name == t {
					cmd = c
				}
			}
			if cmd == nil {
				fmt.Fprint(os.Stderr, mainUsage())
				usageFail(nil, fmt.Sprintf("unknown command '%s'", t))
			}
		case cmd == nil:
			usageFail(nil, fmt.Sprintf("unknown option %s (scanq -h)", t))
		default:
			rest = append(rest, t)
		}
	}
	if cmd == nil {
		fmt.Fprint(os.Stderr, mainUsage())
		os.Exit(2)
	}
	a := cmd.Parse(rest)
	b, err := OpenBundle(bundle)
	if err == nil {
		err = cmd.Run(b, a)
	}
	if err != nil {
		if errors.Is(err, syscall.EPIPE) {
			return
		}
		fail(err)
	}
}
