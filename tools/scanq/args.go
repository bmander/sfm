package main

import (
	"fmt"
	"math"
	"os"
	"regexp"
	"strconv"
	"strings"
)

// A small argparse: options may come before or after positionals, --opt=value or --opt value,
// repeatable options, and per-command help.

type optKind int

const (
	flagOpt  optKind = iota // a switch
	valueOpt                // one value, the last one given wins
	listOpt                 // repeatable
)

type Opt struct {
	Long, Short, Metavar, Help, Default string
	Kind                                optKind
	Choices                             []string
}

type Pos struct {
	Name, Help string
	Nargs      string // "1", "?", "+"
	Default    string
}

type Command struct {
	Name, Help string
	Opts       []Opt
	Pos        []Pos
	Run        func(b *Bundle, a *Args) error
}

type Args struct {
	vals  map[string][]string
	pos   map[string][]string
	cmd   *Command
	given map[string]bool
}

func (a *Args) Str(name string) string {
	v := a.vals[name]
	if len(v) == 0 {
		return ""
	}
	return v[len(v)-1]
}
func (a *Args) Has(name string) bool      { return a.given[name] }
func (a *Args) Flag(name string) bool     { return a.Str(name) == "1" }
func (a *Args) List(name string) []string { return a.vals[name] }
func (a *Args) PosL(name string) []string { return a.pos[name] }
func (a *Args) Pos1(name string) string {
	p := a.pos[name]
	if len(p) == 0 {
		return ""
	}
	return p[0]
}

func (a *Args) Float(name string) float64 {
	v, err := strconv.ParseFloat(a.Str(name), 64)
	if err != nil {
		usageFail(a.cmd, fmt.Sprintf("--%s: '%s' is not a number", name, a.Str(name)))
	}
	return v
}

func (a *Args) Int(name string) int {
	v, err := strconv.Atoi(a.Str(name))
	if err != nil {
		usageFail(a.cmd, fmt.Sprintf("--%s: '%s' is not a whole number", name, a.Str(name)))
	}
	return v
}

var negNumber = regexp.MustCompile(`^-[0-9.]`)

func (c *Command) find(tok string) *Opt {
	for i := range c.Opts {
		o := &c.Opts[i]
		if tok == "--"+o.Long || (o.Short != "" && tok == "-"+o.Short) {
			return o
		}
	}
	return nil
}

// Parse fills Args from argv (the words after the command name).
func (c *Command) Parse(argv []string) *Args {
	a := &Args{vals: map[string][]string{}, pos: map[string][]string{}, cmd: c, given: map[string]bool{}}
	for _, o := range c.Opts {
		if o.Kind == flagOpt {
			a.vals[o.Long] = []string{"0"}
		} else if o.Default != "" {
			a.vals[o.Long] = []string{o.Default}
		}
	}
	var positional []string
	onlyPos := false
	for i := 0; i < len(argv); i++ {
		tok := argv[i]
		if onlyPos || !strings.HasPrefix(tok, "-") || tok == "-" || negNumber.MatchString(tok) {
			positional = append(positional, tok)
			continue
		}
		if tok == "--" {
			onlyPos = true
			continue
		}
		if tok == "-h" || tok == "--help" {
			fmt.Print(c.usage(true))
			os.Exit(0)
		}
		name, val, hasVal := strings.Cut(tok, "=")
		o := c.find(name)
		if o == nil {
			usageFail(c, fmt.Sprintf("unknown option %s", name))
		}
		if o.Kind == flagOpt {
			if hasVal {
				usageFail(c, fmt.Sprintf("%s takes no value", name))
			}
			a.vals[o.Long] = []string{"1"}
			a.given[o.Long] = true
			continue
		}
		if !hasVal {
			if i+1 >= len(argv) {
				usageFail(c, fmt.Sprintf("%s needs a value (%s)", name, o.Metavar))
			}
			i++
			val = argv[i]
		}
		if len(o.Choices) > 0 && !contains(o.Choices, val) {
			usageFail(c, fmt.Sprintf("%s: '%s' is not one of %s", name, val, strings.Join(o.Choices, ", ")))
		}
		if o.Kind == listOpt {
			if !a.given[o.Long] {
				a.vals[o.Long] = nil
			}
			a.vals[o.Long] = append(a.vals[o.Long], val)
		} else {
			a.vals[o.Long] = []string{val}
		}
		a.given[o.Long] = true
	}
	// Positionals in order; "?" takes one if there is one to spare, "+" the rest.
	need := 0
	for _, p := range c.Pos {
		if p.Nargs != "?" {
			need++
		}
	}
	for _, p := range c.Pos {
		switch p.Nargs {
		case "?":
			if len(positional) > need {
				a.pos[p.Name], positional = positional[:1], positional[1:]
			} else if p.Default != "" {
				a.pos[p.Name] = []string{p.Default}
			}
		case "+":
			if len(positional) < 1 {
				usageFail(c, fmt.Sprintf("give %s", strings.ToUpper(p.Name)))
			}
			a.pos[p.Name], positional = positional, nil
			need--
		default:
			if len(positional) < 1 {
				usageFail(c, fmt.Sprintf("give %s", strings.ToUpper(p.Name)))
			}
			a.pos[p.Name], positional = positional[:1], positional[1:]
			need--
		}
	}
	if len(positional) > 0 {
		usageFail(c, fmt.Sprintf("unexpected %s", strings.Join(positional, " ")))
	}
	return a
}

func contains(l []string, s string) bool {
	for _, x := range l {
		if x == s {
			return true
		}
	}
	return false
}

func (c *Command) usage(full bool) string {
	var b strings.Builder
	fmt.Fprintf(&b, "usage: scanq [-b DIR] %s", c.Name)
	for _, o := range c.Opts {
		n := "--" + o.Long
		if o.Short != "" {
			n = "-" + o.Short
		}
		if o.Kind != flagOpt {
			n += " " + o.Metavar
		}
		fmt.Fprintf(&b, " [%s]", n)
	}
	for _, p := range c.Pos {
		switch p.Nargs {
		case "?":
			fmt.Fprintf(&b, " [%s]", strings.ToUpper(p.Name))
		case "+":
			fmt.Fprintf(&b, " %s [%s ...]", strings.ToUpper(p.Name), strings.ToUpper(p.Name))
		default:
			fmt.Fprintf(&b, " %s", strings.ToUpper(p.Name))
		}
	}
	b.WriteString("\n")
	if !full {
		return b.String()
	}
	fmt.Fprintf(&b, "\n%s\n", c.Help)
	if len(c.Pos) > 0 {
		b.WriteString("\npositional arguments:\n")
		for _, p := range c.Pos {
			fmt.Fprintf(&b, "  %-22s %s\n", strings.ToUpper(p.Name), p.Help)
		}
	}
	b.WriteString("\noptions:\n")
	for _, o := range c.Opts {
		n := "--" + o.Long
		if o.Short != "" {
			n = "-" + o.Short + ", " + n
		}
		if o.Kind != flagOpt {
			n += " " + o.Metavar
		}
		h := o.Help
		if o.Kind == listOpt {
			h += " (repeatable)"
		}
		if len(n) > 22 {
			fmt.Fprintf(&b, "  %s\n  %-22s %s\n", n, "", h)
		} else {
			fmt.Fprintf(&b, "  %-22s %s\n", n, h)
		}
	}
	return b.String()
}

func usageFail(c *Command, msg string) {
	if c != nil {
		fmt.Fprint(os.Stderr, c.usage(false))
	}
	fmt.Fprintf(os.Stderr, "scanq: error: %s\n", msg)
	os.Exit(2)
}

// ---- value parsers ----

type Pick struct {
	F  int
	UV [2]float64
}

// parsePick reads "F:x,y".
func parsePick(c *Command, s string) Pick {
	f, xy, ok := strings.Cut(s, ":")
	x, y, ok2 := strings.Cut(xy, ",")
	F, e1 := strconv.Atoi(strings.TrimSpace(f))
	X, e2 := strconv.ParseFloat(strings.TrimSpace(x), 64)
	Y, e3 := strconv.ParseFloat(strings.TrimSpace(y), 64)
	if !ok || !ok2 || e1 != nil || e2 != nil || e3 != nil {
		usageFail(c, fmt.Sprintf("'%s' is not a pick FRAME:X,Y (e.g. 120:412.5,288)", s))
	}
	return Pick{F, [2]float64{X, Y}}
}

// parseXYZ reads "x,y,z[=label]".
func parseXYZ(c *Command, s string) (Vec3, string) {
	s, label, _ := strings.Cut(s, "=")
	parts := strings.Split(s, ",")
	var v Vec3
	if len(parts) != 3 {
		usageFail(c, fmt.Sprintf("'%s' is not a point X,Y,Z (metres, optionally =label)", s))
	}
	for i, p := range parts {
		f, err := strconv.ParseFloat(strings.TrimSpace(p), 64)
		if err != nil {
			usageFail(c, fmt.Sprintf("'%s' is not a point X,Y,Z (metres, optionally =label)", s))
		}
		v[i] = f
	}
	return v, label
}

func parseXY(c *Command, s string) ([2]float64, string) {
	s, label, _ := strings.Cut(s, "=")
	x, y, ok := strings.Cut(s, ",")
	X, e1 := strconv.ParseFloat(strings.TrimSpace(x), 64)
	Y, e2 := strconv.ParseFloat(strings.TrimSpace(y), 64)
	if !ok || e1 != nil || e2 != nil {
		usageFail(c, fmt.Sprintf("'%s' is not a pixel X,Y (optionally =label)", s))
	}
	return [2]float64{X, Y}, label
}

type Clip struct {
	Axis   int
	Lo, Hi float64
}

// parseClip reads "z=0.6:0.8" (either side may be empty).
func parseClip(c *Command, s string) Clip {
	bad := func() { usageFail(c, fmt.Sprintf("'%s' is not a clip AXIS=LO:HI (e.g. z=0.6:0.8, x=:1.5)", s)) }
	a, r, ok := strings.Cut(s, "=")
	lo, hi, ok2 := strings.Cut(r, ":")
	ax := strings.Index("xyz", strings.ToLower(strings.TrimSpace(a)))
	if !ok || !ok2 || ax < 0 || len(strings.TrimSpace(a)) != 1 {
		bad()
	}
	cl := Clip{ax, math.Inf(-1), math.Inf(1)}
	var err error
	if lo != "" {
		if cl.Lo, err = strconv.ParseFloat(lo, 64); err != nil {
			bad()
		}
	}
	if hi != "" {
		if cl.Hi, err = strconv.ParseFloat(hi, 64); err != nil {
			bad()
		}
	}
	return cl
}
