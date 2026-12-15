package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
)

// Output helpers: ordered JSON objects, number formatting as the Python version printed them.

type kv struct {
	K string
	V any
}

// obj is a JSON object that keeps its keys in order.
type obj []kv

func (o obj) MarshalJSON() ([]byte, error) {
	var b bytes.Buffer
	b.WriteByte('{')
	for i, e := range o {
		if i > 0 {
			b.WriteByte(',')
		}
		k, _ := json.Marshal(e.K)
		b.Write(k)
		b.WriteByte(':')
		v, err := marshal(e.V)
		if err != nil {
			return nil, err
		}
		b.Write(v)
	}
	b.WriteByte('}')
	return b.Bytes(), nil
}

func marshal(v any) ([]byte, error) {
	var b bytes.Buffer
	e := json.NewEncoder(&b)
	e.SetEscapeHTML(false)
	if err := e.Encode(clean(v)); err != nil {
		return nil, err
	}
	return bytes.TrimRight(b.Bytes(), "\n"), nil
}

// clean turns NaN and infinities (which JSON cannot hold) into null.
func clean(v any) any {
	switch x := v.(type) {
	case float64:
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return nil
		}
	case []float64:
		out := make([]any, len(x))
		for i, f := range x {
			out[i] = clean(f)
		}
		return out
	case Vec3:
		return clean(x[:])
	case []any:
		out := make([]any, len(x))
		for i, f := range x {
			out[i] = clean(f)
		}
		return out
	}
	return v
}

func printJSON(v any) error {
	raw, err := marshal(v)
	if err != nil {
		return err
	}
	var b bytes.Buffer
	if err := json.Indent(&b, raw, "", " "); err != nil {
		return err
	}
	b.WriteByte('\n')
	_, err = os.Stdout.Write(b.Bytes())
	return err
}

func ff(v float64, dec int) string { return strconv.FormatFloat(v, 'f', dec, 64) }

// fv is "a,b,c" with d decimals.
func fv(v []float64, d int) string {
	s := make([]string, len(v))
	for i, x := range v {
		s[i] = ff(x, d)
	}
	return strings.Join(s, ",")
}

func round(v float64, d int) float64 {
	p := math.Pow(10, float64(d))
	return math.RoundToEven(v*p) / p
}

func roundV(v []float64, d int) []float64 {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = round(x, d)
	}
	return out
}

// pyg formats as Python's str() of a float: shortest form.
func pyg(v float64) string { return strconv.FormatFloat(v, 'g', -1, 64) }

func outLine(path, what string) {
	if path != "" {
		fmt.Printf("%s: %s\n", what, path)
	}
}

func fail(err error) {
	fmt.Fprintf(os.Stderr, "scanq: %v\n", err)
	os.Exit(1)
}

func ptr(p *float64) any {
	if p == nil {
		return nil
	}
	return *p
}
