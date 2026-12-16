package main

import (
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"sort"
)

// A minimal MP4 reader: the first H.264 video track's samples (where they are, their times, which
// are sync samples) and its decoder configuration (avcC). Enough to find and decode any frame.

type Mp4Sample struct {
	Offset int64
	Size   int
	DTS    int64 // decode time, track timescale
	PTS    int64 // presentation time, track timescale
	Sync   bool
}

type Mp4Video struct {
	Width, Height int
	Timescale     int64
	NalLen        int      // bytes in each NAL unit's length prefix
	SPS, PPS      [][]byte // parameter sets from avcC
	Samples       []Mp4Sample
	Order         []int // sample indices in presentation order: frame i is Samples[Order[i]]
	FullRange     bool
	Matrix        int // colour matrix (ISO/IEC 23091-2): 1 BT.709, 5/6 BT.601; 0 when unknown
}

type box struct {
	typ        string
	start, end int64 // the payload
}

func readBoxes(r io.ReaderAt, start, end int64) ([]box, error) {
	var out []box
	hdr := make([]byte, 16)
	for p := start; p+8 <= end; {
		if _, err := r.ReadAt(hdr[:8], p); err != nil {
			return nil, err
		}
		size := int64(binary.BigEndian.Uint32(hdr[:4]))
		typ := string(hdr[4:8])
		h := int64(8)
		switch size {
		case 1:
			if _, err := r.ReadAt(hdr[8:16], p+8); err != nil {
				return nil, err
			}
			size = int64(binary.BigEndian.Uint64(hdr[8:16]))
			h = 16
		case 0:
			size = end - p
		}
		if size < h || p+size > end {
			return nil, fmt.Errorf("bad box %q at %d", typ, p)
		}
		out = append(out, box{typ, p + h, p + size})
		p += size
	}
	return out, nil
}

func child(r io.ReaderAt, b box, path ...string) (box, bool) {
	for _, name := range path {
		kids, err := readBoxes(r, b.start, b.end)
		if err != nil {
			return box{}, false
		}
		found := false
		for _, k := range kids {
			if k.typ == name {
				b, found = k, true
				break
			}
		}
		if !found {
			return box{}, false
		}
	}
	return b, true
}

func payload(r io.ReaderAt, b box) ([]byte, error) {
	buf := make([]byte, b.end-b.start)
	_, err := r.ReadAt(buf, b.start)
	return buf, err
}

func be32(b []byte, o int) int64 { return int64(binary.BigEndian.Uint32(b[o:])) }

// OpenMp4Video reads the sample tables of the first avc1/avc3 track.
func OpenMp4Video(path string) (*Mp4Video, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, err
	}
	top, err := readBoxes(f, 0, st.Size())
	if err != nil {
		return nil, fmt.Errorf("%s: %v", path, err)
	}
	var moov box
	for _, b := range top {
		if b.typ == "moov" {
			moov = b
		}
	}
	if moov.typ == "" {
		return nil, fmt.Errorf("%s: no moov box (not an MP4, or not finished writing)", path)
	}
	traks, _ := readBoxes(f, moov.start, moov.end)
	for _, t := range traks {
		if t.typ != "trak" {
			continue
		}
		stbl, ok := child(f, t, "mdia", "minf", "stbl")
		if !ok {
			continue
		}
		stsd, ok := child(f, stbl, "stsd")
		if !ok {
			continue
		}
		sd, err := payload(f, stsd)
		if err != nil || len(sd) < 16 {
			continue
		}
		entry := string(sd[12:16])
		if entry != "avc1" && entry != "avc3" {
			continue
		}
		v := &Mp4Video{}
		if err := v.parse(f, t, stbl, stsd); err != nil {
			return nil, fmt.Errorf("%s: %v", path, err)
		}
		return v, nil
	}
	return nil, fmt.Errorf("%s: no H.264 video track", path)
}

func (v *Mp4Video) parse(f *os.File, trak, stbl, stsd box) error {
	mdhd, ok := child(f, trak, "mdia", "mdhd")
	if !ok {
		return fmt.Errorf("no mdhd")
	}
	md, err := payload(f, mdhd)
	if err != nil {
		return err
	}
	if md[0] == 1 {
		v.Timescale = be32(md, 20)
	} else {
		v.Timescale = be32(md, 12)
	}
	// stsd: version/flags, count, then the avc1 sample entry: 8 box header + 78 bytes, then boxes.
	sd, _ := payload(f, stsd)
	entrySize := be32(sd, 8)
	entryStart := stsd.start + 8
	v.Width = int(binary.BigEndian.Uint16(sd[8+8+24:]))
	v.Height = int(binary.BigEndian.Uint16(sd[8+8+26:]))
	kids, err := readBoxes(f, entryStart+8+78, entryStart+entrySize)
	if err != nil {
		return err
	}
	for _, k := range kids {
		b, _ := payload(f, k)
		switch k.typ {
		case "avcC":
			if len(b) < 7 {
				return fmt.Errorf("short avcC")
			}
			v.NalLen = int(b[4]&3) + 1
			p := 5
			n := int(b[p] & 31)
			p++
			for i := 0; i < n; i++ {
				l := int(binary.BigEndian.Uint16(b[p:]))
				v.SPS = append(v.SPS, b[p+2:p+2+l])
				p += 2 + l
			}
			n = int(b[p])
			p++
			for i := 0; i < n; i++ {
				l := int(binary.BigEndian.Uint16(b[p:]))
				v.PPS = append(v.PPS, b[p+2:p+2+l])
				p += 2 + l
			}
		case "colr":
			if len(b) >= 11 && string(b[0:4]) == "nclx" {
				v.Matrix = int(binary.BigEndian.Uint16(b[8:]))
				v.FullRange = b[10]&0x80 != 0
			}
		}
	}
	if v.NalLen == 0 {
		return fmt.Errorf("no avcC")
	}
	tab := func(name string) []byte {
		b, ok := child(f, stbl, name)
		if !ok {
			return nil
		}
		p, _ := payload(f, b)
		return p
	}
	// Sizes.
	stsz := tab("stsz")
	if stsz == nil {
		return fmt.Errorf("no stsz")
	}
	fixed, n := int(be32(stsz, 4)), int(be32(stsz, 8))
	v.Samples = make([]Mp4Sample, n)
	for i := range v.Samples {
		if fixed != 0 {
			v.Samples[i].Size = fixed
		} else {
			v.Samples[i].Size = int(be32(stsz, 12+4*i))
		}
	}
	// Chunk offsets and the samples in each chunk.
	var chunks []int64
	if co := tab("stco"); co != nil {
		for i := 0; i < int(be32(co, 4)); i++ {
			chunks = append(chunks, be32(co, 8+4*i))
		}
	} else if co := tab("co64"); co != nil {
		for i := 0; i < int(be32(co, 4)); i++ {
			chunks = append(chunks, int64(binary.BigEndian.Uint64(co[8+8*i:])))
		}
	} else {
		return fmt.Errorf("no chunk offsets")
	}
	stsc := tab("stsc")
	if stsc == nil {
		return fmt.Errorf("no stsc")
	}
	ne := int(be32(stsc, 4))
	s := 0
	for e := 0; e < ne; e++ {
		first, per := int(be32(stsc, 8+12*e))-1, int(be32(stsc, 8+12*e+4))
		last := len(chunks)
		if e+1 < ne {
			last = int(be32(stsc, 8+12*(e+1))) - 1
		}
		for c := first; c < last && c < len(chunks); c++ {
			off := chunks[c]
			for j := 0; j < per && s < n; j++ {
				v.Samples[s].Offset = off
				off += int64(v.Samples[s].Size)
				s++
			}
		}
	}
	// Decode times, then presentation times.
	stts := tab("stts")
	if stts == nil {
		return fmt.Errorf("no stts")
	}
	t, s := int64(0), 0
	for e := 0; e < int(be32(stts, 4)); e++ {
		cnt, d := int(be32(stts, 8+8*e)), be32(stts, 8+8*e+4)
		for j := 0; j < cnt && s < n; j++ {
			v.Samples[s].DTS, v.Samples[s].PTS = t, t
			t += d
			s++
		}
	}
	if ctts := tab("ctts"); ctts != nil {
		s = 0
		for e := 0; e < int(be32(ctts, 4)); e++ {
			cnt := int(be32(ctts, 8+8*e))
			off := int64(int32(binary.BigEndian.Uint32(ctts[8+8*e+4:]))) // signed in version 1
			for j := 0; j < cnt && s < n; j++ {
				v.Samples[s].PTS += off
				s++
			}
		}
	}
	if stss := tab("stss"); stss != nil {
		for e := 0; e < int(be32(stss, 4)); e++ {
			if i := int(be32(stss, 8+4*e)) - 1; i >= 0 && i < n {
				v.Samples[i].Sync = true
			}
		}
	} else {
		for i := range v.Samples {
			v.Samples[i].Sync = true
		}
	}
	v.Order = make([]int, n)
	for i := range v.Order {
		v.Order[i] = i
	}
	sort.SliceStable(v.Order, func(a, b int) bool { return v.Samples[v.Order[a]].PTS < v.Samples[v.Order[b]].PTS })
	return nil
}

// FrameTime is frame i's presentation time in seconds from the track's start.
func (v *Mp4Video) FrameTime(i int) float64 {
	return float64(v.Samples[v.Order[i]].PTS) / float64(v.Timescale)
}

// annexB turns a sample (length-prefixed NAL units) into a start-code byte stream.
func (v *Mp4Video) annexB(data []byte, withParams bool) []byte {
	sc := []byte{0, 0, 0, 1}
	var out []byte
	if withParams {
		for _, p := range append(append([][]byte{}, v.SPS...), v.PPS...) {
			out = append(append(out, sc...), p...)
		}
	}
	for p := 0; p+v.NalLen <= len(data); {
		l := 0
		for i := 0; i < v.NalLen; i++ {
			l = l<<8 | int(data[p+i])
		}
		p += v.NalLen
		if l <= 0 || p+l > len(data) {
			break
		}
		out = append(append(out, sc...), data[p:p+l]...)
		p += l
	}
	return out
}
