//go:build cgo

package main

/*
#cgo CFLAGS: -I${SRCDIR}/third_party/openh264/include
#cgo LDFLAGS: -L${SRCDIR}/third_party/openh264/lib -lopenh264
#cgo darwin LDFLAGS: -lc++
#cgo linux LDFLAGS: -lstdc++ -lm -lpthread
#cgo windows LDFLAGS: -lstdc++ -lpthread
#include <stdlib.h>
#include <string.h>
#include <wels/codec_api.h>

static ISVCDecoder* dec_open(void) {
	ISVCDecoder* d = NULL;
	if (WelsCreateDecoder(&d) != 0 || d == NULL) return NULL;
	int quiet = WELS_LOG_QUIET;
	(*d)->SetOption(d, DECODER_OPTION_TRACE_LEVEL, &quiet);
	SDecodingParam p;
	memset(&p, 0, sizeof p);
	p.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_AVC;
	p.eEcActiveIdc = ERROR_CON_DISABLE;
	if ((*d)->Initialize(d, &p) != 0) {
		WelsDestroyDecoder(d);
		return NULL;
	}
	return d;
}

static void dec_close(ISVCDecoder* d) {
	(*d)->Uninitialize(d);
	WelsDestroyDecoder(d);
}

// Decodes one access unit (src NULL: flush one buffered frame). Returns the decoding state; when a
// picture is ready, *ready is 1 and the planes, strides, size and its timestamp are filled in.
static int dec_frame(ISVCDecoder* d, const unsigned char* src, int len, unsigned long long ts,
		unsigned char** y, unsigned char** u, unsigned char** v, int* ystride, int* cstride,
		int* w, int* h, unsigned long long* outTs, int* ready) {
	unsigned char* dst[3] = {0, 0, 0};
	SBufferInfo info;
	memset(&info, 0, sizeof info);
	info.uiInBsTimeStamp = ts;
	DECODING_STATE s = src ? (*d)->DecodeFrameNoDelay(d, src, len, dst, &info) : (*d)->FlushFrame(d, dst, &info);
	*ready = info.iBufferStatus == 1;
	if (*ready) {
		*y = dst[0]; *u = dst[1]; *v = dst[2];
		*ystride = info.UsrData.sSystemBuffer.iStride[0];
		*cstride = info.UsrData.sSystemBuffer.iStride[1];
		*w = info.UsrData.sSystemBuffer.iWidth;
		*h = info.UsrData.sSystemBuffer.iHeight;
		*outTs = info.uiOutYuvTimeStamp;
	}
	return (int)s;
}

static int dec_remaining(ISVCDecoder* d) {
	int n = 0;
	(*d)->GetOption(d, DECODER_OPTION_NUM_OF_FRAMES_REMAINING_IN_BUFFER, &n);
	return n;
}
*/
import "C"

import (
	"fmt"
	"image"
	"os"
	"unsafe"
)

const videoSupport = true

// DecodeVideoFrame decodes frame i (in presentation order) of the video: from the sync sample
// before it, in decode order, until the picture with its timestamp comes out.
func DecodeVideoFrame(path string, v *Mp4Video, i int) (image.Image, error) {
	if i < 0 || i >= len(v.Order) {
		return nil, fmt.Errorf("video frame %d out of range 0..%d", i, len(v.Order)-1)
	}
	target := v.Order[i]
	start := target
	for start > 0 && !v.Samples[start].Sync {
		start--
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	d := C.dec_open()
	if d == nil {
		return nil, fmt.Errorf("cannot start the H.264 decoder")
	}
	defer C.dec_close(d)
	want := C.ulonglong(v.Samples[target].PTS)
	var y, u, vv *C.uchar
	var ys, cs, w, h, ready C.int
	var ts C.ulonglong
	got := func() (image.Image, bool) {
		if ready == 0 || ts != want {
			return nil, false
		}
		return yuvToRGB(y, u, vv, int(ys), int(cs), int(w), int(h), v.FullRange, v.Matrix), true
	}
	for s := start; s < len(v.Samples); s++ {
		smp := v.Samples[s]
		buf := make([]byte, smp.Size)
		if _, err := f.ReadAt(buf, smp.Offset); err != nil {
			return nil, err
		}
		au := v.annexB(buf, s == start)
		src := (*C.uchar)(C.CBytes(au))
		C.dec_frame(d, src, C.int(len(au)), C.ulonglong(smp.PTS), &y, &u, &vv, &ys, &cs, &w, &h, &ts, &ready)
		if img, ok := got(); ok {
			C.free(unsafe.Pointer(src))
			return img, nil
		}
		C.free(unsafe.Pointer(src))
		// Past the target in decode order and past every frame that could precede it: flush.
		if s > target && v.Samples[s].PTS > v.Samples[target].PTS && s-target > 16 {
			break
		}
	}
	for k := 0; k < 32; k++ {
		C.dec_frame(d, nil, 0, 0, &y, &u, &vv, &ys, &cs, &w, &h, &ts, &ready)
		if img, ok := got(); ok {
			return img, nil
		}
		if ready == 0 && C.dec_remaining(d) == 0 {
			break
		}
	}
	return nil, fmt.Errorf("video frame %d did not decode", i)
}

func yuvToRGB(y, u, v *C.uchar, ys, cs, w, h int, full bool, matrix int) image.Image {
	Y := unsafe.Slice((*byte)(unsafe.Pointer(y)), ys*h)
	U := unsafe.Slice((*byte)(unsafe.Pointer(u)), cs*((h+1)/2))
	V := unsafe.Slice((*byte)(unsafe.Pointer(v)), cs*((h+1)/2))
	return planarToRGB(Y, U, V, ys, cs, w, h, full, matrix)
}
