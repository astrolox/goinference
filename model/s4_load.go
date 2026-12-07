package model

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sort"
	"sync"
	"sync/atomic"

	"github.com/astrolox/goinference/format"
	"github.com/astrolox/goinference/tensor"
)

// resolveLoad turns the requested load value into the one applied. "" means
// native and auto decides from the file's matrices. Converting to the format
// every matrix is already stored in runs native, since the copy would hold
// the same bytes (c8 and c4 are the layouts of Q8_0 and Q4_0).
func resolveLoad(w *Weights, requested Load) (Load, error) {
	l, err := ParseLoad(string(requested))
	if err != nil {
		return "", err
	}
	dt, uniform := matrixDtype(w)
	if l == LoadAuto {
		l = autoLoad(dt, uniform)
	}
	if uniform && loadDtype[l] == dt && l != LoadNative && l != LoadC16 {
		w.nativeAs = l
		return LoadNative, nil
	}
	return l, nil
}

// loadDtype is the in-memory dtype each `load` value holds.
var loadDtype = map[Load]tensor.Dtype{
	LoadF32: tensor.D_F32, LoadF16: tensor.D_F16, LoadC4: tensor.D_Q4_0,
	LoadC8: tensor.D_Q8_0, LoadC16: tensor.D_S4_Q16_0, LoadK8: tensor.D_S4_K8,
}

// Satisfies reports whether these weights meet a requested `load` value:
// the value they were loaded with, or the conversion that ran native
// because every matrix was already in its format.
func (w *Weights) Satisfies(l Load) bool {
	return l == w.Load || l != "" && l == w.nativeAs
}

// ConversionRounding is the rounding rule the load conversion used
// (round-to-nearest-even unless the loader asked for half away).
func (w *Weights) ConversionRounding() string {
	if w.away {
		return tensor.RoundHalfAway
	}
	return tensor.RoundNearestEven
}

// Mixed reports whether the loaded matrices (rank-two tensors; the 1-D
// norms never count) are in more than one format. It is judged after the
// load conversion, so a mixed file loaded as f32, f16, c4, c8 or c16 is no
// longer mixed.
func (w *Weights) Mixed() bool {
	_, uniform := matrixDtype(w)
	return !uniform
}

// matrixDtype returns the format shared by every matrix, and false when
// the matrices mix formats. A file with no matrices counts as uniform.
func matrixDtype(w *Weights) (tensor.Dtype, bool) {
	var dt tensor.Dtype
	seen := false
	for name, t := range w.tensors {
		if !isPlane(name, t) {
			continue
		}
		d := tensor.Dtype(t.Dtype)
		if seen && d != dt {
			return 0, false
		}
		dt, seen = d, true
	}
	return dt, true
}

// autoLoad chooses from the file's matrices: mixed formats → native; Q8_0 →
// c8 and F32 → f32 (both run native); F16 and BF16 → c16; the other legacy
// quants → c8; anything else → native.
func autoLoad(dt tensor.Dtype, uniform bool) Load {
	if !uniform {
		return LoadNative
	}
	switch dt {
	case tensor.D_Q8_0, tensor.D_Q4_0, tensor.D_Q4_1, tensor.D_Q5_0, tensor.D_Q5_1:
		return LoadC8
	case tensor.D_F32:
		return LoadF32
	case tensor.D_F16, tensor.D_BF16:
		return LoadC16
	}
	return LoadNative
}

// convertMatrices converts every matrix to the load type, with the same
// encoder the read setting uses, under the loader's rounding rule. Matrices
// already in the type, and the 1-D norms, stay mapped to the file.
//
// The matrices are independent and convert in parallel. Results are applied
// in name order and the first error in that order is reported, so the outcome
// does not depend on scheduling.
func (w *Weights) convertMatrices(target string) error {
	want := loadDtype[Load(target)]
	// Check shapes in name order before converting anything.
	names := make([]string, 0, len(w.tensors))
	for name := range w.tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	type job struct {
		name string
		t    format.NamedRaw
	}
	jobs := make([]job, 0, len(names))
	for _, name := range names {
		t := w.tensors[name]
		if !isPlane(name, t) {
			continue
		}
		if target != "f16" && target != "k8" && t.Dims[0]%32 != 0 {
			return fmt.Errorf("model: load=%s tensor %s needs 32-element rows", target, name)
		}
		if tensor.Dtype(t.Dtype) == want {
			continue
		}
		jobs = append(jobs, job{name, t})
	}
	if len(jobs) == 0 {
		return nil
	}

	// Workers write results by index and share nothing else.
	results := make([]struct {
		data  []byte
		err   error
		bytes int
	}, len(jobs))
	var wg sync.WaitGroup
	var next atomic.Int64
	workers := min(runtime.GOMAXPROCS(0), len(jobs))
	wg.Add(workers)
	for worker := 0; worker < workers; worker++ {
		go func() {
			defer wg.Done()
			for {
				i := int(next.Add(1)) - 1
				if i >= len(jobs) {
					return
				}
				j := jobs[i]
				var data []byte
				var e error
				if target == "k8" {
					// k8 blocks must not cross rows, so encode row by row.
					data, e = encodeK8Rows(j.t, w.away)
				} else {
					data, e = tensor.S4Encode(target, tensor.Dtype(j.t.Dtype), j.t.Data, w.away)
				}
				results[i].data, results[i].bytes, results[i].err = data, len(data), e
			}
		}()
	}
	wg.Wait()

	// Apply in name order; the first error in that order wins.
	var converted int
	var bytes int64
	for i := range jobs {
		name := jobs[i].name
		if e := results[i].err; e != nil {
			return fmt.Errorf("model: load=%s %s: %w", target, name, e)
		}
		t := jobs[i].t
		t.Data = results[i].data
		t.Dtype = format.Dtype(want)
		w.tensors[name] = t
		bytes += int64(results[i].bytes)
		converted++
	}
	w.converted, w.convBytes = converted, bytes
	return nil
}

// encodeK8Rows converts one matrix to k8 row by row: k8's blocks of 256 must
// not cross rows, and each row ends with its own short block.
func encodeK8Rows(t format.NamedRaw, away bool) ([]byte, error) {
	cols := int(t.Dims[0]) // row length
	rows := int(t.Dims[1])
	q, err := tensor.NewQuantView(rows, cols, tensor.Dtype(t.Dtype), t.Data)
	if err != nil {
		return nil, err
	}
	out := make([]byte, 0, rows*((cols+255)/256)*292)
	row := make([]float32, cols)
	buf := make([]byte, 4*cols)
	for r := 0; r < rows; r++ {
		if err := q.DecodeRow(r, row); err != nil {
			return nil, err
		}
		for i, v := range row {
			binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(v))
		}
		enc, err := tensor.S4Encode("k8", tensor.D_F32, buf, away)
		if err != nil {
			return nil, err
		}
		out = append(out, enc...)
	}
	return out, nil
}
