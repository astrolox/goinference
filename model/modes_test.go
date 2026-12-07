package model

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"testing"

	"github.com/astrolox/goinference/format"
	"github.com/astrolox/goinference/tensor"
)

// TestLoadAutoResolves checks load=auto's choice from the file's matrices,
// that a conversion to the stored format runs native, and that unknown values
// are refused.
func TestLoadAutoResolves(t *testing.T) {
	mat := func(dt tensor.Dtype) format.NamedRaw {
		return format.NamedRaw{Dims: []int64{32, 2}, Dtype: format.Dtype(dt)}
	}
	norm := format.NamedRaw{Dims: []int64{32}, Dtype: format.Dtype(tensor.D_F32)}
	cases := []struct {
		name      string
		requested Load
		tensors   []format.NamedRaw
		want      Load
	}{
		{"all Q8_0 (auto → c8 → native)", LoadAuto, []format.NamedRaw{mat(tensor.D_Q8_0), mat(tensor.D_Q8_0), norm}, LoadNative},
		{"c8 on all-Q8_0 runs native", LoadC8, []format.NamedRaw{mat(tensor.D_Q8_0), norm}, LoadNative},
		{"c8 on a Q8_0/Q4_K mix converts", LoadC8, []format.NamedRaw{mat(tensor.D_Q8_0), mat(tensor.D_Q4_K)}, LoadC8},
		{"all F32 (auto → f32 → native)", LoadAuto, []format.NamedRaw{mat(tensor.D_F32), norm}, LoadNative},
		{"f32 on all-F32 runs native", LoadF32, []format.NamedRaw{mat(tensor.D_F32), norm}, LoadNative},
		{"f32 on Q8_0 converts", LoadF32, []format.NamedRaw{mat(tensor.D_Q8_0), norm}, LoadF32},
		{"BF16", LoadAuto, []format.NamedRaw{mat(tensor.D_BF16), norm}, LoadC16},
		{"F16", LoadAuto, []format.NamedRaw{mat(tensor.D_F16)}, LoadC16},
		{"Q4_K_M-style mix", LoadAuto, []format.NamedRaw{mat(tensor.D_Q4_K), mat(tensor.D_Q6_K), norm}, LoadNative},
		{"Q8_0 with one F32 matrix", LoadAuto, []format.NamedRaw{mat(tensor.D_Q8_0), mat(tensor.D_F32)}, LoadNative},
		{"all Q4_0", LoadAuto, []format.NamedRaw{mat(tensor.D_Q4_0), norm}, LoadC8},
		{"all Q4_1", LoadAuto, []format.NamedRaw{mat(tensor.D_Q4_1)}, LoadC8},
		{"all Q5_0", LoadAuto, []format.NamedRaw{mat(tensor.D_Q5_0)}, LoadC8},
		{"all Q5_1", LoadAuto, []format.NamedRaw{mat(tensor.D_Q5_1)}, LoadC8},
		{"all Q4_K", LoadAuto, []format.NamedRaw{mat(tensor.D_Q4_K), norm}, LoadNative},
		{"empty means native", "", []format.NamedRaw{mat(tensor.D_Q4_0)}, LoadNative},
		{"explicit stays", LoadC8, []format.NamedRaw{mat(tensor.D_BF16)}, LoadC8},
		{"c4 on all-Q4_0 runs native", LoadC4, []format.NamedRaw{mat(tensor.D_Q4_0), norm}, LoadNative},
		{"f16 on all-F16 runs native", LoadF16, []format.NamedRaw{mat(tensor.D_F16), norm}, LoadNative},
		{"c4 on BF16 converts", LoadC4, []format.NamedRaw{mat(tensor.D_BF16)}, LoadC4},
		{"f16 on BF16 converts", LoadF16, []format.NamedRaw{mat(tensor.D_BF16)}, LoadF16},
		{"c16 never short-circuits", LoadC16, []format.NamedRaw{mat(tensor.D_F32)}, LoadC16},
		{"k8 on a Q8_0/Q4_K mix converts", LoadK8, []format.NamedRaw{mat(tensor.D_Q8_0), mat(tensor.D_Q4_K)}, LoadK8},
		{"k8 on any width converts", LoadK8, []format.NamedRaw{format.NamedRaw{Dims: []int64{96, 2}, Dtype: format.Dtype(tensor.D_Q8_0)}}, LoadK8},
		{"k8 on K-quants converts", LoadK8, []format.NamedRaw{mat(tensor.D_Q4_K), norm}, LoadK8},
	}
	for _, c := range cases {
		w := &Weights{tensors: map[string]format.NamedRaw{}}
		for i, tn := range c.tensors {
			w.tensors[fmt.Sprint(i)] = tn
		}
		got, err := resolveLoad(w, c.requested)
		if err != nil || got != c.want {
			t.Errorf("%s: resolveLoad(%q) = %q, %v; want %q", c.name, c.requested, got, err, c.want)
		}
		w.Load = got
		dts := map[format.Dtype]bool{}
		for _, tn := range c.tensors {
			if len(tn.Dims) == 2 {
				dts[tn.Dtype] = true
			}
		}
		if w.Mixed() != (len(dts) > 1) {
			t.Errorf("%s: Mixed() = %v with matrix formats %v", c.name, w.Mixed(), dts)
		}
		if c.requested != "" && c.requested != LoadAuto && !w.Satisfies(c.requested) {
			t.Errorf("%s: weights do not satisfy the %s request", c.name, c.requested)
		}
	}
	for _, bad := range []Load{"as-stored", "codes8", "codes16"} {
		if _, err := resolveLoad(&Weights{}, bad); err == nil {
			t.Errorf("load=%s accepted", bad)
		}
	}
}

// TestLoadK8PerRow: k8 blocks never cross rows, so a 96-wide matrix converts
// row by row.
func TestLoadK8PerRow(t *testing.T) {
	rows, cols := 2, 96
	vals := make([]float32, rows*cols)
	for i := range vals {
		vals[i] = float32(i%17) - 8
	}
	buf := make([]byte, 4*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(v))
	}
	c8, err := tensor.S4Encode("c8", tensor.D_F32, buf, false)
	if err != nil {
		t.Fatal(err)
	}
	raw := format.NamedRaw{Dims: []int64{int64(cols), int64(rows)}, Dtype: format.Dtype(tensor.D_Q8_0), Data: c8}
	got, err := encodeK8Rows(raw, false)
	if err != nil {
		t.Fatal(err)
	}
	// each row decoded and encoded on its own: one short 292-byte block
	src8, err := tensor.NewQuantView(rows, cols, tensor.D_Q8_0, c8)
	if err != nil {
		t.Fatal(err)
	}
	var want []byte
	dec8 := make([]float32, cols)
	for r := 0; r < rows; r++ {
		if err := src8.DecodeRow(r, dec8); err != nil {
			t.Fatal(err)
		}
		row := make([]byte, 4*cols)
		for i, v := range dec8 {
			binary.LittleEndian.PutUint32(row[4*i:], math.Float32bits(v))
		}
		enc, err := tensor.S4Encode("k8", tensor.D_F32, row, false)
		if err != nil {
			t.Fatal(err)
		}
		want = append(want, enc...)
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("k8 conversion: %d bytes, want the per-row encoding's %d", len(got), len(want))
	}
	qv, err := tensor.NewQuantView(rows, cols, tensor.D_S4_K8, got)
	if err != nil {
		t.Fatal(err)
	}
	for r := 0; r < rows; r++ {
		dec := make([]float32, cols)
		if err := qv.DecodeRow(r, dec); err != nil {
			t.Fatal(err)
		}
		if err := src8.DecodeRow(r, dec8); err != nil {
			t.Fatal(err)
		}
		d := math.Float32frombits(binary.LittleEndian.Uint32(got[r*292:]))
		for i := 0; i < cols; i++ {
			if math.Abs(float64(dec[i]-dec8[i])) > float64(d)/2+1e-4 {
				t.Errorf("k8 conversion: row %d element %d decodes %g, source %g (beyond half a scale %g)", r, i, dec[i], dec8[i], d)
			}
		}
	}
}
