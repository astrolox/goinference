package tensor

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"testing"
)

// Recorded kernel outputs (testdata/s4_kernel_golden.json): each case holds the
// stored weight bytes, the F32 activations and the F32 outputs, little-endian
// and base64. The reference must match them bit for bit; c8 cases use the F32
// activation scale they were recorded with.
const s4GoldenPath = "testdata/s4_kernel_golden.json"

type s4GoldenCase struct {
	Name        string `json:"name"`
	ShortName   string `json:"short_name"`
	Load        string `json:"load"`
	Read        string `json:"read"`
	Products    string `json:"products"`
	Accumulator string `json:"accumulator"`
	Output      string `json:"output"`
	Dtype       string `json:"dtype"`
	Source      string `json:"source"`
	EncodedFrom string `json:"encoded_from,omitempty"`
	Rows        int    `json:"rows"`
	Cols        int    `json:"cols"`
	Batch       int    `json:"batch"`
	Kernel      string `json:"kernel"`
	Weights     string `json:"weights"`
	X           string `json:"x"`
	Y           string `json:"y"`
}

type s4GoldenFile struct {
	Note  string         `json:"note"`
	Cases []s4GoldenCase `json:"cases"`
}

var s4GoldenDtype = map[string]Dtype{"F32": D_F32, "F16": D_F16, "BF16": D_BF16, "Q8_0": D_Q8_0, "S4_Q16_0": D_S4_Q16_0}

// s4RecordedValue maps the recording's setting values to current ones.
var s4RecordedValue = map[string]string{
	"native": "native", "f32": "f32", "codes8": "c8", "codes16": "c16",
	"int8": "i8", "int16": "i16", "int32": "i32", "int64": "i64",
}

// s4RecordedPolicy is a recorded combination as a policy.
func s4RecordedPolicy(load, read, products, accumulator, output string) S4Policy {
	return S4Policy{Load: s4RecordedValue[load], Read: s4RecordedValue[read], Products: s4RecordedValue[products],
		Accumulator: s4RecordedValue[accumulator], Output: output, Rounding: RoundNearestEven,
		Overflow: OverflowSaturate, Order: OrderElement}
}

func f32Bytes(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
	}
	return b
}

func bytesF32(b []byte) []float32 {
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return v
}

func mustB64(t *testing.T, s string) []byte {
	t.Helper()
	b, err := base64.StdEncoding.DecodeString(s)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func s4GoldenRun(t *testing.T, p *Pool, c s4GoldenCase, policy S4Policy) []float32 {
	t.Helper()
	wb := mustB64(t, c.Weights)
	var src WeightSource
	var err error
	if c.Source == "f32source" {
		src, err = NewF32Source(c.Rows, c.Cols, bytesF32(wb))
	} else {
		src, err = NewQuantView(c.Rows, c.Cols, s4GoldenDtype[c.Dtype], wb)
	}
	if err != nil {
		t.Fatal(err)
	}
	x := bytesF32(mustB64(t, c.X))
	y := make([]float32, c.Rows*c.Batch)
	if c.Kernel == "GEMV" {
		xt, _ := NewTensorFrom(x, c.Cols)
		yt, _ := NewTensorFrom(y, c.Rows)
		err = GEMVS4(p, src, xt, yt, policy)
	} else {
		xt, _ := NewTensorFrom(x, c.Batch, c.Cols)
		yt, _ := NewTensorFrom(y, c.Rows, c.Batch)
		err = GEMMS4(p, src, xt, yt, policy)
	}
	if err != nil {
		t.Fatalf("%s %s: %v", c.Name, c.Dtype, err)
	}
	return y
}

func TestS4KernelGolden(t *testing.T) {
	b, err := os.ReadFile(s4GoldenPath)
	if err != nil {
		t.Fatal(err)
	}
	var g s4GoldenFile
	if err := json.Unmarshal(b, &g); err != nil {
		t.Fatal(err)
	}
	if len(g.Cases) != 48 {
		t.Fatalf("golden has %d cases, want 48", len(g.Cases))
	}
	p, err := NewPool(2)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	f16Differ, f16Cases := 0, 0
	for i, c := range g.Cases {
		policy := s4RecordedPolicy(c.Load, c.Read, c.Products, c.Accumulator, c.Output)
		if policy.ShortName() != c.ShortName {
			t.Fatalf("case %d: short name %s, golden %s", i, policy.ShortName(), c.ShortName)
		}
		run := policy
		if policy.Read == "c8" {
			run = policy.WithF32ActivationScale()
		}
		got := s4GoldenRun(t, p, c, run)
		want := bytesF32(mustB64(t, c.Y))
		for j := range want {
			if math.Float32bits(got[j]) != math.Float32bits(want[j]) {
				t.Errorf("case %d (%s, %s %s, %dx%d b%d %s): y[%d] = %g, golden %g", i, c.Name, c.Dtype, c.EncodedFrom, c.Rows, c.Cols, c.Batch, c.Kernel, j, got[j], want[j])
			}
		}
		if policy.Read == "c8" {
			// With the F16 activation scale: reported only.
			design := s4GoldenRun(t, p, c, policy)
			f16Cases++
			for j := range want {
				if math.Float32bits(design[j]) != math.Float32bits(want[j]) {
					f16Differ++
					break
				}
			}
		}
	}
	t.Logf("c8 cases with the F16 activation scale: %d of %d differ from the recording (which used an F32 scale)", f16Differ, f16Cases)
}
