package tensor

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"strings"
	"testing"
)

// s4FastPlanes builds one plane per memory type from vals, plus planes
// that reach the edges the encoders never produce: a Q8_0 file holding
// −128 codes, BF16 (decoded through the format's decoder), and a Q8_0
// block whose scale is infinite.
func s4FastPlanes(t *testing.T, rows, cols int, vals []float32, extremes bool) map[string]WeightSource {
	t.Helper()
	plane := s4NativePlane
	if extremes {
		// one shape uses scales that include Inf and NaN
		plane = s4NativePlaneExtremes
	}
	planes := map[string]WeightSource{}
	for _, mem := range []string{"f32", "f16", "c4", "c8", "c16"} {
		planes[mem] = s4Plane(t, mem, rows, cols, vals)
	}
	planes["q5_0"] = plane(t, D_Q5_0, rows, cols)
	planes["q4_1"] = plane(t, D_Q4_1, rows, cols)
	planes["q5_1"] = plane(t, D_Q5_1, rows, cols)
	if cols%256 == 0 {
		planes["q4_k"] = plane(t, D_Q4_K, rows, cols)
		planes["q6_k"] = plane(t, D_Q6_K, rows, cols)
		planes["q5_k"] = plane(t, D_Q5_K, rows, cols)
		planes["q2_k"] = plane(t, D_Q2_K, rows, cols)
		planes["q3_k"] = plane(t, D_Q3_K, rows, cols)
	}
	q, err := NewQuantView(rows, cols, D_F32, f32Bytes(vals))
	if err != nil {
		t.Fatal(err)
	}
	planes["f32-mapped"] = q
	bf := make([]byte, 2*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint16(bf[2*i:], uint16(math.Float32bits(v)>>16))
	}
	if planes["bf16"], err = NewQuantView(rows, cols, D_BF16, bf); err != nil {
		t.Fatal(err)
	}
	c8 := append([]byte(nil), planes["c8"].(QuantView).bytes...)
	for b := 0; b < len(c8)/34; b += 2 {
		c8[b*34+2+b%32] = 0x80 // a −128 code
	}
	if planes["c8-min"], err = NewQuantView(rows, cols, D_Q8_0, c8); err != nil {
		t.Fatal(err)
	}
	inf := append([]byte(nil), planes["c8"].(QuantView).bytes...)
	binary.LittleEndian.PutUint16(inf[34:], 0x7c00)
	if planes["c8-inf"], err = NewQuantView(rows, cols, D_Q8_0, inf); err != nil {
		t.Fatal(err)
	}
	return planes
}

func s4FastLoad(mem string, src WeightSource) string {
	if _, ok := src.(F32Source); ok {
		return "f32"
	}
	return "native"
}

// TestS4FastPathsBitIdentical runs every optimised path on every combination
// and memory type it serves, and requires the reference's result bit for bit.
func TestS4FastPathsBitIdentical(t *testing.T) {
	if len(s4Paths) == 0 {
		t.Skip("no optimised paths on this CPU")
	}
	p, err := NewPool(3)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	r := rand.New(rand.NewPCG(82, 1))
	for _, shape := range []struct {
		rows, cols, batch int
		scale             float64
	}{{5, 64, 1, 1}, {24, 64, 1, 2}, {4, 96, 3, 4}, {3, 160, 2, 1e-3}, {3, 64, 2, 3e4}, {9, 320, 1, 1}, {3, 288, 2, 1}, {2, 256, 1, 1},
		// K-quant shapes with several super-blocks and batches above 1; 768, 1536 and
		// 2048 are real widths.
		{3, 768, 2, 1}, {2, 1536, 1, 1}, {2, 2048, 1, 1},
		// 2304 is nine super-blocks, so lanes order wraps; 12 rows on 3 workers
		// splits rows across chunks.
		{4, 2304, 3, 1}, {12, 256, 3, 1},
		// Four-row batch groups on K-quant widths, with and without remainder rows.
		{4, 768, 4, 1}, {6, 1536, 5, 1}, {12, 256, 7, 1}, {3, 768, 9, 1},
		// 32-block widths past a group of eight blocks: 288 is 8+1 blocks and 576 is
		// 16+2.
		{3, 288, 5, 1}, {2, 576, 9, 1},
		// F32 row groups: 41 = 32 + 8 + 1 and 13 = 8 + 4 + 1.
		{2, 96, 41, 1}, {3, 160, 13, 1}} {
		n := shape.rows * shape.cols
		extremes := shape.cols == 256 && shape.batch == 1
		vals := make([]float32, n)
		for i := range vals {
			vals[i] = float32(r.NormFloat64() * shape.scale)
			if i%37 == 0 {
				vals[i] = 0
			}
		}
		for i := 0; i < 32; i++ {
			vals[i] = 0 // a zero block
		}
		x := make([]float32, shape.batch*shape.cols)
		for i := range x {
			x[i] = float32(r.NormFloat64() * 3 * shape.scale)
			if i%41 == 0 {
				x[i] = float32(r.NormFloat64() * 1e-6)
			}
		}
		planes := s4FastPlanes(t, shape.rows, shape.cols, vals, extremes)
		served := map[string]int{}
		for _, pol := range s4RunnablePolicies() {
			for mem, src := range planes {
				pol := pol
				if pol.Read == "native" && mem == "bf16" {
					continue // bf16 is refused by S4
				}
				pol.Load = s4FastLoad(mem, src)
				for _, shim := range []bool{false, true} {
					if shim && pol.Read != "c8" {
						continue
					}
					if shim {
						pol = pol.WithF32ActivationScale()
					}
					s, err := NewS4Source(src, pol)
					if err != nil {
						t.Fatalf("%s on %s: %v", pol.ShortName(), mem, err)
					}
					want := make([]float32, shape.rows*shape.batch)
					werr := s4RefGEMM(p, s, x, want, shape.batch)
					for _, e := range s4Paths {
						k := e.serve(s)
						if k == nil {
							continue
						}
						served[k.name]++
						got := make([]float32, len(want))
						gerr := k.gemm(p, s, x, got, shape.batch)
						if (werr == nil) != (gerr == nil) {
							t.Fatalf("%s %s order=%s on %s: reference error %v, path error %v", k.name, pol.ShortName(), pol.order(), mem, werr, gerr)
						}
						for i := range want {
							if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
								t.Fatalf("%s %s order=%s on %s (%dx%d b%d, shim %v): y[%d] = %g (%#x), reference %g (%#x)",
									k.name, pol.ShortName(), pol.order(), mem, shape.rows, shape.cols, shape.batch, shim, i,
									got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
							}
						}
					}
				}
			}
		}
		t.Logf("%dx%d b%d: combinations served per path: %v", shape.rows, shape.cols, shape.batch, served)
	}
}

// TestS4F16RNEMatchesReference checks the fast F16 rounding against the
// reference's on edges and random bit patterns.
func TestS4F16RNEMatchesReference(t *testing.T) {
	check := func(v float32) {
		want := float32(s4WireF(float64(v), kF16, false))
		if want != want {
			want = F16ToF32(0x7e00)
		}
		got := s4F16RNE(v)
		if math.Float32bits(got) != math.Float32bits(want) {
			t.Fatalf("s4F16RNE(%g = %#x) = %#x, reference %#x", v, math.Float32bits(v), math.Float32bits(got), math.Float32bits(want))
		}
	}
	for _, v := range []float32{0, float32(math.Copysign(0, -1)), 65504, 65519.99, 65520, 65536, 1e-8, 2.9802322e-08, 5.960464e-08, 6.1035156e-05, 6.097555e-05, float32(math.Inf(1)), float32(math.Inf(-1))} {
		check(v)
		check(-v)
	}
	r := rand.New(rand.NewPCG(3, 4))
	for i := 0; i < 2_000_000; i++ {
		v := math.Float32frombits(r.Uint32())
		if v != v {
			continue
		}
		check(v)
	}
}

// TestS4ReferenceFlag: a policy forced onto the reference selects no
// optimised path and gives the same bits.
func TestS4ReferenceFlag(t *testing.T) {
	vals := make([]float32, 4*64)
	for i := range vals {
		vals[i] = float32(i%13) - 6
	}
	src := s4Plane(t, "c8", 4, 64, vals)
	pol := s4P("c8", "i16", "i32", "f32")
	pol.Load = "c8"
	s, err := NewS4Source(src, pol)
	if err != nil {
		t.Fatal(err)
	}
	if s4Select(s) == nil {
		t.Skip("no optimised path for c8 on this CPU")
	}
	ref := pol.WithReference()
	s.policy = ref
	if s4Select(s) != nil {
		t.Fatal("WithReference still selects an optimised path")
	}
	if d := ref.Description(src); !strings.Contains(d, "path=reference") || !strings.Contains(d, "forced") {
		t.Fatalf("reference description: %s", d)
	}
	if d := pol.Description(src); strings.Contains(d, "path=reference") {
		t.Fatalf("default description: %s", d)
	}
	p, _ := NewPool(2)
	defer p.Close()
	x := make([]float32, 64)
	for i := range x {
		x[i] = float32(i%7) / 3
	}
	a, b := s4Gemv(t, p, src, x, pol), s4Gemv(t, p, src, x, ref)
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			t.Fatalf("y[%d]: fast %g, reference %g", i, a[i], b[i])
		}
	}
}
