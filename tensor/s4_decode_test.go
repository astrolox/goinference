package tensor

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestS4DecodeRowKernelsBitIdentical compares the decode row kernels with the
// reference, bit for bit, for each format with such a kernel, on shapes that
// cover whole groups, tail blocks and remainder rows. Batch 5 adds a four-row
// group and one remainder row. It is a quick form of
// TestS4FastPathsBitIdentical.
func TestS4DecodeRowKernelsBitIdentical(t *testing.T) {
	if len(s4Paths) == 0 {
		t.Skip("no optimised paths on this CPU")
	}
	p, err := NewPool(3)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	r := rand.New(rand.NewPCG(85, 1))
	type shape struct {
		rows, cols, batch int
		scale             float64
	}
	// Q4_K widths are whole super-blocks of 256.
	kq := []shape{{1, 256, 1, 1}, {2, 256, 1, 1}, {3, 768, 1, 1}, {4, 1536, 1, 1}, {5, 256, 1, 1e-3}, {7, 2048, 1, 1},
		{9, 768, 1, 3e4}, {12, 1536, 1, 1}, {13, 2304, 1, 1},
		// 256-wide shapes run on planes with Inf/NaN scales among the finite ones
		// (the cold branches of the scale decode and the NaN-row fix-up)
		{8, 256, 1, 1}, {9, 256, 1, 1},
		// big enough for several chunks per thread
		{600, 256, 1, 1}, {1000, 512, 1, 1}, {450, 768, 5, 1},
		{5, 768, 5, 1}, {9, 1536, 5, 1}}
	// Q5_0 and Q8_0, blocks of 32: 64 is tail blocks only, 288 one group and a
	// tail block, 576 two groups and two tail blocks, 1152 four groups and four.
	bq := []shape{{1, 32, 1, 1}, {3, 64, 1, 1}, {5, 256, 1, 1}, {4, 288, 1, 1}, {9, 576, 1, 1}, {7, 1152, 1, 1}, {6, 576, 1, 1e-3},
		{5, 576, 1, 3e4}, {8, 256, 1, 1}, {9, 256, 1, 1}, {600, 576, 1, 1}, {450, 288, 5, 1}, {5, 576, 5, 1}, {9, 1152, 5, 1}}
	for _, f := range []struct {
		name   string
		dt     Dtype
		shapes []shape
	}{{"Q4_K", D_Q4_K, kq}, {"Q6_K", D_Q6_K, kq}, {"Q5_0", D_Q5_0, bq}, {"Q8_0", D_Q8_0, bq}} {
		for _, shape := range f.shapes {
			x := make([]float32, shape.batch*shape.cols)
			for i := range x {
				x[i] = float32(r.NormFloat64() * 3 * shape.scale)
				if i%41 == 0 {
					x[i] = float32(r.NormFloat64() * 1e-6)
				}
			}
			plane := s4NativePlane
			if shape.cols == 256 && shape.rows >= 8 {
				plane = s4NativePlaneExtremes
			}
			src := plane(t, f.dt, shape.rows, shape.cols)
			served := 0
			for _, pol := range s4RunnablePolicies() {
				if pol.Read != "native" {
					continue
				}
				pol.Load = "native"
				s, err := NewS4Source(src, pol)
				if err != nil {
					t.Fatalf("%s %s: %v", f.name, pol.ShortName(), err)
				}
				for _, e := range s4Paths {
					k := e.serve(s)
					if k == nil {
						continue
					}
					served++
					want := make([]float32, shape.rows*shape.batch)
					werr := s4RefGEMM(p, s, x, want, shape.batch)
					got := make([]float32, len(want))
					gerr := k.gemm(p, s, x, got, shape.batch)
					if (werr == nil) != (gerr == nil) {
						t.Fatalf("%s %s %s order=%s: reference error %v, path error %v", f.name, k.name, pol.ShortName(), pol.order(), werr, gerr)
					}
					for i := range want {
						if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
							t.Fatalf("%s %s %s order=%s (%dx%d b%d): y[%d] = %g (%#x), reference %g (%#x)",
								f.name, k.name, pol.ShortName(), pol.order(), shape.rows, shape.cols, shape.batch, i,
								got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
						}
					}
				}
			}
			if served == 0 {
				t.Fatalf("%s %dx%d b%d: no policy was served", f.name, shape.rows, shape.cols, shape.batch)
			}
			t.Logf("%s %dx%d b%d: %d policy×path combinations", f.name, shape.rows, shape.cols, shape.batch, served)
		}
	}
}
