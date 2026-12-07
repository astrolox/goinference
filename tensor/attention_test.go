package tensor

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestAttentionKernelsBitIdentical: the grouped score sums and the vector
// weighted-V sum give the same bits as the plain loops written out here,
// across head sizes, row counts, head groupings, and with and without the
// vector kernel.
func TestAttentionKernelsBitIdentical(t *testing.T) {
	r := rand.New(rand.NewPCG(85, 7))
	saved := attentionVHeadVec
	defer func() { attentionVHeadVec = saved }()
	pool, err := NewPool(3)
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	for _, hook := range []bool{false, true} {
		attentionVHeadVec = nil
		if hook {
			if saved == nil {
				continue // no vector kernel on this build or CPU
			}
			attentionVHeadVec = saved
		}
		for _, c := range []struct{ heads, kvHeads, headDim int }{
			{9, 3, 64}, {4, 4, 32}, {8, 2, 96}, {6, 3, 128}, {5, 1, 40}, {3, 3, 16}, {2, 1, 160}, {32, 4, 64},
		} {
			for _, rows := range []int{0, 1, 3, 4, 5, 7, 8, 33, 130} {
				stride := c.kvHeads * c.headDim
				q := make([]float32, c.heads*c.headDim)
				kc := make([]float32, rows*stride)
				vc := make([]float32, rows*stride)
				for i := range q {
					q[i] = float32(r.NormFloat64())
				}
				for i := range kc {
					kc[i] = float32(r.NormFloat64())
					vc[i] = float32(r.NormFloat64())
				}
				scale := float32(1 / math.Sqrt(float64(c.headDim)))
				perKV := c.heads / c.kvHeads
				// reference: the plain loops
				wantS := make([]float32, c.heads*rows)
				wantO := make([]float32, c.heads*c.headDim)
				for h := 0; h < c.heads; h++ {
					kv := h / perKV
					for j := 0; j < rows; j++ {
						var acc float32
						for d := 0; d < c.headDim; d++ {
							acc += q[h*c.headDim+d] * kc[j*stride+kv*c.headDim+d]
						}
						wantS[h*rows+j] = scale * acc
					}
				}
				gotS := make([]float32, c.heads*rows)
				if err := AttentionScores(q, kc, c.kvHeads, c.headDim, scale, gotS); err != nil {
					t.Fatal(err)
				}
				for i := range wantS {
					if math.Float32bits(gotS[i]) != math.Float32bits(wantS[i]) {
						t.Fatalf("hook=%v %+v rows=%d: score[%d] = %#x, want %#x", hook, c, rows, i, math.Float32bits(gotS[i]), math.Float32bits(wantS[i]))
					}
				}
				p := make([]float32, c.heads*rows)
				for i := range p {
					p[i] = float32(r.Float64())
				}
				for h := 0; h < c.heads; h++ {
					kv := h / perKV
					for d := 0; d < c.headDim; d++ {
						var acc float32
						for j := 0; j < rows; j++ {
							acc += p[h*rows+j] * vc[j*stride+kv*c.headDim+d]
						}
						wantO[h*c.headDim+d] = acc
					}
				}
				gotO := make([]float32, len(wantO))
				for i := range gotO {
					gotO[i] = float32(math.NaN()) // must be overwritten, not accumulated into
				}
				if err := AttentionWeightedV(vc, c.kvHeads, c.headDim, p, gotO); err != nil {
					t.Fatal(err)
				}
				for i := range wantO {
					if math.Float32bits(gotO[i]) != math.Float32bits(wantO[i]) {
						t.Fatalf("hook=%v %+v rows=%d: out[%d] = %#x, want %#x", hook, c, rows, i, math.Float32bits(gotO[i]), math.Float32bits(wantO[i]))
					}
				}
				// the pooled path (scores, softmax per head, weighted V) must match too
				if rows > 0 {
					s := make([]float32, c.heads*rows)
					out := make([]float32, len(wantO))
					if err := Attention(pool, q, kc, vc, c.kvHeads, c.headDim, scale, s, out); err != nil {
						t.Fatal(err)
					}
					ws := append([]float32(nil), wantS...)
					wo := make([]float32, len(wantO))
					for h := 0; h < c.heads; h++ {
						Softmax(ws[h*rows:(h+1)*rows], ws[h*rows:(h+1)*rows])
						kv := h / perKV
						for d := 0; d < c.headDim; d++ {
							var acc float32
							for j := 0; j < rows; j++ {
								acc += ws[h*rows+j] * vc[j*stride+kv*c.headDim+d]
							}
							wo[h*c.headDim+d] = acc
						}
					}
					for i := range wo {
						if math.Float32bits(out[i]) != math.Float32bits(wo[i]) {
							t.Fatalf("hook=%v %+v rows=%d: Attention out[%d] = %#x, want %#x", hook, c, rows, i, math.Float32bits(out[i]), math.Float32bits(wo[i]))
						}
					}
				}
			}
		}
	}
}
