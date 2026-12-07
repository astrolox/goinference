package tensor

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
)

// TestGEMVS4MultiMatchesGEMVS4 checks GEMVS4Multi (one parallel section
// over several matrices sharing x, with x encoded once) against GEMVS4
// per matrix, bit for bit: on optimised paths and on the reference (no
// path, run in turn), with row counts that make the pool's chunks
// straddle matrices, across thread counts.
func TestGEMVS4MultiMatchesGEMVS4(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	const cols = 96
	q8 := func(rows int) WeightSource {
		data := make([]byte, rows*cols/32*34)
		for b := 0; b < len(data)/34; b++ {
			binary.LittleEndian.PutUint16(data[b*34:], f32ToF16RNE(rng.Float32()*0.1+1e-3))
			for i := 0; i < 32; i++ {
				data[b*34+2+i] = byte(rng.Intn(255) - 127)
			}
		}
		v, err := NewQuantView(rows, cols, D_Q8_0, data)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	srcs := []WeightSource{q8(13), q8(5), q8(7)}
	x, _ := NewTensor(cols)
	for i := range x.Data {
		x.Data[i] = rng.Float32()*4 - 2
	}
	base := S4Policy{Load: "native", Output: "f32", Rounding: RoundNearestEven, Overflow: OverflowSaturate, Order: OrderElement}
	var pols []S4Policy
	for _, c := range [][3]string{{"c8", "i16", "i32"}, {"c8", "i8", "i32"}, {"f32", "f32", "f32"}, {"c16", "i32", "i64"}} {
		p := base
		p.Read, p.Products, p.Accumulator = c[0], c[1], c[2]
		pols = append(pols, p, p.WithReference())
	}
	for _, threads := range []int{1, 3, 4} {
		pool, err := NewPool(threads)
		if err != nil {
			t.Fatal(err)
		}
		for _, pol := range pols {
			var want, got []*Tensor
			for _, src := range srcs {
				w, _ := NewTensor(src.Rows())
				if err := GEMVS4(pool, src, x, w, pol); err != nil {
					t.Fatal(err)
				}
				g, _ := NewTensor(src.Rows())
				want, got = append(want, w), append(got, g)
			}
			if err := GEMVS4Multi(pool, srcs, x, got, pol); err != nil {
				t.Fatal(err)
			}
			for m := range want {
				for i := range want[m].Data {
					if math.Float32bits(got[m].Data[i]) != math.Float32bits(want[m].Data[i]) {
						t.Fatalf("threads %d %s (%s): matrix %d y[%d] = %g, GEMVS4 %g", threads, pol.ShortName(), S4PathReport(srcs[0], pol), m, i, got[m].Data[i], want[m].Data[i])
					}
				}
			}
		}
		pool.Close()
	}
	// A shape mismatch in any matrix is an error.
	bad, _ := NewTensor(4)
	if err := GEMVS4Multi(nil, srcs[:1], x, []*Tensor{bad}, pols[0]); err == nil {
		t.Fatal("shape mismatch not reported")
	}
}
