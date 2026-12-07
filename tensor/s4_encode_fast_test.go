package tensor

import (
	"math"
	"math/rand"
	"reflect"
	"testing"
)

// TestS4EncodeRNEMatchesReference compares the fast activation encoder with
// the reference, bit for bit, over random magnitudes, exact ties, zero
// blocks, subnormals, extreme scales and non-finite values, which it must
// hand back to the reference.
func TestS4EncodeRNEMatchesReference(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	const n = 32 * 8
	block := func(kind int) []float32 {
		x := make([]float32, 32)
		mag := float32(math.Pow(10, float64(rng.Intn(12)-6)))
		for i := range x {
			x[i] = (rng.Float32()*2 - 1) * mag
		}
		switch kind {
		case 1: // zeros, with signed zeros
			for i := range x {
				x[i] = float32(math.Copysign(0, float64(rng.Intn(2)*2-1)))
			}
		case 2: // ties: x = (k + 0.5) · amax/127 for amax a power of two
			for i := range x {
				x[i] = float32(rng.Intn(254)-127) + 0.5
			}
			x[0] = 127
		case 3: // subnormal and tiny values (scales underflow F16)
			for i := range x {
				x[i] = math.Float32frombits(uint32(rng.Intn(1 << 23)))
			}
		case 4: // scale overflows F16 (amax/127 > 65504)
			x[rng.Intn(32)] = 3e38
		case 5: // repeated largest magnitude, both signs (c4 keeps the first)
			x[3], x[9] = -2*mag, 2*mag
		case 6: // small integers: ties under c4's scale
			for i := range x {
				x[i] = float32(rng.Intn(17) - 8)
			}
		}
		return x
	}
	for _, read := range []string{"f32", "c4", "c8", "c16", "k8"} {
		for trial := 0; trial < 2000; trial++ {
			x := make([]float32, 0, n)
			for b := 0; b < n/32; b++ {
				x = append(x, block(rng.Intn(8))...)
			}
			bad := trial%50 == 0 && read != "f32" // f32 carries non-finite values through
			if bad {
				x[rng.Intn(n)] = []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))}[trial/50%3]
			}
			want := newS4Operand(read, n, false)
			werr := want.encode(x, false, false)
			got := newS4Operand(read, n, false)
			ok := s4EncodeRNE(got, x)
			if bad {
				if ok || werr == nil {
					t.Fatalf("%s: non-finite input: fast ok=%v, reference err=%v", read, ok, werr)
				}
				continue
			}
			if !ok || werr != nil {
				t.Fatalf("%s: fast ok=%v, reference err=%v", read, ok, werr)
			}
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("%s trial %d: fast encoding differs from the reference", read, trial)
			}
		}
	}
	if s4EncodeRNE(newS4Operand("f16", 32, false), make([]float32, 32)) {
		t.Fatal("f16 must go to the reference encoder")
	}
	// k8 takes any width, so short final blocks must match too.
	for _, n := range []int{1, 15, 16, 17, 96, 255, 256, 257, 300, 576} {
		for trial := 0; trial < 200; trial++ {
			x := make([]float32, n)
			mag := float32(math.Pow(10, float64(rng.Intn(12)-6)))
			for i := range x {
				x[i] = (rng.Float32()*2 - 1) * mag
			}
			if trial%10 == 0 {
				for i := range x {
					x[i] = 0
				}
			}
			if trial%17 == 0 {
				x[rng.Intn(n)] = 3e38
			}
			if trial%23 == 0 {
				// subnormals throughout: amax/127 underflows F32 to 0,
				// so the d == 0 branch runs (the block codes as zeros)
				for i := range x {
					x[i] = math.Float32frombits(uint32(rng.Intn(0x00800000)))
				}
			}
			want := newS4Operand("k8", n, false)
			werr := want.encode(x, false, false)
			got := newS4Operand("k8", n, false)
			ok := s4EncodeRNE(got, x)
			if werr != nil || !ok {
				t.Fatalf("k8 n=%d trial %d: fast ok=%v, reference err=%v", n, trial, ok, werr)
			}
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("k8 n=%d trial %d: fast encoding differs from the reference", n, trial)
			}
		}
	}
}
