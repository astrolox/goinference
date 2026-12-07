//go:build amd64

package tensor

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestS4F16RNE8MatchesScalar checks the eight-lane F16 rounding against the
// scalar one on edges and random bit patterns.
func TestS4F16RNE8MatchesScalar(t *testing.T) {
	vals := []float32{0, float32(math.Copysign(0, -1)), 65504, 65519.99, 65520, 65536, 1e-8, 2.9802322e-08, 5.960464e-08,
		6.1035156e-05, 6.097555e-05, 6.1e-05, float32(math.Inf(1)), float32(math.NaN()), math.MaxFloat32, math.SmallestNonzeroFloat32}
	for _, v := range vals[:len(vals)] {
		vals = append(vals, -v)
	}
	r := rand.New(rand.NewPCG(5, 6))
	for i := 0; i < 4_000_000; i++ {
		vals = append(vals, math.Float32frombits(r.Uint32()))
	}
	for len(vals)%8 != 0 {
		vals = append(vals, 1)
	}
	got := append([]float32(nil), vals...)
	s4F16RNESlice(got)
	for i, v := range vals {
		if want := s4F16RNE(v); math.Float32bits(got[i]) != math.Float32bits(want) {
			t.Fatalf("s4F16Lanes.round(%g = %#x) = %#x, scalar %#x", v, math.Float32bits(v), math.Float32bits(got[i]), math.Float32bits(want))
		}
	}
}

// TestS4DecodeF16RowAllValues checks the vector F16 decode against
// F16ToF32 on every F16 bit pattern.
func TestS4DecodeF16RowAllValues(t *testing.T) {
	row := make([]byte, 2*65536)
	for h := 0; h < 65536; h++ {
		row[2*h], row[2*h+1] = byte(h), byte(h>>8)
	}
	got := make([]float32, 65536)
	s4DecodeF16Row(row, got)
	for h := 0; h < 65536; h++ {
		if want := F16ToF32(uint16(h)); math.Float32bits(got[h]) != math.Float32bits(want) {
			t.Fatalf("F16 %#04x: got %#x, F16ToF32 %#x", h, math.Float32bits(got[h]), math.Float32bits(want))
		}
	}
}
