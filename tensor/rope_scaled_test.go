package tensor

import (
	"math"
	"slices"
	"testing"
)

// RoPE with frequency factors: pair r turns by pos·theta^(−2r/dim)/factor[r],
// so a factor of 1e30 leaves it where it was.
func TestRoPEScaledDividesTheFrequency(t *testing.T) {
	const dim, pos, theta = 8, 137, 1e6
	factors := []float32{1, 4, 1e30, 1e30}
	x := make([]float32, 2*dim) // two heads
	for i := range x {
		x[i] = float32(i+1) / 7
	}
	got := slices.Clone(x)
	if err := RoPEScaled(got, dim, pos, theta, RoPEPairedHalves, 1, factors); err != nil {
		t.Fatal(err)
	}
	for off := 0; off < len(x); off += dim {
		for r := 0; r < dim/2; r++ {
			ang := pos * math.Pow(theta, -2*float64(r)/dim) / float64(factors[r])
			a, b := float64(x[off+r]), float64(x[off+dim/2+r])
			wa, wb := a*math.Cos(ang)-b*math.Sin(ang), a*math.Sin(ang)+b*math.Cos(ang)
			if math.Abs(float64(got[off+r])-wa) > 1e-6 || math.Abs(float64(got[off+dim/2+r])-wb) > 1e-6 {
				t.Fatalf("head %d pair %d: (%g, %g), want (%g, %g)", off/dim, r, got[off+r], got[off+dim/2+r], wa, wb)
			}
			if r >= 2 && (got[off+r] != x[off+r] || got[off+dim/2+r] != x[off+dim/2+r]) {
				t.Fatalf("pair %d with factor 1e30 moved", r)
			}
		}
	}
	if err := RoPEScaled(got, dim, pos, theta, RoPEPairedHalves, 1, factors[:2]); err == nil {
		t.Fatal("too few factors accepted")
	}
}
