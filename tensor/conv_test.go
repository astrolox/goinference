package tensor

import (
	"math"
	"math/rand/v2"
	"testing"
)

// The convolution against its definition: c[t][d] = Σ_j
// bx[t−(taps−1)+j][d]·w[d][j], with rows before the start zero, summed in F32
// in tap order.
func TestShortConvMatchesDefinition(t *testing.T) {
	const channels, steps = 13, 9
	for _, taps := range []int{3, 7} {
		r := rand.New(rand.NewPCG(86, uint64(taps)))
		w := make([]float32, channels*taps)
		for i := range w {
			w[i] = float32(r.NormFloat64())
		}
		seq := make([][]float32, steps)
		for s := range seq {
			seq[s] = make([]float32, channels)
			for d := range seq[s] {
				seq[s][d] = float32(r.NormFloat64())
			}
		}
		state := make([]float32, (taps-1)*channels)
		c := make([]float32, channels)
		for s := range seq {
			if err := ShortConv(c, state, seq[s], w, taps); err != nil {
				t.Fatal(err)
			}
			for d := 0; d < channels; d++ {
				var want float32
				for j := 0; j < taps; j++ {
					if row := s - (taps - 1) + j; row >= 0 {
						p := seq[row][d] * w[d*taps+j]
						want += p
					}
				}
				if math.Float32bits(c[d]) != math.Float32bits(want) {
					t.Fatalf("taps %d step %d channel %d: %g, want %g", taps, s, d, c[d], want)
				}
			}
		}
	}
}

func TestShortConvRefusesWrongSizes(t *testing.T) {
	c, bx := make([]float32, 4), make([]float32, 4)
	if err := ShortConv(c, make([]float32, 4), bx, make([]float32, 12), 3); err == nil {
		t.Error("state of one row accepted for 3 taps")
	}
	if err := ShortConv(c, make([]float32, 8), bx, make([]float32, 8), 3); err == nil {
		t.Error("short weight accepted")
	}
}
