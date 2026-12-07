package tensor

import "fmt"

// ShortConv is a per-channel causal convolution, one position at a time, in
// F32. state holds the last taps−1 input rows, oldest first and zero at the
// start of a sequence; bx is this position's row; w has one row of taps per
// channel. It writes c[d] = Σ_j W[j][d]·w[d][j] over W = [state; bx], summed
// in tap order, and moves bx into the state.
func ShortConv(c, state, bx, w []float32, taps int) error {
	n := len(bx)
	if taps < 2 || len(c) != n || len(state) != (taps-1)*n || len(w) != taps*n {
		return fmt.Errorf("shortconv: taps %d with c %d, state %d, bx %d, w %d", taps, len(c), len(state), n, len(w))
	}
	for d := 0; d < n; d++ {
		row := w[d*taps : (d+1)*taps]
		var sum float32
		for j := 0; j < taps-1; j++ {
			p := state[j*n+d] * row[j]
			sum += p
		}
		p := bx[d] * row[taps-1]
		c[d] = sum + p
	}
	copy(state, state[n:])
	copy(state[(taps-2)*n:], bx)
	return nil
}
