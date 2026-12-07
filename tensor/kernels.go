package tensor

import (
	"fmt"
	"math"
)

// The vector kernels other than the matrix products. They are F32,
// single-threaded and have one fixed order of operations each.

// RMSNorm computes y[i] = x[i]·w[i]/sqrt(mean(x²) + eps). y may be x.
func RMSNorm(y, x, w []float32, eps float32) error {
	if len(x) != len(w) || (len(y) != 0 && len(y) != len(x)) {
		return fmt.Errorf("rmsnorm: x has %d, w %d, want equal (y %d)", len(x), len(w), len(y))
	}
	var ss float32
	for _, v := range x {
		ss += v * v
	}
	rms := float32(1.0 / math.Sqrt(float64(ss/float32(len(x))+eps)))
	for i := range x {
		y[i] = x[i] * rms * w[i]
	}
	return nil
}

// SiLU computes y = x·σ(x) elementwise. y may be x.
func SiLU(y, x []float32) error {
	if len(y) != len(x) {
		return fmt.Errorf("silu: length mismatch %d vs %d", len(y), len(x))
	}
	for i, v := range x {
		y[i] = float32(float64(v) / (1 + math.Exp(-float64(v))))
	}
	return nil
}

// GeLU computes the tanh approximation of gelu(x) elementwise.
func GeLU(y, x []float32) error {
	if len(y) != len(x) {
		return fmt.Errorf("gelu: length mismatch %d vs %d", len(y), len(x))
	}
	const c0 = 0.7978845608028654 // sqrt(2/π)
	for i, v := range x {
		f := float64(v)
		y[i] = float32(0.5 * float64(v) * (1 + math.Tanh(c0*(f+0.044715*f*f*f))))
	}
	return nil
}

// Mul computes y = x1 ⊙ x2 elementwise (in-place valid).
func Mul(y, x1, x2 []float32) error {
	if len(x1) != len(x2) || len(y) != len(x1) {
		return fmt.Errorf("mul: length mismatch %d/%d/%d", len(y), len(x1), len(x2))
	}
	for i := range x1 {
		y[i] = x1[i] * x2[i]
	}
	return nil
}

// Add computes y = x1 + x2 elementwise (in-place valid): the residual path.
func Add(y, x1, x2 []float32) error {
	if len(x1) != len(x2) || len(y) != len(x1) {
		return fmt.Errorf("add: length mismatch %d/%d/%d", len(y), len(x1), len(x2))
	}
	for i := range x1 {
		y[i] = x1[i] + x2[i]
	}
	return nil
}

// Softcap computes y = tanh(y/c)·c elementwise.
func Softcap(y []float32, c float64) error {
	for i, v := range y {
		y[i] = float32(math.Tanh(float64(v)/c) * c)
	}
	return nil
}

// Softmax computes p = softmax(s), subtracting the maximum first. p may be s.
func Softmax(p, s []float32) error {
	if len(p) != len(s) {
		return fmt.Errorf("softmax: length mismatch %d vs %d", len(p), len(s))
	}
	var m float32 = float32(math.Inf(-1))
	for _, v := range s {
		if v > m {
			m = v
		}
	}
	var sum float32
	for i, v := range s {
		p[i] = float32(math.Exp(float64(v - m)))
		sum += p[i]
	}
	inv := 1 / sum
	for i := range p {
		p[i] *= inv
	}
	return nil
}

// RoPEMode selects which values RoPE pairs.
type RoPEMode int

const (
	// RoPEPairedHalves pairs (r, r+n/2).
	RoPEPairedHalves RoPEMode = iota
	// RoPEAdjacentPairs pairs (2r, 2r+1).
	RoPEAdjacentPairs
)

// RoPE rotates each head of x by position pos. The first floor(partial·
// headDim) values of a head are rotated; a count that does not fit the
// pairing is an error.
func RoPE(x []float32, headDim int, pos int, theta float32, mode RoPEMode, partial float64) error {
	return RoPEScaled(x, headDim, pos, theta, mode, partial, nil)
}

// RoPEScaled is RoPE with a factor per pair that divides the pair's
// frequency; nil means all 1.
func RoPEScaled(x []float32, headDim int, pos int, theta float32, mode RoPEMode, partial float64, factors []float32) error {
	if headDim <= 0 || len(x)%headDim != 0 {
		return fmt.Errorf("rope: x length %d is not a multiple of headDim %d", len(x), headDim)
	}
	nRot := int(float64(partial) * float64(headDim))
	if nRot < 0 || nRot > headDim || (mode == RoPEPairedHalves && nRot%2 != 0) {
		return fmt.Errorf("rope: partial factor %g rotates an unusable dim count %d", partial, nRot)
	}
	// per head: n = headDim rotated span; pair index r ∈ [0, nRot/2)
	half := headDim / 2
	rotPairs := nRot / 2
	if factors != nil && len(factors) < rotPairs {
		return fmt.Errorf("rope: %d frequency factors for %d pairs", len(factors), rotPairs)
	}
	// Each pair index's angle is the same in every head: compute it once.
	for r := 0; r < rotPairs; r++ {
		angle := float64(pos) * math.Pow(float64(theta), -2*float64(r)/float64(headDim))
		if factors != nil {
			angle /= float64(factors[r])
		}
		c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
		for off := 0; off < len(x); off += headDim {
			var a, b int
			switch mode {
			case RoPEPairedHalves:
				a, b = off+r, off+half+r
			default: // adjacent pairs
				a, b = off+2*r, off+2*r+1
			}
			xa, xb := x[a], x[b]
			x[a] = xa*c - xb*s
			x[b] = xa*s + xb*c
		}
	}
	return nil
}

// The key/value cache is rows of [kvHeads × headDim] contiguous floats.

// AttentionScores computes s[h][j] = scale · q[h]·K[j][kv(h)] over cache rows
// 0..nRows−1, where head h reads KV head h/headsPerKV. s is [heads × nRows].
func AttentionScores(q []float32, kcache []float32, kvHeads, headDim int, scale float32, s []float32) error {
	heads := len(q) / headDim
	if len(q)%headDim != 0 || heads <= 0 {
		return fmt.Errorf("attention scores: q %d is not heads×headDim %d", len(q), headDim)
	}
	if len(s) != heads*(len(kcache)/(kvHeads*headDim)) {
		return fmt.Errorf("attention scores: s %d, want heads×rows %d", len(s), heads*(len(kcache)/(kvHeads*headDim)))
	}
	rows := len(kcache) / (kvHeads * headDim)
	headsPerKV := heads / kvHeads
	if kvHeads > heads {
		return fmt.Errorf("attention scores: kvHeads %d exceeds heads %d", kvHeads, heads)
	}

	for h := 0; h < heads; h++ {
		attentionScoresHead(h, q, kcache, kvHeads, headDim, headsPerKV, rows, scale, s)
	}
	return nil
}

// attentionScoresHead is AttentionScores for head h. Four cache rows are
// accumulated side by side, each still a sequential sum over d, so the bits
// are those of one row at a time.
func attentionScoresHead(h int, q, kcache []float32, kvHeads, headDim, headsPerKV, rows int, scale float32, s []float32) {
	kv := h / headsPerKV
	qh := q[h*headDim : (h+1)*headDim]
	stride := kvHeads * headDim
	sh := s[h*rows : (h+1)*rows]
	j := 0
	for ; j+4 <= rows; j += 4 {
		b := j*stride + kv*headDim
		k0 := kcache[b : b+headDim]
		k1 := kcache[b+stride : b+stride+headDim]
		k2 := kcache[b+2*stride : b+2*stride+headDim]
		k3 := kcache[b+3*stride : b+3*stride+headDim]
		k0, k1, k2, k3 = k0[:len(qh)], k1[:len(qh)], k2[:len(qh)], k3[:len(qh)]
		var a0, a1, a2, a3 float32
		for d, qd := range qh {
			a0 += qd * k0[d]
			a1 += qd * k1[d]
			a2 += qd * k2[d]
			a3 += qd * k3[d]
		}
		sh[j], sh[j+1], sh[j+2], sh[j+3] = scale*a0, scale*a1, scale*a2, scale*a3
	}
	for ; j < rows; j++ {
		var acc float32
		kj := kcache[j*stride+kv*headDim : j*stride+(kv+1)*headDim]
		kj = kj[:len(qh)]
		for d, qd := range qh {
			acc += qd * kj[d]
		}
		sh[j] = scale * acc
	}
}

// AttentionWeightedV computes out[h] = Σ_j p[h][j]·V[j][kv(h)], summing in
// ascending j.
func AttentionWeightedV(vcache []float32, kvHeads, headDim int, p []float32, out []float32) error {
	rows := len(vcache) / (kvHeads * headDim)
	heads := len(out) / headDim
	if len(p) != heads*rows {
		return fmt.Errorf("weighted v: p %d, want heads×rows %d", len(p), heads*rows)
	}
	headsPerKV := heads / kvHeads
	for h := 0; h < heads; h++ {
		attentionWeightedVHead(h, vcache, kvHeads, headDim, headsPerKV, rows, p, out)
	}
	return nil
}

// attentionVHeadVec, when set (an AVX2 build), computes the head's
// weighted V sum for the leading whole 32-float blocks of headDim and
// returns how many floats it did (0 = none). Each output element is still
// the ascending-j sum of p[j]·V[j][d] with a separate multiply and add, so
// vectorising across d cannot change a bit; the caller finishes the rest.
var attentionVHeadVec func(oh []float32, vcache []float32, kvOff, stride, rows int, p []float32) int

// attentionWeightedVHead is AttentionWeightedV for head h alone.
func attentionWeightedVHead(h int, vcache []float32, kvHeads, headDim, headsPerKV, rows int, p, out []float32) {
	kv := h / headsPerKV
	oh := out[h*headDim : (h+1)*headDim]
	stride := kvHeads * headDim
	done := 0
	if attentionVHeadVec != nil && rows > 0 {
		done = attentionVHeadVec(oh, vcache, kv*headDim, stride, rows, p[h*rows:(h+1)*rows])
	}
	for d := done; d < headDim; d++ {
		oh[d] = 0
	}
	if done == headDim {
		return
	}
	for j := 0; j < rows; j++ {
		w := p[h*rows+j]
		vj := vcache[j*stride+kv*headDim : j*stride+(kv+1)*headDim]
		for d := done; d < headDim; d++ {
			oh[d] += w * vj[d]
		}
	}
}

// Attention runs AttentionScores, a Softmax per head and
// AttentionWeightedV with the heads split across the pool: each head's
// operations are exactly those three kernels', in the same order, so the
// result is identical to running them one after another. s is the
// [heads × rows] score scratch; out is heads × headDim.
func Attention(pool *Pool, q, kcache, vcache []float32, kvHeads, headDim int, scale float32, s, out []float32) error {
	if headDim <= 0 || kvHeads <= 0 {
		return fmt.Errorf("attention: headDim %d and kvHeads %d must be positive", headDim, kvHeads)
	}
	heads := len(q) / headDim
	if len(q)%headDim != 0 || heads <= 0 || kvHeads > heads {
		return fmt.Errorf("attention: q %d is not heads×headDim %d with %d KV heads", len(q), headDim, kvHeads)
	}
	rows := len(kcache) / (kvHeads * headDim)
	if len(s) != heads*rows || len(vcache) != len(kcache) || len(out) != len(q) {
		return fmt.Errorf("attention: scores %d, want heads×rows %d (V %d, K %d, out %d)", len(s), heads*rows, len(vcache), len(kcache), len(out))
	}
	headsPerKV := heads / kvHeads
	pool.Range(heads, func(h0, h1 int) {
		for h := h0; h < h1; h++ {
			attentionScoresHead(h, q, kcache, kvHeads, headDim, headsPerKV, rows, scale, s)
			Softmax(s[h*rows:(h+1)*rows], s[h*rows:(h+1)*rows])
			attentionWeightedVHead(h, vcache, kvHeads, headDim, headsPerKV, rows, s, out)
		}
	})
	return nil
}

// ArgMax returns the index of the largest value, the lowest on ties.
func ArgMax(v []float32) int {
	if len(v) == 0 {
		return -1
	}
	best := 0
	for i := 1; i < len(v); i++ {
		// Strictly greater keeps the lowest id on ties. NaN never wins; -1 means no
		// value did.
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}
