package tensor

import (
	"math"
	"math/rand"
	"testing"
)

// Each kernel against a plain reference over awkward inputs, ties included.

func refRMSNorm(x, w []float32, eps float32) []float32 {
	var ss float32
	for _, v := range x {
		ss += v * v
	}
	var out []float32
	rms := float32(float64(1) / math.Sqrt(float64(ss/float32(len(x))+eps)))
	out = make([]float32, len(x))
	for i, v := range x {
		out[i] = v * rms * w[i]
	}
	return out
}

func TestRMSNormVsNaive(t *testing.T) {
	cases := []int{4, 33, 576, 2048}
	for _, n := range cases {
		x := make([]float32, n)
		w := make([]float32, n)
		for i := range x {
			x[i] = float32(i%11-5) * 0.125
			w[i] = float32(1 + i%3)
		}
		want := refRMSNorm(x, w, 1e-5)
		got := make([]float32, n)
		if err := RMSNorm(got, x, w, 1e-5); err != nil {
			t.Fatal(err)
		}
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("n=%d y[%d] = %v, want %v", n, i, got[i], want[i])
			}
		}
	}
	// in-place validity (same slice, documented)
	x := []float32{3, -1, 0.5}
	w := []float32{2, 2, 2}
	want := refRMSNorm(x, w, 1e-5)
	if err := RMSNorm(x, x, w, 1e-5); err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if math.Float32bits(x[i]) != math.Float32bits(want[i]) {
			t.Fatalf("in-place y[%d] = %v, want %v", i, x[i], want[i])
		}
	}
	if err := RMSNorm(make([]float32, 2), make([]float32, 3), make([]float32, 3), 1); err == nil {
		t.Fatal("shape mismatch must error")
	}
}

func TestSiLUGeLUMulAddVsNaive(t *testing.T) {
	x := make([]float32, 65)
	for i := range x {
		x[i] = float32(i-32) * 0.75
	}
	// SiLU naive
	want := make([]float32, len(x))
	for i, v := range x {
		want[i] = float32(float64(v) / (1 + math.Exp(-float64(v))))
	}
	got := make([]float32, len(x))
	if err := SiLU(got, x); err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("silu[%d] = %v, want %v", i, got[i], want[i])
		}
	}
	// GeLU naive (same formula)
	wantG := make([]float32, len(x))
	const c0 = 0.7978845608028654
	for i, v := range x {
		f := float64(v)
		wantG[i] = float32(0.5 * float64(v) * (1 + math.Tanh(c0*(f+0.044715*f*f*f))))
	}
	if err := GeLU(got, x); err != nil {
		t.Fatal(err)
	}
	for i := range wantG {
		if got[i] != wantG[i] {
			t.Fatalf("gelu[%d] = %v, want %v", i, got[i], wantG[i])
		}
	}
	// Mul / Add, including in-place
	a := []float32{1, -2, 0.5, Inf32()}
	b := []float32{2, 0.5, -3, 1}
	wantM := []float32{2, -1, -1.5, Inf32()}
	if err := Mul(a, a, b); err != nil {
		t.Fatal(err)
	}
	for i := range wantM {
		if a[i] != wantM[i] {
			t.Fatalf("mul[%d]=%v want %v", i, a[i], wantM[i])
		}
	}
	if err := Add(b, wantM, b); err != nil {
		t.Fatal(err)
	}
	wantA := []float32{4, -0.5, -4.5, Inf32()}
	for i := range wantA {
		if b[i] != wantA[i] {
			t.Fatalf("add[%d]=%v want %v", i, b[i], wantA[i])
		}
	}
}

func Inf32() float32 { return float32(math.Inf(1)) }

// TestSoftmaxVsNaive covers the max-subtract path, tie scores (equal
// logits → equal probability), and the sum-to-one property.
func TestSoftmaxVsNaive(t *testing.T) {
	cases := [][]float32{
		{0, 0, 0, 0},
		{1e30, 1e30 - 1, -1e30},
		{5, -5, 0, 0},
		{-1e30, -1e30, -1e30},
	}
	for _, s := range cases {
		p := make([]float32, len(s))
		if err := Softmax(p, s); err != nil {
			t.Fatal(err)
		}
		// reference computed in float64
		m := s[0]
		for _, v := range s {
			if v > m {
				m = v
			}
		}
		sum := 0.0
		exps := make([]float32, len(s))
		for i, v := range s {
			e := float32(math.Exp(float64(v - m)))
			exps[i] = e
			sum += float64(e)
		}
		inv := float32(1) / float32(sum)
		tie0, tie1 := p[0], p[1]
		if len(s) >= 2 && s[0] == s[1] {
			// equal scores must give equal probabilities
			if tie0 != tie1 {
				t.Fatalf("tie broken: %v vs %v", tie0, tie1)
			}
		}
		var total float32
		for i := range p {
			p2 := exps[i] * inv
			if p[i] != p2 {
				t.Fatalf("softmax[%d] = %v, want %v", i, p[i], p2)
			}
			total += p[i]
		}
		if total != 1 {
			t.Fatalf("probabilities do not sum to one: %v", total)
		}
	}
}

// TestRoPEConventionsAndPins checks both pairing conventions, partial
// rotation and the dependence on position.
func TestRoPEConventionsAndPins(t *testing.T) {
	const headDim = 8
	const heads = 2
	theta := float32(10000)

	// paired halves: x = [a0..a3*]
	x := []float32{1, 0, 0, 0, 10, 0, 0, 0, 1, 0, 0, 0, 10, 0, 0, 0}
	if err := RoPE(x, headDim, 0, theta, RoPEPairedHalves, 1.0); err != nil {
		t.Fatal(err)
	}
	// pos 0 → angle 0 → unchanged
	if x[0] != 1 || x[4] != 10 {
		t.Fatalf("pos 0 must be identity: %v", x)
	}

	x2 := []float32{1, 0, 0, 0, 10, 0, 0, 0, 1, 0, 0, 0, 10, 0, 0, 0}
	if err := RoPE(x2, headDim, 1, theta, RoPEPairedHalves, 1.0); err != nil {
		t.Fatal(err)
	}
	// (a, b) → (a·c − b·s, a·s + b·c), rounding to f32 at the same steps as the
	// kernel
	angle := float64(1) * math.Pow(1e4, -0) // r=0
	c32, s32 := float32(math.Cos(angle)), float32(math.Sin(angle))
	want0 := float32(1)*c32 - float32(10)*s32
	want4 := float32(1)*s32 + float32(10)*c32
	if x2[0] != want0 || x2[4] != want4 {
		t.Fatalf("paired halves pos1: got %v/%v want %v/%v", x2[0], x2[4], want0, want4)
	}

	// adjacent pairs: x = [a, b, ...] pairs (0,1),(2,3)…
	xa := []float32{1, 0, 0, 0, 0, 0, 0, 0}
	if err := RoPE(xa, headDim, 1, theta, RoPEAdjacentPairs, 1.0); err != nil {
		t.Fatal(err)
	}
	if xa[0] != float32(1)*c32 || xa[1] != float32(1)*s32 {
		t.Fatalf("adjacent pos1: got %v, want (%v, %v)", xa[:2], float32(1)*c32, float32(1)*s32)
	}

	// partial factor: rotate only floor(partial·n) dims
	xp := []float32{1, 0, 0, 0, 10, 0, 0, 0}
	if err := RoPE(xp, headDim, 1, theta, RoPEPairedHalves, 0.5); err != nil {
		t.Fatal(err)
	}
	if xp[0] != want0 {
		t.Fatalf("partial rotate: %v", xp[:2])
	}
	if xp[2] != 0 || xp[6] != 0 {
		t.Fatalf("dims beyond the rotated span must be untouched: %v", xp)
	}

	// one kernel, per-head independence: head 2's pair index restarts
	h2 := []float32{0, 1, 0, 0, 2, 0, 0, 0, 3, 1, 0, 0, 4, 0, 0, 0}
	if err := RoPE(h2, headDim, 1, theta, RoPEPairedHalves, 1.0); err != nil {
		t.Fatal(err)
	}
	want0h2 := float32(3)*c32 - float32(4)*s32
	if h2[8] != want0h2 {
		t.Fatalf("second head must apply the same pair-0 rotation: %v, want %v", h2[8], want0h2)
	}
}

// TestAttentionKernelsVsNaive: scores = scale·q·K_j per (h, j) and the
// weighted V sum vs direct loops over a synthetic cache.
func TestAttentionKernelsVsNaive(t *testing.T) {
	const heads, kvHeads, headDim, rows = 4, 2, 4, 6
	q := make([]float32, heads*headDim)
	for i := range q {
		q[i] = float32(i%9-4) * 0.5
	}
	kc := make([]float32, rows*kvHeads*headDim)
	vc := make([]float32, rows*kvHeads*headDim)
	for i := range kc {
		kc[i] = float32(i%7-3) * 0.25
		vc[i] = float32(i%5-2) * 0.5
	}
	scale := float32(1) / float32(math.Sqrt(float64(headDim)))

	s := make([]float32, heads*rows)
	if err := AttentionScores(q, kc, kvHeads, headDim, scale, s); err != nil {
		t.Fatal(err)
	}
	headsPerKV := heads / kvHeads
	for h := 0; h < heads; h++ {
		kv := h / headsPerKV
		for j := 0; j < rows; j++ {
			want := float32(0)
			for d := 0; d < headDim; d++ {
				want += q[h*headDim+d] * kc[j*kvHeads*headDim+kv*headDim+d]
			}
			want *= scale
			if got := s[h*rows+j]; got != want {
				t.Fatalf("s[%d][%d] = %v, want %v", h, j, got, want)
			}
		}
	}

	p := make([]float32, heads*rows)
	for h := 0; h < heads; h++ {
		if err := Softmax(p[h*rows:(h+1)*rows], s[h*rows:(h+1)*rows]); err != nil {
			t.Fatal(err)
		}
	}
	out := make([]float32, heads*headDim)
	if err := AttentionWeightedV(vc, kvHeads, headDim, p, out); err != nil {
		t.Fatal(err)
	}
	for h := 0; h < heads; h++ {
		kv := h / headsPerKV
		for d := 0; d < headDim; d++ {
			want := float32(0)
			for j := 0; j < rows; j++ {
				want += p[h*rows+j] * vc[j*kvHeads*headDim+kv*headDim+d]
			}
			if got := out[h*headDim+d]; got != want {
				t.Fatalf("out[%d][%d] = %v, want %v", h, d, got, want)
			}
		}
	}

	if err := AttentionScores(q[:hetest()], kc, kvHeads, headDim, scale, s); err == nil {
		t.Fatal("q length not a multiple of headDim must error")
	}
}

func hetest() int { return headDimTest() }

func headDimTest() int { return 3 }

// TestArgMaxTieBreak: ties → lowest id; empty → -1.
func TestArgMaxTieBreak(t *testing.T) {
	if got := ArgMax([]float32{1, 3, 3, 1}); got != 1 {
		t.Fatalf("argmax ties: %d, want lowest id 1", got)
	}
	if got := ArgMax([]float32{0, 0, 1}); got != 2 {
		t.Fatalf("argmax: %d", got)
	}
	if got := ArgMax(nil); got != -1 {
		t.Fatalf("empty argmax: %d", got)
	}
	if got := ArgMax([]float32{3, 3, 3}); got != 0 {
		t.Fatalf("all-tie argmax: %d, want 0", got)
	}
}

// TestAttentionMatchesKernels checks the pooled Attention against
// AttentionScores, Softmax per head and AttentionWeightedV run in turn,
// bit for bit, across thread counts, GQA groupings and cache lengths.
func TestAttentionMatchesKernels(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	const headDim = 8
	for _, threads := range []int{1, 2, 3, 4, 8} {
		pool, err := NewPool(threads)
		if err != nil {
			t.Fatal(err)
		}
		for _, hk := range [][2]int{{1, 1}, {4, 1}, {6, 2}, {9, 3}} {
			heads, kvHeads := hk[0], hk[1]
			for _, rows := range []int{1, 5, 33} {
				q := make([]float32, heads*headDim)
				kc := make([]float32, rows*kvHeads*headDim)
				vc := make([]float32, len(kc))
				for _, v := range [][]float32{q, kc, vc} {
					for i := range v {
						v[i] = rng.Float32()*4 - 2
					}
				}
				want := make([]float32, len(q))
				ws := make([]float32, heads*rows)
				if err := AttentionScores(q, kc, kvHeads, headDim, 0.35, ws); err != nil {
					t.Fatal(err)
				}
				for h := 0; h < heads; h++ {
					Softmax(ws[h*rows:(h+1)*rows], ws[h*rows:(h+1)*rows])
				}
				if err := AttentionWeightedV(vc, kvHeads, headDim, ws, want); err != nil {
					t.Fatal(err)
				}
				got := make([]float32, len(q))
				if err := Attention(pool, q, kc, vc, kvHeads, headDim, 0.35, make([]float32, heads*rows), got); err != nil {
					t.Fatal(err)
				}
				for i := range want {
					if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
						t.Fatalf("threads %d heads %d/%d rows %d: out[%d] = %g, want %g", threads, heads, kvHeads, rows, i, got[i], want[i])
					}
				}
			}
		}
		pool.Close()
	}
}
