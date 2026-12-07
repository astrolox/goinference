package sample

import (
	"fmt"
	"math"
	"math/rand/v2"
	"sort"

	"github.com/astrolox/goinference/tensor"
)

// The sampling chain: greedy, or temperature, then top-k, then top-p, with
// one uniform draw per non-greedy step. Ties go to the lowest token id.

// UniformSource draws uniforms in [0,1), one per non-greedy step.
type UniformSource interface {
	Uniform() float64
}

// RandSource returns a seeded ChaCha8 stream as a UniformSource. Each
// uniform is the top 53 bits of one draw, so it is always below 1.
func RandSource(seed [32]byte) UniformSource {
	// Uniform shapes the generator's 64-bit words.
	return chaChaUniform{r: NewSource(seed)}
}

type chaChaUniform struct{ r *rand.ChaCha8 }

func (c chaChaUniform) Uniform() float64 {
	x := c.r.Uint64()
	return float64(x>>11) / float64(1<<53)
}

// CannedUniforms replays a fixed sequence of uniforms.
type CannedUniforms struct {
	seq []float64
	i   int
}

func NewCannedUniforms(seq []float64) *CannedUniforms {
	return &CannedUniforms{seq: append([]float64(nil), seq...)}
}

func (c *CannedUniforms) Uniform() float64 {
	if c.i >= len(c.seq) {
		c.i++ // error on the next exhaustion instead of silent wrap
		return 0
	}
	v := c.seq[c.i]
	c.i++
	return v
}

// Exhausted reports reads beyond the canned sequence.
func (c *CannedUniforms) Exhausted() bool { return c.i > len(c.seq) }

// Chain samples a token: temperature, then top-k, then top-p. A temperature
// of zero or less is greedy.
type Chain struct {
	T float64 // temperature; ≤ 0 = greedy shortcut
	K int     // top-K; 0 = full vocab
	P float64 // nucleus threshold; 0 = top-1 (argmax under the temperature)

	u UniformSource
}

// NewGreedy is the T=0 chain (no uniform consumption ever).
func NewGreedy() *Chain {
	return &Chain{T: 0, K: 0, P: 0}
}

// NewChain validates the parameters and builds the sampler.
func NewChain(t float64, k int, p float64, src UniformSource) (*Chain, error) {
	if t > 0 {
		if k < 0 || p < 0 || p > 1 {
			return nil, fmt.Errorf("sample: invalid chain config (T=%g K=%d P=%g)", t, k, p)
		}
	}
	if t > 0 && src == nil {
		return nil, fmt.Errorf("sample: a non-greedy chain needs a uniform source")
	}
	return &Chain{T: t, K: k, P: p, u: src}, nil
}

// Sample chooses a token from the logits. Greedy consumes no uniforms; every
// other step consumes exactly one.
func (c *Chain) Sample(logits []float32) (int32, error) {
	if len(logits) == 0 {
		return 0, fmt.Errorf("sample: empty logits")
	}
	if c.T <= 0 {
		// greedy: argmax, ties to the lowest id
		return int32(tensor.ArgMax(logits)), nil
	}
	teff := math.Max(c.T, 1.1754943508222875e-38) // FLT_EPSILON, the smallest temperature used

	// top-k, ordered by logit descending then id ascending
	type qe struct {
		id int32
		l  float64
	}
	idx := make([]qe, len(logits))
	for i, v := range logits {
		idx[i] = qe{id: int32(i), l: float64(v)}
	}
	sort.Slice(idx, func(i, j int) bool {
		if idx[i].l != idx[j].l {
			return idx[i].l > idx[j].l
		}
		return idx[i].id < idx[j].id
	})
	k := c.K
	if k <= 0 || k > len(idx) {
		k = len(idx)
	}
	idx = idx[:k]

	// softmax over the top-k set at the temperature
	var m float64 = idx[0].l
	for _, e := range idx {
		if e.l > m {
			m = e.l
		}
	}
	probs := make([]float64, k)
	var sum float64
	for i, e := range idx {
		e2 := math.Exp((e.l - m) / teff)
		probs[i] = e2
		sum += e2
	}
	if sum == 0 {
		return 0, fmt.Errorf("sample: softmax underflow at T=%g K=%d", teff, k)
	}
	for i := range probs {
		probs[i] /= sum
	}

	// nucleus: the smallest prefix with cumulative probability at least P, or
	// the top token when P is 0
	cum := 0.0
	ne := 1
	for i, pc := range probs {
		cum += pc
		if cum >= c.P {
			ne = i + 1
			break
		}
		ne = i + 1
	}
	nucTotal := 0.0
	for i := 0; i < ne; i++ {
		nucTotal += probs[i]
	}
	// the first token whose running total reaches the draw
	u := c.u.Uniform()
	if u < 0 || u >= 1 {
		return 0, fmt.Errorf("sample: uniform out of [0,1): %v", u)
	}
	r := u * nucTotal
	rc := 0.0
	chosen := ne - 1 // floating-point fallback: the nucleus tail
	for i := 0; i < ne; i++ {
		rc += probs[i]
		if rc >= r {
			chosen = i
			break
		}
	}
	return idx[chosen].id, nil
}
