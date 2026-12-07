package engine

// The convolution mixer and the other parts of the forward pass that only
// some model architectures use.

import (
	"fmt"
	"math"

	"github.com/astrolox/goinference/model"
	"github.com/astrolox/goinference/tensor"
)

// convLayer is one CausalConv layer's planes and its history.
type convLayer struct {
	in, out tensor.WeightSource // [3D × D] and [D × D]: ordinary matrices
	w       []float32           // [D][taps], always F32
	// state is the last taps−1 rows of bx, oldest first, zero at the start of a
	// sequence. It holds only the latest position, so it cannot be rewound.
	state []float32
}

func (s *Session) newConvLayer(l int) (*convLayer, error) {
	c := &convLayer{}
	var err error
	if c.in, err = s.src(blockName(l, "shortconv.in_proj.weight")); err != nil {
		return nil, err
	}
	if c.out, err = s.src(blockName(l, "shortconv.out_proj.weight")); err != nil {
		return nil, err
	}
	d, taps := s.cfg.HiddenSize, s.cfg.ConvLCache
	c.w = make([]float32, d*taps)
	for r := 0; r < d; r++ {
		if err := s.w.Row(blockName(l, "shortconv.conv.weight"), r, c.w[r*taps:(r+1)*taps]); err != nil {
			return nil, err
		}
	}
	c.state = make([]float32, (taps-1)*d)
	return c, nil
}

// convStep turns one position's in_proj output z (B, C, X) into the input
// of out_proj, C ⊙ conv(B ⊙ X), in y; it advances the layer's history.
// bx is scratch.
func (c *convLayer) convStep(z, bx, y []float32, taps int) error {
	d := len(y)
	if err := tensor.Mul(bx, z[:d], z[2*d:3*d]); err != nil {
		return err
	}
	if err := tensor.ShortConv(y, c.state, bx, c.w, taps); err != nil {
		return err
	}
	return tensor.Mul(y, y, z[d:2*d])
}

// convolve runs the mixer of CausalConv layer l on the normed input in t1
// and adds its output to x.
func (s *Session) convolve(l int) error {
	c := s.conv[l]
	clear(s.z.Data)
	if err := s.dot(c.in, s.t1, s.z); err != nil {
		return fmt.Errorf("engine: layer %d conv input: %w", l, err)
	}
	if err := c.convStep(s.z.Data, s.bx, s.cy.Data, s.cfg.ConvLCache); err != nil {
		return fmt.Errorf("engine: layer %d convolution: %w", l, err)
	}
	if err := s.addBranch(c.out, s.cy, s.postAttn(l)); err != nil {
		return fmt.Errorf("engine: layer %d conv output: %w", l, err)
	}
	return nil
}

// addBranch is a block branch's closing step: y = src·in, normed by post
// when the layer has a post-norm, and x += y. Without one the add is fused
// into the product's parallel section.
func (s *Session) addBranch(src tensor.WeightSource, in *tensor.Tensor, post []float32) error {
	clear(s.t2.Data)
	if post == nil {
		return s.dotEp(src, in, s.t2, 1, func(start, end int) {
			addInto(s.x.Data[start:end], s.t2.Data[start:end])
		})
	}
	if err := s.dot(src, in, s.t2); err != nil {
		return err
	}
	if err := tensor.RMSNorm(s.t2.Data, s.t2.Data, post, float32(s.cfg.NormEps)); err != nil {
		return err
	}
	addInto(s.x.Data, s.t2.Data)
	return nil
}

func (s *Session) postAttn(l int) []float32 {
	if s.postAttnNorms == nil {
		return nil
	}
	return s.postAttnNorms[l]
}

func (s *Session) postFFN(l int) []float32 {
	if s.postFFNNorms == nil {
		return nil
	}
	return s.postFFNNorms[l]
}

// normHeads applies the per-head RMSNorm of QK-norm to whole heads.
func normHeads(v, gain []float32, eps float32) error {
	for off := 0; off < len(v); off += len(gain) {
		h := v[off : off+len(gain)]
		if err := tensor.RMSNorm(h, h, gain, eps); err != nil {
			return err
		}
	}
	return nil
}

// ropeFor returns layer l's RoPE base and frequency factors. Sliding layers
// of a model with two bases use the local base and no factors.
func (s *Session) ropeFor(l int) (float32, []float32) {
	if s.cfg.DualRoPE && s.cfg.LayerTypes[l] == model.SlidingWindow {
		return float32(s.cfg.LocalRoPEBase), nil
	}
	return float32(s.cfg.RoPEBase), s.ropeFactors
}

// windowStart is the oldest cache row position pos attends to on layer l.
func (s *Session) windowStart(l, pos int) int {
	if s.cfg.LayerTypes[l] != model.SlidingWindow {
		return 0
	}
	return max(0, pos+1-s.cfg.SlidingWindowSize)
}

// gateHeads scales each head's attention output by the sigmoid of its gate
// logit.
func gateHeads(att, logits []float32, headDim int) {
	for h, v := range logits {
		g := float32(1 / (1 + math.Exp(-float64(v))))
		head := att[h*headDim : (h+1)*headDim]
		for i := range head {
			head[i] *= g
		}
	}
}

// hasConv reports whether any layer keeps convolution history.
func hasConv(c *model.Config) bool {
	for _, lt := range c.LayerTypes {
		if lt == model.CausalConv {
			return true
		}
	}
	return false
}
