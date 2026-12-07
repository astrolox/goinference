package model

// A model architecture is described by data: a Config plus weight-name
// tables. The engine consumes these and never branches on the family.

import (
	"crypto/sha256"
	"fmt"
	"math"
)

// LayerType classifies a decoder block.
type LayerType int

const (
	FullAttention LayerType = iota
	SlidingWindow
	CausalConv
)

var layerTypeNames = [...]string{"FullAttention", "SlidingWindow", "CausalConv"}

func (l LayerType) String() string {
	if int(l) < len(layerTypeNames) {
		return layerTypeNames[l]
	}
	return "LayerType?"
}

// NormStyle is the kind of normalization.
type NormStyle int

const (
	PreRMS NormStyle = iota
	SandwichRMS
)

func (n NormStyle) String() string {
	if n == PreRMS {
		return "PreRMS"
	}
	return "SandwichRMS"
}

// Activation is the feed-forward activation.
type Activation int

const (
	SiLUGated Activation = iota
	GeLUGated
)

func (a Activation) String() string {
	if a == SiLUGated {
		return "SiLUGated"
	}
	return "GeLUGated"
}

// RopePairing says which values RoPE rotates together. One kernel handles
// both conventions, so weights are never permuted.
type RopePairing int

const (
	// PairedHalves rotates (x_r, x_{r+n/2}), as safetensors checkpoints expect.
	PairedHalves RopePairing = iota
	// AdjacentPairs rotates (x_{2r}, x_{2r+1}).
	AdjacentPairs
)

func (r RopePairing) String() string {
	if r == PairedHalves {
		return "PairedHalves"
	}
	return "AdjacentPairs"
}

// Config is set in full by the profile at load; zero values are not defaults
// except where noted.
type Config struct {
	// shape
	VocabSize         int
	HiddenSize        int
	NumLayers         int
	NumHeads          int
	NumKVHeads        int
	HeadDim           int // attention.key_length; also value_length for llama
	FFNSize           int
	ContextLen        int
	LayerTypes        []LayerType // length NumLayers
	TieWordEmbeddings bool

	// norms/activations
	NormEps      float64
	NormStyle    NormStyle
	Activation   Activation
	QKNorm       bool
	LogitSoftcap float64 // 0 = off; else logits = tanh(logits/c)*c

	// RoPE
	RopePairing         RopePairing
	RoPEBase            float64 // full-attention layers
	LocalRoPEBase       float64 // sliding layers when DualRoPE (0 = unset)
	DualRoPE            bool
	PartialRotaryFactor float64 // 1.0 normally; share of head dims rotated

	// convolution layers
	ConvLCache int // 0 = no conv layers

	// fields of the LFM3 attention layers
	SlidingWindowSize int  // positions a SlidingWindow layer sees, the current one included (0 = none)
	HeadGate          bool // a sigmoid gate per head scales the attention output

	// fields only some architectures set
	PerLayerInputSize int
	GlobalHeadDim     int // 0 = same as HeadDim
}

// Hash returns a deterministic digest of the Config, so that two loads can be
// compared.
func (c *Config) Hash() [32]byte {
	sha := sha256.New()
	fmt.Fprintf(sha, "v=%d|vocab=%d|hidden=%d|layers=%d",
		1, c.VocabSize, c.HiddenSize, c.NumLayers)
	fmt.Fprintf(sha, "|heads=%d|kvheads=%d|headdim=%d", c.NumHeads, c.NumKVHeads, c.HeadDim)
	fmt.Fprintf(sha, "|ffn=%d|ctx=%d|tie=%t", c.FFNSize, c.ContextLen, c.TieWordEmbeddings)
	fmt.Fprintf(sha, "|eps=%d|norm=%s|act=%s|qknorm=%t",
		float64bits(c.NormEps), c.NormStyle, c.Activation, c.QKNorm)
	fmt.Fprintf(sha, "|softcap=%d", float64bits(c.LogitSoftcap))
	fmt.Fprintf(sha, "|rope=%s|base=%d|localbase=%d|dual=%t|partial=%d",
		c.RopePairing, float64bits(c.RoPEBase), float64bits(c.LocalRoPEBase),
		c.DualRoPE, float64bits(c.PartialRotaryFactor))
	fmt.Fprintf(sha, "|convl=%d|perlayer=%d|globaldim=%d", c.ConvLCache, c.PerLayerInputSize, c.GlobalHeadDim)
	// hashed only when set, so that configs without it hash as before
	if c.SlidingWindowSize != 0 || c.HeadGate {
		fmt.Fprintf(sha, "|window=%d|headgate=%t", c.SlidingWindowSize, c.HeadGate)
	}
	fmt.Fprintf(sha, "|layertypes=")
	for _, l := range c.LayerTypes {
		sha.Write([]byte(l.String() + ","))
	}
	var out [32]byte
	copy(out[:], sha.Sum(nil))
	return out
}

func float64bits(f float64) uint64 { return math.Float64bits(f) }
