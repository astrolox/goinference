package model

// The LFM profiles: decoder blocks whose mixer is either grouped-query
// attention or a gated causal convolution, chosen per layer by head_count_kv.

import (
	"fmt"
	"sort"
	"strings"

	"github.com/astrolox/goinference/format"
	"github.com/astrolox/goinference/format/gguf"
)

const (
	profileLFM2 profileID = "lfm2"
	profileLFM3 profileID = "lfm3"
)

// convWeightSuffix names the one 2-D tensor that is not a matrix of a
// matrix-vector product: the convolution taps. `load` does not convert it.
const convWeightSuffix = "shortconv.conv.weight"

// isPlane reports whether a mapped tensor is a weight matrix, the thing
// `load` converts and the formats of a file are judged by.
func isPlane(name string, t format.NamedRaw) bool {
	return len(t.Dims) == 2 && !strings.HasSuffix(name, convWeightSuffix)
}

// u32PerLayer reads a key holding one u32 for all layers, or one per layer.
func (v *kvView) u32PerLayer(name string, layers int) []int {
	tv, ok := v.kv[name]
	v.consumed[name] = true
	if !ok {
		v.fail(name, "missing (required by the selected profile)")
		return nil
	}
	out := make([]int, layers)
	switch tv.Kind {
	case format.KindUint32:
		for i := range out {
			out[i] = int(tv.Scalar.(uint32))
		}
	case format.KindArray:
		if len(tv.Array) != layers {
			v.fail(name, fmt.Sprintf("array of %d, want one per layer (%d)", len(tv.Array), layers))
			return nil
		}
		for i, e := range tv.Array {
			out[i] = int(scalarU32(e))
		}
	default:
		v.fail(name, fmt.Sprintf("value type %s, want uint32 or an array", tv.Kind))
		return nil
	}
	return out
}

// lfm3Extract reads the keys that lfm3 adds into the layer types, and returns
// the window size and the sliding layers' RoPE base.
func (v *kvView) lfm3Extract(arch string, types []LayerType) (window int, base float64) {
	if tv, ok := v.kv[arch+".attention.causal"]; ok {
		if tv.Kind != format.KindBool || !tv.Scalar.(bool) {
			v.fail(arch+".attention.causal", "false: the non-causal whole-prompt mode is not supported (text generation only)")
		}
	}
	window = int(v.u32(arch+".attention.sliding_window", nil))
	base = v.f32(arch+".rope.freq_base_swa", nil)
	key := arch + ".attention.sliding_window_pattern"
	tv, ok := v.require(format.KindArray, key)
	if !ok {
		return window, base
	}
	if len(tv.Array) != len(types) {
		v.fail(key, fmt.Sprintf("array of %d, want one per layer (%d)", len(tv.Array), len(types)))
		return window, base
	}
	slides := 0
	for l, e := range tv.Array {
		on, isBool := e.Scalar.(bool)
		if !isBool {
			v.fail(key, "elements are not booleans")
			return window, base
		}
		if on && types[l] == FullAttention {
			types[l] = SlidingWindow
			slides++
		}
	}
	if slides == 0 || window <= 0 {
		v.fail(key, fmt.Sprintf("%d sliding attention layers with window %d: at least one, with a window, is required", slides, window))
	}
	return window, base
}

// lfmExtract builds the Config of an lfm2 or lfm3 checkpoint.
func lfmExtract(kv map[string]format.TypedValue, arch string, pre []string) (*Config, error) {
	v := newKVView(kv)
	v.errors = append(v.errors, pre...)
	key := func(s string) string { return arch + "." + s }

	layers := int(v.u32(key("block_count"), nil))
	contextLen := v.u32(key("context_length"), nil)
	nEmbd := v.u32(key("embedding_length"), nil)
	nFF := v.u32(key("feed_forward_length"), nil)
	heads := v.u32(key("attention.head_count"), nil)
	kvHeads := v.u32PerLayer(key("attention.head_count_kv"), layers)
	eps := v.f32(key("attention.layer_norm_rms_epsilon"), nil)
	base := v.f32(key("rope.freq_base"), nil)
	convL := v.u32(key("shortconv.l_cache"), nil)
	if _, ok := kv[key("shortconv.l_cache")]; ok && convL < 2 {
		v.fail(key("shortconv.l_cache"), fmt.Sprintf("%d: the convolution needs at least 2 taps", convL))
	}
	defHeadDim := nEmbd / max(heads, 1)
	headDim := v.u32(key("attention.key_length"), &defHeadDim)
	if val := v.u32(key("attention.value_length"), &headDim); val != headDim {
		v.fail(key("attention.value_length"), fmt.Sprintf("%d != key width %d: the widths must be equal", val, headDim))
	}
	if rot := v.u32(key("rope.dimension_count"), &headDim); rot != headDim {
		v.fail(key("rope.dimension_count"), fmt.Sprintf("%d != head width %d: partial rotary is unsupported for %s", rot, headDim, arch))
	}
	if st, ok := kv[key("rope.scaling.type")]; ok && st.Kind == format.KindString && st.String != "none" {
		v.fail(key("rope.scaling.type"), fmt.Sprintf("%q: rope-scaling schemes are unsupported", st.String))
	}

	vocab := 0
	if ta, ok := kv["tokenizer.ggml.tokens"]; ok && ta.Kind == format.KindArray {
		vocab = len(ta.Array)
	}
	if vs, ok := kv[key("vocab_size")]; ok && vs.Kind == format.KindUint32 {
		vocab = int(vs.Scalar.(uint32))
	}

	types := make([]LayerType, layers)
	numKV := 0
	for l, n := range kvHeads {
		switch {
		case n == 0:
			types[l] = CausalConv
		case numKV != 0 && n != numKV:
			v.fail(key("attention.head_count_kv"), fmt.Sprintf("layers use both %d and %d key/value heads; one non-zero value is supported", numKV, n))
		default:
			numKV = n
			types[l] = FullAttention
		}
	}
	if kvHeads != nil && numKV == 0 {
		v.fail(key("attention.head_count_kv"), "no attention layer")
	}
	if numKV != 0 && int(heads)%numKV != 0 {
		v.fail(key("attention.head_count_kv"), fmt.Sprintf("%d does not divide head_count %d", numKV, heads))
	}
	window, localBase := 0, 0.0
	if profileID(arch) == profileLFM3 && kvHeads != nil {
		window, localBase = v.lfm3Extract(arch, types)
	}
	if err := v.done(); err != nil {
		return nil, err
	}

	return &Config{
		VocabSize:  vocab,
		HiddenSize: int(nEmbd),
		NumLayers:  layers,
		NumHeads:   int(heads),
		NumKVHeads: numKV,
		HeadDim:    int(headDim),
		FFNSize:    int(nFF),
		ContextLen: int(contextLen),
		LayerTypes: types,

		NormEps:             eps,
		NormStyle:           PreRMS,
		Activation:          SiLUGated,
		QKNorm:              true,
		RopePairing:         PairedHalves, // adjacent pairs
		RoPEBase:            base,
		PartialRotaryFactor: 1.0,
		ConvLCache:          int(convL),
		SlidingWindowSize:   window,
		LocalRoPEBase:       localBase,
		DualRoPE:            profileID(arch) == profileLFM3,
		HeadGate:            profileID(arch) == profileLFM3,
	}, nil
}

// lfmBlockTensors is the tensor set of one block, by its layer kind, with
// the GGUF dims each must have.
func lfmBlockTensors(c *Config, lt LayerType) map[string][]int {
	d, q, kv := c.HiddenSize, c.NumHeads*c.HeadDim, c.NumKVHeads*c.HeadDim
	m := map[string][]int{
		"attn_norm.weight": {d},
		"ffn_norm.weight":  {d},
		"ffn_gate.weight":  {d, c.FFNSize},
		"ffn_up.weight":    {d, c.FFNSize},
		"ffn_down.weight":  {c.FFNSize, d},
	}
	if lt != CausalConv && c.HeadGate {
		m["attn_gate.weight"] = []int{d, c.NumHeads}
	}
	if lt == CausalConv {
		m["shortconv.in_proj.weight"] = []int{d, 3 * d}
		m[convWeightSuffix] = []int{c.ConvLCache, d}
		m["shortconv.out_proj.weight"] = []int{d, d}
		return m
	}
	m["attn_q.weight"] = []int{d, q}
	m["attn_k.weight"] = []int{d, kv}
	m["attn_v.weight"] = []int{d, kv}
	m["attn_output.weight"] = []int{q, d}
	m["attn_q_norm.weight"] = []int{c.HeadDim}
	m["attn_k_norm.weight"] = []int{c.HeadDim}
	return m
}

// resolveLFM maps a parsed LFM checkpoint onto Weights (the LFM
// counterpart of resolveLlama).
func resolveLFM(scan format.Scan, arch string, pre []string) (*Weights, error) {
	cfg, err := lfmExtract(scan.KV, arch, pre)
	if err != nil {
		return nil, fmt.Errorf("profile %s: %w", arch, err)
	}
	lfm3 := profileID(arch) == profileLFM3
	finalNorm := "token_embd_norm.weight" // despite its name
	if lfm3 {
		finalNorm = "output_norm.weight"
	}
	postNorms := map[int]int{} // layer → post norms seen

	mapped := map[string]format.NamedRaw{}
	var manifest []SkipEntry
	var llBytes int64
	take := func(key string, t format.NamedRaw, dims ...int) error {
		if err := shapeIs(t, dims...); err != nil {
			return fmt.Errorf("profile %s: %w", arch, err)
		}
		mapped[key] = t
		llBytes += int64(len(t.Data))
		return nil
	}
	skip := func(t format.NamedRaw) {
		manifest = append(manifest, SkipEntry{Name: t.Name, Reason: fmt.Sprintf("not on %q language path", arch), RawBytes: int64(len(t.Data))})
	}
	for _, t := range scan.Tensors {
		var err error
		switch t.Name {
		case "token_embd.weight":
			err = take("TokEmb", t, cfg.HiddenSize, cfg.VocabSize)
		case "output.weight":
			err = take("OutProj", t, cfg.HiddenSize, cfg.VocabSize)
		case finalNorm:
			err = take("FinalNorm", t, cfg.HiddenSize)
		case "rope_freqs.weight":
			if !lfm3 {
				skip(t)
				continue
			}
			err = take("RopeFreqs", t, cfg.HeadDim/2)
		default:
			idx, suffix, ok := parseBlock(t.Name)
			if !ok || idx >= cfg.NumLayers {
				skip(t)
				continue
			}
			if strings.HasSuffix(suffix, ".bias") {
				return nil, fmt.Errorf("profile %s: %s: LFM blocks have no biases", arch, t.Name)
			}
			if strings.HasPrefix(suffix, "attn_qkv.") {
				return nil, fmt.Errorf("profile %s: %s: fused attn_qkv projections are not supported", arch, t.Name)
			}
			dims, want := lfmBlockTensors(cfg, cfg.LayerTypes[idx])[suffix]
			if lfm3 && (suffix == "post_attention_norm.weight" || suffix == "post_ffw_norm.weight") {
				dims, want = []int{cfg.HiddenSize}, true
				postNorms[idx]++
			}
			if !want {
				skip(t)
				continue
			}
			if suffix == convWeightSuffix && t.Dtype != gguf.F32 && t.Dtype != gguf.F16 && t.Dtype != gguf.BF16 {
				return nil, fmt.Errorf("profile %s: %s: the convolution weight must be stored as F32, F16 or BF16", arch, t.Name)
			}
			err = take(blockFieldKey(idx, suffix), t, dims...)
		}
		if err != nil {
			return nil, err
		}
	}

	for l, n := range postNorms {
		if n != 2 {
			return nil, fmt.Errorf("profile %s: blk.%d has one of post_attention_norm and post_ffw_norm; both or neither", arch, l)
		}
		cfg.NormStyle = SandwichRMS
	}
	if _, ok := mapped["RopeFreqs"]; lfm3 && !ok {
		return nil, fmt.Errorf("profile %s: rope_freqs.weight missing", arch)
	}
	var missing []string
	for l, lt := range cfg.LayerTypes {
		for suffix := range lfmBlockTensors(cfg, lt) {
			if _, ok := mapped[blockFieldKey(l, suffix)]; !ok {
				missing = append(missing, fmt.Sprintf("blk.%d missing %s", l, suffix))
			}
		}
	}
	if len(missing) > 0 {
		sort.Strings(missing)
		return nil, fmt.Errorf("profile %s: incomplete block tensor set: %s", arch, strings.Join(missing, "; "))
	}
	if _, ok := mapped["TokEmb"]; !ok {
		return nil, fmt.Errorf("profile %s: token_embd.weight missing", arch)
	}
	if _, ok := mapped["FinalNorm"]; !ok {
		return nil, fmt.Errorf("profile %s: %s missing", arch, finalNorm)
	}
	if _, ok := mapped["OutProj"]; !ok {
		cfg.TieWordEmbeddings = true
	}
	for _, t := range mapped {
		if _, err := DTypePolicy(t.Dtype); err != nil {
			return nil, fmt.Errorf("profile %s: tensor %q: %w", arch, t.Name, err)
		}
	}
	return &Weights{Config: cfg, Profile: profileID(arch), Arch: arch, tensors: mapped,
		Manifest: manifest, WeightID: scanHash(scan), LLBytes: llBytes}, nil
}
