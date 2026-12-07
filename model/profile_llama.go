package model

import (
	"fmt"
	"sort"
	"strings"

	"github.com/astrolox/goinference/format"
)

// profileID names a supported architecture family.
type profileID string

const (
	profileLlama profileID = "llama"
)

// profile declares one architecture family: how to build its Config.
type profile struct {
	id profileID

	// extract builds the Config, collecting all missing keys.
	extract func(kv map[string]format.TypedValue) (*Config, error)

	// blockFields are the tensors every block must have.
	blockFields []string
}

// llamaProfile is the llama architecture.
var llamaProfile = profile{
	id: profileLlama,
	blockFields: []string{
		"attn_norm.weight",
		"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
		"ffn_norm.weight",
		"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
	},
}

// llamaExtract builds the llama Config from the metadata. pre carries
// problems already found by the loader, reported together with its own.
func llamaExtract(kv map[string]format.TypedValue, pre []string) (*Config, error) {
	v := newKVView(kv)
	v.errors = append(v.errors, pre...)
	arch, ok := v.require(format.KindString, "general.architecture")
	_ = arch
	if !ok {
		return nil, v.done() // cannot proceed without the selector
	}

	contextLen := v.u32("llama.context_length", nil)
	nEmbd := v.u32("llama.embedding_length", nil)
	nLayer := v.u32("llama.block_count", nil)
	nFF := v.u32("llama.feed_forward_length", nil)
	constArrayHint := ""
	if taRaw, ok := kv["llama.feed_forward_length"]; ok && taRaw.Kind == format.KindArray {
		constArrayHint = "feed_forward_length is per-layer array form (MoE hybrid marker); the dense llama profile requires the scalar form"
	}
	nHeads := v.u32("llama.attention.head_count", nil)
	oneKV := uint32(0)
	headKV := v.u32("llama.attention.head_count_kv", &oneKV) // defaults to head_count
	if headKV == 0 {
		// head_count_kv is required for llama, so no default applies.
		if _, present := kv["llama.attention.head_count_kv"]; !present {
			v.fail("llama.attention.head_count_kv", "missing (required by the llama profile)")
		}
	}
	// head dims: explicit or n_embd / head_count
	defHeadDim := nEmbd / max(nHeads, 1)
	headDim := v.u32("llama.attention.key_length", &defHeadDim)
	v.u32("llama.attention.value_length", &defHeadDim)
	// rope.dimension_count defaults to the head dimension, and must equal it for
	// llama.
	ropeDim := v.u32("llama.rope.dimension_count", &headDim)
	if ropeDim != headDim {
		v.fail("llama.rope.dimension_count", fmt.Sprintf("%d != attention.key_length %d: partial rotary/head-size rope is not supported for llama", ropeDim, headDim))
	}

	eps := v.f32("llama.attention.layer_norm_rms_epsilon", nil)
	ropeBase := v.f32("llama.rope.freq_base", ptr(10000.0))
	ropeScale := v.f32("llama.rope.scale_linear", ptr(1.0)) // 1.0; rope scaling is refused below

	// The GGUF loader checks the tokenizer keys; safetensors has tokenizer.json
	// instead. The vocabulary size is llama.vocab_size, else the token count.
	arrayVocab := 0
	if taRaw, ok := kv["tokenizer.ggml.tokens"]; ok && taRaw.Kind == format.KindArray {
		arrayVocab = len(taRaw.Array)
	}
	vocab := arrayVocab
	if vRaw, ok := kv["llama.vocab_size"]; ok && vRaw.Kind == format.KindUint32 {
		vocab = int(vRaw.Scalar.(uint32))
	}

	// only linear scaling of 1.0 is supported
	if st, ok := kv["llama.rope.scaling.type"]; ok && st.Kind == format.KindString && st.String != "none" {
		v.fail("llama.rope.scaling.type", fmt.Sprintf("%q: rope scaling is not supported", st.String))
	}
	if ropeScale != 1.0 {
		v.fail("llama.rope.scale_linear", "non-unit linear rope scale is not supported")
	}

	if err := v.done(); err != nil {
		return nil, err
	}
	if constArrayHint != "" {
		return nil, fmt.Errorf("llama profile: %s", constArrayHint)
	}

	c := &Config{
		VocabSize:         vocab,
		HiddenSize:        int(nEmbd),
		NumLayers:         int(nLayer),
		NumHeads:          int(nHeads),
		NumKVHeads:        int(headKV),
		HeadDim:           int(headDim),
		FFNSize:           int(nFF),
		ContextLen:        int(contextLen),
		LayerTypes:        make([]LayerType, nLayer), // every layer is full attention
		TieWordEmbeddings: false,                     // tied when output.weight is absent

		NormEps:             eps,
		NormStyle:           PreRMS,
		Activation:          SiLUGated,
		QKNorm:              false,
		LogitSoftcap:        0,            // llama has none
		RopePairing:         PairedHalves, // safetensors loading overrides this
		RoPEBase:            ropeBase,
		LocalRoPEBase:       0,
		DualRoPE:            false,
		PartialRotaryFactor: 1.0,
		ConvLCache:          0,
		PerLayerInputSize:   0,
		GlobalHeadDim:       0,
	}
	return c, nil
}

func ptr[T any](v T) *T { return &v }

// configSanityllama cross-checks the extracted config.
func configSanityllama(c *Config) error {
	if c.NumLayers == 0 {
		return nil // profile-less config (parser test); no checks
	}
	if c.NumKVHeads == 0 {
		return fmt.Errorf("config sanity: NumKVHeads == 0 (GQA scaling impossible)")
	}
	if c.NumHeads%1 != 0 || c.NumHeads*c.HeadDim <= 0 {
		return fmt.Errorf("config sanity: heads×headDim must be positive")
	}
	return nil
}

// resolveLlama maps a parsed llama checkpoint onto Weights, with the skipped
// tensor list and weight hash. pre is as for llamaExtract.
func resolveLlama(scan format.Scan, archName string, pre []string) (*Weights, error) {
	cfg, err := llamaExtract(scan.KV, pre)
	if err != nil {
		return nil, fmt.Errorf("profile llama: %w", err)
	}
	if err := configSanityllama(cfg); err != nil {
		return nil, fmt.Errorf("profile llama: %w", err)
	}

	mapped := map[string]format.NamedRaw{}
	var manifest []SkipEntry
	skipReason := func(why string) func(n string, b int64) SkipEntry {
		return func(n string, b int64) SkipEntry { return SkipEntry{Name: n, Reason: why, RawBytes: b} }
	}
	notOnPath := skipReason(fmt.Sprintf("not on %q language path", archName))
	biasNotConsumed := skipReason("optional per-projection bias: the llama recipe consumes none")

	byName := make(map[string]format.NamedRaw, len(scan.Tensors))
	for _, t := range scan.Tensors {
		byName[t.Name] = t
	}
	// Count the loaded tensors and check the config.
	var llBytes int64
	var blockIdxs []int
	for _, t := range scan.Tensors {
		switch {
		case t.Name == "token_embd.weight":
			if err := shapeIs(t, cfg.HiddenSize, cfg.VocabSize); err != nil {
				return nil, fmt.Errorf("profile llama: %w", err)
			}
			mapped["TokEmb"] = t
			llBytes += int64(len(t.Data))
		case t.Name == "output.weight":
			if err := shapeIs(t, cfg.HiddenSize, cfg.VocabSize); err != nil {
				return nil, fmt.Errorf("profile llama: %w", err)
			}
			mapped["OutProj"] = t
			cfg.TieWordEmbeddings = false
			llBytes += int64(len(t.Data))
		case t.Name == "output_norm.weight":
			if err := shapeIs(t, cfg.HiddenSize); err != nil {
				return nil, fmt.Errorf("profile llama: %w", err)
			}
			mapped["FinalNorm"] = t
			llBytes += int64(len(t.Data))
		case strings.HasPrefix(t.Name, "blk."):
			idx, suffix, ok := parseBlock(t.Name)
			if !ok {
				manifest = append(manifest, notOnPath(t.Name, int64(len(t.Data))))
				continue
			}
			switch suffix {
			case "attn_norm.weight", "ffn_norm.weight":
				if err := shapeIs(t, cfg.HiddenSize); err != nil {
					return nil, fmt.Errorf("profile llama %s: %w", t.Name, err)
				}
				appendBlock(mapped, idx, suffix, t)
				llBytes += int64(len(t.Data))
			case "attn_q.weight":
				if err := shapeIs(t, cfg.HiddenSize, cfg.NumHeads*cfg.HeadDim); err != nil {
					return nil, fmt.Errorf("profile llama %s: %w", t.Name, err)
				}
				appendBlock(mapped, idx, suffix, t)
				llBytes += int64(len(t.Data))
			case "attn_k.weight":
				if err := shapeIs(t, cfg.HiddenSize, cfg.NumKVHeads*cfg.HeadDim); err != nil {
					return nil, fmt.Errorf("profile llama %s: %w", t.Name, err)
				}
				appendBlock(mapped, idx, suffix, t)
				llBytes += int64(len(t.Data))
			case "attn_v.weight":
				// value dims may differ from key dims only when the
				// checkpoint sets value_length; llama keeps them equal.
				if err := shapeIs(t, cfg.HiddenSize, cfg.NumKVHeads*cfg.HeadDim); err != nil {
					return nil, fmt.Errorf("profile llama %s: %w", t.Name, err)
				}
				appendBlock(mapped, idx, suffix, t)
				llBytes += int64(len(t.Data))
			case "attn_output.weight":
				if err := shapeIs(t, cfg.NumHeads*cfg.HeadDim, cfg.HiddenSize); err != nil {
					return nil, fmt.Errorf("profile llama %s: %w", t.Name, err)
				}
				appendBlock(mapped, idx, suffix, t)
				llBytes += int64(len(t.Data))
			case "ffn_gate.weight", "ffn_up.weight":
				if err := shapeIs(t, cfg.HiddenSize, cfg.FFNSize); err != nil {
					return nil, fmt.Errorf("profile llama %s: %w", t.Name, err)
				}
				appendBlock(mapped, idx, suffix, t)
				llBytes += int64(len(t.Data))
			case "ffn_down.weight":
				if err := shapeIs(t, cfg.FFNSize, cfg.HiddenSize); err != nil {
					return nil, fmt.Errorf("profile llama %s: %w", t.Name, err)
				}
				appendBlock(mapped, idx, suffix, t)
				llBytes += int64(len(t.Data))
			default:
				if strings.HasSuffix(suffix, ".bias") {
					manifest = append(manifest, biasNotConsumed(t.Name, int64(len(t.Data))))
				} else {
					manifest = append(manifest, notOnPath(t.Name, int64(len(t.Data))))
				}
			}
			if !_inSlice(blockIdxs, idx) {
				blockIdxs = append(blockIdxs, idx)
			}
		case t.Name == "rope_freqs.weight":
			return nil, fmt.Errorf("profile llama: rope_freqs.weight present (llama 3 long/short factor path): not supported")
		default:
			manifest = append(manifest, notOnPath(t.Name, int64(len(t.Data))))
		}
	}

	// Every block must have every field; all gaps are reported together.
	sort.Ints(blockIdxs)
	var blockErrs []string
	for _, idx := range blockIdxs {
		wantSet := map[string]bool{}
		for _, sfx := range llamaProfile.blockFields {
			wantSet[sfx] = true
		}
		for _, sfx := range llamaProfile.blockFields {
			if _, ok := mapped[blockFieldKey(idx, sfx)]; !ok {
				blockErrs = append(blockErrs, fmt.Sprintf("blk.%d missing %s", idx, sfx))
			}
		}
	}
	if len(blockErrs) > 0 {
		sort.Strings(blockErrs)
		return nil, fmt.Errorf("profile llama: incomplete block tensor set: %s", strings.Join(blockErrs, "; "))
	}
	if _, ok := mapped["TokEmb"]; !ok {
		return nil, fmt.Errorf("profile llama: token_embd.weight missing")
	}
	if _, ok := mapped["OutProj"]; !ok {
		cfg.TieWordEmbeddings = true // no output tensor: tied to the embedding
	}
	if _, ok := mapped["FinalNorm"]; !ok {
		return nil, fmt.Errorf("profile llama: output_norm.weight missing")
	}

	// Every mapped tensor's dtype must be accepted.
	for _, t := range mapped {
		if _, err := DTypePolicy(t.Dtype); err != nil {
			return nil, fmt.Errorf("profile llama: tensor %q: %w", t.Name, err)
		}
	}

	w := &Weights{
		Config:   cfg,
		Profile:  profileLlama,
		Arch:     archName,
		tensors:  mapped,
		Manifest: manifest,
		WeightID: scanHash(scan),
		LLBytes:  llBytes,
	}
	return w, nil
}

// parseBlock splits "blk.<i>.<suffix…>" names; ok=false keeps the skip path.
func parseBlock(name string) (int, string, bool) {
	rest, ok := strings.CutPrefix(name, "blk.")
	if !ok {
		return -1, "", false
	}
	dot := strings.IndexByte(rest, '.')
	if dot < 1 {
		return -1, "", false
	}
	idx := 0
	for j := 0; j < dot; j++ {
		c := rest[j]
		if c < '0' || c > '9' {
			return -1, "", false
		}
		idx = idx*10 + int(c-'0')
	}
	return idx, rest[dot+1:], true
}

func appendBlock(m map[string]format.NamedRaw, idx int, suffix string, t format.NamedRaw) {
	m[blockFieldKey(idx, suffix)] = t
}

func blockFieldKey(idx int, suffix string) string {
	return fmt.Sprintf("blk.%d.%s", idx, suffix)
}

func shapeIs(t format.NamedRaw, dims ...int) error {
	if len(t.Dims) != len(dims) {
		return fmt.Errorf("tensor %q: dims %v, want %v (profile expectation)", t.Name, t.Dims, dims)
	}
	for i := range dims {
		if t.Dims[i] != int64(dims[i]) {
			return fmt.Errorf("tensor %q: dims %v, want %v (profile expectation)", t.Name, t.Dims, dims)
		}
	}
	return nil
}

func _inSlice(s []int, v int) bool {
	for _, x := range s {
		if x == v {
			return true
		}
	}
	return false
}
