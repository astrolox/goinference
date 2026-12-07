package model

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/astrolox/goinference/format"
	"github.com/astrolox/goinference/format/safetensors"
)

// hfStdBlockRoles maps the safetensors per-layer names onto the GGUF-style
// field names.
var hfBlockRoles = map[string]string{
	"input_layernorm.weight":          "attn_norm.weight",
	"post_attention_layernorm.weight": "ffn_norm.weight",
	"self_attn.q_proj.weight":         "attn_q.weight",
	"self_attn.k_proj.weight":         "attn_k.weight",
	"self_attn.v_proj.weight":         "attn_v.weight",
	"self_attn.o_proj.weight":         "attn_output.weight",
	"mlp.gate_proj.weight":            "ffn_gate.weight",
	"mlp.up_proj.weight":              "ffn_up.weight",
	"mlp.down_proj.weight":            "ffn_down.weight",
}

// hfTopNames maps the names outside blocks; without lm_head the output is
// tied.
var hfTopNames = map[string]string{
	"model.embed_tokens.weight": "token_embd.weight",
	"lm_head.weight":            "output.weight",
	"model.norm.weight":         "output_norm.weight",
}

// load reads a safetensors checkpoint. config.json and tokenizer.json are
// required. The config is turned into the same metadata a GGUF carries, so
// both formats go through one extraction.
func (l SafetensorsLoader) Load(paths []string) (*Weights, error) {
	if len(paths) != 1 {
		return nil, fmt.Errorf("model: safetensors loads exactly one model file (sidecars live beside it), got %d paths", len(paths))
	}
	dir := filepath.Dir(paths[0])
	var sideErrs []string
	cfgPath := filepath.Join(dir, "config.json")
	tokPath := filepath.Join(dir, "tokenizer.json")
	if _, err := os.Stat(cfgPath); err != nil {
		sideErrs = append(sideErrs, fmt.Sprintf("missing sidecar %s (required: architecture identity + hyperparameters)", cfgPath))
	}
	if _, err := os.Stat(tokPath); err != nil {
		sideErrs = append(sideErrs, fmt.Sprintf("missing sidecar %s (required: tokenization source)", tokPath))
	}
	if len(sideErrs) > 0 {
		return nil, fmt.Errorf("model: %s", strings.Join(sideErrs, "; "))
	}

	cfgBytes, err := os.ReadFile(cfgPath)
	if err != nil {
		return nil, fmt.Errorf("model: read config.json: %w", err)
	}
	var hf hfSidecar
	if err := json.Unmarshal(cfgBytes, &hf); err != nil {
		return nil, fmt.Errorf("model: config.json: %w", err)
	}
	var archStr string
	if len(hf.Architectures) == 1 {
		archStr = hf.Architectures[0]
	} else {
		return nil, fmt.Errorf("model: config.json architectures = %v: exactly one architecture must be named", hf.Architectures)
	}
	if archStr != "LlamaForCausalLM" {
		return nil, fmt.Errorf("model: unsupported architecture %q for the safetensors loader (supported: LlamaForCausalLM)", archStr)
	}
	if err := hf.validateLlama(); err != nil {
		return nil, err
	}

	kv, err := hf.llamaKV()
	if err != nil {
		return nil, err
	}

	sc, err := safetensors.Open(paths[0])
	if err != nil {
		return nil, err
	}

	// Rename to the GGUF-style names and reverse the dimensions ([out, in] →
	// [in, out]); the bytes are unchanged.
	tensors := make([]format.NamedRaw, 0, len(sc.Tensors))
	for _, t := range sc.Tensors {
		ggufName, ok := mapHFName(t.Name, hf.NumHiddenLayers)
		if !ok {
			tensors = append(tensors, t) // skipped and listed
			continue
		}
		t.Name = ggufName
		if len(t.Dims) == 2 {
			t.Dims = reverseDims(t.Dims)
		}
		tensors = append(tensors, t)
	}
	scan := format.Scan{KV: kv, Tensors: tensors}
	w, err := resolveLlama(scan, "llama", nil)
	if err != nil {
		sc.Close()
		return nil, err
	}
	w.Arch = archStr
	w.RopePairing = PairedHalves // the safetensors pairing
	sideMeta, err := loadSidecarMeta(dir)
	if err != nil {
		sc.Close()
		return nil, err
	}
	attachMeta(w, sideMeta)
	if err := applyLoad(w, l.LoadAs, l.Rounding); err != nil {
		sc.Close()
		return nil, err
	}
	if w.Load == LoadF32 {
		// The arena carries the weights; the mapping is released here.
		if err := sc.Close(); err != nil {
			return nil, fmt.Errorf("model: releasing the eager-mode mapping: %w", err)
		}
		return w, nil
	}
	w.closer = sc.Close
	return w, nil
}

func mapHFName(hfName string, _ uint32) (string, bool) {
	if g, ok := hfTopNames[hfName]; ok {
		return g, true
	}
	rest, ok := strings.CutPrefix(hfName, "model.layers.")
	if !ok {
		return "", false
	}
	dot := strings.IndexByte(rest, '.')
	if dot < 1 {
		return "", false
	}
	idxStr := rest[:dot]
	for j := 0; j < len(idxStr); j++ {
		if c := idxStr[j]; c < '0' || c > '9' {
			return "", false
		}
	}
	role, ok := hfBlockRoles[rest[dot+1:]]
	if !ok {
		return "", false
	}
	return fmt.Sprintf("blk.%s.%s", idxStr, role), true
}

func reverseDims(d []int64) []int64 {
	out := make([]int64, len(d))
	for i, v := range d {
		out[len(d)-1-i] = v
	}
	return out
}

// hfSidecar is the part of config.json the llama profile uses.
type hfSidecar struct {
	Architectures    []string `json:"architectures"`
	ModelType        string   `json:"model_type"`
	VocabSize        uint32   `json:"vocab_size"`
	HiddenSize       uint32   `json:"hidden_size"`
	IntermediateSize uint32   `json:"intermediate_size"`
	NumHiddenLayers  uint32   `json:"num_hidden_layers"`
	NumHeads         uint32   `json:"num_attention_heads"`
	NumKVHeads       uint32   `json:"num_key_value_heads"`
	HeadDim          uint32   `json:"head_dim"`
	RMSNormEps       float64  `json:"rms_norm_eps"`
	RopeTheta        float64  `json:"rope_theta"`
	RopeScaling      *struct {
		RopeType string `json:"rope_type"`
		Type     string `json:"type"`
	} `json:"rope_scaling"`
	MaxPositionEmb uint32 `json:"max_position_embeddings"`
	TieWordEmb     bool   `json:"tie_word_embeddings"`
}

func (h *hfSidecar) validateLlama() error {
	var missing []string
	req := map[string]uint32{
		"vocab_size":              h.VocabSize,
		"hidden_size":             h.HiddenSize,
		"intermediate_size":       h.IntermediateSize,
		"num_hidden_layers":       h.NumHiddenLayers,
		"num_attention_heads":     h.NumHeads,
		"max_position_embeddings": h.MaxPositionEmb,
	}
	for k, v := range req {
		if v == 0 {
			missing = append(missing, k)
		}
	}
	if h.RMSNormEps == 0 {
		missing = append(missing, "rms_norm_eps")
	}
	if h.RopeTheta == 0 {
		missing = append(missing, "rope_theta")
	}
	if len(missing) > 0 {
		return fmt.Errorf("model: config.json missing required llama fields: %s", strings.Join(missing, ", "))
	}
	if h.RopeScaling != nil && h.RopeScaling.RopeType != "" && h.RopeScaling.RopeType != "none" {
		return fmt.Errorf("model: rope_scaling rope_type %q: rope scaling is not supported", h.RopeScaling.RopeType)
	}
	if h.RopeScaling != nil && h.RopeScaling.Type != "" && h.RopeScaling.Type != "none" && h.RopeScaling.RopeType == "" {
		return fmt.Errorf("model: rope_scaling.type %q: rope scaling is not supported", h.RopeScaling.Type)
	}
	if h.RopeScaling != nil && h.RopeScaling.RopeType == "" && h.RopeScaling.Type == "" {
		return fmt.Errorf("model: config.json has rope_scaling but no rope_type: refusing to guess")
	}
	return nil
}

// llamaKV builds llama metadata from config.json.
func (h *hfSidecar) llamaKV() (map[string]format.TypedValue, error) {
	kvHeads := h.NumKVHeads
	if kvHeads == 0 {
		kvHeads = h.NumHeads // the default
	}
	headDim := h.HeadDim
	if headDim == 0 {
		headDim = h.HiddenSize / max(h.NumHeads, 1)
	}
	u32kv := func(k string, v uint32) {}
	_ = u32kv
	kv := map[string]format.TypedValue{
		"general.architecture":          {Kind: format.KindString, String: "llama"},
		"llama.vocab_size":              {Kind: format.KindUint32, Scalar: h.VocabSize},
		"llama.context_length":          {Kind: format.KindUint32, Scalar: h.MaxPositionEmb},
		"llama.embedding_length":        {Kind: format.KindUint32, Scalar: h.HiddenSize},
		"llama.block_count":             {Kind: format.KindUint32, Scalar: h.NumHiddenLayers},
		"llama.feed_forward_length":     {Kind: format.KindUint32, Scalar: h.IntermediateSize},
		"llama.attention.head_count":    {Kind: format.KindUint32, Scalar: h.NumHeads},
		"llama.attention.head_count_kv": {Kind: format.KindUint32, Scalar: kvHeads},
		"llama.attention.key_length":    {Kind: format.KindUint32, Scalar: headDim},
		"llama.attention.value_length":  {Kind: format.KindUint32, Scalar: headDim},
		// eps and theta are narrowed to f32, as GGUF stores them, so the config hash
		// matches across formats.
		"llama.attention.layer_norm_rms_epsilon": {Kind: format.KindFloat32, Scalar: float32(h.RMSNormEps)},
		"llama.rope.freq_base":                   {Kind: format.KindFloat32, Scalar: float32(h.RopeTheta)},
		"llama.rope.dimension_count":             {Kind: format.KindUint32, Scalar: headDim},
		"llama.rope.scale_linear":                {Kind: format.KindFloat32, Scalar: float32(1.0)},
	}
	return kv, nil
}
