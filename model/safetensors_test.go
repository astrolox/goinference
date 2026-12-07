package model

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/astrolox/goinference/internal/ggufgen"
)

// hfConfigJSON renders a llama-style config.json for fixtures.
func hfConfigJSON(arch string, _ ...any) string {
	return `{
 "architectures": ["` + arch + `"],
 "vocab_size": 32, "hidden_size": 16, "intermediate_size": 24,
 "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
 "rms_norm_eps": 1e-05, "rope_theta": 10000.0,
 "max_position_embeddings": 64, "tie_word_embeddings": false
}`
}

func TestSafetensorsLoaderHappyPath(t *testing.T) {
	// one layer, untied (lm_head present), f32 tensors
	n := 16 * 32
	st := &ggufgen.FixST{
		Sidecars: map[string]string{
			"config.json":           hfConfigJSON("LlamaForCausalLM", nil),
			"tokenizer.json":        `{"model":{"type":"BPE","vocab":{"<unk>":0,"<s>":1,"</s>":2}}, "merges": []}`,
			"tokenizer_config.json": `{"": ""}`,
		},
		Entries: []ggufgen.STEntry{
			{Name: "model.embed_tokens.weight", Dtype: "F32", Shape: []uint64{32, 16}, Data: f32b(makeF32(n)...)},
			{Name: "model.norm.weight", Dtype: "F32", Shape: []uint64{16}, Data: f32b(makeF32(16)...)},
			{Name: "lm_head.weight", Dtype: "F32", Shape: []uint64{32, 16}, Data: f32b(makeF32(n)...)},
			{Name: "model.layers.0.input_layernorm.weight", Dtype: "F32", Shape: []uint64{16}, Data: f32b(makeF32(16)...)},
			{Name: "model.layers.0.post_attention_layernorm.weight", Dtype: "F32", Shape: []uint64{16}, Data: f32b(makeF32(16)...)},
			{Name: "model.layers.0.self_attn.q_proj.weight", Dtype: "F32", Shape: []uint64{16, 16}, Data: f32b(makeF32(256)...)},
			{Name: "model.layers.0.self_attn.k_proj.weight", Dtype: "F32", Shape: []uint64{8, 16}, Data: f32b(makeF32(128)...)},
			{Name: "model.layers.0.self_attn.v_proj.weight", Dtype: "F32", Shape: []uint64{8, 16}, Data: f32b(makeF32(128)...)},
			{Name: "model.layers.0.self_attn.o_proj.weight", Dtype: "F32", Shape: []uint64{16, 16}, Data: f32b(makeF32(256)...)},
			{Name: "model.layers.0.mlp.gate_proj.weight", Dtype: "F32", Shape: []uint64{24, 16}, Data: f32b(makeF32(384)...)},
			{Name: "model.layers.0.mlp.up_proj.weight", Dtype: "F32", Shape: []uint64{24, 16}, Data: f32b(makeF32(384)...)},
			{Name: "model.layers.0.mlp.down_proj.weight", Dtype: "F32", Shape: []uint64{16, 24}, Data: f32b(makeF32(384)...)},
		},
	}
	path := ggufgen.WriteST(t, st)
	w, err := SafetensorsLoader{}.Load([]string{path})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer w.Close()
	if w.Config.HiddenSize != 16 || w.Config.NumLayers != 1 || w.Config.NumHeads != 2 || w.Config.NumKVHeads != 1 || w.Config.HeadDim != 8 {
		t.Fatalf("config: %+v", w.Config)
	}
	if w.LoadedCount() != 12 {
		t.Fatalf("loaded %d, want 12", w.LoadedCount())
	}
	if len(w.Manifest) != 0 {
		t.Fatalf("manifest: %v", w.Manifest)
	}
	if w.Arch != "LlamaForCausalLM" {
		t.Fatalf("arch %q", w.Arch)
	}
	// dimensions are reversed: in first
	tr, ok := w.Tensor("blk.0.attn_k.weight")
	if !ok || tr.Dims[0] != 16 || tr.Dims[1] != 8 {
		t.Fatalf("attn_k dims %v", tr.Dims)
	}
	fd, ok := w.Tensor("blk.0.ffn_down.weight")
	if !ok || fd.Dims[0] != 24 || fd.Dims[1] != 16 {
		t.Fatalf("ffn_down dims %v", fd.Dims)
	}
	if w.Config.TieWordEmbeddings {
		t.Fatalf("untied config claims tie")
	}
}

func TestSafetensorsLoaderTiedModel(t *testing.T) {
	st := &ggufgen.FixST{
		Sidecars: map[string]string{
			"config.json":    hfConfigJSONTied(),
			"tokenizer.json": `{"model":{"type":"BPE","vocab":{"<unk>":0,"<s>":1,"</s>":2}}, "merges": []}`,
		},
		Entries: minimalSTEntries(false),
	}
	path := ggufgen.WriteST(t, st)
	w, err := SafetensorsLoader{}.Load([]string{path})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer w.Close()
	if !w.Config.TieWordEmbeddings {
		t.Fatalf("tied model (lm_head absent) must tie")
	}
}

func TestSafetensorsLoaderMissingSidecars(t *testing.T) {
	st := &ggufgen.FixST{Entries: minimalSTEntries(false)}
	path := ggufgen.WriteST(t, st)
	_, err := SafetensorsLoader{}.Load([]string{path})
	if err == nil || !strings.Contains(err.Error(), "missing sidecar") {
		t.Fatalf("missing sidecars must fail loudly: %v", err)
	}
	if err != nil && (!strings.Contains(err.Error(), "config.json") || !strings.Contains(err.Error(), "tokenizer.json")) {
		t.Fatalf("error must name both sidecars: %v", err)
	}
}

func TestSafetensorsLoaderUnknownArch(t *testing.T) {
	st := &ggufgen.FixST{
		Sidecars: map[string]string{
			"config.json":    hfConfigJSON("Qwen2ForCausalLM", nil),
			"tokenizer.json": `{"model":{"type":"BPE","vocab":{"<unk>":0,"<s>":1,"</s>":2}}, "merges": []}`,
		},
		Entries: minimalSTEntries(false),
	}
	path := ggufgen.WriteST(t, st)
	_, err := SafetensorsLoader{}.Load([]string{path})
	if err == nil || !strings.Contains(err.Error(), "unsupported architecture") {
		t.Fatalf("unknown arch must refuse: %v", err)
	}
}

func TestSafetensorsLoaderRopeScalingRefused(t *testing.T) {
	st := &ggufgen.FixST{
		Sidecars: map[string]string{
			"config.json":    hfConfigJSONWithRopeScaling("yarn"),
			"tokenizer.json": `{"model":{"type":"BPE","vocab":{"<unk>":0,"<s>":1,"</s>":2}}, "merges": []}`,
		},
		Entries: minimalSTEntries(false),
	}
	path := ggufgen.WriteST(t, st)
	_, err := SafetensorsLoader{}.Load([]string{path})
	if err == nil || !strings.Contains(err.Error(), "yarn") {
		t.Fatalf("rope scaling must refuse: %v", err)
	}
}

// --- helpers --------------------------------------------------------------

func hfConfigJSONTied() string {
	return `{
 "architectures": ["LlamaForCausalLM"],
 "vocab_size": 32, "hidden_size": 16, "intermediate_size": 24,
 "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
 "rms_norm_eps": 1e-05, "rope_theta": 10000.0,
 "max_position_embeddings": 64, "tie_word_embeddings": true
}`
}

func hfConfigJSONWithRopeScaling(kind string) string {
	return `{
 "architectures": ["LlamaForCausalLM"],
 "vocab_size": 32, "hidden_size": 16, "intermediate_size": 24,
 "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
 "rms_norm_eps": 1e-05, "rope_theta": 10000.0,
 "max_position_embeddings": 64, "tie_word_embeddings": false,
 "rope_scaling": {"rope_type": "` + kind + `"}
}`
}

// minimalSTEntries builds the untied-lm_head variant set when withHead.
func minimalSTEntries(withHead bool) []ggufgen.STEntry {
	entries := []ggufgen.STEntry{
		{Name: "model.embed_tokens.weight", Dtype: "F32", Shape: []uint64{32, 16}, Data: f32b(makeF32(16 * 32)...)},
		{Name: "model.norm.weight", Dtype: "F32", Shape: []uint64{16}, Data: f32b(makeF32(16)...)},
		{Name: "model.layers.0.input_layernorm.weight", Dtype: "F32", Shape: []uint64{16}, Data: f32b(makeF32(16)...)},
		{Name: "model.layers.0.post_attention_layernorm.weight", Dtype: "F32", Shape: []uint64{16}, Data: f32b(makeF32(16)...)},
		{Name: "model.layers.0.self_attn.q_proj.weight", Dtype: "F32", Shape: []uint64{16, 16}, Data: f32b(makeF32(256)...)},
		{Name: "model.layers.0.self_attn.k_proj.weight", Dtype: "F32", Shape: []uint64{8, 16}, Data: f32b(makeF32(128)...)},
		{Name: "model.layers.0.self_attn.v_proj.weight", Dtype: "F32", Shape: []uint64{8, 16}, Data: f32b(makeF32(128)...)},
		{Name: "model.layers.0.self_attn.o_proj.weight", Dtype: "F32", Shape: []uint64{16, 16}, Data: f32b(makeF32(256)...)},
		{Name: "model.layers.0.mlp.gate_proj.weight", Dtype: "F32", Shape: []uint64{24, 16}, Data: f32b(makeF32(384)...)},
		{Name: "model.layers.0.mlp.up_proj.weight", Dtype: "F32", Shape: []uint64{24, 16}, Data: f32b(makeF32(384)...)},
		{Name: "model.layers.0.mlp.down_proj.weight", Dtype: "F32", Shape: []uint64{16, 24}, Data: f32b(makeF32(384)...)},
	}
	if withHead {
		entries = append(entries, ggufgen.STEntry{Name: "lm_head.weight", Dtype: "F32", Shape: []uint64{32, 16}, Data: f32b(makeF32(512)...)})
	}
	return entries
}

// TestPreFromTokenizerJSON: known pre_tokenizer forms map to their names;
// others are named by their JSON, so the tokenizer refuses them.
func TestPreFromTokenizerJSON(t *testing.T) {
	if got := preFromTokenizerJSON(json.RawMessage(`{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}`)); got != "gpt2" {
		t.Errorf("plain ByteLevel: %q, want gpt2", got)
	}
	if got := preFromTokenizerJSON(json.RawMessage(`{"type":"ByteLevel","add_prefix_space":true,"use_regex":true}`)); got == "gpt2" {
		t.Errorf("ByteLevel with add_prefix_space maps to gpt2")
	}
	if got := preFromTokenizerJSON(nil); !strings.Contains(got, "absent") {
		t.Errorf("absent: %q", got)
	}
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	hub := filepath.Join(home, ".cache", "huggingface", "hub")
	for _, c := range []struct{ path, want string }{
		{filepath.Join(home, "models", "HuggingFaceTB--SmolLM2-135M-Instruct-st", "tokenizer.json"), "smollm"},
		{filepath.Join(hub, "models--Qwen--Qwen2.5-0.5B-Instruct", "snapshots", "7ae557604adf67be50417f59c2c2f167def9a775", "tokenizer.json"), "qwen2"},
		{filepath.Join(hub, "models--Qwen--Qwen3-0.6B", "snapshots", "c1899de289a04d12100db370d81485cdf75e47ca", "tokenizer.json"), "qwen2"},
		{filepath.Join(home, "models", "TinyLlama--TinyLlama-1.1B-Chat-v1.0-st", "tokenizer.json"), "tokenizer.json pre_tokenizer: null"},
	} {
		raw, err := os.ReadFile(c.path)
		if err != nil {
			t.Logf("skip %s: %v", c.path, err)
			continue
		}
		var tj struct {
			Pre json.RawMessage `json:"pre_tokenizer"`
		}
		if err := json.Unmarshal(raw, &tj); err != nil {
			t.Fatal(err)
		}
		if got := preFromTokenizerJSON(tj.Pre); got != c.want {
			t.Errorf("%s: %q, want %q", c.path, got, c.want)
		}
	}
}

// TestSidecarChatTemplate covers the chat template as a string, a list of
// named templates, a .jinja file, and none.
func TestSidecarChatTemplate(t *testing.T) {
	for _, c := range []struct {
		name, config, jinja, want string
		wantErr                   bool
	}{
		{"string", `{"chat_template":"A"}`, "", "A", false},
		{"named", `{"chat_template":[{"name":"tool_use","template":"T"},{"name":"default","template":"D"}]}`, "", "D", false},
		{"named without default", `{"chat_template":[{"name":"tool_use","template":"T"}]}`, "", "", true},
		{"jinja file", `{"bos_token":"<s>"}`, "J", "J", false},
		{"config wins over file", `{"chat_template":"A"}`, "J", "A", false},
		{"none", `{}`, "", "", false},
	} {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "tokenizer_config.json"), []byte(c.config), 0o644); err != nil {
			t.Fatal(err)
		}
		if c.jinja != "" {
			if err := os.WriteFile(filepath.Join(dir, "chat_template.jinja"), []byte(c.jinja), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		got, err := sidecarChatTemplate(dir)
		if (err != nil) != c.wantErr || got != c.want {
			t.Errorf("%s: %q, %v; want %q, error %v", c.name, got, err, c.want, c.wantErr)
		}
	}
	if got, err := sidecarChatTemplate(t.TempDir()); err != nil || got != "" {
		t.Errorf("no sidecar files: %q, %v", got, err)
	}
}
