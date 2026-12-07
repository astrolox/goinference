package model

import (
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/astrolox/goinference/format"
	"github.com/astrolox/goinference/format/gguf"
)

// realGGUFPath finds a checkpoint in the local model library, skipping when
// absent.
func realGGUFPath(t *testing.T, name string) string {
	t.Helper()
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	p := home + "/models/" + name
	if _, err := os.Stat(p); err != nil {
		t.Skipf("checkpoint %s not present", name)
	}
	return p
}

// llamaRequiredKeys are the metadata keys a llama GGUF must have.
func llamaRequiredKeys() []string {
	return []string{
		"llama.embedding_length",
		"llama.block_count",
		"llama.attention.head_count",
		"llama.rope.freq_base",
	}
}

// TestRealSmolLM2Conformance parses a real file and checks its tensor
// accounting, dtypes and llama metadata.
func TestRealSmolLM2Conformance(t *testing.T) {
	path := realGGUFPath(t, "bartowski--SmolLM2-135M-Instruct-Q4_K_M.gguf")
	c, err := gguf.Open(path)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer c.Close()

	// The architecture key selects the profile.
	arch, ok := c.KV["general.architecture"]
	if !ok || arch.Kind != format.KindString {
		t.Fatalf("general.architecture missing (got %+v)", arch)
	}
	if arch.String != "llama" {
		t.Fatalf("architecture %q, want llama", arch.String)
	}
	if c.Alignment&(c.Alignment-1) != 0 {
		t.Fatalf("alignment %d not a power of two", c.Alignment)
	}

	// Every tensor: dtype accepted, sensible dimensions, data in bounds.
	typeHist := map[string]int{}
	var totalBytes int64
	for i, tr := range c.Tensors {
		if len(tr.Dims) < 1 || len(tr.Dims) > 4 {
			t.Fatalf("tensor %d %q dims %v outside [1,4]", i, tr.Name, tr.Dims)
		}
		for _, d := range tr.Dims {
			if d <= 0 {
				t.Fatalf("tensor %d %q has non-positive dim", i, tr.Name)
			}
		}
		if _, err := DTypePolicy(tr.Dtype); err != nil {
			t.Fatalf("tensor %d %q rejected by policy: %v", i, tr.Name, err)
		}
		typeHist[gguf.Name(tr.Dtype)]++
		totalBytes += int64(len(tr.Data))
		if len(tr.Data) == 0 {
			t.Fatalf("tensor %d %q has empty data", i, tr.Name)
		}
	}
	st, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("parsed %d tensors, %d tensor bytes, file %d B, align %d, histogram %v",
		len(c.Tensors), totalBytes, st.Size(), c.Alignment, typeHist)

	// Dimensions are stored inner first: record[0] is in_features.
	pin := map[string][]int64{
		"token_embd.weight":        {576, 49152},
		"blk.0.attn_norm.weight":   {576},
		"blk.0.attn_k.weight":      {576, 192},
		"blk.0.attn_v.weight":      {576, 192},
		"blk.0.attn_q.weight":      {576, 576},
		"blk.0.attn_output.weight": {576, 576},
		"blk.0.ffn_down.weight":    {1536, 576},
		"blk.0.ffn_up.weight":      {576, 1536},
		"output_norm.weight":       {576}, // SmolLM2 ties output to token_embd
	}
	for name, want := range pin {
		got, err := c.Tensor(name)
		if err != nil {
			t.Fatalf("pinned tensor %q missing: %v", name, err)
		}
		if len(got.Dims) != len(want) {
			t.Fatalf("tensor %q dims %v, want %v", name, got.Dims, want)
		}
		for i := range want {
			if got.Dims[i] != want[i] {
				t.Fatalf("tensor %q dims %v, want %v", name, got.Dims, want)
			}
		}
	}

	for _, k := range llamaRequiredKeys() {
		if _, ok := c.KV[k]; !ok {
			t.Errorf("required llama KV key %q missing (have keys: %v)", k, keysMatching(c.KV, "llama."))
		}
	}
}

// keysMatching returns the sorted KV keys with the given prefix, for failure
// diagnostics only.
func keysMatching(kv map[string]format.TypedValue, prefix string) []string {
	var out []string
	for k := range kv {
		if len(k) >= len(prefix) && k[:len(prefix)] == prefix {
			out = append(out, k)
		}
	}
	sortStrings(out)
	if len(out) > 12 {
		out = append(out[:12], fmt.Sprintf("… (+%d more)", len(out)-12))
	}
	return out
}

func sortStrings(s []string) {
	for i := 1; i < len(s); i++ {
		for j := i; j > 0 && s[j] < s[j-1]; j-- {
			s[j], s[j-1] = s[j-1], s[j]
		}
	}
}

// TestRealGGUFSweep parses every checkpoint in the local library: each opens
// and every tensor's dtype is accepted.
func TestRealGGUFSweep(t *testing.T) {
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	entries, err := os.ReadDir(home + "/models")
	if err != nil {
		t.Skip("model library missing")
	}
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() {
			continue
		}
		if !strings.HasSuffix(name, ".gguf") {
			continue
		}
		if name == "bartowski--SmolLM2-135M-Instruct-Q4_K_M.gguf" {
			continue // covered by TestRealSmolLM2Conformance
		}
		t.Run(name, func(t *testing.T) {
			c, err := gguf.Open(home + "/models/" + name)
			if err != nil {
				t.Errorf("open: %v", err)
				return
			}
			defer c.Close()
			if arch, ok := c.KV["general.architecture"]; !ok || arch.Kind != format.KindString || arch.String == "" {
				t.Errorf("general.architecture invalid")
			}
			hist := map[string]int{}
			for i, tr := range c.Tensors {
				if len(tr.Data) == 0 {
					t.Errorf("tensor %d %q: empty data", i, tr.Name)
				}
				if _, err := DTypePolicy(tr.Dtype); err != nil {
					t.Errorf("tensor %d %q: %v", i, tr.Name, err)
				}
				hist[gguf.Name(tr.Dtype)]++
			}
			t.Logf("tensors=%d align=%d arch=%s hist=%v", len(c.Tensors), c.Alignment, c.KV["general.architecture"].String, hist)
		})
	}
}

// TestRealTinyLlamaLoad loads TinyLlama Q4_K_M and checks the extracted
// config against its known hyperparameters, an empty skip list and a stable
// hash.
func TestRealTinyLlamaLoad(t *testing.T) {
	path := realGGUFPath(t, "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")
	w, err := GGUFLoader{}.Load([]string{path})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer w.Close()

	c := w.Config
	// TinyLlama-v1.0 hyperparameters (llama-style, GQA 4 kv heads):
	want := map[string]int{
		"VocabSize":  32000,
		"HiddenSize": 2048,
		"NumLayers":  22,
		"NumHeads":   32,
		"NumKVHeads": 4,
		"HeadDim":    64,
		"FFNSize":    5632,
		"ContextLen": 2048,
	}
	got := map[string]int{
		"VocabSize": c.VocabSize, "HiddenSize": c.HiddenSize,
		"NumLayers": c.NumLayers, "NumHeads": c.NumHeads,
		"NumKVHeads": c.NumKVHeads, "HeadDim": c.HeadDim,
		"FFNSize": c.FFNSize, "ContextLen": c.ContextLen,
	}
	for k, v := range want {
		if got[k] != v {
			t.Errorf("Config.%s = %d, want %d", k, got[k], v)
		}
	}
	if c.TieWordEmbeddings {
		t.Errorf("TinyLlama is untied; got tie=%t", c.TieWordEmbeddings)
	}
	if c.NormStyle != PreRMS || c.Activation != SiLUGated || c.QKNorm || c.LogitSoftcap != 0 {
		t.Errorf("llama recipe flags wrong: %+v", c)
	}
	if len(c.LayerTypes) != 22 {
		t.Errorf("LayerTypes %d, want 22", len(c.LayerTypes))
	}
	for i, lt := range c.LayerTypes {
		if lt != FullAttention {
			t.Errorf("LayerTypes[%d]=%v want FullAttention", i, lt)
		}
	}
	// the config hash is stable
	ch1 := c.Hash()
	ch2 := c.Hash()
	if ch1 != ch2 {
		t.Errorf("Config.Hash() is unstable")
	}

	t.Logf("config: %#v", *c)

	// A pure language checkpoint: nothing is skipped.
	if len(w.Manifest) != 0 {
		t.Errorf("unexpected manifest: %+v", w.Manifest)
	}
	t.Logf("weight: id=%x ll-bytes=%d tensors=%d", w.WeightID, w.LLBytes, w.LoadedCount())

	// The recorded weight hash of this exact file.
	rec := [32]byte{}
	recStr := "7cea0a660a826f6296ff05c77294b63afa8f6ecc626e28c152a84549517c31e2"
	for i := 0; i < 32; i++ {
		fmt.Sscanf(recStr[i*2:i*2+2], "%02x", &rec[i])
	}
	if w.WeightID != rec {
		t.Errorf("TinyLlama weight hash drifted: got %x, recorded %s (the file or the hashing changed)", w.WeightID, recStr)
	}
}
