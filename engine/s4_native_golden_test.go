package engine

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/astrolox/goinference/model"
	"github.com/astrolox/goinference/tensor"
)

// Recorded logits of the default policy on Q4_K_M files with native reads:
// per position, the top-1 id and a hash of the logits' bytes. Every path
// must reproduce them bit for bit.
const s4NativeGoldenPath = "testdata/s4_native_logits.json"

// s4NativePositions covers the empty cache, a few cache reads and writes, and
// near ties.
const s4NativePositions = 5

type s4NativePath struct {
	Model  string   `json:"model"`
	Policy string   `json:"policy"`
	Load   string   `json:"load"`
	Top1   []int32  `json:"top1"`
	Hash   []string `json:"sha256_16"`
}

type s4NativeFile struct {
	Note  string         `json:"note"`
	Paths []s4NativePath `json:"paths"`
}

// s4NativeReadPolicy is the default policy with the given read and activation
// settings.
func s4NativeReadPolicy(read, activations string) tensor.S4Policy {
	p := tensor.S4Policy{Read: read, Products: "i16", Accumulator: "i32", Output: "f32",
		Rounding: tensor.RoundNearestEven, Overflow: tensor.OverflowSaturate, Order: "element"}
	p.Activations = activations
	p.Load = "native"
	return p
}

func TestS4NativeLogitGolden(t *testing.T) {
	if testing.Short() {
		t.Skip("slow: real-model runs")
	}
	b, err := os.ReadFile(s4NativeGoldenPath)
	if err != nil {
		t.Fatal(err)
	}
	var golden s4NativeFile
	if err := json.Unmarshal(b, &golden); err != nil {
		t.Fatal(err)
	}
	goldenPaths := map[string]s4NativePath{}
	for _, g := range golden.Paths {
		goldenPaths[g.Model+"/"+g.Policy] = g
	}
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	files := map[string]string{
		"TinyLlama-1.1B": filepath.Join(home, "models", "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"),
		"SmolLM2-135M":   filepath.Join(home, "models", "bartowski--SmolLM2-135M-Instruct-Q4_K_M.gguf"),
	}
	passages := map[string][]int32{
		"TinyLlama-1.1B": tinyllamaPassageIDs,
		"SmolLM2-135M":   accuracyPassageIDs,
	}
	for _, spec := range []struct {
		model  string
		policy tensor.S4Policy
		short  string
	}{
		{"TinyLlama-1.1B", s4NativeReadPolicy("native", ""), "native-i16-i32"},
		{"TinyLlama-1.1B", s4NativeReadPolicy("native", "c8"), "native:c8-i16-i32"},
		{"SmolLM2-135M", s4NativeReadPolicy("native", ""), "native-i16-i32"},
		{"SmolLM2-135M", s4NativeReadPolicy("native", "c8"), "native:c8-i16-i32"},
	} {
		name := spec.model + "/" + spec.short
		t.Run(name, func(t *testing.T) {
			file := files[spec.model]
			if _, err := os.Stat(file); err != nil {
				t.Skipf("checkpoint missing: %v", err)
			}
			w, err := (model.GGUFLoader{LoadAs: model.LoadNative}).Load([]string{file})
			if err != nil {
				t.Fatal(err)
			}
			defer w.Close()
			w.Config.ContextLen = 128
			if spec.policy.ShortName() != spec.short {
				t.Fatalf("short name %s, want %s", spec.policy.ShortName(), spec.short)
			}
			s, err := NewSession(w, Options{Policy: spec.policy, Threads: 8})
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			ids := passages[spec.model]
			top1 := make([]int32, s4NativePositions)
			hash := make([]string, s4NativePositions)
			for i := 0; i < s4NativePositions && i < len(ids)-1; i++ {
				l, err := s.Forward(ids[i])
				if err != nil {
					t.Fatalf("step %d: %v", i, err)
				}
				top1[i], hash[i] = argmax(l), logitHash(l)
			}
			g, ok := goldenPaths[name]
			if !ok {
				t.Fatalf("no golden for %s", name)
			}
			for i := 0; i < s4NativePositions; i++ {
				if hash[i] != g.Hash[i] {
					t.Fatalf("first differing position %d (top-1 %d, golden %d)", i, top1[i], g.Top1[i])
				}
			}
		})
	}
}
