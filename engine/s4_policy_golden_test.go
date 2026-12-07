package engine

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/astrolox/goinference/model"
)

// Recorded logits of named precision policies on real models: per position,
// the top-1 id and a hash of the logits' bytes. Every path must reproduce
// them bit for bit.
//
// The one exception is loading TinyLlama's BF16 file as c8, for which there
// is no recording: one block's scale is below F16's range.
const s4LogitGoldenPath = "testdata/s4_policy_logits.json"

type s4LogitPath struct {
	Model     string   `json:"model"`
	Path      string   `json:"path"`
	Name      string   `json:"name"`
	ShortName string   `json:"short_name"`
	Load      string   `json:"load"`
	File      string   `json:"file"`
	Error     string   `json:"error,omitempty"`
	Top1      []int32  `json:"top1"`
	Hash      []string `json:"sha256_16"`
}

type s4LogitFile struct {
	Note  string        `json:"note"`
	Paths []s4LogitPath `json:"paths"`
}

func logitHash(l []float32) string {
	b := make([]byte, 4*len(l))
	for i, v := range l {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(v))
	}
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:8])
}

// s4RecordedLoad maps the recording's load names to load settings.
var s4RecordedLoad = map[string]model.Load{"native": model.LoadNative, "f32": model.LoadF32, "codes8": model.LoadC8, "codes16": model.LoadC16}

func TestS4PolicyLogitGolden(t *testing.T) {
	if testing.Short() {
		t.Skip("slow: real-model runs")
	}
	b, err := os.ReadFile(s4LogitGoldenPath)
	if err != nil {
		t.Fatal(err)
	}
	var want s4LogitFile
	if err := json.Unmarshal(b, &want); err != nil {
		t.Fatal(err)
	}
	if len(want.Paths) != 16 {
		t.Fatalf("golden has %d paths, want 16", len(want.Paths))
	}
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	hub := filepath.Join(home, ".cache", "huggingface", "hub")
	type files struct {
		twin, q8 string
		ids      []int32
	}
	models := map[string]files{
		"SmolLM2-135M": {
			filepath.Join(home, "models", "HuggingFaceTB--SmolLM2-135M-Instruct-st", "model.safetensors"),
			filepath.Join(home, "models", "Segilmez06--SmolLM2-135M-Instruct-Q8_0", "smollm2-135m-instruct-q8_0.gguf"),
			accuracyPassageIDs},
		"TinyLlama-1.1B": {
			filepath.Join(hub, "models--TinyLlama--TinyLlama-1.1B-Chat-v1.0", "snapshots", "fe8a4ea1ffedaf415f4da2f062534de366a451e6", "model.safetensors"),
			filepath.Join(hub, "models--TheBloke--TinyLlama-1.1B-Chat-v1.0-GGUF", "snapshots", "52e7645ba7c309695bec7ac98f4f005b139cf465", "tinyllama-1.1b-chat-v1.0.Q8_0.gguf"),
			tinyllamaPassageIDs},
	}
	for _, g := range want.Paths {
		t.Run(g.Model+"/"+g.Path, func(t *testing.T) {
			m := models[g.Model]
			file := m.twin
			if strings.HasPrefix(g.Path, "Q8_0") {
				file = m.q8
			}
			if _, err := os.Stat(file); err != nil {
				t.Skipf("checkpoint missing: %v", err)
			}
			load := s4RecordedLoad[g.Load]
			var w *model.Weights
			var err error
			if strings.HasSuffix(file, ".gguf") {
				w, err = (model.GGUFLoader{LoadAs: load}).Load([]string{file})
			} else {
				w, err = (model.SafetensorsLoader{LoadAs: load}).Load([]string{file})
			}
			if g.Error != "" {
				// The exception described above.
				if !strings.Contains(g.Error, "cannot be represented as F16") || load != model.LoadC8 {
					t.Fatalf("unexpected refusal in golden: %s", g.Error)
				}
				if err != nil {
					t.Fatalf("load=c8 should now succeed (the scale rounds to zero): %v", err)
				}
				w.Close()
				t.Logf("recorded as refused (%s); it loads: nothing to compare", g.Error)
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			defer w.Close()
			w.Config.ContextLen = 128
			policy := s4RecordedPolicy(g.Name)
			if policy.ShortName() != g.ShortName {
				t.Fatalf("short name %s, golden %s", policy.ShortName(), g.ShortName)
			}
			s, err := NewSession(w, Options{Policy: policy, Threads: 8})
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			// Only a few positions are checked: each runs the same sections, and the
			// configurations are what give coverage. The recording holds more, so the
			// count can be raised.
			const goldenPositions = 5
			for i := 0; i < goldenPositions && i < len(m.ids)-1; i++ {
				l, err := s.Forward(m.ids[i])
				if err != nil {
					t.Fatalf("step %d: %v", i, err)
				}
				if h := logitHash(l); h != g.Hash[i] {
					t.Fatalf("first differing position %d (top-1 %d, golden %d)", i, argmax(l), g.Top1[i])
				}
			}
		})
	}
}
