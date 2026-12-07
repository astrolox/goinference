package engine

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/astrolox/goinference/model"
)

// TestPrefillRowsParallelIdentical: prefill at 8 threads, and the one-token
// Forward loop, give the same cache and logits bit for bit as prefill at one
// thread. The prompt is long enough that attention rows differ widely in
// length.
func TestPrefillRowsParallelIdentical(t *testing.T) {
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	for _, m := range []struct {
		name, file string
		passage    []int32
		ns         []int
	}{
		{"SmolLM2", filepath.Join(home, "models", "bartowski--SmolLM2-135M-Instruct-Q4_K_M.gguf"), accuracyPassageIDs, []int{150, 151, 2, 3, 6, 7}},
		// TinyLlama mixes Q4_K and Q6_K, so both batched kernels run.
		{"TinyLlama", filepath.Join(home, "models", "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"), tinyllamaPassageIDs, []int{150, 9}},
	} {
		t.Run(m.name, func(t *testing.T) { prefillParallelIdentical(t, m.file, m.passage, m.ns) })
	}
}

func prefillParallelIdentical(t *testing.T, file string, passage []int32, ns []int) {
	if _, err := os.Stat(file); err != nil {
		t.Skipf("checkpoint missing: %v", err)
	}
	w, err := (model.GGUFLoader{LoadAs: model.LoadNative}).Load([]string{file})
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	w.Config.ContextLen = 512
	for _, n := range ns { // even, odd, and tiny batches
		ids := append(append([]int32{}, passage...), passage...)[:n]
		open := func(threads int) *Session {
			s, err := NewSession(w, Options{Policy: s4NativeReadPolicy("native", ""), Threads: threads})
			if err != nil {
				t.Fatal(err)
			}
			return s
		}
		s1 := open(1)
		defer s1.Close()
		s8 := open(8)
		defer s8.Close()
		sf := open(8)
		defer sf.Close()
		if err := s1.Prefill(ids); err != nil {
			t.Fatal(err)
		}
		if err := s8.Prefill(ids); err != nil {
			t.Fatal(err)
		}
		if _, err := s1.Decode(); err != nil {
			t.Fatal(err)
		}
		if _, err := s8.Decode(); err != nil {
			t.Fatal(err)
		}
		var lastLogits []float32
		for _, id := range ids {
			if lastLogits, err = sf.Forward(id); err != nil {
				t.Fatal(err)
			}
		}
		same := func(what string, a, b []float32) {
			t.Helper()
			if len(a) != len(b) {
				t.Fatalf("n=%d %s: lengths %d vs %d", n, what, len(a), len(b))
			}
			for i := range a {
				if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
					t.Fatalf("n=%d %s: first difference at %d: %v vs %v", n, what, i, a[i], b[i])
				}
			}
		}
		same("KV keys, 8 threads vs 1", s8.kc, s1.kc)
		same("KV values, 8 threads vs 1", s8.vc, s1.vc)
		same("next logits, 8 threads vs 1", s8.LastLogits(), s1.LastLogits())
		same("KV keys, Forward loop vs prefill", sf.kc, s1.kc)
		same("KV values, Forward loop vs prefill", sf.vc, s1.vc)
		same("next logits, Forward loop vs prefill", lastLogits, s1.LastLogits())
	}
}
