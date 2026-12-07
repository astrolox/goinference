package engine

// TestS4ReferenceFastIdentity: a session's logits are the same bit for bit
// with the optimised paths and with the reference forced. This covers the
// epilogues fused around the products, including their row ranges, which
// tests of the products alone cannot see.

import (
	"math"
	"testing"

	"github.com/astrolox/goinference/model"
)

func TestS4ReferenceFastIdentity(t *testing.T) {
	path := raceFixture(t)
	run := func(ref bool) []float32 {
		t.Helper()
		pol := s4F32Policy("c4", "c4", "i16", "i32")
		if ref {
			pol = pol.WithReference()
		}
		w, err := (model.GGUFLoader{LoadAs: model.LoadC4}).Load([]string{path})
		if err != nil {
			t.Fatal(err)
		}
		defer w.Close()
		s, err := NewSession(w, Options{Policy: pol, Threads: 2})
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		if err := s.Prefill([]int32{3, 7, 11, 19}); err != nil {
			t.Fatal(err)
		}
		out := append([]float32(nil), s.LastLogits()...)
		for i := int32(5); i < 7; i++ {
			l, err := s.Forward(i)
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, l...)
		}
		return out
	}
	fast, ref := run(false), run(true)
	if len(fast) != len(ref) {
		t.Fatalf("logit counts differ: %d vs %d", len(fast), len(ref))
	}
	for i := range fast {
		if math.Float32bits(fast[i]) != math.Float32bits(ref[i]) {
			t.Fatalf("logit %d differs: policy %v (%x), reference %v (%x) — the epilogue range or its fallback branch diverges",
				i, fast[i], math.Float32bits(fast[i]), ref[i], math.Float32bits(ref[i]))
		}
	}
}
