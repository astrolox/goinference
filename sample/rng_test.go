package sample

import (
	"crypto/sha256"
	"testing"
)

// TestChaCha8Deterministic: the seed alone determines the whole stream.
func TestChaCha8Deterministic(t *testing.T) {
	seed := sha256.Sum256([]byte("rng determinism"))
	a := NewSource(seed)
	b := NewSource(seed)
	for i := 0; i < 1000; i++ {
		if ua, ub := a.Uint64(), b.Uint64(); ua != ub {
			t.Fatalf("streams diverged at %d: %v vs %v", i, ua, ub)
		}
	}
	other := sha256.Sum256([]byte("other seed"))
	c := NewSource(other)
	if ua, uc := NewSource(seed).Uint64(), c.Uint64(); ua == uc {
		t.Fatal("different seeds produced identical first words")
	}
}
