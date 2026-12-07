package engine

import (
	"slices"
	"testing"

	"github.com/astrolox/goinference/internal/ggufgen"
	"github.com/astrolox/goinference/model"
	"github.com/astrolox/goinference/tensor"
)

func lfm2Fixture() ggufgen.LFMSpec {
	return ggufgen.LFMSpec{Arch: "lfm2", Vocab: 96, Embd: 64, Heads: 4, HeadDim: 16, FFN: 128,
		Ctx: 40, ConvL: 3, KVHeads: []int{0, 2, 0, 2}}
}

func loadFixture(t *testing.T, spec ggufgen.LFMSpec) *model.Weights {
	t.Helper()
	w, err := (model.GGUFLoader{}).Load([]string{ggufgen.WriteF(t, ggufgen.LFM(spec))})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { w.Close() })
	return w
}

func openSession(t *testing.T, w *model.Weights) *Session {
	t.Helper()
	s, err := NewSession(w, Options{Threads: 3})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(s.Close)
	return s
}

func forwardAll(t *testing.T, s *Session, ids []int32) [][]float32 {
	t.Helper()
	var out [][]float32
	for _, id := range ids {
		l, err := s.Forward(id)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, l)
	}
	return out
}

// Layer 0 of an LFM model has no attention projections.
func TestLFM2S4Description(t *testing.T) {
	s := openSession(t, loadFixture(t, lfm2Fixture()))
	if _, err := s.S4Description(); err != nil {
		t.Fatal(err)
	}
}

// checkPrefillIdentity: a prompt processed by Prefill and then decoded
// equals the same tokens run one at a time, bit for bit, convolution history
// included.
func checkPrefillIdentity(t *testing.T, spec ggufgen.LFMSpec) {
	t.Helper()
	ids := []int32{3, 17, 4, 4, 91, 8, 23, 60, 5, 77, 2, 9, 31, 44, 12, 6, 80}
	path := ggufgen.WriteF(t, ggufgen.LFM(spec))
	w, err := (model.GGUFLoader{LoadAs: model.LoadC8}).Load([]string{path})
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	open := func() *Session {
		s, err := NewSession(w, Options{Threads: 3, Policy: tensor.S4Policy{Load: string(model.LoadC8)}})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(s.Close)
		return s
	}
	for _, n := range []int{1, 2, spec.ConvL - 1, spec.ConvL, 12, 17} {
		one := open()
		want := forwardAll(t, one, ids[:n])
		pre := open()
		if err := pre.Prefill(ids[:n]); err != nil {
			t.Fatalf("n=%d: %v", n, err)
		}
		got, err := pre.Forward(ids[n-1]) // the pending token
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want[n-1]) {
			t.Fatalf("n=%d: logits differ after Prefill", n)
		}
		for l, c := range one.conv {
			if c != nil && !slices.Equal(c.state, pre.conv[l].state) {
				t.Fatalf("n=%d: layer %d history differs after Prefill", n, l)
			}
		}
		// and onwards: the next position sees the same cache and history
		next := forwardAll(t, one, []int32{42})[0]
		if after := forwardAll(t, pre, []int32{42})[0]; !slices.Equal(after, next) {
			t.Fatalf("n=%d: the position after Prefill differs", n)
		}
	}
}

func TestLFM2PrefillMatchesTokenByToken(t *testing.T) { checkPrefillIdentity(t, lfm2Fixture()) }

// lfm3Fixture: heads wider than D/H, a sliding layer whose window (3) the
// test prompts outrun, long convolution, post norms, gates, rope factors.
func lfm3Fixture() ggufgen.LFMSpec {
	factors := make([]float32, 16)
	for i := range factors {
		factors[i] = 1
		if i >= 8 {
			factors[i] = 1e30
		}
	}
	return ggufgen.LFMSpec{Arch: "lfm3", Vocab: 96, Embd: 64, Heads: 4, HeadDim: 32, FFN: 128, Ctx: 40,
		ConvL: 7, KVHeads: []int{0, 2, 0, 2, 2}, Window: 3, Sliding: []bool{false, false, false, true, false},
		RopeFactors: factors}
}

func TestLFM3PrefillMatchesTokenByToken(t *testing.T) { checkPrefillIdentity(t, lfm3Fixture()) }
