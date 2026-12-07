package model

import (
	"bytes"
	"reflect"
	"strings"
	"testing"

	"github.com/astrolox/goinference/format"
	"github.com/astrolox/goinference/internal/ggufgen"
)

func lfm2Spec() ggufgen.LFMSpec {
	return ggufgen.LFMSpec{Arch: "lfm2", Vocab: 64, Embd: 64, Heads: 4, HeadDim: 16, FFN: 128,
		Ctx: 32, ConvL: 3, KVHeads: []int{0, 2, 0}}
}

func loadLFM(t *testing.T, fix *ggufgen.Fix, load Load) (*Weights, error) {
	t.Helper()
	w, err := (GGUFLoader{LoadAs: load}).Load([]string{ggufgen.WriteF(t, fix)})
	if err == nil {
		t.Cleanup(func() { w.Close() })
	}
	return w, err
}

func TestLFM2Config(t *testing.T) {
	w, err := loadLFM(t, ggufgen.LFM(lfm2Spec()), LoadNative)
	if err != nil {
		t.Fatal(err)
	}
	c := w.Config
	if want := []LayerType{CausalConv, FullAttention, CausalConv}; !reflect.DeepEqual(c.LayerTypes, want) {
		t.Errorf("layer types %v, want %v", c.LayerTypes, want)
	}
	if c.NumKVHeads != 2 || c.NumHeads != 4 || c.HeadDim != 16 || c.VocabSize != 64 {
		t.Errorf("shape: %+v", c)
	}
	if !c.QKNorm || c.ConvLCache != 3 || !c.TieWordEmbeddings || c.RoPEBase != 1e6 {
		t.Errorf("lfm2 settings: %+v", c)
	}
	// adjacent-pair type, but LFM files rotate split halves
	if w.RopePairing != PairedHalves {
		t.Errorf("rope pairing %v, want PairedHalves", w.RopePairing)
	}
	for _, name := range []string{"FinalNorm", "blk.0.shortconv.in_proj.weight", "blk.0.shortconv.conv.weight",
		"blk.0.shortconv.out_proj.weight", "blk.1.attn_q_norm.weight", "blk.1.attn_k_norm.weight"} {
		if _, ok := w.Tensor(name); !ok {
			t.Errorf("%s not mapped", name)
		}
	}
}

func TestLFM2Refusals(t *testing.T) {
	two := lfm2Spec()
	two.KVHeads = []int{2, 4, 0}
	short := lfm2Spec()
	short.ConvL = 1
	missing := ggufgen.LFM(lfm2Spec())
	for i, ts := range missing.Tensors {
		if ts.Name == "blk.2.shortconv.conv.weight" {
			missing.Tensors = append(missing.Tensors[:i], missing.Tensors[i+1:]...)
			break
		}
	}
	for _, c := range []struct {
		name, want string
		fix        *ggufgen.Fix
	}{
		{"two KV head counts", "head_count_kv", ggufgen.LFM(two)},
		{"conv length 1", "l_cache", ggufgen.LFM(short)},
		{"missing conv tensor", "blk.2 missing shortconv.conv.weight", missing},
	} {
		if _, err := loadLFM(t, c.fix, LoadNative); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: error %v, want one naming %q", c.name, err, c.want)
		}
	}
}

// The convolution weight is F32 under every `load` value.
func TestLFM2LoadsLeaveConvAlone(t *testing.T) {
	ref, err := loadLFM(t, ggufgen.LFM(lfm2Spec()), LoadNative)
	if err != nil {
		t.Fatal(err)
	}
	want, _ := ref.Tensor("blk.0.shortconv.conv.weight")
	for _, load := range []Load{LoadF32, LoadF16, LoadC4, LoadC8, LoadC16, LoadK8, LoadAuto} {
		w, err := loadLFM(t, ggufgen.LFM(lfm2Spec()), load)
		if err != nil {
			t.Errorf("load=%s: %v", load, err)
			continue
		}
		got, _ := w.Tensor("blk.0.shortconv.conv.weight")
		if got.Dtype != want.Dtype || !bytes.Equal(got.Data, want.Data) {
			t.Errorf("load=%s changed the convolution weight (dtype %d)", load, got.Dtype)
		}
	}
}

func lfm3Spec() ggufgen.LFMSpec {
	factors := make([]float32, 16)
	for i := range factors {
		factors[i] = 1
		if i >= 8 {
			factors[i] = 1e30
		}
	}
	return ggufgen.LFMSpec{Arch: "lfm3", Vocab: 64, Embd: 64, Heads: 4, HeadDim: 32, FFN: 128, Ctx: 32,
		ConvL: 7, KVHeads: []int{0, 2, 2, 0}, Window: 3, Sliding: []bool{false, false, true, false}, RopeFactors: factors}
}

func TestLFM3Config(t *testing.T) {
	w, err := loadLFM(t, ggufgen.LFM(lfm3Spec()), LoadNative)
	if err != nil {
		t.Fatal(err)
	}
	c := w.Config
	if want := []LayerType{CausalConv, FullAttention, SlidingWindow, CausalConv}; !reflect.DeepEqual(c.LayerTypes, want) {
		t.Errorf("layer types %v, want %v", c.LayerTypes, want)
	}
	if !c.HeadGate || c.NormStyle != SandwichRMS || c.SlidingWindowSize != 3 || !c.DualRoPE ||
		c.LocalRoPEBase != 1e4 || c.RoPEBase != 1e6 || c.HeadDim != 32 || c.ConvLCache != 7 {
		t.Errorf("lfm3 settings: %+v", c)
	}
	for _, name := range []string{"FinalNorm", "RopeFreqs", "blk.1.attn_gate.weight",
		"blk.0.post_attention_norm.weight", "blk.0.post_ffw_norm.weight"} {
		if _, ok := w.Tensor(name); !ok {
			t.Errorf("%s not mapped", name)
		}
	}
	bare := lfm3Spec()
	bare.NoPostNorms = true
	w, err = loadLFM(t, ggufgen.LFM(bare), LoadNative)
	if err != nil {
		t.Fatal(err)
	}
	if w.Config.NormStyle != PreRMS {
		t.Errorf("without post norms: %v, want PreRMS", w.Config.NormStyle)
	}
}

func TestLFM3Refusals(t *testing.T) {
	drop := func(name string) *ggufgen.Fix {
		fix := ggufgen.LFM(lfm3Spec())
		for i, ts := range fix.Tensors {
			if ts.Name == name {
				fix.Tensors = append(fix.Tensors[:i], fix.Tensors[i+1:]...)
				return fix
			}
		}
		t.Fatalf("fixture has no %s", name)
		return nil
	}
	nonCausal := ggufgen.LFM(lfm3Spec())
	nonCausal.KVs = append(nonCausal.KVs, ggufgen.KVSpec{Key: "lfm3.attention.causal", Kind: format.KindBool,
		Body: func(w *ggufgen.Writer) { w.U8(0) }})
	fused := ggufgen.LFM(lfm3Spec())
	fused.Tensors = append(fused.Tensors, ggufgen.TensorSpec{Name: "blk.1.attn_qkv.weight",
		FileOrder: []uint64{4}, Dtype: 0, Data: make([]byte, 16)})
	noSlide := lfm3Spec()
	noSlide.Sliding = nil
	for _, c := range []struct {
		name, want string
		fix        *ggufgen.Fix
	}{
		{"non-causal", "causal", nonCausal},
		{"fused projections", "attn_qkv", fused},
		{"one post norm", "post_ffw_norm", drop("blk.2.post_ffw_norm.weight")},
		{"no sliding layer", "sliding_window_pattern", ggufgen.LFM(noSlide)},
		{"no head gate", "attn_gate", drop("blk.1.attn_gate.weight")},
		{"no rope factors", "rope_freqs", drop("rope_freqs.weight")},
	} {
		if _, err := loadLFM(t, c.fix, LoadNative); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: error %v, want one naming %q", c.name, err, c.want)
		}
	}
}
