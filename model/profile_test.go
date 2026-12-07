package model

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/astrolox/goinference/format"
	"github.com/astrolox/goinference/format/gguf"
	"github.com/astrolox/goinference/internal/ggufgen"
)

// f32b renders float32 values as LE bytes.
func f32b(vs ...float32) []byte {
	var b []byte
	for _, v := range vs {
		var x [4]byte
		binary.LittleEndian.PutUint32(x[:], math.Float32bits(v))
		b = append(b, x[:]...)
	}
	return b
}

// llamaSchedule describes a synthetic llama checkpoint: vocab, embd, heads,
// kvHeads, layers, ffn, ctx — everything derived consistently.
type llamaSchedule struct {
	Vocab, Embd, Heads, KVHeads, Layers, FFN, Ctx int
	HeadDim                                       int
	WithOutput, WithRopeFreqs                     bool
	RopeScaling                                   string
	HeadLength, ValueLength                       int // 0 → omit
	VocabKey                                      int // 0 → omit llama.vocab_size
}

func (s llamaSchedule) fix() *ggufgen.Fix {
	headDim := s.HeadDim
	if headDim == 0 {
		headDim = s.Embd / s.Heads
	}
	kvDim := headDim * s.KVHeads
	outDim := headDim * s.Heads

	kvs := []ggufgen.KVSpec{
		{Key: "general.architecture", Kind: format.KindString, Body: func(w *ggufgen.Writer) { w.Str("llama") }},
		{Key: "llama.context_length", Kind: format.KindUint32, Body: func(w *ggufgen.Writer) { w.U32(uint32(s.Ctx)) }},
		{Key: "llama.embedding_length", Kind: format.KindUint32, Body: func(w *ggufgen.Writer) { w.U32(uint32(s.Embd)) }},
		{Key: "llama.block_count", Kind: format.KindUint32, Body: func(w *ggufgen.Writer) { w.U32(uint32(s.Layers)) }},
		{Key: "llama.feed_forward_length", Kind: format.KindUint32, Body: func(w *ggufgen.Writer) { w.U32(uint32(s.FFN)) }},
		{Key: "llama.attention.head_count", Kind: format.KindUint32, Body: func(w *ggufgen.Writer) { w.U32(uint32(s.Heads)) }},
		{Key: "llama.attention.head_count_kv", Kind: format.KindUint32, Body: func(w *ggufgen.Writer) { w.U32(uint32(s.KVHeads)) }},
		{Key: "llama.attention.layer_norm_rms_epsilon", Kind: format.KindFloat32, Body: func(w *ggufgen.Writer) { w.F32(0.00001) }},
		{Key: "llama.rope.freq_base", Kind: format.KindFloat32, Body: func(w *ggufgen.Writer) { w.F32(10000) }},
		{Key: "tokenizer.ggml.model", Kind: format.KindString, Body: func(w *ggufgen.Writer) { w.Str("llama") }},
		{Key: "tokenizer.ggml.tokens", Kind: format.KindArray, Body: func(w *ggufgen.Writer) {
			w.U32(uint32(format.KindString))
			w.U64(uint64(s.Vocab))
			for i := 0; i < s.Vocab; i++ {
				w.Str(fmt.Sprintf("tok%d", i))
			}
		}},
		{Key: "tokenizer.ggml.scores", Kind: format.KindArray, Body: func(w *ggufgen.Writer) {
			w.U32(uint32(format.KindFloat32))
			w.U64(uint64(s.Vocab))
			for i := 0; i < s.Vocab; i++ {
				w.F32(-1)
			}
		}},
	}
	if s.HeadLength != 0 {
		kvs = append(kvs, ggufgen.KVSpec{
			Key:  "llama.attention.key_length",
			Kind: format.KindUint32,
			Body: func(w *ggufgen.Writer) { w.U32(uint32(s.HeadLength)) },
		})
	}
	if s.ValueLength != 0 {
		kvs = append(kvs, ggufgen.KVSpec{
			Key:  "llama.attention.value_length",
			Kind: format.KindUint32,
			Body: func(w *ggufgen.Writer) { w.U32(uint32(s.ValueLength)) },
		})
	}
	if s.VocabKey != 0 {
		kvs = append(kvs, ggufgen.KVSpec{
			Key:  "llama.vocab_size",
			Kind: format.KindUint32,
			Body: func(w *ggufgen.Writer) { w.U32(uint32(s.VocabKey)) },
		})
	}
	if s.RopeScaling != "" {
		kvs = append(kvs, ggufgen.KVSpec{
			Key:  "llama.rope.scaling.type",
			Kind: format.KindString,
			Body: func(w *ggufgen.Writer) { w.Str(s.RopeScaling) },
		})
	}

	tensors := []ggufgen.TensorSpec{{
		Name:      "token_embd.weight",
		FileOrder: []uint64{uint64(s.Embd), uint64(s.Vocab)},
		Dtype:     ggufgen.Dtype(gguf.F32),
		Data:      f32b(makeF32(s.Embd * s.Vocab)...),
	}, {
		Name:      "output_norm.weight",
		FileOrder: []uint64{uint64(s.Embd)},
		Dtype:     ggufgen.Dtype(gguf.F32),
		Data:      f32b(makeF32(s.Embd)...),
	}}
	if s.WithOutput {
		tensors = append(tensors, ggufgen.TensorSpec{
			Name:      "output.weight",
			FileOrder: []uint64{uint64(s.Embd), uint64(s.Vocab)},
			Dtype:     ggufgen.Dtype(gguf.F32),
			Data:      f32b(makeF32(s.Embd * s.Vocab)...),
		})
	}
	if s.WithRopeFreqs {
		tensors = append(tensors, ggufgen.TensorSpec{
			Name:      "rope_freqs.weight",
			FileOrder: []uint64{uint64(headDim / 2)},
			Dtype:     ggufgen.Dtype(gguf.F32),
			Data:      f32b(makeF32(headDim / 2)...),
		})
	}
	for l := 0; l < s.Layers; l++ {
		b := fmt.Sprintf("blk.%d", l)
		add := func(name string, dims []uint64, n int) {
			tensors = append(tensors, ggufgen.TensorSpec{
				Name:      b + name,
				FileOrder: dims,
				Dtype:     ggufgen.Dtype(gguf.F32),
				Data:      f32b(makeF32(n)...),
			})
		}
		add(".attn_norm.weight", []uint64{uint64(s.Embd)}, s.Embd)
		add(".ffn_norm.weight", []uint64{uint64(s.Embd)}, s.Embd)
		add(".attn_q.weight", []uint64{uint64(s.Embd), uint64(outDim)}, s.Embd*outDim)
		add(".attn_k.weight", []uint64{uint64(s.Embd), uint64(kvDim)}, s.Embd*kvDim)
		add(".attn_v.weight", []uint64{uint64(s.Embd), uint64(kvDim)}, s.Embd*kvDim)
		add(".attn_output.weight", []uint64{uint64(outDim), uint64(s.Embd)}, outDim*s.Embd)
		add(".ffn_gate.weight", []uint64{uint64(s.Embd), uint64(s.FFN)}, s.Embd*s.FFN)
		add(".ffn_up.weight", []uint64{uint64(s.Embd), uint64(s.FFN)}, s.Embd*s.FFN)
		add(".ffn_down.weight", []uint64{uint64(s.FFN), uint64(s.Embd)}, s.FFN*s.Embd)
	}
	return &ggufgen.Fix{Version: 3, KVs: kvs, Tensors: tensors}
}

// makeF32 returns n float32 values forming a ramp.
func makeF32(n int) []float32 {
	vs := make([]float32, n)
	for i := range vs {
		vs[i] = float32(i%97) * 0.001
	}
	return vs
}

func loadFix(t *testing.T, fb *ggufgen.Fix) (*Weights, error) {
	t.Helper()
	path := ggufgen.WriteF(t, fb)
	return GGUFLoader{}.Load([]string{path})
}

func TestLlamaProfileConfigExtraction(t *testing.T) {
	fix := llamaSchedule{Vocab: 32, Embd: 16, Heads: 2, KVHeads: 1, Layers: 2, FFN: 24, Ctx: 128, WithOutput: true}.fix()
	w, err := loadFix(t, fix)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer w.Close()

	c := w.Config
	if c.VocabSize != 32 || c.HiddenSize != 16 || c.NumLayers != 2 || c.NumHeads != 2 || c.NumKVHeads != 1 {
		t.Fatalf("shape fields wrong: %+v", c)
	}
	if c.HeadDim != 8 || c.FFNSize != 24 || c.ContextLen != 128 {
		t.Fatalf("derived dims wrong: %+v", c)
	}
	if c.TieWordEmbeddings != false { // output.weight present
		t.Fatalf("tie = true with output.weight present")
	}
	if c.NormEps != float64(float32(0.00001)) || c.NormStyle != PreRMS || c.Activation != SiLUGated {
		t.Fatalf("norm/activation: %+v", c)
	}
	if c.RoPEBase != 10000 || c.RopePairing != PairedHalves || c.PartialRotaryFactor != 1.0 {
		t.Fatalf("rope: %+v", c)
	}
	if c.QKNorm || c.LogitSoftcap != 0 {
		t.Fatalf("llama must have no QKNorm/softcap: %+v", c)
	}
	if len(c.LayerTypes) != 2 {
		t.Fatalf("layertypes %d", len(c.LayerTypes))
	}
	for _, lt := range c.LayerTypes {
		if lt != FullAttention {
			t.Fatalf("llama layer type %v", lt)
		}
	}
	if w.LoadedCount() != 2*9+3 {
		t.Fatalf("loaded %d, want %d", w.LoadedCount(), 2*9+3)
	}
	if len(w.Manifest) != 0 {
		t.Fatalf("manifest: %+v", w.Manifest)
	}
	if w.Profile != profileLlama || w.Arch != "llama" {
		t.Fatalf("profile %v arch %v", w.Profile, w.Arch)
	}
	// spot-check a mapped tensor's identity
	tq, ok := w.Tensor("blk.1.attn_q.weight")
	if !ok || len(tq.Dims) != 2 || tq.Dims[0] != 16 || tq.Dims[1] != 16 {
		t.Fatalf("attn_q map: %v %v", ok, tq)
	}
}

func TestLlamaProfileTiedEmbeddings(t *testing.T) {
	full := llamaSchedule{Vocab: 32, Embd: 16, Heads: 2, KVHeads: 1, Layers: 1, FFN: 24, Ctx: 64}.fix()
	var pruned []ggufgen.TensorSpec
	for _, ts := range full.Tensors {
		if ts.Name == "output.weight" {
			continue
		}
		pruned = append(pruned, ts)
	}
	full.Tensors = pruned

	w, err := loadFix(t, full)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer w.Close()
	if !w.Config.TieWordEmbeddings {
		t.Fatalf("absent output.weight must tie embeddings")
	}
	// OutProj must not be present as a distinct tensor.
	if _, ok := w.Tensor("output.weight"); ok {
		t.Fatalf("no output.weight expected in the map when absent on disk")
	}
}

func TestLlamaProfileRequiredKeysAggregate(t *testing.T) {
	full := llamaSchedule{Vocab: 8, Embd: 8, Heads: 1, KVHeads: 1, Layers: 1, FFN: 8, Ctx: 16}.fix()
	var pruned []ggufgen.KVSpec
	for _, k := range full.KVs {
		switch k.Key {
		case "llama.block_count", "llama.embedding_length", "llama.attention.head_count_kv",
			"llama.attention.layer_norm_rms_epsilon", "tokenizer.ggml.tokens":
			continue
		}
		pruned = append(pruned, k)
	}
	full.KVs = pruned
	_, err := loadFix(t, full)
	if err == nil {
		t.Fatal("expected aggregated missing-key error")
	}
	for _, want := range []string{"llama.block_count", "llama.embedding_length", "head_count_kv", "rms_epsilon", "tokenizer.ggml.tokens"} {
		if !contains(err.Error(), want) {
			t.Fatalf("aggregated error %q lacks %q", err.Error(), want)
		}
	}
}

func contains(s, sub string) bool { return strings.Contains(s, sub) }

func TestLlamaProfileUnknownArchRefused(t *testing.T) {
	full := llamaSchedule{Vocab: 8, Embd: 8, Heads: 1, KVHeads: 1, Layers: 1, FFN: 8, Ctx: 16}.fix()
	for i := range full.KVs {
		if full.KVs[i].Key == "general.architecture" {
			full.KVs[i] = ggufgen.KVSpec{Key: "general.architecture", Kind: format.KindString, Body: func(w *ggufgen.Writer) { w.Str("gemma2") }}
		}
	}
	_, err := loadFix(t, full)
	if err == nil || !contains(err.Error(), "unsupported architecture") {
		t.Fatalf("unknown arch must refuse loudly: %v", err)
	}
}

func TestLlamaProfileVocabDisagreement(t *testing.T) {
	full := llamaSchedule{Vocab: 8, Embd: 8, Heads: 1, KVHeads: 1, Layers: 1, FFN: 8, Ctx: 16, VocabKey: 99}.fix()
	_, err := loadFix(t, full)
	if err == nil || !contains(err.Error(), "disagrees") {
		t.Fatalf("vocab mismatch must cross-validate: %v", err)
	}
}

func TestLlamaProfileShapeMismatchRefused(t *testing.T) {
	full := llamaSchedule{Vocab: 8, Embd: 8, Heads: 1, KVHeads: 1, Layers: 1, FFN: 8, Ctx: 16}.fix()
	for i := range full.Tensors {
		if full.Tensors[i].Name == "blk.0.attn_q.weight" {
			full.Tensors[i].FileOrder = []uint64{8, 4} // heads*dim is 8, not 4
		}
	}
	_, err := loadFix(t, full)
	if err == nil || !contains(err.Error(), "attn_q") || !contains(err.Error(), "profile expectation") {
		t.Fatalf("shape mismatch must be a hard error: %v", err)
	}
}

func TestLlamaProfileRopeFreqsRefused(t *testing.T) {
	full := llamaSchedule{Vocab: 8, Embd: 8, Heads: 1, KVHeads: 1, Layers: 1, FFN: 8, Ctx: 16, WithRopeFreqs: true}.fix()
	_, err := loadFix(t, full)
	if err == nil || !contains(err.Error(), "rope_freqs") || !contains(err.Error(), "not supported") {
		t.Fatalf("rope_freqs must refuse explicitly: %v", err)
	}
}

func TestLlamaProfileRopeScalingRefused(t *testing.T) {
	full := llamaSchedule{Vocab: 8, Embd: 8, Heads: 1, KVHeads: 1, Layers: 1, FFN: 8, Ctx: 16, RopeScaling: "yarn"}.fix()
	_, err := loadFix(t, full)
	if err == nil || !contains(err.Error(), "yarn") {
		t.Fatalf("rope scaling must refuse: %v", err)
	}
}

func TestLlamaProfileHeadKeyLength(t *testing.T) {
	// explicit key_length = 4 (≠ embd/heads) must be honored and validated.
	full := llamaSchedule{Vocab: 8, Embd: 8, Heads: 1, KVHeads: 1, Layers: 1, FFN: 8, Ctx: 16, HeadLength: 4, ValueLength: 4}.fix()
	// reshape attn tensors to the 4-dim head variant
	for i := range full.Tensors {
		ts := &full.Tensors[i]
		switch ts.Name {
		case "blk.0.attn_q.weight":
			ts.FileOrder = []uint64{8, 4}
			ts.Data = f32b(makeF32(32)...)
		case "blk.0.attn_k.weight", "blk.0.attn_v.weight":
			ts.FileOrder = []uint64{8, 4}
			ts.Data = f32b(makeF32(32)...)
		case "blk.0.attn_output.weight":
			ts.FileOrder = []uint64{4, 8}
			ts.Data = f32b(makeF32(32)...)
		}
	}
	w, err := loadFix(t, full)
	if err != nil {
		t.Fatalf("load with explicit key_length: %v", err)
	}
	defer w.Close()
	if w.Config.HeadDim != 4 {
		t.Fatalf("HeadDim %d, want 4", w.Config.HeadDim)
	}
}

func TestLlamaProfileSplitFilesRefused(t *testing.T) {
	_, err := GGUFLoader{}.Load([]string{"a.gguf", "b.gguf"})
	if err == nil || !contains(err.Error(), "split") {
		t.Fatalf("split refusal: %v", err)
	}
}

func TestLlamaProfileWeightIDDeterministic(t *testing.T) {
	fix := llamaSchedule{Vocab: 8, Embd: 8, Heads: 1, KVHeads: 1, Layers: 1, FFN: 8, Ctx: 16}.fix()
	w1, err := loadFix(t, fix)
	if err != nil {
		t.Fatal(err)
	}
	defer w1.Close()
	w2, err := loadFix(t, fix)
	if err != nil {
		t.Fatal(err)
	}
	defer w2.Close()
	if w1.WeightID != w2.WeightID {
		t.Fatalf("weight hash is not deterministic across parses")
	}
}

func TestDetectIsMagicBased(t *testing.T) {
	g := llamaSchedule{Vocab: 4, Embd: 4, Heads: 1, KVHeads: 1, Layers: 1, FFN: 4, Ctx: 8}.fix()
	gPath := ggufgen.WriteF(t, g)
	l, err := Detect(gPath)
	if err != nil {
		t.Fatalf("detect gguf: %v", err)
	}
	if _, ok := l.(GGUFLoader); !ok {
		t.Fatalf("detect returned %T for a GGUF file", l)
	}
	stPath := t.TempDir() + "/m.safetensors"
	if err := os.WriteFile(stPath, []byte{0x40, 0, 0, 0, 0, 0, 0, 0, '{', '}', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 0o644); err != nil {
		t.Fatal(err)
	}
	l, err = Detect(stPath)
	if err != nil {
		t.Fatalf("detect safetensors: %v", err)
	}
	if _, ok := l.(SafetensorsLoader); !ok {
		t.Fatalf("detect returned %T for a safetensors file", l)
	}
	if _, err := os.Stat("nothing-here.bin"); err == nil {
		t.Fatal("unexpected file")
	}
	if _, err := Detect("nothing-here.bin"); err == nil {
		t.Fatal("detect should fail for missing files")
	}
}
