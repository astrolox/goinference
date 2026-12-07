package engine

import (
	"encoding/binary"
	"fmt"
	"math"
	"testing"

	"github.com/astrolox/goinference/format"
	"github.com/astrolox/goinference/format/gguf"
	"github.com/astrolox/goinference/internal/ggufgen"
	"github.com/astrolox/goinference/model"
	"github.com/astrolox/goinference/sample"
)

// A small synthetic llama checkpoint that drives the concurrent code paths
// quickly, for use under -race.

func raceFixture(t *testing.T) string {
	t.Helper()
	const vocab, embd, heads, kvHeads, layers, ffn, ctx = 64, 64, 2, 1, 1, 256, 64
	headDim := embd / heads
	kvDim, outDim := headDim*kvHeads, headDim*heads
	ramp := func(n int) []float32 {
		vs := make([]float32, n)
		for i := range vs {
			vs[i] = float32(i%97) * 0.001
		}
		return vs
	}
	f32b := func(vs ...float32) []byte {
		out := make([]byte, 4*len(vs))
		for i, v := range vs {
			binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
		}
		return out
	}
	kvs := []ggufgen.KVSpec{
		{Key: "general.architecture", Kind: format.KindString, Body: func(w *ggufgen.Writer) { w.Str("llama") }},
		{Key: "llama.context_length", Kind: format.KindUint32, Body: func(w *ggufgen.Writer) { w.U32(uint32(ctx)) }},
		{Key: "llama.embedding_length", Kind: format.KindUint32, Body: func(w *ggufgen.Writer) { w.U32(uint32(embd)) }},
		{Key: "llama.block_count", Kind: format.KindUint32, Body: func(w *ggufgen.Writer) { w.U32(uint32(layers)) }},
		{Key: "llama.feed_forward_length", Kind: format.KindUint32, Body: func(w *ggufgen.Writer) { w.U32(uint32(ffn)) }},
		{Key: "llama.attention.head_count", Kind: format.KindUint32, Body: func(w *ggufgen.Writer) { w.U32(uint32(heads)) }},
		{Key: "llama.attention.head_count_kv", Kind: format.KindUint32, Body: func(w *ggufgen.Writer) { w.U32(uint32(kvHeads)) }},
		{Key: "llama.attention.layer_norm_rms_epsilon", Kind: format.KindFloat32, Body: func(w *ggufgen.Writer) { w.F32(0.00001) }},
		{Key: "llama.rope.freq_base", Kind: format.KindFloat32, Body: func(w *ggufgen.Writer) { w.F32(10000) }},
		{Key: "tokenizer.ggml.model", Kind: format.KindString, Body: func(w *ggufgen.Writer) { w.Str("llama") }},
		{Key: "tokenizer.ggml.tokens", Kind: format.KindArray, Body: func(w *ggufgen.Writer) {
			w.U32(uint32(format.KindString))
			w.U64(uint64(vocab))
			for i := 0; i < vocab; i++ {
				w.Str(fmt.Sprintf("tok%d", i))
			}
		}},
		{Key: "tokenizer.ggml.scores", Kind: format.KindArray, Body: func(w *ggufgen.Writer) {
			w.U32(uint32(format.KindFloat32))
			w.U64(uint64(vocab))
			for i := 0; i < vocab; i++ {
				w.F32(-1)
			}
		}},
	}
	tensors := []ggufgen.TensorSpec{
		{Name: "token_embd.weight", FileOrder: []uint64{uint64(embd), uint64(vocab)},
			Dtype: ggufgen.Dtype(gguf.F32), Data: f32b(ramp(embd * vocab)...)},
		{Name: "output_norm.weight", FileOrder: []uint64{uint64(embd)},
			Dtype: ggufgen.Dtype(gguf.F32), Data: f32b(ramp(embd)...)},
		{Name: "output.weight", FileOrder: []uint64{uint64(embd), uint64(vocab)},
			Dtype: ggufgen.Dtype(gguf.F32), Data: f32b(ramp(embd * vocab)...)},
	}
	add := func(name string, dims [2]uint64, n int) {
		tensors = append(tensors, ggufgen.TensorSpec{Name: "blk.0." + name,
			FileOrder: dims[:], Dtype: ggufgen.Dtype(gguf.F32), Data: f32b(ramp(n)...)})
	}
	addVec := func(name string, n int) {
		tensors = append(tensors, ggufgen.TensorSpec{Name: "blk.0." + name,
			FileOrder: []uint64{uint64(n)}, Dtype: ggufgen.Dtype(gguf.F32), Data: f32b(ramp(n)...)})
	}
	addVec("attn_norm.weight", embd)
	addVec("ffn_norm.weight", embd)
	add("attn_q.weight", [2]uint64{uint64(embd), uint64(outDim)}, embd*outDim)
	add("attn_k.weight", [2]uint64{uint64(embd), uint64(kvDim)}, embd*kvDim)
	add("attn_v.weight", [2]uint64{uint64(embd), uint64(kvDim)}, embd*kvDim)
	add("attn_output.weight", [2]uint64{uint64(outDim), uint64(embd)}, outDim*embd)
	add("ffn_gate.weight", [2]uint64{uint64(embd), uint64(ffn)}, embd*ffn)
	add("ffn_up.weight", [2]uint64{uint64(embd), uint64(ffn)}, embd*ffn)
	add("ffn_down.weight", [2]uint64{uint64(ffn), uint64(embd)}, ffn*embd)
	return ggufgen.WriteF(t, &ggufgen.Fix{Version: 3, KVs: kvs, Tensors: tensors})
}

// TestRaceBatterySynthetic runs prefill and sampled decoding with four
// workers under both storage modes.
func TestRaceBatterySynthetic(t *testing.T) {
	path := raceFixture(t)
	for _, mode := range []model.Load{model.LoadNative, model.LoadF32} {
		t.Run(string(mode), func(t *testing.T) {
			w, err := (model.GGUFLoader{LoadAs: mode}).Load([]string{path})
			if err != nil {
				t.Fatalf("%s load: %v", mode, err)
			}
			defer w.Close()
			chain, err := sample.NewChain(1.1, 8, 0.9, sample.RandSource(seed32("race battery")))
			if err != nil {
				t.Fatal(err)
			}
			s, err := NewSession(w, Options{Threads: 4, Sampler: chain})
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			if err := s.Prefill([]int32{3, 7, 11, 19}); err != nil {
				t.Fatal(err)
			}
			got, err := s.GreedyRuns(8)
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != 8 {
				t.Fatalf("greedy stream %d, want 8", len(got))
			}
			assertCacheInvariant(t, s)
		})
	}
}
