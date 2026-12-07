package ggufgen

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/astrolox/goinference/format"
)

// LFMSpec describes a synthetic lfm2 or lfm3 checkpoint with all tensors
// F32.
type LFMSpec struct {
	Arch                                         string // "lfm2" or "lfm3"
	Vocab, Embd, Heads, HeadDim, FFN, Ctx, ConvL int
	KVHeads                                      []int     // per layer; 0 = convolution layer
	Window                                       int       // lfm3: sliding window size
	Sliding                                      []bool    // lfm3: which layers slide
	NoPostNorms                                  bool      // lfm3: leave out both post norms
	RopeFactors                                  []float32 // lfm3: rope_freqs.weight (HeadDim/2)
}

const gF32 = 0 // GGUF tensor type id of F32

func u32KV(key string, v int) KVSpec {
	return KVSpec{Key: key, Kind: format.KindUint32, Body: func(w *Writer) { w.U32(uint32(v)) }}
}

func f32KV(key string, v float32) KVSpec {
	return KVSpec{Key: key, Kind: format.KindFloat32, Body: func(w *Writer) { w.F32(v) }}
}

func strKV(key, v string) KVSpec {
	return KVSpec{Key: key, Kind: format.KindString, Body: func(w *Writer) { w.Str(v) }}
}

func arrKV(key string, elem format.Kind, n int, each func(w *Writer, i int)) KVSpec {
	return KVSpec{Key: key, Kind: format.KindArray, Body: func(w *Writer) {
		w.U32(uint32(elem))
		w.U64(uint64(n))
		for i := 0; i < n; i++ {
			each(w, i)
		}
	}}
}

// LFM renders the checkpoint with fixed pseudo-random weights.
func LFM(s LFMSpec) *Fix {
	r := rand.New(rand.NewPCG(86, 1))
	var tensors []TensorSpec
	add := func(name string, gen func() float32, dims ...int) {
		n, fo := 1, make([]uint64, len(dims))
		for i, d := range dims {
			n *= d
			fo[i] = uint64(d)
		}
		data := make([]byte, 4*n)
		for i := 0; i < n; i++ {
			binary.LittleEndian.PutUint32(data[4*i:], math.Float32bits(gen()))
		}
		tensors = append(tensors, TensorSpec{Name: name, FileOrder: fo, Dtype: gF32, Data: data})
	}
	mat := func(name string, cols, rows int) {
		scale := float32(1 / math.Sqrt(float64(cols)))
		add(name, func() float32 { return float32(r.NormFloat64()) * scale }, cols, rows)
	}
	norm := func(name string, n int) {
		add(name, func() float32 { return 0.5 + r.Float32() }, n)
	}
	a := s.Arch
	layers := len(s.KVHeads)
	kvs := []KVSpec{
		strKV("general.architecture", a),
		u32KV(a+".block_count", layers),
		u32KV(a+".context_length", s.Ctx),
		u32KV(a+".embedding_length", s.Embd),
		u32KV(a+".feed_forward_length", s.FFN),
		u32KV(a+".attention.head_count", s.Heads),
		arrKV(a+".attention.head_count_kv", format.KindUint32, layers, func(w *Writer, i int) { w.U32(uint32(s.KVHeads[i])) }),
		f32KV(a+".attention.layer_norm_rms_epsilon", 1e-5),
		f32KV(a+".rope.freq_base", 1e6),
		u32KV(a+".shortconv.l_cache", s.ConvL),
		strKV("tokenizer.ggml.model", "gpt2"),
		strKV("tokenizer.ggml.pre", "lfm2"),
		arrKV("tokenizer.ggml.tokens", format.KindString, s.Vocab, func(w *Writer, i int) { w.Str(fmt.Sprintf("tok%d", i)) }),
		arrKV("tokenizer.ggml.merges", format.KindString, 1, func(w *Writer, i int) { w.Str("t o") }),
	}
	if s.HeadDim != s.Embd/s.Heads {
		kvs = append(kvs, u32KV(a+".attention.key_length", s.HeadDim),
			u32KV(a+".attention.value_length", s.HeadDim), u32KV(a+".rope.dimension_count", s.HeadDim))
	}
	mat("token_embd.weight", s.Embd, s.Vocab)
	if a == "lfm2" {
		norm("token_embd_norm.weight", s.Embd)
	} else {
		norm("output_norm.weight", s.Embd)
		kvs = append(kvs, f32KV(a+".rope.freq_base_swa", 1e4), u32KV(a+".attention.sliding_window", s.Window),
			arrKV(a+".attention.sliding_window_pattern", format.KindBool, layers, func(w *Writer, i int) {
				if i < len(s.Sliding) && s.Sliding[i] {
					w.U8(1)
				} else {
					w.U8(0)
				}
			}))
		if s.RopeFactors != nil {
			i := -1
			add("rope_freqs.weight", func() float32 { i++; return s.RopeFactors[i] }, len(s.RopeFactors))
		}
	}
	for l, kv := range s.KVHeads {
		p := fmt.Sprintf("blk.%d.", l)
		norm(p+"attn_norm.weight", s.Embd)
		norm(p+"ffn_norm.weight", s.Embd)
		if a == "lfm3" && !s.NoPostNorms {
			norm(p+"post_attention_norm.weight", s.Embd)
			norm(p+"post_ffw_norm.weight", s.Embd)
		}
		if kv == 0 {
			mat(p+"shortconv.in_proj.weight", s.Embd, 3*s.Embd)
			// {taps, channels}: values near 1/taps so history matters
			add(p+"shortconv.conv.weight", func() float32 { return float32(r.NormFloat64()) }, s.ConvL, s.Embd)
			mat(p+"shortconv.out_proj.weight", s.Embd, s.Embd)
		} else {
			mat(p+"attn_q.weight", s.Embd, s.Heads*s.HeadDim)
			mat(p+"attn_k.weight", s.Embd, kv*s.HeadDim)
			mat(p+"attn_v.weight", s.Embd, kv*s.HeadDim)
			mat(p+"attn_output.weight", s.Heads*s.HeadDim, s.Embd)
			norm(p+"attn_q_norm.weight", s.HeadDim)
			norm(p+"attn_k_norm.weight", s.HeadDim)
			if a == "lfm3" {
				mat(p+"attn_gate.weight", s.Embd, s.Heads)
			}
		}
		mat(p+"ffn_gate.weight", s.Embd, s.FFN)
		mat(p+"ffn_up.weight", s.Embd, s.FFN)
		mat(p+"ffn_down.weight", s.FFN, s.Embd)
	}
	return &Fix{Version: 3, KVs: kvs, Tensors: tensors}
}
