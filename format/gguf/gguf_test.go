package gguf

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"reflect"
	"testing"

	"github.com/astrolox/goinference/format"
	"github.com/astrolox/goinference/internal/ggufgen"
)

// mustOpen builds the fixture, writes it, and opens it with the parser
// under test.
func mustOpen(t *testing.T, fb *ggufgen.Fix) *Container {
	t.Helper()
	path := ggufgen.WriteF(t, fb)
	c, err := Open(path)
	if err != nil {
		t.Fatalf("fixture should open cleanly, got: %v", err)
	}
	t.Cleanup(func() { _ = c.Close() })
	return c
}

// mustFail asserts a parse error containing want.
func mustFail(t *testing.T, fb *ggufgen.Fix, want string) string {
	t.Helper()
	data := fb.Build()
	path := t.TempDir() + "/bad.gguf"
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	c, err := Open(path)
	if err == nil {
		_ = c.Close()
		t.Fatalf("expected an error containing %q, got a clean parse", want)
	}
	msg := err.Error()
	if !bytes.Contains([]byte(msg), []byte(want)) {
		t.Fatalf("error %q does not mention %q", msg, want)
	}
	return msg
}

// f32slice renders float32 values as LE bytes.
func f32slice(vs ...float32) []byte {
	var b bytes.Buffer
	for _, v := range vs {
		var x [4]byte
		binary.LittleEndian.PutUint32(x[:], math.Float32bits(v))
		b.Write(x[:])
	}
	return b.Bytes()
}

// allKinds covers every metadata value type, plus an unknown key.
func allKinds() []ggufgen.KVSpec {
	add := func(key string, kind format.Kind, body func(w *ggufgen.Writer)) ggufgen.KVSpec {
		return ggufgen.KVSpec{Key: key, Kind: kind, Body: body}
	}
	return []ggufgen.KVSpec{
		add("general.architecture", format.KindString, func(w *ggufgen.Writer) { w.Str("llama") }),
		add("test.u8", format.KindUint8, func(w *ggufgen.Writer) { w.U8(7) }),
		add("test.i8", format.KindInt8, func(w *ggufgen.Writer) { w.U8(0xF9) }),
		add("test.u16", format.KindUint16, func(w *ggufgen.Writer) { w.U16(7) }),
		add("test.i16", format.KindInt16, func(w *ggufgen.Writer) { w.U16(0xFFF9) }),
		add("test.u32", format.KindUint32, func(w *ggufgen.Writer) { w.U32(7) }),
		add("test.i32", format.KindInt32, func(w *ggufgen.Writer) { w.U32(0xFFFFFFF9) }),
		add("test.f32", format.KindFloat32, func(w *ggufgen.Writer) { w.F32(1.5) }),
		add("test.bool", format.KindBool, func(w *ggufgen.Writer) { w.U8(1) }),
		add("test.bool.false", format.KindBool, func(w *ggufgen.Writer) { w.U8(0) }),
		add("test.str", format.KindString, func(w *ggufgen.Writer) { w.Str("hello") }),
		add("test.u64", format.KindUint64, func(w *ggufgen.Writer) { w.U64(7) }),
		add("test.i64", format.KindInt64, func(w *ggufgen.Writer) { w.U64(0xFFFFFFFFFFFFFFF9) }),
		add("test.f64", format.KindFloat64, func(w *ggufgen.Writer) { w.F64(2.5) }),
		add("test.arr.str", format.KindArray, func(w *ggufgen.Writer) {
			w.U32(uint32(format.KindString))
			w.U64(2)
			w.Str("ĥey") // non-ASCII payload bytes
			w.Str("there")
		}),
		add("test.arr.u32", format.KindArray, func(w *ggufgen.Writer) {
			w.U32(uint32(format.KindUint32))
			w.U64(2)
			w.U32(11)
			w.U32(22)
		}),
		add("test.arr.f32", format.KindArray, func(w *ggufgen.Writer) {
			w.U32(uint32(format.KindFloat32))
			w.U64(1)
			w.F32(-0.5)
		}),
		add("custom.unknownkey", format.KindString, func(w *ggufgen.Writer) { w.Str("preserved") }),
	}
}

func wantKV() map[string]format.TypedValue {
	return map[string]format.TypedValue{
		"general.architecture": {Kind: format.KindString, String: "llama"},
		"test.u8":              {Kind: format.KindUint8, Scalar: uint8(7)},
		"test.i8":              {Kind: format.KindInt8, Scalar: int8(-7)},
		"test.u16":             {Kind: format.KindUint16, Scalar: uint16(7)},
		"test.i16":             {Kind: format.KindInt16, Scalar: int16(-7)},
		"test.u32":             {Kind: format.KindUint32, Scalar: uint32(7)},
		"test.i32":             {Kind: format.KindInt32, Scalar: int32(-7)},
		"test.f32":             {Kind: format.KindFloat32, Scalar: float32(1.5)},
		"test.bool":            {Kind: format.KindBool, Scalar: true},
		"test.bool.false":      {Kind: format.KindBool, Scalar: false},
		"test.str":             {Kind: format.KindString, String: "hello"},
		"test.u64":             {Kind: format.KindUint64, Scalar: uint64(7)},
		"test.i64":             {Kind: format.KindInt64, Scalar: int64(-7)},
		"test.f64":             {Kind: format.KindFloat64, Scalar: float64(2.5)},
		"test.arr.str": {Kind: format.KindArray, Array: []format.TypedValue{
			{Kind: format.KindString, String: "ĥey"},
			{Kind: format.KindString, String: "there"},
		}},
		"test.arr.u32": {Kind: format.KindArray, Array: []format.TypedValue{
			{Kind: format.KindUint32, Scalar: uint32(11)},
			{Kind: format.KindUint32, Scalar: uint32(22)},
		}},
		"test.arr.f32": {Kind: format.KindArray, Array: []format.TypedValue{
			{Kind: format.KindFloat32, Scalar: float32(-0.5)},
		}},
		"custom.unknownkey": {Kind: format.KindString, String: "preserved"},
	}
}

func TestValidFileAllKindsAndTwoDTensor(t *testing.T) {
	fb := &ggufgen.Fix{
		Version: 3,
		KVs:     allKinds(),
		Tensors: []ggufgen.TensorSpec{
			{
				// The record's dimension order is [in=8, out=4], inner first.
				Name:      "token_embd.weight",
				FileOrder: []uint64{8, 4},
				Dtype:     ggufgen.Dtype(F32),
				Data:      f32slice(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32),
			},
		},
	}
	data := fb.Build()
	path := t.TempDir() + "/fixture.gguf"
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	c, err := Open(path)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer c.Close()

	if c.Alignment != 32 {
		t.Fatalf("default alignment: got %d, want 32", c.Alignment)
	}
	if !reflect.DeepEqual(c.KV, wantKV()) {
		t.Fatalf("KV mismatch:\n got %+v\nwant %+v", c.KV, wantKV())
	}
	if len(c.Tensors) != 1 {
		t.Fatalf("tensor count %d, want 1", len(c.Tensors))
	}
	tr := c.Tensors[0]
	if tr.Name != "token_embd.weight" {
		t.Fatalf("name %q", tr.Name)
	}
	if !reflect.DeepEqual(tr.Dims, []int64{8, 4}) {
		t.Fatalf("dims %v, want [8 4] (record order verbatim)", tr.Dims)
	}
	if got, err := c.Tensor("token_embd.weight"); err != nil {
		t.Fatal(err)
	} else if !bytes.Equal(got.Data, fb.Tensors[0].Data) {
		t.Fatalf("tensor data round-trip differs (%d vs %d bytes)", len(got.Data), len(fb.Tensors[0].Data))
	}
}

func TestV2AndV3ParseIdentically(t *testing.T) {
	mk := func(v uint32) *Container {
		return mustOpen(t, &ggufgen.Fix{
			Version: v,
			KVs: []ggufgen.KVSpec{
				{Key: "general.architecture", Kind: format.KindString, Body: func(w *ggufgen.Writer) { w.Str("llama") }},
			},
			Tensors: []ggufgen.TensorSpec{{
				Name:      "blk.0.attn_q.weight",
				FileOrder: []uint64{8, 2},
				Dtype:     ggufgen.Dtype(F32),
				Data:      f32slice(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16),
			}},
		})
	}
	c2, c3 := mk(2), mk(3)
	// The layout is identical: the version must not change parsing.
	if !reflect.DeepEqual(c2.KV, c3.KV) || !reflect.DeepEqual(c2.Tensors, c3.Tensors) {
		t.Fatalf("v2 and v3 parses differ")
	}
}

func TestAlignmentKey(t *testing.T) {
	c := mustOpen(t, &ggufgen.Fix{
		Version: 3,
		Align:   64, // generator injects general.alignment = 64
		KVs: []ggufgen.KVSpec{
			{Key: "general.architecture", Kind: format.KindString, Body: func(w *ggufgen.Writer) { w.Str("llama") }},
		},
		Tensors: []ggufgen.TensorSpec{{
			Name:      "output.weight",
			FileOrder: []uint64{3, 9},
			Dtype:     ggufgen.Dtype(F32),
			Data:      f32slice(square27()...),
		}},
	})
	if c.Alignment != 64 {
		t.Fatalf("alignment %d, want 64 (from general.alignment)", c.Alignment)
	}
	if got := c.KV["general.alignment"]; got.Kind != format.KindUint32 || got.Scalar.(uint32) != 64 {
		t.Fatalf("general.alignment KV: %+v", got)
	}
	// Record [3, 9]: 3 in, 9 out, 27 floats.
	if len(c.Tensors[0].Data) != 27*4 {
		t.Fatalf("tensor byte length %d, want %d", len(c.Tensors[0].Data), 27*4)
	}
}

func square27() []float32 {
	vs := make([]float32, 27)
	for i := range vs {
		vs[i] = float32(i + 1)
	}
	return vs
}

func TestKQuantSizeFormula(t *testing.T) {
	// Q4_K: 256 values and 144 bytes per block. 512×1 is 288 bytes; the fixture's
	// data length checks the formula.
	data := make([]byte, 288)
	for i := range data {
		data[i] = byte(i)
	}
	c := mustOpen(t, &ggufgen.Fix{
		Version: 3,
		KVs: []ggufgen.KVSpec{
			{Key: "general.architecture", Kind: format.KindString, Body: func(w *ggufgen.Writer) { w.Str("llama") }},
		},
		Tensors: []ggufgen.TensorSpec{{
			Name:      "blk.0.attn_q.weight",
			FileOrder: []uint64{512, 1},
			Dtype:     ggufgen.Dtype(Q4_K),
			Data:      data,
		}},
	})
	if len(c.Tensors[0].Data) != 288 {
		t.Fatalf("got %d bytes, want 288", len(c.Tensors[0].Data))
	}
	if !reflect.DeepEqual(c.Tensors[0].Dims, []int64{512, 1}) {
		t.Fatalf("dims %v", c.Tensors[0].Dims)
	}
}

// TestLegacyQuantNarrowRows: q8_0 with 1024-element rows over 16 inner rows
// takes 32·16·34 = 17408 bytes.
func TestLegacyQuantNarrowRows(t *testing.T) {
	data := make([]byte, 32*16*34)
	c := mustOpen(t, &ggufgen.Fix{
		Version: 3,
		KVs: []ggufgen.KVSpec{
			{Key: "general.architecture", Kind: format.KindString, Body: func(w *ggufgen.Writer) { w.Str("qwen35") }},
		},
		Tensors: []ggufgen.TensorSpec{{
			Name:      "blk.0.ssm_alpha.weight",
			FileOrder: []uint64{1024, 16},
			Dtype:     ggufgen.Dtype(Q8_0),
			Data:      data,
		}},
	})
	if len(c.Tensors[0].Data) != 17408 {
		t.Fatalf("got %d bytes, want 17408", len(c.Tensors[0].Data))
	}
	if !reflect.DeepEqual(c.Tensors[0].Dims, []int64{1024, 16}) {
		t.Fatalf("dims %v", c.Tensors[0].Dims)
	}
}

func TestTensorDirectoryOrderNotAssumed(t *testing.T) {
	// Tensor data need not be in directory order: alpha is listed first while
	// beta's data is at the lower offset.
	c := mustOpen(t, &ggufgen.Fix{
		Version: 3,
		KVs: []ggufgen.KVSpec{
			{Key: "general.architecture", Kind: format.KindString, Body: func(w *ggufgen.Writer) { w.Str("llama") }},
		},
		Tensors: []ggufgen.TensorSpec{
			{
				Name:        "alpha.weight",
				FileOrder:   []uint64{4, 1},
				Dtype:       ggufgen.Dtype(F32),
				Data:        f32slice(1, 2, 3, 4),
				OffOverride: ggufgen.Off(32), // second slot
			},
			{
				Name:        "beta.weight",
				FileOrder:   []uint64{4, 1},
				Dtype:       ggufgen.Dtype(F32),
				Data:        f32slice(5, 6, 7, 8),
				OffOverride: ggufgen.Off(0), // listed second, data first
			},
		},
	})
	a, err := c.Tensor("alpha.weight")
	if err != nil || !bytes.Equal(a.Data, f32slice(1, 2, 3, 4)) {
		t.Fatalf("alpha: %v", err)
	}
	b, err := c.Tensor("beta.weight")
	if err != nil || !bytes.Equal(b.Data, f32slice(5, 6, 7, 8)) {
		t.Fatalf("beta: %v", err)
	}
}

func TestEmptyModelAndUnknownTensor(t *testing.T) {
	c := mustOpen(t, &ggufgen.Fix{Version: 3})
	if len(c.Tensors) != 0 || len(c.KV) != 0 {
		t.Fatalf("empty file parsed non-empty")
	}
	if _, err := c.Tensor("nope.weight"); err == nil {
		t.Fatal("expected an error for an unknown tensor name")
	}
}

func TestErrorBattery(t *testing.T) {
	kvLlama := []ggufgen.KVSpec{
		{Key: "general.architecture", Kind: format.KindString, Body: func(w *ggufgen.Writer) { w.Str("llama") }},
	}
	dt := func(v Dtype) ggufgen.Dtype { return ggufgen.Dtype(v) }
	validTensor := ggufgen.TensorSpec{
		Name:      "blk.0.attn_q.weight",
		FileOrder: []uint64{8, 2},
		Dtype:     dt(F32),
		Data:      f32slice(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16),
	}

	cases := []struct {
		name string
		fb   *ggufgen.Fix
		want string
	}{
		{
			name: "bad magic",
			fb:   &ggufgen.Fix{Version: 3, KVs: kvLlama, Tensors: []ggufgen.TensorSpec{validTensor}, Mutate: mutateFirst(4, "XGUF")},
			want: "bad magic",
		},
		{
			name: "unsupported version 4",
			fb:   &ggufgen.Fix{Version: 4, KVs: kvLlama, Tensors: []ggufgen.TensorSpec{validTensor}},
			want: "unsupported version",
		},
		{
			name: "byte-swapped version",
			fb:   &ggufgen.Fix{Version: 0x02000000, KVs: kvLlama, Tensors: []ggufgen.TensorSpec{validTensor}},
			want: "byte-swapped",
		},
		{
			name: "duplicate metadata key",
			fb: &ggufgen.Fix{Version: 3, KVs: append(kvLlama, ggufgen.KVSpec{
				Key: "general.architecture", Kind: format.KindString, Body: func(w *ggufgen.Writer) { w.Str("llama") },
			}), Tensors: []ggufgen.TensorSpec{validTensor}},
			want: "duplicate metadata key",
		},
		{
			name: "empty metadata key",
			fb: &ggufgen.Fix{Version: 3, KVs: []ggufgen.KVSpec{
				{Key: "", Kind: format.KindString, Body: func(w *ggufgen.Writer) { w.Str("x") }},
			}, Tensors: []ggufgen.TensorSpec{validTensor}},
			want: "empty key",
		},
		{
			name: "unknown value type",
			fb: &ggufgen.Fix{Version: 3, KVs: []ggufgen.KVSpec{
				{Key: "x.nope", Kind: format.Kind(13), Body: func(w *ggufgen.Writer) { w.U32(1) }},
			}, Tensors: []ggufgen.TensorSpec{validTensor}},
			want: "unknown metadata value type",
		},
		{
			name: "nested array",
			fb: &ggufgen.Fix{Version: 3, KVs: []ggufgen.KVSpec{
				{Key: "x.nested", Kind: format.KindArray, Body: func(w *ggufgen.Writer) {
					w.U32(uint32(format.KindArray))
					w.U64(1)
					w.U32(uint32(format.KindUint32))
					w.U64(1)
					w.U32(1)
				}},
			}, Tensors: []ggufgen.TensorSpec{validTensor}},
			want: "nested arrays",
		},
		{
			name: "string length over maximum",
			fb: &ggufgen.Fix{Version: 3, KVs: []ggufgen.KVSpec{
				{Key: "x.long", Kind: format.KindString, Body: func(w *ggufgen.Writer) { w.U64(1 << 40) }},
			}, Tensors: []ggufgen.TensorSpec{validTensor}},
			want: "exceeds the 2^30-1 maximum",
		},
		{
			name: "empty tensor name",
			fb: &ggufgen.Fix{Version: 3, KVs: kvLlama, Tensors: []ggufgen.TensorSpec{{
				Name:      "",
				FileOrder: []uint64{8, 2},
				Dtype:     dt(F32),
				Data:      f32slice(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16),
			}}},
			want: "empty name",
		},
		{
			name: "tensor name too long",
			fb: &ggufgen.Fix{Version: 3, KVs: kvLlama, Tensors: []ggufgen.TensorSpec{{
				Name:      string(bytes.Repeat([]byte("a"), 64)),
				FileOrder: []uint64{8, 2},
				Dtype:     dt(F32),
				Data:      f32slice(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16),
			}}},
			want: "want < 64",
		},
		{
			name: "non-printable tensor name",
			fb: &ggufgen.Fix{Version: 3, KVs: kvLlama, Tensors: []ggufgen.TensorSpec{{
				Name:      "blk.0\x00attn",
				FileOrder: []uint64{8, 2},
				Dtype:     dt(F32),
				Data:      f32slice(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16),
			}}},
			want: "non-printable",
		},
		{
			name: "n_dims zero",
			fb: &ggufgen.Fix{Version: 3, KVs: kvLlama, Tensors: []ggufgen.TensorSpec{{
				Name:  "f.weight",
				Dtype: dt(F32),
			}}},
			want: "outside [1,4]",
		},
		{
			name: "n_dims five",
			fb: &ggufgen.Fix{Version: 3, KVs: kvLlama, Tensors: []ggufgen.TensorSpec{{
				Name:      "f.weight",
				FileOrder: []uint64{1, 1, 1, 1, 1},
				Dtype:     dt(F32),
				Data:      f32slice(1),
			}}},
			want: "outside [1,4]",
		},
		{
			name: "zero dimension",
			fb: &ggufgen.Fix{Version: 3, KVs: kvLlama, Tensors: []ggufgen.TensorSpec{{
				Name:      "f.weight",
				FileOrder: []uint64{0, 4},
				Dtype:     dt(F32),
			}}},
			want: "all ne[j] > 0",
		},
		{
			name: "block multiple violation",
			fb: &ggufgen.Fix{Version: 3, KVs: kvLlama, Tensors: []ggufgen.TensorSpec{{
				Name:      "blk.0.attn_q.weight",
				FileOrder: []uint64{1, 260}, // ne0 = 1 % 256 != 0
				Dtype:     dt(Q4_K),
				Data:      make([]byte, 217),
			}}},
			want: "multiple of block_size",
		},
		{
			name: "legacy flattened block multiple violation",
			fb: &ggufgen.Fix{Version: 3, KVs: kvLlama, Tensors: []ggufgen.TensorSpec{{
				Name:      "blk.0.ssm_alpha.weight",
				FileOrder: []uint64{3, 16}, // ne0 = 3 % 32 != 0
				Dtype:     dt(Q8_0),
				Data:      make([]byte, 60),
			}}},
			want: "multiple of block_size",
		},
		{
			name: "duplicate tensor name",
			fb:   &ggufgen.Fix{Version: 3, KVs: kvLlama, Tensors: []ggufgen.TensorSpec{validTensor, validTensor}},
			want: "duplicate name",
		},
		{
			name: "overlapping data ranges",
			fb: &ggufgen.Fix{Version: 3, KVs: kvLlama, Tensors: []ggufgen.TensorSpec{
				{Name: "a.weight", FileOrder: []uint64{8, 2}, Dtype: dt(F32), Data: f32slice(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)},
				{Name: "b.weight", FileOrder: []uint64{8, 2}, Dtype: dt(F32), Data: f32slice(17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32), OffOverride: ggufgen.Off(0)},
			}},
			want: "overlaps",
		},
		{
			name: "tensor data past blob",
			fb: &ggufgen.Fix{Version: 3, KVs: kvLlama, Tensors: []ggufgen.TensorSpec{{
				Name:        "f.weight",
				FileOrder:   []uint64{8, 2},
				Dtype:       dt(F32),
				Data:        f32slice(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16),
				OffOverride: ggufgen.Off(1 << 20),
				BeyondFile:  true,
			}}},
			want: "past the data blob",
		},
		{
			name: "alignment value wrong type",
			fb: &ggufgen.Fix{Version: 3, KVs: []ggufgen.KVSpec{
				{Key: "general.alignment", Kind: format.KindString, Body: func(w *ggufgen.Writer) { w.Str("64") }},
			}, Tensors: []ggufgen.TensorSpec{validTensor}},
			want: "general.alignment has value type string",
		},
		{
			name: "alignment not a power of two",
			fb: &ggufgen.Fix{Version: 3, KVs: []ggufgen.KVSpec{
				{Key: "general.alignment", Kind: format.KindUint32, Body: func(w *ggufgen.Writer) { w.U32(3) }},
			}, Tensors: []ggufgen.TensorSpec{validTensor}},
			want: "nonzero power of two",
		},
		{
			name: "unknown tensor storage type",
			fb: &ggufgen.Fix{Version: 3, KVs: kvLlama, Tensors: []ggufgen.TensorSpec{{
				Name:      "f.weight",
				FileOrder: []uint64{8, 2},
				Dtype:     dt(Dtype(44)),
				Data:      f32slice(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16),
			}}},
			want: "unknown ggml type id 44",
		},
		{
			name: "removed tensor storage type",
			fb: &ggufgen.Fix{Version: 3, KVs: kvLlama, Tensors: []ggufgen.TensorSpec{{
				Name:      "f.weight",
				FileOrder: []uint64{8, 2},
				Dtype:     dt(Dtype(4)),
				Data:      f32slice(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16),
			}}},
			want: "removed ggml type id 4",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mustFail(t, tc.fb, tc.want)
		})
	}
}

// TestTruncation: a valid file truncated anywhere fails to parse.
func TestTruncation(t *testing.T) {
	data := (&ggufgen.Fix{
		Version: 3,
		KVs: []ggufgen.KVSpec{
			{Key: "general.architecture", Kind: format.KindString, Body: func(w *ggufgen.Writer) { w.Str("llama") }},
		},
		Tensors: []ggufgen.TensorSpec{{
			Name:      "blk.0.attn_q.weight",
			FileOrder: []uint64{8, 2},
			Dtype:     ggufgen.Dtype(F32),
			Data:      f32slice(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16),
		}},
	}).Build()
	step := max(1, len(data)/61)
	for cut := 0; cut < len(data); cut += step {
		path := t.TempDir() + "/cut.gguf"
		if err := os.WriteFile(path, data[:cut], 0o644); err != nil {
			t.Fatal(err)
		}
		if c, err := Open(path); err == nil {
			_ = c.Close()
			t.Fatalf("truncation at %d bytes parsed cleanly", cut)
		}
	}
}

func mutateFirst(n int, repl string) func([]byte) []byte {
	return func(out []byte) []byte {
		copy(out[:n], repl)
		return out
	}
}

var _ = fmt.Sprint
