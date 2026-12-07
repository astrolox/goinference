package safetensors

import (
	"bytes"
	"encoding/binary"
	"math"
	"reflect"
	"testing"

	"github.com/astrolox/goinference/format"
)

func floatBits32(v float32) uint32 { return math.Float32bits(v) }

func f32b(vs ...float32) []byte {
	var b bytes.Buffer
	for _, v := range vs {
		var x [4]byte
		binary.LittleEndian.PutUint32(x[:], floatBits32(v))
		b.Write(x[:])
	}
	return b.Bytes()
}

func f16b(vs ...uint16) []byte {
	var b bytes.Buffer
	for _, v := range vs {
		var x [2]byte
		binary.LittleEndian.PutUint16(x[:], v)
		b.Write(x[:])
	}
	return b.Bytes()
}

func TestValidFileF32F16BF16AndMetadata(t *testing.T) {
	c := openFixture(t, &fb{
		metadata: map[string]string{"format": "pt"},
		entries: []specEntry{
			{name: "model.embed_tokens.weight", sp: spec{dtype: "F32", shape: []uint64{2, 2}, data: f32b(1, 2, 3, 4)}},
			{name: "model.scalar.weight", sp: spec{dtype: "F16", shape: []uint64{}, data: f16b(0x3C00)}}, // 1.0
			{name: "model.vec.weight", sp: spec{dtype: "BF16", shape: []uint64{3}, data: f16b(0x3F80, 0x4040, 0x40E0)}},
		},
	})

	if got := c.KV["__metadata__.format"]; got.Kind != format.KindString || got.String != "pt" {
		t.Fatalf("__metadata__ KV: %+v", got)
	}

	if len(c.Tensors) != 3 {
		t.Fatalf("tensors %d, want 3", len(c.Tensors))
	}
	// Sorted by offset: F32 16B, F16 2B, BF16 6B.
	wantDtypes := []format.Dtype{format.Dtype(0), format.Dtype(1), format.Dtype(30)}
	names := []string{"model.embed_tokens.weight", "model.scalar.weight", "model.vec.weight"}
	for i, tr := range c.Tensors {
		if tr.Name != names[i] {
			t.Fatalf("tensor %d is %q, want %q", i, tr.Name, names[i])
		}
		if tr.Dtype != wantDtypes[i] {
			t.Fatalf("tensor %d dtype %d, want %d", i, tr.Dtype, wantDtypes[i])
		}
	}
	sc, _ := c.Tensor("model.scalar.weight")
	if !reflect.DeepEqual(sc.Dims, []int64{}) {
		t.Fatalf("scalar dims %v, want []", sc.Dims)
	}
	if !bytes.Equal(sc.Data, f16b(0x3C00)) {
		t.Fatalf("scalar bytes %x", sc.Data)
	}
	emb, err := c.Tensor("model.embed_tokens.weight")
	if err != nil || !bytes.Equal(emb.Data, f32b(1, 2, 3, 4)) || !reflect.DeepEqual(emb.Dims, []int64{2, 2}) {
		t.Fatalf("embed tensor: %v", err)
	}
}

func TestGapsBetweenTensorsAreMonotonicLegal(t *testing.T) {
	// Gaps between offsets are legal; overlaps are not.
	c := openFixture(t, &fb{
		entries: []specEntry{
			{name: "a", sp: spec{dtype: "F32", shape: []uint64{1}, data: f32b(1), off: offPair(0, 4)}},
			{name: "b", sp: spec{dtype: "F32", shape: []uint64{1}, data: f32b(2), off: offPair(64, 68)}},
		},
	})
	if len(c.Tensors) != 2 {
		t.Fatalf("tensors %d", len(c.Tensors))
	}
}

func TestErrorBattery(t *testing.T) {
	cases := []struct {
		name string
		fb   *fb
		want string
	}{
		{
			name: "zero header length",
			fb:   &fb{rawHeader: []byte{}},
			want: "header length is 0",
		},
		{
			name: "header length over cap",
			fb: &fb{entries: []specEntry{
				{name: "a", sp: spec{dtype: "F32", shape: []uint64{1}, data: f32b(1)}},
			}, mutate: func(out []byte) []byte {
				var b [9]byte
				binary.LittleEndian.PutUint64(b[:], 1<<40)
				copy(out[0:8], b[:8])
				return out
			}},
			want: "exceeds",
		},
		{
			name: "header past end of file",
			fb: &fb{entries: []specEntry{
				{name: "a", sp: spec{dtype: "F32", shape: []uint64{1}, data: f32b(1)}},
			}, mutate: func(out []byte) []byte {
				var b [8]byte
				binary.LittleEndian.PutUint64(b[:], 1<<20)
				copy(out[0:8], b[:8])
				return out
			}},
			want: "past end of file",
		},
		{
			name: "corrupt JSON",
			fb:   &fb{rawHeader: []byte(`{"t1": {"dtype"`)},
			want: "JSON header",
		},
		{
			name: "unknown dtype F64",
			fb: &fb{entries: []specEntry{
				{name: "a", sp: spec{dtype: "F64", shape: []uint64{1}, data: make([]byte, 8)}},
			}},
			want: "outside the accepted set",
		},
		{
			name: "unsigned dtype U8",
			fb: &fb{entries: []specEntry{
				{name: "a", sp: spec{dtype: "U8", shape: []uint64{1}, data: []byte{1}}},
			}},
			want: "outside the accepted set",
		},
		{
			name: "inverted offsets",
			fb: &fb{entries: []specEntry{
				{name: "a", sp: spec{dtype: "F32", shape: []uint64{1}, data: f32b(1), off: offPair(4, 0)}},
			}},
			want: "inverted",
		},
		{
			name: "span does not match shape product",
			fb: &fb{entries: []specEntry{
				{name: "a", sp: spec{dtype: "F32", shape: []uint64{2, 2}, data: f32b(1, 2, 3), off: offPair(0, 12)}},
			}},
			want: "shape product 4",
		},
		{
			name: "offsets past blob",
			fb: &fb{entries: []specEntry{
				{name: "a", sp: spec{dtype: "F32", shape: []uint64{1}, data: f32b(1), off: offPair(1<<20, (1<<20)+4), skipInBlob: true}},
			}},
			want: "past the data blob",
		},
		{
			name: "overlapping offsets",
			fb: &fb{entries: []specEntry{
				{name: "wide", sp: spec{dtype: "F32", shape: []uint64{4}, data: f32b(1, 2, 3, 4), off: offPair(0, 16)}},
				{name: "punch", sp: spec{dtype: "F32", shape: []uint64{1}, data: f32b(9), off: offPair(8, 12)}},
			}},
			want: "overlaps",
		},
		{
			name: "implausible shape dim",
			fb: &fb{entries: []specEntry{
				{name: "a", sp: spec{dtype: "F32", shape: []uint64{1 << 33}, data: nil, off: offPair(0, 0)}},
			}},
			want: "implausible",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mustFail(t, tc.fb, tc.want)
		})
	}
}

// TestHeaderPaddingValid: a header padded with spaces parses, with data
// starting after the stated header length.
func TestHeaderPaddingValid(t *testing.T) {
	c := openFixture(t, &fb{
		padHeader: true,
		entries: []specEntry{
			{name: "a", sp: spec{dtype: "F32", shape: []uint64{2}, data: f32b(1, 2)}},
		},
	})
	tr, err := c.Tensor("a")
	if err != nil || !bytes.Equal(tr.Data, f32b(1, 2)) {
		t.Fatalf("padded-header parse: %v (data %x)", err, tr.Data)
	}
}
