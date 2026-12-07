package conversion

import (
	"bytes"
	"encoding/binary"
	"path/filepath"
	"testing"

	"github.com/astrolox/goinference/format"
	"github.com/astrolox/goinference/format/gguf"
	"github.com/astrolox/goinference/internal/ggufgen"
	"github.com/astrolox/goinference/tensor"
)

func TestS4ConvertGGUFQ4ToQ8(t *testing.T) {
	q4 := make([]byte, 18)
	binary.LittleEndian.PutUint16(q4, 0x3c00) // F16 scale 1
	for i := 2; i < 18; i++ {
		q4[i] = byte((i-2)&15) | byte((i-2)&15)<<4
	}
	f := &ggufgen.Fix{Version: 3, KVs: []ggufgen.KVSpec{
		{Key: "general.file_type", Kind: format.KindUint32, Body: func(w *ggufgen.Writer) { w.U32(2) }},
		{Key: "custom.test", Kind: format.KindString, Body: func(w *ggufgen.Writer) { w.Str("preserve") }},
	}, Tensors: []ggufgen.TensorSpec{
		{Name: "plane", FileOrder: []uint64{32, 1}, Dtype: format.Dtype(tensor.D_Q4_0), Data: q4},
		{Name: "norm", FileOrder: []uint64{1}, Dtype: format.Dtype(tensor.D_F32), Data: []byte{0, 0, 128, 63}},
	}}
	src := ggufgen.WriteF(t, f)
	dst := filepath.Join(t.TempDir(), "converted.gguf")
	count, err := ConvertQ8_0(src, dst)
	if err != nil {
		t.Fatal(err)
	}
	if count != 1 {
		t.Fatalf("converted %d, want 1", count)
	}
	if _, err := ConvertQ8_0(src, dst); err == nil {
		t.Fatal("must refuse existing target")
	}
	c, err := gguf.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if got := c.KV["general.file_type"].Scalar.(uint32); got != 7 {
		t.Fatalf("file type %d", got)
	}
	if got := c.KV["custom.test"].String; got != "preserve" {
		t.Fatalf("metadata %q", got)
	}
	plane, err := c.Tensor("plane")
	if err != nil {
		t.Fatal(err)
	}
	want, err := tensor.S4EncodeQ8_0(tensor.D_Q4_0, q4)
	if err != nil {
		t.Fatal(err)
	}
	if plane.Dtype != format.Dtype(tensor.D_Q8_0) || !bytes.Equal(plane.Data, want) {
		t.Fatal("converted bytes differ from load-time encoder")
	}
	norm, err := c.Tensor("norm")
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(norm.Data, []byte{0, 0, 128, 63}) {
		t.Fatal("norm mutated")
	}
}
