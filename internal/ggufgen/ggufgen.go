// Package ggufgen builds byte-exact fixture files for tests. It is kept
// apart from the parsers so that they share no code with the generator.
package ggufgen

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/astrolox/goinference/format"
)

// Dtype/Kind aliases for fixture specs.
type Dtype = format.Dtype
type Kind = format.Kind

// Writer is a little-endian byte writer for KV bodies.
type Writer struct{ buf bytes.Buffer }

func (w *Writer) Str(s string) {
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], uint64(len(s)))
	w.buf.Write(b[:])
	w.buf.WriteString(s)
}

func (w *Writer) U8(v byte) { w.buf.WriteByte(v) }

func (w *Writer) U16(v uint16) {
	var b [2]byte
	binary.LittleEndian.PutUint16(b[:], v)
	w.buf.Write(b[:])
}

func (w *Writer) U32(v uint32) {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], v)
	w.buf.Write(b[:])
}

func (w *Writer) U64(v uint64) {
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], v)
	w.buf.Write(b[:])
}

func (w *Writer) F32(v float32) { w.U32(math.Float32bits(v)) }
func (w *Writer) F64(v float64) { w.U64(math.Float64bits(v)) }
func (w *Writer) Len() int      { return w.buf.Len() }

// KVSpec is one metadata entry.
type KVSpec struct {
	Key  string
	Kind Kind
	Body func(w *Writer)
}

// TensorSpec is one tensor record and its payload; FileOrder is the on-disk
// dimension order.
type TensorSpec struct {
	Name        string
	FileOrder   []uint64
	Dtype       Dtype
	Data        []byte
	OffOverride *uint64
	BeyondFile  bool
}

// Fix declares a fixture file.
type Fix struct {
	Version uint32
	Align   uint64 // 0 → omit general.alignment
	KVs     []KVSpec
	Tensors []TensorSpec
	Mutate  func(out []byte) []byte
}

const headerLen = 24

// Build renders the file bytes.
func (f *Fix) Build() []byte {
	kvs := f.KVs
	if f.Align != 0 {
		kvs = append([]KVSpec{{
			Key:  "general.alignment",
			Kind: format.KindUint32,
			Body: func(w *Writer) { w.U32(uint32(f.Align)) },
		}}, f.KVs...)
	}
	kvW, dirW := &Writer{}, &Writer{}
	for _, k := range kvs {
		kvW.Str(k.Key)
		kvW.U32(uint32(k.Kind))
		k.Body(kvW)
	}
	for _, ts := range f.Tensors {
		dirW.Str(ts.Name)
		fo := ts.FileOrder
		dirW.U32(uint32(len(fo)))
		for _, v := range fo {
			dirW.U64(v)
		}
		dirW.U32(uint32(ts.Dtype))
		dirW.U64(0)
	}
	align := f.Align
	if align == 0 {
		align = 32
	}
	base := uint64(headerLen + kvW.Len() + dirW.Len())
	base = (base + align - 1) &^ (align - 1)

	offsets := make([]uint64, len(f.Tensors))
	cursor := uint64(0)
	for i, ts := range f.Tensors {
		if ts.OffOverride != nil {
			offsets[i] = *ts.OffOverride
			continue
		}
		offsets[i] = (cursor + align - 1) &^ (align - 1)
		cursor = offsets[i] + uint64(len(ts.Data))
	}

	out := &Writer{}
	out.buf.WriteString("GGUF")
	out.U32(f.Version)
	out.U64(uint64(len(f.Tensors)))
	out.U64(uint64(len(kvs)))
	for _, k := range kvs {
		out.Str(k.Key)
		out.U32(uint32(k.Kind))
		k.Body(out)
	}
	for i, ts := range f.Tensors {
		out.Str(ts.Name)
		fo := ts.FileOrder
		out.U32(uint32(len(fo)))
		for _, v := range fo {
			out.U64(v)
		}
		out.U32(uint32(ts.Dtype))
		out.U64(offsets[i])
	}
	for uint64(out.Len()) < base {
		out.U8(0)
	}
	blobEnd := base + cursor
	for _, ts := range f.Tensors {
		if ts.BeyondFile {
			continue
		}
		if off := ts.OffOverride; off != nil && base+*off+uint64(len(ts.Data)) > blobEnd {
			blobEnd = base + *off + uint64(len(ts.Data))
		}
	}
	blob := make([]byte, blobEnd-base)
	for i, ts := range f.Tensors {
		if ts.BeyondFile {
			continue
		}
		copy(blob[offsets[i]:offsets[i]+uint64(len(ts.Data))], ts.Data)
	}
	out.buf.Write(blob)
	if f.Mutate != nil {
		return f.Mutate(out.buf.Bytes())
	}
	return out.buf.Bytes()
}

// WriteF writes the fixture to a temp file and returns its path.
func WriteF(t *testing.T, f *Fix) string {
	t.Helper()
	data := f.Build()
	path := t.TempDir() + "/fixture.gguf"
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

// Off returns a *uint64 for TensorSpec.OffOverride.
func Off(v uint64) *uint64 { return &v }

// ----------------------------------------------------------------------------
// safetensors side

// FixST declares a safetensors fixture: JSON-header entries + optional
// sidecar files written into the same directory.
type FixST struct {
	Metadata  map[string]string
	Entries   []STEntry
	Sidecars  map[string]string // filename → content
	PadHeader bool
}

// STEntry is one tensor (dtype is the safetensors string name).
type STEntry struct {
	Name  string
	Dtype string
	Shape []uint64
	Data  []byte
}

// WriteST writes model.safetensors (+ sidecars) into a temp dir and returns
// the model path.
func WriteST(t *testing.T, f *FixST) string {
	t.Helper()
	type named struct {
		name string
		json string
		data []byte
		off  [2]uint64
	}
	var cursor uint64
	entries := make([]named, 0, len(f.Entries))
	for _, e := range f.Entries {
		entries = append(entries, named{name: e.Name,
			json: fmt.Sprintf(`{"dtype":%q,"shape":[%s],"data_offsets":[%d,%d]}`,
				e.Dtype, joinU64(e.Shape), cursor, cursor+uint64(len(e.Data))),
			data: e.Data, off: [2]uint64{cursor, cursor + uint64(len(e.Data))},
		})
		cursor += uint64(len(e.Data))
	}
	hdr := &bytes.Buffer{}
	hdr.WriteByte('{')
	first := true
	if f.Metadata != nil {
		first = false
		hdr.WriteString(`"__metadata__":{`)
		fm := true
		for _, k := range sortKeys(f.Metadata) {
			if !fm {
				hdr.WriteByte(',')
			}
			fm = false
			hdr.WriteString(fmt.Sprintf("%q:%q", k, f.Metadata[k]))
		}
		hdr.WriteByte('}')
	}
	for _, e := range entries {
		if !first {
			hdr.WriteByte(',')
		}
		first = false
		hdr.WriteString(fmt.Sprintf("%q:", e.name))
		hdr.WriteString(e.json)
	}
	hdr.WriteByte('}')
	if f.PadHeader {
		for uint64(hdr.Len())%8 != 0 {
			hdr.WriteByte(' ')
		}
	}
	out := &bytes.Buffer{}
	var b8 [8]byte
	binary.LittleEndian.PutUint64(b8[:], uint64(hdr.Len()))
	out.Write(b8[:])
	out.Write(hdr.Bytes())
	blob := make([]byte, cursor)
	for _, e := range entries {
		copy(blob[e.off[0]:e.off[1]], e.data)
	}
	out.Write(blob)

	dir := t.TempDir()
	path := filepath.Join(dir, "model.safetensors")
	if err := os.WriteFile(path, out.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	for fn, content := range f.Sidecars {
		if err := os.WriteFile(filepath.Join(dir, fn), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return path
}

func joinU64(vs []uint64) string {
	s := make([]string, len(vs))
	for i, v := range vs {
		s[i] = strconv.FormatUint(v, 10)
	}
	return strings.Join(s, ",")
}

func sortKeys(m map[string]string) []string {
	ks := make([]string, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	return ks
}
