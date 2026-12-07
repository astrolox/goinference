package gguf

import (
	"fmt"
	"math"
	"os"
	"sort"

	"github.com/astrolox/goinference/format"
)

// GGUF container constants.
const (
	magic        = "GGUF"
	defaultAlign = uint64(32)
	// MaxStringLen and MaxArrayLen bound strings and arrays.
	MaxStringLen = uint64(1)<<30 - 1
	MaxArrayLen  = uint64(1)<<30 - 1
)

// Container is a parsed GGUF file: header, metadata (unknown keys kept),
// tensor directory and alignment. Tensor data are zero-copy views into the
// mapping. A Container is not safe for concurrent use.
type Container struct {
	// Version is the file's GGUF container version (2 or 3).
	Version uint32

	// KV is every metadata key with its typed value.
	KV map[string]format.TypedValue
	// Tensors is the tensor directory in file order.
	Tensors []format.NamedRaw
	// Alignment is the data alignment: general.alignment, or 32.
	Alignment uint64
	// DataBlobOffset is the file offset at which tensor data starts.
	DataBlobOffset  int64
	directoryOffset int

	byName map[string]int
	f      *os.File
	m      []byte
	on     bool
}

// Open parses the header, metadata and tensor directory and maps the file.
// Tensor data is not read. Any structural violation is an error.
func Open(path string) (*Container, error) {
	f, m, err := mapFile(path)
	if err != nil {
		return nil, err
	}
	c := &Container{f: f, m: m, byName: map[string]int{}}
	if err := c.parse(); err != nil {
		_ = unmap(f, m)
		return nil, fmt.Errorf("gguf: %s: %w", path, err)
	}
	c.on = true
	return c, nil
}

// Close releases the mapping; safe to call more than once.
func (c *Container) Close() error {
	if !c.on {
		return nil
	}
	c.on = false
	return unmap(c.f, c.m)
}

// Tensor returns the named tensor with its data view resolved.
func (c *Container) Tensor(name string) (format.NamedRaw, error) {
	i, ok := c.byName[name]
	if !ok {
		return format.NamedRaw{}, fmt.Errorf("gguf: no tensor named %q", name)
	}
	return c.Tensors[i], nil
}

// Scan returns the container-independent parse result. Its Manifest is empty:
// skipping tensors is the loader's decision.
func (c *Container) Scan() format.Scan {
	tensors := make([]format.NamedRaw, len(c.Tensors))
	copy(tensors, c.Tensors)
	return format.Scan{KV: c.KV, Tensors: tensors}
}

func (c *Container) parse() error {
	m := c.m
	if len(m) < 24 {
		return fmt.Errorf("file is %d bytes; the header needs 24", len(m))
	}
	if string(m[0:4]) != magic {
		return fmt.Errorf("bad magic %q, want %q", m[0:4], magic)
	}
	rd := reader{m: m}

	// Header.
	rd.pos = 4
	version, err := rd.u32("version")
	if err != nil {
		return err
	}
	if version&0xFFFF == 0 {
		// A big-endian version 2 file reads here with a zero low half; reject it.
		return fmt.Errorf("version 0x%x has a zero low half: reads as byte-swapped (big-endian) file; only little-endian is parsed", version)
	}
	if version < 2 || version > 3 {
		return fmt.Errorf("unsupported version %d — only 2 and 3 are accepted", version)
	}
	c.Version = version
	tensorCount, err := rd.u64("tensor_count")
	if err != nil {
		return err
	}
	kvCount, err := rd.u64("metadata_kv_count")
	if err != nil {
		return err
	}
	if tensorCount > MaxArrayLen || kvCount > MaxArrayLen {
		return fmt.Errorf("absurd counts (tensor_count %d, kv_count %d)", tensorCount, kvCount)
	}

	// Metadata.
	kv := make(map[string]format.TypedValue, min(len(m)/64+8, int(kvCount)+8))
	for i := uint64(0); i < kvCount; i++ {
		key, err := rd.str(fmt.Sprintf("metadata entry %d key", i))
		if err != nil {
			return err
		}
		if key == "" {
			return fmt.Errorf("metadata entry %d: empty key (keys are non-empty)", i)
		}
		if _, dup := kv[key]; dup {
			return fmt.Errorf("duplicate metadata key %q (keys are unique)", key)
		}
		kid, err := rd.u32(fmt.Sprintf("metadata %q value type", key))
		if err != nil {
			return err
		}
		v, err := rd.value(Kind(kid), fmt.Sprintf("metadata %q", key))
		if err != nil {
			return err
		}
		kv[key] = v
	}
	c.KV = kv
	c.directoryOffset = rd.pos

	// Alignment must be a non-zero power of two when present.
	c.Alignment = defaultAlign
	if av, ok := kv["general.alignment"]; ok {
		if av.Kind != format.KindUint32 {
			return fmt.Errorf("general.alignment has value type %s, want uint32", av.Kind)
		}
		a := uint64(av.Scalar.(uint32))
		if a == 0 || a&(a-1) != 0 {
			return fmt.Errorf("general.alignment = %d: must be a nonzero power of two", a)
		}
		c.Alignment = a
	}

	// Tensor directory.
	recs := make([]tensorRec, 0, min(int(tensorCount), 1<<20))
	names := make(map[string]uint64, min(int(tensorCount), 1<<20))
	for i := uint64(0); i < tensorCount; i++ {
		rec, err := parseTensorRec(i, &rd)
		if err != nil {
			return err
		}
		if prev, dup := names[rec.name]; dup {
			return fmt.Errorf("tensor %d: duplicate name %q (first seen as tensor %d)", i, rec.name, prev)
		}
		names[rec.name] = i
		recs = append(recs, rec)
	}

	// Tensor data starts at the first aligned offset after the directory.
	base := alignUp(uint64(rd.pos), c.Alignment)
	if base > uint64(len(m)) {
		return fmt.Errorf("data blob base 0x%x is past end of file (%d bytes)", base, len(m))
	}
	// Check bounds and overlaps in offset order; the directory need not be
	// sorted.
	sort.Slice(recs, func(i, j int) bool { return recs[i].off < recs[j].off })
	blobLen := uint64(len(m)) - base
	for i, t := range recs {
		end := t.off + t.nbytes
		if end > blobLen {
			return fmt.Errorf("tensor %q extends %d bytes past the data blob (offset 0x%x+%d beyond blob of %d bytes)", t.name, end-blobLen, t.off, t.nbytes, blobLen)
		}
		if i > 0 && t.off < recs[i-1].off+recs[i-1].nbytes {
			return fmt.Errorf("tensor %q data range [0x%x,0x%x) overlaps the previous tensor's (no two tensors may overlap)", t.name, t.off, end)
		}
	}

	blob := m[base:]
	c.DataBlobOffset = int64(base)
	tensors := make([]format.NamedRaw, len(recs))
	for i, t := range recs {
		tensors[i] = format.NamedRaw{
			Name:   t.name,
			Dims:   t.canonDims(),
			Dtype:  t.dtype,
			Offset: t.off,
			Data:   blob[t.off : t.off+t.nbytes],
		}
	}
	c.Tensors = tensors
	c.byName = make(map[string]int, len(tensors))
	for i, t := range tensors {
		c.byName[t.Name] = i // post-sort indices — Tensors is offset-sorted
	}
	return nil
}

type tensorRec struct {
	fileOrder []uint64 // dimensions as stored, inner first
	name      string
	dtype     Dtype
	off       uint64 // bytes from the start of the tensor data
	nbytes    uint64
}

// canonDims keeps the file's dimension order: the first is the row length.
func (t tensorRec) canonDims() []int64 {
	d := make([]int64, len(t.fileOrder))
	for i, v := range t.fileOrder {
		d[i] = int64(v)
	}
	return d
}

func parseTensorRec(i uint64, rd *reader) (tensorRec, error) {
	name, err := rd.str(fmt.Sprintf("tensor %d name", i))
	if err != nil {
		return tensorRec{}, err
	}
	if name == "" {
		return tensorRec{}, fmt.Errorf("tensor %d: empty name", i)
	}
	if len(name) >= 64 {
		return tensorRec{}, fmt.Errorf("tensor %d: name is %d bytes, want < 64", i, len(name))
	}
	for j := 0; j < len(name); j++ {
		if name[j] <= 0x20 || name[j] >= 0x7F {
			return tensorRec{}, fmt.Errorf("tensor %d: name %q has a non-printable byte at index %d", i, name, j)
		}
	}

	nd, err := rd.u32(fmt.Sprintf("tensor %q n_dims", name))
	if err != nil {
		return tensorRec{}, err
	}
	if nd < 1 || nd > 4 {
		return tensorRec{}, fmt.Errorf("tensor %q: n_dims %d outside [1,4]", name, nd)
	}
	fileOrder := make([]uint64, nd)
	for j := range fileOrder {
		v, err := rd.u64(fmt.Sprintf("tensor %q ne[%d]", name, j))
		if err != nil {
			return tensorRec{}, err
		}
		if v == 0 {
			return tensorRec{}, fmt.Errorf("tensor %q: dimension index %d is zero (all ne[j] > 0)", name, j)
		}
		fileOrder[j] = v
	}

	did, err := rd.u32(fmt.Sprintf("tensor %q ggml_type", name))
	if err != nil {
		return tensorRec{}, err
	}
	g, err := geometryOf(Dtype(did))
	if err != nil {
		return tensorRec{}, fmt.Errorf("tensor %q: %w — never treated as f32", name, err)
	}

	off, err := rd.u64(fmt.Sprintf("tensor %q data_offset", name))
	if err != nil {
		return tensorRec{}, err
	}

	// Size is bytes_per_block · (ne0/block) · ne1 · ne2 · ne3, and ne0 must be a
	// whole number of blocks.
	ne0 := fileOrder[0]
	rest := uint64(1)
	for _, v := range fileOrder[1:] {
		var ok bool
		if rest, ok = mul64(rest, v); !ok {
			return tensorRec{}, fmt.Errorf("tensor %q: row-axis product overflows", name)
		}
	}
	if g.block > 1 && ne0%g.block != 0 {
		return tensorRec{}, fmt.Errorf("tensor %q: ne0 %d is not a multiple of block_size %d for %s (ne0 is the record's first axis)", name, ne0, g.block, g.name)
	}
	var blocks uint64
	if g.block > 1 {
		blocks = ne0 / g.block
	} else {
		blocks = ne0
	}
	rows, ok := mul64(blocks, rest)
	if !ok {
		return tensorRec{}, fmt.Errorf("tensor %q: byte size overflows", name)
	}
	rows, ok = mul64(rows, g.bytes)
	if !ok {
		return tensorRec{}, fmt.Errorf("tensor %q: byte size overflows", name)
	}
	_ = off
	return tensorRec{fileOrder: fileOrder, name: name, dtype: Dtype(did), off: off, nbytes: rows}, nil
}

func mul64(a, b uint64) (uint64, bool) {
	if a != 0 && b > math.MaxUint64/a {
		return 0, false
	}
	return a * b, true
}

func alignUp(v, a uint64) uint64 { return (v + a - 1) &^ (a - 1) }
