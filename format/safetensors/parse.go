package safetensors

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"syscall"

	"github.com/astrolox/goinference/format"
)

// The accepted dtypes, mapped to ggml type ids.
var accepted = map[string]struct {
	id format.Dtype
	w  uint64 // bytes per element
}{
	"F32":  {format.Dtype(0), 4},
	"F16":  {format.Dtype(1), 2},
	"BF16": {format.Dtype(30), 2},
}

// maxHeaderLen bounds the JSON header size; real multi-billion-param MoE
// headers are a few MiB at most.
const maxHeaderLen = uint64(1) << 30

// Container is a parsed safetensors file. KV carries the header's
// __metadata__ entries keyed "__metadata__.<key>"; Tensors carry zero-copy
// views into the read-only mmap. Not safe for concurrent use; open one per
// goroutine.
type Container struct {
	// KV is the container metadata (__metadata__ strings, one
	// TypedValue per entry).
	KV map[string]format.TypedValue
	// Tensors is the tensor set sorted by data offset.
	Tensors []format.NamedRaw

	f *os.File
	m []byte
}

type headerEntry struct {
	Dtype   string    `json:"dtype"`
	Shape   []uint64  `json:"shape"`
	Offsets [2]uint64 `json:"data_offsets"`
}

func Open(path string) (*Container, error) {
	f, m, err := mapFile(path)
	if err != nil {
		return nil, err
	}
	c := &Container{f: f, m: m}
	if err := c.parse(); err != nil {
		_ = unmap(f, m)
		return nil, fmt.Errorf("safetensors: %s: %w", path, err)
	}
	return c, nil
}

// Close releases the mapping; safe to call more than once.
func (c *Container) Close() error {
	if len(c.m) == 0 {
		return nil
	}
	m, f := c.m, c.f
	c.m, c.f = nil, nil
	if err := syscall.Munmap(m); err != nil {
		f.Close()
		return fmt.Errorf("safetensors: munmap: %w", err)
	}
	return f.Close()
}

// Tensor returns the named tensor with its data view resolved.
func (c *Container) Tensor(name string) (format.NamedRaw, error) {
	for _, t := range c.Tensors {
		if t.Name == name {
			return t, nil
		}
	}
	return format.NamedRaw{}, fmt.Errorf("safetensors: no tensor named %q", name)
}

func (c *Container) parse() error {
	m := c.m
	if len(m) < 8 {
		return fmt.Errorf("file is %d bytes; the 8-byte header length is the minimum", len(m))
	}
	hdrLen := binary.LittleEndian.Uint64(m[0:8])
	if hdrLen == 0 {
		return fmt.Errorf("header length is 0 — every safetensors file has a JSON header")
	}
	if hdrLen > maxHeaderLen {
		return fmt.Errorf("header length %d exceeds the %d cap", hdrLen, maxHeaderLen)
	}
	if 8+hdrLen > uint64(len(m)) {
		return fmt.Errorf("header extends %d bytes past end of file", 8+hdrLen-uint64(len(m)))
	}
	hdrBytes := m[8 : 8+hdrLen]
	blob := m[8+hdrLen:]

	// Top level: tensor name to entry, plus the reserved __metadata__ key.
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(hdrBytes, &raw); err != nil {
		return fmt.Errorf("JSON header: %w", err)
	}

	var meta struct {
		Metadata map[string]string `json:"__metadata__"`
	}
	if err := json.Unmarshal(hdrBytes, &meta); err != nil {
		return fmt.Errorf("JSON header (__metadata__): %w", err)
	}
	kv := make(map[string]format.TypedValue, len(meta.Metadata))
	for k, v := range meta.Metadata {
		kv["__metadata__."+k] = format.TypedValue{Kind: format.KindString, String: v}
	}
	c.KV = kv

	type rec struct {
		name       string
		shape      []uint64
		dtype      format.Dtype
		begin, end uint64
	}
	recs := make([]rec, 0, len(raw))
	for name, rj := range raw {
		if name == "__metadata__" {
			continue
		}
		var e headerEntry
		if err := json.Unmarshal(rj, &e); err != nil {
			return fmt.Errorf("tensor %q header: %w", name, err)
		}
		aw, ok := accepted[e.Dtype]
		if !ok {
			return fmt.Errorf("tensor %q: dtype %q is outside the accepted set {F32, F16, BF16}", name, e.Dtype)
		}
		begin, end := e.Offsets[0], e.Offsets[1]
		if begin > end {
			return fmt.Errorf("tensor %q: data_offsets [%d, %d) is inverted", name, begin, end)
		}
		elems := uint64(1)
		for i, d := range e.Shape {
			if d > 1<<32 {
				return fmt.Errorf("tensor %q: shape[%d] = %d is implausible", name, i, d)
			}
			var ok bool
			if elems, ok = mul64(elems, d); !ok {
				return fmt.Errorf("tensor %q: element count overflows (shape %v)", name, e.Shape)
			}
		}
		span, ok := mul64(elems, aw.w)
		if !ok {
			return fmt.Errorf("tensor %q: byte size overflows (shape %v)", name, e.Shape)
		}
		if span != end-begin {
			return fmt.Errorf("tensor %q: shape product %d × %d bytes = %d, but the data_offsets span is %d (shape·dtype must equal the byte span)", name, elems, aw.w, span, end-begin)
		}
		if end > uint64(len(blob)) {
			return fmt.Errorf("tensor %q: data_offsets end %d is past the data blob (%d bytes) (in-bounds)", name, end, len(blob))
		}
		recs = append(recs, rec{name: name, shape: e.Shape, dtype: aw.id, begin: begin, end: end})
	}

	// Offsets must not overlap; check them sorted by start.
	sort.Slice(recs, func(i, j int) bool { return recs[i].begin < recs[j].begin })
	for i := 1; i < len(recs); i++ {
		if recs[i].begin < recs[i-1].end {
			return fmt.Errorf("tensor %q data range [%d,%d) overlaps tensor %q's [%d,%d) (offsets must not overlap)",
				recs[i].name, recs[i].begin, recs[i].end, recs[i-1].name, recs[i-1].begin, recs[i-1].end)
		}
	}

	tensors := make([]format.NamedRaw, len(recs))
	for i, r := range recs {
		tensors[i] = format.NamedRaw{
			Name:   r.name,
			Dims:   shapeToDims(r.shape),
			Dtype:  r.dtype,
			Offset: r.begin,
			Data:   blob[r.begin:r.end],
		}
	}
	c.Tensors = tensors
	return nil
}

// shapeToDims keeps the safetensors shape as it is ([out, in] for matrices);
// the loader interprets it.
func shapeToDims(shape []uint64) []int64 {
	dims := make([]int64, len(shape))
	for i, v := range shape {
		dims[i] = int64(v)
	}
	return dims
}

func mul64(a, b uint64) (uint64, bool) {
	if a != 0 && b > math.MaxUint64/a {
		return 0, false
	}
	return a * b, true
}
