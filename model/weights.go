package model

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"
	"unsafe"

	"github.com/astrolox/goinference/format"
	"github.com/astrolox/goinference/format/gguf"
	"github.com/astrolox/goinference/tensor"
)

// SkipEntry is one tensor that was not loaded, and why.
type SkipEntry struct {
	Name     string
	Reason   string
	RawBytes int64
}

// Weights is the loaded, immutable model, shared across sessions. Its bytes
// follow the load setting: native holds the file mapping until Close; f32
// holds an F32 arena and has released the mapping; the other settings hold
// converted matrices on the heap and keep the mapping for the rest.
type Weights struct {
	Config  *Config
	Profile profileID
	Arch    string
	// WeightID identifies the input file: a SHA-256 over every tensor's name,
	// dtype, dimensions and bytes. It does not depend on the load setting.
	WeightID [32]byte
	// LLBytes is the stored size of the language model's weights.
	LLBytes int64
	// Manifest lists the skipped tensors.
	Manifest []SkipEntry
	// Load is the `load` setting the weights were loaded with, resolved
	// (never LoadAuto). The original WeightID still identifies the input file.
	Load Load
	// converted and convBytes count the converted matrices and their heap bytes.
	converted int
	convBytes int64
	// away records that the load conversion rounded ties away from zero
	// (ConversionRounding).
	away bool
	// nativeAs records a requested conversion (f32, f16, c4 or c8) that ran
	// native because every matrix was already in its format (Satisfies).
	nativeAs Load

	// meta is the tokenizer data, captured at load.
	meta TokenizerMeta

	// RopePairing is the RoPE convention of the file the weights came from. The
	// engine reads this rather than Config, because the same checkpoint pairs
	// differently in the two formats.
	RopePairing RopePairing

	tensors map[string]format.NamedRaw
	closer  func() error
}

// Load says what the weights look like in memory after startup. The zero
// value means LoadNative.
type Load string

const (
	// LoadNative keeps every tensor in the file's own format, as views into
	// the mapped file; kernels decode per block at each use.
	LoadNative Load = "native"
	// LoadF32 decodes the language model into an F32 arena and releases the file
	// mapping.
	LoadF32 Load = "f32"
	// LoadF16 converts every matrix to F16 at load.
	LoadF16 Load = "f16"
	// LoadC4 converts every matrix to c4 (4-bit codes + F16 scale per 32,
	// Q4_0's layout) at load.
	LoadC4 Load = "c4"
	// LoadC8 converts every matrix to c8 (8-bit codes + F16 scale per 32,
	// Q8_0's layout) at load.
	LoadC8 Load = "c8"
	// LoadC16 converts every matrix to c16 (int16 codes + F32 scale per 32,
	// in-memory only) at load.
	LoadC16 Load = "c16"
	// LoadK8 converts every matrix to k8: 8-bit codes with an F32 scale per 256,
	// any width, the final block short. In memory only.
	LoadK8 Load = "k8"
	// LoadAuto picks one of the above from the file (resolveLoad).
	LoadAuto Load = "auto"
)

// ParseLoad validates a `load` value; "" means LoadNative.
func ParseLoad(s string) (Load, error) {
	switch l := Load(s); l {
	case "":
		return LoadNative, nil
	case LoadNative, LoadF32, LoadF16, LoadC4, LoadC8, LoadC16, LoadK8, LoadAuto:
		return l, nil
	case "codes8", "codes16":
		return "", fmt.Errorf("model: load=%s is not a setting; use c%s", s, strings.TrimPrefix(s, "codes"))
	}
	return "", fmt.Errorf("model: unknown load %q (want native, f32, f16, c4, c8, c16 or auto)", s)
}

// Conversion reports how many matrices a converting load converted and
// the heap bytes they occupy (zero for native and f32).
func (w *Weights) Conversion() (converted int, bytes int64) {
	return w.converted, w.convBytes
}

// Close releases the file mapping, invalidating views into it. Under f32 the
// mapping is already released and the weights stay valid. Safe to call more
// than once.
func (w *Weights) Close() error {
	if w.closer == nil {
		return nil
	}
	c := w.closer
	w.closer = nil
	return c()
}

// Tensor returns the mapped tensor by field key ("blk.5.attn_q.weight").
func (w *Weights) Tensor(name string) (format.NamedRaw, bool) {
	t, ok := w.tensors[name]
	return t, ok
}

// LoadedCount counts the mapped tensors.
func (w *Weights) LoadedCount() int { return len(w.tensors) }

// MemoryReport accounts for the weights in memory: the stored bytes plus any
// converted copies, or the F32 arena. Params is the parameter count.
func (w *Weights) MemoryReport() (MemoryReport, error) {
	var params int64
	for _, t := range w.tensors {
		ne := tensor.NumElems(tensor.Dtype(uint32(t.Dtype)), len(t.Data))
		if ne < 0 {
			return MemoryReport{}, fmt.Errorf("model: memory report: tensor %q span %d does not decode under dtype id %d", t.Name, len(t.Data), t.Dtype)
		}
		params += int64(ne)
	}
	rep := MemoryReport{Load: w.Load, Params: params}
	if w.Load == LoadF32 {
		rep.WeightBytes = 4 * params
	} else {
		rep.WeightBytes = w.LLBytes + w.convBytes // mapped source plus converted planes
	}
	return rep, nil
}

// MemoryReport is the result of the accounting.
type MemoryReport struct {
	Load        Load
	WeightBytes int64 // native: Σ stored bytes (+ converted planes); f32: 4·P
	Params      int64 // language-path parameter count P
}

// Source returns a matrix as the kernels read it: F32 rows under f32, a view
// of the stored or converted blocks otherwise.
func (w *Weights) Source(name string) (tensor.WeightSource, error) {
	t, ok := w.tensors[name]
	if !ok {
		return nil, fmt.Errorf("model: %q is not a mapped tensor", name)
	}
	if len(t.Dims) != 2 {
		return nil, fmt.Errorf("model: %q is rank %d; Source serves the 2-D weight planes", t.Name, len(t.Dims))
	}
	cols := int(t.Dims[0]) // row length
	rows := int(t.Dims[1])
	if w.Load == LoadF32 {
		return tensor.NewF32Source(rows, cols, f32OfImage(t.Data))
	}
	return tensor.NewQuantView(rows, cols, tensor.Dtype(uint32(t.Dtype)), t.Data)
}

// Row decodes one row of a matrix into dst; for the token embedding that is
// one token's vector.
func (w *Weights) Row(name string, r int, dst []float32) error {
	t, ok := w.tensors[name]
	if !ok {
		return fmt.Errorf("model: %q is not a mapped tensor", name)
	}
	if len(t.Dims) != 2 {
		return fmt.Errorf("model: %q is rank %d; Row serves 2-D planes", t.Name, len(t.Dims))
	}
	cols, rows := int(t.Dims[0]), int(t.Dims[1])
	if r < 0 || r >= rows {
		return fmt.Errorf("model: row %d outside [0,%d) of %q", r, rows, name)
	}
	if len(dst) != cols {
		return fmt.Errorf("model: dst has %d floats, want cols %d", len(dst), cols)
	}
	if w.Load == LoadF32 {
		f := f32OfImage(t.Data)
		copy(dst, f[r*cols:(r+1)*cols])
		return nil
	}
	v, err := tensor.NewQuantView(rows, cols, tensor.Dtype(uint32(t.Dtype)), t.Data)
	if err != nil {
		return fmt.Errorf("model: %q: %w", name, err)
	}
	return v.DecodeRow(r, dst)
}

// Vector decodes a 1-D tensor into a new slice.
func (w *Weights) Vector(name string) ([]float32, error) {
	t, ok := w.tensors[name]
	if !ok {
		return nil, fmt.Errorf("model: %q is not a mapped tensor", name)
	}
	if len(t.Dims) != 1 {
		return nil, fmt.Errorf("model: %q is rank %d; Vector serves 1-D tensors", t.Name, len(t.Dims))
	}
	out := make([]float32, int(t.Dims[0]))
	if err := MaterializeInto(out, t); err != nil {
		return nil, err
	}
	return out, nil
}

// Loader loads one weight file format into Weights. Split files are refused.
type Loader interface {
	Load(paths []string) (*Weights, error)
}

// GGUFLoader loads GGUF checkpoints. LoadAs chooses the load setting (native
// by default); Rounding is the rounding rule of a converting load.
type GGUFLoader struct {
	LoadAs   Load
	Rounding string
}

// SafetensorsLoader loads safetensors checkpoints with their config.json and
// tokenizer.json. LoadAs and Rounding are as for GGUFLoader.
type SafetensorsLoader struct {
	LoadAs   Load
	Rounding string
}

// Load implements Loader for GGUF.
func (l GGUFLoader) Load(paths []string) (*Weights, error) {
	if len(paths) > 1 {
		parts := make([]string, 0, len(paths))
		for _, p := range paths {
			parts = append(parts, fmt.Sprintf("'%s'", p))
		}
		return nil, fmt.Errorf("model: split GGUF files are not supported: a single file must be provided, got %s", strings.Join(parts, ", "))
	}
	c, err := gguf.Open(paths[0])
	if err != nil {
		return nil, err
	}
	// The container stays open: Weights tensors are zero-copy views. The
	// caller owns it through Weights.Close.
	defer func() {
		if c != nil {
			c.Close()
		}
	}()

	arch, ok := c.KV["general.architecture"]
	if !ok || arch.Kind != format.KindString || arch.String == "" {
		return nil, fmt.Errorf("model: general.architecture is missing or not a string; refusing to guess the profile")
	}
	// How each architecture's GGUF files pair the values RoPE rotates.
	resolve, pairing := resolveLlama, AdjacentPairs
	switch profileID(arch.String) {
	case profileLlama:
	case profileLFM2, profileLFM3:
		resolve, pairing = resolveLFM, PairedHalves
	default:
		return nil, fmt.Errorf("model: unsupported architecture %q for the GGUF loader (supported: llama, lfm2, lfm3)", arch.String)
	}
	if err := ggufVocabCrossCheck(c.KV, arch.String); err != nil {
		return nil, err
	}
	pre := []string{}
	if _, ok := c.KV["tokenizer.ggml.tokens"]; !ok {
		pre = append(pre, fmt.Sprintf("key %q: missing (required: vocabulary storage)", "tokenizer.ggml.tokens"))
	}
	if _, ok := c.KV["tokenizer.ggml.model"]; !ok {
		pre = append(pre, fmt.Sprintf("key %q: missing (required: tokenizer family selector)", "tokenizer.ggml.model"))
	}
	if _, okS := c.KV["tokenizer.ggml.scores"]; !okS {
		if _, okM := c.KV["tokenizer.ggml.merges"]; !okM {
			pre = append(pre, fmt.Sprintf("key %q: missing (SPM needs scores; byte-BPE needs merges)", "tokenizer.ggml.scores"))
		}
	}
	scan := c.Scan()
	scan.Manifest = nil
	w, err := resolve(scan, arch.String, pre)
	if err != nil {
		return nil, err
	}
	if err := applyLoad(w, l.LoadAs, l.Rounding); err != nil {
		return nil, err
	}
	w.RopePairing = pairing
	meta, merr := tokenizerMetaFromKV(c.KV)
	if merr != nil {
		return nil, fmt.Errorf("model: tokenizer metadata: %w", merr)
	}
	w.meta = meta
	if w.Load == LoadF32 {
		// The arena carries the weights; the mapping is released here.
		if err := c.Close(); err != nil {
			return nil, fmt.Errorf("model: releasing the eager-mode mapping: %w", err)
		}
		c = nil // the deferred release must not double-close
		return w, nil
	}
	closer := c
	c = nil // keep mapping alive; Weights.Close releases it
	w.closer = closer.Close
	return w, nil
}

// applyLoad performs the load setting for both loaders: native keeps the
// file's views, f32 replaces them with views into an F32 arena, and the other
// settings replace each matrix with a converted copy. Element order is the
// same in every case.
func applyLoad(w *Weights, requested Load, rounding string) error {
	l, err := resolveLoad(w, requested)
	if err != nil {
		return err
	}
	switch rounding {
	case "", tensor.RoundNearestEven:
	case tensor.RoundHalfAway:
		w.away = true
	default:
		return fmt.Errorf("model: unknown rounding %q", rounding)
	}
	w.Load = l
	switch l {
	case LoadNative:
		return nil
	case LoadF16, LoadC4, LoadC8, LoadC16, LoadK8:
		return w.convertMatrices(string(l))
	}
	// Sorted, so that the arena layout is deterministic.
	names := make([]string, 0, len(w.tensors))
	for name := range w.tensors {
		names = append(names, name)
	}
	sort.Strings(names)

	var want int64
	for _, name := range names {
		t := w.tensors[name]
		if err := tensorDimsOK(t); err != nil {
			return err
		}
		want += prodDims(t.Dims)
	}
	if want == 0 {
		return nil
	}
	arena := make([]float32, want)
	image := f32Image(arena)
	off := int64(0)
	for _, name := range names {
		t := w.tensors[name]
		prod := prodDims(t.Dims)
		slice := arena[off : off+prod]
		if err := MaterializeInto(slice, t); err != nil {
			return fmt.Errorf("model: eager materialization: %w", err)
		}
		// The view now aliases the arena, and stays valid after the mapping is
		// released.
		nt := t
		nt.Dtype = format.Dtype(tensor.D_F32)
		nt.Data = image[4*off : 4*(off+prod)]
		w.tensors[name] = nt
		off += prod
	}
	return nil
}

// prodDims is the element count of a mapped tensor.
func prodDims(dims []int64) int64 {
	n := int64(1)
	for _, d := range dims {
		n *= d
	}
	return n
}

// tensorDimsOK checks that the tensor's rank is at most 2.
func tensorDimsOK(t format.NamedRaw) error {
	if len(t.Dims) < 1 || len(t.Dims) > 2 {
		return fmt.Errorf("model: eager mode serves ranks 1–2, tensor %q is rank %d", t.Name, len(t.Dims))
	}
	return nil
}

// f32Image returns a float slice's bytes, aliasing the same memory.
func f32Image(f []float32) []byte {
	if len(f) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&f[0])), 4*len(f))
}

// f32OfImage is the inverse of f32Image.
func f32OfImage(b []byte) []float32 {
	if len(b) == 0 {
		return nil
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), len(b)/4)
}

// ggufVocabCrossCheck checks <arch>.vocab_size against the token count.
func ggufVocabCrossCheck(kv map[string]format.TypedValue, arch string) error {
	vs, okVS := kv[arch+".vocab_size"]
	ta, okTA := kv["tokenizer.ggml.tokens"]
	if !okVS || !okTA || vs.Kind != format.KindUint32 || ta.Kind != format.KindArray {
		return nil // absence or kind mismatch is the extractor's own audit
	}
	if n := len(ta.Array); n != int(vs.Scalar.(uint32)) {
		return fmt.Errorf("model: %s.vocab_size = %d disagrees with tokenizer.ggml.tokens length %d", arch, vs.Scalar.(uint32), n)
	}
	return nil
}

// Detect chooses a loader from the file's magic.
func Detect(path string) (Loader, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("model: detect %s: %w", path, err)
	}
	defer f.Close()
	var head [16]byte
	if _, err := io.ReadFull(f, head[:]); err != nil {
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			return nil, fmt.Errorf("model: %s: file too short to detect format", path)
		}
		return nil, fmt.Errorf("model: detect %s: %w", path, err)
	}
	if string(head[0:4]) == "GGUF" {
		return GGUFLoader{}, nil
	}
	if length := binary.LittleEndian.Uint64(head[0:8]); head[8] == '{' && length > 0 {
		return SafetensorsLoader{}, nil
	}
	return nil, fmt.Errorf("model: %s: unknown weight container format", path)
}

// scanHash builds WeightID, visiting tensors in name order.
func scanHash(scan format.Scan) [32]byte {
	sha := sha256.New()
	names := make([]string, 0, len(scan.Tensors))
	for _, t := range scan.Tensors {
		names = append(names, t.Name)
	}
	sort.Strings(names)
	sorted := make([]format.NamedRaw, len(names))
	for i, n := range names {
		for _, t := range scan.Tensors {
			if t.Name == n {
				sorted[i] = t
				break
			}
		}
	}
	byName := make(map[string]format.NamedRaw, len(scan.Tensors))
	for _, t := range scan.Tensors {
		byName[t.Name] = t
	}
	for i, n := range names {
		t := sorted[i]
		if t.Name != n {
			t = byName[n]
		}
		sha.Write([]byte(n))
		var b [8]byte
		binary.LittleEndian.PutUint32(b[:4], uint32(t.Dtype))
		sha.Write(b[:4])
		for _, d := range t.Dims {
			binary.LittleEndian.PutUint64(b[:], uint64(d))
			sha.Write(b[:])
		}
		binary.LittleEndian.PutUint64(b[:], uint64(len(t.Data)))
		sha.Write(b[:])
		sha.Write(t.Data)
	}
	var out [32]byte
	copy(out[:], sha.Sum(nil))
	return out
}
