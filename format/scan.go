package format

// Kind identifies a metadata value's type, numbered as in GGUF. safetensors
// string metadata maps onto it, so that both containers share one form.
type Kind uint32

const (
	KindUint8   Kind = 0
	KindInt8    Kind = 1
	KindUint16  Kind = 2
	KindInt16   Kind = 3
	KindUint32  Kind = 4
	KindInt32   Kind = 5
	KindFloat32 Kind = 6
	KindBool    Kind = 7
	KindString  Kind = 8
	KindArray   Kind = 9
	KindUint64  Kind = 10
	KindInt64   Kind = 11
	KindFloat64 Kind = 12
)

var kindNames = map[Kind]string{
	KindUint8: "uint8", KindInt8: "int8", KindUint16: "uint16", KindInt16: "int16",
	KindUint32: "uint32", KindInt32: "int32", KindFloat32: "float32", KindBool: "bool",
	KindString: "string", KindArray: "array", KindUint64: "uint64",
	KindInt64: "int64", KindFloat64: "float64",
}

func (k Kind) String() string { return kindNames[k] }

// TypedValue is one metadata value. Exactly one payload field is set,
// according to Kind: String for strings, Array for arrays (of scalars or
// strings, never nested) and Scalar for everything else.
//
// Unknown keys are kept; only unknown value kinds are errors.
type TypedValue struct {
	Kind   Kind
	Scalar any    // uint8..uint64, int8..int64, float32, float64, bool per Kind
	String string // KindString
	Array  []TypedValue
}

// Dtype identifies tensor storage, in ggml's numbering. safetensors dtypes
// map to the matching ids (F32→0, F16→1, BF16→30).
type Dtype uint32

// NamedRaw is a parsed tensor before decoding: name, dimensions, dtype, bytes
// and data offset.
type NamedRaw struct {
	Name  string
	Dims  []int64 // in the container's order; for GGUF the row length comes first
	Dtype Dtype
	// Offset is the byte offset within the container's tensor data.
	Offset uint64
	// Data is a read-only view into the file mapping, valid until the Container
	// is closed.
	Data []byte
}

// Scan is the parse result of every container loader.
type Scan struct {
	KV      map[string]TypedValue
	Tensors []NamedRaw
	// Manifest lists the tensors the loader skipped. It is empty from a raw
	// parse: the format layer never skips.
	Manifest []string
}
