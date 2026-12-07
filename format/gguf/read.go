package gguf

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/astrolox/goinference/format"
)

// Kind is a metadata value type.
type Kind = format.Kind

// reader is a bounds-checked little-endian cursor over the file mapping.
// Every read fails with a clear truncation error rather than panicking.
type reader struct {
	m   []byte
	pos int
}

func (r *reader) need(n int, what string) error {
	if r.pos > len(r.m)-n {
		return fmt.Errorf("truncated file at byte %d reading %s (need %d bytes, %d remain)", r.pos, what, n, len(r.m)-r.pos)
	}
	return nil
}

func (r *reader) u8(what string) (uint8, error) {
	if err := r.need(1, what); err != nil {
		return 0, err
	}
	v := r.m[r.pos]
	r.pos++
	return v, nil
}

func (r *reader) u16(what string) (uint16, error) {
	if err := r.need(2, what); err != nil {
		return 0, err
	}
	v := binary.LittleEndian.Uint16(r.m[r.pos:])
	r.pos += 2
	return v, nil
}

func (r *reader) u32(what string) (uint32, error) {
	if err := r.need(4, what); err != nil {
		return 0, err
	}
	v := binary.LittleEndian.Uint32(r.m[r.pos:])
	r.pos += 4
	return v, nil
}

func (r *reader) u64(what string) (uint64, error) {
	if err := r.need(8, what); err != nil {
		return 0, err
	}
	v := binary.LittleEndian.Uint64(r.m[r.pos:])
	r.pos += 8
	return v, nil
}

// str reads a string: a uint64 byte length, then the bytes.
func (r *reader) str(what string) (string, error) {
	n, err := r.u64(what + " length")
	if err != nil {
		return "", err
	}
	if n > MaxStringLen {
		return "", fmt.Errorf("%s: length %d exceeds the 2^30-1 maximum", what, n)
	}
	if err := r.need(int(n), what); err != nil {
		return "", err
	}
	s := string(r.m[r.pos : r.pos+int(n)])
	r.pos += int(n)
	return s, nil
}

func (r *reader) f32(what string) (float32, error) {
	v, err := r.u32(what)
	if err != nil {
		return 0, err
	}
	return math.Float32frombits(v), nil
}

func (r *reader) f64(what string) (float64, error) {
	v, err := r.u64(what)
	if err != nil {
		return 0, err
	}
	return math.Float64frombits(v), nil
}

func (r *reader) i8(what string) (int8, error) {
	v, err := r.u8(what)
	return int8(v), err
}
func (r *reader) i32(what string) (int32, error) {
	v, err := r.u32(what)
	return int32(v), err
}
func (r *reader) i64(what string) (int64, error) {
	v, err := r.u64(what)
	return int64(v), err
}

// value reads one typed metadata value, array elements included.
func (r *reader) value(kind Kind, what string) (format.TypedValue, error) {
	tv := format.TypedValue{Kind: kind}
	switch kind {
	case format.KindUint8:
		v, err := r.u8(what)
		tv.Scalar = v
		return tv, err
	case format.KindInt8:
		v, err := r.i8(what)
		tv.Scalar = v
		return tv, err
	case format.KindUint16:
		v, err := r.u16(what)
		tv.Scalar = v
		return tv, err
	case format.KindInt16:
		v, err := r.u16(what)
		tv.Scalar = int16(v)
		return tv, err
	case format.KindUint32:
		v, err := r.u32(what)
		tv.Scalar = v
		return tv, err
	case format.KindInt32:
		v, err := r.i32(what)
		tv.Scalar = v
		return tv, err
	case format.KindFloat32:
		v, err := r.f32(what)
		tv.Scalar = v
		return tv, err
	case format.KindBool:
		b, err := r.u8(what)
		tv.Scalar = b != 0
		return tv, err
	case format.KindString:
		s, err := r.str(what)
		tv.String = s
		return tv, err
	case format.KindUint64:
		v, err := r.u64(what)
		tv.Scalar = v
		return tv, err
	case format.KindInt64:
		v, err := r.i64(what)
		tv.Scalar = v
		return tv, err
	case format.KindFloat64:
		v, err := r.f64(what)
		tv.Scalar = v
		return tv, err
	case format.KindArray:
		elemKind, err := r.u32(what + " element type")
		if err != nil {
			return tv, err
		}
		if Kind(elemKind) == format.KindArray {
			// Nested arrays are not accepted.
			return tv, fmt.Errorf("%s: nested arrays are rejected", what)
		}
		n, err := r.u64(what + " element count")
		if err != nil {
			return tv, err
		}
		if n > MaxArrayLen {
			return tv, fmt.Errorf("%s: array element count %d exceeds the 2^30-1 maximum", what, n)
		}
		arr := make([]format.TypedValue, 0, min(int(n), 1<<20))
		for i := uint64(0); i < n; i++ {
			ev, err := r.value(Kind(elemKind), fmt.Sprintf("%s[%d]", what, i))
			if err != nil {
				return tv, err
			}
			arr = append(arr, ev)
		}
		tv.Array = arr
		return tv, nil
	default:
		return tv, fmt.Errorf("%s: unknown metadata value type id %d (0..12 are the normative kinds; unknown kinds are a hard error)", what, uint32(kind))
	}
}
