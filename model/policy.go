package model

import (
	"fmt"

	"github.com/astrolox/goinference/format"
	"github.com/astrolox/goinference/format/gguf"
)

// how a stored dtype is treated at load
type Treatment uint8

const (
	// CopyF32: F32 elements are copied as they are.
	CopyF32 Treatment = iota
	// WidenF32: F16 and BF16 widen to F32 exactly.
	WidenF32
	// DequantLegacy: the 32-element block formats.
	DequantLegacy
	// DequantSuperblock: the 256-element super-block formats.
	DequantSuperblock
)

// DTypePolicy returns the treatment of a stored dtype, the same for both
// file formats. Dtypes that are not accepted are an error naming the type.
func DTypePolicy(d format.Dtype) (Treatment, error) {
	switch d {
	case gguf.F32:
		return CopyF32, nil
	case gguf.F16, gguf.BF16:
		return WidenF32, nil
	case gguf.Q4_0, gguf.Q4_1, gguf.Q5_0, gguf.Q5_1, gguf.Q8_0:
		return DequantLegacy, nil
	case gguf.Q2_K, gguf.Q3_K, gguf.Q4_K, gguf.Q5_K, gguf.Q6_K:
		return DequantSuperblock, nil
	default:
		name := gguf.Name(d)
		if name != "" {
			return 0, fmt.Errorf("dtype %s (id %d) is not in the accepted set: IQ*, MXFP4, TQ* and other unlisted types are rejected at load", name, d)
		}
		return 0, fmt.Errorf("unknown dtype id %d (never treated as f32)", d)
	}
}
