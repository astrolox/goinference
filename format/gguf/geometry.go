package gguf

import (
	"fmt"

	"github.com/astrolox/goinference/format"
)

// Dtype is a tensor storage type id, in ggml's numbering.
type Dtype = format.Dtype

// Tensor storage type ids. Every known id has a size; an unknown id is an
// error, never assumed to be f32.
const (
	F32    Dtype = 0
	F16    Dtype = 1
	Q4_0   Dtype = 2
	Q4_1   Dtype = 3
	Q5_0   Dtype = 6
	Q5_1   Dtype = 7
	Q8_0   Dtype = 8
	Q2_K   Dtype = 10
	Q3_K   Dtype = 11
	Q4_K   Dtype = 12
	Q5_K   Dtype = 13
	Q6_K   Dtype = 14
	BF16   Dtype = 30
	F8E4M3 Dtype = 43
)

// ids 4,5 (q4_2/q4_3), 31-33 (q4_0_*), 36-38 (iq4_nl_*) are removed; any
// other id not listed above is unknown.
const maxKnownDtype = F8E4M3

type geometry struct {
	name  string
	block uint64 // values per block
	bytes uint64 // bytes per block
}

// geometryTable gives each type's block shape, used for byte sizes only. No
// TQ type is accepted for loading.
var geometryTable = []geometry{
	{"f32", 1, 4}, {"f16", 1, 2}, {"q4_0", 32, 18}, {"q4_1", 32, 20},
	{"removed(4)", 0, 0}, {"removed(5)", 0, 0},
	{"q5_0", 32, 22}, {"q5_1", 32, 24}, {"q8_0", 32, 34},
	{"q8_1", 32, 36},
	{"q2_K", 256, 84}, {"q3_K", 256, 110}, {"q4_K", 256, 144},
	{"q5_K", 256, 176}, {"q6_K", 256, 210}, {"q8_K", 256, 292},
	{"iq2_xxs", 256, 66}, {"iq2_xs", 256, 74}, {"iq3_xxs", 256, 98},
	{"iq1_s", 256, 50}, {"iq4_nl", 32, 18}, {"iq3_s", 256, 110},
	{"iq2_s", 256, 82}, {"iq4_xs", 256, 136},
	{"i8", 1, 1}, {"i16", 1, 2}, {"i32", 1, 4}, {"i64", 1, 8}, {"f64", 1, 8},
	{"iq1_m", 256, 56}, {"bf16", 1, 2},
	{"removed(31)", 0, 0}, {"removed(32)", 0, 0}, {"removed(33)", 0, 0},
	{"tq1_0", 256, 51}, {"tq2_0", 256, 66},
	{"removed(36)", 0, 0}, {"removed(37)", 0, 0}, {"removed(38)", 0, 0},
	{"mxfp4", 32, 17}, {"nvfp4", 64, 36}, {"q1_0", 128, 18},
	{"q2_0", 64, 18}, {"f8_e4m3", 1, 1},
}

// geometryOf returns the storage geometry for dtype, or an error for unknown
// or removed ids.
func geometryOf(d Dtype) (geometry, error) {
	if uint64(d) < uint64(len(geometryTable)) {
		g := geometryTable[d]
		if g.block != 0 {
			return g, nil
		}
		return geometry{}, fmt.Errorf("removed ggml type id %d (%s)", d, g.name)
	}
	return geometry{}, fmt.Errorf("unknown ggml type id %d (up to %d known)", d, maxKnownDtype)
}

// Name returns the dtype's canonical name ("q4_K", …), or "".
func Name(d Dtype) string {
	if uint64(d) < uint64(len(geometryTable)) && geometryTable[d].block != 0 {
		return geometryTable[d].name
	}
	return ""
}
