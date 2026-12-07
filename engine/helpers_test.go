package engine

// Fixtures and helpers shared by the engine tests.

import (
	"testing"

	"github.com/astrolox/goinference/tensor"
)

// accuracyPassageIDs is an English passage tokenized with SmolLM2's own
// tokenizer, without special tokens. Real text matters: ids from another
// model's vocabulary are gibberish and leave top-1 choices with thin margins.
//
// Text: "The river rises in the hills to the north of the town and flows
// south through a wide valley of farms and small villages. In the spring,
// melting snow swells the water, and the low fields along its banks are
// often flooded for several weeks. For this reason, most of the older houses
// were built on higher ground, and the main road follows the edge of the
// valley rather than the river itself. Today the town is known for its
// market, which is held every Saturday in the square beside the old stone
// bridge."
var accuracyPassageIDs = []int32{
	504, 4626, 13685, 281, 260, 12610, 288, 260, 4081, 282, 260, 3102, 284, 8634, 4203, 738,
	253, 3599, 12322, 282, 9022, 284, 1165, 10919, 30, 533, 260, 4921, 28, 14004, 5806, 1840,
	7947, 260, 913, 28, 284, 260, 1642, 3705, 1683, 624, 7908, 359, 1129, 23642, 327, 1545,
	3737, 30, 1068, 451, 2166, 28, 768, 282, 260, 3943, 6648, 592, 2837, 335, 2061, 2118,
	28, 284, 260, 1085, 3398, 5558, 260, 5595, 282, 260, 12322, 2161, 670, 260, 4626, 2581,
	30, 4104, 260, 3102, 314, 1343, 327, 624, 2342, 28, 527, 314, 3408, 897, 14986, 281,
	260, 5222, 19032, 260, 1573, 5692, 7395, 30,
}

// tinyllamaPassageIDs is the same passage tokenized with TinyLlama's
// tokenizer; the leading 1 is <s>.
var tinyllamaPassageIDs = []int32{
	1, 450, 8580, 364, 4637, 297, 278, 22696, 304, 278, 6641, 310, 278, 4726, 322, 24536,
	7062, 1549, 263, 9377, 19599, 310, 2215, 1516, 322, 2319, 18481, 29889, 512, 278, 6709, 29892,
	9232, 1259, 15007, 2381, 10071, 278, 4094, 29892, 322, 278, 4482, 4235, 3412, 967, 24388, 526,
	4049, 5685, 6797, 363, 3196, 11405, 29889, 1152, 445, 2769, 29892, 1556, 310, 278, 9642, 12955,
	892, 4240, 373, 6133, 5962, 29892, 322, 278, 1667, 6520, 4477, 278, 7636, 310, 278, 19599,
	3265, 1135, 278, 8580, 3528, 29889, 20628, 278, 4726, 338, 2998, 363, 967, 9999, 29892, 607,
	338, 4934, 1432, 24211, 297, 278, 6862, 17620, 278, 2030, 12565, 12945, 29889,
}

// assertCacheInvariant checks that the rows of the positions processed so
// far have been written to the cache.
func assertCacheInvariant(t *testing.T, s *Session) {
	t.Helper()
	if s.pos <= 0 || s.pos > s.cfg.ContextLen {
		return
	}
	kvRow := s.cfg.NumKVHeads * s.cfg.HeadDim
	written := s.pos // rows 0..pos−1 written by the decodes so far
	for r := 0; r < written; r++ {
		start := r * kvRow
		if allZero(s.kc[start : start+kvRow]) {
			t.Fatalf("cache row %d of layer 0 is empty but Position = %d", r, s.pos)
		}
	}
}

func allZero(v []float32) bool {
	for _, x := range v {
		if x != 0 {
			return false
		}
	}
	return true
}

// argmax returns the highest logit's index; ties go to the lowest.
func argmax(l []float32) int32 {
	best := int32(0)
	for j := 1; j < len(l); j++ {
		if l[j] > l[best] {
			best = int32(j)
		}
	}
	return best
}

// s4F32Policy is a policy with f32 output, ties to even, saturation and element
// order.
func s4F32Policy(load, read, products, accumulator string) tensor.S4Policy {
	return tensor.S4Policy{Load: load, Read: read, Products: products, Accumulator: accumulator, Output: "f32",
		Rounding: tensor.RoundNearestEven, Overflow: tensor.OverflowSaturate, Order: tensor.OrderElement}
}

func seed32(s string) [32]byte {
	var out [32]byte
	copy(out[:], s)
	return out
}
