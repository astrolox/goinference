package engine

// The engine's matrix products, run under the session's precision policy.

import "github.com/astrolox/goinference/tensor"

// dot is a matrix-vector product, y += src·x.
func (s *Session) dot(src tensor.WeightSource, x, y *tensor.Tensor) error {
	return tensor.GEMVS4(s.pool, src, x, y, s.policy)
}

// dotEp is dot followed by epilogue(start, end) over the output rows, run on
// each chunk's own worker where the product is split into chunks. The
// epilogue must read and write only rows [start, end) of its operands, so
// that chunked and whole-range runs give the same values. The caller clears
// y first.
func (s *Session) dotEp(src tensor.WeightSource, x, y *tensor.Tensor, align int, ep func(start, end int)) error {
	return tensor.GEMVS4WithEpilogue(s.pool, src, x, y, s.policy, align, ep)
}

// dotSharedEp computes ys[i] = srcs[i]·x for projections that share an input,
// encoding x once, with an epilogue as in dotEp over the merged row space of
// all the outputs.
func (s *Session) dotSharedEp(srcs []tensor.WeightSource, x *tensor.Tensor, ys []*tensor.Tensor, align int, ep func(start, end int)) error {
	for _, y := range ys {
		clear(y.Data)
	}
	return tensor.GEMVS4MultiWithEpilogue(s.pool, srcs, x, ys, s.policy, align, ep)
}

// dotPairEp computes two same-shaped products of one input in a single
// parallel section, so the epilogue can combine both outputs' rows. The
// outputs are cleared first.
func (s *Session) dotPairEp(srcA, srcB tensor.WeightSource, x *tensor.Tensor, yA, yB *tensor.Tensor, align int, ep func(start, end int)) error {
	clear(yA.Data)
	clear(yB.Data)
	return tensor.GEMVS4Paired(s.pool, srcA, srcB, x, yA, yB, s.policy, align, ep)
}

// dotBatch is the batched product: x is [batch][cols], y is
// [features][batch].
func (s *Session) dotBatch(src tensor.WeightSource, x, y *tensor.Tensor) error {
	return tensor.GEMMS4(s.pool, src, x, y, s.policy)
}
