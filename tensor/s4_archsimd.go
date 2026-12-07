//go:build amd64

package tensor

import (
	"encoding/binary"
	"math"
	"simd/archsimd"
	"unsafe"
)

// The archsimd S4 paths. Each reads the weights straight from memory, keeps
// the Read, Multiply and Accumulate steps in registers, hands exact block
// sums (codes) or products (float) to the shared tail (s4_fast.go), and gives
// the reference's result bit for bit.
//
//   - archsimd-c8: read=c8 on Q8_0 memory. Codes widen to int16 lanes, where
//     products are exact (|w·x| ≤ 128·127); i8 products saturate one by one;
//     VPMADDWD pair sums are exact in int32.
//   - archsimd-c16: read=c16 on c16 memory. Products and pair sums are exact
//     in int32 (2·32768·32767 < 2³¹); the block sum widens to int64.
//   - archsimd-f32: read=f32 on any memory. Weights decode exactly to F32,
//     products are F32 (or F16, rounded per element), and the sum follows
//     `order` exactly.
//
// Activations are coded by the reference's encoder, so the two cannot drift.

func init() {
	if !archsimd.X86.AVX2() {
		return
	}
	s4Register(10, s4ServeArchC8)
	s4Register(11, s4ServeArchC16)
	s4Register(12, s4ServeArchF32)
	s4Register(13, s4ServeArchC4)
	s4Register(14, s4ServeArchQ5)
	s4Register(15, s4ServeArchQ4K)
	s4Register(16, s4ServeArchQ6K)
	s4Register(17, s4ServeArchQ4_1)
	s4Register(18, s4ServeArchQ5_1)
	s4Register(19, s4ServeArchQ5K)
	s4Register(20, s4ServeArchQ2K)
	s4Register(21, s4ServeArchQ3K)
	s4AmaxFiniteImpl, s4CodesRNEImpl = s4AmaxFiniteVec, s4CodesRNEVec
	s4AmaxK8Impl = s4AmaxOnlyVec
}

// s4AmaxFiniteVec is s4AmaxFinite on one 32-value block, eight lanes at
// a time. Magnitudes compare as their bit patterns: for non-negative
// finite floats the integer order is the float order.
func s4AmaxFiniteVec(x []float32) (amax, maxv float32, ok bool) {
	if len(x) != 32 {
		return s4AmaxFinite(x)
	}
	abs := archsimd.BroadcastInt32x8(0x7fffffff)
	inf := archsimd.BroadcastInt32x8(0x7f800000)
	var m archsimd.Int32x8
	bad := uint8(0)
	for i := 0; i < 32; i += 8 {
		v := archsimd.LoadFloat32x8(x[i:][:8]).AsInt32x8().And(abs)
		bad |= v.GreaterEqual(inf).ToBits()
		m = m.Max(v)
	}
	if bad != 0 {
		return 0, 0, false
	}
	m4 := m.GetLo().Max(m.GetHi())
	bits := max(m4.GetElem(0), m4.GetElem(1), m4.GetElem(2), m4.GetElem(3))
	if bits == 0 {
		return 0, 0, true
	}
	for _, v := range x { // the first value of that magnitude, sign kept
		if int32(math.Float32bits(v)&0x7fffffff) == bits {
			return math.Float32frombits(uint32(bits)), v, true
		}
	}
	panic("unreachable")
}

// s4AmaxOnlyVec is s4AmaxOnly for lengths that are multiples of 8: the
// largest magnitude, compared as integer bit patterns, or ok=false for Inf or
// NaN.
func s4AmaxOnlyVec(x []float32) (float32, bool) {
	if len(x) == 0 || len(x)%8 != 0 {
		return s4AmaxOnly(x)
	}
	abs := archsimd.BroadcastInt32x8(0x7fffffff)
	inf := archsimd.BroadcastInt32x8(0x7f800000)
	var m archsimd.Int32x8
	bad := uint8(0)
	for i := 0; i < len(x); i += 8 {
		v := archsimd.LoadFloat32x8(x[i:][:8]).AsInt32x8().And(abs)
		bad |= v.GreaterEqual(inf).ToBits()
		m = m.Max(v)
	}
	if bad != 0 {
		return 0, false
	}
	m4 := m.GetLo().Max(m.GetHi())
	return math.Float32frombits(uint32(max(m4.GetElem(0), m4.GetElem(1), m4.GetElem(2), m4.GetElem(3)))), true
}

// s4CodesRNEVec is s4CodesRNE four values at a time: the same F64
// division, round to nearest even and clamp, in vector registers.
func s4CodesRNEVec(x []float32, scale float64, lo, hi float64, codes []int8) {
	if scale == 0 || len(x)%4 != 0 {
		s4CodesRNE(x, scale, lo, hi, codes)
		return
	}
	d := archsimd.BroadcastFloat64x4(scale)
	lov, hiv := archsimd.BroadcastFloat64x4(lo), archsimd.BroadcastFloat64x4(hi)
	var q [4]int32
	for i := 0; i < len(x); i += 4 {
		archsimd.LoadFloat32x4(x[i:][:4]).ConvertToFloat64().Div(d).Round().Max(lov).Min(hiv).ConvertToInt32().Store(q[:])
		c := codes[i:][:4]
		c[0], c[1], c[2], c[3] = int8(q[0]), int8(q[1]), int8(q[2]), int8(q[3])
	}
}

// int16View aliases a byte slice as int16 codes. c16 offsets are all even
// (block prefix 4, block span 68, rows allocated by the loader), so the
// 2-byte alignment holds.
func int16View(b []byte) []int16 {
	if len(b) == 0 {
		return nil
	}
	return unsafe.Slice((*int16)(unsafe.Pointer(unsafe.SliceData(b))), len(b)/2)
}

func s4ServeArchC8(s S4Source) *s4Path {
	p := s.policy
	if !s4FastRounding(p) || s.plan.read != "c8" || s4MemKind(s.src) != "c8" || !s4ExactCodes(s.plan.wMult, s.plan.xMult, p) || s.plan.act != "c8" ||
		!s4IsInt(p.Products) || !s4IsInt(p.Accumulator) {
		return nil
	}
	kp, ka := s4KindOf(p.Products), s4KindOf(p.Accumulator)
	return &s4Path{name: "archsimd-c8", fused: "read+multiply+accumulate in registers (no conversion: memory holds c8); scale+total",
		arith: s4ArithNote("products", kp, "i16") + "; " + s4ArithNote("accumulator", ka, "i32") + "; scale f32: native; " + s4ArithNote("output", s4KindOf(p.Output), ""),
		prep:  s4ArchC8GEMM}
}

func s4ArchC8GEMM(p *Pool, s S4Source, x, y []float32, batch int, tag int) (*s4Job, error) {
	acts, err := s4ActRows(s, x, batch)
	if err != nil {
		return nil, err
	}
	n := s.Cols()
	nb := n / 32
	aq := make([]int8, batch*n)
	xs := make([]float32, batch*nb)
	for j, a := range acts {
		copy(aq[j*n:], a.c8)
		a.scalesF32(xs[j*nb : (j+1)*nb])
	}
	lo, hi, clamp := s4ProductClamp(s.plan.wMult, s.plan.xMult, s.policy)
	t := newS4Tail(s.policy, s.plan.wMult)
	// The common tail (element order, F32 scale and output) folds into the block
	// loop, with the same operations in the same order as s4Tail.codes.
	fused := t.ks == kF32 && t.ko == kF32
	var aqw []int16
	if !(fused && batch == 1) {
		// Every output row reads the same activation codes, so widen them once per
		// call. With batch 1 the row kernel reads the int8 codes directly.
		aqw = int16FromBytes(p.Scratch(tag+2, batch*n*2))
		for j := 0; j < batch; j++ {
			src := aq[j*n : (j+1)*n]
			dst := aqw[j*n : (j+1)*n]
			i := 0
			for ; i+32 <= n; i += 32 {
				wv := archsimd.LoadInt8x32(src[i : i+32])
				wv.GetLo().ExtendToInt16().Store(dst[i : i+16])
				wv.GetHi().ExtendToInt16().Store(dst[i+16 : i+32])
			}
			for ; i < n; i++ {
				dst[i] = int16(src[i])
			}
		}
	}
	v := s.src.(QuantView)
	span := v.rowSpan()
	nan := newS4NaNRows(s, x, batch)
	var errs s4Errs
	job := &s4Job{errs: &errs}
	job.rows = func(start, end int) {
		var sums []int64
		var ws []float32
		if !fused {
			sums = make([]int64, batch*nb)
			ws = make([]float32, nb)
		}
		accs := make([]s4Total, batch)
		lov, hiv := archsimd.BroadcastInt16x16(int16(lo)), archsimd.BroadcastInt16x16(int16(hi))
		ones := archsimd.BroadcastInt16x16(1)
		// Four-row groups serve the common tail with exact products.
		fast4 := fused && !clamp && !t.lanes && batch >= 4
		jstart := 0
		if fast4 {
			jstart = batch &^ 3
		}
		first := start
		if fused && batch == 1 && !clamp && !t.lanes {
			// batch 1, default order: four weight rows per call, the rest below
			for ; first+4 <= end; first += 4 {
				r := first
				y[r], y[r+1], y[r+2], y[r+3] = s4Q8Row4(v.bytes[r*span:(r+1)*span], v.bytes[(r+1)*span:(r+2)*span],
					v.bytes[(r+2)*span:(r+3)*span], v.bytes[(r+3)*span:(r+4)*span], aq, xs)
				for k := r; k < r+4; k++ {
					if err := nan.fix(k, y); err != nil {
						errs.set(k, err)
						return
					}
				}
			}
		}
		for r := first; r < end; r++ {
			row := v.bytes[r*span : (r+1)*span]
			if fused && batch == 1 {
				// One activation row.
				if clamp {
					y[r] = s4ArchC8RowClamp(row, aq, xs, lov, hiv, ones, t.lanes)
				} else {
					y[r] = s4ArchC8Row(row, aq, xs, t.lanes)
				}
				if err := nan.fix(r, y); err != nil {
					errs.set(r, err)
					return
				}
				continue
			}
			for j := range accs {
				accs[j] = s4Total{lanes: t.lanes}
			}
			for j := 0; j < jstart; j += 4 {
				// Blocks of four activation rows in block order: the weights serve all four,
				// the block sums come from one reduction tree, and the scale step and running
				// sum are 4-lane F32 operations, one IEEE operation per lane. |sum| ≤
				// 127·127·32, exact in int32 and F32.
				var acc archsimd.Float32x4
				for b := 0; b < nb; b++ {
					w := row[b*34:][:34]
					dw := F16ToF32(binary.LittleEndian.Uint16(w))
					wv := archsimd.LoadInt8x32(int8View(w[2:34]))
					wl, wh := wv.GetLo().ExtendToInt16(), wv.GetHi().ExtendToInt16()
					o := b * 32
					q0, q1, q2, q3 := aqw[j*n+o:][:32], aqw[(j+1)*n+o:][:32], aqw[(j+2)*n+o:][:32], aqw[(j+3)*n+o:][:32]
					d0 := wl.DotProductPairs(archsimd.LoadInt16x16(q0[:16])).Add(wh.DotProductPairs(archsimd.LoadInt16x16(q0[16:32])))
					d1 := wl.DotProductPairs(archsimd.LoadInt16x16(q1[:16])).Add(wh.DotProductPairs(archsimd.LoadInt16x16(q1[16:32])))
					d2 := wl.DotProductPairs(archsimd.LoadInt16x16(q2[:16])).Add(wh.DotProductPairs(archsimd.LoadInt16x16(q2[16:32])))
					d3 := wl.DotProductPairs(archsimd.LoadInt16x16(q3[:16])).Add(wh.DotProductPairs(archsimd.LoadInt16x16(q3[16:32])))
					xa := [4]float32{xs[j*nb+b], xs[(j+1)*nb+b], xs[(j+2)*nb+b], xs[(j+3)*nb+b]}
					sc := archsimd.BroadcastFloat32x4(dw).Mul(archsimd.LoadFloat32x4Array(&xa))
					acc = acc.Add(s4Sum4(d0, d1, d2, d3).ConvertToFloat32().Mul(sc))
				}
				var ya [4]float32
				acc.StoreArray(&ya)
				for k := 0; k < 4; k++ {
					y[r*batch+j+k] = ya[k]
				}
			}
			for b := 0; b < nb; b++ {
				w := row[b*34:][:34]
				dw := F16ToF32(binary.LittleEndian.Uint16(w))
				wv := archsimd.LoadInt8x32(int8View(w[2:34]))
				wl, wh := wv.GetLo().ExtendToInt16(), wv.GetHi().ExtendToInt16()
				qoff := b*32 + jstart*n // + j*n as j advances (aqw is batch×n)
				for j := jstart; j < batch; j++ {
					// two loads of the pre-widened codes
					ql := archsimd.LoadInt16x16(aqw[qoff:][:16])
					qh := archsimd.LoadInt16x16(aqw[qoff+16:][:16])
					var acc archsimd.Int32x8
					if clamp {
						pl := wl.Mul(ql).Max(lov).Min(hiv)
						ph := wh.Mul(qh).Max(lov).Min(hiv)
						acc = pl.DotProductPairs(ones).Add(ph.DotProductPairs(ones))
					} else {
						acc = wl.DotProductPairs(ql).Add(wh.DotProductPairs(qh))
					}
					sum := reduceInReg(acc)
					if fused {
						accs[j].add(b, float32(float32(dw*xs[j*nb+b])*float32(sum)))
					} else {
						sums[j*nb+b] = int64(sum)
					}
					qoff += n
				}
				if !fused {
					ws[b] = dw
				}
			}
			for j := jstart; j < batch; j++ {
				if fused {
					y[r*batch+j] = accs[j].sum()
				} else {
					y[r*batch+j] = t.codes(sums[j*nb:(j+1)*nb], ws, xs[j*nb:(j+1)*nb])
				}
			}
			if err := nan.fix(r, y); err != nil {
				errs.set(r, err)
				return
			}
		}
	}
	return job, nil
}

// s4F16Decode is the common case of F16ToF32 as an inline expression, so row
// kernels decode block scales without a call that would spill their
// registers. Extreme exponents take the out-of-line path.
func s4F16Decode(h uint16) float32 {
	u := uint32(h)
	e := u >> 10 & 31
	if e == 0 || e == 31 {
		return s4F16DecodeSlow(u, e)
	}
	return math.Float32frombits(u>>15<<31 | (e+112)<<23 | u&0x3FF<<13)
}

// s4F16DecodeSlow handles Inf, NaN, subnormal and zero scales with the same
// bits as F16ToF32. It stays out of line to keep s4F16Decode inlinable.
//
//go:noinline
func s4F16DecodeSlow(u, e uint32) float32 {
	if e == 31 {
		return math.Float32frombits(u>>15<<31 | 0x7F800000 | u&0x3FF<<13)
	}
	m := float32(u&0x3FF) * 0x1p-24
	if u&0x8000 != 0 {
		m = -m
	}
	return m
}

// s4ArchC8Row computes one c8 output value for exact products, applying each
// block's scales in F32 as the sums are produced.
func s4ArchC8Row(row []byte, aq []int8, xs []float32, lanes bool) float32 {
	acc := s4Total{lanes: lanes}
	wcur, qcur := row, aq
	ones := archsimd.BroadcastInt16x16(1)
	zero8 := archsimd.BroadcastInt8x32(0)
	// Eight blocks at a time: the scales gather and decode as one vector, the F32
	// tail runs as vector operations, and the total keeps its order.
	body, expM, signM := archsimd.BroadcastInt32x8(0x7fff), archsimd.BroadcastInt32x8(0x7c00), archsimd.BroadcastInt32x8(0x8000)
	rebias := archsimd.BroadcastInt32x8(112 << 23)
	var accv archsimd.Float32x8
	var s0 float32
	nb := len(xs)
	xcur := xs
	g := nb / 8 * 8
	for b := 0; b < g; b += 8 {
		// Constant-length windows, so that bounds checks can be removed.
		wg := wcur[:272]
		qg := qcur[:256]
		xg := xcur[:8]
		// Gather the scales (34 bytes apart) and decode them as one vector. The block
		// sums are built directly in registers, which is much faster than a round
		// trip through the stack.
		var hv archsimd.Int16x8
		h0 := binary.LittleEndian.Uint16(wg)
		h1 := binary.LittleEndian.Uint16(wg[34:])
		h2 := binary.LittleEndian.Uint16(wg[68:])
		h3 := binary.LittleEndian.Uint16(wg[102:])
		h4 := binary.LittleEndian.Uint16(wg[136:])
		h5 := binary.LittleEndian.Uint16(wg[170:])
		h6 := binary.LittleEndian.Uint16(wg[204:])
		h7 := binary.LittleEndian.Uint16(wg[238:])
		hv = hv.SetElem(0, int16(h0)).SetElem(1, int16(h1)).SetElem(2, int16(h2)).SetElem(3, int16(h3)).
			SetElem(4, int16(h4)).SetElem(5, int16(h5)).SetElem(6, int16(h6)).SetElem(7, int16(h7))
		u := hv.AsUint16x8().ExtendToUint32().AsInt32x8()
		e := u.And(expM)
		var dw archsimd.Float32x8
		if e.Equal(archsimd.BroadcastInt32x8(0)).Or(e.Equal(expM)).ToBits() != 0 {
			var dws [8]float32
			for k, h := range [8]uint16{h0, h1, h2, h3, h4, h5, h6, h7} {
				dws[k] = s4F16Decode(h)
			}
			dw = archsimd.LoadFloat32x8(dws[:])
		} else {
			dw = u.And(body).ShiftAllLeft(13).Add(rebias).
				Or(u.And(signM).ShiftAllLeft(16)).AsFloat32x8()
		}
		var s4lo, s4hi archsimd.Int32x4
		{
			wv := archsimd.LoadInt8x32(int8View(wg[2:34]))
			qv := archsimd.LoadInt8x32(qg[:32])
			qs := qv.Neg().IfElse(wv.Less(zero8), qv)
			s4lo = s4lo.SetElem(0, reduceInReg(wv.Abs().AsUint8x32().DotProductPairsSaturated(qs).DotProductPairs(ones)))
		}
		{
			wv := archsimd.LoadInt8x32(int8View(wg[36:68]))
			qv := archsimd.LoadInt8x32(qg[32:64])
			qs := qv.Neg().IfElse(wv.Less(zero8), qv)
			s4lo = s4lo.SetElem(1, reduceInReg(wv.Abs().AsUint8x32().DotProductPairsSaturated(qs).DotProductPairs(ones)))
		}
		{
			wv := archsimd.LoadInt8x32(int8View(wg[70:102]))
			qv := archsimd.LoadInt8x32(qg[64:96])
			qs := qv.Neg().IfElse(wv.Less(zero8), qv)
			s4lo = s4lo.SetElem(2, reduceInReg(wv.Abs().AsUint8x32().DotProductPairsSaturated(qs).DotProductPairs(ones)))
		}
		{
			wv := archsimd.LoadInt8x32(int8View(wg[104:136]))
			qv := archsimd.LoadInt8x32(qg[96:128])
			qs := qv.Neg().IfElse(wv.Less(zero8), qv)
			s4lo = s4lo.SetElem(3, reduceInReg(wv.Abs().AsUint8x32().DotProductPairsSaturated(qs).DotProductPairs(ones)))
		}
		{
			wv := archsimd.LoadInt8x32(int8View(wg[138:170]))
			qv := archsimd.LoadInt8x32(qg[128:160])
			qs := qv.Neg().IfElse(wv.Less(zero8), qv)
			s4hi = s4hi.SetElem(0, reduceInReg(wv.Abs().AsUint8x32().DotProductPairsSaturated(qs).DotProductPairs(ones)))
		}
		{
			wv := archsimd.LoadInt8x32(int8View(wg[172:204]))
			qv := archsimd.LoadInt8x32(qg[160:192])
			qs := qv.Neg().IfElse(wv.Less(zero8), qv)
			s4hi = s4hi.SetElem(1, reduceInReg(wv.Abs().AsUint8x32().DotProductPairsSaturated(qs).DotProductPairs(ones)))
		}
		{
			wv := archsimd.LoadInt8x32(int8View(wg[206:238]))
			qv := archsimd.LoadInt8x32(qg[192:224])
			qs := qv.Neg().IfElse(wv.Less(zero8), qv)
			s4hi = s4hi.SetElem(2, reduceInReg(wv.Abs().AsUint8x32().DotProductPairsSaturated(qs).DotProductPairs(ones)))
		}
		{
			wv := archsimd.LoadInt8x32(int8View(wg[240:272]))
			qv := archsimd.LoadInt8x32(qg[224:256])
			qs := qv.Neg().IfElse(wv.Less(zero8), qv)
			s4hi = s4hi.SetElem(3, reduceInReg(wv.Abs().AsUint8x32().DotProductPairsSaturated(qs).DotProductPairs(ones)))
		}
		sumv := archsimd.BroadcastInt32x8(0).SetLo(s4lo).SetHi(s4hi)
		prod := sumv.ConvertToFloat32().
			Mul(dw.Mul(archsimd.LoadFloat32x8(xg)))
		xcur = xcur[8:]
		wcur = wcur[272:]
		qcur = qcur[256:]
		if lanes {
			accv = accv.Add(prod)
			continue
		}
		// Keep the running total in a register.
		var pa [8]float32
		prod.Store(pa[:])
		s0 += pa[0]
		s0 += pa[1]
		s0 += pa[2]
		s0 += pa[3]
		s0 += pa[4]
		s0 += pa[5]
		s0 += pa[6]
		s0 += pa[7]
	}
	if !lanes {
		acc.p[0] = s0
	}
	if lanes && g > 0 {
		a4lo, a4hi := accv.GetLo(), accv.GetHi()
		acc.p[0] = a4lo.GetElem(0)
		acc.p[1] = a4lo.GetElem(1)
		acc.p[2] = a4lo.GetElem(2)
		acc.p[3] = a4lo.GetElem(3)
		acc.p[4] = a4hi.GetElem(0)
		acc.p[5] = a4hi.GetElem(1)
		acc.p[6] = a4hi.GetElem(2)
		acc.p[7] = a4hi.GetElem(3)
	}
	for b := g; b < nb; b++ {
		// the block scale decodes inline
		h := binary.LittleEndian.Uint16(wcur)
		u := uint32(h)
		e := u >> 10 & 31
		var dw float32
		if e == 0 || e == 31 {
			dw = s4F16Decode(h)
		} else {
			dw = math.Float32frombits(u>>15<<31 | (e+112)<<23 | u&0x3FF<<13)
		}
		wv := archsimd.LoadInt8x32(int8View(wcur[2:34]))
		qv := archsimd.LoadInt8x32(qcur[:32])
		// |w| as the unsigned operand (Abs, not the raw bits — w mod 256
		// is not |w|), the sign flipped onto the codes per byte
		qs := qv.Neg().IfElse(wv.Less(zero8), qv)
		sum := reduceInReg(wv.Abs().AsUint8x32().DotProductPairsSaturated(qs).DotProductPairs(ones))
		acc.add(b, float32(float32(dw*xs[b])*float32(sum)))
		wcur = wcur[34:]
		qcur = qcur[32:]
	}
	return acc.sum()
}

// s4ArchC8RowClamp is s4ArchC8Row with each product saturated to [lo, hi].
func s4ArchC8RowClamp(row []byte, aq []int8, xs []float32, lo, hi, ones archsimd.Int16x16, lanes bool) float32 {
	acc := s4Total{lanes: lanes}
	wcur, qcur := row, aq
	body, expM, signM := archsimd.BroadcastInt32x8(0x7fff), archsimd.BroadcastInt32x8(0x7c00), archsimd.BroadcastInt32x8(0x8000)
	rebias := archsimd.BroadcastInt32x8(112 << 23)
	var accv archsimd.Float32x8
	nb := len(xs)
	xcur := xs
	g := nb / 8 * 8
	for b := 0; b < g; b += 8 {
		// Constant-length windows, so that bounds checks can be removed.
		wg := wcur[:272]
		qg := qcur[:256]
		xg := xcur[:8]
		// Build the vectors directly in registers.
		h0 := binary.LittleEndian.Uint16(wg)
		h1 := binary.LittleEndian.Uint16(wg[34:])
		h2 := binary.LittleEndian.Uint16(wg[68:])
		h3 := binary.LittleEndian.Uint16(wg[102:])
		h4 := binary.LittleEndian.Uint16(wg[136:])
		h5 := binary.LittleEndian.Uint16(wg[170:])
		h6 := binary.LittleEndian.Uint16(wg[204:])
		h7 := binary.LittleEndian.Uint16(wg[238:])
		var hv archsimd.Int16x8
		hv = hv.SetElem(0, int16(h0)).SetElem(1, int16(h1)).SetElem(2, int16(h2)).SetElem(3, int16(h3)).
			SetElem(4, int16(h4)).SetElem(5, int16(h5)).SetElem(6, int16(h6)).SetElem(7, int16(h7))
		u := hv.AsUint16x8().ExtendToUint32().AsInt32x8()
		e := u.And(expM)
		var dw archsimd.Float32x8
		if e.Equal(archsimd.BroadcastInt32x8(0)).Or(e.Equal(expM)).ToBits() != 0 {
			var dws [8]float32
			for k, h := range [8]uint16{h0, h1, h2, h3, h4, h5, h6, h7} {
				dws[k] = s4F16Decode(h)
			}
			dw = archsimd.LoadFloat32x8(dws[:])
		} else {
			dw = u.And(body).ShiftAllLeft(13).Add(rebias).
				Or(u.And(signM).ShiftAllLeft(16)).AsFloat32x8()
		}
		var s4lo, s4hi archsimd.Int32x4
		{
			wv := archsimd.LoadInt8x32(int8View(wg[2:34]))
			qv := archsimd.LoadInt8x32(qg[:32])
			pl := wv.GetLo().ExtendToInt16().Mul(qv.GetLo().ExtendToInt16()).Max(lo).Min(hi)
			ph := wv.GetHi().ExtendToInt16().Mul(qv.GetHi().ExtendToInt16()).Max(lo).Min(hi)
			s4lo = s4lo.SetElem(0, reduceInReg(pl.DotProductPairs(ones).Add(ph.DotProductPairs(ones))))
		}
		{
			wv := archsimd.LoadInt8x32(int8View(wg[36:68]))
			qv := archsimd.LoadInt8x32(qg[32:64])
			pl := wv.GetLo().ExtendToInt16().Mul(qv.GetLo().ExtendToInt16()).Max(lo).Min(hi)
			ph := wv.GetHi().ExtendToInt16().Mul(qv.GetHi().ExtendToInt16()).Max(lo).Min(hi)
			s4lo = s4lo.SetElem(1, reduceInReg(pl.DotProductPairs(ones).Add(ph.DotProductPairs(ones))))
		}
		{
			wv := archsimd.LoadInt8x32(int8View(wg[70:102]))
			qv := archsimd.LoadInt8x32(qg[64:96])
			pl := wv.GetLo().ExtendToInt16().Mul(qv.GetLo().ExtendToInt16()).Max(lo).Min(hi)
			ph := wv.GetHi().ExtendToInt16().Mul(qv.GetHi().ExtendToInt16()).Max(lo).Min(hi)
			s4lo = s4lo.SetElem(2, reduceInReg(pl.DotProductPairs(ones).Add(ph.DotProductPairs(ones))))
		}
		{
			wv := archsimd.LoadInt8x32(int8View(wg[104:136]))
			qv := archsimd.LoadInt8x32(qg[96:128])
			pl := wv.GetLo().ExtendToInt16().Mul(qv.GetLo().ExtendToInt16()).Max(lo).Min(hi)
			ph := wv.GetHi().ExtendToInt16().Mul(qv.GetHi().ExtendToInt16()).Max(lo).Min(hi)
			s4lo = s4lo.SetElem(3, reduceInReg(pl.DotProductPairs(ones).Add(ph.DotProductPairs(ones))))
		}
		{
			wv := archsimd.LoadInt8x32(int8View(wg[138:170]))
			qv := archsimd.LoadInt8x32(qg[128:160])
			pl := wv.GetLo().ExtendToInt16().Mul(qv.GetLo().ExtendToInt16()).Max(lo).Min(hi)
			ph := wv.GetHi().ExtendToInt16().Mul(qv.GetHi().ExtendToInt16()).Max(lo).Min(hi)
			s4hi = s4hi.SetElem(0, reduceInReg(pl.DotProductPairs(ones).Add(ph.DotProductPairs(ones))))
		}
		{
			wv := archsimd.LoadInt8x32(int8View(wg[172:204]))
			qv := archsimd.LoadInt8x32(qg[160:192])
			pl := wv.GetLo().ExtendToInt16().Mul(qv.GetLo().ExtendToInt16()).Max(lo).Min(hi)
			ph := wv.GetHi().ExtendToInt16().Mul(qv.GetHi().ExtendToInt16()).Max(lo).Min(hi)
			s4hi = s4hi.SetElem(1, reduceInReg(pl.DotProductPairs(ones).Add(ph.DotProductPairs(ones))))
		}
		{
			wv := archsimd.LoadInt8x32(int8View(wg[206:238]))
			qv := archsimd.LoadInt8x32(qg[192:224])
			pl := wv.GetLo().ExtendToInt16().Mul(qv.GetLo().ExtendToInt16()).Max(lo).Min(hi)
			ph := wv.GetHi().ExtendToInt16().Mul(qv.GetHi().ExtendToInt16()).Max(lo).Min(hi)
			s4hi = s4hi.SetElem(2, reduceInReg(pl.DotProductPairs(ones).Add(ph.DotProductPairs(ones))))
		}
		{
			wv := archsimd.LoadInt8x32(int8View(wg[240:272]))
			qv := archsimd.LoadInt8x32(qg[224:256])
			pl := wv.GetLo().ExtendToInt16().Mul(qv.GetLo().ExtendToInt16()).Max(lo).Min(hi)
			ph := wv.GetHi().ExtendToInt16().Mul(qv.GetHi().ExtendToInt16()).Max(lo).Min(hi)
			s4hi = s4hi.SetElem(3, reduceInReg(pl.DotProductPairs(ones).Add(ph.DotProductPairs(ones))))
		}
		sumv := archsimd.BroadcastInt32x8(0).SetLo(s4lo).SetHi(s4hi)
		prod := sumv.ConvertToFloat32().
			Mul(dw.Mul(archsimd.LoadFloat32x8(xg)))
		xcur = xcur[8:]
		wcur = wcur[272:]
		qcur = qcur[256:]
		if lanes {
			accv = accv.Add(prod)
			continue
		}
		p4lo, p4hi := prod.GetLo(), prod.GetHi()
		acc.p[0] += p4lo.GetElem(0)
		acc.p[0] += p4lo.GetElem(1)
		acc.p[0] += p4lo.GetElem(2)
		acc.p[0] += p4lo.GetElem(3)
		acc.p[0] += p4hi.GetElem(0)
		acc.p[0] += p4hi.GetElem(1)
		acc.p[0] += p4hi.GetElem(2)
		acc.p[0] += p4hi.GetElem(3)
	}
	if lanes && g > 0 {
		a4lo, a4hi := accv.GetLo(), accv.GetHi()
		acc.p[0] = a4lo.GetElem(0)
		acc.p[1] = a4lo.GetElem(1)
		acc.p[2] = a4lo.GetElem(2)
		acc.p[3] = a4lo.GetElem(3)
		acc.p[4] = a4hi.GetElem(0)
		acc.p[5] = a4hi.GetElem(1)
		acc.p[6] = a4hi.GetElem(2)
		acc.p[7] = a4hi.GetElem(3)
	}
	for b := g; b < nb; b++ {
		// the block scale decodes inline
		h := binary.LittleEndian.Uint16(wcur)
		u := uint32(h)
		e := u >> 10 & 31
		var dw float32
		if e == 0 || e == 31 {
			dw = s4F16Decode(h)
		} else {
			dw = math.Float32frombits(u>>15<<31 | (e+112)<<23 | u&0x3FF<<13)
		}
		wv := archsimd.LoadInt8x32(int8View(wcur[2:34]))
		qv := archsimd.LoadInt8x32(qcur[:32])
		pl := wv.GetLo().ExtendToInt16().Mul(qv.GetLo().ExtendToInt16()).Max(lo).Min(hi)
		ph := wv.GetHi().ExtendToInt16().Mul(qv.GetHi().ExtendToInt16()).Max(lo).Min(hi)
		sum := reduceInReg(pl.DotProductPairs(ones).Add(ph.DotProductPairs(ones)))
		acc.add(b, float32(float32(dw*xs[b])*float32(sum)))
		wcur = wcur[34:]
		qcur = qcur[32:]
	}
	return acc.sum()
}

// s4Total is the Total step with F32 output: element order is one chain of
// adds; lanes order is eight partial sums (block b into b mod 8).
type s4Total struct {
	p     [8]float32
	lanes bool
}

func (t *s4Total) add(b int, v float32) {
	if t.lanes {
		t.p[b&7] += v
	} else {
		t.p[0] += v
	}
}

func (t *s4Total) sum() float32 {
	if !t.lanes {
		return t.p[0]
	}
	p := &t.p
	return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]))
}

func s4ServeArchC16(s S4Source) *s4Path {
	p := s.policy
	if !s4FastRounding(p) || s.plan.read != "c16" || s4MemKind(s.src) != "c16" || !s4ExactCodes(s.plan.wMult, s.plan.xMult, p) || s.plan.act != "c16" ||
		!s4IsInt(p.Products) || !s4IsInt(p.Accumulator) {
		return nil
	}
	if _, _, clamp := s4ProductClamp(s.plan.wMult, s.plan.xMult, p); clamp {
		return nil // saturating products need the exact product first
	}
	return &s4Path{name: "archsimd-c16", fused: "read+multiply+accumulate in registers (no conversion: memory holds c16); scale+total",
		arith: s4ArithNote("products", s4KindOf(p.Products), "") + " (exact in i32 lanes); accumulator i64: native; scale f64: native; " + s4ArithNote("output", s4KindOf(p.Output), ""),
		prep:  s4ArchC16GEMM}
}

func s4ArchC16GEMM(p *Pool, s S4Source, x, y []float32, batch int, tag int) (*s4Job, error) {
	acts, err := s4ActRows(s, x, batch)
	if err != nil {
		return nil, err
	}
	n := s.Cols()
	nb := n / 32
	xs := f32FromBytes(p.Scratch(tag+1, batch*nb*4))
	for j, a := range acts {
		a.scalesF32(xs[j*nb : (j+1)*nb])
	}
	t := newS4Tail(s.policy, s.plan.wMult)
	fused := t.ko == kF32
	v := s.src.(QuantView)
	span := v.rowSpan()
	nan := newS4NaNRows(s, x, batch)
	var errs s4Errs
	job := &s4Job{errs: &errs}
	job.rows = func(start, end int) {
		var sums []int64
		var ws []float32
		if !(fused && batch == 1) {
			sums = make([]int64, batch*nb)
			ws = make([]float32, nb)
		}
		var parts [4]int64
		// Four-row groups serve the common tail.
		jstart := 0
		if fused && !t.lanes && t.ks != kF32 {
			jstart = batch &^ 3
		}
		for r := start; r < end; r++ {
			row := v.bytes[r*span : (r+1)*span]
			if fused && batch == 1 {
				y[r] = s4ArchC16Row(row, acts[0].c16, xs, t.lanes)
				if err := nan.fix(r, y); err != nil {
					errs.set(r, err)
					return
				}
				continue
			}
			for j := 0; j < jstart; j += 4 {
				// Four activation rows share one load of the weights. Pair sums are exact in
				// int32 and their conversion and sums exact in F64. The scale step, rounding
				// to F32 and running sum are 4-lane operations in block order, without FMA.
				var acc archsimd.Float32x4
				for b := 0; b < nb; b++ {
					w := row[b*68:][:68]
					w0 := archsimd.LoadInt16x16(int16View(w[4:36]))
					w1 := archsimd.LoadInt16x16(int16View(w[36:68]))
					q0, q1, q2, q3 := acts[j].c16[b*32:][:32], acts[j+1].c16[b*32:][:32], acts[j+2].c16[b*32:][:32], acts[j+3].c16[b*32:][:32]
					rowSum := func(q []int16) archsimd.Float64x4 {
						lo := w0.DotProductPairs(archsimd.LoadInt16x16(q[:16]))
						hi := w1.DotProductPairs(archsimd.LoadInt16x16(q[16:]))
						return lo.GetLo().ConvertToFloat64().Add(lo.GetHi().ConvertToFloat64()).
							Add(hi.GetLo().ConvertToFloat64().Add(hi.GetHi().ConvertToFloat64()))
					}
					r0, r1, r2, r3 := rowSum(q0), rowSum(q1), rowSum(q2), rowSum(q3)
					// [Σr0, Σr1, Σr2, Σr3]: the pair-add folds each row's
					// four lanes to two; the halves then add
					u := r0.ConcatAddPairsGrouped(r1)
					vv := r2.ConcatAddPairsGrouped(r3)
					sum01 := u.GetLo().Add(u.GetHi())
					sum23 := vv.GetLo().Add(vv.GetHi())
					sums := archsimd.BroadcastFloat64x4(0).SetLo(sum01).SetHi(sum23)
					dwv := archsimd.BroadcastFloat64x4(float64(math.Float32frombits(binary.LittleEndian.Uint32(w))))
					xa := [4]float64{float64(xs[j*nb+b]), float64(xs[(j+1)*nb+b]), float64(xs[(j+2)*nb+b]), float64(xs[(j+3)*nb+b])}
					term := dwv.Mul(archsimd.LoadFloat64x4Array(&xa)).Mul(sums)
					acc = acc.Add(term.ConvertToFloat32())
				}
				var ya [4]float32
				acc.StoreArray(&ya)
				for k := 0; k < 4; k++ {
					y[r*batch+j+k] = ya[k]
				}
			}
			if jstart == batch {
				// every activation row went through the groups
				if err := nan.fix(r, y); err != nil {
					errs.set(r, err)
					return
				}
				continue
			}
			for b := 0; b < nb; b++ {
				w := row[b*68:][:68]
				ws[b] = math.Float32frombits(binary.LittleEndian.Uint32(w))
				w0 := archsimd.LoadInt16x16(int16View(w[4:36]))
				w1 := archsimd.LoadInt16x16(int16View(w[36:68]))
				for j := jstart; j < batch; j++ {
					q := acts[j].c16[b*32:][:32]
					lo := w0.DotProductPairs(archsimd.LoadInt16x16(q[:16]))
					hi := w1.DotProductPairs(archsimd.LoadInt16x16(q[16:]))
					sum := lo.GetLo().ExtendToInt64().
						Add(lo.GetHi().ExtendToInt64()).
						Add(hi.GetLo().ExtendToInt64()).
						Add(hi.GetHi().ExtendToInt64())
					sum.StoreArray(&parts)
					sums[j*nb+b] = parts[0] + parts[1] + parts[2] + parts[3]
				}
			}
			for j := jstart; j < batch; j++ {
				y[r*batch+j] = t.codes(sums[j*nb:(j+1)*nb], ws, xs[j*nb:(j+1)*nb])
			}
			if err := nan.fix(r, y); err != nil {
				errs.set(r, err)
				return
			}
		}
	}
	return job, nil
}

// s4ArchC16Row computes one c16 output value: the block sum in int64, then
// one F64 scale product rounded to F32 per block and added in F32.
func s4ArchC16Row(row []byte, q []int16, xs []float32, lanes bool) float32 {
	acc := s4Total{lanes: lanes}
	wcur, qcur := row, q
	for b := range xs {
		w := wcur
		d := math.Float32frombits(binary.LittleEndian.Uint32(w))
		qb := qcur[:32]
		lo := archsimd.LoadInt16x16(int16View(w[4:36])).DotProductPairs(archsimd.LoadInt16x16(qb[:16]))
		hi := archsimd.LoadInt16x16(int16View(w[36:68])).DotProductPairs(archsimd.LoadInt16x16(qb[16:]))
		s4 := lo.GetLo().ExtendToInt64().Add(lo.GetHi().ExtendToInt64()).
			Add(hi.GetLo().ExtendToInt64()).Add(hi.GetHi().ExtendToInt64())
		s2 := s4.GetLo().Add(s4.GetHi())
		sum := s2.GetElem(0) + s2.GetElem(1)
		acc.add(b, float32(float64(d)*float64(xs[b])*float64(sum)))
		wcur = wcur[68:]
		qcur = qcur[32:]
	}
	return acc.sum()
}

// The extra bit of element j is bit j of qh. A byte shuffle of the
// broadcast qh puts qh's byte j/8 in lane j (halves: elements 0..15 take
// bytes 0 and 1, elements 16..31 take bytes 2 and 3), the mask keeps bit
// j%8, and the minimum with 1 and a shift by 4 turn it into 0 or 16.
var q5IdxLo = [16]int8{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1}
var q5IdxHi = [16]int8{2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3}
var q5BitMask = [16]uint8{1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128}

// s4Q5BlockSum is one Q5_0 block's integer sum: 32 codes ((nibble | extra
// bit) − 16) times 32 activation codes, exact in int32. The extra bits are
// extracted with a wrapping multiply, which needs only AVX2.
var q5Pow16Lo = [8]int16{-32768, 1 << 14, 1 << 13, 1 << 12, 1 << 11, 1 << 10, 1 << 9, 1 << 8}
var q5Pow16Hi = [8]int16{1 << 7, 1 << 6, 1 << 5, 1 << 4, 1 << 3, 1 << 2, 1 << 1, 1}

func s4Q5BlockSum(w []byte, q []int8) int32 {
	qh := binary.LittleEndian.Uint32(w[2:])
	qhLo, qhHi := int32(uint16(qh)), int32(uint16(qh>>16))
	qv := archsimd.LoadInt8x16(int8View(w[6:22])).ExtendToInt16()
	nl := qv.And(archsimd.BroadcastInt16x16(0x0F))                  // low nibbles, elements 0..15
	nh := qv.And(archsimd.BroadcastInt16x16(0xFF)).ShiftAllRight(4) // high nibbles, elements 16..31
	ql := archsimd.LoadInt8x16(q[:16]).ExtendToInt16()
	qhvec := archsimd.LoadInt8x16(q[16:32]).ExtendToInt16()
	pow16Lo := archsimd.LoadInt16x8(q5Pow16Lo[:])
	pow16Hi := archsimd.LoadInt16x8(q5Pow16Hi[:])
	chunk := func(nib8 archsimd.Int16x8, q8 archsimd.Int16x8, half int32, pow16 archsimd.Int16x8) archsimd.Int32x4 {
		// qhHalf·2^(15−lane), wrapping in int16, puts the lane's extra bit in the
		// sign bit; an arithmetic shift gives 0 or −1, and the code is nib − 16·s −
		// 16.
		s := archsimd.BroadcastInt16x8(int16(half)).Mul(pow16).ShiftAllRight(15)
		code := nib8.Sub(s.ShiftAllLeft(4)).Sub(archsimd.BroadcastInt16x8(16))
		return code.DotProductPairs(q8)
	}
	t := chunk(nl.GetLo(), ql.GetLo(), qhLo, pow16Lo).
		Add(chunk(nl.GetHi(), ql.GetHi(), qhLo, pow16Hi)).
		Add(chunk(nh.GetLo(), qhvec.GetLo(), qhHi, pow16Lo)).
		Add(chunk(nh.GetHi(), qhvec.GetHi(), qhHi, pow16Hi)).
		ExtendToInt64()
	s2 := t.GetLo().Add(t.GetHi())
	return int32(s2.GetElem(0) + s2.GetElem(1))
}

// s4ArchQ5Row computes one Q5_0 output value with F32 scale and output. The
// weights are read from memory, and block sums are exact in int32, so the
// order of their additions is free. The unpack is inline to avoid a call per
// block.
func s4ArchQ5Row(row []byte, aq []int8, xs []float32, as []int32, lanes bool) float32 {
	acc := s4Total{lanes: lanes}
	wcur, qcur := row, aq
	// Eight blocks at a time: the scales decode as one vector, the block sums are
	// built in registers and the total keeps its order.
	nb := len(xs)
	body, expM, signM := archsimd.BroadcastInt32x8(0x7fff), archsimd.BroadcastInt32x8(0x7c00), archsimd.BroadcastInt32x8(0x8000)
	rebias := archsimd.BroadcastInt32x8(112 << 23)
	m0F8 := archsimd.BroadcastUint8x16(0x0F)
	one8 := archsimd.BroadcastUint8x16(1)
	ones16 := archsimd.BroadcastInt16x8(1)
	idxLo := archsimd.LoadInt8x16(q5IdxLo[:])
	idxHi := archsimd.LoadInt8x16(q5IdxHi[:])
	bitMask := archsimd.LoadUint8x16(q5BitMask[:])
	var accv archsimd.Float32x8
	var s0 float32
	xcur := xs
	g := nb / 8 * 8
	for b := 0; b < g; b += 8 {
		wg := wcur[:176]
		qg := qcur[:256]
		xg := xcur[:8]
		var hv archsimd.Int16x8
		h0 := binary.LittleEndian.Uint16(wg)
		h1 := binary.LittleEndian.Uint16(wg[22:])
		h2 := binary.LittleEndian.Uint16(wg[44:])
		h3 := binary.LittleEndian.Uint16(wg[66:])
		h4 := binary.LittleEndian.Uint16(wg[88:])
		h5 := binary.LittleEndian.Uint16(wg[110:])
		h6 := binary.LittleEndian.Uint16(wg[132:])
		h7 := binary.LittleEndian.Uint16(wg[154:])
		hv = hv.SetElem(0, int16(h0)).SetElem(1, int16(h1)).SetElem(2, int16(h2)).SetElem(3, int16(h3)).
			SetElem(4, int16(h4)).SetElem(5, int16(h5)).SetElem(6, int16(h6)).SetElem(7, int16(h7))
		u := hv.AsUint16x8().ExtendToUint32().AsInt32x8()
		e := u.And(expM)
		var dw archsimd.Float32x8
		if e.Equal(archsimd.BroadcastInt32x8(0)).Or(e.Equal(expM)).ToBits() != 0 {
			var dws [8]float32
			for k, h := range [8]uint16{h0, h1, h2, h3, h4, h5, h6, h7} {
				dws[k] = s4F16Decode(h)
			}
			dw = archsimd.LoadFloat32x8(dws[:])
		} else {
			dw = u.And(body).ShiftAllLeft(13).Add(rebias).
				Or(u.And(signM).ShiftAllLeft(16)).AsFloat32x8()
		}
		var bs [8]archsimd.Int32x4
		{
			qs := archsimd.LoadUint8x16(wg[6:22])
			lo := qs.And(m0F8)
			hi := qs.AsUint16x8().ShiftAllRight(4).AsUint8x16().And(m0F8)
			qhv := archsimd.BroadcastUint32x4(binary.LittleEndian.Uint32(wg[2:])).AsUint8x16()
			ulo := lo.Or(qhv.PermuteOrZero(idxLo).And(bitMask).Min(one8).AsUint16x8().ShiftAllLeft(4).AsUint8x16())
			uhi := hi.Or(qhv.PermuteOrZero(idxHi).And(bitMask).Min(one8).AsUint16x8().ShiftAllLeft(4).AsUint8x16())
			bs[0] = ulo.DotProductPairsSaturated(archsimd.LoadInt8x16(qg[0:16])).
				Add(uhi.DotProductPairsSaturated(archsimd.LoadInt8x16(qg[16:32]))).DotProductPairs(ones16)
		}
		{
			qs := archsimd.LoadUint8x16(wg[28:44])
			lo := qs.And(m0F8)
			hi := qs.AsUint16x8().ShiftAllRight(4).AsUint8x16().And(m0F8)
			qhv := archsimd.BroadcastUint32x4(binary.LittleEndian.Uint32(wg[24:])).AsUint8x16()
			ulo := lo.Or(qhv.PermuteOrZero(idxLo).And(bitMask).Min(one8).AsUint16x8().ShiftAllLeft(4).AsUint8x16())
			uhi := hi.Or(qhv.PermuteOrZero(idxHi).And(bitMask).Min(one8).AsUint16x8().ShiftAllLeft(4).AsUint8x16())
			bs[1] = ulo.DotProductPairsSaturated(archsimd.LoadInt8x16(qg[32:48])).
				Add(uhi.DotProductPairsSaturated(archsimd.LoadInt8x16(qg[48:64]))).DotProductPairs(ones16)
		}
		{
			qs := archsimd.LoadUint8x16(wg[50:66])
			lo := qs.And(m0F8)
			hi := qs.AsUint16x8().ShiftAllRight(4).AsUint8x16().And(m0F8)
			qhv := archsimd.BroadcastUint32x4(binary.LittleEndian.Uint32(wg[46:])).AsUint8x16()
			ulo := lo.Or(qhv.PermuteOrZero(idxLo).And(bitMask).Min(one8).AsUint16x8().ShiftAllLeft(4).AsUint8x16())
			uhi := hi.Or(qhv.PermuteOrZero(idxHi).And(bitMask).Min(one8).AsUint16x8().ShiftAllLeft(4).AsUint8x16())
			bs[2] = ulo.DotProductPairsSaturated(archsimd.LoadInt8x16(qg[64:80])).
				Add(uhi.DotProductPairsSaturated(archsimd.LoadInt8x16(qg[80:96]))).DotProductPairs(ones16)
		}
		{
			qs := archsimd.LoadUint8x16(wg[72:88])
			lo := qs.And(m0F8)
			hi := qs.AsUint16x8().ShiftAllRight(4).AsUint8x16().And(m0F8)
			qhv := archsimd.BroadcastUint32x4(binary.LittleEndian.Uint32(wg[68:])).AsUint8x16()
			ulo := lo.Or(qhv.PermuteOrZero(idxLo).And(bitMask).Min(one8).AsUint16x8().ShiftAllLeft(4).AsUint8x16())
			uhi := hi.Or(qhv.PermuteOrZero(idxHi).And(bitMask).Min(one8).AsUint16x8().ShiftAllLeft(4).AsUint8x16())
			bs[3] = ulo.DotProductPairsSaturated(archsimd.LoadInt8x16(qg[96:112])).
				Add(uhi.DotProductPairsSaturated(archsimd.LoadInt8x16(qg[112:128]))).DotProductPairs(ones16)
		}
		{
			qs := archsimd.LoadUint8x16(wg[94:110])
			lo := qs.And(m0F8)
			hi := qs.AsUint16x8().ShiftAllRight(4).AsUint8x16().And(m0F8)
			qhv := archsimd.BroadcastUint32x4(binary.LittleEndian.Uint32(wg[90:])).AsUint8x16()
			ulo := lo.Or(qhv.PermuteOrZero(idxLo).And(bitMask).Min(one8).AsUint16x8().ShiftAllLeft(4).AsUint8x16())
			uhi := hi.Or(qhv.PermuteOrZero(idxHi).And(bitMask).Min(one8).AsUint16x8().ShiftAllLeft(4).AsUint8x16())
			bs[4] = ulo.DotProductPairsSaturated(archsimd.LoadInt8x16(qg[128:144])).
				Add(uhi.DotProductPairsSaturated(archsimd.LoadInt8x16(qg[144:160]))).DotProductPairs(ones16)
		}
		{
			qs := archsimd.LoadUint8x16(wg[116:132])
			lo := qs.And(m0F8)
			hi := qs.AsUint16x8().ShiftAllRight(4).AsUint8x16().And(m0F8)
			qhv := archsimd.BroadcastUint32x4(binary.LittleEndian.Uint32(wg[112:])).AsUint8x16()
			ulo := lo.Or(qhv.PermuteOrZero(idxLo).And(bitMask).Min(one8).AsUint16x8().ShiftAllLeft(4).AsUint8x16())
			uhi := hi.Or(qhv.PermuteOrZero(idxHi).And(bitMask).Min(one8).AsUint16x8().ShiftAllLeft(4).AsUint8x16())
			bs[5] = ulo.DotProductPairsSaturated(archsimd.LoadInt8x16(qg[160:176])).
				Add(uhi.DotProductPairsSaturated(archsimd.LoadInt8x16(qg[176:192]))).DotProductPairs(ones16)
		}
		{
			qs := archsimd.LoadUint8x16(wg[138:154])
			lo := qs.And(m0F8)
			hi := qs.AsUint16x8().ShiftAllRight(4).AsUint8x16().And(m0F8)
			qhv := archsimd.BroadcastUint32x4(binary.LittleEndian.Uint32(wg[134:])).AsUint8x16()
			ulo := lo.Or(qhv.PermuteOrZero(idxLo).And(bitMask).Min(one8).AsUint16x8().ShiftAllLeft(4).AsUint8x16())
			uhi := hi.Or(qhv.PermuteOrZero(idxHi).And(bitMask).Min(one8).AsUint16x8().ShiftAllLeft(4).AsUint8x16())
			bs[6] = ulo.DotProductPairsSaturated(archsimd.LoadInt8x16(qg[192:208])).
				Add(uhi.DotProductPairsSaturated(archsimd.LoadInt8x16(qg[208:224]))).DotProductPairs(ones16)
		}
		{
			qs := archsimd.LoadUint8x16(wg[160:176])
			lo := qs.And(m0F8)
			hi := qs.AsUint16x8().ShiftAllRight(4).AsUint8x16().And(m0F8)
			qhv := archsimd.BroadcastUint32x4(binary.LittleEndian.Uint32(wg[156:])).AsUint8x16()
			ulo := lo.Or(qhv.PermuteOrZero(idxLo).And(bitMask).Min(one8).AsUint16x8().ShiftAllLeft(4).AsUint8x16())
			uhi := hi.Or(qhv.PermuteOrZero(idxHi).And(bitMask).Min(one8).AsUint16x8().ShiftAllLeft(4).AsUint8x16())
			bs[7] = ulo.DotProductPairsSaturated(archsimd.LoadInt8x16(qg[224:240])).
				Add(uhi.DotProductPairsSaturated(archsimd.LoadInt8x16(qg[240:256]))).DotProductPairs(ones16)
		}
		s0123 := bs[0].ConcatAddPairs(bs[1]).ConcatAddPairs(bs[2].ConcatAddPairs(bs[3]))
		s4567 := bs[4].ConcatAddPairs(bs[5]).ConcatAddPairs(bs[6].ConcatAddPairs(bs[7]))
		// the codes are unsigned (nibble | extra bit, 0..31); the −16 offset
		// comes off as 16 × the activation block's code sum
		sumv := archsimd.BroadcastInt32x8(0).SetLo(s0123).SetHi(s4567).
			Sub(archsimd.LoadInt32x8(as[b : b+8]).ShiftAllLeft(4))
		prod := sumv.ConvertToFloat32().
			Mul(dw.Mul(archsimd.LoadFloat32x8(xg)))
		xcur = xcur[8:]
		wcur = wcur[176:]
		qcur = qcur[256:]
		if lanes {
			accv = accv.Add(prod)
			continue
		}
		// Keep the running total in a register.
		var pa [8]float32
		prod.Store(pa[:])
		s0 += pa[0]
		s0 += pa[1]
		s0 += pa[2]
		s0 += pa[3]
		s0 += pa[4]
		s0 += pa[5]
		s0 += pa[6]
		s0 += pa[7]
	}
	if !lanes {
		acc.p[0] = s0
	}
	if lanes && g > 0 {
		a4lo, a4hi := accv.GetLo(), accv.GetHi()
		acc.p[0] = a4lo.GetElem(0)
		acc.p[1] = a4lo.GetElem(1)
		acc.p[2] = a4lo.GetElem(2)
		acc.p[3] = a4lo.GetElem(3)
		acc.p[4] = a4hi.GetElem(0)
		acc.p[5] = a4hi.GetElem(1)
		acc.p[6] = a4hi.GetElem(2)
		acc.p[7] = a4hi.GetElem(3)
	}
	for b := g; b < nb; b++ {
		// the block scale decodes inline
		h := binary.LittleEndian.Uint16(wcur)
		u := uint32(h)
		e := u >> 10 & 31
		var dw float32
		if e == 0 || e == 31 {
			dw = s4F16Decode(h)
		} else {
			dw = math.Float32frombits(u>>15<<31 | (e+112)<<23 | u&0x3FF<<13)
		}
		// the remaining blocks, on unsigned codes as above
		qg := qcur[:32]
		wg := wcur[:22]
		var bs0 archsimd.Int32x4
		{
			qs := archsimd.LoadUint8x16(wg[6:22])
			lo := qs.And(m0F8)
			hi := qs.AsUint16x8().ShiftAllRight(4).AsUint8x16().And(m0F8)
			qhv := archsimd.BroadcastUint32x4(binary.LittleEndian.Uint32(wg[2:])).AsUint8x16()
			ulo := lo.Or(qhv.PermuteOrZero(idxLo).And(bitMask).Min(one8).AsUint16x8().ShiftAllLeft(4).AsUint8x16())
			uhi := hi.Or(qhv.PermuteOrZero(idxHi).And(bitMask).Min(one8).AsUint16x8().ShiftAllLeft(4).AsUint8x16())
			bs0 = ulo.DotProductPairsSaturated(archsimd.LoadInt8x16(qg[0:16])).
				Add(uhi.DotProductPairsSaturated(archsimd.LoadInt8x16(qg[16:32]))).DotProductPairs(ones16)
		}
		t2 := bs0.ConcatAddPairs(bs0)
		sum := t2.GetElem(0) + t2.GetElem(1) - 16*as[b]
		acc.add(b, float32(float32(dw*xs[b])*float32(sum)))
		wcur = wcur[22:]
		qcur = qcur[32:]
	}
	return acc.sum()
}

func s4ServeArchQ5(s S4Source) *s4Path {
	p := s.policy
	if !s4FastRounding(p) || s.plan.read != "q5_0" || s4MemKind(s.src) != "q5_0" || s.plan.act != "c8" ||
		!s4IsInt(p.Products) || !s4IsInt(p.Accumulator) {
		return nil
	}
	// An i8 products type saturates per element and an i16 accumulator cannot
	// hold 32 products; those use the reference.
	if !s4ExactCodes(s.plan.wMult, s.plan.xMult, p) || s4KindOf(p.Products) == kI8 {
		return nil
	}
	return &s4Path{name: "archsimd-q5", fused: "read: Q5_0 codes unpacked in registers; multiply+accumulate in i32 lanes; scale+total",
		arith: s4ArithNote("products", s4KindOf(p.Products), "i32") + "; " + s4ArithNote("accumulator", s4KindOf(p.Accumulator), "i64") + "; scale f32: native; " + s4ArithNote("output", s4KindOf(p.Output), ""),
		prep:  s4ArchQ5GEMM}
}

func s4ArchQ5GEMM(p *Pool, s S4Source, x, y []float32, batch int, tag int) (*s4Job, error) {
	acts, err := s4ActRows(s, x, batch)
	if err != nil {
		return nil, err
	}
	n := s.Cols()
	aq := make([]int8, batch*n)
	xs := make([]float32, batch*(n/32))
	asum := make([]int32, batch*(n/32)) // each activation block's code sum (the Q5_0 −16 offset)
	for j, a := range acts {
		copy(aq[j*n:], a.c8)
		a.scalesF32(xs[j*(n/32) : (j+1)*(n/32)])
		for b := range n / 32 {
			t := int32(0)
			for _, c := range aq[j*n+b*32 : j*n+b*32+32] {
				t += int32(c)
			}
			asum[j*(n/32)+b] = t
		}
	}
	t := newS4Tail(s.policy, s.plan.wMult)
	fused := t.ks == kF32 && t.ko == kF32
	v := s.src.(QuantView)
	span := v.rowSpan()
	nb := n / 32
	nan := newS4NaNRows(s, x, batch)
	var errs s4Errs
	job := &s4Job{errs: &errs}
	if batch > 1 && fused {
		// Batched: each group of eight blocks unpacks once and the activations widen
		// once per call, leaving only the dot products and the F32 term per
		// activation row.
		fast4 := !t.lanes // four-row groups serve element order
		aqw := make([]int16, batch*n)
		for j := 0; j < batch; j++ {
			src, dst := aq[j*n:(j+1)*n], aqw[j*n:(j+1)*n]
			i := 0
			for ; i+32 <= n; i += 32 {
				wv := archsimd.LoadInt8x32(src[i : i+32])
				wv.GetLo().ExtendToInt16().Store(dst[i : i+16])
				wv.GetHi().ExtendToInt16().Store(dst[i+16 : i+32])
			}
			for ; i < n; i++ {
				dst[i] = int16(src[i])
			}
		}
		body, expM, signM := archsimd.BroadcastInt32x8(0x7fff), archsimd.BroadcastInt32x8(0x7c00), archsimd.BroadcastInt32x8(0x8000)
		rebias := archsimd.BroadcastInt32x8(112 << 23)
		c0F := archsimd.BroadcastInt16x16(0x0F)
		cFF := archsimd.BroadcastInt16x16(0xFF)
		c16 := archsimd.BroadcastInt16x8(16)
		pow16Lo := archsimd.LoadInt16x8(q5Pow16Lo[:])
		pow16Hi := archsimd.LoadInt16x8(q5Pow16Hi[:])
		zero16 := archsimd.BroadcastInt16x16(0)
		job.rows = func(start, end int) {
			accs := make([]float64, batch*8)
			acc32 := make([]float32, batch) // the 4-row groups' F32 running sums
			var codes [256]int16
			for r := start; r < end; r++ {
				row := v.bytes[r*span : (r+1)*span]
				for i := range accs {
					accs[i] = 0
				}
				clear(acc32)
				wcur := row
				g := nb / 8 * 8
				for b := 0; b < g; b += 8 {
					wg := wcur[:176]
					// the strided scale gather then one decode vector
					// (the row kernel's)
					h0 := binary.LittleEndian.Uint16(wg)
					h1 := binary.LittleEndian.Uint16(wg[22:])
					h2 := binary.LittleEndian.Uint16(wg[44:])
					h3 := binary.LittleEndian.Uint16(wg[66:])
					h4 := binary.LittleEndian.Uint16(wg[88:])
					h5 := binary.LittleEndian.Uint16(wg[110:])
					h6 := binary.LittleEndian.Uint16(wg[132:])
					h7 := binary.LittleEndian.Uint16(wg[154:])
					var hv archsimd.Int16x8
					hv = hv.SetElem(0, int16(h0)).SetElem(1, int16(h1)).SetElem(2, int16(h2)).SetElem(3, int16(h3)).
						SetElem(4, int16(h4)).SetElem(5, int16(h5)).SetElem(6, int16(h6)).SetElem(7, int16(h7))
					u := hv.AsUint16x8().ExtendToUint32().AsInt32x8()
					e := u.And(expM)
					var dw archsimd.Float32x8
					if e.Equal(archsimd.BroadcastInt32x8(0)).Or(e.Equal(expM)).ToBits() != 0 {
						var dws [8]float32
						for k, h := range [8]uint16{h0, h1, h2, h3, h4, h5, h6, h7} {
							dws[k] = s4F16Decode(h)
						}
						dw = archsimd.LoadFloat32x8(dws[:])
					} else {
						dw = u.And(body).ShiftAllLeft(13).Add(rebias).
							Or(u.And(signM).ShiftAllLeft(16)).AsFloat32x8()
					}
					// the eight blocks' codes unpack once
					for blk := 0; blk < 8; blk++ {
						wo, qo := blk*22, blk*32
						qh := binary.LittleEndian.Uint32(wg[wo+2:])
						qhLo, qhHi := int16(uint16(qh)), int16(uint16(qh>>16))
						qv := archsimd.LoadInt8x16(int8View(wg[wo+6 : wo+22])).ExtendToInt16()
						nl := qv.And(c0F)
						nh := qv.And(cFF).ShiftAllRight(4)
						sbALo := archsimd.BroadcastInt16x8(qhLo).Mul(pow16Lo).ShiftAllRight(15)
						sbAHi := archsimd.BroadcastInt16x8(qhLo).Mul(pow16Hi).ShiftAllRight(15)
						sbBLo := archsimd.BroadcastInt16x8(qhHi).Mul(pow16Lo).ShiftAllRight(15)
						sbBHi := archsimd.BroadcastInt16x8(qhHi).Mul(pow16Hi).ShiftAllRight(15)
						zero16.SetLo(nl.GetLo().Sub(sbALo.ShiftAllLeft(4)).Sub(c16)).SetHi(nl.GetHi().Sub(sbAHi.ShiftAllLeft(4)).Sub(c16)).
							Store(codes[qo : qo+16])
						zero16.SetLo(nh.GetLo().Sub(sbBLo.ShiftAllLeft(4)).Sub(c16)).SetHi(nh.GetHi().Sub(sbBHi.ShiftAllLeft(4)).Sub(c16)).
							Store(codes[qo+16 : qo+32])
					}
					j := 0
					if fast4 {
						// Four activation rows: their block sums come from shared codes and one
						// reduction tree, and the F32 term and running sum are 4-lane operations in
						// block order, so the bits are the row loop's.
						var dws [8]float32
						dw.Store(dws[:])
						for ; j+4 <= batch; j += 4 {
							sums := s4BlockSums4(codes[:], aqw[j*n+b*32:], aqw[(j+1)*n+b*32:], aqw[(j+2)*n+b*32:], aqw[(j+3)*n+b*32:])
							acc := archsimd.LoadFloat32x4(acc32[j : j+4])
							for i := 0; i < 8; i++ {
								xa := [4]float32{xs[j*nb+b+i], xs[(j+1)*nb+b+i], xs[(j+2)*nb+b+i], xs[(j+3)*nb+b+i]}
								sc := archsimd.BroadcastFloat32x4(dws[i]).Mul(archsimd.LoadFloat32x4Array(&xa))
								acc = acc.Add(sums[i].ConvertToFloat32().Mul(sc))
							}
							acc.Store(acc32[j : j+4])
						}
					}
					for ; j < batch; j++ {
						q := aqw[j*n+b*32:][:256]
						xv := archsimd.LoadFloat32x8(xs[j*nb+b:][:8])
						var s4lo, s4hi archsimd.Int32x4
						for blk := 0; blk < 8; blk++ {
							dv := archsimd.LoadInt16x16(codes[blk*32 : blk*32+16]).
								DotProductPairs(archsimd.LoadInt16x16(q[blk*32 : blk*32+16])).
								Add(archsimd.LoadInt16x16(codes[blk*32+16 : blk*32+32]).
									DotProductPairs(archsimd.LoadInt16x16(q[blk*32+16 : blk*32+32])))
							w64 := dv.GetLo().ExtendToInt64().Add(dv.GetHi().ExtendToInt64())
							s2 := w64.GetLo().Add(w64.GetHi())
							if blk < 4 {
								s4lo = s4lo.SetElem(uint8(blk), int32(s2.GetElem(0)+s2.GetElem(1)))
							} else {
								s4hi = s4hi.SetElem(uint8(blk-4), int32(s2.GetElem(0)+s2.GetElem(1)))
							}
						}
						sumv := archsimd.BroadcastInt32x8(0).SetLo(s4lo).SetHi(s4hi)
						prod := sumv.ConvertToFloat32().Mul(dw.Mul(xv))
						p4lo, p4hi := prod.GetLo(), prod.GetHi()
						for i := 0; i < 8; i++ {
							var pv float32
							if i < 4 {
								pv = p4lo.GetElem(uint8(i))
							} else {
								pv = p4hi.GetElem(uint8(i - 4))
							}
							// block i adds into slot i (lanes order) or the running sum (element)
							slot := j*8 + i
							if !t.lanes {
								slot = j * 8
							}
							accs[slot] = float64(float32(accs[slot]) + pv)
						}
					}
					wcur = wcur[176:]
				}
				if fast4 {
					// the remaining blocks continue each row's running sum
					for j := 0; j < batch&^3; j++ {
						accs[j*8] = float64(acc32[j])
					}
				}
				for b := g; b < nb; b++ {
					// the remaining blocks
					h := binary.LittleEndian.Uint16(wcur)
					u32 := uint32(h)
					e32 := u32 >> 10 & 31
					var dw float32
					if e32 == 0 || e32 == 31 {
						dw = s4F16Decode(h)
					} else {
						dw = math.Float32frombits(u32>>15<<31 | (e32+112)<<23 | u32&0x3FF<<13)
					}
					qh := binary.LittleEndian.Uint32(wcur[2:])
					qhLo, qhHi := int16(uint16(qh)), int16(uint16(qh>>16))
					qv := archsimd.LoadInt8x16(int8View(wcur[6:22])).ExtendToInt16()
					nl := qv.And(c0F)
					nh := qv.And(cFF).ShiftAllRight(4)
					for j := 0; j < batch; j++ {
						qj := aq[j*n+b*32:][:32]
						ql := archsimd.LoadInt8x16(qj[:16]).ExtendToInt16()
						qv2 := archsimd.LoadInt8x16(qj[16:32]).ExtendToInt16()
						sbALo := archsimd.BroadcastInt16x8(qhLo).Mul(pow16Lo).ShiftAllRight(15)
						sbAHi := archsimd.BroadcastInt16x8(qhLo).Mul(pow16Hi).ShiftAllRight(15)
						sbBLo := archsimd.BroadcastInt16x8(qhHi).Mul(pow16Lo).ShiftAllRight(15)
						sbBHi := archsimd.BroadcastInt16x8(qhHi).Mul(pow16Hi).ShiftAllRight(15)
						dv := zero16.SetLo(nl.GetLo().Sub(sbALo.ShiftAllLeft(4)).Sub(c16)).SetHi(nl.GetHi().Sub(sbAHi.ShiftAllLeft(4)).Sub(c16)).
							DotProductPairs(ql).
							Add(zero16.SetLo(nh.GetLo().Sub(sbBLo.ShiftAllLeft(4)).Sub(c16)).SetHi(nh.GetHi().Sub(sbBHi.ShiftAllLeft(4)).Sub(c16)).
								DotProductPairs(qv2))
						w64 := dv.GetLo().ExtendToInt64().Add(dv.GetHi().ExtendToInt64())
						s2 := w64.GetLo().Add(w64.GetHi())
						sum := int32(s2.GetElem(0) + s2.GetElem(1))
						term := float32(float32(dw*xs[j*nb+b]) * float32(sum))
						if t.lanes {
							accs[j*8+b%8] = float64(float32(accs[j*8+b%8]) + term)
						} else {
							accs[j*8] = float64(float32(accs[j*8]) + term)
						}
					}
					wcur = wcur[22:]
				}
				for j := 0; j < batch; j++ {
					a := accs[j*8 : j*8+8]
					if t.lanes {
						l := (float32(a[0]) + float32(a[1])) + (float32(a[2]) + float32(a[3]))
						h := (float32(a[4]) + float32(a[5])) + (float32(a[6]) + float32(a[7]))
						y[r*batch+j] = float32(float64(l + h))
					} else {
						y[r*batch+j] = float32(a[0])
					}
				}
				if err := nan.fix(r, y); err != nil {
					errs.set(r, err)
					return
				}
			}
		}
		return job, nil
	}
	// decode (batch 1), default order and F32 output: four rows per call
	group4 := batch == 1 && fused && !t.lanes
	job.rows = func(start, end int) {
		sums := make([]int64, nb)
		ws := make([]float32, nb)
		r := start
		if group4 {
			for ; r+4 <= end; r += 4 {
				y[r], y[r+1], y[r+2], y[r+3] = s4Q5Row4(v.bytes[r*span:(r+1)*span], v.bytes[(r+1)*span:(r+2)*span],
					v.bytes[(r+2)*span:(r+3)*span], v.bytes[(r+3)*span:(r+4)*span], aq, xs, asum)
				for k := r; k < r+4; k++ {
					if err := nan.fix(k, y); err != nil {
						errs.set(k, err)
						return
					}
				}
			}
		}
		for ; r < end; r++ {
			row := v.bytes[r*span : (r+1)*span]
			for j := 0; j < batch; j++ {
				if fused {
					y[r*batch+j] = s4ArchQ5Row(row, aq[j*n:], xs[j*nb:(j+1)*nb], asum[j*nb:(j+1)*nb], t.lanes)
					continue
				}
				// Other output types: hand the block sums to the shared tail.
				for b := 0; b < nb; b++ {
					w := row[b*22:][:22]
					h := binary.LittleEndian.Uint16(w)
					u := uint32(h)
					e := u >> 10 & 31
					if e == 0 || e == 31 {
						ws[b] = s4F16Decode(h)
					} else {
						ws[b] = math.Float32frombits(u>>15<<31 | (e+112)<<23 | u&0x3FF<<13)
					}
					sums[b] = int64(s4Q5BlockSum(w, aq[j*n:][b*32:][:32]))
				}
				y[r*batch+j] = t.codes(sums, ws, xs[j*nb:(j+1)*nb])
			}
			if err := nan.fix(r, y); err != nil {
				errs.set(r, err)
				return
			}
		}
	}
	return job, nil
}

// s4ServeArchQ4_1 serves native Q4_1 weights with c8 activations. Each block
// of 32 has a float minimum that adds per block. Only F32 output is served,
// since the offset term exists only in the fused tail.
func s4ServeArchQ4_1(s S4Source) *s4Path {
	p := s.policy
	if !s4FastRounding(p) || s.plan.read != "q4_1" || s4MemKind(s.src) != "q4_1" || s.plan.act != "c8" ||
		!s4IsInt(p.Products) || !s4IsInt(p.Accumulator) {
		return nil
	}
	// An i8 products type saturates per element; it uses the reference.
	if !s4ExactCodes(s.plan.wMult, s.plan.xMult, p) || s4KindOf(p.Products) == kI8 {
		return nil
	}
	if t := newS4Tail(p, s.plan.wMult); t.ko != kF32 {
		return nil
	}
	return &s4Path{name: "archsimd-q4_1", fused: "read: Q4_1 codes unpacked in registers; multiply+accumulate in i32 lanes; per-block scale+offset step in F32 lanes; total",
		arith: s4ArithNote("products", s4KindOf(p.Products), "i32") + "; " + s4ArithNote("accumulator", s4KindOf(p.Accumulator), "i32") + "; scale f32: native; " + s4ArithNote("output", s4KindOf(p.Output), ""),
		prep:  s4ArchQ4_1GEMM}
}

// s4ArchQ4_1GEMM is the batched product: the activations, and the sum of each
// block's activation codes, are built once per call.
func s4ArchQ4_1GEMM(p *Pool, s S4Source, x, y []float32, batch int, tag int) (*s4Job, error) {
	acts, err := s4ActRows(s, x, batch)
	if err != nil {
		return nil, err
	}
	n := s.Cols()
	nb := n / 32
	aq := make([]int8, batch*n)
	xs := make([]float32, batch*nb)
	asums := make([]int32, batch*nb)
	ones := archsimd.BroadcastInt16x16(1)
	for j, a := range acts {
		copy(aq[j*n:], a.c8)
		a.scalesF32(xs[j*nb : (j+1)*nb])
		for b := 0; b < nb; b++ {
			qv := archsimd.LoadInt8x16(aq[j*n+b*32:][:16]).ExtendToInt16()
			qv2 := archsimd.LoadInt8x16(aq[j*n+b*32+16:][:16]).ExtendToInt16()
			s := qv.DotProductPairs(ones).Add(qv2.DotProductPairs(ones))
			w := s.GetLo().ExtendToInt64().Add(s.GetHi().ExtendToInt64())
			s2 := w.GetLo().Add(w.GetHi())
			asums[j*nb+b] = int32(s2.GetElem(0) + s2.GetElem(1))
		}
	}
	t := newS4Tail(s.policy, s.plan.wMult)
	v := s.src.(QuantView)
	span := v.rowSpan()
	nan := newS4NaNRows(s, x, batch)
	var errs s4Errs
	job := &s4Job{errs: &errs}
	if batch > 1 {
		// Batched: each group of eight blocks unpacks once and the activations widen
		// once per call.
		fast4 := !t.lanes // four-row groups serve element order
		aqw := make([]int16, batch*n)
		for j := 0; j < batch; j++ {
			src, dst := aq[j*n:(j+1)*n], aqw[j*n:(j+1)*n]
			i := 0
			for ; i+32 <= n; i += 32 {
				wv := archsimd.LoadInt8x32(src[i : i+32])
				wv.GetLo().ExtendToInt16().Store(dst[i : i+16])
				wv.GetHi().ExtendToInt16().Store(dst[i+16 : i+32])
			}
			for ; i < n; i++ {
				dst[i] = int16(src[i])
			}
		}
		body, expM, signM := archsimd.BroadcastInt32x8(0x7fff), archsimd.BroadcastInt32x8(0x7c00), archsimd.BroadcastInt32x8(0x8000)
		rebias := archsimd.BroadcastInt32x8(112 << 23)
		c0F := archsimd.BroadcastInt16x16(0x0F)
		cFF := archsimd.BroadcastInt16x16(0xFF)
		job.rows = func(start, end int) {
			accs := make([]float64, batch*8)
			acc32 := make([]float32, batch) // the 4-row groups' F32 running sums
			var codes [256]int16
			for r := start; r < end; r++ {
				row := v.bytes[r*span : (r+1)*span]
				for i := range accs {
					accs[i] = 0
				}
				clear(acc32)
				wcur := row
				g := nb / 8 * 8
				for b := 0; b < g; b += 8 {
					wg := wcur[:160]
					h0 := binary.LittleEndian.Uint16(wg)
					h1 := binary.LittleEndian.Uint16(wg[20:])
					h2 := binary.LittleEndian.Uint16(wg[40:])
					h3 := binary.LittleEndian.Uint16(wg[60:])
					h4 := binary.LittleEndian.Uint16(wg[80:])
					h5 := binary.LittleEndian.Uint16(wg[100:])
					h6 := binary.LittleEndian.Uint16(wg[120:])
					h7 := binary.LittleEndian.Uint16(wg[140:])
					m0 := binary.LittleEndian.Uint16(wg[2:])
					m1 := binary.LittleEndian.Uint16(wg[22:])
					m2 := binary.LittleEndian.Uint16(wg[42:])
					m3 := binary.LittleEndian.Uint16(wg[62:])
					m4 := binary.LittleEndian.Uint16(wg[82:])
					m5 := binary.LittleEndian.Uint16(wg[102:])
					m6 := binary.LittleEndian.Uint16(wg[122:])
					m7 := binary.LittleEndian.Uint16(wg[142:])
					var hv, mv archsimd.Int16x8
					hv = hv.SetElem(0, int16(h0)).SetElem(1, int16(h1)).SetElem(2, int16(h2)).SetElem(3, int16(h3)).
						SetElem(4, int16(h4)).SetElem(5, int16(h5)).SetElem(6, int16(h6)).SetElem(7, int16(h7))
					mv = mv.SetElem(0, int16(m0)).SetElem(1, int16(m1)).SetElem(2, int16(m2)).SetElem(3, int16(m3)).
						SetElem(4, int16(m4)).SetElem(5, int16(m5)).SetElem(6, int16(m6)).SetElem(7, int16(m7))
					u := hv.AsUint16x8().ExtendToUint32().AsInt32x8()
					e := u.And(expM)
					var dv archsimd.Float32x8
					if e.Equal(archsimd.BroadcastInt32x8(0)).Or(e.Equal(expM)).ToBits() != 0 {
						var dws [8]float32
						for k, h := range [8]uint16{h0, h1, h2, h3, h4, h5, h6, h7} {
							dws[k] = s4F16Decode(h)
						}
						dv = archsimd.LoadFloat32x8(dws[:])
					} else {
						dv = u.And(body).ShiftAllLeft(13).Add(rebias).
							Or(u.And(signM).ShiftAllLeft(16)).AsFloat32x8()
					}
					mu := mv.AsUint16x8().ExtendToUint32().AsInt32x8()
					me := mu.And(expM)
					var mvf archsimd.Float32x8
					if me.Equal(archsimd.BroadcastInt32x8(0)).Or(me.Equal(expM)).ToBits() != 0 {
						var mws [8]float32
						for k, h := range [8]uint16{m0, m1, m2, m3, m4, m5, m6, m7} {
							mws[k] = s4F16Decode(h)
						}
						mvf = archsimd.LoadFloat32x8(mws[:])
					} else {
						mvf = mu.And(body).ShiftAllLeft(13).Add(rebias).
							Or(mu.And(signM).ShiftAllLeft(16)).AsFloat32x8()
					}
					// the eight blocks' nibble codes unpack once
					for blk := 0; blk < 8; blk++ {
						qv := archsimd.LoadInt8x16(int8View(wg[4+blk*20 : 20+blk*20])).ExtendToInt16()
						qv.And(c0F).Store(codes[blk*32 : blk*32+16])
						qv.And(cFF).ShiftAllRight(4).Store(codes[blk*32+16 : blk*32+32])
					}
					j := 0
					if fast4 {
						// Four activation rows per block, with the term float32(sum)·(dw·xs) +
						// float32(asum)·(mw·xs) and the running sum as 4-lane operations in block
						// order. |sum| ≤ 60,960.
						var dws, mws [8]float32
						dv.Store(dws[:])
						mvf.Store(mws[:])
						for ; j+4 <= batch; j += 4 {
							sums := s4BlockSums4(codes[:], aqw[j*n+b*32:], aqw[(j+1)*n+b*32:], aqw[(j+2)*n+b*32:], aqw[(j+3)*n+b*32:])
							acc := archsimd.LoadFloat32x4(acc32[j : j+4])
							for i := 0; i < 8; i++ {
								xa := [4]float32{xs[j*nb+b+i], xs[(j+1)*nb+b+i], xs[(j+2)*nb+b+i], xs[(j+3)*nb+b+i]}
								as := [4]int32{asums[j*nb+b+i], asums[(j+1)*nb+b+i], asums[(j+2)*nb+b+i], asums[(j+3)*nb+b+i]}
								xv := archsimd.LoadFloat32x4Array(&xa)
								main := sums[i].ConvertToFloat32().Mul(archsimd.BroadcastFloat32x4(dws[i]).Mul(xv))
								off := archsimd.LoadInt32x4(as[:]).ConvertToFloat32().Mul(archsimd.BroadcastFloat32x4(mws[i]).Mul(xv))
								acc = acc.Add(main.Add(off))
							}
							acc.Store(acc32[j : j+4])
						}
					}
					for ; j < batch; j++ {
						q := aqw[j*n+b*32:][:256]
						xv := archsimd.LoadFloat32x8(xs[j*nb+b:][:8])
						asv := archsimd.LoadInt32x8(asums[j*nb+b:][:8])
						var s4lo, s4hi archsimd.Int32x4
						for blk := 0; blk < 8; blk++ {
							dt := archsimd.LoadInt16x16(codes[blk*32 : blk*32+16]).DotProductPairs(archsimd.LoadInt16x16(q[blk*32 : blk*32+16])).
								Add(archsimd.LoadInt16x16(codes[blk*32+16 : blk*32+32]).DotProductPairs(archsimd.LoadInt16x16(q[blk*32+16 : blk*32+32])))
							w64 := dt.GetLo().ExtendToInt64().Add(dt.GetHi().ExtendToInt64())
							s2 := w64.GetLo().Add(w64.GetHi())
							if blk < 4 {
								s4lo = s4lo.SetElem(uint8(blk), int32(s2.GetElem(0)+s2.GetElem(1)))
							} else {
								s4hi = s4hi.SetElem(uint8(blk-4), int32(s2.GetElem(0)+s2.GetElem(1)))
							}
						}
						sumv := archsimd.BroadcastInt32x8(0).SetLo(s4lo).SetHi(s4hi)
						prod := sumv.ConvertToFloat32().Mul(dv.Mul(xv))
						part := asv.ConvertToFloat32().Mul(mvf.Mul(xv))
						prod = prod.Add(part)
						p4lo, p4hi := prod.GetLo(), prod.GetHi()
						for i := 0; i < 8; i++ {
							var pv float32
							if i < 4 {
								pv = p4lo.GetElem(uint8(i))
							} else {
								pv = p4hi.GetElem(uint8(i - 4))
							}
							slot := j*8 + i
							if !t.lanes {
								slot = j * 8
							}
							accs[slot] = float64(float32(accs[slot]) + pv)
						}
					}
					wcur = wcur[160:]
				}
				if fast4 {
					// the remaining blocks continue each row's running sum
					for j := 0; j < batch&^3; j++ {
						accs[j*8] = float64(acc32[j])
					}
				}
				for b := g; b < nb; b++ {
					h := binary.LittleEndian.Uint16(wcur)
					u := uint32(h)
					e := u >> 10 & 31
					var dw float32
					if e == 0 || e == 31 {
						dw = s4F16Decode(h)
					} else {
						dw = math.Float32frombits(u>>15<<31 | (e+112)<<23 | u&0x3FF<<13)
					}
					hm := binary.LittleEndian.Uint16(wcur[2:])
					um := uint32(hm)
					em := um >> 10 & 31
					var mw float32
					if em == 0 || em == 31 {
						mw = s4F16Decode(hm)
					} else {
						mw = math.Float32frombits(um>>15<<31 | (em+112)<<23 | um&0x3FF<<13)
					}
					qv := archsimd.LoadInt8x16(int8View(wcur[4:20])).ExtendToInt16()
					for j := 0; j < batch; j++ {
						qj := aqw[j*n+b*32:][:32]
						ql := archsimd.LoadInt16x16(qj[:16])
						qv2 := archsimd.LoadInt16x16(qj[16:32])
						dt := qv.And(c0F).DotProductPairs(ql).Add(qv.And(cFF).ShiftAllRight(4).DotProductPairs(qv2))
						w64 := dt.GetLo().ExtendToInt64().Add(dt.GetHi().ExtendToInt64())
						s2 := w64.GetLo().Add(w64.GetHi())
						sum := int32(s2.GetElem(0) + s2.GetElem(1))
						term := float32(float32(dw*xs[j*nb+b])*float32(sum)) + float32(float32(mw*xs[j*nb+b])*float32(asums[j*nb+b]))
						if t.lanes {
							accs[j*8+b%8] = float64(float32(accs[j*8+b%8]) + term)
						} else {
							accs[j*8] = float64(float32(accs[j*8]) + term)
						}
					}
					wcur = wcur[20:]
				}
				for j := 0; j < batch; j++ {
					a := accs[j*8 : j*8+8]
					if t.lanes {
						l := (float32(a[0]) + float32(a[1])) + (float32(a[2]) + float32(a[3]))
						h := (float32(a[4]) + float32(a[5])) + (float32(a[6]) + float32(a[7]))
						y[r*batch+j] = float32(float64(l + h))
					} else {
						y[r*batch+j] = float32(a[0])
					}
				}
				if err := nan.fix(r, y); err != nil {
					errs.set(r, err)
					return
				}
			}
		}
		return job, nil
	}
	job.rows = func(start, end int) {
		for r := start; r < end; r++ {
			row := v.bytes[r*span : (r+1)*span]
			for j := 0; j < batch; j++ {
				y[r*batch+j] = s4ArchQ4_1Row(row, aq[j*n:], xs[j*nb:(j+1)*nb], asums[j*nb:(j+1)*nb], t.lanes)
			}
			if err := nan.fix(r, y); err != nil {
				errs.set(r, err)
				return
			}
		}
	}
	return job, nil
}

// s4ArchQ4_1Row computes one Q4_1 output value: unsigned nibble codes (low
// nibbles are elements 0..15), exact block sums, and each block's term
// f32(d·xs)·f32(sum) + f32(m·xs)·f32(asum) in F32, totalled per order.
func s4ArchQ4_1Row(row []byte, aq []int8, xs []float32, asums []int32, lanes bool) float32 {
	acc := s4Total{lanes: lanes}
	wcur, qcur, acur := row, aq, asums
	nb := len(xs)
	body, expM, signM := archsimd.BroadcastInt32x8(0x7fff), archsimd.BroadcastInt32x8(0x7c00), archsimd.BroadcastInt32x8(0x8000)
	rebias := archsimd.BroadcastInt32x8(112 << 23)
	c0F := archsimd.BroadcastInt16x16(0x0F)
	cFF := archsimd.BroadcastInt16x16(0xFF)
	var accv archsimd.Float32x8
	xcur := xs
	g := nb / 8 * 8
	for b := 0; b < g; b += 8 {
		wg := wcur[:160]
		qg := qcur[:256]
		xg := xcur[:8]
		ag := acur[:8]
		// Gather the scales and minimums (20 bytes apart) as one vector each.
		h0 := binary.LittleEndian.Uint16(wg)
		h1 := binary.LittleEndian.Uint16(wg[20:])
		h2 := binary.LittleEndian.Uint16(wg[40:])
		h3 := binary.LittleEndian.Uint16(wg[60:])
		h4 := binary.LittleEndian.Uint16(wg[80:])
		h5 := binary.LittleEndian.Uint16(wg[100:])
		h6 := binary.LittleEndian.Uint16(wg[120:])
		h7 := binary.LittleEndian.Uint16(wg[140:])
		m0 := binary.LittleEndian.Uint16(wg[2:])
		m1 := binary.LittleEndian.Uint16(wg[22:])
		m2 := binary.LittleEndian.Uint16(wg[42:])
		m3 := binary.LittleEndian.Uint16(wg[62:])
		m4 := binary.LittleEndian.Uint16(wg[82:])
		m5 := binary.LittleEndian.Uint16(wg[102:])
		m6 := binary.LittleEndian.Uint16(wg[122:])
		m7 := binary.LittleEndian.Uint16(wg[142:])
		var hv, mv archsimd.Int16x8
		hv = hv.SetElem(0, int16(h0)).SetElem(1, int16(h1)).SetElem(2, int16(h2)).SetElem(3, int16(h3)).
			SetElem(4, int16(h4)).SetElem(5, int16(h5)).SetElem(6, int16(h6)).SetElem(7, int16(h7))
		mv = mv.SetElem(0, int16(m0)).SetElem(1, int16(m1)).SetElem(2, int16(m2)).SetElem(3, int16(m3)).
			SetElem(4, int16(m4)).SetElem(5, int16(m5)).SetElem(6, int16(m6)).SetElem(7, int16(m7))
		u := hv.AsUint16x8().ExtendToUint32().AsInt32x8()
		e := u.And(expM)
		var dv archsimd.Float32x8
		if e.Equal(archsimd.BroadcastInt32x8(0)).Or(e.Equal(expM)).ToBits() != 0 {
			var dws [8]float32
			for k, h := range [8]uint16{h0, h1, h2, h3, h4, h5, h6, h7} {
				dws[k] = s4F16Decode(h)
			}
			dv = archsimd.LoadFloat32x8(dws[:])
		} else {
			dv = u.And(body).ShiftAllLeft(13).Add(rebias).
				Or(u.And(signM).ShiftAllLeft(16)).AsFloat32x8()
		}
		mu := mv.AsUint16x8().ExtendToUint32().AsInt32x8()
		me := mu.And(expM)
		var mvf archsimd.Float32x8
		if me.Equal(archsimd.BroadcastInt32x8(0)).Or(me.Equal(expM)).ToBits() != 0 {
			var mws [8]float32
			for k, h := range [8]uint16{m0, m1, m2, m3, m4, m5, m6, m7} {
				mws[k] = s4F16Decode(h)
			}
			mvf = archsimd.LoadFloat32x8(mws[:])
		} else {
			mvf = mu.And(body).ShiftAllLeft(13).Add(rebias).
				Or(mu.And(signM).ShiftAllLeft(16)).AsFloat32x8()
		}
		// The eight block sums, built in registers.
		var s4lo, s4hi archsimd.Int32x4
		{
			qv := archsimd.LoadInt8x16(int8View(wg[4:20])).ExtendToInt16()
			ql := archsimd.LoadInt8x16(qg[0:16]).ExtendToInt16()
			qv2 := archsimd.LoadInt8x16(qg[16:32]).ExtendToInt16()
			dA := qv.And(c0F).DotProductPairs(ql)
			dB := qv.And(cFF).ShiftAllRight(4).DotProductPairs(qv2)
			w0 := dA.GetLo().ExtendToInt64().Add(dA.GetHi().ExtendToInt64())
			w1 := dB.GetLo().ExtendToInt64().Add(dB.GetHi().ExtendToInt64())
			s2a, s2b := w0.GetLo().Add(w0.GetHi()), w1.GetLo().Add(w1.GetHi())
			s4lo = s4lo.SetElem(0, int32(s2a.GetElem(0)+s2a.GetElem(1)+s2b.GetElem(0)+s2b.GetElem(1)))
		}
		{
			qv := archsimd.LoadInt8x16(int8View(wg[24:40])).ExtendToInt16()
			ql := archsimd.LoadInt8x16(qg[32:48]).ExtendToInt16()
			qv2 := archsimd.LoadInt8x16(qg[48:64]).ExtendToInt16()
			dA := qv.And(c0F).DotProductPairs(ql)
			dB := qv.And(cFF).ShiftAllRight(4).DotProductPairs(qv2)
			w0 := dA.GetLo().ExtendToInt64().Add(dA.GetHi().ExtendToInt64())
			w1 := dB.GetLo().ExtendToInt64().Add(dB.GetHi().ExtendToInt64())
			s2a, s2b := w0.GetLo().Add(w0.GetHi()), w1.GetLo().Add(w1.GetHi())
			s4lo = s4lo.SetElem(1, int32(s2a.GetElem(0)+s2a.GetElem(1)+s2b.GetElem(0)+s2b.GetElem(1)))
		}
		{
			qv := archsimd.LoadInt8x16(int8View(wg[44:60])).ExtendToInt16()
			ql := archsimd.LoadInt8x16(qg[64:80]).ExtendToInt16()
			qv2 := archsimd.LoadInt8x16(qg[80:96]).ExtendToInt16()
			dA := qv.And(c0F).DotProductPairs(ql)
			dB := qv.And(cFF).ShiftAllRight(4).DotProductPairs(qv2)
			w0 := dA.GetLo().ExtendToInt64().Add(dA.GetHi().ExtendToInt64())
			w1 := dB.GetLo().ExtendToInt64().Add(dB.GetHi().ExtendToInt64())
			s2a, s2b := w0.GetLo().Add(w0.GetHi()), w1.GetLo().Add(w1.GetHi())
			s4lo = s4lo.SetElem(2, int32(s2a.GetElem(0)+s2a.GetElem(1)+s2b.GetElem(0)+s2b.GetElem(1)))
		}
		{
			qv := archsimd.LoadInt8x16(int8View(wg[64:80])).ExtendToInt16()
			ql := archsimd.LoadInt8x16(qg[96:112]).ExtendToInt16()
			qv2 := archsimd.LoadInt8x16(qg[112:128]).ExtendToInt16()
			dA := qv.And(c0F).DotProductPairs(ql)
			dB := qv.And(cFF).ShiftAllRight(4).DotProductPairs(qv2)
			w0 := dA.GetLo().ExtendToInt64().Add(dA.GetHi().ExtendToInt64())
			w1 := dB.GetLo().ExtendToInt64().Add(dB.GetHi().ExtendToInt64())
			s2a, s2b := w0.GetLo().Add(w0.GetHi()), w1.GetLo().Add(w1.GetHi())
			s4lo = s4lo.SetElem(3, int32(s2a.GetElem(0)+s2a.GetElem(1)+s2b.GetElem(0)+s2b.GetElem(1)))
		}
		{
			qv := archsimd.LoadInt8x16(int8View(wg[84:100])).ExtendToInt16()
			ql := archsimd.LoadInt8x16(qg[128:144]).ExtendToInt16()
			qv2 := archsimd.LoadInt8x16(qg[144:160]).ExtendToInt16()
			dA := qv.And(c0F).DotProductPairs(ql)
			dB := qv.And(cFF).ShiftAllRight(4).DotProductPairs(qv2)
			w0 := dA.GetLo().ExtendToInt64().Add(dA.GetHi().ExtendToInt64())
			w1 := dB.GetLo().ExtendToInt64().Add(dB.GetHi().ExtendToInt64())
			s2a, s2b := w0.GetLo().Add(w0.GetHi()), w1.GetLo().Add(w1.GetHi())
			s4hi = s4hi.SetElem(0, int32(s2a.GetElem(0)+s2a.GetElem(1)+s2b.GetElem(0)+s2b.GetElem(1)))
		}
		{
			qv := archsimd.LoadInt8x16(int8View(wg[104:120])).ExtendToInt16()
			ql := archsimd.LoadInt8x16(qg[160:176]).ExtendToInt16()
			qv2 := archsimd.LoadInt8x16(qg[176:192]).ExtendToInt16()
			dA := qv.And(c0F).DotProductPairs(ql)
			dB := qv.And(cFF).ShiftAllRight(4).DotProductPairs(qv2)
			w0 := dA.GetLo().ExtendToInt64().Add(dA.GetHi().ExtendToInt64())
			w1 := dB.GetLo().ExtendToInt64().Add(dB.GetHi().ExtendToInt64())
			s2a, s2b := w0.GetLo().Add(w0.GetHi()), w1.GetLo().Add(w1.GetHi())
			s4hi = s4hi.SetElem(1, int32(s2a.GetElem(0)+s2a.GetElem(1)+s2b.GetElem(0)+s2b.GetElem(1)))
		}
		{
			qv := archsimd.LoadInt8x16(int8View(wg[124:140])).ExtendToInt16()
			ql := archsimd.LoadInt8x16(qg[192:208]).ExtendToInt16()
			qv2 := archsimd.LoadInt8x16(qg[208:224]).ExtendToInt16()
			dA := qv.And(c0F).DotProductPairs(ql)
			dB := qv.And(cFF).ShiftAllRight(4).DotProductPairs(qv2)
			w0 := dA.GetLo().ExtendToInt64().Add(dA.GetHi().ExtendToInt64())
			w1 := dB.GetLo().ExtendToInt64().Add(dB.GetHi().ExtendToInt64())
			s2a, s2b := w0.GetLo().Add(w0.GetHi()), w1.GetLo().Add(w1.GetHi())
			s4hi = s4hi.SetElem(2, int32(s2a.GetElem(0)+s2a.GetElem(1)+s2b.GetElem(0)+s2b.GetElem(1)))
		}
		{
			qv := archsimd.LoadInt8x16(int8View(wg[144:160])).ExtendToInt16()
			ql := archsimd.LoadInt8x16(qg[224:240]).ExtendToInt16()
			qv2 := archsimd.LoadInt8x16(qg[240:256]).ExtendToInt16()
			dA := qv.And(c0F).DotProductPairs(ql)
			dB := qv.And(cFF).ShiftAllRight(4).DotProductPairs(qv2)
			w0 := dA.GetLo().ExtendToInt64().Add(dA.GetHi().ExtendToInt64())
			w1 := dB.GetLo().ExtendToInt64().Add(dB.GetHi().ExtendToInt64())
			s2a, s2b := w0.GetLo().Add(w0.GetHi()), w1.GetLo().Add(w1.GetHi())
			s4hi = s4hi.SetElem(3, int32(s2a.GetElem(0)+s2a.GetElem(1)+s2b.GetElem(0)+s2b.GetElem(1)))
		}
		sumv := archsimd.BroadcastInt32x8(0).SetLo(s4lo).SetHi(s4hi)
		xv := archsimd.LoadFloat32x8(xg)
		prod := sumv.ConvertToFloat32().Mul(dv.Mul(xv))
		part := archsimd.LoadInt32x8(ag).ConvertToFloat32().Mul(mvf.Mul(xv))
		prod = prod.Add(part)
		xcur = xcur[8:]
		wcur = wcur[160:]
		qcur = qcur[256:]
		acur = acur[8:]
		if lanes {
			accv = accv.Add(prod)
			continue
		}
		p4lo, p4hi := prod.GetLo(), prod.GetHi()
		acc.p[0] += p4lo.GetElem(0)
		acc.p[0] += p4lo.GetElem(1)
		acc.p[0] += p4lo.GetElem(2)
		acc.p[0] += p4lo.GetElem(3)
		acc.p[0] += p4hi.GetElem(0)
		acc.p[0] += p4hi.GetElem(1)
		acc.p[0] += p4hi.GetElem(2)
		acc.p[0] += p4hi.GetElem(3)
	}
	if lanes && g > 0 {
		a4lo, a4hi := accv.GetLo(), accv.GetHi()
		acc.p[0] = a4lo.GetElem(0)
		acc.p[1] = a4lo.GetElem(1)
		acc.p[2] = a4lo.GetElem(2)
		acc.p[3] = a4lo.GetElem(3)
		acc.p[4] = a4hi.GetElem(0)
		acc.p[5] = a4hi.GetElem(1)
		acc.p[6] = a4hi.GetElem(2)
		acc.p[7] = a4hi.GetElem(3)
	}
	for b := g; b < nb; b++ {
		// the block's scales decode inline
		h := binary.LittleEndian.Uint16(wcur)
		u := uint32(h)
		e := u >> 10 & 31
		var dw float32
		if e == 0 || e == 31 {
			dw = s4F16Decode(h)
		} else {
			dw = math.Float32frombits(u>>15<<31 | (e+112)<<23 | u&0x3FF<<13)
		}
		hm := binary.LittleEndian.Uint16(wcur[2:])
		um := uint32(hm)
		em := um >> 10 & 31
		var mw float32
		if em == 0 || em == 31 {
			mw = s4F16Decode(hm)
		} else {
			mw = math.Float32frombits(um>>15<<31 | (em+112)<<23 | um&0x3FF<<13)
		}
		qg := qcur[:32]
		qv := archsimd.LoadInt8x16(int8View(wcur[4:20])).ExtendToInt16()
		ql := archsimd.LoadInt8x16(qg[:16]).ExtendToInt16()
		qv2 := archsimd.LoadInt8x16(qg[16:32]).ExtendToInt16()
		dA := qv.And(c0F).DotProductPairs(ql)
		dB := qv.And(cFF).ShiftAllRight(4).DotProductPairs(qv2)
		w0 := dA.GetLo().ExtendToInt64().Add(dA.GetHi().ExtendToInt64())
		w1 := dB.GetLo().ExtendToInt64().Add(dB.GetHi().ExtendToInt64())
		s2a, s2b := w0.GetLo().Add(w0.GetHi()), w1.GetLo().Add(w1.GetHi())
		sum := int32(s2a.GetElem(0) + s2a.GetElem(1) + s2b.GetElem(0) + s2b.GetElem(1))
		term := float32(float32(dw*xs[b])*float32(sum)) + float32(float32(mw*xs[b])*float32(asums[b]))
		acc.add(b, term)
		wcur = wcur[20:]
		qcur = qcur[32:]
	}
	return acc.sum()
}

// s4ServeArchQ5_1 serves native Q5_1 weights with c8 activations: as Q4_1,
// with a fifth code bit (unsigned codes 0..31). F32 output only, and not i8
// products.
func s4ServeArchQ5_1(s S4Source) *s4Path {
	p := s.policy
	if !s4FastRounding(p) || s.plan.read != "q5_1" || s4MemKind(s.src) != "q5_1" || s.plan.act != "c8" ||
		!s4IsInt(p.Products) || !s4IsInt(p.Accumulator) {
		return nil
	}
	if !s4ExactCodes(s.plan.wMult, s.plan.xMult, p) || s4KindOf(p.Products) == kI8 {
		return nil
	}
	if t := newS4Tail(p, s.plan.wMult); t.ko != kF32 {
		return nil
	}
	return &s4Path{name: "archsimd-q5_1", fused: "read: Q5_1 codes unpacked in registers (wrap-multiply bitplane); multiply+accumulate in i32 lanes; per-block scale+offset step in F32 lanes; total",
		arith: s4ArithNote("products", s4KindOf(p.Products), "i32") + "; " + s4ArithNote("accumulator", s4KindOf(p.Accumulator), "i32") + "; scale f32: native; " + s4ArithNote("output", s4KindOf(p.Output), ""),
		prep:  s4ArchQ5_1GEMM}
}

func s4ArchQ5_1GEMM(p *Pool, s S4Source, x, y []float32, batch int, tag int) (*s4Job, error) {
	acts, err := s4ActRows(s, x, batch)
	if err != nil {
		return nil, err
	}
	n := s.Cols()
	nb := n / 32
	aq := make([]int8, batch*n)
	xs := make([]float32, batch*nb)
	asums := make([]int32, batch*nb)
	ones := archsimd.BroadcastInt16x16(1)
	for j, a := range acts {
		copy(aq[j*n:], a.c8)
		a.scalesF32(xs[j*nb : (j+1)*nb])
		for b := 0; b < nb; b++ {
			qv := archsimd.LoadInt8x16(aq[j*n+b*32:][:16]).ExtendToInt16()
			qv2 := archsimd.LoadInt8x16(aq[j*n+b*32+16:][:16]).ExtendToInt16()
			s := qv.DotProductPairs(ones).Add(qv2.DotProductPairs(ones))
			w := s.GetLo().ExtendToInt64().Add(s.GetHi().ExtendToInt64())
			s2 := w.GetLo().Add(w.GetHi())
			asums[j*nb+b] = int32(s2.GetElem(0) + s2.GetElem(1))
		}
	}
	t := newS4Tail(s.policy, s.plan.wMult)
	v := s.src.(QuantView)
	span := v.rowSpan()
	nan := newS4NaNRows(s, x, batch)
	var errs s4Errs
	job := &s4Job{errs: &errs}
	if batch > 1 {
		// Batched: each group of eight blocks unpacks once and the activations widen
		// once per call.
		fast4 := !t.lanes // four-row groups serve element order
		aqw := make([]int16, batch*n)
		for j := 0; j < batch; j++ {
			src, dst := aq[j*n:(j+1)*n], aqw[j*n:(j+1)*n]
			i := 0
			for ; i+32 <= n; i += 32 {
				wv := archsimd.LoadInt8x32(src[i : i+32])
				wv.GetLo().ExtendToInt16().Store(dst[i : i+16])
				wv.GetHi().ExtendToInt16().Store(dst[i+16 : i+32])
			}
			for ; i < n; i++ {
				dst[i] = int16(src[i])
			}
		}
		body, expM, signM := archsimd.BroadcastInt32x8(0x7fff), archsimd.BroadcastInt32x8(0x7c00), archsimd.BroadcastInt32x8(0x8000)
		rebias := archsimd.BroadcastInt32x8(112 << 23)
		c0F := archsimd.BroadcastInt16x16(0x0F)
		cFF := archsimd.BroadcastInt16x16(0xFF)
		pow16Lo := archsimd.LoadInt16x8(q5Pow16Lo[:])
		pow16Hi := archsimd.LoadInt16x8(q5Pow16Hi[:])
		zero16 := archsimd.BroadcastInt16x16(0)
		job.rows = func(start, end int) {
			accs := make([]float64, batch*8)
			acc32 := make([]float32, batch) // the 4-row groups' F32 running sums
			var codes [256]int16
			for r := start; r < end; r++ {
				row := v.bytes[r*span : (r+1)*span]
				for i := range accs {
					accs[i] = 0
				}
				clear(acc32)
				wcur := row
				g := nb / 8 * 8
				for b := 0; b < g; b += 8 {
					wg := wcur[:192]
					h0 := binary.LittleEndian.Uint16(wg)
					h1 := binary.LittleEndian.Uint16(wg[24:])
					h2 := binary.LittleEndian.Uint16(wg[48:])
					h3 := binary.LittleEndian.Uint16(wg[72:])
					h4 := binary.LittleEndian.Uint16(wg[96:])
					h5 := binary.LittleEndian.Uint16(wg[120:])
					h6 := binary.LittleEndian.Uint16(wg[144:])
					h7 := binary.LittleEndian.Uint16(wg[168:])
					m0 := binary.LittleEndian.Uint16(wg[2:])
					m1 := binary.LittleEndian.Uint16(wg[26:])
					m2 := binary.LittleEndian.Uint16(wg[50:])
					m3 := binary.LittleEndian.Uint16(wg[74:])
					m4 := binary.LittleEndian.Uint16(wg[98:])
					m5 := binary.LittleEndian.Uint16(wg[122:])
					m6 := binary.LittleEndian.Uint16(wg[146:])
					m7 := binary.LittleEndian.Uint16(wg[170:])
					var hv, mv archsimd.Int16x8
					hv = hv.SetElem(0, int16(h0)).SetElem(1, int16(h1)).SetElem(2, int16(h2)).SetElem(3, int16(h3)).
						SetElem(4, int16(h4)).SetElem(5, int16(h5)).SetElem(6, int16(h6)).SetElem(7, int16(h7))
					mv = mv.SetElem(0, int16(m0)).SetElem(1, int16(m1)).SetElem(2, int16(m2)).SetElem(3, int16(m3)).
						SetElem(4, int16(m4)).SetElem(5, int16(m5)).SetElem(6, int16(m6)).SetElem(7, int16(m7))
					u := hv.AsUint16x8().ExtendToUint32().AsInt32x8()
					e := u.And(expM)
					var dv archsimd.Float32x8
					if e.Equal(archsimd.BroadcastInt32x8(0)).Or(e.Equal(expM)).ToBits() != 0 {
						var dws [8]float32
						for k, h := range [8]uint16{h0, h1, h2, h3, h4, h5, h6, h7} {
							dws[k] = s4F16Decode(h)
						}
						dv = archsimd.LoadFloat32x8(dws[:])
					} else {
						dv = u.And(body).ShiftAllLeft(13).Add(rebias).
							Or(u.And(signM).ShiftAllLeft(16)).AsFloat32x8()
					}
					mu := mv.AsUint16x8().ExtendToUint32().AsInt32x8()
					me := mu.And(expM)
					var mvf archsimd.Float32x8
					if me.Equal(archsimd.BroadcastInt32x8(0)).Or(me.Equal(expM)).ToBits() != 0 {
						var mws [8]float32
						for k, h := range [8]uint16{m0, m1, m2, m3, m4, m5, m6, m7} {
							mws[k] = s4F16Decode(h)
						}
						mvf = archsimd.LoadFloat32x8(mws[:])
					} else {
						mvf = mu.And(body).ShiftAllLeft(13).Add(rebias).
							Or(mu.And(signM).ShiftAllLeft(16)).AsFloat32x8()
					}
					// the eight blocks' codes unpack once; unsigned 0..31
					for blk := 0; blk < 8; blk++ {
						wo := blk * 24
						qh := binary.LittleEndian.Uint32(wg[wo+4:])
						qhLo, qhHi := int16(uint16(qh)), int16(uint16(qh>>16))
						qv := archsimd.LoadInt8x16(int8View(wg[wo+8 : wo+24])).ExtendToInt16()
						nl := qv.And(c0F)
						nh := qv.And(cFF).ShiftAllRight(4)
						sbALo := archsimd.BroadcastInt16x8(qhLo).Mul(pow16Lo).ShiftAllRight(15)
						sbAHi := archsimd.BroadcastInt16x8(qhLo).Mul(pow16Hi).ShiftAllRight(15)
						sbBLo := archsimd.BroadcastInt16x8(qhHi).Mul(pow16Lo).ShiftAllRight(15)
						sbBHi := archsimd.BroadcastInt16x8(qhHi).Mul(pow16Hi).ShiftAllRight(15)
						zero16.SetLo(nl.GetLo().Sub(sbALo.ShiftAllLeft(4))).SetHi(nl.GetHi().Sub(sbAHi.ShiftAllLeft(4))).
							Store(codes[blk*32 : blk*32+16])
						zero16.SetLo(nh.GetLo().Sub(sbBLo.ShiftAllLeft(4))).SetHi(nh.GetHi().Sub(sbBHi.ShiftAllLeft(4))).
							Store(codes[blk*32+16 : blk*32+32])
					}
					j := 0
					if fast4 {
						// Four activation rows per block, with the scale and offset term and the
						// running sum as 4-lane operations in block order. |sum| ≤ 125,984.
						var dws, mws [8]float32
						dv.Store(dws[:])
						mvf.Store(mws[:])
						for ; j+4 <= batch; j += 4 {
							sums := s4BlockSums4(codes[:], aqw[j*n+b*32:], aqw[(j+1)*n+b*32:], aqw[(j+2)*n+b*32:], aqw[(j+3)*n+b*32:])
							acc := archsimd.LoadFloat32x4(acc32[j : j+4])
							for i := 0; i < 8; i++ {
								xa := [4]float32{xs[j*nb+b+i], xs[(j+1)*nb+b+i], xs[(j+2)*nb+b+i], xs[(j+3)*nb+b+i]}
								as := [4]int32{asums[j*nb+b+i], asums[(j+1)*nb+b+i], asums[(j+2)*nb+b+i], asums[(j+3)*nb+b+i]}
								xv := archsimd.LoadFloat32x4Array(&xa)
								main := sums[i].ConvertToFloat32().Mul(archsimd.BroadcastFloat32x4(dws[i]).Mul(xv))
								off := archsimd.LoadInt32x4(as[:]).ConvertToFloat32().Mul(archsimd.BroadcastFloat32x4(mws[i]).Mul(xv))
								acc = acc.Add(main.Add(off))
							}
							acc.Store(acc32[j : j+4])
						}
					}
					for ; j < batch; j++ {
						q := aqw[j*n+b*32:][:256]
						xv := archsimd.LoadFloat32x8(xs[j*nb+b:][:8])
						asv := archsimd.LoadInt32x8(asums[j*nb+b:][:8])
						var s4lo, s4hi archsimd.Int32x4
						for blk := 0; blk < 8; blk++ {
							dt := archsimd.LoadInt16x16(codes[blk*32 : blk*32+16]).DotProductPairs(archsimd.LoadInt16x16(q[blk*32 : blk*32+16])).
								Add(archsimd.LoadInt16x16(codes[blk*32+16 : blk*32+32]).DotProductPairs(archsimd.LoadInt16x16(q[blk*32+16 : blk*32+32])))
							w64 := dt.GetLo().ExtendToInt64().Add(dt.GetHi().ExtendToInt64())
							s2 := w64.GetLo().Add(w64.GetHi())
							if blk < 4 {
								s4lo = s4lo.SetElem(uint8(blk), int32(s2.GetElem(0)+s2.GetElem(1)))
							} else {
								s4hi = s4hi.SetElem(uint8(blk-4), int32(s2.GetElem(0)+s2.GetElem(1)))
							}
						}
						sumv := archsimd.BroadcastInt32x8(0).SetLo(s4lo).SetHi(s4hi)
						prod := sumv.ConvertToFloat32().Mul(dv.Mul(xv))
						part := asv.ConvertToFloat32().Mul(mvf.Mul(xv))
						prod = prod.Add(part)
						p4lo, p4hi := prod.GetLo(), prod.GetHi()
						for i := 0; i < 8; i++ {
							var pv float32
							if i < 4 {
								pv = p4lo.GetElem(uint8(i))
							} else {
								pv = p4hi.GetElem(uint8(i - 4))
							}
							slot := j*8 + i
							if !t.lanes {
								slot = j * 8
							}
							accs[slot] = float64(float32(accs[slot]) + pv)
						}
					}
					wcur = wcur[192:]
				}
				if fast4 {
					// the remaining blocks continue each row's running sum
					for j := 0; j < batch&^3; j++ {
						accs[j*8] = float64(acc32[j])
					}
				}
				for b := g; b < nb; b++ {
					h := binary.LittleEndian.Uint16(wcur)
					u := uint32(h)
					e := u >> 10 & 31
					var dw float32
					if e == 0 || e == 31 {
						dw = s4F16Decode(h)
					} else {
						dw = math.Float32frombits(u>>15<<31 | (e+112)<<23 | u&0x3FF<<13)
					}
					hm := binary.LittleEndian.Uint16(wcur[2:])
					um := uint32(hm)
					em := um >> 10 & 31
					var mw float32
					if em == 0 || em == 31 {
						mw = s4F16Decode(hm)
					} else {
						mw = math.Float32frombits(um>>15<<31 | (em+112)<<23 | um&0x3FF<<13)
					}
					qh := binary.LittleEndian.Uint32(wcur[4:])
					qhLo, qhHi := int16(uint16(qh)), int16(uint16(qh>>16))
					qv := archsimd.LoadInt8x16(int8View(wcur[8:24])).ExtendToInt16()
					nl := qv.And(c0F)
					nh := qv.And(cFF).ShiftAllRight(4)
					for j := 0; j < batch; j++ {
						qj := aq[j*n+b*32:][:32]
						ql := archsimd.LoadInt8x16(qj[:16]).ExtendToInt16()
						qv2 := archsimd.LoadInt8x16(qj[16:32]).ExtendToInt16()
						sbALo := archsimd.BroadcastInt16x8(qhLo).Mul(pow16Lo).ShiftAllRight(15)
						sbAHi := archsimd.BroadcastInt16x8(qhLo).Mul(pow16Hi).ShiftAllRight(15)
						sbBLo := archsimd.BroadcastInt16x8(qhHi).Mul(pow16Lo).ShiftAllRight(15)
						sbBHi := archsimd.BroadcastInt16x8(qhHi).Mul(pow16Hi).ShiftAllRight(15)
						dt := zero16.SetLo(nl.GetLo().Sub(sbALo.ShiftAllLeft(4))).SetHi(nl.GetHi().Sub(sbAHi.ShiftAllLeft(4))).
							DotProductPairs(ql).
							Add(zero16.SetLo(nh.GetLo().Sub(sbBLo.ShiftAllLeft(4))).SetHi(nh.GetHi().Sub(sbBHi.ShiftAllLeft(4))).
								DotProductPairs(qv2))
						w64 := dt.GetLo().ExtendToInt64().Add(dt.GetHi().ExtendToInt64())
						s2 := w64.GetLo().Add(w64.GetHi())
						sum := int32(s2.GetElem(0) + s2.GetElem(1))
						term := float32(float32(dw*xs[j*nb+b])*float32(sum)) + float32(float32(mw*xs[j*nb+b])*float32(asums[j*nb+b]))
						if t.lanes {
							accs[j*8+b%8] = float64(float32(accs[j*8+b%8]) + term)
						} else {
							accs[j*8] = float64(float32(accs[j*8]) + term)
						}
					}
					wcur = wcur[24:]
				}
				for j := 0; j < batch; j++ {
					a := accs[j*8 : j*8+8]
					if t.lanes {
						l := (float32(a[0]) + float32(a[1])) + (float32(a[2]) + float32(a[3]))
						h := (float32(a[4]) + float32(a[5])) + (float32(a[6]) + float32(a[7]))
						y[r*batch+j] = float32(float64(l + h))
					} else {
						y[r*batch+j] = float32(a[0])
					}
				}
				if err := nan.fix(r, y); err != nil {
					errs.set(r, err)
					return
				}
			}
		}
		return job, nil
	}
	job.rows = func(start, end int) {
		for r := start; r < end; r++ {
			row := v.bytes[r*span : (r+1)*span]
			for j := 0; j < batch; j++ {
				y[r*batch+j] = s4ArchQ5_1Row(row, aq[j*n:], xs[j*nb:(j+1)*nb], asums[j*nb:(j+1)*nb], t.lanes)
			}
			if err := nan.fix(r, y); err != nil {
				errs.set(r, err)
				return
			}
		}
	}
	return job, nil
}

// s4ArchQ5_1Row computes one Q5_1 output value: s4ArchQ4_1Row with the fifth
// code bit unpacked as in s4Q5BlockSum. Block sums are exact in int32.
func s4ArchQ5_1Row(row []byte, aq []int8, xs []float32, asums []int32, lanes bool) float32 {
	acc := s4Total{lanes: lanes}
	wcur, qcur, acur := row, aq, asums
	nb := len(xs)
	body, expM, signM := archsimd.BroadcastInt32x8(0x7fff), archsimd.BroadcastInt32x8(0x7c00), archsimd.BroadcastInt32x8(0x8000)
	rebias := archsimd.BroadcastInt32x8(112 << 23)
	c0F := archsimd.BroadcastInt16x16(0x0F)
	cFF := archsimd.BroadcastInt16x16(0xFF)
	pow16Lo := archsimd.LoadInt16x8(q5Pow16Lo[:])
	pow16Hi := archsimd.LoadInt16x8(q5Pow16Hi[:])
	var accv archsimd.Float32x8
	xcur := xs
	g := nb / 8 * 8
	for b := 0; b < g; b += 8 {
		wg := wcur[:192]
		qg := qcur[:256]
		xg := xcur[:8]
		ag := acur[:8]
		h0 := binary.LittleEndian.Uint16(wg)
		h1 := binary.LittleEndian.Uint16(wg[24:])
		h2 := binary.LittleEndian.Uint16(wg[48:])
		h3 := binary.LittleEndian.Uint16(wg[72:])
		h4 := binary.LittleEndian.Uint16(wg[96:])
		h5 := binary.LittleEndian.Uint16(wg[120:])
		h6 := binary.LittleEndian.Uint16(wg[144:])
		h7 := binary.LittleEndian.Uint16(wg[168:])
		m0 := binary.LittleEndian.Uint16(wg[2:])
		m1 := binary.LittleEndian.Uint16(wg[26:])
		m2 := binary.LittleEndian.Uint16(wg[50:])
		m3 := binary.LittleEndian.Uint16(wg[74:])
		m4 := binary.LittleEndian.Uint16(wg[98:])
		m5 := binary.LittleEndian.Uint16(wg[122:])
		m6 := binary.LittleEndian.Uint16(wg[146:])
		m7 := binary.LittleEndian.Uint16(wg[170:])
		var hv, mv archsimd.Int16x8
		hv = hv.SetElem(0, int16(h0)).SetElem(1, int16(h1)).SetElem(2, int16(h2)).SetElem(3, int16(h3)).
			SetElem(4, int16(h4)).SetElem(5, int16(h5)).SetElem(6, int16(h6)).SetElem(7, int16(h7))
		mv = mv.SetElem(0, int16(m0)).SetElem(1, int16(m1)).SetElem(2, int16(m2)).SetElem(3, int16(m3)).
			SetElem(4, int16(m4)).SetElem(5, int16(m5)).SetElem(6, int16(m6)).SetElem(7, int16(m7))
		u := hv.AsUint16x8().ExtendToUint32().AsInt32x8()
		e := u.And(expM)
		var dv archsimd.Float32x8
		if e.Equal(archsimd.BroadcastInt32x8(0)).Or(e.Equal(expM)).ToBits() != 0 {
			var dws [8]float32
			for k, h := range [8]uint16{h0, h1, h2, h3, h4, h5, h6, h7} {
				dws[k] = s4F16Decode(h)
			}
			dv = archsimd.LoadFloat32x8(dws[:])
		} else {
			dv = u.And(body).ShiftAllLeft(13).Add(rebias).
				Or(u.And(signM).ShiftAllLeft(16)).AsFloat32x8()
		}
		mu := mv.AsUint16x8().ExtendToUint32().AsInt32x8()
		me := mu.And(expM)
		var mvf archsimd.Float32x8
		if me.Equal(archsimd.BroadcastInt32x8(0)).Or(me.Equal(expM)).ToBits() != 0 {
			var mws [8]float32
			for k, h := range [8]uint16{m0, m1, m2, m3, m4, m5, m6, m7} {
				mws[k] = s4F16Decode(h)
			}
			mvf = archsimd.LoadFloat32x8(mws[:])
		} else {
			mvf = mu.And(body).ShiftAllLeft(13).Add(rebias).
				Or(mu.And(signM).ShiftAllLeft(16)).AsFloat32x8()
		}
		// The eight block sums, on unsigned codes.
		var s4lo, s4hi archsimd.Int32x4
		{
			qh := binary.LittleEndian.Uint32(wg[4:8])
			qhLo, qhHi := int32(uint16(qh)), int32(uint16(qh>>16))
			qv := archsimd.LoadInt8x16(int8View(wg[8:24])).ExtendToInt16()
			nl := qv.And(c0F)
			nh := qv.And(cFF).ShiftAllRight(4)
			ql := archsimd.LoadInt8x16(qg[0:16]).ExtendToInt16()
			qv2 := archsimd.LoadInt8x16(qg[16:32]).ExtendToInt16()
			sb := archsimd.BroadcastInt16x8(int16(qhLo)).Mul(pow16Lo).ShiftAllRight(15)
			code := nl.GetLo().Sub(sb.ShiftAllLeft(4))
			s := code.DotProductPairs(ql.GetLo())
			sb = archsimd.BroadcastInt16x8(int16(qhLo)).Mul(pow16Hi).ShiftAllRight(15)
			code = nl.GetHi().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(ql.GetHi()))
			sb = archsimd.BroadcastInt16x8(int16(qhHi)).Mul(pow16Lo).ShiftAllRight(15)
			code = nh.GetLo().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(qv2.GetLo()))
			sb = archsimd.BroadcastInt16x8(int16(qhHi)).Mul(pow16Hi).ShiftAllRight(15)
			code = nh.GetHi().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(qv2.GetHi()))
			w64 := s.ExtendToInt64()
			s2 := w64.GetLo().Add(w64.GetHi())
			s4lo = s4lo.SetElem(0, int32(s2.GetElem(0)+s2.GetElem(1)))
		}
		{
			qh := binary.LittleEndian.Uint32(wg[28:32])
			qhLo, qhHi := int32(uint16(qh)), int32(uint16(qh>>16))
			qv := archsimd.LoadInt8x16(int8View(wg[32:48])).ExtendToInt16()
			nl := qv.And(c0F)
			nh := qv.And(cFF).ShiftAllRight(4)
			ql := archsimd.LoadInt8x16(qg[32:48]).ExtendToInt16()
			qv2 := archsimd.LoadInt8x16(qg[48:64]).ExtendToInt16()
			sb := archsimd.BroadcastInt16x8(int16(qhLo)).Mul(pow16Lo).ShiftAllRight(15)
			code := nl.GetLo().Sub(sb.ShiftAllLeft(4))
			s := code.DotProductPairs(ql.GetLo())
			sb = archsimd.BroadcastInt16x8(int16(qhLo)).Mul(pow16Hi).ShiftAllRight(15)
			code = nl.GetHi().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(ql.GetHi()))
			sb = archsimd.BroadcastInt16x8(int16(qhHi)).Mul(pow16Lo).ShiftAllRight(15)
			code = nh.GetLo().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(qv2.GetLo()))
			sb = archsimd.BroadcastInt16x8(int16(qhHi)).Mul(pow16Hi).ShiftAllRight(15)
			code = nh.GetHi().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(qv2.GetHi()))
			w64 := s.ExtendToInt64()
			s2 := w64.GetLo().Add(w64.GetHi())
			s4lo = s4lo.SetElem(1, int32(s2.GetElem(0)+s2.GetElem(1)))
		}
		{
			qh := binary.LittleEndian.Uint32(wg[52:56])
			qhLo, qhHi := int32(uint16(qh)), int32(uint16(qh>>16))
			qv := archsimd.LoadInt8x16(int8View(wg[56:72])).ExtendToInt16()
			nl := qv.And(c0F)
			nh := qv.And(cFF).ShiftAllRight(4)
			ql := archsimd.LoadInt8x16(qg[64:80]).ExtendToInt16()
			qv2 := archsimd.LoadInt8x16(qg[80:96]).ExtendToInt16()
			sb := archsimd.BroadcastInt16x8(int16(qhLo)).Mul(pow16Lo).ShiftAllRight(15)
			code := nl.GetLo().Sub(sb.ShiftAllLeft(4))
			s := code.DotProductPairs(ql.GetLo())
			sb = archsimd.BroadcastInt16x8(int16(qhLo)).Mul(pow16Hi).ShiftAllRight(15)
			code = nl.GetHi().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(ql.GetHi()))
			sb = archsimd.BroadcastInt16x8(int16(qhHi)).Mul(pow16Lo).ShiftAllRight(15)
			code = nh.GetLo().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(qv2.GetLo()))
			sb = archsimd.BroadcastInt16x8(int16(qhHi)).Mul(pow16Hi).ShiftAllRight(15)
			code = nh.GetHi().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(qv2.GetHi()))
			w64 := s.ExtendToInt64()
			s2 := w64.GetLo().Add(w64.GetHi())
			s4lo = s4lo.SetElem(2, int32(s2.GetElem(0)+s2.GetElem(1)))
		}
		{
			qh := binary.LittleEndian.Uint32(wg[76:80])
			qhLo, qhHi := int32(uint16(qh)), int32(uint16(qh>>16))
			qv := archsimd.LoadInt8x16(int8View(wg[80:96])).ExtendToInt16()
			nl := qv.And(c0F)
			nh := qv.And(cFF).ShiftAllRight(4)
			ql := archsimd.LoadInt8x16(qg[96:112]).ExtendToInt16()
			qv2 := archsimd.LoadInt8x16(qg[112:128]).ExtendToInt16()
			sb := archsimd.BroadcastInt16x8(int16(qhLo)).Mul(pow16Lo).ShiftAllRight(15)
			code := nl.GetLo().Sub(sb.ShiftAllLeft(4))
			s := code.DotProductPairs(ql.GetLo())
			sb = archsimd.BroadcastInt16x8(int16(qhLo)).Mul(pow16Hi).ShiftAllRight(15)
			code = nl.GetHi().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(ql.GetHi()))
			sb = archsimd.BroadcastInt16x8(int16(qhHi)).Mul(pow16Lo).ShiftAllRight(15)
			code = nh.GetLo().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(qv2.GetLo()))
			sb = archsimd.BroadcastInt16x8(int16(qhHi)).Mul(pow16Hi).ShiftAllRight(15)
			code = nh.GetHi().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(qv2.GetHi()))
			w64 := s.ExtendToInt64()
			s2 := w64.GetLo().Add(w64.GetHi())
			s4lo = s4lo.SetElem(3, int32(s2.GetElem(0)+s2.GetElem(1)))
		}
		{
			qh := binary.LittleEndian.Uint32(wg[100:104])
			qhLo, qhHi := int32(uint16(qh)), int32(uint16(qh>>16))
			qv := archsimd.LoadInt8x16(int8View(wg[104:120])).ExtendToInt16()
			nl := qv.And(c0F)
			nh := qv.And(cFF).ShiftAllRight(4)
			ql := archsimd.LoadInt8x16(qg[128:144]).ExtendToInt16()
			qv2 := archsimd.LoadInt8x16(qg[144:160]).ExtendToInt16()
			sb := archsimd.BroadcastInt16x8(int16(qhLo)).Mul(pow16Lo).ShiftAllRight(15)
			code := nl.GetLo().Sub(sb.ShiftAllLeft(4))
			s := code.DotProductPairs(ql.GetLo())
			sb = archsimd.BroadcastInt16x8(int16(qhLo)).Mul(pow16Hi).ShiftAllRight(15)
			code = nl.GetHi().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(ql.GetHi()))
			sb = archsimd.BroadcastInt16x8(int16(qhHi)).Mul(pow16Lo).ShiftAllRight(15)
			code = nh.GetLo().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(qv2.GetLo()))
			sb = archsimd.BroadcastInt16x8(int16(qhHi)).Mul(pow16Hi).ShiftAllRight(15)
			code = nh.GetHi().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(qv2.GetHi()))
			w64 := s.ExtendToInt64()
			s2 := w64.GetLo().Add(w64.GetHi())
			s4hi = s4hi.SetElem(0, int32(s2.GetElem(0)+s2.GetElem(1)))
		}
		{
			qh := binary.LittleEndian.Uint32(wg[124:128])
			qhLo, qhHi := int32(uint16(qh)), int32(uint16(qh>>16))
			qv := archsimd.LoadInt8x16(int8View(wg[128:144])).ExtendToInt16()
			nl := qv.And(c0F)
			nh := qv.And(cFF).ShiftAllRight(4)
			ql := archsimd.LoadInt8x16(qg[160:176]).ExtendToInt16()
			qv2 := archsimd.LoadInt8x16(qg[176:192]).ExtendToInt16()
			sb := archsimd.BroadcastInt16x8(int16(qhLo)).Mul(pow16Lo).ShiftAllRight(15)
			code := nl.GetLo().Sub(sb.ShiftAllLeft(4))
			s := code.DotProductPairs(ql.GetLo())
			sb = archsimd.BroadcastInt16x8(int16(qhLo)).Mul(pow16Hi).ShiftAllRight(15)
			code = nl.GetHi().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(ql.GetHi()))
			sb = archsimd.BroadcastInt16x8(int16(qhHi)).Mul(pow16Lo).ShiftAllRight(15)
			code = nh.GetLo().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(qv2.GetLo()))
			sb = archsimd.BroadcastInt16x8(int16(qhHi)).Mul(pow16Hi).ShiftAllRight(15)
			code = nh.GetHi().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(qv2.GetHi()))
			w64 := s.ExtendToInt64()
			s2 := w64.GetLo().Add(w64.GetHi())
			s4hi = s4hi.SetElem(1, int32(s2.GetElem(0)+s2.GetElem(1)))
		}
		{
			qh := binary.LittleEndian.Uint32(wg[148:152])
			qhLo, qhHi := int32(uint16(qh)), int32(uint16(qh>>16))
			qv := archsimd.LoadInt8x16(int8View(wg[152:168])).ExtendToInt16()
			nl := qv.And(c0F)
			nh := qv.And(cFF).ShiftAllRight(4)
			ql := archsimd.LoadInt8x16(qg[192:208]).ExtendToInt16()
			qv2 := archsimd.LoadInt8x16(qg[208:224]).ExtendToInt16()
			sb := archsimd.BroadcastInt16x8(int16(qhLo)).Mul(pow16Lo).ShiftAllRight(15)
			code := nl.GetLo().Sub(sb.ShiftAllLeft(4))
			s := code.DotProductPairs(ql.GetLo())
			sb = archsimd.BroadcastInt16x8(int16(qhLo)).Mul(pow16Hi).ShiftAllRight(15)
			code = nl.GetHi().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(ql.GetHi()))
			sb = archsimd.BroadcastInt16x8(int16(qhHi)).Mul(pow16Lo).ShiftAllRight(15)
			code = nh.GetLo().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(qv2.GetLo()))
			sb = archsimd.BroadcastInt16x8(int16(qhHi)).Mul(pow16Hi).ShiftAllRight(15)
			code = nh.GetHi().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(qv2.GetHi()))
			w64 := s.ExtendToInt64()
			s2 := w64.GetLo().Add(w64.GetHi())
			s4hi = s4hi.SetElem(2, int32(s2.GetElem(0)+s2.GetElem(1)))
		}
		{
			qh := binary.LittleEndian.Uint32(wg[172:176])
			qhLo, qhHi := int32(uint16(qh)), int32(uint16(qh>>16))
			qv := archsimd.LoadInt8x16(int8View(wg[176:192])).ExtendToInt16()
			nl := qv.And(c0F)
			nh := qv.And(cFF).ShiftAllRight(4)
			ql := archsimd.LoadInt8x16(qg[224:240]).ExtendToInt16()
			qv2 := archsimd.LoadInt8x16(qg[240:256]).ExtendToInt16()
			sb := archsimd.BroadcastInt16x8(int16(qhLo)).Mul(pow16Lo).ShiftAllRight(15)
			code := nl.GetLo().Sub(sb.ShiftAllLeft(4))
			s := code.DotProductPairs(ql.GetLo())
			sb = archsimd.BroadcastInt16x8(int16(qhLo)).Mul(pow16Hi).ShiftAllRight(15)
			code = nl.GetHi().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(ql.GetHi()))
			sb = archsimd.BroadcastInt16x8(int16(qhHi)).Mul(pow16Lo).ShiftAllRight(15)
			code = nh.GetLo().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(qv2.GetLo()))
			sb = archsimd.BroadcastInt16x8(int16(qhHi)).Mul(pow16Hi).ShiftAllRight(15)
			code = nh.GetHi().Sub(sb.ShiftAllLeft(4))
			s = s.Add(code.DotProductPairs(qv2.GetHi()))
			w64 := s.ExtendToInt64()
			s2 := w64.GetLo().Add(w64.GetHi())
			s4hi = s4hi.SetElem(3, int32(s2.GetElem(0)+s2.GetElem(1)))
		}
		sumv := archsimd.BroadcastInt32x8(0).SetLo(s4lo).SetHi(s4hi)
		xv := archsimd.LoadFloat32x8(xg)
		prod := sumv.ConvertToFloat32().Mul(dv.Mul(xv))
		part := archsimd.LoadInt32x8(ag).ConvertToFloat32().Mul(mvf.Mul(xv))
		prod = prod.Add(part)
		xcur = xcur[8:]
		wcur = wcur[192:]
		qcur = qcur[256:]
		acur = acur[8:]
		if lanes {
			accv = accv.Add(prod)
			continue
		}
		p4lo, p4hi := prod.GetLo(), prod.GetHi()
		acc.p[0] += p4lo.GetElem(0)
		acc.p[0] += p4lo.GetElem(1)
		acc.p[0] += p4lo.GetElem(2)
		acc.p[0] += p4lo.GetElem(3)
		acc.p[0] += p4hi.GetElem(0)
		acc.p[0] += p4hi.GetElem(1)
		acc.p[0] += p4hi.GetElem(2)
		acc.p[0] += p4hi.GetElem(3)
	}
	if lanes && g > 0 {
		a4lo, a4hi := accv.GetLo(), accv.GetHi()
		acc.p[0] = a4lo.GetElem(0)
		acc.p[1] = a4lo.GetElem(1)
		acc.p[2] = a4lo.GetElem(2)
		acc.p[3] = a4lo.GetElem(3)
		acc.p[4] = a4hi.GetElem(0)
		acc.p[5] = a4hi.GetElem(1)
		acc.p[6] = a4hi.GetElem(2)
		acc.p[7] = a4hi.GetElem(3)
	}
	for b := g; b < nb; b++ {
		h := binary.LittleEndian.Uint16(wcur)
		u := uint32(h)
		e := u >> 10 & 31
		var dw float32
		if e == 0 || e == 31 {
			dw = s4F16Decode(h)
		} else {
			dw = math.Float32frombits(u>>15<<31 | (e+112)<<23 | u&0x3FF<<13)
		}
		hm := binary.LittleEndian.Uint16(wcur[2:])
		um := uint32(hm)
		em := um >> 10 & 31
		var mw float32
		if em == 0 || em == 31 {
			mw = s4F16Decode(hm)
		} else {
			mw = math.Float32frombits(um>>15<<31 | (em+112)<<23 | um&0x3FF<<13)
		}
		qg := qcur[:32]
		qh := binary.LittleEndian.Uint32(wcur[4:])
		qhLo, qhHi := int32(uint16(qh)), int32(uint16(qh>>16))
		qv := archsimd.LoadInt8x16(int8View(wcur[8:24])).ExtendToInt16()
		nl := qv.And(c0F)
		nh := qv.And(cFF).ShiftAllRight(4)
		ql := archsimd.LoadInt8x16(qg[:16]).ExtendToInt16()
		qv2 := archsimd.LoadInt8x16(qg[16:32]).ExtendToInt16()
		sb := archsimd.BroadcastInt16x8(int16(qhLo)).Mul(pow16Lo).ShiftAllRight(15)
		code := nl.GetLo().Sub(sb.ShiftAllLeft(4))
		s := code.DotProductPairs(ql.GetLo())
		sb = archsimd.BroadcastInt16x8(int16(qhLo)).Mul(pow16Hi).ShiftAllRight(15)
		code = nl.GetHi().Sub(sb.ShiftAllLeft(4))
		s = s.Add(code.DotProductPairs(ql.GetHi()))
		sb = archsimd.BroadcastInt16x8(int16(qhHi)).Mul(pow16Lo).ShiftAllRight(15)
		code = nh.GetLo().Sub(sb.ShiftAllLeft(4))
		s = s.Add(code.DotProductPairs(qv2.GetLo()))
		sb = archsimd.BroadcastInt16x8(int16(qhHi)).Mul(pow16Hi).ShiftAllRight(15)
		code = nh.GetHi().Sub(sb.ShiftAllLeft(4))
		s = s.Add(code.DotProductPairs(qv2.GetHi()))
		w64 := s.ExtendToInt64()
		s2 := w64.GetLo().Add(w64.GetHi())
		sum := int32(s2.GetElem(0) + s2.GetElem(1))
		term := float32(float32(dw*xs[b])*float32(sum)) + float32(float32(mw*xs[b])*float32(asums[b]))
		acc.add(b, term)
		wcur = wcur[24:]
		qcur = qcur[32:]
	}
	return acc.sum()
}

// s4ServeArchQ4K serves native Q4_K weights with k8 activations. A stretch is
// a super-block of 256: sub-block sums scaled by their 6-bit scales, the
// offset sum from k8's running sums, and one F64 two-part scale step. Widths
// must be whole super-blocks.
func s4ServeArchQ4K(s S4Source) *s4Path {
	p := s.policy
	if !s4FastRounding(p) || s.plan.read != "q4_k" || s4MemKind(s.src) != "q4_k" || s.plan.act != "k8" ||
		!s4IsInt(p.Products) || !s4IsInt(p.Accumulator) || s.Cols()%256 != 0 {
		return nil
	}
	// An i8 products type saturates per element and an i16 accumulator cannot
	// hold the scaled sums; those use the reference.
	if !s4ExactCodes(s.plan.wMult, s.plan.xMult, p) || s4KindOf(p.Products) == kI8 {
		return nil
	}
	return &s4Path{name: "archsimd-q4k", fused: "read: Q4_K codes unpacked in registers; multiply+accumulate in i32 lanes with the sub-block scale step; one F64 two-part scale step per superblock; total",
		arith: s4ArithNote("products", s4KindOf(p.Products), "i32") + "; " + s4ArithNote("accumulator", s4KindOf(p.Accumulator), "i32") + "; scale f64: native; " + s4ArithNote("output", s4KindOf(p.Output), ""),
		prep:  s4ArchQ4KGEMM}
}

// s4ArchQ4KRow computes one output value from a weight row and a k8
// activation row. Per super-block: the eight sub-block sums scaled by their
// integer scales, the offset sum (sub-block minimum × activation code sum)
// and the F64 term main·scales − offset·scales; the terms total per order.
//
// Every integer step is exact in int32, so its order is free and saturation
// never occurs:
//   - activation codes are ±127, their 16-code sums ±2032, pairs ±4064;
//   - weight codes are 0..15; VPMADDUBSW pair sums ≤ 3810, and VPMADDWD by
//     the scale adds two of them, ≤ 7620 per lane;
//   - × a scale ≤ 63 gives ≤ 480,060 per lane, and ≤ 3,840,480 over eight
//     groups;
//   - eight offset products are ≤ 2,048,256.
func s4ArchQ4KRow(row []byte, aq []int8, xb []int16, dx []float64, t s4Tail) float32 {
	// The two-part term is F64 arithmetic here. The common output type has an
	// inline tail; others use the shared one.
	fused := t.ko == kF32
	m0F := archsimd.BroadcastUint8x32(0x0F)
	var p [8]float64
	var sum float64
	for s := 0; s < len(dx); s++ {
		w := row[s*144:][:144]
		hd := binary.LittleEndian.Uint16(w)
		ud, ed := uint32(hd), uint32(hd)>>10&31
		var d float64
		if ed == 0 || ed == 31 {
			d = float64(s4F16Decode(hd))
		} else {
			d = float64(math.Float32frombits(ud>>15<<31 | (ed+112)<<23 | ud&0x3FF<<13))
		}
		hdmin := binary.LittleEndian.Uint16(w[2:])
		udmin, edmin := uint32(hdmin), uint32(hdmin)>>10&31
		var dmin float64
		if edmin == 0 || edmin == 31 {
			dmin = float64(s4F16Decode(hdmin))
		} else {
			dmin = float64(math.Float32frombits(udmin>>15<<31 | (edmin+112)<<23 | udmin&0x3FF<<13))
		}
		q := aq[s*256:][:256]
		xbs := xb[s*16:][:16]
		dxs := dx[s]
		// Gather the scales and minimums: for j < 4 whole bytes q[j] and q[j+4]; for
		// j ≥ 4 the low nibble of q[j+4] plus the top two bits of q[j−4] (scale) or
		// q[j] (minimum), where q = w[4:16].
		sc0, mn0 := int32(w[4]&63), int32(w[8]&63)
		sc1, mn1 := int32(w[5]&63), int32(w[9]&63)
		sc2, mn2 := int32(w[6]&63), int32(w[10]&63)
		sc3, mn3 := int32(w[7]&63), int32(w[11]&63)
		sc4 := int32(w[12]&0xF) | int32(w[4]>>6)<<4
		mn4 := int32(w[12]>>4) | int32(w[8]>>6)<<4
		sc5 := int32(w[13]&0xF) | int32(w[5]>>6)<<4
		mn5 := int32(w[13]>>4) | int32(w[9]>>6)<<4
		sc6 := int32(w[14]&0xF) | int32(w[6]>>6)<<4
		mn6 := int32(w[14]>>4) | int32(w[10]>>6)<<4
		sc7 := int32(w[15]&0xF) | int32(w[7]>>6)<<4
		mn7 := int32(w[15]>>4) | int32(w[11]>>6)<<4
		// The eight sub-block sums, in four 32-byte chunks of two groups each (even
		// group in the low nibbles, odd in the high). VPMADDUBSW multiplies 32
		// unsigned codes by signed activation codes and adds pairs, and VPMADDWD by
		// the sub-block scale adds pairs of those.
		accM := archsimd.BroadcastInt32x8(0)
		{
			wv := archsimd.LoadUint8x32(w[16:48])
			lo, hi := wv.And(m0F), wv.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F)
			accM = accM.Add(archsimd.BroadcastInt16x16(int16(sc0)).DotProductPairs(lo.DotProductPairsSaturated(archsimd.LoadInt8x32(q[0:32]))))
			accM = accM.Add(archsimd.BroadcastInt16x16(int16(sc1)).DotProductPairs(hi.DotProductPairsSaturated(archsimd.LoadInt8x32(q[32:64]))))
		}
		{
			wv := archsimd.LoadUint8x32(w[48:80])
			lo, hi := wv.And(m0F), wv.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F)
			accM = accM.Add(archsimd.BroadcastInt16x16(int16(sc2)).DotProductPairs(lo.DotProductPairsSaturated(archsimd.LoadInt8x32(q[64:96]))))
			accM = accM.Add(archsimd.BroadcastInt16x16(int16(sc3)).DotProductPairs(hi.DotProductPairsSaturated(archsimd.LoadInt8x32(q[96:128]))))
		}
		{
			wv := archsimd.LoadUint8x32(w[80:112])
			lo, hi := wv.And(m0F), wv.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F)
			accM = accM.Add(archsimd.BroadcastInt16x16(int16(sc4)).DotProductPairs(lo.DotProductPairsSaturated(archsimd.LoadInt8x32(q[128:160]))))
			accM = accM.Add(archsimd.BroadcastInt16x16(int16(sc5)).DotProductPairs(hi.DotProductPairsSaturated(archsimd.LoadInt8x32(q[160:192]))))
		}
		{
			wv := archsimd.LoadUint8x32(w[112:144])
			lo, hi := wv.And(m0F), wv.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F)
			accM = accM.Add(archsimd.BroadcastInt16x16(int16(sc6)).DotProductPairs(lo.DotProductPairsSaturated(archsimd.LoadInt8x32(q[192:224]))))
			accM = accM.Add(archsimd.BroadcastInt16x16(int16(sc7)).DotProductPairs(hi.DotProductPairsSaturated(archsimd.LoadInt8x32(q[224:256]))))
		}
		main := int64(reduceInReg(accM))
		// offset sum: minimum × the sub-block's activation code sum
		offs := int64(mn0)*(int64(xbs[0])+int64(xbs[1])) + int64(mn1)*(int64(xbs[2])+int64(xbs[3])) +
			int64(mn2)*(int64(xbs[4])+int64(xbs[5])) + int64(mn3)*(int64(xbs[6])+int64(xbs[7])) +
			int64(mn4)*(int64(xbs[8])+int64(xbs[9])) + int64(mn5)*(int64(xbs[10])+int64(xbs[11])) +
			int64(mn6)*(int64(xbs[12])+int64(xbs[13])) + int64(mn7)*(int64(xbs[14])+int64(xbs[15]))
		// the two-part term
		mainPart := (d * dxs) * float64(main)
		part := (dmin * dxs) * float64(offs)
		v := mainPart - part
		if fused {
			w32 := float32(v)
			if !t.lanes {
				sum = float64(float32(sum) + w32)
			} else {
				p[s%8] = float64(float32(p[s%8]) + w32)
			}
			continue
		}
		wire := s4WireRNE(v, t.ko)
		if !t.lanes {
			sum = s4AddRNE(sum, wire, t.ko)
		} else {
			p[s%8] = s4AddRNE(p[s%8], wire, t.ko)
		}
	}
	if t.lanes {
		if fused {
			l := (float32(p[0]) + float32(p[1])) + (float32(p[2]) + float32(p[3]))
			h := (float32(p[4]) + float32(p[5])) + (float32(p[6]) + float32(p[7]))
			sum = float64(l + h)
		} else {
			sum = s4AddRNE(s4AddRNE(s4AddRNE(p[0], p[1], t.ko), s4AddRNE(p[2], p[3], t.ko), t.ko),
				s4AddRNE(s4AddRNE(p[4], p[5], t.ko), s4AddRNE(p[6], p[7], t.ko), t.ko), t.ko)
		}
	}
	if fused {
		return float32(sum)
	}
	return t.out(sum, t.ko)
}

// q4IdxS[k] is the byte shuffle that broadcasts the 16-bit lane k of a
// vector of eight scales (the same eight in both 128-bit lanes) to all 16
// lanes: bytes 2k, 2k+1 repeated.
var q4IdxS = [8][32]int8{
	{0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1},
	{2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3},
	{4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5},
	{6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7},
	{8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9},
	{10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11},
	{12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13},
	{14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15},
}

// s4ArchQ4KRow4 is s4ArchQ4KRow for four weight rows on one activation row,
// for the default order and F32 output. The activation loads once, the rows'
// dot products interleave, and the per-super-block work is one operation
// across the four rows, lane r for row r:
//   - scales and minimums unpack as three 32-bit words;
//   - the offset sums are one VPMADDWD of the minimums by the activation's
//     pair sums (xp), exact in int32;
//   - the two F16 scales decode as vectors, falling back to s4F16Decode when
//     any of them has an extreme exponent;
//   - the F64 term runs with separate multiply and subtract (no FMA), narrows
//     to F32 and adds to the running total in super-block order.
//
// Each lane performs s4ArchQ4KRow's operations in order, so the bits are the
// same.
func s4ArchQ4KRow4(r0, r1, r2, r3 []byte, aq []int8, xb []int16, dx []float64) (y0, y1, y2, y3 float32) {
	m0F := archsimd.BroadcastUint8x32(0x0F)
	var q4Idx [8]archsimd.Int8x32
	for k := range q4Idx {
		q4Idx[k] = archsimd.LoadInt8x32(q4IdxS[k][:])
	}
	zero4 := archsimd.BroadcastInt32x4(0)
	expM := archsimd.BroadcastInt32x4(0x7c00)
	body := archsimd.BroadcastInt32x4(0x7fff)
	signM := archsimd.BroadcastInt32x4(0x8000)
	rebias := archsimd.BroadcastInt32x4(112 << 23)
	var sum4 archsimd.Float32x4
	for s := 0; s < len(dx); s++ {
		q := (*[256]int8)(aq[s*256:])
		xbs := xb[s*16:][:16]
		a0 := archsimd.LoadInt8x32Array((*[32]int8)(q[0:]))
		a1 := archsimd.LoadInt8x32Array((*[32]int8)(q[32:]))
		a2 := archsimd.LoadInt8x32Array((*[32]int8)(q[64:]))
		a3 := archsimd.LoadInt8x32Array((*[32]int8)(q[96:]))
		a4 := archsimd.LoadInt8x32Array((*[32]int8)(q[128:]))
		a5 := archsimd.LoadInt8x32Array((*[32]int8)(q[160:]))
		a6 := archsimd.LoadInt8x32Array((*[32]int8)(q[192:]))
		a7 := archsimd.LoadInt8x32Array((*[32]int8)(q[224:]))
		xp := archsimd.LoadInt16x8(xbs[0:8]).ConcatAddPairs(archsimd.LoadInt16x8(xbs[8:16]))
		xp16 := archsimd.BroadcastInt16x16(0).SetLo(xp).SetHi(xp)
		w0 := (*[144]byte)(r0[s*144:])
		pa0, pb0, pc0 := binary.LittleEndian.Uint32(w0[4:]), binary.LittleEndian.Uint32(w0[8:]), binary.LittleEndian.Uint32(w0[12:])
		sc03_0 := pa0 & 0x3F3F3F3F
		mn03_0 := pb0 & 0x3F3F3F3F
		sc47_0 := pc0&0x0F0F0F0F | (pa0>>6&0x03030303)<<4
		mn47_0 := pc0>>4&0x0F0F0F0F | (pb0>>6&0x03030303)<<4
		accM0 := archsimd.BroadcastInt32x8(0)
		sv0 := archsimd.BroadcastUint64x2(uint64(sc03_0) | uint64(sc47_0)<<32).AsInt8x16().ExtendToInt16().AsInt8x32()
		w1 := (*[144]byte)(r1[s*144:])
		pa1, pb1, pc1 := binary.LittleEndian.Uint32(w1[4:]), binary.LittleEndian.Uint32(w1[8:]), binary.LittleEndian.Uint32(w1[12:])
		sc03_1 := pa1 & 0x3F3F3F3F
		mn03_1 := pb1 & 0x3F3F3F3F
		sc47_1 := pc1&0x0F0F0F0F | (pa1>>6&0x03030303)<<4
		mn47_1 := pc1>>4&0x0F0F0F0F | (pb1>>6&0x03030303)<<4
		accM1 := archsimd.BroadcastInt32x8(0)
		sv1 := archsimd.BroadcastUint64x2(uint64(sc03_1) | uint64(sc47_1)<<32).AsInt8x16().ExtendToInt16().AsInt8x32()
		w2 := (*[144]byte)(r2[s*144:])
		pa2, pb2, pc2 := binary.LittleEndian.Uint32(w2[4:]), binary.LittleEndian.Uint32(w2[8:]), binary.LittleEndian.Uint32(w2[12:])
		sc03_2 := pa2 & 0x3F3F3F3F
		mn03_2 := pb2 & 0x3F3F3F3F
		sc47_2 := pc2&0x0F0F0F0F | (pa2>>6&0x03030303)<<4
		mn47_2 := pc2>>4&0x0F0F0F0F | (pb2>>6&0x03030303)<<4
		accM2 := archsimd.BroadcastInt32x8(0)
		sv2 := archsimd.BroadcastUint64x2(uint64(sc03_2) | uint64(sc47_2)<<32).AsInt8x16().ExtendToInt16().AsInt8x32()
		w3 := (*[144]byte)(r3[s*144:])
		pa3, pb3, pc3 := binary.LittleEndian.Uint32(w3[4:]), binary.LittleEndian.Uint32(w3[8:]), binary.LittleEndian.Uint32(w3[12:])
		sc03_3 := pa3 & 0x3F3F3F3F
		mn03_3 := pb3 & 0x3F3F3F3F
		sc47_3 := pc3&0x0F0F0F0F | (pa3>>6&0x03030303)<<4
		mn47_3 := pc3>>4&0x0F0F0F0F | (pb3>>6&0x03030303)<<4
		accM3 := archsimd.BroadcastInt32x8(0)
		sv3 := archsimd.BroadcastUint64x2(uint64(sc03_3) | uint64(sc47_3)<<32).AsInt8x16().ExtendToInt16().AsInt8x32()
		{
			wv := archsimd.LoadUint8x32Array((*[32]uint8)(w0[16:]))
			lo, hi := wv.And(m0F), wv.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F)
			accM0 = accM0.Add(sv0.PermuteOrZeroGrouped(q4Idx[0]).AsInt16x16().DotProductPairs(lo.DotProductPairsSaturated(a0)))
			accM0 = accM0.Add(sv0.PermuteOrZeroGrouped(q4Idx[1]).AsInt16x16().DotProductPairs(hi.DotProductPairsSaturated(a1)))
		}
		{
			wv := archsimd.LoadUint8x32Array((*[32]uint8)(w1[16:]))
			lo, hi := wv.And(m0F), wv.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F)
			accM1 = accM1.Add(sv1.PermuteOrZeroGrouped(q4Idx[0]).AsInt16x16().DotProductPairs(lo.DotProductPairsSaturated(a0)))
			accM1 = accM1.Add(sv1.PermuteOrZeroGrouped(q4Idx[1]).AsInt16x16().DotProductPairs(hi.DotProductPairsSaturated(a1)))
		}
		{
			wv := archsimd.LoadUint8x32Array((*[32]uint8)(w2[16:]))
			lo, hi := wv.And(m0F), wv.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F)
			accM2 = accM2.Add(sv2.PermuteOrZeroGrouped(q4Idx[0]).AsInt16x16().DotProductPairs(lo.DotProductPairsSaturated(a0)))
			accM2 = accM2.Add(sv2.PermuteOrZeroGrouped(q4Idx[1]).AsInt16x16().DotProductPairs(hi.DotProductPairsSaturated(a1)))
		}
		{
			wv := archsimd.LoadUint8x32Array((*[32]uint8)(w3[16:]))
			lo, hi := wv.And(m0F), wv.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F)
			accM3 = accM3.Add(sv3.PermuteOrZeroGrouped(q4Idx[0]).AsInt16x16().DotProductPairs(lo.DotProductPairsSaturated(a0)))
			accM3 = accM3.Add(sv3.PermuteOrZeroGrouped(q4Idx[1]).AsInt16x16().DotProductPairs(hi.DotProductPairsSaturated(a1)))
		}
		{
			wv := archsimd.LoadUint8x32Array((*[32]uint8)(w0[48:]))
			lo, hi := wv.And(m0F), wv.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F)
			accM0 = accM0.Add(sv0.PermuteOrZeroGrouped(q4Idx[2]).AsInt16x16().DotProductPairs(lo.DotProductPairsSaturated(a2)))
			accM0 = accM0.Add(sv0.PermuteOrZeroGrouped(q4Idx[3]).AsInt16x16().DotProductPairs(hi.DotProductPairsSaturated(a3)))
		}
		{
			wv := archsimd.LoadUint8x32Array((*[32]uint8)(w1[48:]))
			lo, hi := wv.And(m0F), wv.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F)
			accM1 = accM1.Add(sv1.PermuteOrZeroGrouped(q4Idx[2]).AsInt16x16().DotProductPairs(lo.DotProductPairsSaturated(a2)))
			accM1 = accM1.Add(sv1.PermuteOrZeroGrouped(q4Idx[3]).AsInt16x16().DotProductPairs(hi.DotProductPairsSaturated(a3)))
		}
		{
			wv := archsimd.LoadUint8x32Array((*[32]uint8)(w2[48:]))
			lo, hi := wv.And(m0F), wv.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F)
			accM2 = accM2.Add(sv2.PermuteOrZeroGrouped(q4Idx[2]).AsInt16x16().DotProductPairs(lo.DotProductPairsSaturated(a2)))
			accM2 = accM2.Add(sv2.PermuteOrZeroGrouped(q4Idx[3]).AsInt16x16().DotProductPairs(hi.DotProductPairsSaturated(a3)))
		}
		{
			wv := archsimd.LoadUint8x32Array((*[32]uint8)(w3[48:]))
			lo, hi := wv.And(m0F), wv.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F)
			accM3 = accM3.Add(sv3.PermuteOrZeroGrouped(q4Idx[2]).AsInt16x16().DotProductPairs(lo.DotProductPairsSaturated(a2)))
			accM3 = accM3.Add(sv3.PermuteOrZeroGrouped(q4Idx[3]).AsInt16x16().DotProductPairs(hi.DotProductPairsSaturated(a3)))
		}
		{
			wv := archsimd.LoadUint8x32Array((*[32]uint8)(w0[80:]))
			lo, hi := wv.And(m0F), wv.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F)
			accM0 = accM0.Add(sv0.PermuteOrZeroGrouped(q4Idx[4]).AsInt16x16().DotProductPairs(lo.DotProductPairsSaturated(a4)))
			accM0 = accM0.Add(sv0.PermuteOrZeroGrouped(q4Idx[5]).AsInt16x16().DotProductPairs(hi.DotProductPairsSaturated(a5)))
		}
		{
			wv := archsimd.LoadUint8x32Array((*[32]uint8)(w1[80:]))
			lo, hi := wv.And(m0F), wv.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F)
			accM1 = accM1.Add(sv1.PermuteOrZeroGrouped(q4Idx[4]).AsInt16x16().DotProductPairs(lo.DotProductPairsSaturated(a4)))
			accM1 = accM1.Add(sv1.PermuteOrZeroGrouped(q4Idx[5]).AsInt16x16().DotProductPairs(hi.DotProductPairsSaturated(a5)))
		}
		{
			wv := archsimd.LoadUint8x32Array((*[32]uint8)(w2[80:]))
			lo, hi := wv.And(m0F), wv.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F)
			accM2 = accM2.Add(sv2.PermuteOrZeroGrouped(q4Idx[4]).AsInt16x16().DotProductPairs(lo.DotProductPairsSaturated(a4)))
			accM2 = accM2.Add(sv2.PermuteOrZeroGrouped(q4Idx[5]).AsInt16x16().DotProductPairs(hi.DotProductPairsSaturated(a5)))
		}
		{
			wv := archsimd.LoadUint8x32Array((*[32]uint8)(w3[80:]))
			lo, hi := wv.And(m0F), wv.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F)
			accM3 = accM3.Add(sv3.PermuteOrZeroGrouped(q4Idx[4]).AsInt16x16().DotProductPairs(lo.DotProductPairsSaturated(a4)))
			accM3 = accM3.Add(sv3.PermuteOrZeroGrouped(q4Idx[5]).AsInt16x16().DotProductPairs(hi.DotProductPairsSaturated(a5)))
		}
		{
			wv := archsimd.LoadUint8x32Array((*[32]uint8)(w0[112:]))
			lo, hi := wv.And(m0F), wv.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F)
			accM0 = accM0.Add(sv0.PermuteOrZeroGrouped(q4Idx[6]).AsInt16x16().DotProductPairs(lo.DotProductPairsSaturated(a6)))
			accM0 = accM0.Add(sv0.PermuteOrZeroGrouped(q4Idx[7]).AsInt16x16().DotProductPairs(hi.DotProductPairsSaturated(a7)))
		}
		{
			wv := archsimd.LoadUint8x32Array((*[32]uint8)(w1[112:]))
			lo, hi := wv.And(m0F), wv.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F)
			accM1 = accM1.Add(sv1.PermuteOrZeroGrouped(q4Idx[6]).AsInt16x16().DotProductPairs(lo.DotProductPairsSaturated(a6)))
			accM1 = accM1.Add(sv1.PermuteOrZeroGrouped(q4Idx[7]).AsInt16x16().DotProductPairs(hi.DotProductPairsSaturated(a7)))
		}
		{
			wv := archsimd.LoadUint8x32Array((*[32]uint8)(w2[112:]))
			lo, hi := wv.And(m0F), wv.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F)
			accM2 = accM2.Add(sv2.PermuteOrZeroGrouped(q4Idx[6]).AsInt16x16().DotProductPairs(lo.DotProductPairsSaturated(a6)))
			accM2 = accM2.Add(sv2.PermuteOrZeroGrouped(q4Idx[7]).AsInt16x16().DotProductPairs(hi.DotProductPairsSaturated(a7)))
		}
		{
			wv := archsimd.LoadUint8x32Array((*[32]uint8)(w3[112:]))
			lo, hi := wv.And(m0F), wv.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F)
			accM3 = accM3.Add(sv3.PermuteOrZeroGrouped(q4Idx[6]).AsInt16x16().DotProductPairs(lo.DotProductPairsSaturated(a6)))
			accM3 = accM3.Add(sv3.PermuteOrZeroGrouped(q4Idx[7]).AsInt16x16().DotProductPairs(hi.DotProductPairsSaturated(a7)))
		}
		mains := s4Sum4(accM0, accM1, accM2, accM3)
		mA := archsimd.BroadcastUint64x2(uint64(mn03_0)|uint64(mn47_0)<<32).SetElem(1, uint64(mn03_2)|uint64(mn47_2)<<32)
		mB := archsimd.BroadcastUint64x2(uint64(mn03_1)|uint64(mn47_1)<<32).SetElem(1, uint64(mn03_3)|uint64(mn47_3)<<32)
		offY := mA.AsInt8x16().ExtendToInt16().DotProductPairs(xp16).ConcatAddPairsGrouped(mB.AsInt8x16().ExtendToInt16().DotProductPairs(xp16))
		offs := offY.GetLo().ConcatAddPairs(offY.GetHi())
		dq := archsimd.BroadcastUint32x4(uint32(binary.LittleEndian.Uint16(w0[:]))).SetElem(1, uint32(binary.LittleEndian.Uint16(w1[:]))).
			SetElem(2, uint32(binary.LittleEndian.Uint16(w2[:]))).SetElem(3, uint32(binary.LittleEndian.Uint16(w3[:]))).AsInt32x4()
		mq := archsimd.BroadcastUint32x4(uint32(binary.LittleEndian.Uint16(w0[2:]))).SetElem(1, uint32(binary.LittleEndian.Uint16(w1[2:]))).
			SetElem(2, uint32(binary.LittleEndian.Uint16(w2[2:]))).SetElem(3, uint32(binary.LittleEndian.Uint16(w3[2:]))).AsInt32x4()
		de, me := dq.And(expM), mq.And(expM)
		var d4, dm4 archsimd.Float64x4
		if de.Equal(zero4).Or(de.Equal(expM)).Or(me.Equal(zero4)).Or(me.Equal(expM)).ToBits() != 0 {
			d4 = archsimd.LoadFloat64x4Array(&[4]float64{float64(s4F16Decode(binary.LittleEndian.Uint16(w0[:]))), float64(s4F16Decode(binary.LittleEndian.Uint16(w1[:]))),
				float64(s4F16Decode(binary.LittleEndian.Uint16(w2[:]))), float64(s4F16Decode(binary.LittleEndian.Uint16(w3[:])))})
			dm4 = archsimd.LoadFloat64x4Array(&[4]float64{float64(s4F16Decode(binary.LittleEndian.Uint16(w0[2:]))), float64(s4F16Decode(binary.LittleEndian.Uint16(w1[2:]))),
				float64(s4F16Decode(binary.LittleEndian.Uint16(w2[2:]))), float64(s4F16Decode(binary.LittleEndian.Uint16(w3[2:])))})
		} else {
			d4 = dq.And(body).ShiftAllLeft(13).Add(rebias).Or(dq.And(signM).ShiftAllLeft(16)).AsFloat32x4().ConvertToFloat64()
			dm4 = mq.And(body).ShiftAllLeft(13).Add(rebias).Or(mq.And(signM).ShiftAllLeft(16)).AsFloat32x4().ConvertToFloat64()
		}
		dxv := archsimd.BroadcastFloat64x4(dx[s])
		mainPart := d4.Mul(dxv).Mul(mains.ConvertToFloat64())
		part := dm4.Mul(dxv).Mul(offs.ConvertToFloat64())
		sum4 = sum4.Add(mainPart.Sub(part).ConvertToFloat32())
	}
	var out [4]float32
	sum4.Store(out[:])
	return out[0], out[1], out[2], out[3]
}

func s4ArchQ4KGEMM(p *Pool, s S4Source, x, y []float32, batch int, tag int) (*s4Job, error) {
	acts, err := s4ActRows(s, x, batch)
	if err != nil {
		return nil, err
	}
	n := s.Cols()
	ns := n / 256
	aq := make([]int8, batch*n)
	xb := make([]int16, batch*ns*16)
	dx := make([]float64, batch*ns)
	for j, a := range acts {
		copy(aq[j*n:], a.k8c)
		for b := 0; b < ns; b++ {
			dx[j*ns+b] = float64(a.k8d[b])
			copy(xb[j*ns*16+b*16:], a.k8s[b*16:(b+1)*16])
		}
	}
	t := newS4Tail(s.policy, s.plan.wMult)
	v := s.src.(QuantView)
	span := v.rowSpan()
	nan := newS4NaNRows(s, x, batch)
	var errs s4Errs
	job := &s4Job{errs: &errs}
	if batch > 1 {
		// Batched: each super-block's codes unpack once and the activations widen
		// once per call, leaving only the dot products per activation row. batch 1
		// uses the row kernel, which is faster than going through a buffer.
		fused := t.ko == kF32
		fast4 := fused && !t.lanes // four-row groups serve the default order and output
		aqw := make([]int16, batch*n)
		for j := 0; j < batch; j++ {
			src, dst := aq[j*n:(j+1)*n], aqw[j*n:(j+1)*n]
			i := 0
			for ; i+32 <= n; i += 32 {
				wv := archsimd.LoadInt8x32(src[i : i+32])
				wv.GetLo().ExtendToInt16().Store(dst[i : i+16])
				wv.GetHi().ExtendToInt16().Store(dst[i+16 : i+32])
			}
			for ; i < n; i++ {
				dst[i] = int16(src[i])
			}
		}
		c0F := archsimd.BroadcastInt16x16(0x0F)
		cFF := archsimd.BroadcastInt16x16(0xFF)
		job.rows = func(start, end int) {
			accs := make([]float64, batch*8)
			acc32 := make([]float32, batch) // the 4-row groups' F32 accumulators
			var codes [256]int16
			var scs, mns [8]int32
			for r := start; r < end; r++ {
				row := v.bytes[r*span : (r+1)*span]
				for i := range accs {
					accs[i] = 0
				}
				clear(acc32)
				for s := 0; s < ns; s++ {
					w := row[s*144:][:144]
					hd := binary.LittleEndian.Uint16(w)
					ud, ed := uint32(hd), uint32(hd)>>10&31
					var d float64
					if ed == 0 || ed == 31 {
						d = float64(s4F16Decode(hd))
					} else {
						d = float64(math.Float32frombits(ud>>15<<31 | (ed+112)<<23 | ud&0x3FF<<13))
					}
					hdmin := binary.LittleEndian.Uint16(w[2:])
					udmin, edmin := uint32(hdmin), uint32(hdmin)>>10&31
					var dmin float64
					if edmin == 0 || edmin == 31 {
						dmin = float64(s4F16Decode(hdmin))
					} else {
						dmin = float64(math.Float32frombits(udmin>>15<<31 | (edmin+112)<<23 | udmin&0x3FF<<13))
					}
					// gather the scales and minimums, as in s4ArchQ4KRow
					scs[0], mns[0] = int32(w[4]&63), int32(w[8]&63)
					scs[1], mns[1] = int32(w[5]&63), int32(w[9]&63)
					scs[2], mns[2] = int32(w[6]&63), int32(w[10]&63)
					scs[3], mns[3] = int32(w[7]&63), int32(w[11]&63)
					scs[4] = int32(w[12]&0xF) | int32(w[4]>>6)<<4
					mns[4] = int32(w[12]>>4) | int32(w[8]>>6)<<4
					scs[5] = int32(w[13]&0xF) | int32(w[5]>>6)<<4
					mns[5] = int32(w[13]>>4) | int32(w[9]>>6)<<4
					scs[6] = int32(w[14]&0xF) | int32(w[6]>>6)<<4
					mns[6] = int32(w[14]>>4) | int32(w[10]>>6)<<4
					scs[7] = int32(w[15]&0xF) | int32(w[7]>>6)<<4
					mns[7] = int32(w[15]>>4) | int32(w[11]>>6)<<4
					// Unpack the codes once, each multiplied by its sub-block scale as it is
					// stored (≤ 945, exact in int16).
					for c := 0; c < 4; c++ {
						wv := archsimd.LoadInt8x32(int8View(w[16+c*32 : 16+c*32+32]))
						cl, ch := wv.GetLo().ExtendToInt16(), wv.GetHi().ExtendToInt16()
						cl.And(c0F).Mul(archsimd.BroadcastInt16x16(int16(scs[2*c]))).Store(codes[c*64 : c*64+16])
						ch.And(c0F).Mul(archsimd.BroadcastInt16x16(int16(scs[2*c]))).Store(codes[c*64+16 : c*64+32])
						cl.And(cFF).ShiftAllRight(4).Mul(archsimd.BroadcastInt16x16(int16(scs[2*c+1]))).Store(codes[c*64+32 : c*64+48])
						ch.And(cFF).ShiftAllRight(4).Mul(archsimd.BroadcastInt16x16(int16(scs[2*c+1]))).Store(codes[c*64+48 : c*64+64])
					}
					j := 0
					if fast4 {
						// Four activation rows share each code load; their dot and offset sums reduce
						// through one tree, and the F64 term and F32 running sum are 4-lane
						// operations. Each lane performs the scalar loop's operations below, without
						// FMA. The int32 sums and their conversion to F64 are exact.
						var mx [16]int16
						for i := 0; i < 8; i++ {
							mx[2*i], mx[2*i+1] = int16(mns[i]), int16(mns[i])
						}
						mnv := archsimd.LoadInt16x16Array(&mx)
						dv, dminv := archsimd.BroadcastFloat64x4(d), archsimd.BroadcastFloat64x4(dmin)
						for ; j+4 <= batch; j += 4 {
							q0 := aqw[j*n+s*256:][:256]
							q1 := aqw[(j+1)*n+s*256:][:256]
							q2 := aqw[(j+2)*n+s*256:][:256]
							q3 := aqw[(j+3)*n+s*256:][:256]
							a0, a1, a2, a3 := s4Dots4x256(codes[:], q0, q1, q2, q3)
							// the offset sums: mns pairs against the rows' 16 sums
							xo := (j*ns + s) * 16
							o0 := mnv.DotProductPairs(archsimd.LoadInt16x16(xb[xo : xo+16]))
							o1 := mnv.DotProductPairs(archsimd.LoadInt16x16(xb[xo+ns*16 : xo+ns*16+16]))
							o2 := mnv.DotProductPairs(archsimd.LoadInt16x16(xb[xo+2*ns*16 : xo+2*ns*16+16]))
							o3 := mnv.DotProductPairs(archsimd.LoadInt16x16(xb[xo+3*ns*16 : xo+3*ns*16+16]))
							mainV := s4Sum4(a0, a1, a2, a3)
							offsV := s4Sum4(o0, o1, o2, o3)
							dxa := [4]float64{dx[j*ns+s], dx[(j+1)*ns+s], dx[(j+2)*ns+s], dx[(j+3)*ns+s]}
							dxv := archsimd.LoadFloat64x4Array(&dxa)
							mainPart := dv.Mul(dxv).Mul(mainV.ConvertToFloat64())
							part := dminv.Mul(dxv).Mul(offsV.ConvertToFloat64())
							w32 := mainPart.Sub(part).ConvertToFloat32()
							archsimd.LoadFloat32x4(acc32[j : j+4]).Add(w32).Store(acc32[j : j+4])
						}
					}
					for ; j < batch; j++ {
						q := aqw[j*n+s*256:][:256]
						accM := archsimd.BroadcastInt32x8(0)
						// Unrolled with constant offsets, to keep pointers out of the stack.
						accM = accM.Add(archsimd.LoadInt16x16(codes[0:16]).DotProductPairs(archsimd.LoadInt16x16(q[0:16])).
							Add(archsimd.LoadInt16x16(codes[16:32]).DotProductPairs(archsimd.LoadInt16x16(q[16:32]))))
						accM = accM.Add(archsimd.LoadInt16x16(codes[32:48]).DotProductPairs(archsimd.LoadInt16x16(q[32:48])).
							Add(archsimd.LoadInt16x16(codes[48:64]).DotProductPairs(archsimd.LoadInt16x16(q[48:64]))))
						accM = accM.Add(archsimd.LoadInt16x16(codes[64:80]).DotProductPairs(archsimd.LoadInt16x16(q[64:80])).
							Add(archsimd.LoadInt16x16(codes[80:96]).DotProductPairs(archsimd.LoadInt16x16(q[80:96]))))
						accM = accM.Add(archsimd.LoadInt16x16(codes[96:112]).DotProductPairs(archsimd.LoadInt16x16(q[96:112])).
							Add(archsimd.LoadInt16x16(codes[112:128]).DotProductPairs(archsimd.LoadInt16x16(q[112:128]))))
						accM = accM.Add(archsimd.LoadInt16x16(codes[128:144]).DotProductPairs(archsimd.LoadInt16x16(q[128:144])).
							Add(archsimd.LoadInt16x16(codes[144:160]).DotProductPairs(archsimd.LoadInt16x16(q[144:160]))))
						accM = accM.Add(archsimd.LoadInt16x16(codes[160:176]).DotProductPairs(archsimd.LoadInt16x16(q[160:176])).
							Add(archsimd.LoadInt16x16(codes[176:192]).DotProductPairs(archsimd.LoadInt16x16(q[176:192]))))
						accM = accM.Add(archsimd.LoadInt16x16(codes[192:208]).DotProductPairs(archsimd.LoadInt16x16(q[192:208])).
							Add(archsimd.LoadInt16x16(codes[208:224]).DotProductPairs(archsimd.LoadInt16x16(q[208:224]))))
						accM = accM.Add(archsimd.LoadInt16x16(codes[224:240]).DotProductPairs(archsimd.LoadInt16x16(q[224:240])).
							Add(archsimd.LoadInt16x16(codes[240:256]).DotProductPairs(archsimd.LoadInt16x16(q[240:256]))))
						main := int64(reduceInReg(accM))
						xbj := xb[j*ns*16+s*16 : j*ns*16+s*16+16]
						offs := int64(mns[0])*(int64(xbj[0])+int64(xbj[1])) + int64(mns[1])*(int64(xbj[2])+int64(xbj[3])) +
							int64(mns[2])*(int64(xbj[4])+int64(xbj[5])) + int64(mns[3])*(int64(xbj[6])+int64(xbj[7])) +
							int64(mns[4])*(int64(xbj[8])+int64(xbj[9])) + int64(mns[5])*(int64(xbj[10])+int64(xbj[11])) +
							int64(mns[6])*(int64(xbj[12])+int64(xbj[13])) + int64(mns[7])*(int64(xbj[14])+int64(xbj[15]))
						// the two-part term
						mainPart := (d * dx[j*ns+s]) * float64(main)
						part := (dmin * dx[j*ns+s]) * float64(offs)
						vv := mainPart - part
						if fused {
							w32 := float32(vv)
							if !t.lanes {
								accs[j*8] = float64(float32(accs[j*8]) + w32)
							} else {
								accs[j*8+s%8] = float64(float32(accs[j*8+s%8]) + w32)
							}
							continue
						}
						wire := s4WireRNE(vv, t.ko)
						if !t.lanes {
							accs[j*8] = s4AddRNE(accs[j*8], wire, t.ko)
						} else {
							accs[j*8+s%8] = s4AddRNE(accs[j*8+s%8], wire, t.ko)
						}
					}
				}
				for j := 0; j < batch; j++ {
					if fast4 && j < batch&^3 {
						y[r*batch+j] = acc32[j]
						continue
					}
					a := accs[j*8 : j*8+8]
					if t.lanes {
						if fused {
							l := (float32(a[0]) + float32(a[1])) + (float32(a[2]) + float32(a[3]))
							h := (float32(a[4]) + float32(a[5])) + (float32(a[6]) + float32(a[7]))
							y[r*batch+j] = float32(float64(l + h))
						} else {
							y[r*batch+j] = t.out(s4AddRNE(s4AddRNE(s4AddRNE(a[0], a[1], t.ko), s4AddRNE(a[2], a[3], t.ko), t.ko),
								s4AddRNE(s4AddRNE(a[4], a[5], t.ko), s4AddRNE(a[6], a[7], t.ko), t.ko), t.ko), t.ko)
						}
					} else {
						if fused {
							y[r*batch+j] = float32(a[0])
						} else {
							y[r*batch+j] = t.out(a[0], t.ko)
						}
					}
				}
				if err := nan.fix(r, y); err != nil {
					errs.set(r, err)
					return
				}
			}
		}
		return job, nil
	}
	// batch 1: four weight rows per call where the order and output allow, the
	// row kernel for the rest.
	group4 := t.ko == kF32 && !t.lanes
	job.rows = func(start, end int) {
		r := start
		if group4 {
			for ; r+4 <= end; r += 4 {
				y[r], y[r+1], y[r+2], y[r+3] = s4Q4KRow4(v.bytes[r*span:(r+1)*span], v.bytes[(r+1)*span:(r+2)*span],
					v.bytes[(r+2)*span:(r+3)*span], v.bytes[(r+3)*span:(r+4)*span], aq, xb, dx)
				for k := r; k < r+4; k++ {
					if err := nan.fix(k, y); err != nil {
						errs.set(k, err)
						return
					}
				}
			}
		}
		for ; r < end; r++ {
			row := v.bytes[r*span : (r+1)*span]
			for j := 0; j < batch; j++ {
				y[r*batch+j] = s4ArchQ4KRow(row, aq[j*n:], xb[j*ns*16:(j+1)*ns*16], dx[j*ns:(j+1)*ns], t)
			}
			if err := nan.fix(r, y); err != nil {
				errs.set(r, err)
				return
			}
		}
	}
	return job, nil
}

// s4ServeArchQ6K serves native Q6_K weights with k8 activations: super-blocks
// of 256 with 16 sub-blocks, each with a signed scale and no minimum. Widths
// must be whole super-blocks.
func s4ServeArchQ6K(s S4Source) *s4Path {
	p := s.policy
	if !s4FastRounding(p) || s.plan.read != "q6_k" || s4MemKind(s.src) != "q6_k" || s.plan.act != "k8" ||
		!s4IsInt(p.Products) || !s4IsInt(p.Accumulator) || s.Cols()%256 != 0 {
		return nil
	}
	// An i8 products type cannot hold the activation codes and an i16 accumulator
	// cannot hold the scaled sums; those use the reference.
	if !s4ExactCodes(s.plan.wMult, s.plan.xMult, p) {
		return nil
	}
	return &s4Path{name: "archsimd-q6k", fused: "read: Q6_K codes unpacked in registers; multiply+accumulate in i32 lanes with the sub-block scale step; one F64 scale step per superblock; total",
		arith: s4ArithNote("products", s4KindOf(p.Products), "i32") + "; " + s4ArithNote("accumulator", s4KindOf(p.Accumulator), "i32") + "; scale f64: native; " + s4ArithNote("output", s4KindOf(p.Output), ""),
		prep:  s4ArchQ6KGEMM}
}

// s4ArchQ6KRow computes one output value from a weight row and a k8
// activation row: per super-block, the 16 sub-block sums of codes ((nibble |
// two high bits) − 32) scaled by their signed scales, then the F64 scale
// step.
//
// Layout: the four 32-byte chunks pair quadrants {0,2}, {1,3}, {4,6}, {5,7},
// the lower in the low nibbles; both quadrants' high bits share the 32 bytes
// at 128+(c/2)·32, read at shift 2·(c%2) and 2·(c%2)+4; the scales are at
// w[192+i].
//
// Every integer step is exact in int32: products ≤ 4,064, a pair ≤ 8,128, ×
// a scale of at most 128 gives ≤ 1,040,384, and ≤ 16,646,144 over all 16.
func s4ArchQ6KRow(row []byte, aq []int8, dx []float64, t s4Tail) float32 {
	// The scale step is F64 on this kernel.
	fused := t.ko == kF32
	c0F := archsimd.BroadcastInt16x16(0x0F)
	cFF := archsimd.BroadcastInt16x16(0xFF)
	mask3 := archsimd.BroadcastInt16x16(3)
	c32 := archsimd.BroadcastInt16x16(32)
	var p [8]float64
	var sum float64
	for s := 0; s < len(dx); s++ {
		w := row[s*210:][:210]
		hd := binary.LittleEndian.Uint16(w[208:])
		ud, ed := uint32(hd), uint32(hd)>>10&31
		var d float64
		if ed == 0 || ed == 31 {
			d = float64(s4F16Decode(hd))
		} else {
			d = float64(math.Float32frombits(ud>>15<<31 | (ed+112)<<23 | ud&0x3FF<<13))
		}
		q := aq[s*256:][:256]
		accM := archsimd.BroadcastInt32x8(0)
		{
			wv := archsimd.LoadInt8x32(int8View(w[0:32]))
			cl, ch := wv.GetLo().ExtendToInt16(), wv.GetHi().ExtendToInt16()
			h0 := archsimd.LoadInt8x16(int8View(w[128:144])).ExtendToInt16()
			h1 := archsimd.LoadInt8x16(int8View(w[144:160])).ExtendToInt16()
			// quadrant 0: low nibbles, high-bit pair at shift 0
			c0 := cl.And(c0F).Add(h0.And(mask3).ShiftAllLeft(4)).Sub(c32)
			c1 := ch.And(c0F).Add(h1.And(mask3).ShiftAllLeft(4)).Sub(c32)
			accM = accM.Add(c0.DotProductPairs(archsimd.LoadInt8x16(q[0:16]).ExtendToInt16()).
				Mul(archsimd.BroadcastInt32x8(int32(int8(w[192])))))
			accM = accM.Add(c1.DotProductPairs(archsimd.LoadInt8x16(q[16:32]).ExtendToInt16()).
				Mul(archsimd.BroadcastInt32x8(int32(int8(w[193])))))
			// quadrant 2: high nibbles, the pair at shift 4
			c4 := cl.And(cFF).ShiftAllRight(4).Add(h0.ShiftAllRight(4).And(mask3).ShiftAllLeft(4)).Sub(c32)
			c5 := ch.And(cFF).ShiftAllRight(4).Add(h1.ShiftAllRight(4).And(mask3).ShiftAllLeft(4)).Sub(c32)
			accM = accM.Add(c4.DotProductPairs(archsimd.LoadInt8x16(q[64:80]).ExtendToInt16()).
				Mul(archsimd.BroadcastInt32x8(int32(int8(w[196])))))
			accM = accM.Add(c5.DotProductPairs(archsimd.LoadInt8x16(q[80:96]).ExtendToInt16()).
				Mul(archsimd.BroadcastInt32x8(int32(int8(w[197])))))
		}
		{
			wv := archsimd.LoadInt8x32(int8View(w[32:64]))
			cl, ch := wv.GetLo().ExtendToInt16(), wv.GetHi().ExtendToInt16()
			h0 := archsimd.LoadInt8x16(int8View(w[128:144])).ExtendToInt16()
			h1 := archsimd.LoadInt8x16(int8View(w[144:160])).ExtendToInt16()
			// quadrant 1: low nibbles, the pair at shift 2
			c2 := cl.And(c0F).Add(h0.ShiftAllRight(2).And(mask3).ShiftAllLeft(4)).Sub(c32)
			c3 := ch.And(c0F).Add(h1.ShiftAllRight(2).And(mask3).ShiftAllLeft(4)).Sub(c32)
			accM = accM.Add(c2.DotProductPairs(archsimd.LoadInt8x16(q[32:48]).ExtendToInt16()).
				Mul(archsimd.BroadcastInt32x8(int32(int8(w[194])))))
			accM = accM.Add(c3.DotProductPairs(archsimd.LoadInt8x16(q[48:64]).ExtendToInt16()).
				Mul(archsimd.BroadcastInt32x8(int32(int8(w[195])))))
			// quadrant 3: high nibbles, the pair at shift 6
			c6 := cl.And(cFF).ShiftAllRight(4).Add(h0.ShiftAllRight(6).And(mask3).ShiftAllLeft(4)).Sub(c32)
			c7 := ch.And(cFF).ShiftAllRight(4).Add(h1.ShiftAllRight(6).And(mask3).ShiftAllLeft(4)).Sub(c32)
			accM = accM.Add(c6.DotProductPairs(archsimd.LoadInt8x16(q[96:112]).ExtendToInt16()).
				Mul(archsimd.BroadcastInt32x8(int32(int8(w[198])))))
			accM = accM.Add(c7.DotProductPairs(archsimd.LoadInt8x16(q[112:128]).ExtendToInt16()).
				Mul(archsimd.BroadcastInt32x8(int32(int8(w[199])))))
		}
		{
			wv := archsimd.LoadInt8x32(int8View(w[64:96]))
			cl, ch := wv.GetLo().ExtendToInt16(), wv.GetHi().ExtendToInt16()
			h0 := archsimd.LoadInt8x16(int8View(w[160:176])).ExtendToInt16()
			h1 := archsimd.LoadInt8x16(int8View(w[176:192])).ExtendToInt16()
			// quadrant 4: low nibbles, the pair at shift 0
			c8 := cl.And(c0F).Add(h0.And(mask3).ShiftAllLeft(4)).Sub(c32)
			c9 := ch.And(c0F).Add(h1.And(mask3).ShiftAllLeft(4)).Sub(c32)
			accM = accM.Add(c8.DotProductPairs(archsimd.LoadInt8x16(q[128:144]).ExtendToInt16()).
				Mul(archsimd.BroadcastInt32x8(int32(int8(w[200])))))
			accM = accM.Add(c9.DotProductPairs(archsimd.LoadInt8x16(q[144:160]).ExtendToInt16()).
				Mul(archsimd.BroadcastInt32x8(int32(int8(w[201])))))
			// quadrant 6: high nibbles, the pair at shift 4
			c12 := cl.And(cFF).ShiftAllRight(4).Add(h0.ShiftAllRight(4).And(mask3).ShiftAllLeft(4)).Sub(c32)
			c13 := ch.And(cFF).ShiftAllRight(4).Add(h1.ShiftAllRight(4).And(mask3).ShiftAllLeft(4)).Sub(c32)
			accM = accM.Add(c12.DotProductPairs(archsimd.LoadInt8x16(q[192:208]).ExtendToInt16()).
				Mul(archsimd.BroadcastInt32x8(int32(int8(w[204])))))
			accM = accM.Add(c13.DotProductPairs(archsimd.LoadInt8x16(q[208:224]).ExtendToInt16()).
				Mul(archsimd.BroadcastInt32x8(int32(int8(w[205])))))
		}
		{
			wv := archsimd.LoadInt8x32(int8View(w[96:128]))
			cl, ch := wv.GetLo().ExtendToInt16(), wv.GetHi().ExtendToInt16()
			h0 := archsimd.LoadInt8x16(int8View(w[160:176])).ExtendToInt16()
			h1 := archsimd.LoadInt8x16(int8View(w[176:192])).ExtendToInt16()
			// quadrant 5: low nibbles, the pair at shift 2
			c10 := cl.And(c0F).Add(h0.ShiftAllRight(2).And(mask3).ShiftAllLeft(4)).Sub(c32)
			c11 := ch.And(c0F).Add(h1.ShiftAllRight(2).And(mask3).ShiftAllLeft(4)).Sub(c32)
			accM = accM.Add(c10.DotProductPairs(archsimd.LoadInt8x16(q[160:176]).ExtendToInt16()).
				Mul(archsimd.BroadcastInt32x8(int32(int8(w[202])))))
			accM = accM.Add(c11.DotProductPairs(archsimd.LoadInt8x16(q[176:192]).ExtendToInt16()).
				Mul(archsimd.BroadcastInt32x8(int32(int8(w[203])))))
			// quadrant 7: high nibbles, the pair at shift 6
			c14 := cl.And(cFF).ShiftAllRight(4).Add(h0.ShiftAllRight(6).And(mask3).ShiftAllLeft(4)).Sub(c32)
			c15 := ch.And(cFF).ShiftAllRight(4).Add(h1.ShiftAllRight(6).And(mask3).ShiftAllLeft(4)).Sub(c32)
			accM = accM.Add(c14.DotProductPairs(archsimd.LoadInt8x16(q[224:240]).ExtendToInt16()).
				Mul(archsimd.BroadcastInt32x8(int32(int8(w[206])))))
			accM = accM.Add(c15.DotProductPairs(archsimd.LoadInt8x16(q[240:256]).ExtendToInt16()).
				Mul(archsimd.BroadcastInt32x8(int32(int8(w[207])))))
		}
		main := int64(reduceInReg(accM))
		// the F64 term
		v := (d * dx[s]) * float64(main) // single part: q6_K has no minimum
		if fused {
			w32 := float32(v)
			if !t.lanes {
				sum = float64(float32(sum) + w32)
			} else {
				p[s%8] = float64(float32(p[s%8]) + w32)
			}
			continue
		}
		wire := s4WireRNE(v, t.ko)
		if !t.lanes {
			sum = s4AddRNE(sum, wire, t.ko)
		} else {
			p[s%8] = s4AddRNE(p[s%8], wire, t.ko)
		}
	}
	if t.lanes {
		if fused {
			l := (float32(p[0]) + float32(p[1])) + (float32(p[2]) + float32(p[3]))
			h := (float32(p[4]) + float32(p[5])) + (float32(p[6]) + float32(p[7]))
			sum = float64(l + h)
		} else {
			sum = s4AddRNE(s4AddRNE(s4AddRNE(p[0], p[1], t.ko), s4AddRNE(p[2], p[3], t.ko), t.ko),
				s4AddRNE(s4AddRNE(p[4], p[5], t.ko), s4AddRNE(p[6], p[7], t.ko), t.ko), t.ko)
		}
	}
	if fused {
		return float32(sum)
	}
	return t.out(sum, t.ko)
}

// q6IdxS[e] picks the scales of chunk e of a 128-element half out of a vector
// holding the half's eight scales: the low 128-bit lane gets sub-block 2e's
// scale in all eight lanes, the high lane sub-block 2e+1's.
var q6IdxS = [4][32]int8{
	{0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3},
	{4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7},
	{8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11},
	{12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15},
}

// s4ArchQ6KRow4 is s4ArchQ6KRow for four weight rows on one activation row,
// for the default order and F32 output.
//
// The codes are built unsigned (0..63), so VPMADDUBSW multiplies 32 of them
// by activation codes without saturating, and VPMADDWD by the two sub-blocks'
// scales adds them into eight int32 lanes. The −32 offset comes off at the
// end as 32·Σ scale·(sub-block's activation code sum), from k8's running sums
// (xb), which gives the same integer. All sums fit int32.
//
// The F16 scales decode as one vector, and the F64 term, narrowing to F32 and
// running total are the row kernel's operations, lane by lane.
func s4ArchQ6KRow4(r0, r1, r2, r3 []byte, aq []int8, xb []int16, dx []float64) (y0, y1, y2, y3 float32) {
	m0F := archsimd.BroadcastUint8x32(0x0F)
	m03 := archsimd.BroadcastUint8x32(0x03)
	m0C := archsimd.BroadcastUint8x32(0x0C)
	m30 := archsimd.BroadcastUint8x32(0x30)
	mC0 := archsimd.BroadcastUint8x32(0xC0)
	var idx [4]archsimd.Int8x32
	for e := range idx {
		idx[e] = archsimd.LoadInt8x32(q6IdxS[e][:])
	}
	zero4 := archsimd.BroadcastInt32x4(0)
	expM := archsimd.BroadcastInt32x4(0x7c00)
	body := archsimd.BroadcastInt32x4(0x7fff)
	signM := archsimd.BroadcastInt32x4(0x8000)
	rebias := archsimd.BroadcastInt32x4(112 << 23)
	var sum4 archsimd.Float32x4
	for s := 0; s < len(dx); s++ {
		q := (*[256]int8)(aq[s*256:])
		xb16 := archsimd.LoadInt16x16Array((*[16]int16)(xb[s*16:]))
		a0 := archsimd.LoadInt8x32Array((*[32]int8)(q[0:]))
		a1 := archsimd.LoadInt8x32Array((*[32]int8)(q[32:]))
		a2 := archsimd.LoadInt8x32Array((*[32]int8)(q[64:]))
		a3 := archsimd.LoadInt8x32Array((*[32]int8)(q[96:]))
		a4 := archsimd.LoadInt8x32Array((*[32]int8)(q[128:]))
		a5 := archsimd.LoadInt8x32Array((*[32]int8)(q[160:]))
		a6 := archsimd.LoadInt8x32Array((*[32]int8)(q[192:]))
		a7 := archsimd.LoadInt8x32Array((*[32]int8)(q[224:]))
		w0 := (*[210]byte)(r0[s*210:])
		scv0 := archsimd.LoadInt8x16(int8View(w0[192:208])).ExtendToInt16()
		v00 := archsimd.BroadcastInt16x16(0).SetLo(scv0.GetLo()).SetHi(scv0.GetLo()).AsInt8x32()
		v10 := archsimd.BroadcastInt16x16(0).SetLo(scv0.GetHi()).SetHi(scv0.GetHi()).AsInt8x32()
		acc0 := archsimd.BroadcastInt32x8(0)
		w1 := (*[210]byte)(r1[s*210:])
		scv1 := archsimd.LoadInt8x16(int8View(w1[192:208])).ExtendToInt16()
		v01 := archsimd.BroadcastInt16x16(0).SetLo(scv1.GetLo()).SetHi(scv1.GetLo()).AsInt8x32()
		v11 := archsimd.BroadcastInt16x16(0).SetLo(scv1.GetHi()).SetHi(scv1.GetHi()).AsInt8x32()
		acc1 := archsimd.BroadcastInt32x8(0)
		w2 := (*[210]byte)(r2[s*210:])
		scv2 := archsimd.LoadInt8x16(int8View(w2[192:208])).ExtendToInt16()
		v02 := archsimd.BroadcastInt16x16(0).SetLo(scv2.GetLo()).SetHi(scv2.GetLo()).AsInt8x32()
		v12 := archsimd.BroadcastInt16x16(0).SetLo(scv2.GetHi()).SetHi(scv2.GetHi()).AsInt8x32()
		acc2 := archsimd.BroadcastInt32x8(0)
		w3 := (*[210]byte)(r3[s*210:])
		scv3 := archsimd.LoadInt8x16(int8View(w3[192:208])).ExtendToInt16()
		v03 := archsimd.BroadcastInt16x16(0).SetLo(scv3.GetLo()).SetHi(scv3.GetLo()).AsInt8x32()
		v13 := archsimd.BroadcastInt16x16(0).SetLo(scv3.GetHi()).SetHi(scv3.GetHi()).AsInt8x32()
		acc3 := archsimd.BroadcastInt32x8(0)
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w0[0:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w0[128:]))
			u := ql.And(m0F).Or(h.And(m03).AsUint16x16().ShiftAllLeft(4).AsUint8x32())
			acc0 = acc0.Add(v00.PermuteOrZeroGrouped(idx[0]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a0)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w1[0:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w1[128:]))
			u := ql.And(m0F).Or(h.And(m03).AsUint16x16().ShiftAllLeft(4).AsUint8x32())
			acc1 = acc1.Add(v01.PermuteOrZeroGrouped(idx[0]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a0)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w2[0:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w2[128:]))
			u := ql.And(m0F).Or(h.And(m03).AsUint16x16().ShiftAllLeft(4).AsUint8x32())
			acc2 = acc2.Add(v02.PermuteOrZeroGrouped(idx[0]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a0)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w3[0:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w3[128:]))
			u := ql.And(m0F).Or(h.And(m03).AsUint16x16().ShiftAllLeft(4).AsUint8x32())
			acc3 = acc3.Add(v03.PermuteOrZeroGrouped(idx[0]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a0)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w0[32:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w0[128:]))
			u := ql.And(m0F).Or(h.And(m0C).AsUint16x16().ShiftAllLeft(2).AsUint8x32())
			acc0 = acc0.Add(v00.PermuteOrZeroGrouped(idx[1]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a1)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w1[32:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w1[128:]))
			u := ql.And(m0F).Or(h.And(m0C).AsUint16x16().ShiftAllLeft(2).AsUint8x32())
			acc1 = acc1.Add(v01.PermuteOrZeroGrouped(idx[1]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a1)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w2[32:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w2[128:]))
			u := ql.And(m0F).Or(h.And(m0C).AsUint16x16().ShiftAllLeft(2).AsUint8x32())
			acc2 = acc2.Add(v02.PermuteOrZeroGrouped(idx[1]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a1)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w3[32:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w3[128:]))
			u := ql.And(m0F).Or(h.And(m0C).AsUint16x16().ShiftAllLeft(2).AsUint8x32())
			acc3 = acc3.Add(v03.PermuteOrZeroGrouped(idx[1]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a1)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w0[0:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w0[128:]))
			u := ql.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F).Or(h.And(m30))
			acc0 = acc0.Add(v00.PermuteOrZeroGrouped(idx[2]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a2)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w1[0:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w1[128:]))
			u := ql.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F).Or(h.And(m30))
			acc1 = acc1.Add(v01.PermuteOrZeroGrouped(idx[2]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a2)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w2[0:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w2[128:]))
			u := ql.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F).Or(h.And(m30))
			acc2 = acc2.Add(v02.PermuteOrZeroGrouped(idx[2]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a2)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w3[0:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w3[128:]))
			u := ql.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F).Or(h.And(m30))
			acc3 = acc3.Add(v03.PermuteOrZeroGrouped(idx[2]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a2)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w0[32:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w0[128:]))
			u := ql.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F).Or(h.And(mC0).AsUint16x16().ShiftAllRight(2).AsUint8x32())
			acc0 = acc0.Add(v00.PermuteOrZeroGrouped(idx[3]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a3)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w1[32:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w1[128:]))
			u := ql.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F).Or(h.And(mC0).AsUint16x16().ShiftAllRight(2).AsUint8x32())
			acc1 = acc1.Add(v01.PermuteOrZeroGrouped(idx[3]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a3)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w2[32:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w2[128:]))
			u := ql.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F).Or(h.And(mC0).AsUint16x16().ShiftAllRight(2).AsUint8x32())
			acc2 = acc2.Add(v02.PermuteOrZeroGrouped(idx[3]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a3)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w3[32:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w3[128:]))
			u := ql.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F).Or(h.And(mC0).AsUint16x16().ShiftAllRight(2).AsUint8x32())
			acc3 = acc3.Add(v03.PermuteOrZeroGrouped(idx[3]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a3)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w0[64:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w0[160:]))
			u := ql.And(m0F).Or(h.And(m03).AsUint16x16().ShiftAllLeft(4).AsUint8x32())
			acc0 = acc0.Add(v10.PermuteOrZeroGrouped(idx[0]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a4)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w1[64:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w1[160:]))
			u := ql.And(m0F).Or(h.And(m03).AsUint16x16().ShiftAllLeft(4).AsUint8x32())
			acc1 = acc1.Add(v11.PermuteOrZeroGrouped(idx[0]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a4)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w2[64:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w2[160:]))
			u := ql.And(m0F).Or(h.And(m03).AsUint16x16().ShiftAllLeft(4).AsUint8x32())
			acc2 = acc2.Add(v12.PermuteOrZeroGrouped(idx[0]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a4)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w3[64:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w3[160:]))
			u := ql.And(m0F).Or(h.And(m03).AsUint16x16().ShiftAllLeft(4).AsUint8x32())
			acc3 = acc3.Add(v13.PermuteOrZeroGrouped(idx[0]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a4)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w0[96:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w0[160:]))
			u := ql.And(m0F).Or(h.And(m0C).AsUint16x16().ShiftAllLeft(2).AsUint8x32())
			acc0 = acc0.Add(v10.PermuteOrZeroGrouped(idx[1]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a5)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w1[96:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w1[160:]))
			u := ql.And(m0F).Or(h.And(m0C).AsUint16x16().ShiftAllLeft(2).AsUint8x32())
			acc1 = acc1.Add(v11.PermuteOrZeroGrouped(idx[1]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a5)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w2[96:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w2[160:]))
			u := ql.And(m0F).Or(h.And(m0C).AsUint16x16().ShiftAllLeft(2).AsUint8x32())
			acc2 = acc2.Add(v12.PermuteOrZeroGrouped(idx[1]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a5)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w3[96:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w3[160:]))
			u := ql.And(m0F).Or(h.And(m0C).AsUint16x16().ShiftAllLeft(2).AsUint8x32())
			acc3 = acc3.Add(v13.PermuteOrZeroGrouped(idx[1]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a5)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w0[64:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w0[160:]))
			u := ql.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F).Or(h.And(m30))
			acc0 = acc0.Add(v10.PermuteOrZeroGrouped(idx[2]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a6)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w1[64:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w1[160:]))
			u := ql.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F).Or(h.And(m30))
			acc1 = acc1.Add(v11.PermuteOrZeroGrouped(idx[2]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a6)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w2[64:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w2[160:]))
			u := ql.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F).Or(h.And(m30))
			acc2 = acc2.Add(v12.PermuteOrZeroGrouped(idx[2]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a6)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w3[64:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w3[160:]))
			u := ql.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F).Or(h.And(m30))
			acc3 = acc3.Add(v13.PermuteOrZeroGrouped(idx[2]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a6)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w0[96:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w0[160:]))
			u := ql.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F).Or(h.And(mC0).AsUint16x16().ShiftAllRight(2).AsUint8x32())
			acc0 = acc0.Add(v10.PermuteOrZeroGrouped(idx[3]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a7)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w1[96:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w1[160:]))
			u := ql.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F).Or(h.And(mC0).AsUint16x16().ShiftAllRight(2).AsUint8x32())
			acc1 = acc1.Add(v11.PermuteOrZeroGrouped(idx[3]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a7)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w2[96:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w2[160:]))
			u := ql.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F).Or(h.And(mC0).AsUint16x16().ShiftAllRight(2).AsUint8x32())
			acc2 = acc2.Add(v12.PermuteOrZeroGrouped(idx[3]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a7)))
		}
		{
			ql := archsimd.LoadUint8x32Array((*[32]uint8)(w3[96:]))
			h := archsimd.LoadUint8x32Array((*[32]uint8)(w3[160:]))
			u := ql.AsUint16x16().ShiftAllRight(4).AsUint8x32().And(m0F).Or(h.And(mC0).AsUint16x16().ShiftAllRight(2).AsUint8x32())
			acc3 = acc3.Add(v13.PermuteOrZeroGrouped(idx[3]).AsInt16x16().DotProductPairs(u.DotProductPairsSaturated(a7)))
		}
		acc0 = acc0.Sub(scv0.DotProductPairs(xb16).ShiftAllLeft(5))
		acc1 = acc1.Sub(scv1.DotProductPairs(xb16).ShiftAllLeft(5))
		acc2 = acc2.Sub(scv2.DotProductPairs(xb16).ShiftAllLeft(5))
		acc3 = acc3.Sub(scv3.DotProductPairs(xb16).ShiftAllLeft(5))
		mains := s4Sum4(acc0, acc1, acc2, acc3)
		dq := archsimd.BroadcastUint32x4(uint32(binary.LittleEndian.Uint16(w0[208:]))).SetElem(1, uint32(binary.LittleEndian.Uint16(w1[208:]))).
			SetElem(2, uint32(binary.LittleEndian.Uint16(w2[208:]))).SetElem(3, uint32(binary.LittleEndian.Uint16(w3[208:]))).AsInt32x4()
		de := dq.And(expM)
		var d4 archsimd.Float64x4
		if de.Equal(zero4).Or(de.Equal(expM)).ToBits() != 0 {
			d4 = archsimd.LoadFloat64x4Array(&[4]float64{float64(s4F16Decode(binary.LittleEndian.Uint16(w0[208:]))), float64(s4F16Decode(binary.LittleEndian.Uint16(w1[208:]))),
				float64(s4F16Decode(binary.LittleEndian.Uint16(w2[208:]))), float64(s4F16Decode(binary.LittleEndian.Uint16(w3[208:])))})
		} else {
			d4 = dq.And(body).ShiftAllLeft(13).Add(rebias).Or(dq.And(signM).ShiftAllLeft(16)).AsFloat32x4().ConvertToFloat64()
		}
		sum4 = sum4.Add(d4.Mul(archsimd.BroadcastFloat64x4(dx[s])).Mul(mains.ConvertToFloat64()).ConvertToFloat32())
	}
	var out [4]float32
	sum4.Store(out[:])
	return out[0], out[1], out[2], out[3]
}

func s4ArchQ6KGEMM(p *Pool, s S4Source, x, y []float32, batch int, tag int) (*s4Job, error) {
	acts, err := s4ActRows(s, x, batch)
	if err != nil {
		return nil, err
	}
	n := s.Cols()
	ns := n / 256
	aq := make([]int8, batch*n)
	dx := make([]float64, batch*ns)
	xb := make([]int16, batch*ns*16) // k8's running sums of each 16 codes (the −32 offset)
	for j, a := range acts {
		copy(aq[j*n:], a.k8c)
		for b := 0; b < ns; b++ {
			dx[j*ns+b] = float64(a.k8d[b])
			copy(xb[j*ns*16+b*16:], a.k8s[b*16:(b+1)*16])
		}
	}
	t := newS4Tail(s.policy, s.plan.wMult)
	v := s.src.(QuantView)
	span := v.rowSpan()
	nan := newS4NaNRows(s, x, batch)
	var errs s4Errs
	job := &s4Job{errs: &errs}
	if batch > 1 {
		// Batched: each super-block's codes unpack once and the activations widen
		// once per call.
		fused := t.ko == kF32
		fast4 := fused && !t.lanes // the 4-row vector group serves the default order and output
		aqw := make([]int16, batch*n)
		for j := 0; j < batch; j++ {
			src, dst := aq[j*n:(j+1)*n], aqw[j*n:(j+1)*n]
			i := 0
			for ; i+32 <= n; i += 32 {
				wv := archsimd.LoadInt8x32(src[i : i+32])
				wv.GetLo().ExtendToInt16().Store(dst[i : i+16])
				wv.GetHi().ExtendToInt16().Store(dst[i+16 : i+32])
			}
			for ; i < n; i++ {
				dst[i] = int16(src[i])
			}
		}
		c0F := archsimd.BroadcastInt16x16(0x0F)
		cFF := archsimd.BroadcastInt16x16(0xFF)
		mask3 := archsimd.BroadcastInt16x16(3)
		c32 := archsimd.BroadcastInt16x16(32)
		job.rows = func(start, end int) {
			accs := make([]float64, batch*8)
			acc32 := make([]float32, batch) // the 4-row groups' F32 accumulators
			var codes [256]int16
			for r := start; r < end; r++ {
				row := v.bytes[r*span : (r+1)*span]
				for i := range accs {
					accs[i] = 0
				}
				clear(acc32)
				for s := 0; s < ns; s++ {
					w := row[s*210:][:210]
					hd := binary.LittleEndian.Uint16(w[208:])
					ud, ed := uint32(hd), uint32(hd)>>10&31
					var d float64
					if ed == 0 || ed == 31 {
						d = float64(s4F16Decode(hd))
					} else {
						d = float64(math.Float32frombits(ud>>15<<31 | (ed+112)<<23 | ud&0x3FF<<13))
					}
					// Unpack the 16 sub-block code vectors once per super-block. The chunks pair
					// quadrants qA = (c/2)·4 + c%2 and qB = qA+2 (chunk 2 holds quadrants 4 and
					// 6), qA in the low nibbles; quadrant q's sub-blocks 2q and 2q+1 store at
					// codes[q*32] and +16.
					for c := 0; c < 4; c++ {
						qA := (c/2)*4 + (c % 2)
						qB := qA + 2
						wo := 32 * c
						wv := archsimd.LoadInt8x32(int8View(w[wo : wo+32]))
						cl, ch := wv.GetLo().ExtendToInt16(), wv.GetHi().ExtendToInt16()
						h0 := archsimd.LoadInt8x16(int8View(w[128+(qA/4)*32 : 144+(qA/4)*32])).ExtendToInt16()
						h1 := archsimd.LoadInt8x16(int8View(w[144+(qA/4)*32 : 160+(qA/4)*32])).ExtendToInt16()
						// Multiply each code vector by its sub-block's scale as it is stored (≤ 4,096
						// in magnitude, exact in int16).
						scA0 := int16(int8(w[192+2*qA]))
						scA1 := int16(int8(w[193+2*qA]))
						scB0 := int16(int8(w[192+2*qB]))
						scB1 := int16(int8(w[193+2*qB]))
						// quadrant qA: low nibbles, shift 2(qA%4)
						sh := uint64(2 * (qA % 4))
						cl.And(c0F).Add(h0.ShiftAllRight(sh).And(mask3).ShiftAllLeft(4)).Sub(c32).
							Mul(archsimd.BroadcastInt16x16(scA0)).
							Store(codes[2*qA*16 : 2*qA*16+16])
						ch.And(c0F).Add(h1.ShiftAllRight(sh).And(mask3).ShiftAllLeft(4)).Sub(c32).
							Mul(archsimd.BroadcastInt16x16(scA1)).
							Store(codes[2*qA*16+16 : 2*qA*16+32])
						// quadrant qB: high nibbles, shift 2(qB%4)
						sh2 := uint64(2 * (qB % 4))
						cl.And(cFF).ShiftAllRight(4).Add(h0.ShiftAllRight(sh2).And(mask3).ShiftAllLeft(4)).Sub(c32).
							Mul(archsimd.BroadcastInt16x16(scB0)).
							Store(codes[2*qB*16 : 2*qB*16+16])
						ch.And(cFF).ShiftAllRight(4).Add(h1.ShiftAllRight(sh2).And(mask3).ShiftAllLeft(4)).Sub(c32).
							Mul(archsimd.BroadcastInt16x16(scB1)).
							Store(codes[2*qB*16+16 : 2*qB*16+32])
					}
					j := 0
					if fast4 {
						// Four activation rows share the code loads and one reduction tree, with the
						// F64 term and F32 running sum as 4-lane operations in the scalar loop's
						// order and no FMA. The int32 sums (≤ 133,169,152) are exact.
						dv := archsimd.BroadcastFloat64x4(d)
						for ; j+4 <= batch; j += 4 {
							a0, a1, a2, a3 := s4Dots4x256(codes[:], aqw[j*n+s*256:], aqw[(j+1)*n+s*256:], aqw[(j+2)*n+s*256:], aqw[(j+3)*n+s*256:])
							mainV := s4Sum4(a0, a1, a2, a3)
							dxa := [4]float64{dx[j*ns+s], dx[(j+1)*ns+s], dx[(j+2)*ns+s], dx[(j+3)*ns+s]}
							vv := dv.Mul(archsimd.LoadFloat64x4Array(&dxa)).Mul(mainV.ConvertToFloat64())
							archsimd.LoadFloat32x4(acc32[j : j+4]).Add(vv.ConvertToFloat32()).Store(acc32[j : j+4])
						}
					}
					for ; j < batch; j++ {
						q := aqw[j*n+s*256:][:256]
						accM := archsimd.BroadcastInt32x8(0)
						// the 16 sub-blocks unrolled with constant offsets
						for gsi := 0; gsi < 16; gsi++ {
							dv := archsimd.LoadInt16x16(codes[gsi*16 : gsi*16+16]).
								DotProductPairs(archsimd.LoadInt16x16(q[gsi*16 : gsi*16+16]))
							accM = accM.Add(dv)
						}
						main := int64(reduceInReg(accM))
						// the F64 term
						vv := (d * dx[j*ns+s]) * float64(main) // single part: q6_K has no minimum
						if fused {
							w32 := float32(vv)
							if !t.lanes {
								accs[j*8] = float64(float32(accs[j*8]) + w32)
							} else {
								accs[j*8+s%8] = float64(float32(accs[j*8+s%8]) + w32)
							}
							continue
						}
						wire := s4WireRNE(vv, t.ko)
						if !t.lanes {
							accs[j*8] = s4AddRNE(accs[j*8], wire, t.ko)
						} else {
							accs[j*8+s%8] = s4AddRNE(accs[j*8+s%8], wire, t.ko)
						}
					}
				}
				for j := 0; j < batch; j++ {
					if fast4 && j < batch&^3 {
						y[r*batch+j] = acc32[j]
						continue
					}
					a := accs[j*8 : j*8+8]
					if t.lanes {
						if fused {
							l := (float32(a[0]) + float32(a[1])) + (float32(a[2]) + float32(a[3]))
							h := (float32(a[4]) + float32(a[5])) + (float32(a[6]) + float32(a[7]))
							y[r*batch+j] = float32(float64(l + h))
						} else {
							y[r*batch+j] = t.out(s4AddRNE(s4AddRNE(s4AddRNE(a[0], a[1], t.ko), s4AddRNE(a[2], a[3], t.ko), t.ko),
								s4AddRNE(s4AddRNE(a[4], a[5], t.ko), s4AddRNE(a[6], a[7], t.ko), t.ko), t.ko), t.ko)
						}
					} else {
						if fused {
							y[r*batch+j] = float32(a[0])
						} else {
							y[r*batch+j] = t.out(a[0], t.ko)
						}
					}
				}
				if err := nan.fix(r, y); err != nil {
					errs.set(r, err)
					return
				}
			}
		}
		return job, nil
	}
	// batch 1: four weight rows per call where the order and output allow, the
	// row kernel for the rest.
	group4 := t.ko == kF32 && !t.lanes
	job.rows = func(start, end int) {
		r := start
		if group4 {
			for ; r+4 <= end; r += 4 {
				y[r], y[r+1], y[r+2], y[r+3] = s4Q6KRow4(v.bytes[r*span:(r+1)*span], v.bytes[(r+1)*span:(r+2)*span],
					v.bytes[(r+2)*span:(r+3)*span], v.bytes[(r+3)*span:(r+4)*span], aq, xb, dx)
				for k := r; k < r+4; k++ {
					if err := nan.fix(k, y); err != nil {
						errs.set(k, err)
						return
					}
				}
			}
		}
		for ; r < end; r++ {
			row := v.bytes[r*span : (r+1)*span]
			for j := 0; j < batch; j++ {
				y[r*batch+j] = s4ArchQ6KRow(row, aq[j*n:], dx[j*ns:(j+1)*ns], t)
			}
			if err := nan.fix(r, y); err != nil {
				errs.set(r, err)
				return
			}
		}
	}
	return job, nil
}

// s4ServeArchQ5K serves native Q5_K weights with k8 activations: as Q4_K,
// with a fifth code bit (the bits of sub-block g are the u32 at w[4+4g]) and
// a second F16 scale, dmin, on the offset sum. Widths must be whole
// super-blocks.
func s4ServeArchQ5K(s S4Source) *s4Path {
	p := s.policy
	if !s4FastRounding(p) || s.plan.read != "q5_k" || s4MemKind(s.src) != "q5_k" || s.plan.act != "k8" ||
		!s4IsInt(p.Products) || !s4IsInt(p.Accumulator) || s.Cols()%256 != 0 {
		return nil
	}
	// An i8 products type saturates per element and an i16 accumulator cannot
	// hold the scaled sums; those use the reference.
	if !s4ExactCodes(s.plan.wMult, s.plan.xMult, p) || s4KindOf(p.Products) == kI8 {
		return nil
	}
	return &s4Path{name: "archsimd-q5k", fused: "read: Q5_K codes unpacked in registers (wrap-multiply bitplane); multiply+accumulate in i32 lanes with the sub-block scale step; one F64 two-part scale step per superblock; total",
		arith: s4ArithNote("products", s4KindOf(p.Products), "i32") + "; " + s4ArithNote("accumulator", s4KindOf(p.Accumulator), "i32") + "; scale f64: native; " + s4ArithNote("output", s4KindOf(p.Output), ""),
		prep:  s4ArchQ5KGEMM}
}

func s4ArchQ5KGEMM(p *Pool, s S4Source, x, y []float32, batch int, tag int) (*s4Job, error) {
	acts, err := s4ActRows(s, x, batch)
	if err != nil {
		return nil, err
	}
	n := s.Cols()
	ns := n / 256
	aq := make([]int8, batch*n)
	xb := make([]int16, batch*ns*16)
	dx := make([]float64, batch*ns)
	for j, a := range acts {
		copy(aq[j*n:], a.k8c)
		for b := 0; b < ns; b++ {
			dx[j*ns+b] = float64(a.k8d[b])
			copy(xb[j*ns*16+b*16:], a.k8s[b*16:(b+1)*16])
		}
	}
	t := newS4Tail(s.policy, s.plan.wMult)
	v := s.src.(QuantView)
	span := v.rowSpan()
	nan := newS4NaNRows(s, x, batch)
	var errs s4Errs
	job := &s4Job{errs: &errs}
	if batch > 1 {
		// Batched: each super-block's codes unpack once and the activations widen
		// once per call.
		fused := t.ko == kF32
		fast4 := fused && !t.lanes // the 4-row vector group serves the default order and output
		aqw := make([]int16, batch*n)
		for j := 0; j < batch; j++ {
			src, dst := aq[j*n:(j+1)*n], aqw[j*n:(j+1)*n]
			i := 0
			for ; i+32 <= n; i += 32 {
				wv := archsimd.LoadInt8x32(src[i : i+32])
				wv.GetLo().ExtendToInt16().Store(dst[i : i+16])
				wv.GetHi().ExtendToInt16().Store(dst[i+16 : i+32])
			}
			for ; i < n; i++ {
				dst[i] = int16(src[i])
			}
		}
		c0F8 := archsimd.BroadcastInt16x8(0x0F)
		cFF8 := archsimd.BroadcastInt16x8(0xFF)
		pow16Lo := archsimd.LoadInt16x8(q5Pow16Lo[:])
		pow16Hi := archsimd.LoadInt16x8(q5Pow16Hi[:])
		zero16 := archsimd.BroadcastInt16x16(0)
		job.rows = func(start, end int) {
			accs := make([]float64, batch*8)
			acc32 := make([]float32, batch) // the 4-row groups' F32 accumulators
			var codes [256]int16
			var scs, mns [8]int32
			for r := start; r < end; r++ {
				row := v.bytes[r*span : (r+1)*span]
				for i := range accs {
					accs[i] = 0
				}
				clear(acc32)
				for s := 0; s < ns; s++ {
					w := row[s*176:][:176]
					hd := binary.LittleEndian.Uint16(w)
					ud, ed := uint32(hd), uint32(hd)>>10&31
					var d float64
					if ed == 0 || ed == 31 {
						d = float64(s4F16Decode(hd))
					} else {
						d = float64(math.Float32frombits(ud>>15<<31 | (ed+112)<<23 | ud&0x3FF<<13))
					}
					hdmin := binary.LittleEndian.Uint16(w[2:])
					udmin, edmin := uint32(hdmin), uint32(hdmin)>>10&31
					var dmin float64
					if edmin == 0 || edmin == 31 {
						dmin = float64(s4F16Decode(hdmin))
					} else {
						dmin = float64(math.Float32frombits(udmin>>15<<31 | (edmin+112)<<23 | udmin&0x3FF<<13))
					}
					// gather the scales and minimums
					scs[0], mns[0] = int32(w[36]&63), int32(w[40]&63)
					scs[1], mns[1] = int32(w[37]&63), int32(w[41]&63)
					scs[2], mns[2] = int32(w[38]&63), int32(w[42]&63)
					scs[3], mns[3] = int32(w[39]&63), int32(w[43]&63)
					scs[4] = int32(w[44]&0xF) | int32(w[36]>>6)<<4
					mns[4] = int32(w[44]>>4) | int32(w[40]>>6)<<4
					scs[5] = int32(w[45]&0xF) | int32(w[37]>>6)<<4
					mns[5] = int32(w[45]>>4) | int32(w[41]>>6)<<4
					scs[6] = int32(w[46]&0xF) | int32(w[38]>>6)<<4
					mns[6] = int32(w[46]>>4) | int32(w[42]>>6)<<4
					scs[7] = int32(w[47]&0xF) | int32(w[39]>>6)<<4
					mns[7] = int32(w[47]>>4) | int32(w[43]>>6)<<4
					// Unpack the eight sub-blocks' codes once; the four chunks pair sub-blocks 2c
					// and 2c+1 in the low and high nibbles.
					for c := 0; c < 4; c++ {
						wo := 48 + c*32
						wv := archsimd.LoadInt8x32(int8View(w[wo : wo+32]))
						cl, ch := wv.GetLo().ExtendToInt16(), wv.GetHi().ExtendToInt16()
						qhEven := binary.LittleEndian.Uint32(w[4+8*c:])
						qhOdd := binary.LittleEndian.Uint32(w[8+8*c:])
						qhLo, qhHi := int16(uint16(qhEven)), int16(uint16(qhEven>>16))
						sbALo := archsimd.BroadcastInt16x8(qhLo).Mul(pow16Lo).ShiftAllRight(15)
						sbAHi := archsimd.BroadcastInt16x8(qhLo).Mul(pow16Hi).ShiftAllRight(15)
						sbBLo := archsimd.BroadcastInt16x8(qhHi).Mul(pow16Lo).ShiftAllRight(15)
						sbBHi := archsimd.BroadcastInt16x8(qhHi).Mul(pow16Hi).ShiftAllRight(15)
						// Multiply each code vector by its sub-block scale as it is stored (≤ 1,953,
						// exact in int16).
						zero16.SetLo(cl.GetLo().And(c0F8).Sub(sbALo.ShiftAllLeft(4))).SetHi(cl.GetHi().And(c0F8).Sub(sbAHi.ShiftAllLeft(4))).
							Mul(archsimd.BroadcastInt16x16(int16(scs[2*c]))).
							Store(codes[2*c*32 : 2*c*32+16])
						zero16.SetLo(ch.GetLo().And(c0F8).Sub(sbBLo.ShiftAllLeft(4))).SetHi(ch.GetHi().And(c0F8).Sub(sbBHi.ShiftAllLeft(4))).
							Mul(archsimd.BroadcastInt16x16(int16(scs[2*c]))).
							Store(codes[2*c*32+16 : 2*c*32+32])
						qhLo, qhHi = int16(uint16(qhOdd)), int16(uint16(qhOdd>>16))
						sbALo = archsimd.BroadcastInt16x8(qhLo).Mul(pow16Lo).ShiftAllRight(15)
						sbAHi = archsimd.BroadcastInt16x8(qhLo).Mul(pow16Hi).ShiftAllRight(15)
						sbBLo = archsimd.BroadcastInt16x8(qhHi).Mul(pow16Lo).ShiftAllRight(15)
						sbBHi = archsimd.BroadcastInt16x8(qhHi).Mul(pow16Hi).ShiftAllRight(15)
						zero16.SetLo(cl.GetLo().And(cFF8).ShiftAllRight(4).Sub(sbALo.ShiftAllLeft(4))).SetHi(cl.GetHi().And(cFF8).ShiftAllRight(4).Sub(sbAHi.ShiftAllLeft(4))).
							Mul(archsimd.BroadcastInt16x16(int16(scs[2*c+1]))).
							Store(codes[(2*c+1)*32 : (2*c+1)*32+16])
						zero16.SetLo(ch.GetLo().And(cFF8).ShiftAllRight(4).Sub(sbBLo.ShiftAllLeft(4))).SetHi(ch.GetHi().And(cFF8).ShiftAllRight(4).Sub(sbBHi.ShiftAllLeft(4))).
							Mul(archsimd.BroadcastInt16x16(int16(scs[2*c+1]))).
							Store(codes[(2*c+1)*32+16 : (2*c+1)*32+32])
					}
					j := 0
					if fast4 {
						// Four activation rows share the code loads and one reduction tree, with the
						// F64 two-part term and F32 running sum as 4-lane operations in the scalar
						// loop's order and no FMA. The int32 sums are exact.
						var mx [16]int16
						for i := 0; i < 8; i++ {
							mx[2*i], mx[2*i+1] = int16(mns[i]), int16(mns[i])
						}
						mnv := archsimd.LoadInt16x16Array(&mx)
						dv, dminv := archsimd.BroadcastFloat64x4(d), archsimd.BroadcastFloat64x4(dmin)
						for ; j+4 <= batch; j += 4 {
							a0, a1, a2, a3 := s4Dots4x256(codes[:], aqw[j*n+s*256:], aqw[(j+1)*n+s*256:], aqw[(j+2)*n+s*256:], aqw[(j+3)*n+s*256:])
							xo := (j*ns + s) * 16
							o0 := mnv.DotProductPairs(archsimd.LoadInt16x16(xb[xo : xo+16]))
							o1 := mnv.DotProductPairs(archsimd.LoadInt16x16(xb[xo+ns*16 : xo+ns*16+16]))
							o2 := mnv.DotProductPairs(archsimd.LoadInt16x16(xb[xo+2*ns*16 : xo+2*ns*16+16]))
							o3 := mnv.DotProductPairs(archsimd.LoadInt16x16(xb[xo+3*ns*16 : xo+3*ns*16+16]))
							mainV := s4Sum4(a0, a1, a2, a3)
							offsV := s4Sum4(o0, o1, o2, o3)
							dxa := [4]float64{dx[j*ns+s], dx[(j+1)*ns+s], dx[(j+2)*ns+s], dx[(j+3)*ns+s]}
							dxv := archsimd.LoadFloat64x4Array(&dxa)
							mainPart := dv.Mul(dxv).Mul(mainV.ConvertToFloat64())
							part := dminv.Mul(dxv).Mul(offsV.ConvertToFloat64())
							w32 := mainPart.Sub(part).ConvertToFloat32()
							archsimd.LoadFloat32x4(acc32[j : j+4]).Add(w32).Store(acc32[j : j+4])
						}
					}
					for ; j < batch; j++ {
						q := aqw[j*n+s*256:][:256]
						accM := archsimd.BroadcastInt32x8(0)
						// unrolled with constant offsets; the codes are already scaled
						accM = accM.Add(archsimd.LoadInt16x16(codes[0:16]).DotProductPairs(archsimd.LoadInt16x16(q[0:16])).
							Add(archsimd.LoadInt16x16(codes[16:32]).DotProductPairs(archsimd.LoadInt16x16(q[16:32]))))
						accM = accM.Add(archsimd.LoadInt16x16(codes[32:48]).DotProductPairs(archsimd.LoadInt16x16(q[32:48])).
							Add(archsimd.LoadInt16x16(codes[48:64]).DotProductPairs(archsimd.LoadInt16x16(q[48:64]))))
						accM = accM.Add(archsimd.LoadInt16x16(codes[64:80]).DotProductPairs(archsimd.LoadInt16x16(q[64:80])).
							Add(archsimd.LoadInt16x16(codes[80:96]).DotProductPairs(archsimd.LoadInt16x16(q[80:96]))))
						accM = accM.Add(archsimd.LoadInt16x16(codes[96:112]).DotProductPairs(archsimd.LoadInt16x16(q[96:112])).
							Add(archsimd.LoadInt16x16(codes[112:128]).DotProductPairs(archsimd.LoadInt16x16(q[112:128]))))
						accM = accM.Add(archsimd.LoadInt16x16(codes[128:144]).DotProductPairs(archsimd.LoadInt16x16(q[128:144])).
							Add(archsimd.LoadInt16x16(codes[144:160]).DotProductPairs(archsimd.LoadInt16x16(q[144:160]))))
						accM = accM.Add(archsimd.LoadInt16x16(codes[160:176]).DotProductPairs(archsimd.LoadInt16x16(q[160:176])).
							Add(archsimd.LoadInt16x16(codes[176:192]).DotProductPairs(archsimd.LoadInt16x16(q[176:192]))))
						accM = accM.Add(archsimd.LoadInt16x16(codes[192:208]).DotProductPairs(archsimd.LoadInt16x16(q[192:208])).
							Add(archsimd.LoadInt16x16(codes[208:224]).DotProductPairs(archsimd.LoadInt16x16(q[208:224]))))
						accM = accM.Add(archsimd.LoadInt16x16(codes[224:240]).DotProductPairs(archsimd.LoadInt16x16(q[224:240])).
							Add(archsimd.LoadInt16x16(codes[240:256]).DotProductPairs(archsimd.LoadInt16x16(q[240:256]))))
						main := int64(reduceInReg(accM))
						xbj := xb[j*ns*16+s*16 : j*ns*16+s*16+16]
						offs := int64(mns[0])*(int64(xbj[0])+int64(xbj[1])) + int64(mns[1])*(int64(xbj[2])+int64(xbj[3])) +
							int64(mns[2])*(int64(xbj[4])+int64(xbj[5])) + int64(mns[3])*(int64(xbj[6])+int64(xbj[7])) +
							int64(mns[4])*(int64(xbj[8])+int64(xbj[9])) + int64(mns[5])*(int64(xbj[10])+int64(xbj[11])) +
							int64(mns[6])*(int64(xbj[12])+int64(xbj[13])) + int64(mns[7])*(int64(xbj[14])+int64(xbj[15]))
						// the two-part term
						mainPart := (d * dx[j*ns+s]) * float64(main)
						part := (dmin * dx[j*ns+s]) * float64(offs)
						vv := mainPart - part
						if fused {
							w32 := float32(vv)
							if !t.lanes {
								accs[j*8] = float64(float32(accs[j*8]) + w32)
							} else {
								accs[j*8+s%8] = float64(float32(accs[j*8+s%8]) + w32)
							}
							continue
						}
						wire := s4WireRNE(vv, t.ko)
						if !t.lanes {
							accs[j*8] = s4AddRNE(accs[j*8], wire, t.ko)
						} else {
							accs[j*8+s%8] = s4AddRNE(accs[j*8+s%8], wire, t.ko)
						}
					}
				}
				for j := 0; j < batch; j++ {
					if fast4 && j < batch&^3 {
						y[r*batch+j] = acc32[j]
						continue
					}
					a := accs[j*8 : j*8+8]
					if t.lanes {
						if fused {
							l := (float32(a[0]) + float32(a[1])) + (float32(a[2]) + float32(a[3]))
							h := (float32(a[4]) + float32(a[5])) + (float32(a[6]) + float32(a[7]))
							y[r*batch+j] = float32(float64(l + h))
						} else {
							y[r*batch+j] = t.out(s4AddRNE(s4AddRNE(s4AddRNE(a[0], a[1], t.ko), s4AddRNE(a[2], a[3], t.ko), t.ko),
								s4AddRNE(s4AddRNE(a[4], a[5], t.ko), s4AddRNE(a[6], a[7], t.ko), t.ko), t.ko), t.ko)
						}
					} else {
						if fused {
							y[r*batch+j] = float32(a[0])
						} else {
							y[r*batch+j] = t.out(a[0], t.ko)
						}
					}
				}
				if err := nan.fix(r, y); err != nil {
					errs.set(r, err)
					return
				}
			}
		}
		return job, nil
	}
	job.rows = func(start, end int) {
		for r := start; r < end; r++ {
			row := v.bytes[r*span : (r+1)*span]
			for j := 0; j < batch; j++ {
				y[r*batch+j] = s4ArchQ5KRow(row, aq[j*n:], xb[j*ns*16:(j+1)*ns*16], dx[j*ns:(j+1)*ns], t)
			}
			if err := nan.fix(r, y); err != nil {
				errs.set(r, err)
				return
			}
		}
	}
	return job, nil
}

// s4ArchQ5KRow computes one Q5_K output value: s4ArchQ4KRow with the 5-bit
// unpack. Each 16-element half gets its extra bits from a wrapping multiply
// (code = nibble − 16·s, 0..31), giving one dot per half, summed and scaled
// in the lanes with one reduction per super-block. All integer steps are
// exact in int32.
//
// Element r's extra bit is bit r&7 of qh[r>>3], so sub-block g's 32 bits are
// the u32 at w[4+4g].
func s4ArchQ5KRow(row []byte, aq []int8, xb []int16, dx []float64, t s4Tail) float32 {
	fused := t.ko == kF32
	pow16Lo := archsimd.LoadInt16x8(q5Pow16Lo[:])
	pow16Hi := archsimd.LoadInt16x8(q5Pow16Hi[:])
	var p [8]float64
	var sum float64
	for s := 0; s < len(dx); s++ {
		w := row[s*176:][:176]
		hd := binary.LittleEndian.Uint16(w)
		ud, ed := uint32(hd), uint32(hd)>>10&31
		var d float64
		if ed == 0 || ed == 31 {
			d = float64(s4F16Decode(hd))
		} else {
			d = float64(math.Float32frombits(ud>>15<<31 | (ed+112)<<23 | ud&0x3FF<<13))
		}
		hdmin := binary.LittleEndian.Uint16(w[2:])
		udmin, edmin := uint32(hdmin), uint32(hdmin)>>10&31
		var dmin float64
		if edmin == 0 || edmin == 31 {
			dmin = float64(s4F16Decode(hdmin))
		} else {
			dmin = float64(math.Float32frombits(udmin>>15<<31 | (edmin+112)<<23 | udmin&0x3FF<<13))
		}
		q := aq[s*256:][:256]
		xbs := xb[s*16:][:16]
		dxs := dx[s]
		// gather the scales and minimums
		var scs, mns [8]int32
		scs[0], mns[0] = int32(w[36]&63), int32(w[40]&63)
		scs[1], mns[1] = int32(w[37]&63), int32(w[41]&63)
		scs[2], mns[2] = int32(w[38]&63), int32(w[42]&63)
		scs[3], mns[3] = int32(w[39]&63), int32(w[43]&63)
		scs[4] = int32(w[44]&0xF) | int32(w[36]>>6)<<4
		mns[4] = int32(w[44]>>4) | int32(w[40]>>6)<<4
		scs[5] = int32(w[45]&0xF) | int32(w[37]>>6)<<4
		mns[5] = int32(w[45]>>4) | int32(w[41]>>6)<<4
		scs[6] = int32(w[46]&0xF) | int32(w[38]>>6)<<4
		mns[6] = int32(w[46]>>4) | int32(w[42]>>6)<<4
		scs[7] = int32(w[47]&0xF) | int32(w[39]>>6)<<4
		mns[7] = int32(w[47]>>4) | int32(w[43]>>6)<<4
		accM := archsimd.BroadcastInt32x8(0)
		c0F8 := archsimd.BroadcastInt16x8(0x0F)
		cFF8 := archsimd.BroadcastInt16x8(0xFF)
		// Four 32-byte chunks of two sub-blocks each (even in the low nibbles, odd in
		// the high). Each 16-element half's extra bits come from the wrapping
		// multiply: lanes 0..7 from the low half of the bit word, 8..15 from the high
		// half.
		for _, c := range [4]int{0, 1, 2, 3} {
			wo, qo := 48+c*32, c*64
			wv := archsimd.LoadInt8x32(int8View(w[wo : wo+32]))
			cl, ch := wv.GetLo().ExtendToInt16(), wv.GetHi().ExtendToInt16()
			qhEven := binary.LittleEndian.Uint32(w[4+8*c:])
			qhOdd := binary.LittleEndian.Uint32(w[8+8*c:])
			// sub-block 2c: low nibbles; the two halves' dot vectors are summed and
			// scaled in the lanes
			qhLo, qhHi := int16(uint16(qhEven)), int16(uint16(qhEven>>16))
			sbALo := archsimd.BroadcastInt16x8(qhLo).Mul(pow16Lo).ShiftAllRight(15)
			sbAHi := archsimd.BroadcastInt16x8(qhLo).Mul(pow16Hi).ShiftAllRight(15)
			sbBLo := archsimd.BroadcastInt16x8(qhHi).Mul(pow16Lo).ShiftAllRight(15)
			sbBHi := archsimd.BroadcastInt16x8(qhHi).Mul(pow16Hi).ShiftAllRight(15)
			dv := dot16(cl.GetLo().And(c0F8), cl.GetHi().And(c0F8), sbALo, sbAHi, q[qo:qo+16]).
				Add(dot16(ch.GetLo().And(c0F8), ch.GetHi().And(c0F8), sbBLo, sbBHi, q[qo+16:qo+32]))
			accM = accM.Add(dv.Mul(archsimd.BroadcastInt32x8(scs[2*c])))
			// sub-block 2c+1: high nibbles, extra bits from qhOdd
			qhLo, qhHi = int16(uint16(qhOdd)), int16(uint16(qhOdd>>16))
			sbALo = archsimd.BroadcastInt16x8(qhLo).Mul(pow16Lo).ShiftAllRight(15)
			sbAHi = archsimd.BroadcastInt16x8(qhLo).Mul(pow16Hi).ShiftAllRight(15)
			sbBLo = archsimd.BroadcastInt16x8(qhHi).Mul(pow16Lo).ShiftAllRight(15)
			sbBHi = archsimd.BroadcastInt16x8(qhHi).Mul(pow16Hi).ShiftAllRight(15)
			dv = dot16(cl.GetLo().And(cFF8).ShiftAllRight(4), cl.GetHi().And(cFF8).ShiftAllRight(4), sbALo, sbAHi, q[qo+32:qo+48]).
				Add(dot16(ch.GetLo().And(cFF8).ShiftAllRight(4), ch.GetHi().And(cFF8).ShiftAllRight(4), sbBLo, sbBHi, q[qo+48:qo+64]))
			accM = accM.Add(dv.Mul(archsimd.BroadcastInt32x8(scs[2*c+1])))
		}
		main := int64(reduceInReg(accM))
		// offset sum: minimum × the sub-block's activation code sum
		offs := int64(mns[0])*(int64(xbs[0])+int64(xbs[1])) + int64(mns[1])*(int64(xbs[2])+int64(xbs[3])) +
			int64(mns[2])*(int64(xbs[4])+int64(xbs[5])) + int64(mns[3])*(int64(xbs[6])+int64(xbs[7])) +
			int64(mns[4])*(int64(xbs[8])+int64(xbs[9])) + int64(mns[5])*(int64(xbs[10])+int64(xbs[11])) +
			int64(mns[6])*(int64(xbs[12])+int64(xbs[13])) + int64(mns[7])*(int64(xbs[14])+int64(xbs[15]))
		// the two-part term
		mainPart := (d * dxs) * float64(main)
		part := (dmin * dxs) * float64(offs)
		v := mainPart - part
		if fused {
			w32 := float32(v)
			if !t.lanes {
				sum = float64(float32(sum) + w32)
			} else {
				p[s%8] = float64(float32(p[s%8]) + w32)
			}
			continue
		}
		wire := s4WireRNE(v, t.ko)
		if !t.lanes {
			sum = s4AddRNE(sum, wire, t.ko)
		} else {
			p[s%8] = s4AddRNE(p[s%8], wire, t.ko)
		}
	}
	if t.lanes {
		if fused {
			l := (float32(p[0]) + float32(p[1])) + (float32(p[2]) + float32(p[3]))
			h := (float32(p[4]) + float32(p[5])) + (float32(p[6]) + float32(p[7]))
			sum = float64(l + h)
		} else {
			sum = s4AddRNE(s4AddRNE(s4AddRNE(p[0], p[1], t.ko), s4AddRNE(p[2], p[3], t.ko), t.ko),
				s4AddRNE(s4AddRNE(p[4], p[5], t.ko), s4AddRNE(p[6], p[7], t.ko), t.ko), t.ko)
		}
	}
	if fused {
		return float32(sum)
	}
	return t.out(sum, t.ko)
}

// dot16 is the dot product of one 16-element half of a sub-block, with the
// extra code bits taken from sbLo (lanes 0..7) and sbHi (8..15). Exact in
// int32.
func dot16(nibLo, nibHi, sbLo, sbHi archsimd.Int16x8, aq []int8) archsimd.Int32x8 {
	zero := archsimd.BroadcastInt16x16(0)
	code := zero.SetLo(nibLo.Sub(sbLo.ShiftAllLeft(4))).SetHi(nibHi.Sub(sbHi.ShiftAllLeft(4)))
	qv := archsimd.LoadInt8x16(aq[:16]).ExtendToInt16()
	return code.DotProductPairs(qv)
}

// s4ServeArchQ2K serves native Q2_K weights with k8 activations: 16
// sub-blocks of 16 two-bit codes per super-block, each with a scale (low
// nibble) and minimum (high nibble), and one F32 two-part scale step. Widths
// must be whole super-blocks.
func s4ServeArchQ2K(s S4Source) *s4Path {
	p := s.policy
	if !s4FastRounding(p) || s.plan.read != "q2_k" || s4MemKind(s.src) != "q2_k" || s.plan.act != "k8" ||
		!s4IsInt(p.Products) || !s4IsInt(p.Accumulator) || s.Cols()%256 != 0 {
		return nil
	}
	// An i8 products type cannot hold the activation codes. An i16 accumulator
	// saturates per operation, which s4ExactCodes does not detect for these small
	// codes, so only i32 and i64 are served.
	if !s4ExactCodes(s.plan.wMult, s.plan.xMult, p) || s4KindOf(p.Products) == kI8 {
		return nil
	}
	if ka := s4KindOf(p.Accumulator); ka != kI32 && ka != kI64 {
		return nil
	}
	return &s4Path{name: "archsimd-q2k", fused: "read: Q2_K codes unpacked in registers; multiply+accumulate in i32 lanes with the sub-block scale step; one F32 two-part scale step per superblock; total",
		arith: s4ArithNote("products", s4KindOf(p.Products), "i32") + "; " + s4ArithNote("accumulator", s4KindOf(p.Accumulator), "i32") + "; scale f32: native; " + s4ArithNote("output", s4KindOf(p.Output), ""),
		prep:  s4ArchQ2KGEMM}
}

func s4ArchQ2KGEMM(p *Pool, s S4Source, x, y []float32, batch int, tag int) (*s4Job, error) {
	acts, err := s4ActRows(s, x, batch)
	if err != nil {
		return nil, err
	}
	n := s.Cols()
	ns := n / 256
	aq := make([]int8, batch*n)
	xb := make([]int16, batch*ns*16)
	dx := make([]float64, batch*ns)
	for j, a := range acts {
		copy(aq[j*n:], a.k8c)
		for b := 0; b < ns; b++ {
			dx[j*ns+b] = float64(a.k8d[b])
			copy(xb[j*ns*16+b*16:], a.k8s[b*16:(b+1)*16])
		}
	}
	t := newS4Tail(s.policy, s.plan.wMult)
	v := s.src.(QuantView)
	span := v.rowSpan()
	nan := newS4NaNRows(s, x, batch)
	var errs s4Errs
	job := &s4Job{errs: &errs}
	if batch > 1 {
		// Batched: each super-block's codes unpack once and the activations widen
		// once per call. Chunk c holds sub-blocks 8(c/2)+(c%2)+2k at shift 2k.
		fused := t.ko == kF32
		fast4 := fused && !t.lanes // the 4-row vector group serves the default order and output
		aqw := make([]int16, batch*n)
		for j := 0; j < batch; j++ {
			src, dst := aq[j*n:(j+1)*n], aqw[j*n:(j+1)*n]
			i := 0
			for ; i+32 <= n; i += 32 {
				wv := archsimd.LoadInt8x32(src[i : i+32])
				wv.GetLo().ExtendToInt16().Store(dst[i : i+16])
				wv.GetHi().ExtendToInt16().Store(dst[i+16 : i+32])
			}
			for ; i < n; i++ {
				dst[i] = int16(src[i])
			}
		}
		c3v := archsimd.BroadcastInt16x16(3)
		job.rows = func(start, end int) {
			accs := make([]float64, batch*8)
			acc32 := make([]float32, batch) // the 4-row groups' F32 accumulators
			var codes [256]int16
			for r := start; r < end; r++ {
				row := v.bytes[r*span : (r+1)*span]
				for i := range accs {
					accs[i] = 0
				}
				clear(acc32)
				for s := 0; s < ns; s++ {
					w := row[s*84:][:84]
					hd := binary.LittleEndian.Uint16(w[80:])
					ud, ed := uint32(hd), uint32(hd)>>10&31
					var d float64
					if ed == 0 || ed == 31 {
						d = float64(s4F16Decode(hd))
					} else {
						d = float64(math.Float32frombits(ud>>15<<31 | (ed+112)<<23 | ud&0x3FF<<13))
					}
					hdmin := binary.LittleEndian.Uint16(w[82:])
					udmin, edmin := uint32(hdmin), uint32(hdmin)>>10&31
					var dmin float64
					if edmin == 0 || edmin == 31 {
						dmin = float64(s4F16Decode(hdmin))
					} else {
						dmin = float64(math.Float32frombits(udmin>>15<<31 | (edmin+112)<<23 | udmin&0x3FF<<13))
					}
					// the 16 sub-block code vectors unpack once
					for half := 0; half < 2; half++ {
						for par := 0; par < 2; par++ {
							wo := 16 + half*32 + par*16
							qv := archsimd.LoadInt8x16(int8View(w[wo : wo+16])).ExtendToInt16()
							for k := 0; k < 4; k++ {
								gsi := half*8 + par + 2*k
								// Multiply each code by its sub-block scale as it is stored (≤ 45).
								qv.ShiftAllRight(uint64(2 * k)).And(c3v).
									Mul(archsimd.BroadcastInt16x16(int16(w[gsi] & 0xF))).
									Store(codes[gsi*16 : gsi*16+16])
							}
						}
					}
					j := 0
					if fast4 {
						// Four activation rows, with the offset sum (16 minimums against each row's
						// 16 activation code sums, one VPMADDWD) and the two-part F32 term
						// float32(t1·main) − float32(p1·offs). The integer sums are exact.
						var mnx [16]int16
						for i := range mnx {
							mnx[i] = int16(w[i] >> 4)
						}
						mnv := archsimd.LoadInt16x16Array(&mnx)
						d32, dmin32 := archsimd.BroadcastFloat32x4(float32(d)), archsimd.BroadcastFloat32x4(float32(dmin))
						for ; j+4 <= batch; j += 4 {
							a0, a1, a2, a3 := s4Dots4x256(codes[:], aqw[j*n+s*256:], aqw[(j+1)*n+s*256:], aqw[(j+2)*n+s*256:], aqw[(j+3)*n+s*256:])
							xo := (j*ns + s) * 16
							o0 := mnv.DotProductPairs(archsimd.LoadInt16x16(xb[xo : xo+16]))
							o1 := mnv.DotProductPairs(archsimd.LoadInt16x16(xb[xo+ns*16 : xo+ns*16+16]))
							o2 := mnv.DotProductPairs(archsimd.LoadInt16x16(xb[xo+2*ns*16 : xo+2*ns*16+16]))
							o3 := mnv.DotProductPairs(archsimd.LoadInt16x16(xb[xo+3*ns*16 : xo+3*ns*16+16]))
							mainV := s4Sum4(a0, a1, a2, a3)
							offsV := s4Sum4(o0, o1, o2, o3)
							dxa := [4]float32{float32(dx[j*ns+s]), float32(dx[(j+1)*ns+s]), float32(dx[(j+2)*ns+s]), float32(dx[(j+3)*ns+s])}
							dxv := archsimd.LoadFloat32x4Array(&dxa)
							term := d32.Mul(dxv).Mul(mainV.ConvertToFloat32())
							part := dmin32.Mul(dxv).Mul(offsV.ConvertToFloat32())
							w32 := term.Sub(part)
							archsimd.LoadFloat32x4(acc32[j : j+4]).Add(w32).Store(acc32[j : j+4])
						}
					}
					for ; j < batch; j++ {
						q := aqw[j*n+s*256:][:256]
						accM := archsimd.BroadcastInt32x8(0)
						for gsi := 0; gsi < 16; gsi++ {
							dt := archsimd.LoadInt16x16(codes[gsi*16 : gsi*16+16]).
								DotProductPairs(archsimd.LoadInt16x16(q[gsi*16 : gsi*16+16]))
							accM = accM.Add(dt)
						}
						main := int64(reduceInReg(accM))
						// offset sum: minimum × the sub-block's activation code sum
						xbj := xb[j*ns*16+s*16 : j*ns*16+s*16+16]
						var offs int64
						for gsi := 0; gsi < 16; gsi++ {
							offs += int64(w[gsi]>>4) * int64(xbj[gsi])
						}
						// two-part term in F32, rounding after each operation
						main32, offs32 := float32(main), float32(offs)
						t1 := float32(float32(d) * float32(dx[j*ns+s]))
						term := float32(t1 * main32)
						p1 := float32(float32(dmin) * float32(dx[j*ns+s]))
						part := float32(p1 * offs32)
						vv := float64(float32(term - part))
						if fused {
							w32 := float32(vv)
							if !t.lanes {
								accs[j*8] = float64(float32(accs[j*8]) + w32)
							} else {
								accs[j*8+s%8] = float64(float32(accs[j*8+s%8]) + w32)
							}
							continue
						}
						wire := s4WireRNE(vv, t.ko)
						if !t.lanes {
							accs[j*8] = s4AddRNE(accs[j*8], wire, t.ko)
						} else {
							accs[j*8+s%8] = s4AddRNE(accs[j*8+s%8], wire, t.ko)
						}
					}
				}
				for j := 0; j < batch; j++ {
					if fast4 && j < batch&^3 {
						y[r*batch+j] = acc32[j]
						continue
					}
					a := accs[j*8 : j*8+8]
					if t.lanes {
						if fused {
							l := (float32(a[0]) + float32(a[1])) + (float32(a[2]) + float32(a[3]))
							h := (float32(a[4]) + float32(a[5])) + (float32(a[6]) + float32(a[7]))
							y[r*batch+j] = float32(float64(l + h))
						} else {
							y[r*batch+j] = t.out(s4AddRNE(s4AddRNE(s4AddRNE(a[0], a[1], t.ko), s4AddRNE(a[2], a[3], t.ko), t.ko),
								s4AddRNE(s4AddRNE(a[4], a[5], t.ko), s4AddRNE(a[6], a[7], t.ko), t.ko), t.ko), t.ko)
						}
					} else {
						if fused {
							y[r*batch+j] = float32(a[0])
						} else {
							y[r*batch+j] = t.out(a[0], t.ko)
						}
					}
				}
				if err := nan.fix(r, y); err != nil {
					errs.set(r, err)
					return
				}
			}
		}
		return job, nil
	}
	job.rows = func(start, end int) {
		for r := start; r < end; r++ {
			row := v.bytes[r*span : (r+1)*span]
			for j := 0; j < batch; j++ {
				y[r*batch+j] = s4ArchQ2KRow(row, aq[j*n:], xb[j*ns*16:(j+1)*ns*16], dx[j*ns:(j+1)*ns], t)
			}
			if err := nan.fix(r, y); err != nil {
				errs.set(r, err)
				return
			}
		}
	}
	return job, nil
}

// s4ArchQ2KRow computes one Q2_K output value. The 2-bit packing is
// transposed, so each 16-byte chunk holds four sub-blocks (chunk c holds
// 8(c/2)+(c%2)+2k at shift 2k), each one shift and mask away. Every integer
// step is far within int32.
func s4ArchQ2KRow(row []byte, aq []int8, xb []int16, dx []float64, t s4Tail) float32 {
	fused := t.ko == kF32
	c3v := archsimd.BroadcastInt16x16(3)
	var p [8]float64
	var sum float64
	for s := 0; s < len(dx); s++ {
		w := row[s*84:][:84]
		hd := binary.LittleEndian.Uint16(w[80:])
		ud, ed := uint32(hd), uint32(hd)>>10&31
		var d float64
		if ed == 0 || ed == 31 {
			d = float64(s4F16Decode(hd))
		} else {
			d = float64(math.Float32frombits(ud>>15<<31 | (ed+112)<<23 | ud&0x3FF<<13))
		}
		hdmin := binary.LittleEndian.Uint16(w[82:])
		udmin, edmin := uint32(hdmin), uint32(hdmin)>>10&31
		var dmin float64
		if edmin == 0 || edmin == 31 {
			dmin = float64(s4F16Decode(hdmin))
		} else {
			dmin = float64(math.Float32frombits(udmin>>15<<31 | (edmin+112)<<23 | udmin&0x3FF<<13))
		}
		q := aq[s*256:][:256]
		xbs := xb[s*16:][:16]
		dxs := dx[s]
		accM := archsimd.BroadcastInt32x8(0)
		for half := 0; half < 2; half++ {
			for par := 0; par < 2; par++ {
				wo := 16 + half*32 + par*16
				qv := archsimd.LoadInt8x16(int8View(w[wo : wo+16])).ExtendToInt16()
				for k := 0; k < 4; k++ {
					gsi := half*8 + par + 2*k
					code := qv.ShiftAllRight(uint64(2 * k)).And(c3v)
					q16 := archsimd.LoadInt8x16(q[gsi*16 : gsi*16+16]).ExtendToInt16()
					// accumulate the scaled dot in the lanes; reduce once per super-block
					accM = accM.Add(code.DotProductPairs(q16).
						Mul(archsimd.BroadcastInt32x8(int32(w[gsi] & 0xF))))
				}
			}
		}
		main := int64(reduceInReg(accM))
		// offset sum: minimum × the sub-block's activation code sum
		var offs int64
		for gsi := 0; gsi < 16; gsi++ {
			offs += int64(w[gsi]>>4) * int64(xbs[gsi])
		}
		// two-part term in F32, rounding after each operation
		main32, offs32 := float32(main), float32(offs)
		t1 := float32(float32(d) * float32(dxs))
		term := float32(t1 * main32)
		p1 := float32(float32(dmin) * float32(dxs))
		part := float32(p1 * offs32)
		v := float64(float32(term - part))
		if fused {
			w32 := float32(v)
			if !t.lanes {
				sum = float64(float32(sum) + w32)
			} else {
				p[s%8] = float64(float32(p[s%8]) + w32)
			}
			continue
		}
		wire := s4WireRNE(v, t.ko)
		if !t.lanes {
			sum = s4AddRNE(sum, wire, t.ko)
		} else {
			p[s%8] = s4AddRNE(p[s%8], wire, t.ko)
		}
	}
	if t.lanes {
		if fused {
			l := (float32(p[0]) + float32(p[1])) + (float32(p[2]) + float32(p[3]))
			h := (float32(p[4]) + float32(p[5])) + (float32(p[6]) + float32(p[7]))
			sum = float64(l + h)
		} else {
			sum = s4AddRNE(s4AddRNE(s4AddRNE(p[0], p[1], t.ko), s4AddRNE(p[2], p[3], t.ko), t.ko),
				s4AddRNE(s4AddRNE(p[4], p[5], t.ko), s4AddRNE(p[6], p[7], t.ko), t.ko), t.ko)
		}
	}
	if fused {
		return float32(sum)
	}
	return t.out(sum, t.ko)
}

// s4ServeArchQ3K serves native Q3_K weights with k8 activations: as Q2_K with
// signed codes (the 2-bit value, minus 4 unless the element's hmask bit is
// set) and 16 shuffled scales per super-block. No minimum; one F32 scale step
// per super-block.
func s4ServeArchQ3K(s S4Source) *s4Path {
	p := s.policy
	if !s4FastRounding(p) || s.plan.read != "q3_k" || s4MemKind(s.src) != "q3_k" || s.plan.act != "k8" ||
		!s4IsInt(p.Products) || !s4IsInt(p.Accumulator) || s.Cols()%256 != 0 {
		return nil
	}
	// An i8 products type cannot hold the activation codes. An i16 accumulator
	// saturates per operation, which s4ExactCodes does not detect for these small
	// codes, so only i32 and i64 are served.
	if !s4ExactCodes(s.plan.wMult, s.plan.xMult, p) || s4KindOf(p.Products) == kI8 {
		return nil
	}
	if ka := s4KindOf(p.Accumulator); ka != kI32 && ka != kI64 {
		return nil
	}
	return &s4Path{name: "archsimd-q3k", fused: "read: Q3_K codes unpacked in registers (hmask nibble, scale unshuffle); multiply+accumulate in i32 lanes with the sub-block scale step; one F32 scale step per superblock; total",
		arith: s4ArithNote("products", s4KindOf(p.Products), "i32") + "; " + s4ArithNote("accumulator", s4KindOf(p.Accumulator), "i32") + "; scale f32: native; " + s4ArithNote("output", s4KindOf(p.Output), ""),
		prep:  s4ArchQ3KGEMM}
}

func s4ArchQ3KGEMM(p *Pool, s S4Source, x, y []float32, batch int, tag int) (*s4Job, error) {
	acts, err := s4ActRows(s, x, batch)
	if err != nil {
		return nil, err
	}
	n := s.Cols()
	ns := n / 256
	aq := make([]int8, batch*n)
	dx := make([]float64, batch*ns)
	for j, a := range acts {
		copy(aq[j*n:], a.k8c)
		for b := 0; b < ns; b++ {
			dx[j*ns+b] = float64(a.k8d[b])
		}
	}
	t := newS4Tail(s.policy, s.plan.wMult)
	v := s.src.(QuantView)
	span := v.rowSpan()
	nan := newS4NaNRows(s, x, batch)
	var errs s4Errs
	job := &s4Job{errs: &errs}
	if batch > 1 {
		// Batched: each super-block's codes unpack once and the activations widen
		// once per call.
		fused := t.ko == kF32
		fast4 := fused && !t.lanes // the 4-row vector group serves the default order and output
		aqw := make([]int16, batch*n)
		for j := 0; j < batch; j++ {
			src, dst := aq[j*n:(j+1)*n], aqw[j*n:(j+1)*n]
			i := 0
			for ; i+32 <= n; i += 32 {
				wv := archsimd.LoadInt8x32(src[i : i+32])
				wv.GetLo().ExtendToInt16().Store(dst[i : i+16])
				wv.GetHi().ExtendToInt16().Store(dst[i+16 : i+32])
			}
			for ; i < n; i++ {
				dst[i] = int16(src[i])
			}
		}
		c3v := archsimd.BroadcastInt16x16(3)
		c4v := archsimd.BroadcastInt16x16(4)
		c1v := archsimd.BroadcastInt16x16(1)
		job.rows = func(start, end int) {
			accs := make([]float64, batch*8)
			acc32 := make([]float32, batch) // the 4-row groups' F32 accumulators
			var codes [256]int16
			for r := start; r < end; r++ {
				row := v.bytes[r*span : (r+1)*span]
				for i := range accs {
					accs[i] = 0
				}
				clear(acc32)
				for s := 0; s < ns; s++ {
					w := row[s*110:][:110]
					hd := binary.LittleEndian.Uint16(w[108:])
					ud, ed := uint32(hd), uint32(hd)>>10&31
					var d float64
					if ed == 0 || ed == 31 {
						d = float64(s4F16Decode(hd))
					} else {
						d = float64(math.Float32frombits(ud>>15<<31 | (ed+112)<<23 | ud&0x3FF<<13))
					}
					// unpack the shuffled scales (as s4Q3KScales)
					var aux [3]uint32
					for i := range aux {
						aux[i] = binary.LittleEndian.Uint32(w[96+4*i:])
					}
					const kmask1 = 0x03030303
					const kmask2 = 0x0f0f0f0f
					tmp := aux[2]
					words := [4]uint32{
						(aux[0] & kmask2) | ((tmp & kmask1) << 4),
						(aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4),
						((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4),
						((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4),
					}
					var scs [16]int32
					for i := range scs {
						scs[i] = int32(int8(uint8(words[i/4]>>(8*(i%4))))) - 32
					}
					// Unpack the 16 sub-block code vectors once: 2-bit value − 4 + 4·hmask bit,
					// the bit taken from hmask byte r%32.
					for half := 0; half < 2; half++ {
						for par := 0; par < 2; par++ {
							wo := 32 + half*32 + par*16
							qv := archsimd.LoadInt8x16(int8View(w[wo : wo+16])).ExtendToInt16()
							hv := archsimd.LoadInt8x16(int8View(w[par*16 : par*16+16])).ExtendToInt16()
							for k := 0; k < 4; k++ {
								gsi := half*8 + par + 2*k
								qb := uint64(4*half + k)
								bit := hv.ShiftAllRight(qb).And(c1v)
								// Multiply each code by its sub-block scale as it is stored (≤ 128 in
								// magnitude).
								qv.ShiftAllRight(uint64(2 * k)).And(c3v).Sub(c4v).Add(bit.ShiftAllLeft(2)).
									Mul(archsimd.BroadcastInt16x16(int16(scs[gsi]))).
									Store(codes[gsi*16 : gsi*16+16])
							}
						}
					}
					j := 0
					if fast4 {
						// Four activation rows share the code loads and one reduction tree, with the
						// F32 term float32(d·dx)·float32(main) and running sum as 4-lane operations
						// in the scalar loop's order.
						d32 := archsimd.BroadcastFloat32x4(float32(d))
						for ; j+4 <= batch; j += 4 {
							a0, a1, a2, a3 := s4Dots4x256(codes[:], aqw[j*n+s*256:], aqw[(j+1)*n+s*256:], aqw[(j+2)*n+s*256:], aqw[(j+3)*n+s*256:])
							mainV := s4Sum4(a0, a1, a2, a3)
							dxa := [4]float32{float32(dx[j*ns+s]), float32(dx[(j+1)*ns+s]), float32(dx[(j+2)*ns+s]), float32(dx[(j+3)*ns+s])}
							t1 := d32.Mul(archsimd.LoadFloat32x4Array(&dxa))
							w32 := t1.Mul(mainV.ConvertToFloat32())
							archsimd.LoadFloat32x4(acc32[j : j+4]).Add(w32).Store(acc32[j : j+4])
						}
					}
					for ; j < batch; j++ {
						q := aqw[j*n+s*256:][:256]
						accM := archsimd.BroadcastInt32x8(0)
						for gsi := 0; gsi < 16; gsi++ {
							dt := archsimd.LoadInt16x16(codes[gsi*16 : gsi*16+16]).
								DotProductPairs(archsimd.LoadInt16x16(q[gsi*16 : gsi*16+16]))
							accM = accM.Add(dt)
						}
						main := int64(reduceInReg(accM))
						// the F32 term
						t1 := float32(float32(d) * float32(dx[j*ns+s]))
						vv := float64(float32(t1 * float32(main)))
						if fused {
							w32 := float32(vv)
							if !t.lanes {
								accs[j*8] = float64(float32(accs[j*8]) + w32)
							} else {
								accs[j*8+s%8] = float64(float32(accs[j*8+s%8]) + w32)
							}
							continue
						}
						wire := s4WireRNE(vv, t.ko)
						if !t.lanes {
							accs[j*8] = s4AddRNE(accs[j*8], wire, t.ko)
						} else {
							accs[j*8+s%8] = s4AddRNE(accs[j*8+s%8], wire, t.ko)
						}
					}
				}
				for j := 0; j < batch; j++ {
					if fast4 && j < batch&^3 {
						y[r*batch+j] = acc32[j]
						continue
					}
					a := accs[j*8 : j*8+8]
					if t.lanes {
						if fused {
							l := (float32(a[0]) + float32(a[1])) + (float32(a[2]) + float32(a[3]))
							h := (float32(a[4]) + float32(a[5])) + (float32(a[6]) + float32(a[7]))
							y[r*batch+j] = float32(float64(l + h))
						} else {
							y[r*batch+j] = t.out(s4AddRNE(s4AddRNE(s4AddRNE(a[0], a[1], t.ko), s4AddRNE(a[2], a[3], t.ko), t.ko),
								s4AddRNE(s4AddRNE(a[4], a[5], t.ko), s4AddRNE(a[6], a[7], t.ko), t.ko), t.ko), t.ko)
						}
					} else {
						if fused {
							y[r*batch+j] = float32(a[0])
						} else {
							y[r*batch+j] = t.out(a[0], t.ko)
						}
					}
				}
				if err := nan.fix(r, y); err != nil {
					errs.set(r, err)
					return
				}
			}
		}
		return job, nil
	}
	job.rows = func(start, end int) {
		for r := start; r < end; r++ {
			row := v.bytes[r*span : (r+1)*span]
			for j := 0; j < batch; j++ {
				y[r*batch+j] = s4ArchQ3KRow(row, aq[j*n:], dx[j*ns:(j+1)*ns], t)
			}
			if err := nan.fix(r, y); err != nil {
				errs.set(r, err)
				return
			}
		}
	}
	return job, nil
}

// s4ArchQ3KRow computes one Q3_K output value: s4ArchQ2KRow's layout with the
// hmask adjustment and the 16 signed scales unshuffled per super-block. Every
// integer step is far within int32.
func s4ArchQ3KRow(row []byte, aq []int8, dx []float64, t s4Tail) float32 {
	fused := t.ko == kF32
	c3v := archsimd.BroadcastInt16x16(3)
	c4v := archsimd.BroadcastInt16x16(4)
	c1v := archsimd.BroadcastInt16x16(1)
	var p [8]float64
	var sum float64
	for s := 0; s < len(dx); s++ {
		w := row[s*110:][:110]
		hd := binary.LittleEndian.Uint16(w[108:])
		ud, ed := uint32(hd), uint32(hd)>>10&31
		var d float64
		if ed == 0 || ed == 31 {
			d = float64(s4F16Decode(hd))
		} else {
			d = float64(math.Float32frombits(ud>>15<<31 | (ed+112)<<23 | ud&0x3FF<<13))
		}
		q := aq[s*256:][:256]
		dxs := dx[s]
		// Unshuffle the scales: three little-endian u32 reads, two masking steps,
		// then the four words as int8 minus 32.
		var aux [3]uint32
		for i := range aux {
			aux[i] = binary.LittleEndian.Uint32(w[96+4*i:])
		}
		const kmask1 = 0x03030303
		const kmask2 = 0x0f0f0f0f
		tmp := aux[2]
		words := [4]uint32{
			(aux[0] & kmask2) | ((tmp & kmask1) << 4),
			(aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4),
			((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4),
			((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4),
		}
		var scs [16]int32
		for i := range scs {
			scs[i] = int32(int8(uint8(words[i/4]>>(8*(i%4))))) - 32
		}
		accM := archsimd.BroadcastInt32x8(0)
		for half := 0; half < 2; half++ {
			for par := 0; par < 2; par++ {
				wo := 32 + half*32 + par*16
				qv := archsimd.LoadInt8x16(int8View(w[wo : wo+16])).ExtendToInt16()
				hv := archsimd.LoadInt8x16(int8View(w[par*16 : par*16+16])).ExtendToInt16()
				for k := 0; k < 4; k++ {
					gsi := half*8 + par + 2*k
					qb := uint64(4*half + k) // the quadrant's hmask bit
					bit := hv.ShiftAllRight(qb).And(c1v)
					code := qv.ShiftAllRight(uint64(2 * k)).And(c3v).Sub(c4v).Add(bit.ShiftAllLeft(2))
					q16 := archsimd.LoadInt8x16(q[gsi*16 : gsi*16+16]).ExtendToInt16()
					// accumulate the scaled dot in the lanes; reduce once per super-block
					accM = accM.Add(code.DotProductPairs(q16).
						Mul(archsimd.BroadcastInt32x8(scs[gsi])))
				}
			}
		}
		main := int64(reduceInReg(accM))
		// the F32 term
		t1 := float32(float32(d) * float32(dxs))
		v := float64(float32(t1 * float32(main)))
		if fused {
			w32 := float32(v)
			if !t.lanes {
				sum = float64(float32(sum) + w32)
			} else {
				p[s%8] = float64(float32(p[s%8]) + w32)
			}
			continue
		}
		wire := s4WireRNE(v, t.ko)
		if !t.lanes {
			sum = s4AddRNE(sum, wire, t.ko)
		} else {
			p[s%8] = s4AddRNE(p[s%8], wire, t.ko)
		}
	}
	if t.lanes {
		if fused {
			l := (float32(p[0]) + float32(p[1])) + (float32(p[2]) + float32(p[3]))
			h := (float32(p[4]) + float32(p[5])) + (float32(p[6]) + float32(p[7]))
			sum = float64(l + h)
		} else {
			sum = s4AddRNE(s4AddRNE(s4AddRNE(p[0], p[1], t.ko), s4AddRNE(p[2], p[3], t.ko), t.ko),
				s4AddRNE(s4AddRNE(p[4], p[5], t.ko), s4AddRNE(p[6], p[7], t.ko), t.ko), t.ko)
		}
	}
	if fused {
		return float32(sum)
	}
	return t.out(sum, t.ko)
}

func s4ServeArchF32(s S4Source) *s4Path {
	p := s.policy
	kp := s4KindOf(p.Products)
	if !s4FastRounding(p) || (s.plan.read != "f32" && s.plan.read != "f16") || (kp != kF32 && kp != kF16) ||
		(s.plan.act != "f32" && s.plan.act != "f16") || s4IsInt(p.Accumulator) {
		return nil
	}
	if s.plan.read == "f16" && s4MemKind(s.src) == "c16" {
		return nil // c16 values are not exact in F32: the reference rounds them straight to F16
	}
	read := "read: weights decoded to F32 per row"
	if q, ok := s.src.(QuantView); ok && q.dtype == D_Q8_0 {
		read = "read: Q8_0 decoded to F32 in registers"
	}
	if q, ok := s.src.(QuantView); ok && q.dtype == D_F16 {
		read = "read: F16 decoded to F32 in registers"
	}
	if s4MemKind(s.src) == s.plan.read {
		read += " (no conversion: memory holds " + s.plan.read + ")"
	}
	return &s4Path{name: "archsimd-f32", fused: read + "; multiply in F32 lanes; accumulate+total",
		arith: s4ArithNote("products", kp, "") + "; " + s4ArithNote("accumulator", s4KindOf(p.Accumulator), "") + "; " + s4ArithNote("output", s4KindOf(p.Output), ""),
		prep:  s4ArchF32GEMM}
}

// s4DecodeQ8Row decodes a Q8_0 row to F32 in registers: each value is
// code × scale, exact in F32 (8-bit code, 11-bit scale).
func s4DecodeQ8Row(row []byte, dst []float32) {
	for b := 0; b < len(dst)/32; b++ {
		block := row[b*34:][:34]
		d := archsimd.BroadcastFloat32x8(F16ToF32(binary.LittleEndian.Uint16(block)))
		for half := 0; half < 2; half++ {
			codes := archsimd.LoadInt8x16(int8View(block[2+half*16:][:16])).ExtendToInt16()
			o := dst[b*32+half*16:]
			codes.GetLo().ExtendToInt32().ConvertToFloat32().Mul(d).Store(o[:8])
			codes.GetHi().ExtendToInt32().ConvertToFloat32().Mul(d).Store(o[8:16])
		}
	}
}

// The grouped F32 chains. With an F32 accumulator in element order each
// result is a serial chain of F32 adds of float32(w[i]·act[i]). Chains of
// different activation rows are independent, so the activations are
// transposed once per call into groups of rows (t[i*8+k] is row k's element
// i) and each vector lane carries one row's chain, with a separate multiply
// and add (no FMA) in the same element order.
func s4F32Chains4(w, t0, t1, t2, t3 []float32, n int) (a0, a1, a2, a3 archsimd.Float32x8) {
	w = w[:n]
	t0, t1, t2, t3 = t0[:n*8], t1[:n*8], t2[:n*8], t3[:n*8]
	for i := 0; i < n; i++ {
		wv := archsimd.BroadcastFloat32x8(w[i])
		a0 = a0.Add(wv.Mul(archsimd.LoadFloat32x8(t0[i*8 : i*8+8])))
		a1 = a1.Add(wv.Mul(archsimd.LoadFloat32x8(t1[i*8 : i*8+8])))
		a2 = a2.Add(wv.Mul(archsimd.LoadFloat32x8(t2[i*8 : i*8+8])))
		a3 = a3.Add(wv.Mul(archsimd.LoadFloat32x8(t3[i*8 : i*8+8])))
	}
	return
}

func s4F32Chains1(w, t0 []float32, n int) (a0 archsimd.Float32x8) {
	w, t0 = w[:n], t0[:n*8]
	for i := 0; i < n; i++ {
		a0 = a0.Add(archsimd.BroadcastFloat32x8(w[i]).Mul(archsimd.LoadFloat32x8(t0[i*8 : i*8+8])))
	}
	return
}

func s4F32Chains4Lane(w, t0 []float32, n int) (a0 archsimd.Float32x4) {
	w, t0 = w[:n], t0[:n*4]
	for i := 0; i < n; i++ {
		a0 = a0.Add(archsimd.BroadcastFloat32x4(w[i]).Mul(archsimd.LoadFloat32x4(t0[i*4 : i*4+4])))
	}
	return
}

// s4F32Transpose lays rows [j0, j0+width) of acts (n columns) out as
// dst[i*width+k] = acts[(j0+k)*n+i].
func s4F32Transpose(dst, acts []float32, n, j0, width int) {
	for k := 0; k < width; k++ {
		src := acts[(j0+k)*n:][:n]
		for i, v := range src {
			dst[i*width+k] = v
		}
	}
}

func s4ArchF32GEMM(p *Pool, s S4Source, x, y []float32, batch int, tag int) (*s4Job, error) {
	n := s.Cols()
	pol := s.policy
	f16 := s4KindOf(pol.Products) == kF16
	// An operand holds its resolved kind's values and rounds only on entering a
	// narrower type: activations round to F16 when their kind is f16 or f16
	// products take f32 activations, and weights likewise.
	w16 := s.plan.read == "f16" || (f16 && s.plan.read == "f32")
	a16 := s.plan.act == "f16" || f16
	t := newS4Tail(pol, s.plan.wMult)
	acts := x
	if a16 {
		acts = append([]float32(nil), x...)
		s4F16RNESlice(acts)
	}
	fast := !f16 && t.ka == kF32
	nan := newS4NaNRows(s, x, batch)
	var errs s4Errs
	// With an F32 accumulator in element order each row's sum is one serial chain
	// of F32 adds. For a single activation row, four weight rows run their chains
	// side by side, so the adds do not wait on each other.
	quad := t.ka == kF32 && !t.lanes && batch == 1
	job := &s4Job{errs: &errs}
	// Batched, element order, F32 accumulator and no f16 products: run the
	// activation rows in groups, with the transposed activations built once per
	// call. Remaining rows use the per-row loop.
	groupBatch := fast && !t.lanes && batch >= 4
	ng8, has4, jstart := 0, false, 0
	var t8, t4 []float32
	if groupBatch {
		ng8 = batch / 8
		has4 = batch%8 >= 4
		jstart = ng8 * 8
		if has4 {
			jstart += 4
		}
		buf := f32FromBytes(p.Scratch(tag, jstart*n*4))
		t8 = buf[:ng8*8*n]
		for g := 0; g < ng8; g++ {
			s4F32Transpose(t8[g*n*8:][:n*8], acts, n, g*8, 8)
		}
		if has4 {
			t4 = buf[ng8*8*n:][:4*n]
			s4F32Transpose(t4, acts, n, ng8*8, 4)
		}
	}
	job.rows = func(start, end int) {
		buf := make([]float32, n)
		prods := make([]float32, n)
		var vals [8]float32
		f16c := newS4F16Lanes()
		if quad {
			var qb, qp [4][]float32
			for k := range qb {
				qb[k], qp[k] = make([]float32, n), make([]float32, n)
			}
			act := acts[:n]
			for ; start+4 <= end; start += 4 {
				for k := 0; k < 4; k++ {
					w, err := s4ArchF32Weights(s, start+k, qb[k], w16)
					if err != nil {
						errs.set(start+k, err)
						return
					}
					s4ArchMulRow(w, act, qp[k], f16)
				}
				p0, p1, p2, p3 := qp[0][:n], qp[1][:n], qp[2][:n], qp[3][:n]
				var a0, a1, a2, a3 float32
				for i := range p0 {
					a0 += p0[i]
					a1 += p1[i]
					a2 += p2[i]
					a3 += p3[i]
				}
				for k, a := range [4]float32{a0, a1, a2, a3} {
					y[start+k] = t.out(float64(a), kF32)
					if err := nan.fix(start+k, y); err != nil {
						errs.set(start+k, err)
						return
					}
				}
			}
		}
		fastGroups := groupBatch
		for r := start; r < end; r++ {
			w, err := s4ArchF32Weights(s, r, buf, w16)
			if err != nil {
				errs.set(r, err)
				return
			}
			if fastGroups {
				// grouped chains: each result is the scalar chain's, bit for bit
				var vals [8]float32
				put := func(j0 int, v archsimd.Float32x8) {
					v.StoreArray(&vals)
					for k, a := range vals {
						y[r*batch+j0+k] = t.out(float64(a), kF32)
					}
				}
				g := 0
				for ; g+4 <= ng8; g += 4 {
					a0, a1, a2, a3 := s4F32Chains4(w, t8[g*n*8:], t8[(g+1)*n*8:], t8[(g+2)*n*8:], t8[(g+3)*n*8:], n)
					put(g*8, a0)
					put((g+1)*8, a1)
					put((g+2)*8, a2)
					put((g+3)*8, a3)
				}
				for ; g < ng8; g++ {
					put(g*8, s4F32Chains1(w, t8[g*n*8:], n))
				}
				if has4 {
					var v4 [4]float32
					s4F32Chains4Lane(w, t4, n).StoreArray(&v4)
					for k, a := range v4 {
						y[r*batch+ng8*8+k] = t.out(float64(a), kF32)
					}
				}
			}
			for j := jstart; j < batch; j++ {
				act := acts[j*n:][:n]
				i := 0
				if fast && !t.lanes {
					var acc float32
					for ; i+8 <= n; i += 8 {
						archsimd.LoadFloat32x8(w[i : i+8]).Mul(archsimd.LoadFloat32x8(act[i : i+8])).StoreArray(&vals)
						acc += vals[0]
						acc += vals[1]
						acc += vals[2]
						acc += vals[3]
						acc += vals[4]
						acc += vals[5]
						acc += vals[6]
						acc += vals[7]
					}
					for ; i < n; i++ {
						acc += float32(w[i] * act[i])
					}
					y[r*batch+j] = t.out(float64(acc), kF32)
					continue
				}
				if t.ka == kF32 && t.lanes {
					var accv archsimd.Float32x8
					for ; i+8 <= n; i += 8 {
						prod := archsimd.LoadFloat32x8(w[i : i+8]).Mul(archsimd.LoadFloat32x8(act[i : i+8]))
						if f16 {
							prod = f16c.round(prod)
						}
						accv = accv.Add(prod)
					}
					accv.StoreArray(&vals)
					for ; i < n; i++ {
						v := float32(w[i] * act[i])
						if f16 {
							v = s4F16RNE(v)
						}
						vals[i%8] += v
					}
					acc := ((vals[0] + vals[1]) + (vals[2] + vals[3])) + ((vals[4] + vals[5]) + (vals[6] + vals[7]))
					y[r*batch+j] = t.out(float64(acc), kF32)
					continue
				}
				s4ArchMulRow(w, act, prods, f16)
				y[r*batch+j] = t.float(prods)
			}
			if err := nan.fix(r, y); err != nil {
				errs.set(r, err)
				return
			}
		}
	}
	return job, nil
}

// s4ArchF32Weights is weight row r as the products box reads it: decoded
// exactly to F32 (into buf unless memory already holds F32), then rounded
// to F16 when the products are F16.
func s4ArchF32Weights(s S4Source, r int, buf []float32, f16 bool) ([]float32, error) {
	n := s.Cols()
	var w []float32
	switch src := s.src.(type) {
	case F32Source:
		w = src.data[r*n : (r+1)*n]
	case QuantView:
		switch src.dtype {
		case D_Q8_0:
			s4DecodeQ8Row(src.bytes[r*src.rowSpan():(r+1)*src.rowSpan()], buf)
		case D_F16:
			s4DecodeF16Row(src.bytes[r*src.rowSpan():(r+1)*src.rowSpan()], buf)
			return buf, nil // already F16 values
		default:
			if err := src.DecodeRow(r, buf); err != nil {
				return nil, err
			}
		}
		w = buf
	}
	if f16 {
		if &w[0] != &buf[0] {
			copy(buf, w)
			w = buf
		}
		s4F16RNESlice(w)
	}
	return w, nil
}

// s4ArchMulRow is the Multiply box for one row: F32 lane products, rounded
// to F16 when the products are F16.
func s4ArchMulRow(w, act, prods []float32, f16 bool) {
	n := len(w)
	c := newS4F16Lanes()
	i := 0
	for ; i+8 <= n; i += 8 {
		prod := archsimd.LoadFloat32x8(w[i : i+8]).Mul(archsimd.LoadFloat32x8(act[i : i+8]))
		if f16 {
			prod = c.round(prod)
		}
		prod.Store(prods[i : i+8])
	}
	for ; i < n; i++ {
		prods[i] = float32(w[i] * act[i])
		if f16 {
			prods[i] = s4F16RNE(prods[i])
		}
	}
}

// s4F16Lanes holds the constants of its round method, built once per row rather than
// once per vector. Every compared value is non-negative (the sign is
// masked off), so signed compares, which AVX2 has, give the unsigned
// answer.
type s4F16Lanes struct {
	abs, sign, half, one, mant, max, inf, minNormal, nan archsimd.Int32x8
	halfF                                                archsimd.Float32x8
}

func newS4F16Lanes() s4F16Lanes {
	c := archsimd.BroadcastInt32x8
	return s4F16Lanes{abs: c(0x7fffffff), sign: c(-0x80000000), half: c(0x0fff), one: c(1),
		mant: c(-0x2000), max: c(0x477fe000), inf: c(0x7f800000), minNormal: c(0x38800000),
		nan: c(0x7fc00000), halfF: archsimd.BroadcastFloat32x8(0.5)}
}

// round is s4F16RNE on eight lanes. In F16's normal range it rounds the F32
// significand to 11 bits, ties to even (the carry moves into the exponent
// correctly); below it, adding and removing 0.5 rounds to a multiple of 2⁻²⁴
// (F16's subnormal spacing: 0.5's F32 ulp) in one F32 rounding, ties to even.
// Beyond 65504 the value becomes infinity, and NaN the canonical NaN of the
// reference's F16 boxes.
func (c *s4F16Lanes) round(x archsimd.Float32x8) archsimd.Float32x8 {
	b := x.AsInt32x8()
	a := b.And(c.abs)
	n := a.Add(c.half).Add(a.ShiftAllRight(13).And(c.one)).And(c.mant)
	n = c.inf.IfElse(n.Greater(c.max), n)
	sub := a.AsFloat32x8().Add(c.halfF).Sub(c.halfF).AsInt32x8()
	r := sub.IfElse(c.minNormal.Greater(a), n)
	r = r.Or(b.And(c.sign))
	r = c.nan.IfElse(a.Greater(c.inf), r)
	return r.AsFloat32x8()
}

// s4F16RNESlice rounds every value of v to F16 in place.
func s4F16RNESlice(v []float32) {
	c := newS4F16Lanes()
	i := 0
	for ; i+8 <= len(v); i += 8 {
		c.round(archsimd.LoadFloat32x8(v[i : i+8])).Store(v[i : i+8])
	}
	for ; i < len(v); i++ {
		v[i] = s4F16RNE(v[i])
	}
}

func int16FromBytes(b []byte) []int16 {
	if len(b) == 0 {
		return nil
	}
	return unsafe.Slice((*int16)(unsafe.Pointer(unsafe.SliceData(b))), len(b)/2)
}

func f32FromBytes(b []byte) []float32 {
	if len(b) == 0 {
		return nil
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(unsafe.SliceData(b))), len(b)/4)
}

// uint16View aliases a byte slice as uint16 values (F16 rows: 2-byte
// aligned in every container and allocation the loader makes).
func uint16View(b []byte) []uint16 {
	if len(b) == 0 {
		return nil
	}
	return unsafe.Slice((*uint16)(unsafe.Pointer(unsafe.SliceData(b))), len(b)/2)
}

// s4DecodeF16Row widens an F16 row to F32 in registers, exactly as
// F16ToF32 does: normal values shift into place and rebias, subnormals
// are mantissa × 2⁻²⁴, infinity and NaN keep their mantissa bits.
func s4DecodeF16Row(row []byte, dst []float32) {
	h := uint16View(row)
	c := archsimd.BroadcastInt32x8
	body, exp, mant, signBit := c(0x7fff), c(0x7c00), c(0x3ff), c(0x8000)
	rebias, inf := c(112<<23), c(0x7f800000)
	tiny := archsimd.BroadcastFloat32x8(0x1p-24)
	i := 0
	for ; i+8 <= len(dst); i += 8 {
		u := archsimd.LoadUint16x8(h[i : i+8]).ExtendToUint32().AsInt32x8()
		e := u.And(exp)
		m := u.And(mant)
		r := u.And(body).ShiftAllLeft(13).Add(rebias)
		r = inf.Or(m.ShiftAllLeft(13)).IfElse(e.Equal(exp), r)
		r = m.ConvertToFloat32().Mul(tiny).AsInt32x8().IfElse(e.Equal(c(0)), r)
		r = r.Or(u.And(signBit).ShiftAllLeft(16))
		r.AsFloat32x8().Store(dst[i : i+8])
	}
	for ; i < len(dst); i++ {
		dst[i] = F16ToF32(h[i])
	}
}

func s4ServeArchC4(s S4Source) *s4Path {
	p := s.policy
	if !s4FastRounding(p) || s.plan.read != "c4" || s4MemKind(s.src) != "c4" || !s4ExactCodes(s.plan.wMult, s.plan.xMult, p) || s.plan.act != "c4" ||
		!s4IsInt(p.Products) || !s4IsInt(p.Accumulator) {
		return nil
	}
	if _, _, clamp := s4ProductClamp(s.plan.wMult, s.plan.xMult, p); clamp {
		return nil
	}
	return &s4Path{name: "archsimd-c4", fused: "read+multiply+accumulate in registers (no conversion: memory holds c4); scale+total",
		arith: s4ArithNote("products", s4KindOf(p.Products), "i16") + "; " + s4ArithNote("accumulator", s4KindOf(p.Accumulator), "i32") + "; scale f32: native; " + s4ArithNote("output", s4KindOf(p.Output), ""),
		prep:  s4ArchC4GEMM}
}

// s4C4Block is one c4 block's weight codes (Q4_0 layout: elements 0–15 in
// the low nibbles, 16–31 in the high, each stored plus 8) widened to int16.
func s4C4Block(w []byte, m, eight archsimd.Int16x16) (lo, hi archsimd.Int16x16) {
	v := archsimd.LoadUint8x16(w[2:18]).ExtendToUint16().AsInt16x16()
	return v.And(m).Sub(eight), v.ShiftAllRight(4).Sub(eight)
}

// s4ArchC4Row computes one c4 output value. The block scale decodes inline,
// since a call would spill the live registers once per block, and the slices
// advance as cursors.
func s4ArchC4Row(row []byte, aq []int16, xs []float32, lanes bool) float32 {
	m, eight := archsimd.BroadcastInt16x16(0x0f), archsimd.BroadcastInt16x16(8)
	acc := s4Total{lanes: lanes}
	nb := len(xs)
	wcur := row
	qcur := aq
	xcur := xs
	// Eight blocks at a time: the scales decode as one vector, and the F32 tail
	// runs as vector operations that match the scalar ones lane by lane. Block
	// sums stay per block because each has its own scale. The total keeps its
	// order.
	body, expM, signM := archsimd.BroadcastInt32x8(0x7fff), archsimd.BroadcastInt32x8(0x7c00), archsimd.BroadcastInt32x8(0x8000)
	rebias := archsimd.BroadcastInt32x8(112 << 23)
	var accv archsimd.Float32x8
	g := nb / 8 * 8
	for b := 0; b < g; b += 8 {
		// Slice the group's windows once, with constant lengths, so that the accesses
		// inside need no variable bounds checks.
		wg := wcur[:144]
		qg := qcur[:256]
		xg := xcur[:8]
		// Build the block sums directly in registers rather than through a stack
		// array.
		var hv archsimd.Int16x8
		h0 := binary.LittleEndian.Uint16(wg)
		h1 := binary.LittleEndian.Uint16(wg[18:])
		h2 := binary.LittleEndian.Uint16(wg[36:])
		h3 := binary.LittleEndian.Uint16(wg[54:])
		h4 := binary.LittleEndian.Uint16(wg[72:])
		h5 := binary.LittleEndian.Uint16(wg[90:])
		h6 := binary.LittleEndian.Uint16(wg[108:])
		h7 := binary.LittleEndian.Uint16(wg[126:])
		hv = hv.SetElem(0, int16(h0)).SetElem(1, int16(h1)).SetElem(2, int16(h2)).SetElem(3, int16(h3)).
			SetElem(4, int16(h4)).SetElem(5, int16(h5)).SetElem(6, int16(h6)).SetElem(7, int16(h7))
		u := hv.AsUint16x8().ExtendToUint32().AsInt32x8()
		e := u.And(expM)
		var dw archsimd.Float32x8
		if e.Equal(archsimd.BroadcastInt32x8(0)).Or(e.Equal(expM)).ToBits() != 0 {
			// a scale with an extreme exponent: decode the group with the scalar path
			var dws [8]float32
			for k, h := range [8]uint16{h0, h1, h2, h3, h4, h5, h6, h7} {
				dws[k] = s4F16Decode(h)
			}
			dw = archsimd.LoadFloat32x8(dws[:])
		} else {
			dw = u.And(body).ShiftAllLeft(13).Add(rebias).
				Or(u.And(signM).ShiftAllLeft(16)).AsFloat32x8()
		}
		var s4lo, s4hi archsimd.Int32x4
		{
			w := wg[0:18]
			lo, hi := s4C4Block(w, m, eight)
			qv := qg[:32]
			s4lo = s4lo.SetElem(0, reduceInReg(lo.DotProductPairs(archsimd.LoadInt16x16(qv[:16])).Add(hi.DotProductPairs(archsimd.LoadInt16x16(qv[16:])))))
		}
		{
			w := wg[18:36]
			lo, hi := s4C4Block(w, m, eight)
			qv := qg[32:64]
			s4lo = s4lo.SetElem(1, reduceInReg(lo.DotProductPairs(archsimd.LoadInt16x16(qv[:16])).Add(hi.DotProductPairs(archsimd.LoadInt16x16(qv[16:])))))
		}
		{
			w := wg[36:54]
			lo, hi := s4C4Block(w, m, eight)
			qv := qg[64:96]
			s4lo = s4lo.SetElem(2, reduceInReg(lo.DotProductPairs(archsimd.LoadInt16x16(qv[:16])).Add(hi.DotProductPairs(archsimd.LoadInt16x16(qv[16:])))))
		}
		{
			w := wg[54:72]
			lo, hi := s4C4Block(w, m, eight)
			qv := qg[96:128]
			s4lo = s4lo.SetElem(3, reduceInReg(lo.DotProductPairs(archsimd.LoadInt16x16(qv[:16])).Add(hi.DotProductPairs(archsimd.LoadInt16x16(qv[16:])))))
		}
		{
			w := wg[72:90]
			lo, hi := s4C4Block(w, m, eight)
			qv := qg[128:160]
			s4hi = s4hi.SetElem(0, reduceInReg(lo.DotProductPairs(archsimd.LoadInt16x16(qv[:16])).Add(hi.DotProductPairs(archsimd.LoadInt16x16(qv[16:])))))
		}
		{
			w := wg[90:108]
			lo, hi := s4C4Block(w, m, eight)
			qv := qg[160:192]
			s4hi = s4hi.SetElem(1, reduceInReg(lo.DotProductPairs(archsimd.LoadInt16x16(qv[:16])).Add(hi.DotProductPairs(archsimd.LoadInt16x16(qv[16:])))))
		}
		{
			w := wg[108:126]
			lo, hi := s4C4Block(w, m, eight)
			qv := qg[192:224]
			s4hi = s4hi.SetElem(2, reduceInReg(lo.DotProductPairs(archsimd.LoadInt16x16(qv[:16])).Add(hi.DotProductPairs(archsimd.LoadInt16x16(qv[16:])))))
		}
		{
			w := wg[126:144]
			lo, hi := s4C4Block(w, m, eight)
			qv := qg[224:256]
			s4hi = s4hi.SetElem(3, reduceInReg(lo.DotProductPairs(archsimd.LoadInt16x16(qv[:16])).Add(hi.DotProductPairs(archsimd.LoadInt16x16(qv[16:])))))
		}
		sumv := archsimd.BroadcastInt32x8(0).SetLo(s4lo).SetHi(s4hi)
		prod := sumv.ConvertToFloat32().
			Mul(dw.Mul(archsimd.LoadFloat32x8(xg)))
		xcur = xcur[8:]
		wcur = wcur[144:]
		qcur = qcur[256:]
		if lanes {
			accv = accv.Add(prod)
			continue
		}
		p4lo, p4hi := prod.GetLo(), prod.GetHi()
		acc.p[0] += p4lo.GetElem(0)
		acc.p[0] += p4lo.GetElem(1)
		acc.p[0] += p4lo.GetElem(2)
		acc.p[0] += p4lo.GetElem(3)
		acc.p[0] += p4hi.GetElem(0)
		acc.p[0] += p4hi.GetElem(1)
		acc.p[0] += p4hi.GetElem(2)
		acc.p[0] += p4hi.GetElem(3)
	}
	if lanes && g > 0 {
		a4lo, a4hi := accv.GetLo(), accv.GetHi()
		acc.p[0] = a4lo.GetElem(0)
		acc.p[1] = a4lo.GetElem(1)
		acc.p[2] = a4lo.GetElem(2)
		acc.p[3] = a4lo.GetElem(3)
		acc.p[4] = a4hi.GetElem(0)
		acc.p[5] = a4hi.GetElem(1)
		acc.p[6] = a4hi.GetElem(2)
		acc.p[7] = a4hi.GetElem(3)
	}
	for b := g; b < nb; b++ {
		w := wcur[:18]
		// Decode the block scale inline: a helper would not be inlined, and a call
		// here spills every live register once per block.
		h := binary.LittleEndian.Uint16(wcur)
		u := uint32(h)
		e := u >> 10 & 31
		var dw float32
		if e == 0 || e == 31 {
			dw = s4F16Decode(h) // cold: zero/subnormal/Inf/NaN scales
		} else {
			dw = math.Float32frombits(u>>15<<31 | (e+112)<<23 | u&0x3FF<<13)
		}
		lo, hi := s4C4Block(w, m, eight)
		qv := qcur[:32]
		sum := reduceInReg(lo.DotProductPairs(archsimd.LoadInt16x16(qv[:16])).Add(hi.DotProductPairs(archsimd.LoadInt16x16(qv[16:]))))
		acc.add(b, float32(float32(dw*xs[b])*float32(sum)))
		wcur = wcur[18:]
		qcur = qcur[32:]
	}
	return acc.sum()
}

func s4ArchC4GEMM(p *Pool, s S4Source, x, y []float32, batch int, tag int) (*s4Job, error) {
	acts, err := s4ActRows(s, x, batch)
	if err != nil {
		return nil, err
	}
	n := s.Cols()
	nb := n / 32
	aq := int16FromBytes(p.Scratch(tag, batch*n*2))
	xs := f32FromBytes(p.Scratch(tag+1, batch*nb*4))
	// aq holds each activation row's codes widened to int16.
	am, aeight := archsimd.BroadcastInt16x16(0x0f), archsimd.BroadcastInt16x16(8)
	for j, a := range acts {
		dst := aq[j*n:]
		for b := 0; b < nb; b++ {
			w := a.c4[b*18:][:18]
			d := archsimd.LoadUint8x16(w[2:18]).ExtendToUint16().AsInt16x16()
			q := dst[b*32:][:32]
			d.And(am).Sub(aeight).Store(q[:16])
			d.ShiftAllRight(4).Sub(aeight).Store(q[16:])
		}
		a.scalesF32(xs[j*nb : (j+1)*nb])
	}
	t := newS4Tail(s.policy, s.plan.wMult)
	fused := t.ks == kF32 && t.ko == kF32
	v := s.src.(QuantView)
	span := v.rowSpan()
	nan := newS4NaNRows(s, x, batch)
	var errs s4Errs
	job := &s4Job{errs: &errs}
	job.rows = func(start, end int) {
		wm, weight8 := am, aeight
		var sums []int64
		var ws []float32
		if !fused {
			sums = make([]int64, nb)
			ws = make([]float32, nb)
		}
		// Four-row groups serve the common tail (F32 scale and output, element
		// order).
		jstart := 0
		if fused && !t.lanes {
			jstart = batch &^ 3
		}
		for r := start; r < end; r++ {
			row := v.bytes[r*span : (r+1)*span]
			for j := 0; j < jstart; j += 4 {
				// Four activation rows share the decoded weights and one reduction tree, with
				// the scale step float32(dw·xs)·float32(sum) and running sum as 4-lane F32
				// operations in block order. |sum| ≤ 2,048.
				var acc archsimd.Float32x4
				for b := 0; b < nb; b++ {
					w := row[b*18:][:18]
					dw := s4F16Decode(binary.LittleEndian.Uint16(w))
					lo, hi := s4C4Block(w, wm, weight8)
					o := b * 32
					q0, q1, q2, q3 := aq[j*n+o:][:32], aq[(j+1)*n+o:][:32], aq[(j+2)*n+o:][:32], aq[(j+3)*n+o:][:32]
					d0 := lo.DotProductPairs(archsimd.LoadInt16x16(q0[:16])).Add(hi.DotProductPairs(archsimd.LoadInt16x16(q0[16:32])))
					d1 := lo.DotProductPairs(archsimd.LoadInt16x16(q1[:16])).Add(hi.DotProductPairs(archsimd.LoadInt16x16(q1[16:32])))
					d2 := lo.DotProductPairs(archsimd.LoadInt16x16(q2[:16])).Add(hi.DotProductPairs(archsimd.LoadInt16x16(q2[16:32])))
					d3 := lo.DotProductPairs(archsimd.LoadInt16x16(q3[:16])).Add(hi.DotProductPairs(archsimd.LoadInt16x16(q3[16:32])))
					xa := [4]float32{xs[j*nb+b], xs[(j+1)*nb+b], xs[(j+2)*nb+b], xs[(j+3)*nb+b]}
					sc := archsimd.BroadcastFloat32x4(dw).Mul(archsimd.LoadFloat32x4Array(&xa))
					acc = acc.Add(s4Sum4(d0, d1, d2, d3).ConvertToFloat32().Mul(sc))
				}
				var ya [4]float32
				acc.StoreArray(&ya)
				for k := 0; k < 4; k++ {
					y[r*batch+j+k] = ya[k]
				}
			}
			for j := jstart; j < batch; j++ {
				q := aq[j*n:][:n]
				if fused {
					y[r*batch+j] = s4ArchC4Row(row, q, xs[j*nb:(j+1)*nb], t.lanes)
					continue
				}
				for b := 0; b < nb; b++ {
					w := row[b*18:][:18]
					ws[b] = F16ToF32(binary.LittleEndian.Uint16(w))
					lo, hi := s4C4Block(w, wm, weight8)
					qb := q[b*32:][:32]
					sums[b] = int64(reduceInReg(lo.DotProductPairs(archsimd.LoadInt16x16(qb[:16])).Add(hi.DotProductPairs(archsimd.LoadInt16x16(qb[16:])))))
				}
				y[r*batch+j] = t.codes(sums, ws, xs[j*nb:(j+1)*nb])
			}
			if err := nan.fix(r, y); err != nil {
				errs.set(r, err)
				return
			}
		}
	}
	return job, nil
}

// int8View aliases a byte slice as int8 codes.
func int8View(b []byte) []int8 {
	if len(b) == 0 {
		return nil
	}
	return unsafe.Slice((*int8)(unsafe.Pointer(unsafe.SliceData(b))), len(b))
}

// s4Dots4x256 is the dot product of 256 int16 weight codes with four
// activation rows, returning each row's eight int32 partial sums for the
// caller to reduce.
func s4Dots4x256(codes, q0, q1, q2, q3 []int16) (a0, a1, a2, a3 archsimd.Int32x8) {
	codes, q0, q1, q2, q3 = codes[:256], q0[:256], q1[:256], q2[:256], q3[:256]
	a0 = archsimd.BroadcastInt32x8(0)
	a1, a2, a3 = a0, a0, a0
	{
		cv := archsimd.LoadInt16x16(codes[0:16])
		a0 = a0.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q0[0:16])))
		a1 = a1.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q1[0:16])))
		a2 = a2.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q2[0:16])))
		a3 = a3.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q3[0:16])))
	}
	{
		cv := archsimd.LoadInt16x16(codes[16:32])
		a0 = a0.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q0[16:32])))
		a1 = a1.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q1[16:32])))
		a2 = a2.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q2[16:32])))
		a3 = a3.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q3[16:32])))
	}
	{
		cv := archsimd.LoadInt16x16(codes[32:48])
		a0 = a0.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q0[32:48])))
		a1 = a1.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q1[32:48])))
		a2 = a2.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q2[32:48])))
		a3 = a3.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q3[32:48])))
	}
	{
		cv := archsimd.LoadInt16x16(codes[48:64])
		a0 = a0.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q0[48:64])))
		a1 = a1.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q1[48:64])))
		a2 = a2.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q2[48:64])))
		a3 = a3.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q3[48:64])))
	}
	{
		cv := archsimd.LoadInt16x16(codes[64:80])
		a0 = a0.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q0[64:80])))
		a1 = a1.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q1[64:80])))
		a2 = a2.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q2[64:80])))
		a3 = a3.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q3[64:80])))
	}
	{
		cv := archsimd.LoadInt16x16(codes[80:96])
		a0 = a0.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q0[80:96])))
		a1 = a1.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q1[80:96])))
		a2 = a2.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q2[80:96])))
		a3 = a3.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q3[80:96])))
	}
	{
		cv := archsimd.LoadInt16x16(codes[96:112])
		a0 = a0.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q0[96:112])))
		a1 = a1.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q1[96:112])))
		a2 = a2.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q2[96:112])))
		a3 = a3.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q3[96:112])))
	}
	{
		cv := archsimd.LoadInt16x16(codes[112:128])
		a0 = a0.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q0[112:128])))
		a1 = a1.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q1[112:128])))
		a2 = a2.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q2[112:128])))
		a3 = a3.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q3[112:128])))
	}
	{
		cv := archsimd.LoadInt16x16(codes[128:144])
		a0 = a0.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q0[128:144])))
		a1 = a1.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q1[128:144])))
		a2 = a2.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q2[128:144])))
		a3 = a3.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q3[128:144])))
	}
	{
		cv := archsimd.LoadInt16x16(codes[144:160])
		a0 = a0.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q0[144:160])))
		a1 = a1.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q1[144:160])))
		a2 = a2.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q2[144:160])))
		a3 = a3.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q3[144:160])))
	}
	{
		cv := archsimd.LoadInt16x16(codes[160:176])
		a0 = a0.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q0[160:176])))
		a1 = a1.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q1[160:176])))
		a2 = a2.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q2[160:176])))
		a3 = a3.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q3[160:176])))
	}
	{
		cv := archsimd.LoadInt16x16(codes[176:192])
		a0 = a0.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q0[176:192])))
		a1 = a1.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q1[176:192])))
		a2 = a2.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q2[176:192])))
		a3 = a3.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q3[176:192])))
	}
	{
		cv := archsimd.LoadInt16x16(codes[192:208])
		a0 = a0.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q0[192:208])))
		a1 = a1.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q1[192:208])))
		a2 = a2.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q2[192:208])))
		a3 = a3.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q3[192:208])))
	}
	{
		cv := archsimd.LoadInt16x16(codes[208:224])
		a0 = a0.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q0[208:224])))
		a1 = a1.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q1[208:224])))
		a2 = a2.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q2[208:224])))
		a3 = a3.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q3[208:224])))
	}
	{
		cv := archsimd.LoadInt16x16(codes[224:240])
		a0 = a0.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q0[224:240])))
		a1 = a1.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q1[224:240])))
		a2 = a2.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q2[224:240])))
		a3 = a3.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q3[224:240])))
	}
	{
		cv := archsimd.LoadInt16x16(codes[240:256])
		a0 = a0.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q0[240:256])))
		a1 = a1.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q1[240:256])))
		a2 = a2.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q2[240:256])))
		a3 = a3.Add(cv.DotProductPairs(archsimd.LoadInt16x16(q3[240:256])))
	}
	return
}

// s4BlockSums4 dots eight blocks of 32 weight codes with four activation
// rows; lane k of s[i] is row k's sum for block i. |sum| ≤ 130,048.
func s4BlockSums4(codes, q0, q1, q2, q3 []int16) (s [8]archsimd.Int32x4) {
	codes, q0, q1, q2, q3 = codes[:256], q0[:256], q1[:256], q2[:256], q3[:256]
	{
		c0, c1 := archsimd.LoadInt16x16(codes[0:16]), archsimd.LoadInt16x16(codes[16:32])
		d0 := c0.DotProductPairs(archsimd.LoadInt16x16(q0[0:16])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q0[16:32])))
		d1 := c0.DotProductPairs(archsimd.LoadInt16x16(q1[0:16])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q1[16:32])))
		d2 := c0.DotProductPairs(archsimd.LoadInt16x16(q2[0:16])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q2[16:32])))
		d3 := c0.DotProductPairs(archsimd.LoadInt16x16(q3[0:16])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q3[16:32])))
		s[0] = s4Sum4(d0, d1, d2, d3)
	}
	{
		c0, c1 := archsimd.LoadInt16x16(codes[32:48]), archsimd.LoadInt16x16(codes[48:64])
		d0 := c0.DotProductPairs(archsimd.LoadInt16x16(q0[32:48])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q0[48:64])))
		d1 := c0.DotProductPairs(archsimd.LoadInt16x16(q1[32:48])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q1[48:64])))
		d2 := c0.DotProductPairs(archsimd.LoadInt16x16(q2[32:48])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q2[48:64])))
		d3 := c0.DotProductPairs(archsimd.LoadInt16x16(q3[32:48])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q3[48:64])))
		s[1] = s4Sum4(d0, d1, d2, d3)
	}
	{
		c0, c1 := archsimd.LoadInt16x16(codes[64:80]), archsimd.LoadInt16x16(codes[80:96])
		d0 := c0.DotProductPairs(archsimd.LoadInt16x16(q0[64:80])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q0[80:96])))
		d1 := c0.DotProductPairs(archsimd.LoadInt16x16(q1[64:80])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q1[80:96])))
		d2 := c0.DotProductPairs(archsimd.LoadInt16x16(q2[64:80])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q2[80:96])))
		d3 := c0.DotProductPairs(archsimd.LoadInt16x16(q3[64:80])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q3[80:96])))
		s[2] = s4Sum4(d0, d1, d2, d3)
	}
	{
		c0, c1 := archsimd.LoadInt16x16(codes[96:112]), archsimd.LoadInt16x16(codes[112:128])
		d0 := c0.DotProductPairs(archsimd.LoadInt16x16(q0[96:112])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q0[112:128])))
		d1 := c0.DotProductPairs(archsimd.LoadInt16x16(q1[96:112])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q1[112:128])))
		d2 := c0.DotProductPairs(archsimd.LoadInt16x16(q2[96:112])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q2[112:128])))
		d3 := c0.DotProductPairs(archsimd.LoadInt16x16(q3[96:112])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q3[112:128])))
		s[3] = s4Sum4(d0, d1, d2, d3)
	}
	{
		c0, c1 := archsimd.LoadInt16x16(codes[128:144]), archsimd.LoadInt16x16(codes[144:160])
		d0 := c0.DotProductPairs(archsimd.LoadInt16x16(q0[128:144])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q0[144:160])))
		d1 := c0.DotProductPairs(archsimd.LoadInt16x16(q1[128:144])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q1[144:160])))
		d2 := c0.DotProductPairs(archsimd.LoadInt16x16(q2[128:144])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q2[144:160])))
		d3 := c0.DotProductPairs(archsimd.LoadInt16x16(q3[128:144])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q3[144:160])))
		s[4] = s4Sum4(d0, d1, d2, d3)
	}
	{
		c0, c1 := archsimd.LoadInt16x16(codes[160:176]), archsimd.LoadInt16x16(codes[176:192])
		d0 := c0.DotProductPairs(archsimd.LoadInt16x16(q0[160:176])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q0[176:192])))
		d1 := c0.DotProductPairs(archsimd.LoadInt16x16(q1[160:176])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q1[176:192])))
		d2 := c0.DotProductPairs(archsimd.LoadInt16x16(q2[160:176])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q2[176:192])))
		d3 := c0.DotProductPairs(archsimd.LoadInt16x16(q3[160:176])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q3[176:192])))
		s[5] = s4Sum4(d0, d1, d2, d3)
	}
	{
		c0, c1 := archsimd.LoadInt16x16(codes[192:208]), archsimd.LoadInt16x16(codes[208:224])
		d0 := c0.DotProductPairs(archsimd.LoadInt16x16(q0[192:208])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q0[208:224])))
		d1 := c0.DotProductPairs(archsimd.LoadInt16x16(q1[192:208])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q1[208:224])))
		d2 := c0.DotProductPairs(archsimd.LoadInt16x16(q2[192:208])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q2[208:224])))
		d3 := c0.DotProductPairs(archsimd.LoadInt16x16(q3[192:208])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q3[208:224])))
		s[6] = s4Sum4(d0, d1, d2, d3)
	}
	{
		c0, c1 := archsimd.LoadInt16x16(codes[224:240]), archsimd.LoadInt16x16(codes[240:256])
		d0 := c0.DotProductPairs(archsimd.LoadInt16x16(q0[224:240])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q0[240:256])))
		d1 := c0.DotProductPairs(archsimd.LoadInt16x16(q1[224:240])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q1[240:256])))
		d2 := c0.DotProductPairs(archsimd.LoadInt16x16(q2[224:240])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q2[240:256])))
		d3 := c0.DotProductPairs(archsimd.LoadInt16x16(q3[224:240])).Add(c1.DotProductPairs(archsimd.LoadInt16x16(q3[240:256])))
		s[7] = s4Sum4(d0, d1, d2, d3)
	}
	return
}

// s4Sum4 reduces four Int32x8 accumulators to one Int32x4 holding each
// one's lane sum, in order: two rounds of pair-adds, then the 128-bit
// halves. Exact integer adds.
func s4Sum4(a0, a1, a2, a3 archsimd.Int32x8) archsimd.Int32x4 {
	m := a0.ConcatAddPairsGrouped(a1).ConcatAddPairsGrouped(a2.ConcatAddPairsGrouped(a3))
	return m.GetLo().Add(m.GetHi())
}

// reduceInReg sums the lanes of an Int32x8 without going through memory.
func reduceInReg(v archsimd.Int32x8) int32 {
	pairs := v.ConcatAddPairsGrouped(v) // {l0+l1, l2+l3 | l4+l5, l6+l7}
	s2 := pairs.GetLo().ConcatAddPairs(pairs.GetHi())
	return s2.GetElem(0) + s2.GetElem(2) // lanes: {lo-sum, ?, hi-sum, ?}
}
