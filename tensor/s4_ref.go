package tensor

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/bits"
)

// The S4 reference implementation: the precision policy computed literally,
// step by step. The policy is resolved per matrix against what memory holds,
// and each output value goes through:
//
//	2 Read          weights and activations into their operand kinds
//	3 Multiply      two operands into one product, in `products`
//	4 Accumulate    the sum over one integer stretch, in `accumulator`;
//	                K-quant weights add their integer sub-block scale step
//	5 Scale         codes reads only: the stretch sum × the two stretch
//	                scales, in two parts when the weights carry a minimum
//	                (main − offset for K-quants, main + offset for
//	                Q4_1/Q5_1)
//	6 Total+output  stretch terms added (codes reads) or the row summed
//	                (float reads), in `output`
//
// Step 1, Load, ran when the weights were loaded. The result is handed to the
// next operation as F32. Every step writes its results to memory in its
// type's real width, and conversions happen only between steps. A float
// operand under integer products is encoded, and a codes operand under float
// products is decoded. Nothing is fused and nothing is fast.

type s4Kind uint8

const (
	kI8 s4Kind = iota
	kI16
	kI32
	kI64
	kF16
	kF32
	kF64
)

func s4KindOf(v string) s4Kind {
	switch v {
	case "i8":
		return kI8
	case "i16":
		return kI16
	case "i32":
		return kI32
	case "i64":
		return kI64
	case "f16":
		return kF16
	case "f64":
		return kF64
	}
	return kF32
}

func (k s4Kind) isInt() bool { return k <= kI64 }

func (k s4Kind) intRange() (int64, int64) {
	switch k {
	case kI8:
		return math.MinInt8, math.MaxInt8
	case kI16:
		return math.MinInt16, math.MaxInt16
	case kI32:
		return math.MinInt32, math.MaxInt32
	}
	return math.MinInt64, math.MaxInt64
}

// s4Buf is one step's output memory, in that step's real width.
type s4Buf struct {
	k   s4Kind
	i8  []int8
	i16 []int16
	i32 []int32
	i64 []int64
	f16 []uint16
	f32 []float32
	f64 []float64
}

func newS4Buf(k s4Kind, n int) *s4Buf {
	b := &s4Buf{k: k}
	switch k {
	case kI8:
		b.i8 = make([]int8, n)
	case kI16:
		b.i16 = make([]int16, n)
	case kI32:
		b.i32 = make([]int32, n)
	case kI64:
		b.i64 = make([]int64, n)
	case kF16:
		b.f16 = make([]uint16, n)
	case kF32:
		b.f32 = make([]float32, n)
	case kF64:
		b.f64 = make([]float64, n)
	}
	return b
}

func (b *s4Buf) getI(i int) int64 {
	switch b.k {
	case kI8:
		return int64(b.i8[i])
	case kI16:
		return int64(b.i16[i])
	case kI32:
		return int64(b.i32[i])
	}
	return b.i64[i]
}

// setI stores a value already within the type's range.
func (b *s4Buf) setI(i int, v int64) {
	switch b.k {
	case kI8:
		b.i8[i] = int8(v)
	case kI16:
		b.i16[i] = int16(v)
	case kI32:
		b.i32[i] = int32(v)
	default:
		b.i64[i] = v
	}
}

func (b *s4Buf) getF(i int) float64 {
	switch b.k {
	case kF16:
		return float64(F16ToF32(b.f16[i]))
	case kF32:
		return float64(b.f32[i])
	}
	return b.f64[i]
}

// setF stores a value that is exactly representable in the type.
func (b *s4Buf) setF(i int, v float64) {
	switch b.k {
	case kF16:
		b.f16[i] = s4F16Bits(v)
	case kF32:
		b.f32[i] = float32(v)
	default:
		b.f64[i] = v
	}
}

// Conversions between steps.

func s4WireI(v int64, k s4Kind) int64 { // integer to integer: exact or saturate
	lo, hi := k.intRange()
	return min(max(v, lo), hi)
}

func s4WireF(v float64, k s4Kind, away bool) float64 { // float to float
	switch k {
	case kF16:
		return s4RoundTo(v, s4FmtF16, away)
	case kF32:
		return s4RoundTo(v, s4FmtF32, away)
	}
	return v // every carried value is exactly an F64
}

func s4WireIF(v int64, k s4Kind, away bool) float64 { // integer to float
	if v > -(1<<53) && v < 1<<53 {
		// The integer is exact in F64; any narrowing applies from here.
		return s4WireF(float64(v), k, away)
	}
	// Beyond the F64 significand, round once from the exact integer, so that a
	// later narrowing cannot round twice.
	p := 53
	switch k {
	case kF32:
		p = 24
	case kF16:
		p = 11
	}
	neg := v < 0
	n := uint64(v)
	if neg {
		n = -n // two's complement: |MinInt64| falls out exactly
	}
	s := uint(bits.Len64(n) - p) // n has > p bits here
	half := uint64(1) << (s - 1)
	q := n >> s
	if rem := n & (half*2 - 1); away {
		if rem >= half {
			q++
		}
	} else if rem > half || (rem == half && q&1 == 1) {
		q++
	}
	f := math.Ldexp(float64(q), int(s)) // exact: q ≤ 2^p, 2^s a power of two
	if neg {
		f = -f
	}
	// At most p significand bits remain, so narrowing is exact; only overflow can
	// still apply (F16 overflows to infinity).
	return s4WireF(f, k, away)
}

// s4WireFI converts float to integer: round per `rounding`, then saturate per
// `overflow`. NaN becomes zero.
func s4WireFI(v float64, k s4Kind, away bool) int64 {
	switch {
	case math.IsNaN(v):
		return 0
	case v >= 9223372036854775808.0: // beyond int64: saturate, not round
		return s4WireI(math.MaxInt64, k)
	case v < -9223372036854775808.0:
		return s4WireI(math.MinInt64, k)
	}
	if away {
		return s4WireI(int64(math.Round(v)), k)
	}
	return s4WireI(int64(math.RoundToEven(v)), k)
}

// Arithmetic in each step's own type.

func s4MulI(a, b int64, k s4Kind) int64 {
	if k != kI64 {
		return s4WireI(a*b, k) // operands within int32: the product fits int64
	}
	if a == 0 || b == 0 {
		return 0
	}
	p := a * b
	if p/b != a || (a == -1 && b == math.MinInt64) || (b == -1 && a == math.MinInt64) {
		if (a < 0) != (b < 0) {
			return math.MinInt64
		}
		return math.MaxInt64
	}
	return p
}

func s4AddI(a, b int64, k s4Kind) int64 {
	if k != kI64 {
		return s4WireI(a+b, k)
	}
	s := a + b
	if a > 0 && b > 0 && s < 0 {
		return math.MaxInt64
	}
	if a < 0 && b < 0 && s >= 0 {
		return math.MinInt64
	}
	return s
}

// F16 results are exact in F64, so one rounding gives F16 arithmetic. Go's
// float32 operations are IEEE F32 with ties to even; with ties away, rounding
// the F64 result is still correct, since 53 ≥ 2·24 + 2.
func s4MulF(a, b float64, k s4Kind, away bool) float64 {
	switch k {
	case kF16:
		return s4RoundTo(a*b, s4FmtF16, away)
	case kF32:
		if !away {
			return float64(float32(a) * float32(b))
		}
		return s4RoundTo(a*b, s4FmtF32, away)
	}
	return s4MulF64(a, b, away)
}

func s4AddF(a, b float64, k s4Kind, away bool) float64 {
	switch k {
	case kF16:
		return s4RoundTo(a+b, s4FmtF16, away)
	case kF32:
		if !away {
			return float64(float32(a) + float32(b))
		}
		return s4RoundTo(a+b, s4FmtF32, away)
	}
	return s4AddF64(a, b, away)
}

// s4SubF is main − offset with a single rounding.
func s4SubF(a, b float64, k s4Kind, away bool) float64 {
	return s4AddF(a, -b, k, away)
}

// s4MemKind names what memory holds, as an operand kind.
func s4MemKind(src WeightSource) string {
	if _, ok := src.(F32Source); ok {
		return "f32"
	}
	return s4KindOfDtype[src.(QuantView).dtype]
}

// s4Plan is a policy resolved for one matrix: read and activations become
// concrete operand kinds, and the integer chain's geometry (stretch,
// sub-block scale step, minima) follows from them.
type s4Plan struct {
	pol  S4Policy
	mem  string // what memory holds, as an operand kind
	read string // the weight operand's kind at the Read step
	act  string // the activation operand's kind at the Read step

	// Kinds at the multiply: under integer products a float operand is encoded to
	// the widest code type the products type holds exactly; under float products
	// a codes operand is decoded. The geometry follows these.
	wMult string
	xMult string

	stretch int  // the integer sum's span: 32 or 256 (0: float path)
	sub     int  // the weight's sub-block size for the scale step (0: none)
	intMin  bool // integer sub-block minima (q4_k, q5_k, q2_k)
	fltMin  bool // a float minimum adds per stretch (q4_1, q5_1)
}

// s4Resolve resolves the policy against the memory kind.
func s4Resolve(pol S4Policy, mem string) s4Plan {
	p := s4Plan{pol: pol, mem: mem}
	p.read = pol.Read
	if p.read == "native" {
		p.read = mem
	}
	p.act = pol.Activations
	switch p.act {
	case "", "read":
		if pol.Read == "native" {
			p.act = s4MatchedAct(mem) // the default resolves to matched
		} else {
			p.act = p.read
		}
	case "matched":
		p.act = s4MatchedAct(mem)
	}
	// Kinds at the multiply.
	p.wMult, p.xMult = p.read, p.act
	if s4IsInt(pol.Products) {
		if p.wMult == "f32" || p.wMult == "f16" {
			p.wMult = s4WireCode[pol.Products]
		}
		if p.xMult == "f32" || p.xMult == "f16" {
			p.xMult = s4WireCode[pol.Products]
		}
	}
	if !s4IsInt(pol.Products) {
		return p // float products: the whole row sums as floats
	}
	// The stretch is the longest span over which both operands' float scales stay
	// constant.
	p.stretch = min(s4ScaleSpan(p.wMult), s4ScaleSpan(p.xMult))
	p.sub = s4SubSize(p.wMult)
	switch p.wMult {
	case "q4_k", "q5_k", "q2_k":
		p.intMin = true
	case "q4_1", "q5_1":
		p.fltMin = true
	}
	return p
}

// s4Operand is the Read step's output for one row, in the kind's real width.
// Kinds read as stored hold no arrays and alias the row.
type s4Operand struct {
	kind   string
	f16    []uint16  // kind=f16
	f32    []float32 // kind=f32
	c4     []byte    // kind=c4: Q4_0 layout, 18 bytes per block
	c8     []int8    // kind=c8 codes
	c16    []int16   // kind=c16 codes
	scaleH []uint16  // kind=c8 scales (F16)
	scaleF []float32 // kind=c16 scales; also c8 with an F32 activation scale
	k8c    []int8    // kind=k8 codes (256-wide blocks)
	k8s    []int16   // kind=k8 sums of each 16 codes
	k8d    []float32 // kind=k8 scales (F32 per 256)
	row    []byte    // native kinds: the stored row's bytes, aliased
}

func newS4Operand(kind string, n int, f32Scale bool) *s4Operand {
	o := &s4Operand{kind: kind}
	nb := n / 32
	switch kind {
	case "f16":
		o.f16 = make([]uint16, n)
	case "f32":
		o.f32 = make([]float32, n)
	case "c4":
		o.c4 = make([]byte, nb*18)
	case "c8":
		o.c8 = make([]int8, n)
		if f32Scale {
			o.scaleF = make([]float32, nb)
		} else {
			o.scaleH = make([]uint16, nb)
		}
	case "c16":
		o.c16 = make([]int16, n)
		o.scaleF = make([]float32, nb)
	case "k8":
		o.k8c = make([]int8, n)
		o.k8s = make([]int16, 16*k8Blocks(n))
		o.k8d = make([]float32, k8Blocks(n))
	}
	return o
}

func (o *s4Operand) code(i int) int64 {
	switch o.kind {
	case "c4":
		b, j := i/32, i%32
		v := o.c4[b*18+2+j%16]
		if j >= 16 {
			v >>= 4
		}
		return int64(v&0x0f) - 8
	case "c8":
		return int64(o.c8[i])
	case "c16":
		return int64(o.c16[i])
	case "k8":
		return int64(o.k8c[i])
	}
	return s4NativeCode(o.kind, o.row, i)
}

// scale is the float scale covering the element (and so the stretch or
// block) at base, exactly: a 32-block's F16 scale, a k8 block's F32
// scale, or a superblock's master scale.
func (o *s4Operand) scale(base int) float64 {
	switch o.kind {
	case "c4":
		return float64(F16ToF32(binary.LittleEndian.Uint16(o.c4[base/32*18:])))
	case "c8":
		if o.scaleH != nil {
			return float64(F16ToF32(o.scaleH[base/32]))
		}
		return float64(o.scaleF[base/32])
	case "c16":
		return float64(o.scaleF[base/32])
	case "k8":
		return float64(o.k8d[base/256])
	}
	return s4NativeStretchScale(o.kind, o.row, base)
}

func (o *s4Operand) fval(i int) float64 {
	if o.kind == "f16" {
		return float64(F16ToF32(o.f16[i]))
	}
	return float64(o.f32[i])
}

// val is the operand's value for a float multiply: a float's own value, or a
// code × its scale plus any minimum, exact in F64.
func (o *s4Operand) val(i int) float64 {
	switch o.kind {
	case "f32", "f16":
		return o.fval(i)
	case "q4_1", "q5_1":
		return float64(o.code(i))*o.scale(i) + s4NativeFMin(o.kind, o.row, i)
	case "q2_k", "q3_k", "q4_k", "q5_k", "q6_k":
		gsi := i / s4SubSize(o.kind)
		v := (o.scale(i) * float64(s4NativeSubScale(o.kind, o.row, gsi))) * float64(o.code(i))
		if o.kind == "q2_k" || o.kind == "q4_k" || o.kind == "q5_k" {
			v -= s4NativeDMin(o.kind, o.row, i) * float64(s4NativeSubMin(o.kind, o.row, gsi))
		}
		return v
	}
	return float64(o.code(i)) * o.scale(i)
}

// encode converts F32 values into an operand kind.
func (o *s4Operand) encode(x []float32, away, f32Scale bool) error {
	var c [32]int8
	switch o.kind {
	case "f32":
		copy(o.f32, x)
	case "f16":
		for i, v := range x {
			o.f16[i] = s4F16(float64(v), away)
		}
	case "c4":
		for b := 0; b < len(x)/32; b++ {
			h, err := s4EncC4(x[b*32:][:32], away, c[:])
			if err != nil {
				return err
			}
			s4PackC4(o.c4[b*18:], h, c[:])
		}
	case "c8":
		for b := 0; b < len(x)/32; b++ {
			var err error
			if f32Scale {
				o.scaleF[b], err = s4EncC8F32Scale(x[b*32:][:32], o.c8[b*32:][:32])
			} else {
				o.scaleH[b], err = s4EncC8(x[b*32:][:32], away, o.c8[b*32:][:32])
			}
			if err != nil {
				return err
			}
		}
	case "c16":
		for b := 0; b < len(x)/32; b++ {
			var err error
			if o.scaleF[b], err = s4EncC16(x[b*32:][:32], away, o.c16[b*32:][:32]); err != nil {
				return err
			}
		}
	case "k8":
		var codes [256]int8
		var sums [16]int16
		for b := 0; b < k8Blocks(len(x)); b++ {
			d, err := s4EncK8(x[b*256:min((b+1)*256, len(x))], away, codes[:], sums[:])
			if err != nil {
				return err
			}
			o.k8d[b] = d
			copy(o.k8c[b*256:], codes[:])
			copy(o.k8s[b*16:], sums[:])
		}
	default:
		return fmt.Errorf("s4: no encoder for operand kind %s (native kinds are read as stored)", o.kind)
	}
	return nil
}

// s4WireOperand encodes an operand's values to a code type for an integer
// multiply. A non-finite value cannot be coded and is an error.
func s4WireOperand(o *s4Operand, target string, away bool) (*s4Operand, error) {
	n := len(o.f32)
	if o.kind == "f16" {
		n = len(o.f16)
	}
	w := newS4Operand(target, n, false)
	vals := make([]float32, n)
	for i := range vals {
		vals[i] = float32(o.fval(i))
	}
	if err := w.encode(vals, away, false); err != nil {
		return nil, err
	}
	return w, nil
}

var s4CodeWidth = map[string]int{"c4": 4, "c8": 8, "c16": 16}

// s4ReadWeights converts weights from memory to the Read step. It is the
// identity when memory already holds the read kind; narrower codes widen with
// their scales; anything else is decoded to values and, for a code target,
// encoded again.
func s4ReadWeights(o *s4Operand, src WeightSource, r int, tmp []float32, away bool) error {
	n := src.Cols()
	mem := s4MemKind(src)
	var row []byte
	if q, ok := src.(QuantView); ok {
		row = q.bytes[r*q.rowSpan() : (r+1)*q.rowSpan()]
	}
	codesFrom := func(b int, i int) int64 { // memory codes, element i of block b
		switch mem {
		case "c4":
			v := row[b*18+2+i%16]
			if i >= 16 {
				v >>= 4
			}
			return int64(v&0x0f) - 8
		case "c8":
			return int64(int8(row[b*34+2+i]))
		}
		return int64(int16(binary.LittleEndian.Uint16(row[b*68+4+2*i:])))
	}
	scaleFrom := func(b int) float64 {
		switch mem {
		case "c4":
			return float64(F16ToF32(binary.LittleEndian.Uint16(row[b*18:])))
		case "c8":
			return float64(F16ToF32(binary.LittleEndian.Uint16(row[b*34:])))
		}
		return float64(math.Float32frombits(binary.LittleEndian.Uint32(row[b*68:])))
	}
	if mem == o.kind {
		switch mem {
		case "f32":
			if f, ok := src.(F32Source); ok {
				copy(o.f32, f.data[r*n:(r+1)*n])
			} else {
				for i := range o.f32 {
					o.f32[i] = math.Float32frombits(binary.LittleEndian.Uint32(row[4*i:]))
				}
			}
		case "f16":
			for i := range o.f16 {
				o.f16[i] = binary.LittleEndian.Uint16(row[2*i:])
			}
		case "c4":
			copy(o.c4, row)
		case "c8":
			for b := 0; b < n/32; b++ {
				o.scaleH[b] = binary.LittleEndian.Uint16(row[b*34:])
				for i := 0; i < 32; i++ {
					o.c8[b*32+i] = int8(row[b*34+2+i])
				}
			}
		case "c16":
			for b := 0; b < n/32; b++ {
				o.scaleF[b] = math.Float32frombits(binary.LittleEndian.Uint32(row[b*68:]))
				for i := 0; i < 32; i++ {
					o.c16[b*32+i] = int16(binary.LittleEndian.Uint16(row[b*68+4+2*i:]))
				}
			}
		case "k8":
			for b := 0; b < k8Blocks(n); b++ {
				o.k8d[b] = math.Float32frombits(binary.LittleEndian.Uint32(row[b*292:]))
				for i := 0; i < 256 && b*256+i < n; i++ {
					o.k8c[b*256+i] = int8(row[b*292+4+i])
				}
				for j := 0; j < 16; j++ {
					o.k8s[b*16+j] = int16(binary.LittleEndian.Uint16(row[b*292+260+2*j:]))
				}
			}
		default:
			// q5_0, q4_1, q5_1 and the K-quants are read as stored: the operand aliases
			// the row's bytes.
			o.row = row
		}
		return nil
	}
	if w, ok := s4CodeWidth[mem]; ok && s4CodeWidth[o.kind] > w {
		for b := 0; b < n/32; b++ {
			switch o.kind {
			case "c8": // from c4: F16 scale kept as is
				o.scaleH[b] = binary.LittleEndian.Uint16(row[b*18:])
				for i := 0; i < 32; i++ {
					o.c8[b*32+i] = int8(codesFrom(b, i))
				}
			case "c16": // from c4 or c8: F16 scale widens exactly to F32
				o.scaleF[b] = float32(scaleFrom(b))
				for i := 0; i < 32; i++ {
					o.c16[b*32+i] = int16(codesFrom(b, i))
				}
			}
		}
		return nil
	}
	// Through values: code × scale in F64 for the S4 code types, floats as
	// stored, and the format's own decoder for everything else.
	exact := func(i int) float64 {
		switch mem {
		case "c4", "c8", "c16":
			return float64(codesFrom(i/32, i%32)) * scaleFrom(i/32)
		case "f16":
			return float64(F16ToF32(binary.LittleEndian.Uint16(row[2*i:])))
		}
		return float64(tmp[i])
	}
	switch mem {
	case "f32":
		if f, ok := src.(F32Source); ok {
			copy(tmp, f.data[r*n:(r+1)*n])
		} else {
			for i := range tmp {
				tmp[i] = math.Float32frombits(binary.LittleEndian.Uint32(row[4*i:]))
			}
		}
	case "c4", "c8", "c16", "f16":
	default:
		if err := src.(QuantView).DecodeRow(r, tmp); err != nil {
			return err
		}
	}
	if o.kind == "f16" {
		for i := 0; i < n; i++ {
			o.f16[i] = s4F16(exact(i), away)
		}
		return nil
	}
	for i := 0; i < n; i++ {
		tmp[i] = float32(s4RoundTo(exact(i), s4FmtF32, away))
	}
	return o.encode(tmp, away, false)
}

// s4Chain is one worker's step memory for computing a row.
type s4Chain struct {
	plan    s4Plan
	away    bool
	lanes   bool
	prodInt bool
	kp, ka  s4Kind // products, accumulator
	ks      s4Kind // scale step: F32 (legacy, k8, q2_k/q3_k), F64 (c16, q4_k/q5_k/q6_k)
	ko      s4Kind // total and output
	stretch int
	last    int // length of a short final stretch, if any
	sub     int
	intMin  bool
	fltMin  bool
	accInt  bool // the accumulator is an integer
	prod    *s4Buf
	acc     *s4Buf
	term    *s4Buf
	out     *s4Buf
}

func newS4Chain(plan s4Plan, n int) *s4Chain {
	p := plan.pol
	c := &s4Chain{plan: plan, away: p.Rounding == RoundHalfAway, lanes: p.order() == OrderLanes,
		prodInt: s4IsInt(p.Products), accInt: s4KindOf(p.Accumulator).isInt(),
		kp: s4KindOf(p.Products), ka: s4KindOf(p.Accumulator),
		ko: s4KindOf(p.Output), stretch: plan.stretch, sub: plan.sub,
		intMin: plan.intMin, fltMin: plan.fltMin}
	c.ks = kF32
	// The scale step's type follows the weight's code kind at the multiply, not
	// the read setting, which differ when a float read feeds integer products.
	switch plan.wMult {
	case "c16", "q4_k", "q5_k", "q6_k":
		c.ks = kF64
	}
	groups := 1
	if c.prodInt {
		groups = n / c.stretch
		if rem := n % c.stretch; rem != 0 {
			c.last = rem
			groups++
		}
	}
	c.prod = newS4Buf(c.kp, n)
	c.acc = newS4Buf(c.ka, groups)
	c.term = newS4Buf(c.ks, groups)
	c.out = newS4Buf(c.ko, 1)
	return c
}

// sumI / sumF add count values (got by idx) per `order`, from zero.
func (c *s4Chain) sumI(count int, get func(i int) int64, k s4Kind) int64 {
	if !c.lanes {
		var s int64
		for i := 0; i < count; i++ {
			s = s4AddI(s, get(i), k)
		}
		return s
	}
	var p [8]int64
	for i := 0; i < count; i++ {
		p[i%8] = s4AddI(p[i%8], get(i), k)
	}
	return s4AddI(s4AddI(s4AddI(p[0], p[1], k), s4AddI(p[2], p[3], k), k),
		s4AddI(s4AddI(p[4], p[5], k), s4AddI(p[6], p[7], k), k), k)
}

func (c *s4Chain) sumF(count int, get func(i int) float64, k s4Kind) float64 {
	add := func(a, b float64) float64 { return s4AddF(a, b, k, c.away) }
	if !c.lanes {
		var s float64
		for i := 0; i < count; i++ {
			s = add(s, get(i))
		}
		return s
	}
	var p [8]float64
	for i := 0; i < count; i++ {
		p[i%8] = add(p[i%8], get(i))
	}
	return add(add(add(p[0], p[1]), add(p[2], p[3])), add(add(p[4], p[5]), add(p[6], p[7])))
}

// wireProdI and wireProdF carry one product into the accumulator: integer to
// float is exact while it fits, else rounds; float to integer rounds and
// saturates.
func (c *s4Chain) wireProdI(i int) int64 {
	if c.prodInt {
		return s4WireI(c.prod.getI(i), c.ka)
	}
	return s4WireFI(c.prod.getF(i), c.ka, c.away)
}

func (c *s4Chain) wireProdF(i int) float64 {
	if c.prodInt {
		return s4WireIF(c.prod.getI(i), c.ka, c.away)
	}
	return s4WireF(c.prod.getF(i), c.ka, c.away)
}

// actSumI and actSumF add the activation codes over [lo, lo+count) in the
// accumulator's type, for the offset sum. k8 operands carry sums of each 16
// codes.
func (c *s4Chain) actSumI(x *s4Operand, lo, count int) int64 {
	if x.kind == "k8" {
		return c.sumI(count/16, func(j int) int64 { return s4WireI(int64(x.k8s[lo/16+j]), c.ka) }, c.ka)
	}
	return c.sumI(count, func(i int) int64 { return s4WireI(x.code(lo+i), c.ka) }, c.ka)
}

func (c *s4Chain) actSumF(x *s4Operand, lo, count int) float64 {
	if x.kind == "k8" {
		return c.sumF(count/16, func(j int) float64 { return s4WireIF(int64(x.k8s[lo/16+j]), c.ka, c.away) }, c.ka)
	}
	return c.sumF(count, func(i int) float64 { return s4WireIF(x.code(lo+i), c.ka, c.away) }, c.ka)
}

// stretchTerm computes one integer stretch: the sum of its products, with the
// K-quant sub-block scale step, then multiplied by the stretch scales, in two
// parts when the weights carry a minimum. Sums and the scale step are in the
// accumulator's type.
func (c *s4Chain) stretchTerm(w, x *s4Operand, g, span int) float64 {
	base := g * c.stretch
	var mainI int64
	var mainF float64
	if c.sub == 0 {
		if c.accInt {
			mainI = c.sumI(span, func(i int) int64 { return c.wireProdI(base + i) }, c.ka)
		} else {
			mainF = c.sumF(span, func(i int) float64 { return c.wireProdF(base + i) }, c.ka)
		}
	} else if c.accInt {
		// Per sub-block: sum, then multiply by the sub-block's integer scale, in the
		// accumulator; order applies at both levels.
		mainI = c.sumI(span/c.sub, func(s int) int64 {
			sb := c.sumI(c.sub, func(i int) int64 { return c.wireProdI(base + s*c.sub + i) }, c.ka)
			gsi := (base + s*c.sub) / c.sub
			return s4MulI(sb, s4NativeSubScale(w.kind, w.row, gsi), c.ka)
		}, c.ka)
	} else {
		mainF = c.sumF(span/c.sub, func(s int) float64 {
			sb := c.sumF(c.sub, func(i int) float64 { return c.wireProdF(base + s*c.sub + i) }, c.ka)
			gsi := (base + s*c.sub) / c.sub
			return s4MulF(sb, float64(s4NativeSubScale(w.kind, w.row, gsi)), c.ka, c.away)
		}, c.ka)
	}
	sum := s4WireF(mainF, c.ks, c.away)
	if c.accInt {
		sum = s4WireIF(mainI, c.ks, c.away)
	}
	term := s4MulF(s4MulF(w.scale(base), x.scale(base), c.ks, c.away), sum, c.ks, c.away)
	if c.intMin {
		off := s4WireF(c.sumF(span/c.sub, func(s int) float64 {
			lo := base + s*c.sub
			gsi := lo / c.sub
			m := s4NativeSubMin(w.kind, w.row, gsi)
			return s4MulF(float64(m), c.actSumF(x, lo, c.sub), c.ka, c.away)
		}, c.ka), c.ks, c.away)
		if c.accInt {
			off = s4WireIF(c.sumI(span/c.sub, func(s int) int64 {
				lo := base + s*c.sub
				gsi := lo / c.sub
				m := s4NativeSubMin(w.kind, w.row, gsi)
				return s4MulI(m, c.actSumI(x, lo, c.sub), c.ka)
			}, c.ka), c.ks, c.away)
		}
		part := s4MulF(s4MulF(s4NativeDMin(w.kind, w.row, base), x.scale(base), c.ks, c.away), off, c.ks, c.away)
		term = s4SubF(term, part, c.ks, c.away) // main − offset
	} else if c.fltMin {
		// q4_1 and q5_1 add a float minimum: m × d_a × Σ activation codes.
		as := s4WireF(c.actSumF(x, base, span), c.ks, c.away)
		if c.accInt {
			as = s4WireIF(c.actSumI(x, base, span), c.ks, c.away)
		}
		part := s4MulF(s4MulF(s4NativeFMin(w.kind, w.row, base), x.scale(base), c.ks, c.away), as, c.ks, c.away)
		term = s4AddF(term, part, c.ks, c.away) // main + offset
	}
	return term
}

// span returns stretch g's length: the stretch, or the short final
// stretch when the row's width cuts one short (n=576 with stretch 256).
func (c *s4Chain) span(g, groups int) int {
	if c.last != 0 && g == groups-1 {
		return c.last
	}
	return c.stretch
}

// run computes one output value from a weight row and an activation row, step
// by step, and returns it as F32. The operands are already in their multiply
// kinds.
func (c *s4Chain) run(w, x *s4Operand, n int) float32 {
	// Multiply, converting each operand to the products type.
	for i := 0; i < n; i++ {
		if c.prodInt {
			a, b := s4WireI(w.code(i), c.kp), s4WireI(x.code(i), c.kp)
			c.prod.setI(i, s4MulI(a, b, c.kp))
		} else {
			a, b := s4WireF(w.val(i), c.kp, c.away), s4WireF(x.val(i), c.kp, c.away)
			c.prod.setF(i, s4MulF(a, b, c.kp, c.away))
		}
	}
	if !c.prodInt {
		// Float reads: sum the row, then output.
		if c.accInt {
			c.acc.setI(0, c.sumI(n, func(i int) int64 { return c.wireProdI(i) }, c.ka))
			c.out.setF(0, s4WireIF(c.acc.getI(0), c.ko, c.away))
		} else {
			c.acc.setF(0, c.sumF(n, func(i int) float64 { return c.wireProdF(i) }, c.ka))
			c.out.setF(0, s4WireF(c.acc.getF(0), c.ko, c.away))
		}
		return float32(s4WireF(c.out.getF(0), kF32, c.away))
	}
	// Accumulate and scale per stretch, then total the stretches in the output
	// type.
	groups := n / c.stretch
	if c.last != 0 {
		groups++
	}
	for g := 0; g < groups; g++ {
		c.term.setF(g, c.stretchTerm(w, x, g, c.span(g, groups)))
	}
	c.out.setF(0, c.sumF(groups, func(g int) float64 { return s4WireF(c.term.getF(g), c.ko, c.away) }, c.ko))
	return float32(s4WireF(c.out.getF(0), kF32, c.away))
}

// s4RefGEMM computes y[r·batch + j] for every weight row r and activation row
// j. Activations are read once per call and weights once per row.
func s4RefGEMM(p *Pool, s S4Source, x, y []float32, batch int) error {
	n := s.Cols()
	plan := s.plan
	pol := plan.pol
	away := pol.Rounding == RoundHalfAway
	wireTo := s4WireCode[pol.Products] // "" under float products
	acts := make([]*s4Operand, batch)
	for j := range acts {
		a := newS4Operand(plan.act, n, pol.f32ActScale)
		if err := a.encode(x[j*n:(j+1)*n], away, pol.f32ActScale); err != nil {
			return fmt.Errorf("s4: activations: %w", err)
		}
		if wireTo != "" && (plan.act == "f32" || plan.act == "f16") {
			var werr error
			if a, werr = s4WireOperand(a, wireTo, away); werr != nil {
				return fmt.Errorf("s4: activations: %w", werr)
			}
		}
		acts[j] = a
	}
	errs := make([]error, s.Rows())
	p.Range(s.Rows(), func(start, end int) {
		w := newS4Operand(plan.read, n, false)
		tmp := make([]float32, n)
		c := newS4Chain(plan, n)
		for r := start; r < end; r++ {
			if err := s4ReadWeights(w, s.src, r, tmp, away); err != nil {
				errs[r] = err
				return
			}
			wr := w
			if wireTo != "" && (plan.read == "f32" || plan.read == "f16") {
				var err error
				if wr, err = s4WireOperand(w, wireTo, away); err != nil {
					errs[r] = err
					return
				}
			}
			for j := 0; j < batch; j++ {
				y[r*batch+j] = c.run(wr, acts[j], n)
			}
		}
	})
	for r, err := range errs {
		if err != nil {
			return fmt.Errorf("s4: weight row %d: %w", r, err)
		}
	}
	return nil
}
