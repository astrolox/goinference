package tensor

import (
	"encoding/binary"
	"math"
	"math/big"
	"math/rand/v2"
	"strings"
	"testing"
)

func s4P(read, products, accumulator, output string) S4Policy {
	return S4Policy{Read: read, Products: products, Accumulator: accumulator, Output: output,
		Rounding: RoundNearestEven, Overflow: OverflowSaturate}
}

// s4AllPolicies is every valid combination of the type settings, rounding and
// order.
func s4AllPolicies() []S4Policy {
	var out []S4Policy
	for _, read := range s4Values["read"] {
		for _, pr := range s4Values["products"] {
			for _, acc := range s4Values["accumulator"] {
				for _, o := range s4Values["output"] {
					for _, rd := range s4Values["rounding"] {
						for _, ord := range s4Values["order"] {
							p := S4Policy{Read: read, Products: pr, Accumulator: acc, Output: o, Rounding: rd, Overflow: OverflowSaturate, Order: ord}
							if p.Validate() == nil {
								out = append(out, p)
							}
						}
					}
				}
			}
		}
	}
	return out
}

// s4RunnablePolicies is the combinations that can run: all of them.
func s4RunnablePolicies() (out []S4Policy) {
	return s4AllPolicies()
}

func TestS4SettingsValidate(t *testing.T) {
	// Every combination of the value lists validates: 7 reads, 7 products, 7
	// accumulators, 3 outputs, 2 roundings and 2 orders.
	if n := len(s4AllPolicies()); n != 7*7*7*3*2*2 {
		t.Fatalf("%d valid combinations", n)
	}
	for _, tc := range []struct {
		p    S4Policy
		want string
	}{
		{s4P("bf16", "f32", "f32", "f32"), "not supported"},
		{s4P("f64", "f64", "f64", "f64"), "not supported"},
		{s4P("c8", "i16", "i32", "i32"), "integer output"},
		{s4P("codes8", "i16", "i32", "f32"), "use c8"},
		{s4P("c8", "int16", "i32", "f32"), "use i16"},
		{s4P("c8", "i16", "i32", "q8"), "not a value of output"},
		{s4P("c8", "", "i32", "f32"), "products is required"},
		{S4Policy{Read: "f32", Products: "f32", Accumulator: "f32", Output: "f32", Rounding: RoundNearestEven, Overflow: OverflowSaturate, Order: "tree"}, "not a value of order"},
		{S4Policy{Read: "f32", Products: "f32", Accumulator: "f32", Output: "f32", Rounding: RoundNearestEven, Overflow: "wrap"}, "not a value of overflow"},
	} {
		err := tc.p.Validate()
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%+v: %v, want %q", tc.p, err, tc.want)
		}
	}
}

func TestS4ShortName(t *testing.T) {
	for _, tc := range []struct {
		p    S4Policy
		want string
	}{
		{s4P("f32", "f32", "f32", "f32"), "f32"},
		{s4P("f32", "f32", "f16", "f32"), "f32-f32-f16"},
		{s4P("c8", "i16", "i32", "f32"), "c8-i16-i32"},
		{s4P("c16", "i32", "i64", "f16"), "c16-i32-i64-f16"},
	} {
		if got := tc.p.ShortName(); got != tc.want {
			t.Errorf("%+v: %s, want %s", tc.p, got, tc.want)
		}
	}
}

// s4BigRound is an independent rounding of an exact value to p bits with
// emin/max limits, via math/big.
func s4BigRound(x *big.Float, f s4Fmt, away bool) float64 {
	if x.Sign() == 0 {
		return 0
	}
	mant := new(big.Float)
	exp := x.MantExp(mant) // |x| = |mant| · 2^exp, |mant| in [0.5, 1)
	q := exp - f.p
	if m := f.emin - f.p + 1; q < m {
		q = m
	}
	scaled := new(big.Float).SetPrec(4000).SetMantExp(x, -q)
	i, _ := scaled.Int(nil)
	rem := new(big.Float).SetPrec(4000).Sub(scaled, new(big.Float).SetInt(i))
	cmp := new(big.Float).Abs(rem).Cmp(big.NewFloat(0.5))
	if cmp > 0 || cmp == 0 && (away || i.Bit(0) == 1) {
		if rem.Sign() > 0 {
			i.Add(i, big.NewInt(1))
		} else {
			i.Sub(i, big.NewInt(1))
		}
	}
	v, _ := new(big.Float).SetInt(i).Float64()
	v = math.Ldexp(v, q)
	if math.Abs(v) > f.max {
		return math.Copysign(math.Inf(1), v)
	}
	return v
}

func TestS4RoundToMatchesExactRounding(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for i := 0; i < 20000; i++ {
		x := math.Ldexp(r.Float64()+0.5, r.IntN(80)-50)
		if r.IntN(2) == 0 {
			x = -x
		}
		if h := s4RoundTo(x, s4FmtF16, false); r.IntN(4) == 0 && !math.IsInf(h, 0) { // force an exact F16 tie
			_, e := math.Frexp(h)
			q := max(e-11, -24)
			x = h + math.Ldexp(0.5, q)
		}
		for _, f := range []s4Fmt{s4FmtF16, s4FmtF32} {
			for _, away := range []bool{false, true} {
				want := s4BigRound(new(big.Float).SetFloat64(x), f, away)
				if got := s4RoundTo(x, f, away); got != want {
					t.Fatalf("round(%g, p=%d, away=%v) = %g, want %g", x, f.p, away, got, want)
				}
			}
		}
		if got, want := s4RoundTo(x, s4FmtF32, false), float64(float32(x)); got != want {
			t.Fatalf("RNE F32 of %g = %g, Go float32 %g", x, got, want)
		}
	}
	if s4RoundTo(65520, s4FmtF16, false) != math.Inf(1) || s4RoundTo(65519, s4FmtF16, false) != 65504 {
		t.Fatal("F16 overflow boundary")
	}
	if s4RoundTo(math.Ldexp(1, -26), s4FmtF16, false) != 0 || s4RoundTo(math.Ldexp(3, -26), s4FmtF16, false) != math.Ldexp(1, -24) {
		t.Fatal("F16 subnormal rounding")
	}
}

func TestS4F64ArithmeticAway(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	exact := func(a, b float64, mul bool) *big.Float {
		x := new(big.Float).SetPrec(4000).SetFloat64(a)
		y := new(big.Float).SetPrec(4000).SetFloat64(b)
		if mul {
			return x.Mul(x, y)
		}
		return x.Add(x, y)
	}
	f64 := s4Fmt{53, -1022, math.MaxFloat64}
	for i := 0; i < 20000; i++ {
		a := math.Ldexp(r.Float64()+0.5, r.IntN(200)-100)
		b := math.Ldexp(r.Float64()+0.5, r.IntN(200)-100)
		if r.IntN(3) == 0 { // ties: an integer plus one half at 2^53
			a = float64(1<<53 + 2*r.Int64N(1000) + 1)
			b = 0.5
		}
		for _, away := range []bool{false, true} {
			if got, want := s4AddF64(a, b, away), s4BigRound(exact(a, b, false), f64, away); got != want {
				t.Fatalf("add(%g,%g,away=%v) = %v, want %v", a, b, away, got, want)
			}
			if got, want := s4MulF64(a, b, away), s4BigRound(exact(a, b, true), f64, away); got != want {
				t.Fatalf("mul(%g,%g,away=%v) = %v, want %v", a, b, away, got, want)
			}
		}
	}
}

func TestS4F16Bits(t *testing.T) {
	for h := 0; h < 1<<16; h++ {
		if h&0x7c00 == 0x7c00 && h&0x3ff != 0 {
			continue // NaNs
		}
		v := float64(F16ToF32(uint16(h)))
		if got := s4F16Bits(v); got != uint16(h) && !(v == 0 && got&0x7fff == 0) {
			t.Fatalf("bits(%g) = %04x, want %04x", v, got, h)
		}
	}
}

func TestS4EncoderC8(t *testing.T) {
	x := make([]float32, 32)
	x[0] = 127
	x[1], x[2], x[3] = 2.5, 3.5, -2.5
	var c [32]int8
	h, err := s4EncC8(x, false, c[:])
	if err != nil || F16ToF32(h) != 1 || c[0] != 127 || c[1] != 2 || c[2] != 4 || c[3] != -2 {
		t.Fatalf("RNE: scale %g codes %v %v", F16ToF32(h), c[:4], err)
	}
	if _, err := s4EncC8(x, true, c[:]); err != nil || c[1] != 3 || c[2] != 4 || c[3] != -3 {
		t.Fatalf("half away: codes %v", c[:4])
	}
	// A scale below F16's range rounds to zero, so the block codes as zeros.
	for i := range x {
		x[i] = 1e-22
	}
	if h, err := s4EncC8(x, false, c[:]); err != nil || h != 0 || c[0] != 0 {
		t.Fatalf("underflow: scale %04x codes %v %v", h, c[:2], err)
	}
	x[0] = float32(math.NaN())
	if _, err := s4EncC8(x, false, c[:]); err == nil {
		t.Fatal("NaN coded")
	}
}

func TestS4EncoderC4IsQ4_0(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	vals := make([]float32, 64)
	for i := range vals {
		vals[i] = float32(r.NormFloat64())
	}
	vals[5] = -3 // the largest magnitude, negative: it lands on code −8
	enc, err := S4Encode("c4", D_F32, f32Bytes(vals), false)
	if err != nil {
		t.Fatal(err)
	}
	dec := make([]float32, 64)
	if err := DecodeTensor(dec, D_Q4_0, enc); err != nil {
		t.Fatal(err)
	}
	var c [32]int8
	h := s4UnpackC4(enc, c[:])
	d := F16ToF32(h)
	if c[5] != -8 || d <= 0 {
		t.Fatalf("largest-magnitude code %d scale %g", c[5], d)
	}
	for i := 0; i < 32; i++ {
		if dec[i] != float32(c[i])*d {
			t.Fatalf("Q4_0 decode of c4 element %d = %g, want %g", i, dec[i], float32(c[i])*d)
		}
		if math.Abs(float64(dec[i]-vals[i])) > float64(d)/2*1.0001 {
			t.Fatalf("element %d: %g coded as %g (scale %g)", i, vals[i], dec[i], d)
		}
	}
}

func TestS4EncoderC16RoundTrip(t *testing.T) {
	r := rand.New(rand.NewPCG(7, 8))
	vals := make([]float32, 96)
	for i := range vals {
		vals[i] = float32(r.NormFloat64() * 3)
	}
	enc, err := S4EncodeQ16_0(D_F32, f32Bytes(vals))
	if err != nil {
		t.Fatal(err)
	}
	dec := make([]float32, 96)
	if err := DecodeTensor(dec, D_S4_Q16_0, enc); err != nil {
		t.Fatal(err)
	}
	for b := 0; b < 3; b++ {
		d := math.Float32frombits(binary.LittleEndian.Uint32(enc[b*68:]))
		for i := b * 32; i < b*32+32; i++ {
			if math.Abs(float64(dec[i]-vals[i])) > float64(d)*0.5001 {
				t.Fatalf("element %d: %g → %g (scale %g)", i, vals[i], dec[i], d)
			}
		}
	}
}

// s4Plane builds a plane of the given memory type from F32 values.
func s4Plane(t *testing.T, mem string, rows, cols int, vals []float32) WeightSource {
	t.Helper()
	if mem == "f32" {
		src, err := NewF32Source(rows, cols, vals)
		if err != nil {
			t.Fatal(err)
		}
		return src
	}
	var data []byte
	if mem == "k8" && cols%256 != 0 {
		// k8 blocks must not cross rows, so encode row by row.
		for r := 0; r < rows; r++ {
			row, err := S4Encode(mem, D_F32, f32Bytes(vals[r*cols:(r+1)*cols]), false)
			if err != nil {
				t.Fatal(err)
			}
			data = append(data, row...)
		}
	} else {
		var err error
		data, err = S4Encode(mem, D_F32, f32Bytes(vals), false)
		if err != nil {
			t.Fatal(err)
		}
	}
	src, err := NewQuantView(rows, cols, s4LoadDtype[mem], data)
	if err != nil {
		t.Fatal(err)
	}
	return src
}

func s4Gemv(t *testing.T, p *Pool, src WeightSource, x []float32, pol S4Policy) []float32 {
	t.Helper()
	xt, _ := NewTensorFrom(x, len(x))
	yt, _ := NewTensor(src.Rows())
	if err := GEMVS4(p, src, xt, yt, pol); err != nil {
		t.Fatalf("%s: %v", pol.ShortName(), err)
	}
	return yt.Data
}

func TestS4ProductsSaturate(t *testing.T) {
	// c8 codes 100 × 100: an i8 product saturates at 127, an i16 one is
	// exact (10000).
	row := make([]byte, 34)
	binary.LittleEndian.PutUint16(row, 0x3c00) // scale 1
	for i := 0; i < 32; i++ {
		row[2+i] = 100
	}
	v, err := NewQuantView(1, 32, D_Q8_0, row)
	if err != nil {
		t.Fatal(err)
	}
	x := make([]float32, 32)
	for i := range x {
		x[i] = 127 // codes 127 with scale 1
	}
	p, _ := NewPool(1)
	defer p.Close()
	for _, tc := range []struct {
		products, acc string
		want          float32
	}{
		{"i8", "i32", 32 * 127},
		{"i16", "i32", 32 * 12700},
		{"i16", "i16", 32767}, // the accumulator saturates
		{"i8", "i8", 127},
	} {
		got := s4Gemv(t, p, v, x, s4P("c8", tc.products, tc.acc, "f32"))
		if got[0] != tc.want {
			t.Errorf("products=%s accumulator=%s: %g, want %g", tc.products, tc.acc, got[0], tc.want)
		}
	}
}

func TestS4BoxesHoldRealWidths(t *testing.T) {
	for _, pol := range s4RunnablePolicies() {
		c := newS4Chain(s4Resolve(pol, "c8"), 64)
		for _, b := range []struct {
			buf  *s4Buf
			name string
		}{{c.prod, pol.Products}, {c.acc, pol.Accumulator}, {c.out, pol.Output}} {
			n := map[string]int{"i8": len(b.buf.i8), "i16": len(b.buf.i16), "i32": len(b.buf.i32), "i64": len(b.buf.i64), "f16": len(b.buf.f16), "f32": len(b.buf.f32), "f64": len(b.buf.f64)}
			for k, l := range n {
				if (k == b.name) != (l > 0) {
					t.Fatalf("%s: box of type %s holds %d values as %s", pol.ShortName(), b.name, l, k)
				}
			}
		}
		o := newS4Operand(pol.Read, 64, false)
		want := map[string]bool{"f16": o.f16 != nil, "f32": o.f32 != nil, "c4": o.c4 != nil, "c8": o.c8 != nil, "c16": o.c16 != nil}
		for k, has := range want {
			if has != (k == pol.Read) {
				t.Fatalf("read=%s operand holds %s", pol.Read, k)
			}
		}
	}
}

// s4NativePlane builds a matrix of random bytes for a stored format, from a
// per-format seed so failures reproduce. Every row and super-block differs,
// so a wrong index shows. Any byte pattern is a valid block; only the F16
// scale fields are kept finite.
func s4NativePlane(t *testing.T, dtype Dtype, rows, cols int) WeightSource {
	t.Helper()
	return s4NativePlaneSeeded(t, dtype, rows, cols, false)
}

// s4NativePlaneExtremes adds one Inf and one NaN scale, to reach the cold
// decode branches and the NaN-row recomputation.
func s4NativePlaneExtremes(t *testing.T, dtype Dtype, rows, cols int) WeightSource {
	t.Helper()
	return s4NativePlaneSeeded(t, dtype, rows, cols, true)
}

func s4NativePlaneSeeded(t *testing.T, dtype Dtype, rows, cols int, extremes bool) WeightSource {
	t.Helper()
	be, bp, ok := geom(dtype)
	if !ok {
		t.Fatalf("no geometry for dtype id %d", uint32(dtype))
	}
	if cols%be != 0 {
		t.Fatalf("cols %d is not whole %d-blocks of dtype id %d", cols, be, uint32(dtype))
	}
	rng := rand.New(rand.NewPCG(uint64(dtype)*1_000_003+uint64(rows), uint64(cols)))
	// finite F16 scale fields: sign, exponent field 14..29 (2^−1..2^14),
	// random mantissa — plus zero and the subnormal range; never Inf/NaN
	f16Finite := func() uint16 {
		switch rng.IntN(16) {
		case 0:
			return 0 // zero, either sign
		case 1:
			return uint16(rng.IntN(0x0400)) // subnormal range
		}
		v := uint16(0x3800 + rng.IntN(0x0400))
		if rng.IntN(2) == 0 {
			v |= 0x8000
		}
		return v
	}
	span := cols / be * bp // one row's bytes: whole blocks over the cols axis
	data := make([]byte, rows*span)
	for r := 0; r < rows; r++ {
		row := data[r*span : (r+1)*span]
		// every byte random first: codes, masks, qh, hmask, the integer
		// scale arrays — any pattern is valid
		for i := range row {
			row[i] = byte(rng.IntN(256))
		}
		scale16 := func(off int) {
			if extremes {
				switch rng.IntN(32) {
				case 0:
					binary.LittleEndian.PutUint16(row[off:], 0x7c00) // Inf
					return
				case 1:
					binary.LittleEndian.PutUint16(row[off:], 0x7e00) // NaN
					return
				}
			}
			binary.LittleEndian.PutUint16(row[off:], f16Finite())
		}
		switch dtype {
		case D_Q8_0: // 34 B per 32: [2:d][32:int8]
			for b := 0; b < cols/32; b++ {
				scale16(b * 34)
			}
		case D_Q4_0: // 18 B per 32: [2:d][16:qs nibbles]
			for b := 0; b < cols/32; b++ {
				scale16(b * 18)
			}
		case D_Q4_1: // 20 B per 32: [2:d][2:m][16:qs]
			for b := 0; b < cols/32; b++ {
				scale16(b * 20)
				scale16(b*20 + 2)
			}
		case D_Q5_0: // 22 B per 32: [2:d][4:qh][16:qs]
			for b := 0; b < cols/32; b++ {
				scale16(b * 22)
			}
		case D_Q5_1: // 24 B per 32: [2:d][2:m][4:qh][16:qs]
			for b := 0; b < cols/32; b++ {
				scale16(b * 24)
				scale16(b*24 + 2)
			}
		case D_Q2_K: // 84 B per 256: scales[16]@0 qs[64]@16 d@80 dmin@82
			scale16(80)
			scale16(82)
		case D_Q3_K: // 110 B per 256: hmask[32]@0 qs[64]@32 scales[12]@96 d@108
			scale16(108)
		case D_Q4_K: // 144 B per 256: d@0 dmin@2 scales[12]@4 qs[128]@16
			scale16(0)
			scale16(2)
		case D_Q5_K: // 176 B per 256: d@0 dmin@2 qh[32]@4 scales[12]@36 qs[128]@48
			scale16(0)
			scale16(2)
		case D_Q6_K: // 210 B per 256: ql[128]@0 qh[64]@128 scales[16]@192 d@208
			scale16(208)
		default:
			t.Fatalf("s4NativePlane: no packing for dtype id %d", uint32(dtype))
		}
	}
	src, err := NewQuantView(rows, cols, dtype, data)
	if err != nil {
		t.Fatal(err)
	}
	return src
}

// TestS4EveryCombinationRuns runs every valid combination on random data:
// each must run, GEMV must equal the matching GEMM column, and the thread
// count must change nothing.
func TestS4EveryCombinationRuns(t *testing.T) {
	// The legacy formats and k8 accept any multiple of 32 (96 gives k8 a short
	// final block); K-quants need whole super-blocks of 256.
	groups := []struct {
		rows, cols int
		mems       []struct {
			mem, load string
			dtype     Dtype
		}
	}{
		{3, 96, []struct { mem, load string; dtype Dtype }{
			{"f32", "f32", 0}, {"f16", "f16", 0}, {"c4", "c4", 0}, {"c8", "c8", 0},
			{"c16", "c16", 0},
			{"q5_0", "native", D_Q5_0}, {"q4_1", "native", D_Q4_1}, {"q5_1", "native", D_Q5_1},
			{"k8", "k8", 0},
		}},
		{2, 512, []struct { mem, load string; dtype Dtype }{
			{"f32", "f32", 0}, {"c8", "c8", 0}, {"c16", "c16", 0},
			{"q2_k", "native", D_Q2_K}, {"q3_k", "native", D_Q3_K},
			{"q4_k", "native", D_Q4_K}, {"q5_k", "native", D_Q5_K}, {"q6_k", "native", D_Q6_K},
			{"k8", "k8", 0},
		}},
	}
	for _, g := range groups {
		r := rand.New(rand.NewPCG(9, uint64(g.cols)))
		vals := make([]float32, g.rows*g.cols)
		for i := range vals {
			vals[i] = float32(r.NormFloat64())
		}
		x := make([]float32, 2*g.cols)
		for i := range x {
			x[i] = float32(r.NormFloat64() * 4)
		}
		type plane struct {
			mem, load string
			src       WeightSource
		}
		planes := []plane{}
		for _, m := range g.mems {
			var src WeightSource
			switch {
			case m.dtype != 0:
				src = s4NativePlane(t, m.dtype, g.rows, g.cols)
			default:
				src = s4Plane(t, m.mem, g.rows, g.cols, vals)
			}
			planes = append(planes, plane{m.mem, m.load, src})
		}
		p1, _ := NewPool(1)
		defer p1.Close()
		p4, _ := NewPool(4)
		defer p4.Close()
		for _, pl := range planes {
			for _, pol := range s4RunnablePolicies() {
				pol := pol
				pol.Load = pl.load
				xt, _ := NewTensorFrom(x, 2, g.cols)
				y1, _ := NewTensor(g.rows, 2)
				y4, _ := NewTensor(g.rows, 2)
				if err := GEMMS4(p1, pl.src, xt, y1, pol); err != nil {
					// A random matrix can overflow F16 on conversion, which the encoder refuses;
					// such a combination cannot run on this matrix.
					if strings.Contains(err.Error(), "cannot be coded") {
						continue
					}
					t.Fatalf("%s load=%s on %s: %v", pol.ShortName(), pl.load, pl.mem, err)
				}
				if err := GEMMS4(p4, pl.src, xt, y4, pol); err != nil {
					t.Fatal(err)
				}
				for j := 0; j < 2; j++ {
					got := s4Gemv(t, p4, pl.src, x[j*g.cols:(j+1)*g.cols], pol)
					for i := 0; i < g.rows; i++ {
						a, b, c := y1.Data[i*2+j], y4.Data[i*2+j], got[i]
						if math.Float32bits(a) != math.Float32bits(b) || math.Float32bits(a) != math.Float32bits(c) {
							t.Fatalf("%s load=%s on %s order=%s rounding=%s: 1 thread %g, 4 threads %g, GEMV %g", pol.ShortName(), pl.load, pl.mem, pol.order(), pol.Rounding, a, b, c)
						}
					}
				}
			}
		}
	}
}

func TestS4OrderOnlyMattersWhenSumsRound(t *testing.T) {
	r := rand.New(rand.NewPCG(11, 12))
	vals := make([]float32, 256)
	x := make([]float32, 256)
	for i := range vals {
		vals[i] = float32(r.NormFloat64())
		x[i] = float32(r.NormFloat64())
	}
	p, _ := NewPool(1)
	defer p.Close()
	run := func(mem string, pol S4Policy, order string) float32 {
		pol.Load, pol.Order = mem, order
		return s4Gemv(t, p, s4Plane(t, mem, 1, 256, vals), x, pol)[0]
	}
	// Exact integer block sums: order cannot matter.
	pol := s4P("c8", "i32", "i32", "f32")
	if run("c8", pol, OrderElement) != run("c8", pol, OrderLanes) {
		t.Fatal("exact integer sums depend on order")
	}
	// F16 float sums round at every addition: the orders differ here.
	pol = s4P("f32", "f32", "f16", "f32")
	if run("f32", pol, OrderElement) == run("f32", pol, OrderLanes) {
		t.Fatal("f16 accumulator gave the same result in both orders on this data")
	}
}

func TestS4CodesWidenExactly(t *testing.T) {
	// c4 read as c8 or c16 keeps every code and scale.
	r := rand.New(rand.NewPCG(15, 16))
	vals := make([]float32, 64)
	for i := range vals {
		vals[i] = float32(r.NormFloat64())
	}
	src := s4Plane(t, "c4", 1, 64, vals)
	dec := make([]float32, 64)
	if err := src.(QuantView).DecodeRow(0, dec); err != nil {
		t.Fatal(err)
	}
	for _, read := range []string{"c8", "c16"} {
		o := newS4Operand(read, 64, false)
		if err := s4ReadWeights(o, src, 0, make([]float32, 64), false); err != nil {
			t.Fatal(err)
		}
		for i := 0; i < 64; i++ {
			if got := float64(o.code(i)) * o.scale(i); float32(got) != dec[i] {
				t.Fatalf("read=%s element %d: %g, want %g", read, i, got, dec[i])
			}
		}
	}
}

func TestS4SourceRefusesPlacementMismatch(t *testing.T) {
	f, _ := NewF32Source(1, 32, make([]float32, 32))
	// load=native on an F32 matrix is valid, and empty means native.
	if _, err := NewS4Source(f, s4P("f32", "f32", "f32", "f32")); err != nil {
		t.Fatalf("load=native refused a materialized F32 plane: %v", err)
	}
	q, _ := NewQuantView(1, 32, D_Q8_0, make([]byte, 34))
	pol := s4P("f32", "f32", "f32", "f32")
	pol.Load = "f32"
	if _, err := NewS4Source(q, pol); err == nil {
		t.Fatal("load=f32 accepted a Q8_0 plane")
	}
	pol.Load = "c16"
	if _, err := NewS4Source(q, pol); err == nil {
		t.Fatal("load=c16 accepted a Q8_0 plane")
	}
	pol.Load = "c8"
	if _, err := NewS4Source(q, pol); err != nil {
		t.Fatalf("load=c8 refused a Q8_0 plane: %v", err)
	}
}

// TestS4EncodeFromEveryDtype checks the load conversions from every accepted
// dtype: after encoding and decoding, each value is within half a step of the
// target, plus the F32 roundings.
func TestS4EncodeFromEveryDtype(t *testing.T) {
	const rows, cols = 2, 256
	for _, dt := range acceptedDtypes() {
		t.Run(dtypeNameB(dt), func(t *testing.T) {
			data := synthPlane(rows, cols, dt)
			if dt == D_F32 { // synthPlane's raw F32 bytes include NaNs
				for i := 0; i < len(data); i += 4 {
					binary.LittleEndian.PutUint32(data[i:], math.Float32bits(float32(i%31-15)/8))
				}
			}
			src := make([]float32, rows*cols)
			if err := DecodeTensor(src, dt, data); err != nil {
				t.Fatal(err)
			}
			for target, steps := range map[string]float64{"c4": 8, "c8": 127, "c16": 32767, "f16": 0} {
				enc, err := S4Encode(target, dt, data, false)
				if err != nil {
					t.Fatalf("%s from %s refused: %v", target, dtypeNameB(dt), err)
				}
				got := make([]float32, rows*cols)
				if err := DecodeTensor(got, s4LoadDtype[target], enc); err != nil {
					t.Fatal(err)
				}
				for g := 0; g < rows*cols/32; g++ {
					var amax float64
					for _, v := range src[g*32 : (g+1)*32] {
						amax = math.Max(amax, math.Abs(float64(v)))
					}
					for i := g * 32; i < (g+1)*32; i++ {
						// Half a code step, plus the F32 roundings; c4/c8 scales
						// are F16 (relative error up to 2^-11, times up to 127
						// steps); c4's range is −8…+7, so a value on the +
						// side may sit a whole step from the nearest code.
						bound := amax/steps/2*1.002 + amax*math.Ldexp(1, -21)
						// Small scales are F16 subnormals: absolute spacing
						// 2^-24, so up to half of it per step as well.
						switch target {
						case "c8":
							bound += amax*math.Ldexp(1, -11)*1.01 + 127*math.Ldexp(1, -25)
						case "c4":
							bound = amax/8*1.002 + amax*math.Ldexp(1, -11)*1.01 + 8*math.Ldexp(1, -25)
						}
						if steps == 0 {
							bound = math.Abs(float64(src[i]))*math.Ldexp(1, -11) + math.Ldexp(1, -25)
						}
						if d := math.Abs(float64(got[i]) - float64(src[i])); d > bound {
							t.Fatalf("%s elem %d: %g vs exact %g (|Δ| %g > %g)", target, i, got[i], src[i], d, bound)
						}
					}
				}
			}
		})
	}
}

// TestS4C16AccumulatorWidths: a block of 32767 × 32767 products sums to
// 34,357,641,248, which i64 holds and i32 saturates.
func TestS4C16AccumulatorWidths(t *testing.T) {
	raw := make([]byte, 68)
	binary.LittleEndian.PutUint32(raw, math.Float32bits(1))
	for i := 0; i < 32; i++ {
		binary.LittleEndian.PutUint16(raw[4+2*i:], 0x7fff)
	}
	v, _ := NewQuantView(1, 32, D_S4_Q16_0, raw)
	x := make([]float32, 32)
	for i := range x {
		x[i] = 32767 // codes +32767 with scale 1
	}
	p, _ := NewPool(1)
	defer p.Close()
	pol := s4P("c16", "i32", "i64", "f64")
	pol.Load = "c16"
	if got := s4Gemv(t, p, v, x, pol)[0]; got != float32(32*32767.0*32767) {
		t.Fatalf("i64 accumulator: %g", got)
	}
	pol.Accumulator = "i32"
	if got := s4Gemv(t, p, v, x, pol)[0]; got != math.MaxInt32 {
		t.Fatalf("i32 accumulator: %g, want saturation at %d", got, math.MaxInt32)
	}
}
