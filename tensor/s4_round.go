package tensor

import (
	"math"
	"math/big"
)

// Rounding and type helpers for the S4 reference. Values are carried exactly,
// integers as int64 and floats as float64, and each arithmetic step rounds
// once to its type.

// s4Fmt is a binary floating-point format: p significand bits (including
// the hidden bit), emin the smallest normal exponent, max the largest
// finite value.
type s4Fmt struct {
	p    int
	emin int
	max  float64
}

var (
	s4FmtF16 = s4Fmt{11, -14, 65504}
	s4FmtF32 = s4Fmt{24, -126, math.MaxFloat32}
)

// s4RoundTo rounds the exact value x to format f: to nearest, ties to even
// or (away) ties away from zero; values beyond the largest finite become
// infinity, values below the smallest subnormal round to zero.
func s4RoundTo(x float64, f s4Fmt, away bool) float64 {
	if x == 0 || math.IsNaN(x) || math.IsInf(x, 0) {
		return x
	}
	_, e := math.Frexp(x) // |x| in [2^(e-1), 2^e)
	q := e - f.p          // exponent of one unit in the last place
	if min := f.emin - f.p + 1; q < min {
		q = min // subnormal range: fixed spacing
	}
	m := math.Ldexp(x, -q) // exact: a power-of-two scaling
	var r float64
	if away {
		r = math.Round(m) // half away from zero
	} else {
		r = math.RoundToEven(m)
	}
	v := math.Ldexp(r, q)
	if math.Abs(v) > f.max {
		return math.Copysign(math.Inf(1), x)
	}
	return v
}

// s4F16Bits packs a value that is exactly an F16 value into its 16 bits.
func s4F16Bits(v float64) uint16 {
	var sign uint16
	if math.Signbit(v) {
		sign = 0x8000
		v = -v
	}
	switch {
	case math.IsNaN(v):
		return 0x7e00
	case math.IsInf(v, 0):
		return sign | 0x7c00
	case v == 0:
		return sign
	}
	_, e := math.Frexp(v)
	exp := e - 1 // v in [2^exp, 2^(exp+1))
	if exp >= -14 {
		mant := uint16(math.Ldexp(v, -exp)*1024 - 1024)
		return sign | uint16(exp+15)<<10 | mant
	}
	return sign | uint16(math.Ldexp(v, 24)) // subnormal: units of 2^-24
}

// s4F16 rounds x to F16 and returns its bits.
func s4F16(x float64, away bool) uint16 { return s4F16Bits(s4RoundTo(x, s4FmtF16, away)) }

// f32ToF16RNE rounds an F32 value to F16 (ties to even) and returns its
// bits: the F16 narrowing used by the S4 encoders.
func f32ToF16RNE(v float32) uint16 { return s4F16(float64(v), false) }

// s4AwayTie corrects a round-to-nearest-even result s, whose exact value
// was s+err (err exact), to ties-away-from-zero: only an exact tie differs.
func s4AwayTie(s, err float64) float64 {
	if err == 0 || math.IsInf(s, 0) || math.IsNaN(s) {
		return s
	}
	t := math.Nextafter(s, math.Copysign(math.Inf(1), err))
	if 2*err != t-s {
		return s // not a tie: nearest is nearest under both rules
	}
	if math.Abs(t) > math.Abs(s) {
		return t
	}
	return s
}

// s4AddF64 is F64 addition under the rounding rule.
func s4AddF64(a, b float64, away bool) float64 {
	s := a + b
	if !away {
		return s
	}
	bb := s - a // TwoSum: err is the exact rounding error of s
	err := (a - (s - bb)) + (b - bb)
	return s4AwayTie(s, err)
}

// s4MulF64 is F64 multiplication under the rounding rule.
func s4MulF64(a, b float64, away bool) float64 {
	p := a * b
	if !away || p == 0 || math.IsInf(p, 0) || math.IsNaN(p) {
		return p
	}
	if math.Abs(p) < 0x1p-960 {
		// Near the subnormal range the FMA error term is no longer exact;
		// compute the exact product instead.
		x := new(big.Float).SetPrec(2200).SetFloat64(a)
		x.Mul(x, new(big.Float).SetPrec(2200).SetFloat64(b))
		return s4BigToF64(x, away)
	}
	return s4AwayTie(p, math.FMA(a, b, -p))
}

// s4BigToF64 rounds an exact big value to F64.
func s4BigToF64(x *big.Float, away bool) float64 {
	mode := big.ToNearestEven
	if away {
		mode = big.ToNearestAway
	}
	// Round to 53 bits first (correct for every normal result), then let
	// the subnormal spacing apply if the value is that small.
	r := new(big.Float).SetPrec(53).SetMode(mode).Set(x)
	f, _ := r.Float64()
	if math.Abs(f) >= 0x1p-1022 || f == 0 {
		return f
	}
	m := new(big.Float).SetPrec(2200).SetMantExp(x, 1074) // x · 2^1074
	mi, _ := m.Int(nil)
	rem := new(big.Float).Sub(m, new(big.Float).SetInt(mi))
	half := big.NewFloat(0.5)
	cmp := new(big.Float).Abs(rem).Cmp(half)
	if cmp > 0 || cmp == 0 && (away || mi.Bit(0) == 1) {
		if rem.Sign() > 0 {
			mi.Add(mi, big.NewInt(1))
		} else {
			mi.Sub(mi, big.NewInt(1))
		}
	}
	v, _ := new(big.Float).SetInt(mi).Float64()
	return math.Ldexp(v, -1074)
}

// s4DivF32 is F32 division under the rounding rule (the encoders' scale).
// The F64 quotient then F32 rounding gives the correctly rounded result:
// 53 ≥ 2·24 + 2, so the double rounding is innocuous for division.
func s4DivF32(a, b float32, away bool) float32 {
	if !away {
		return a / b
	}
	return float32(s4RoundTo(float64(a)/float64(b), s4FmtF32, away))
}

// s4RoundInt rounds to an integer under the rounding rule.
func s4RoundInt(x float64, away bool) float64 {
	if away {
		return math.Round(x)
	}
	return math.RoundToEven(x)
}
