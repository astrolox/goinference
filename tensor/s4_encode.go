package tensor

import (
	"encoding/binary"
	"fmt"
	"math"
)

// The S4 encoders, float to codes, one per target type, used both at load and
// at every multiply. Each takes one block of F32 values and the rounding
// rule.
//
//   - c8: scale = amax/127 in F32, stored as F16; codes = the nearest integer
//     to x / stored scale, clamped to ±127 (Q8_0's layout).
//   - c16: scale = amax/32767, stored as F32; codes clamped to ±32767.
//   - c4: the largest-magnitude value (first such, sign kept) / −8, stored as
//     F16; codes clamped to −8…+7 (Q4_0's layout).
//
// A block of zeros codes with scale 0. A scale that underflows its stored
// type becomes zero; one that overflows F16 becomes infinity. Non-finite
// inputs are an error.
//
// The quotient x / scale is computed in F64 before rounding to an integer,
// which matches rounding the exact quotient because both have 24-bit
// significands.

func s4Amax(x []float32) (amax, maxv float32, err error) {
	for _, v := range x {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return 0, 0, fmt.Errorf("s4: non-finite value %g cannot be coded", v)
		}
		if a := float32(math.Abs(float64(v))); a > amax {
			amax, maxv = a, v
		}
	}
	return amax, maxv, nil
}

func s4Codes(x []float32, scale float32, lo, hi float64, away bool, put func(i int, q int64)) {
	for i, v := range x {
		var q float64
		if scale != 0 {
			q = s4RoundInt(float64(v)/float64(scale), away)
		}
		q = math.Max(lo, math.Min(hi, q))
		put(i, int64(q))
	}
}

// s4EncC8 codes one block to c8: F16 scale bits and int8 codes.
func s4EncC8(x []float32, away bool, codes []int8) (uint16, error) {
	amax, _, err := s4Amax(x)
	if err != nil || amax == 0 {
		clear(codes)
		return 0, err
	}
	h := s4F16(float64(s4DivF32(amax, 127, away)), away)
	s4Codes(x, F16ToF32(h), -127, 127, away, func(i int, q int64) { codes[i] = int8(q) })
	return h, nil
}

// s4EncC8F32Scale is the c8 encoder with an unrounded F32 scale and scale 1 for a
// block of zeros.
func s4EncC8F32Scale(x []float32, codes []int8) (float32, error) {
	amax, _, err := s4Amax(x)
	if err != nil {
		return 0, err
	}
	if amax == 0 {
		clear(codes)
		return 1, nil
	}
	d := amax / 127
	s4Codes(x, d, -127, 127, false, func(i int, q int64) { codes[i] = int8(q) })
	return d, nil
}

// s4EncC16 codes one block to c16: F32 scale and int16 codes.
func s4EncC16(x []float32, away bool, codes []int16) (float32, error) {
	amax, _, err := s4Amax(x)
	if err != nil || amax == 0 {
		clear(codes)
		return 0, err
	}
	d := s4DivF32(amax, 32767, away)
	s4Codes(x, d, -32767, 32767, away, func(i int, q int64) { codes[i] = int16(q) })
	return d, nil
}

// s4EncC4 codes one block to c4: F16 scale bits and codes in −8…+7.
func s4EncC4(x []float32, away bool, codes []int8) (uint16, error) {
	amax, maxv, err := s4Amax(x)
	if err != nil || amax == 0 {
		clear(codes)
		return 0, err
	}
	h := s4F16(float64(s4DivF32(maxv, -8, away)), away)
	s4Codes(x, F16ToF32(h), -8, 7, away, func(i int, q int64) { codes[i] = int8(q) })
	return h, nil
}

// s4PackC4 writes one c4 block in Q4_0's layout: F16 scale, then 16
// bytes holding elements 0–15 in the low nibbles and 16–31 in the high
// nibbles, each code stored plus 8.
func s4PackC4(dst []byte, h uint16, codes []int8) {
	binary.LittleEndian.PutUint16(dst, h)
	for j := 0; j < 16; j++ {
		dst[2+j] = byte(codes[j]+8) | byte(codes[j+16]+8)<<4
	}
}

// s4EncK8 codes up to 256 values to k8: an F32 scale of amax/127, int8 codes
// and the int16 sum of each 16 consecutive codes. A short block leaves the
// unused tail zero. A block of zeros, or a scale that underflows, codes as
// zeros; non-finite inputs are an error.
func s4EncK8(x []float32, away bool, codes []int8, sums []int16) (float32, error) {
	// Cleared first: a shorter final block (or a zero block) must leave
	// the unused tail zero, and callers may reuse the arrays.
	clear(codes)
	clear(sums)
	amax, _, err := s4Amax(x)
	if err != nil {
		return 0, err
	}
	if amax == 0 {
		return 0, nil
	}
	d := s4DivF32(amax, 127, away)
	s4Codes(x, d, -127, 127, away, func(i int, q int64) { codes[i] = int8(q) })
	for j := range sums {
		lo := 16 * j
		if lo >= len(x) {
			sums[j] = 0
			continue
		}
		var s int32
		for _, c := range codes[lo:min(lo+16, len(x))] {
			s += int32(c)
		}
		sums[j] = int16(s)
	}
	return d, nil
}

// s4PackK8 writes one k8 block: F32 scale, 256 int8 codes, 16 int16 sums.
func s4PackK8(dst []byte, d float32, codes []int8, sums []int16) {
	binary.LittleEndian.PutUint32(dst, math.Float32bits(d))
	for i, c := range codes {
		dst[4+i] = byte(c)
	}
	for j, s := range sums {
		binary.LittleEndian.PutUint16(dst[4+256+2*j:], uint16(s))
	}
}

// s4UnpackC4 reads one c4 block's codes (−8…+7) and scale bits.
func s4UnpackC4(src []byte, codes []int8) uint16 {
	for j := 0; j < 16; j++ {
		codes[j] = int8(src[2+j]&0x0f) - 8
		codes[j+16] = int8(src[2+j]>>4) - 8
	}
	return binary.LittleEndian.Uint16(src)
}

// S4Encode converts a stored tensor to an S4 load type ("f16", "c4", "c8"
// or "c16"), with the rounding rule (true: half away from zero). A tensor
// already in that type is copied unchanged.
func S4Encode(target string, dtype Dtype, data []byte, away bool) ([]byte, error) {
	dst, ok := s4LoadDtype[target]
	if !ok {
		return nil, fmt.Errorf("s4: no encoder for %q", target)
	}
	if dtype == dst {
		return append([]byte(nil), data...), nil
	}
	n := NumElems(dtype, len(data))
	if n < 0 {
		return nil, fmt.Errorf("s4: %d bytes do not decode under dtype id %d", len(data), uint32(dtype))
	}
	if target == "f16" {
		vals := make([]float32, n)
		if err := DecodeTensor(vals, dtype, data); err != nil {
			return nil, err
		}
		out := make([]byte, 2*n)
		for i, v := range vals {
			binary.LittleEndian.PutUint16(out[2*i:], s4F16(float64(v), away))
		}
		return out, nil
	}
	if target == "k8" {
		// k8 takes any width: blocks of 256, the final one possibly short, stored as
		// full zero-padded 292-byte blocks.
		vals := make([]float32, n)
		if err := DecodeTensor(vals, dtype, data); err != nil {
			return nil, err
		}
		out := make([]byte, k8Blocks(n)*292)
		var codes [256]int8
		var sums [16]int16
		for b := 0; b < k8Blocks(n); b++ {
			block := vals[b*256 : min((b+1)*256, n)]
			d, err := s4EncK8(block, away, codes[:], sums[:])
			if err != nil {
				return nil, fmt.Errorf("block %d: %w", b, err)
			}
			s4PackK8(out[b*292:], d, codes[:], sums[:])
		}
		return out, nil
	}
	if n%32 != 0 {
		return nil, fmt.Errorf("s4: %s output requires whole 32-element blocks, got %d elements", target, n)
	}
	var span int
	switch target {
	case "c4":
		span = 18
	case "c8":
		span = 34
	case "c16":
		span = 68
	}
	out := make([]byte, n/32*span)
	var c8 [32]int8
	var c16 [32]int16
	err := s4ForEachBlock32(dtype, data, n, func(b int, block []float32) error {
		o := out[b*span:][:span]
		switch target {
		case "c4":
			h, err := s4EncC4(block, away, c8[:])
			if err != nil {
				return fmt.Errorf("block %d: %w", b, err)
			}
			s4PackC4(o, h, c8[:])
		case "c8":
			h, err := s4EncC8(block, away, c8[:])
			if err != nil {
				return fmt.Errorf("block %d: %w", b, err)
			}
			binary.LittleEndian.PutUint16(o, h)
			for i, q := range c8 {
				o[2+i] = byte(q)
			}
		case "c16":
			d, err := s4EncC16(block, away, c16[:])
			if err != nil {
				return fmt.Errorf("block %d: %w", b, err)
			}
			binary.LittleEndian.PutUint32(o, math.Float32bits(d))
			for i, q := range c16 {
				binary.LittleEndian.PutUint16(o[4+2*i:], uint16(q))
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// S4EncodeQ8_0 is the c8 encoder with ties to even.
func S4EncodeQ8_0(dtype Dtype, data []byte) ([]byte, error) {
	return S4Encode("c8", dtype, data, false)
}

// S4EncodeQ16_0 is the c16 encoder with ties to even.
func S4EncodeQ16_0(dtype Dtype, data []byte) ([]byte, error) {
	return S4Encode("c16", dtype, data, false)
}

// s4ForEachBlock32 decodes n elements of a stored plane to F32 and calls fn
// for each group of 32 in order.
func s4ForEachBlock32(dtype Dtype, data []byte, n int, fn func(b int, block []float32) error) error {
	be, bp, ok := geom(dtype)
	if !ok || be%32 != 0 && be != 1 {
		return fmt.Errorf("s4: dtype %d cannot be converted in 32-element groups", dtype)
	}
	decoded := make([]float32, max(be, 32))
	for b := 0; b < n/32; b++ {
		block := decoded[:32]
		if be == 1 {
			if err := DecodeTensor(block, dtype, data[b*32*bp:(b+1)*32*bp]); err != nil {
				return err
			}
		} else {
			if b%(be/32) == 0 {
				if err := DecodeTensor(decoded[:be], dtype, data[(b/(be/32))*bp:][:bp]); err != nil {
					return err
				}
			}
			block = decoded[(b%(be/32))*32:][:32]
		}
		if err := fn(b, block); err != nil {
			return err
		}
	}
	return nil
}
