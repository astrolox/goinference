package tensor

import (
	"encoding/binary"
	"math"
)

// Accessors for stored weight formats: codes and scales read straight from
// one row's bytes. A code is the signed number, so a format's fixed shift
// (Q4_0's −8, Q5_0's −16, Q6_K's −32, Q3_K's −4) is part of how it is stored.
// Per-block minima (Q4_K, Q5_K, Q2_K, Q4_1, Q5_1) are applied through the
// offset sum.
//
// All functions take one row's bytes and element indices within the row.

// s4ScaleMinK4 returns sub-block j's 6-bit scale and minimum from a q4_k or
// q5_k super-block's 12 scale bytes.
func s4ScaleMinK4(j int, q []byte) (sc, m int64) {
	if j < 4 {
		return int64(q[j] & 63), int64(q[j+4] & 63)
	}
	return int64(q[j+4]&0xF) | int64(q[j-4]>>6)<<4,
		int64(q[j+4]>>4) | int64(q[j+0]>>6)<<4
}

// s4Q3KScales unpacks a q3_k super-block's 12 scale bytes into its 16
// sub-block scales, each in [−32, 31].
func s4Q3KScales(scales []byte) (sc [16]int64) {
	var aux [3]uint32
	for i := range aux {
		aux[i] = binary.LittleEndian.Uint32(scales[4*i:])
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
	for i := range sc {
		sc[i] = int64(int8(uint8(words[i/4]>>(8*(i%4))))) - 32
	}
	return sc
}

// s4NativeCode returns element i's code.
func s4NativeCode(kind string, row []byte, i int) int64 {
	switch kind {
	case "c4": // Q4_0: nibble − 8, one F16 scale per 32 (18 bytes)
		sb, j := i/32, i%32
		v := row[sb*18+2+j%16]
		if j >= 16 {
			v >>= 4
		}
		return int64(v&0x0f) - 8

	case "q5_0": // (nibble | extra bit) − 16, F16 scale per 32 (22 bytes)
		sb, j := i/32, i%32
		qh := binary.LittleEndian.Uint32(row[sb*22+2:])
		v := row[sb*22+6+j%16]
		nib := int64(v & 0x0f)
		if j >= 16 {
			nib = int64(v >> 4)
		}
		if qh>>uint(j)&1 != 0 {
			nib |= 0x10
		}
		return nib - 16

	case "q4_1": // unsigned nibble, float d and m per 32 (20 bytes)
		sb, j := i/32, i%32
		v := row[sb*20+4+j%16]
		if j >= 16 {
			v >>= 4
		}
		return int64(v & 0x0f)

	case "q5_1": // q5_0's bits with a float d and m per 32 (24 bytes)
		sb, j := i/32, i%32
		qh := binary.LittleEndian.Uint32(row[sb*24+4:])
		v := row[sb*24+8+j%16]
		nib := int64(v & 0x0f)
		if j >= 16 {
			nib = int64(v >> 4)
		}
		if qh>>uint(j)&1 != 0 {
			nib |= 0x10
		}
		return nib

	case "q2_k": // 2-bit codes; 16 sub-blocks of 16; scales[16], qs[64], d, dmin (84 bytes)
		sb, r := i/256, i%256
		shift := uint(r%128/32) * 2
		return int64(row[sb*84+16+(r/128)*32+r%32]>>shift) & 3

	case "q3_k": // (2-bit code, −4 unless the hmask bit is set); 16 sub-blocks of 16 (110 bytes)
		sb, r := i/256, i%256
		shift := uint(r%128/32) * 2
		code := int64(row[sb*110+32+(r/128)*32+r%32]>>shift) & 3
		if row[sb*110+i%32]&byte(1<<(uint(i/32)%8)) == 0 {
			code -= 4
		}
		return code

	case "q4_k": // unsigned nibble; 6-bit scale and min per 32 (144 bytes)
		sb, r := i/256, i%256
		v := row[sb*144+16+(r/64)*32+r%32]
		if r%64 >= 32 {
			v >>= 4
		}
		return int64(v & 0x0f)

	case "q5_k": // q4_k's nibbles plus one extra bit per element
		// 176 bytes: d@0, dmin@2, qh[32]@4, scales[12]@36, qs[128]@48
		sb, r := i/256, i%256
		v := row[sb*176+48+(r/64)*32+r%32]
		nib := int64(v & 0x0f)
		if r%64 >= 32 {
			nib = int64(v >> 4)
		}
		if row[sb*176+4+(r>>3)]>>uint(r&7)&1 != 0 {
			nib |= 0x10
		}
		return nib

	case "q6_k": // 6-bit code − 32; int8 scale per 16 (210 bytes)
		sb, r := i/256, i%256
		q, l := r/32, r%32 // q%4: the quadrant within the 128-value half
		ql := row[sb*210+(r/128)*64+l+(q%2)*32]
		nib := int64(ql & 0x0f)
		if q%4 >= 2 {
			nib = int64(ql >> 4)
		}
		high := int64(row[sb*210+128+(r/128)*32+l]>>uint((q%4)*2)) & 3
		return (nib | high<<4) - 32

	case "k8": // in-memory k8 (D_S4_K8): int8 codes, F32 scale per 256 (292 bytes)
		return int64(int8(row[i/256*292+4+i%256]))
	}
	panic("s4: native code of kind " + kind)
}

// s4NativeStretchScale returns the main float scale of the stretch starting
// at element base: a block's F16 scale or a super-block's.
func s4NativeStretchScale(kind string, row []byte, base int) float64 {
	switch kind {
	case "c4":
		return float64(F16ToF32(binary.LittleEndian.Uint16(row[base/32*18:])))
	case "q5_0":
		return float64(F16ToF32(binary.LittleEndian.Uint16(row[base/32*22:])))
	case "q4_1":
		return float64(F16ToF32(binary.LittleEndian.Uint16(row[base/32*20:])))
	case "q5_1":
		return float64(F16ToF32(binary.LittleEndian.Uint16(row[base/32*24:])))
	case "q2_k":
		return float64(F16ToF32(binary.LittleEndian.Uint16(row[base/256*84+80:])))
	case "q3_k":
		return float64(F16ToF32(binary.LittleEndian.Uint16(row[base/256*110+108:])))
	case "q4_k":
		return float64(F16ToF32(binary.LittleEndian.Uint16(row[base/256*144:])))
	case "q5_k":
		return float64(F16ToF32(binary.LittleEndian.Uint16(row[base/256*176:])))
	case "q6_k":
		return float64(F16ToF32(binary.LittleEndian.Uint16(row[base/256*210+208:])))
	case "k8":
		return float64(math.Float32frombits(binary.LittleEndian.Uint32(row[base/256*292:])))
	}
	panic("s4: native stretch scale of kind " + kind)
}

// s4NativeSubScale returns the integer scale of sub-block gsi, counting
// through the row.
func s4NativeSubScale(kind string, row []byte, gsi int) int64 {
	switch kind {
	case "q2_k":
		return int64(row[gsi/16*84+gsi%16] & 0xF)
	case "q3_k":
		sb := gsi / 16
		sc := s4Q3KScales(row[sb*110+96 : sb*110+108])
		return sc[gsi%16]
	case "q4_k":
		sc, _ := s4ScaleMinK4(gsi%8, row[gsi/8*144+4:gsi/8*144+16])
		return sc
	case "q5_k":
		sc, _ := s4ScaleMinK4(gsi%8, row[gsi/8*176+36:gsi/8*176+48])
		return sc
	case "q6_k":
		return int64(int8(row[gsi/16*210+192+gsi%16]))
	}
	panic("s4: native sub-block scale of kind " + kind)
}

// s4NativeSubMin returns the integer sub-block minimum of the kind-2
// K-quants (q4_K, q5_K, q2_K).
func s4NativeSubMin(kind string, row []byte, gsi int) int64 {
	switch kind {
	case "q2_k":
		return int64(row[gsi/16*84+gsi%16] >> 4)
	case "q4_k":
		_, m := s4ScaleMinK4(gsi%8, row[gsi/8*144+4:gsi/8*144+16])
		return m
	case "q5_k":
		_, m := s4ScaleMinK4(gsi%8, row[gsi/8*176+36:gsi/8*176+48])
		return m
	}
	panic("s4: native sub-block minimum of kind " + kind)
}

// s4NativeDMin returns a q4_K/q5_K/q2_K superblock's dmin (the minimums'
// own F16 scale).
func s4NativeDMin(kind string, row []byte, base int) float64 {
	switch kind {
	case "q2_k":
		return float64(F16ToF32(binary.LittleEndian.Uint16(row[base/256*84+82:])))
	case "q4_k":
		return float64(F16ToF32(binary.LittleEndian.Uint16(row[base/256*144+2:])))
	case "q5_k":
		return float64(F16ToF32(binary.LittleEndian.Uint16(row[base/256*176+2:])))
	}
	panic("s4: native dmin of kind " + kind)
}

// s4NativeFMin returns a q4_1/q5_1 block's float minimum m.
func s4NativeFMin(kind string, row []byte, base int) float64 {
	switch kind {
	case "q4_1":
		return float64(F16ToF32(binary.LittleEndian.Uint16(row[base/32*20+2:])))
	case "q5_1":
		return float64(F16ToF32(binary.LittleEndian.Uint16(row[base/32*24+2:])))
	}
	panic("s4: native minimum of kind " + kind)
}
