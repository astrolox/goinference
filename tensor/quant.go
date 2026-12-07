package tensor

import (
	"encoding/binary"
	"fmt"
	"math"
)

// Block decoding: storage type ids (ggml's numbering), block geometry and the
// decoder for each type.

// Dtype is a storage type id.
type Dtype uint32

const (
	D_F32  Dtype = 0
	D_F16  Dtype = 1
	D_Q4_0 Dtype = 2
	D_Q4_1 Dtype = 3
	D_Q5_0 Dtype = 6
	D_Q5_1 Dtype = 7
	D_Q8_0 Dtype = 8
	D_Q2_K Dtype = 10
	D_Q3_K Dtype = 11
	D_Q4_K Dtype = 12
	D_Q5_K Dtype = 13
	D_Q6_K Dtype = 14
	D_BF16 Dtype = 30

	// D_S4_Q16_0 is an in-memory-only type: 32 int16 codes and an F32 scale per
	// block (68 bytes).
	D_S4_Q16_0 Dtype = 0xFFFFFFF0

	// D_S4_K8 is an in-memory-only type: per block of 256 values, an F32 scale,
	// 256 int8 codes and the int16 sum of each 16 consecutive codes (292 bytes).
	// A row whose width is not a multiple of 256 ends in a short block, padded
	// with zeros. The sums are used by the activation encoding, not by weights.
	D_S4_K8 Dtype = 0xFFFFFFF1
)

// geom returns the block size in elements and in bytes; false for an unknown
// type.
func geom(dt Dtype) (blockElems, bytesPerBlock int, ok bool) {
	switch dt {
	case D_F32:
		return 1, 4, true
	case D_F16, D_BF16:
		return 1, 2, true
	case D_Q4_0:
		return 32, 18, true
	case D_Q4_1:
		return 32, 20, true
	case D_Q5_0:
		return 32, 22, true
	case D_Q5_1:
		return 32, 24, true
	case D_Q8_0:
		return 32, 34, true
	case D_S4_Q16_0: // [4:d][32:int16-LE]
		return 32, 68, true
	case D_S4_K8: // [4:d][256:int8][16:int16 sums]
		return 256, 292, true
	case D_Q2_K:
		return 256, 84, true
	case D_Q3_K:
		return 256, 110, true
	case D_Q4_K:
		return 256, 144, true
	case D_Q5_K:
		return 256, 176, true
	case D_Q6_K:
		return 256, 210, true
	default:
		return 0, 0, false
	}
}

// F16ToF32 widens exactly: subnormals are normalized, and Inf and NaN
// propagate.
func F16ToF32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32(h>>10) & 31
	mant := uint32(h & 0x3FF)
	switch {
	case exp == 0 && mant == 0:
		return math.Float32frombits(sign)
	case exp == 0:
		e := uint32(127 - 14) // subnormal: start at 127−14 and shift
		for mant&0x400 == 0 {
			mant <<= 1
			e--
		}
		return math.Float32frombits(sign | e<<23 | (mant&0x3FF)<<13)
	case exp == 31:
		return math.Float32frombits(sign | 0x7F800000 | mant<<13)
	default:
		return math.Float32frombits(sign | (exp+112)<<23 | mant<<13)
	}
}

// k8Blocks is the number of k8 blocks a row of this width needs.
func k8Blocks(cols int) int { return (cols + 255) / 256 }

// DecodeTensor decodes a whole stored image into dst, block by block in
// storage order.
func DecodeTensor(dst []float32, dtype Dtype, data []byte) error {
	be, bp, ok := geom(dtype)
	if !ok {
		return fmt.Errorf("dtype id %d has no decode (policy layer rejects unknown types before decode)", dtype)
	}
	if dtype == D_S4_K8 {
		// A k8 row may end in a short block, so a multi-row image cannot be decoded
		// without its width; use DecodeRow. A full-block image decodes as one row.
		nb := len(data) / bp
		if len(dst) == nb*be {
			scratch := make([]float32, be)
			for b := 0; b < nb; b++ {
				decodeBlock(scratch, dtype, data[b*bp:(b+1)*bp])
				copy(dst[b*be:(b+1)*be], scratch)
			}
			return nil
		}
		return fmt.Errorf("k8 image of %d blocks needs a per-row decode (DecodeRow) or a %d-float dst", nb, nb*be)
	}
	if be == 1 {
		if len(data) != len(dst)*bp {
			return spanErr(int64(len(data)), int64(len(dst))*int64(bp))
		}
		for i := range dst {
			decodeBlock(dst[i:i+1], dtype, data[i*bp:(i+1)*bp])
		}
		return nil
	}
	if len(data)%bp != 0 {
		return spanErr(int64(len(data)), int64(bp))
	}
	if n := len(dst); n != len(data)/bp*be {
		return fmt.Errorf("element count %d does not match the decoded span %d (block dequant precondition)", n, len(data)/bp*be)
	}
	for b := 0; b*bp < len(data); b++ {
		decodeBlock(dst[b*be:(b+1)*be], dtype, data[b*bp:(b+1)*bp])
	}
	return nil
}

// decodeBlock decodes one block into dst, which holds exactly one block.
func decodeBlock(dst []float32, dt Dtype, x []byte) {
	switch dt {
	case D_F32:
		dst[0] = math.Float32frombits(binary.LittleEndian.Uint32(x))
	case D_F16:
		dst[0] = F16ToF32(binary.LittleEndian.Uint16(x))
	case D_BF16: // u16 << 16
		dst[0] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(x)) << 16)

		// --- 32-element blocks: byte j of qs holds element j (low nibble) and
		// element j+16 (high nibble).

	case D_Q8_0: // [2:d][32:int8]; y[i] = qs[i]·d
		d := F16ToF32(binary.LittleEndian.Uint16(x))
		for l := 0; l < 32; l++ {
			dst[l] = d * float32(int8(x[2+l]))
		}
	case D_S4_Q16_0: // [4:d][32:int16-LE]; y[i] = d·qs[i]
		d := math.Float32frombits(binary.LittleEndian.Uint32(x))
		for l := 0; l < 32; l++ {
			dst[l] = d * float32(int16(binary.LittleEndian.Uint16(x[4+2*l:])))
		}
	case D_S4_K8: // [4:d][256:int8][16:int16 sums]; y[i] = d·qs[i]
		d := math.Float32frombits(binary.LittleEndian.Uint32(x))
		for l := 0; l < 256; l++ {
			dst[l] = d * float32(int8(x[4+l]))
		}
	case D_Q4_0: // [2:d][16:qs]; y = ((nib)−8)·d
		d := F16ToF32(binary.LittleEndian.Uint16(x))
		for j := 0; j < 16; j++ {
			dst[j] = d * float32(int(x[2+j]&0xF)-8)
			dst[j+16] = d * float32(int(x[2+j]>>4)-8)
		}
	case D_Q4_1: // [2:d][2:m][16:qs]; y = nib·d + m
		d := F16ToF32(binary.LittleEndian.Uint16(x[0:]))
		m := F16ToF32(binary.LittleEndian.Uint16(x[2:]))
		for j := 0; j < 16; j++ {
			dst[j] = d*float32(x[4+j]&0xF) + m
			dst[j+16] = d*float32(x[4+j]>>4) + m
		}
	case D_Q5_0: // [2:d][4:qh][16:qs]; y = ((nib|bit₀<<4)−16)·d
		d := F16ToF32(binary.LittleEndian.Uint16(x[0:]))
		qh := binary.LittleEndian.Uint32(x[2:])
		for j := 0; j < 16; j++ {
			xh0 := ((qh >> uint(j)) & 1) << 4
			xh1 := ((qh >> uint(j+16)) & 1) << 4
			dst[j] = d * float32(int(x[6+j]&0xF)|int(xh0)-16)
			dst[j+16] = d * float32(int(x[6+j]>>4)|int(xh1)-16)
		}
	case D_Q5_1: // [2:d][2:m][4:qh][16:qs]; y = (nib|bit₀<<4)·d + m
		d := F16ToF32(binary.LittleEndian.Uint16(x[0:]))
		m := F16ToF32(binary.LittleEndian.Uint16(x[2:]))
		qh := binary.LittleEndian.Uint32(x[4:])
		for j := 0; j < 16; j++ {
			xh0 := ((qh >> uint(j)) & 1) << 4
			xh1 := ((qh >> uint(j+16)) & 1) << 4
			dst[j] = d*float32(int(x[8+j]&0xF)|int(xh0)) + m
			dst[j+16] = d*float32(int(x[8+j]>>4)|int(xh1)) + m
		}

		// --- super-blocks of 256

	case D_Q2_K: // scales[16]@0, qs[64]@16, d@80, dmin@82
		d := F16ToF32(binary.LittleEndian.Uint16(x[80:]))
		dmin := F16ToF32(binary.LittleEndian.Uint16(x[82:]))
		for half := 0; half < 2; half++ { // two 128-value halves
			n := half * 128
			A := x[16+half*32:] // 32-byte half-run, byte-pairs [l, l+16]
			for j := 0; j < 4; j++ {
				shift := uint(2 * j)
				is := half*8 + 2*j
				dl := d * float32(x[is]&0xF)
				ml := dmin * float32(x[is]>>4)
				for l := 0; l < 16; l++ {
					dst[n+j*32+l] = dl*float32(A[l]>>shift&3) - ml
				}
				dl = d * float32(x[is+1]&0xF)
				ml = dmin * float32(x[is+1]>>4)
				for l := 0; l < 16; l++ {
					dst[n+j*32+16+l] = dl*float32(A[l+16]>>shift&3) - ml
				}
			}
		}

	case D_Q3_K: // hmask[32]@0, qs[64]@32, scales[12]@96, d@108
		d := F16ToF32(binary.LittleEndian.Uint16(x[108:]))
		const kmask1 = uint32(0x03030303)
		const kmask2 = uint32(0x0f0f0f0f)
		aux0 := le32(x[96:100])
		aux1 := le32(x[100:104])
		aux2 := le32(x[104:108])
		tmp := aux2
		w2 := (aux0>>4)&kmask2 | ((tmp>>4)&kmask1)<<4
		w3 := (aux1>>4)&kmask2 | ((tmp>>6)&kmask1)<<4
		w0 := aux0&kmask2 | (tmp&kmask1)<<4
		w1 := aux1&kmask2 | ((tmp>>2)&kmask1)<<4
		words := [4]uint32{w0, w1, w2, w3}
		sc := [16]int8{}
		for i := 0; i < 16; i++ {
			sc[i] = int8(uint8(words[i/4] >> (8 * (i % 4)) & 0xFF))
		}
		for half := 0; half < 2; half++ {
			n := half * 128
			A := x[32+half*32:] // 32-byte half-run (byte-pairs [l, l+16])
			for j := 0; j < 4; j++ {
				shift := uint(2 * j)
				signBit := uint8(1) << uint(4*half+j)
				is := half*8 + 2*j
				dl := d * float32(int32(sc[is])-32)
				for l := 0; l < 16; l++ {
					// 2-bit code, minus 4 when the hmask bit is clear
					code := int32(A[l]>>shift&3) - 4*b2i32(x[l]&signBit == 0)
					dst[n+j*32+l] = dl * float32(code)
				}
				dl = d * float32(int32(sc[is+1])-32)
				for l := 0; l < 16; l++ {
					code := int32(A[l+16]>>shift&3) - 4*b2i32(x[l+16]&signBit == 0)
					dst[n+j*32+16+l] = dl * float32(code)
				}
			}
		}

	case D_Q4_K, D_Q5_K:
		// Q4_K: d@0 dmin@2 scales[12]@4 qs[128]@16
		// Q5_K: d@0 dmin@2 qh[32]@4 scales[12]@36 qs[128]@48
		d := F16ToF32(binary.LittleEndian.Uint16(x[0:]))
		dmin := F16ToF32(binary.LittleEndian.Uint16(x[2:]))
		var scales, qs, qh []byte
		if dt == D_Q4_K {
			scales, qs = x[4:16], x[16:144]
		} else {
			qh, scales, qs = x[4:36], x[36:48], x[48:176]
		}
		for g := 0; g < 8; g++ { // 8 sub-blocks of 32
			sc, mn := getScaleMinK4(g, scales)
			dl := d * float32(sc)
			ml := dmin * float32(mn)
			run := qs[g/2*32:]
			var word uint32
			if dt == D_Q5_K {
				word = le32(qh[g*4 : g*4+4])
			}
			for l := 0; l < 32; l++ {
				nib := run[l] & 0xF
				if g%2 == 1 {
					nib = run[l] >> 4
				}
				if dt == D_Q4_K {
					dst[g*32+l] = dl*float32(nib) - ml
				} else {
					xb := int(nib) | int((word>>uint(l))&1)<<4
					dst[g*32+l] = dl*float32(xb) - ml
				}
			}
		}

	case D_Q6_K: // ql[128]@0, qh[64]@128, scales[16]@192, d@208 (210 B total)
		d := F16ToF32(binary.LittleEndian.Uint16(x[208:]))
		for half := 0; half < 2; half++ {
			n := half * 128
			ql := x[half*64:]
			qh := x[128+half*32:]
			scal := x[192+half*8:] // layout: [128 ql][64 qh][16 scales][2 d]
			for l := 0; l < 32; l++ {
				is := l / 16
				q1 := (int32(ql[l]&0xF) | int32(qh[l]>>0&3)<<4) - 32
				q2 := (int32(ql[l+32]&0xF) | int32(qh[l]>>2&3)<<4) - 32
				q3 := (int32(ql[l]>>4) | int32(qh[l]>>4&3)<<4) - 32
				q4 := (int32(ql[l+32]>>4) | int32(qh[l]>>6&3)<<4) - 32
				dst[n+l] = d * float32(int8(scal[is+0])) * float32(q1)
				dst[n+l+32] = d * float32(int8(scal[is+2])) * float32(q2)
				dst[n+l+64] = d * float32(int8(scal[is+4])) * float32(q3)
				dst[n+l+96] = d * float32(int8(scal[is+6])) * float32(q4)
			}
		}
	}
}

// getScaleMinK4 unpacks the 6-bit scale and min fields: 12 bytes hold 16.
func getScaleMinK4(j int, q []byte) (uint8, uint8) {
	if j < 4 {
		return q[j] & 63, q[j+4] & 63
	}
	d := (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4)
	m := (q[j+4] >> 4) | ((q[j] >> 6) << 4) // q[j], not q[j-4]
	return d, m
}

func le32(b []byte) uint32 {
	return uint32(b[0]) | uint32(b[1])<<8 | uint32(b[2])<<16 | uint32(b[3])<<24
}

func b2i32(b bool) int32 {
	if b {
		return 1
	}
	return 0
}

func spanErr(got, want int64) error {
	return fmt.Errorf("byte span %d is not a multiple of %d (block dequant precondition)", got, want)
}

// NumElems returns how many elements the byte span holds, or -1 if it is not
// a whole number of blocks.
func NumElems(dtype Dtype, nbytes int) int {
	be, bp, ok := geom(dtype)
	if !ok || nbytes%bp != 0 {
		return -1
	}
	if dtype == D_S4_K8 {
		// A k8 row may end in a short block, so the count needs the width.
		return -1
	}
	return nbytes / bp * be
}

// QuantView is a matrix stored as quantized blocks, packed row by row along
// the row length. The bytes stay where they are and kernels decode per block.
type QuantView struct {
	rows  int // outputs
	cols  int // row length
	dtype Dtype
	bytes []byte // read-only; row r starts at r·rowSpan
}

// NewQuantView checks that rows are whole blocks and that the byte length
// matches.
func NewQuantView(rows, cols int, dtype Dtype, data []byte) (QuantView, error) {
	be, bp, ok := geom(dtype)
	if !ok {
		return QuantView{}, fmt.Errorf("dtype id %d is not a decodable storage type", dtype)
	}
	if rows <= 0 || cols <= 0 {
		return QuantView{}, fmt.Errorf("quant view needs positive dims, got %d×%d", rows, cols)
	}
	blocks := cols / be
	if dtype == D_S4_K8 {
		// k8 takes any width: the final block may be short.
		blocks = k8Blocks(cols)
	} else if cols%be != 0 {
		return QuantView{}, fmt.Errorf("cols %d is not a multiple of the %d-element block size (per-row packing over the in axis)", cols, be)
	}
	want := rows * blocks * bp
	if len(data) != want {
		return QuantView{}, fmt.Errorf("byte span %d does not match the %d×%d id-%d geometry (want %d)", len(data), rows, cols, dtype, want)
	}
	return QuantView{rows: rows, cols: cols, dtype: dtype, bytes: data}, nil
}

func (v QuantView) Rows() int    { return v.rows }
func (v QuantView) Cols() int    { return v.cols }
func (v QuantView) Dtype() Dtype { return v.dtype }

// rowSpan is one row's byte span (whole blocks over the in axis; k8: whole
// zero-padded blocks, the last one possibly short).
func (v QuantView) rowSpan() int {
	_, bp, _ := geom(v.dtype)
	blocks := v.cols / blockElems(v.dtype)
	if v.dtype == D_S4_K8 {
		blocks = k8Blocks(v.cols)
	}
	return blocks * bp
}

func blockElems(dt Dtype) int {
	be, _, _ := geom(dt)
	return be
}

// DecodeRow decodes row r into dst, which holds cols floats.
func (v QuantView) DecodeRow(r int, dst []float32) error {
	if r < 0 || r >= v.rows {
		return fmt.Errorf("row %d outside [0,%d)", r, v.rows)
	}
	if len(dst) != v.cols {
		return fmt.Errorf("dst has %d floats, want cols %d", len(dst), v.cols)
	}
	be, bp, _ := geom(v.dtype)
	var blocks int
	if v.dtype == D_S4_K8 {
		// k8: whole zero-padded blocks, the last possibly short.
		blocks = k8Blocks(v.cols)
		row := v.bytes[r*v.rowSpan() : (r+1)*v.rowSpan()]
		scratch := make([]float32, be)
		for ib := 0; ib < blocks; ib++ {
			decodeBlock(scratch, v.dtype, row[ib*bp:(ib+1)*bp])
			lo := ib * be
			copy(dst[lo:min(lo+be, v.cols)], scratch)
		}
		return nil
	}
	blocks = v.cols / be
	row := v.bytes[r*v.rowSpan() : (r+1)*v.rowSpan()]
	for ib := 0; ib < blocks; ib++ {
		decodeBlock(dst[ib*be:(ib+1)*be], v.dtype, row[ib*bp:(ib+1)*bp])
	}
	return nil
}
