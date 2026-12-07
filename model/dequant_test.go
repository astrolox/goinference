package model

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/astrolox/goinference/format"
)

// Block bytes are assembled by hand, so that the expected values follow from
// the block formulas on paper.

func f16b(h uint16) []byte {
	var b [2]byte
	binary.LittleEndian.PutUint16(b[:], h)
	return b[:]
}

func materializeOne(t *testing.T, dtype format.Dtype, dims []int64, data []byte) []float32 {
	t.Helper()
	tr := format.NamedRaw{Name: "x.weight", Dims: dims, Dtype: dtype, Data: data}
	got, err := Materialize(tr)
	if err != nil {
		t.Fatalf("materialize: %v", err)
	}
	return got
}

func TestDequantQ8_0(t *testing.T) {
	var data []byte
	data = append(data, f16b(0x3800)...) // d = 0.5
	for i := 0; i < 32; i++ {
		data = append(data, 0)
	}
	data[2] = 1
	data[3] = 0xFF // −1 as int8
	data[4] = 127
	got := materializeOne(t, format.Dtype(8), []int64{32}, data)
	if got[0] != 0.5 || got[1] != -0.5 || got[2] != 63.5 || got[3] != 0 {
		t.Fatalf("q8_0: %v", got[:4])
	}
}

func TestDequantQ4_0(t *testing.T) {
	data := append([]byte{}, f16b(0x3400)...) // d = 0.25
	data = append(data, 0xE3)                 // low nib 3 (el0) → −1.25; high nib 14 (el16) → 1.5
	for i := 0; i < 15; i++ {
		data = append(data, 0)
	}
	got := materializeOne(t, format.Dtype(2), []int64{32}, data)
	if got[0] != -1.25 || got[16] != 1.5 { // (14−8)·0.25 = 1.5
		t.Fatalf("q4_0: %v %v", got[0], got[16])
	}
}

func TestDequantQ4_1(t *testing.T) {
	data := append([]byte{}, f16b(0x4000)...) // d = 2
	data = append(data, f16b(0x3C00)...)      // m = 1
	data = append(data, 0x95)                 // low nib 5 (el0) → 11; high nib 9 (el16) → 19
	for i := 0; i < 15; i++ {
		data = append(data, 0)
	}
	got := materializeOne(t, format.Dtype(3), []int64{32}, data)
	if got[0] != 11 || got[16] != 19 {
		t.Fatalf("q4_1: %v %v", got[0], got[16])
	}
}

func TestDequantQ5_0(t *testing.T) {
	data := append([]byte{}, f16b(0x3C00)...) // d = 1
	data = append(data, 0x01, 0, 0, 0)        // qh word: bit0 set
	data = append(data, 0x02, 0x04)           // byte0 low nib 2 (el0), byte1 low nib 4 (el1)
	for i := 0; i < 14; i++ {
		data = append(data, 0)
	}
	got := materializeOne(t, format.Dtype(6), []int64{32}, data)
	// el0: nib 2 | bit0<<4 = 18 → (18−16)·1 = 2
	// el1: nib 4 | 0 = 4 → −12
	// el16: nib = byte0>>4 = 0 | bit16 = 0 → −16
	if got[0] != 2 || got[1] != -12 || got[16] != -16 {
		t.Fatalf("q5_0: %v %v %v", got[0], got[1], got[16])
	}
}

func TestDequantQ5_1(t *testing.T) {
	data := append([]byte{}, f16b(0x4000)...) // d = 2
	data = append(data, f16b(0x3800)...)      // m = 0.5
	data = append(data, 0x01, 0, 0, 0)        // qh bit0
	data = append(data, 0x01, 0)              // byte0: low nib 1 (el0)
	for i := 0; i < 14; i++ {
		data = append(data, 0)
	}
	got := materializeOne(t, format.Dtype(7), []int64{32}, data)
	if got[0] != 34.5 { // (1|16)·2 + 0.5
		t.Fatalf("q5_1: %v", got[0])
	}
}

func TestDequantQ2_K(t *testing.T) {
	// scales[is] = is+1, so each group's scale is d·((is+1)&0xF); with codes of 3,
	// d = 1 and dmin = 0, y[i] = 3·((i/16+1)&0xF).
	var data []byte
	for i := 0; i < 16; i++ {
		data = append(data, byte(i+1))
	}
	for i := 0; i < 64; i++ {
		data = append(data, 0xFF)
	}
	data = append(data, f16b(0x3C00)...) // d = 1
	data = append(data, f16b(0x0000)...) // dmin = 0
	got := materializeOne(t, format.Dtype(10), []int64{256}, data)
	for i := 0; i < 256; i++ {
		want := float32(3 * ((i/16 + 1) & 0xF))
		if got[i] != want {
			t.Fatalf("q2_K y[%d] = %v, want %v", i, got[i], want)
		}
	}
}

func TestDequantQ3_KZeroScales(t *testing.T) {
	// scales all zero → sc = −32; hmask clear → codes = 3−4 = −1;
	// d = 0.25 → y = 0.25·(−32)·(−1) = 8 everywhere.
	var data []byte
	for i := 0; i < 32; i++ {
		data = append(data, 0) // hmask
	}
	for i := 0; i < 64; i++ {
		data = append(data, 0xFF) // qs
	}
	for i := 0; i < 12; i++ {
		data = append(data, 0) // scales
	}
	data = append(data, f16b(0x3400)...) // d = 0.25
	got := materializeOne(t, format.Dtype(11), []int64{256}, data)
	for i := range got {
		if got[i] != 8 {
			t.Fatalf("q3_K y[%d] = %v, want 8", i, got[i])
		}
	}
}

func TestDequantQ3_KSignBit(t *testing.T) {
	var data []byte
	data = append(data, 0x01) // hmask[0]: element 0's sign bit (half 0, j 0)
	for i := 1; i < 32; i++ {
		data = append(data, 0)
	}
	for i := 0; i < 64; i++ {
		data = append(data, 0xFF)
	}
	for i := 0; i < 12; i++ {
		data = append(data, 0)
	}
	data = append(data, f16b(0x3400)...)
	got := materializeOne(t, format.Dtype(11), []int64{256}, data)
	// element 0: bit set → code 3 → y = 0.25·(−32)·3 = −24
	// same-hmask-byte neighbors: bits clear → code −1 → y = 8
	if got[0] != -24 || got[1] != 8 {
		t.Fatalf("q3_K sign: %v %v", got[0], got[1])
	}
}

func TestDequantQ4_K(t *testing.T) {
	var data []byte
	data = append(data, f16b(0x3C00)...) // d = 1
	data = append(data, f16b(0x3C00)...) // dmin = 1
	scales := make([]byte, 12)
	scales[0] = 3    // sc0 = 3
	scales[4] = 1    // mn0 = 1
	scales[8] = 0x21 // sc4 low nib 1; mn4 high nib 2
	data = append(data, scales...)
	qs := make([]byte, 128)
	for i := 0; i < 128; i++ {
		qs[i] = 0x01 // low nib 1, high nib 0
	}
	data = append(data, qs...)
	got := materializeOne(t, format.Dtype(12), []int64{256}, data)
	// group 0: (dl,ml) = (3,1), nib 1 → 3·1 − 1 = 2 for y[0..31]
	for i := 0; i < 32; i++ {
		if got[i] != 2 {
			t.Fatalf("q4_K group0 y[%d] = %v, want 2", i, got[i])
		}
	}
	// group 4: sc = q[8]&0xF | q[0]>>6<<4 = 1; mn = q[8]>>4 | q[4]>>6<<4 = 2
	// → y[128..159] = 1·1 − 2 = −1
	for i := 128; i < 160; i++ {
		if got[i] != -1 {
			t.Fatalf("q4_K group4 y[%d] = %v, want −1", i, got[i])
		}
	}
}

func TestDequantQ5_K(t *testing.T) {
	var data []byte
	data = append(data, f16b(0x3C00)...) // d = 1
	data = append(data, f16b(0x0000)...) // dmin = 0
	qh := make([]byte, 32)
	qh[0] = 0x01 // word 0 (first sub-block): bit 0 set
	data = append(data, qh...)
	scales := make([]byte, 12)
	scales[0] = 3 // sc0 = 3
	data = append(data, scales...)
	qs := make([]byte, 128)
	for i := 0; i < 128; i++ {
		qs[i] = 0x11
	}
	data = append(data, qs...)
	got := materializeOne(t, format.Dtype(13), []int64{256}, data)
	// element 0: nib 1 ∥ bit0 → 17 → 17·3 = 51; neighbors: 1·3 = 3
	if got[0] != 51 || got[1] != 3 {
		t.Fatalf("q5_K: %v %v", got[0], got[1])
	}
	// group 1 (odd → high nibbles of run 0, sc = q[1]&63 = 0) → 0
	if got[32] != 0 {
		t.Fatalf("q5_K group1: %v", got[32])
	}
}

func TestDequantQ6_K(t *testing.T) {
	var data []byte
	ql := make([]byte, 128)
	for i := 0; i < 128; i++ {
		ql[i] = 0x11 // low nib 1, high nib 1
	}
	data = append(data, ql...)
	qh := make([]byte, 64)
	data = append(data, qh...) // top-2-bit fields zero: every code = 1 − 32
	for i := 0; i < 16; i++ {
		data = append(data, 1) // int8 scales all 1
	}
	data = append(data, f16b(0x3800)...) // d = 0.5
	got := materializeOne(t, format.Dtype(14), []int64{256}, data)
	for i := 0; i < 256; i++ {
		if got[i] != -15.5 {
			t.Fatalf("q6_K y[%d] = %v, want −15.5", i, got[i])
		}
	}
}

func TestDequantF16AndBF16(t *testing.T) {
	// F16 subnormal 0x0020 is 32·2^−24 = 2^−19. Inf and NaN propagate; BF16 is
	// the u16 shifted left by 16.
	data := append(append(append(f16b(0x0020), f16b(0x3800)...), f16b(0xFC00)...), f16b(0x7C00)...)
	got := materializeOne(t, format.Dtype(1), []int64{4}, data)
	if got[1] != 0.5 || !math.IsInf(float64(got[2]), -1) || !math.IsInf(float64(got[3]), 1) {
		t.Fatalf("f16 basic: %v", got)
	}
	if got[0] != float32(math.Pow(2, -19)) {
		t.Fatalf("f16 subnormal: %v, want 2^-19", got[0])
	}
	bf := append([]byte{}, f16b(0x3E00)...)
	bf = append(bf, f16b(0xBF80)...)
	gotBF := materializeOne(t, format.Dtype(30), []int64{2}, bf)
	if gotBF[0] != 0.125 || gotBF[1] != -1 {
		t.Fatalf("bf16: %v", gotBF)
	}
}
