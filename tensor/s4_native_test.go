package tensor

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"testing"
)

// Checks of reading stored formats: against their decoders, against
// hand-worked blocks, saturation, and the equivalences between float and
// codes reads.

// TestS4NativeAgainstDecodeTable runs the reference with wide types on every
// stored format and compares it with a direct calculation from the decoded
// weights and activations, within float rounding.
func TestS4NativeAgainstDecodeTable(t *testing.T) {
	r := rand.New(rand.NewPCG(21, 22))
	rows, cols := 2, 256
	vals := make([]float32, rows*cols)
	for i := range vals {
		vals[i] = float32(r.NormFloat64())
	}
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32(r.NormFloat64() * 4)
	}
	p, _ := NewPool(1)
	defer p.Close()
	for _, dt := range []Dtype{D_Q4_1, D_Q5_0, D_Q5_1, D_Q2_K, D_Q3_K, D_Q4_K, D_Q5_K, D_Q6_K} {
		src := s4NativePlane(t, dt, rows, cols)
		pol := s4P("native", "i32", "i64", "f64")
		pol.Load = "native"
		xt, _ := NewTensorFrom(x, 1, cols)
		y, _ := NewTensor(rows, 1)
		if err := GEMMS4(p, src, xt, y, pol); err != nil {
			t.Fatalf("dtype id %d: %v", uint32(dt), err)
		}
		// Matched activations are k8 for K-quants and c8 for the legacy formats.
		var xval []float64
		mem := s4KindOfDtype[dt]
		if s4MatchedAct(mem) == "k8" {
			data, err := S4Encode("k8", D_F32, f32Bytes(x), false)
			if err != nil {
				t.Fatal(err)
			}
			d := math.Float32frombits(binary.LittleEndian.Uint32(data))
			xval = make([]float64, cols)
			for i := range xval {
				xval[i] = float64(int8(data[4+i])) * float64(d)
			}
		} else {
			data, err := S4Encode("c8", D_F32, f32Bytes(x), false)
			if err != nil {
				t.Fatal(err)
			}
			xval = make([]float64, cols)
			for b := 0; b < cols/32; b++ {
				sc := float64(F16ToF32(binary.LittleEndian.Uint16(data[b*34:])))
				for i := 0; i < 32; i++ {
					xval[b*32+i] = float64(int8(data[b*34+2+i])) * sc
				}
			}
		}
		direct := make([]float64, rows)
		abs := make([]float64, rows)
		w32 := make([]float32, cols)
		q := src.(QuantView)
		for rr := 0; rr < rows; rr++ {
			if err := q.DecodeRow(rr, w32); err != nil {
				t.Fatal(err)
			}
			var s, a float64
			for i := 0; i < cols; i++ {
				term := float64(w32[i]) * xval[i]
				s += term
				a += math.Abs(term)
			}
			direct[rr], abs[rr] = s, a
		}
		for rr := 0; rr < rows; rr++ {
			ref, want := float64(y.Data[rr]), direct[rr]
			tol := 1e-4*abs[rr] + 1e-4
			if math.Abs(ref-want) > tol {
				t.Errorf("dtype id %d row %d: reference %g, direct %g (|Δ| %g > tol %g)", uint32(dt), rr, ref, want, math.Abs(ref-want), tol)
			}
		}
	}
}

// TestS4NativeHandWorked uses small blocks with known answers: Q5_0's extra
// bits, Q4_K's scale and minimum unpacking, Q6_K's sub-blocks across both
// halves, and a short k8 block.
func TestS4NativeHandWorked(t *testing.T) {
	// Q5_0: qh bits 0,1,16,17 set; every nibble 8. Elements 0,1,16,17
	// decode to (8+16)−16 = 8, the rest to −8; d = 0.5.
	row := make([]byte, 22)
	binary.LittleEndian.PutUint16(row[0:], s4F16Bits(0.5))
	binary.LittleEndian.PutUint32(row[2:], 0x00030003)
	for j := 0; j < 16; j++ {
		row[6+j] = 0x88 // low and high nibble 8
	}
	dec := make([]float32, 32)
	qv, err := NewQuantView(1, 32, D_Q5_0, row)
	if err != nil {
		t.Fatal(err)
	}
	if err := qv.DecodeRow(0, dec); err != nil {
		t.Fatal(err)
	}
	for j := 0; j < 32; j++ {
		want := float32(-4)
		if j == 0 || j == 1 || j == 16 || j == 17 {
			want = 4
		}
		if dec[j] != want {
			t.Errorf("q5_0 extra bits: element %d = %g, want %g", j, dec[j], want)
		}
	}

	// Q4_K scale bytes [1,1,1,1,0,0,0,0,1,1,1,1] give scale 1 and minimum 0 for
	// all eight sub-blocks. Setting byte 0's top bits raises sub-block 4's scale
	// to 17 and nothing else.
	mkQ4K := func(scale0 byte) (QuantView, []byte) {
		row := make([]byte, 144)
		binary.LittleEndian.PutUint16(row[0:], s4F16Bits(0.5))
		binary.LittleEndian.PutUint16(row[2:], s4F16Bits(0.125))
		scales := []byte{scale0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1}
		copy(row[4:16], scales)
		for i := 16; i < 144; i++ {
			row[i] = 0x11 // every nibble 1 (low and high)
		}
		qv, err := NewQuantView(1, 256, D_Q4_K, row)
		if err != nil {
			t.Fatal(err)
		}
		return qv, scales
	}
	qv, scales := mkQ4K(0x01)
	dec = make([]float32, 256)
	if err := qv.DecodeRow(0, dec); err != nil {
		t.Fatal(err)
	}
	for g := 0; g < 8; g++ {
		sc, mn := getScaleMinK4(g, scales)
		if sc != 1 || mn != 0 {
			t.Errorf("q4_k unpack: sub-block %d = (sc %d, mn %d), want (1, 0)", g, sc, mn)
		}
		if got := s4NativeSubScale("q4_k", qv.bytes, g); got != 1 {
			t.Errorf("q4_k sub-scale %d = %d, want 1", g, got)
		}
		if got := s4NativeSubMin("q4_k", qv.bytes, g); got != 0 {
			t.Errorf("q4_k sub-min %d = %d, want 0", g, got)
		}
		// value = d·sc·1 − dmin·mn = 0.5
		if dec[g*32] != 0.5 {
			t.Errorf("q4_k value: element %d = %g, want 0.5", g*32, dec[g*32])
		}
	}
	qv, scales = mkQ4K(0x41) // byte 0 = 0b01000001: sub-block 4's scale gains the high bits
	sc4, mn4 := getScaleMinK4(4, scales)
	if sc4 != 17 || mn4 != 0 {
		t.Errorf("q4_k unpack: sub-block 4 = (sc %d, mn %d), want (17, 0)", sc4, mn4)
	}
	if got := s4NativeSubScale("q4_k", qv.bytes, 4); got != 17 {
		t.Errorf("q4_k sub-scale 4 = %d, want 17", got)
	}
	if err := qv.DecodeRow(0, dec); err != nil {
		t.Fatal(err)
	}
	if dec[128] != 0.5*17 {
		t.Errorf("q4_k value: element 128 = %g, want %g", dec[128], 0.5*17)
	}

	// Q6_K sub-blocks of 16 each have a scale, and the low nibble and high bit
	// pair follow the quadrant within each 128-value half.
	row = make([]byte, 210)
	for i := 0; i < 128; i++ {
		row[i] = 0x11
	}
	for i := 0; i < 64; i++ {
		row[128+i] = 0x00
	}
	row[128] = 0x01
	for g := 0; g < 16; g++ {
		row[192+g] = byte(g + 1)
	}
	binary.LittleEndian.PutUint16(row[208:], s4F16Bits(0.5))
	qv, err = NewQuantView(1, 256, D_Q6_K, row)
	if err != nil {
		t.Fatal(err)
	}
	dec = make([]float32, 256)
	if err := qv.DecodeRow(0, dec); err != nil {
		t.Fatal(err)
	}
	for g := 0; g < 16; g++ {
		if got := s4NativeSubScale("q6_k", qv.bytes, g); got != int64(g+1) {
			t.Errorf("q6_k sub-scale %d = %d, want %d", g, got, g+1)
		}
	}
	// Element 0: ql low nibble 1, qh bit 0 set → code (1|16)−32 = −15;
	// value = 0.5·1·(−15).
	if dec[0] != 0.5*1*(-15) {
		t.Errorf("q6_k value: element 0 = %g, want %g", dec[0], 0.5*1*(-15))
	}
	// Element 128 (second half, first quadrant): ql byte 64's low
	// nibble, qh byte 160 clear → code −31; sub-block 8's scale is 9.
	if dec[128] != 0.5*9*(-31) {
		t.Errorf("q6_k value: element 128 = %g, want %g (second half, sub-block 8)", dec[128], 0.5*9*(-31))
	}
	// Element 32 (second quadrant, first half): ql byte 32's low
	// nibble, qh bit 2 clear → code −31; sub-block 2's scale is 3.
	if dec[32] != 0.5*3*(-31) {
		t.Errorf("q6_k value: element 32 = %g, want %g", dec[32], 0.5*3*(-31))
	}
	// Element 96 (fourth quadrant, first half): ql byte 32's high
	// nibble, qh bits 6..7 clear → code −31; sub-block 6's scale is 7.
	if dec[96] != 0.5*7*(-31) {
		t.Errorf("q6_k value: element 96 = %g, want %g", dec[96], 0.5*7*(-31))
	}

	// A short k8 block: 96 values encode to one zero-padded 292-byte block with
	// the 6 sums at their full-block offsets.
	vals := make([]float32, 96)
	for i := range vals {
		vals[i] = float32(i%13) - 6
	}
	data, err := S4Encode("k8", D_F32, f32Bytes(vals), false)
	if err != nil {
		t.Fatal(err)
	}
	if len(data) != 292 {
		t.Fatalf("k8 short block: %d bytes, want 292", len(data))
	}
	d := math.Float32frombits(binary.LittleEndian.Uint32(data))
	for i := 100; i < 260; i++ { // the unused code tail
		if data[i] != 0 {
			t.Fatalf("k8 short block: code tail byte %d = %#x, want 0", i, data[i])
		}
	}
	var wantSum int64
	for j := 0; j < 96; j++ {
		wantSum += int64(int8(data[4+j]))
	}
	var gotSum int64
	for j := 0; j < 6; j++ {
		gotSum += int64(int16(binary.LittleEndian.Uint16(data[260+2*j:])))
	}
	if gotSum != wantSum {
		t.Errorf("k8 short block: running sums %d, want %d", gotSum, wantSum)
	}
	for j := 12; j < 16; j++ { // the unused sums tail
		if s := binary.LittleEndian.Uint16(data[260+2*j:]); s != 0 {
			t.Errorf("k8 short block: sums tail %d = %d, want 0", j, s)
		}
	}
	qv, err = NewQuantView(1, 96, D_S4_K8, data)
	if err != nil {
		t.Fatal(err)
	}
	dec = make([]float32, 96)
	if err := qv.DecodeRow(0, dec); err != nil {
		t.Fatal(err)
	}
	for i := range vals {
		code := int8(data[4+i])
		if math.Abs(float64(dec[i]-d*float32(code))) > float64(d)/2+1e-6 {
			t.Errorf("k8 short block: value %d decodes %g, code %d · scale %g", i, dec[i], code, d)
		}
	}
}

// TestS4KQuantSaturation: a narrow accumulator saturates on a K-quant
// super-block. With every weight code and sub-scale 1 and every activation
// code 127, an i8 accumulator clamps the sub-block sums to 127 and an i16 one
// is exact.
func TestS4KQuantSaturation(t *testing.T) {
	row := make([]byte, 144)
	binary.LittleEndian.PutUint16(row[0:], s4F16Bits(0.5))
	binary.LittleEndian.PutUint16(row[2:], s4F16Bits(0.125))
	copy(row[4:16], []byte{1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1})
	for i := 16; i < 144; i++ {
		row[i] = 0x11 // every nibble 1: all eight sub-blocks contribute
	}
	src, err := NewQuantView(2, 256, D_Q4_K, append(append([]byte(nil), row...), row...))
	if err != nil {
		t.Fatal(err)
	}
	x := make([]float32, 256)
	for i := range x {
		x[i] = 127
	}
	p, _ := NewPool(1)
	defer p.Close()
	for _, tc := range []struct {
		acc  string
		want float32
	}{{"i8", 63.5}, {"i16", 16256}, {"i32", 16256}} {
		pol := s4P("native", "i32", tc.acc, "f32")
		pol.Load = "native"
		xt, _ := NewTensorFrom(x, 1, 256)
		y, _ := NewTensor(2, 1)
		if err := GEMMS4(p, src, xt, y, pol); err != nil {
			t.Fatalf("accumulator %s: %v", tc.acc, err)
		}
		for r := 0; r < 2; r++ {
			if y.Data[r] != tc.want {
				t.Errorf("accumulator %s: y[%d] = %g, want %g", tc.acc, r, y.Data[r], tc.want)
			}
		}
	}
}

// TestS4FamilyWireEquivalences: a float read encoded for an integer multiply
// is bit-identical to the codes read of the same values: f32-i8 ≡ c4-i8,
// f32-i16 ≡ c8-i16 and f32-i32 ≡ c16-i32.
func TestS4FamilyWireEquivalences(t *testing.T) {
	r := rand.New(rand.NewPCG(31, 32))
	rows, cols := 3, 96
	vals := make([]float32, rows*cols)
	for i := range vals {
		vals[i] = float32(r.NormFloat64())
	}
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32(r.NormFloat64() * 4)
	}
	p, _ := NewPool(1)
	defer p.Close()
	for _, tc := range []struct {
		code     string
		products string
	}{
		{"c4", "i8"}, {"c8", "i16"}, {"c16", "i32"},
	} {
		run := func(load, read string) []float32 {
			src := s4Plane(t, load, rows, cols, vals)
			pol := s4P(read, tc.products, "i32", "f32")
			pol.Load = load
			xt, _ := NewTensorFrom(x, 1, cols)
			y, _ := NewTensor(rows, 1)
			if err := GEMMS4(p, src, xt, y, pol); err != nil {
				t.Fatalf("%s: %v", pol.ShortName(), err)
			}
			return y.Data
		}
		yf, yc := run("f32", "f32"), run(tc.code, tc.code)
		for i := range yf {
			if math.Float32bits(yf[i]) != math.Float32bits(yc[i]) {
				t.Fatalf("f32-%s ≡ %s-%s: y[%d] = %g vs %g", tc.products, tc.code, tc.products, i, yf[i], yc[i])
			}
		}
	}
}
