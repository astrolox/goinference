//go:build !s4asm

package tensor

// The four-row decode kernels without hand-written assembly, which is the
// default. Build with -tags s4asm for the assembly forms
// (s4_decode_amd64.go and .s). Both give the same bits.

func s4Q4KRow4(r0, r1, r2, r3 []byte, aq []int8, xb []int16, dx []float64) (y0, y1, y2, y3 float32) {
	return s4ArchQ4KRow4(r0, r1, r2, r3, aq, xb, dx)
}

func s4Q6KRow4(r0, r1, r2, r3 []byte, aq []int8, xb []int16, dx []float64) (y0, y1, y2, y3 float32) {
	return s4ArchQ6KRow4(r0, r1, r2, r3, aq, xb, dx)
}

// Q5_0 and Q8_0 have no four-row archsimd kernel: one row at a time.

func s4Q5Row4(r0, r1, r2, r3 []byte, aq []int8, xs []float32, as []int32) (y0, y1, y2, y3 float32) {
	return s4ArchQ5Row(r0, aq, xs, as, false), s4ArchQ5Row(r1, aq, xs, as, false),
		s4ArchQ5Row(r2, aq, xs, as, false), s4ArchQ5Row(r3, aq, xs, as, false)
}

func s4Q8Row4(r0, r1, r2, r3 []byte, aq []int8, xs []float32) (y0, y1, y2, y3 float32) {
	return s4ArchC8Row(r0, aq, xs, false), s4ArchC8Row(r1, aq, xs, false),
		s4ArchC8Row(r2, aq, xs, false), s4ArchC8Row(r3, aq, xs, false)
}
