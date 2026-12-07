//go:build s4asm

package tensor

// s4Q4KRow4Asm is s4ArchQ4KRow4 written in assembly: the same IEEE
// operation sequence per row (integer block sum, the offset sum, the F64
// two-part term, the F32 running total in superblock order), so the same
// bits. The compiled archsimd form spends most of its loop on spills,
// address arithmetic and register moves.
//
// ns superblocks are read: each r pointer must have ns*144 bytes, aq ns*256,
// xb ns*16 and dx ns. It returns false, with out untouched, when a block
// scale is subnormal, Inf or NaN; the caller then recomputes the four rows
// with s4ArchQ4KRow4, which handles those.
//
//go:noescape
func s4Q4KRow4Asm(r0, r1, r2, r3 *byte, aq *int8, xb *int16, dx *float64, ns int, out *[4]float32) (ok bool)

// s4Q4KRow4 runs the assembly kernel over four weight rows, with the
// archsimd kernel for the scale patterns the assembly declines. It needs
// AVX2, which every caller has checked (the paths register only then).
func s4Q4KRow4(r0, r1, r2, r3 []byte, aq []int8, xb []int16, dx []float64) (y0, y1, y2, y3 float32) {
	ns := len(dx)
	if ns > 0 {
		_, _, _, _ = r0[ns*144-1], r1[ns*144-1], r2[ns*144-1], r3[ns*144-1]
		_, _ = aq[ns*256-1], xb[ns*16-1]
		var out [4]float32
		if s4Q4KRow4Asm(&r0[0], &r1[0], &r2[0], &r3[0], &aq[0], &xb[0], &dx[0], ns, &out) {
			return out[0], out[1], out[2], out[3]
		}
	}
	return s4ArchQ4KRow4(r0, r1, r2, r3, aq, xb, dx)
}

// s4Q5Row4Asm and s4Q8Row4Asm are the default-order, F32-output decode of
// four Q5_0 or Q8_0 rows against one c8 activation row, with the bits of
// s4ArchQ5Row and s4ArchC8Row: per block the exact i32 sum, then
// float32(sum)·(d·xs[b]) added to the row's F32 total in block order.
//
// nb blocks are read: each r pointer must have nb*22 (Q5_0) or nb*34 (Q8_0)
// bytes, aq nb*32, xs and as nb. They return false, with out untouched, when
// a block scale is subnormal, Inf or NaN.
//
//go:noescape
func s4Q5Row4Asm(r0, r1, r2, r3 *byte, aq *int8, xs *float32, as *int32, nb int, out *[4]float32) (ok bool)

//go:noescape
func s4Q8Row4Asm(r0, r1, r2, r3 *byte, aq *int8, xs *float32, nb int, out *[4]float32) (ok bool)

// s4Q5Row4 runs the assembly kernel over four weight rows, with the archsimd
// row kernel for the scale patterns the assembly declines.
func s4Q5Row4(r0, r1, r2, r3 []byte, aq []int8, xs []float32, as []int32) (y0, y1, y2, y3 float32) {
	nb := len(xs)
	if nb > 0 {
		_, _, _, _ = r0[nb*22-1], r1[nb*22-1], r2[nb*22-1], r3[nb*22-1]
		_, _ = aq[nb*32-1], as[nb-1]
		var out [4]float32
		if s4Q5Row4Asm(&r0[0], &r1[0], &r2[0], &r3[0], &aq[0], &xs[0], &as[0], nb, &out) {
			return out[0], out[1], out[2], out[3]
		}
	}
	return s4ArchQ5Row(r0, aq, xs, as, false), s4ArchQ5Row(r1, aq, xs, as, false),
		s4ArchQ5Row(r2, aq, xs, as, false), s4ArchQ5Row(r3, aq, xs, as, false)
}

// s4Q8Row4 is s4Q5Row4 for Q8_0.
func s4Q8Row4(r0, r1, r2, r3 []byte, aq []int8, xs []float32) (y0, y1, y2, y3 float32) {
	nb := len(xs)
	if nb > 0 {
		_, _, _, _ = r0[nb*34-1], r1[nb*34-1], r2[nb*34-1], r3[nb*34-1]
		_ = aq[nb*32-1]
		var out [4]float32
		if s4Q8Row4Asm(&r0[0], &r1[0], &r2[0], &r3[0], &aq[0], &xs[0], nb, &out) {
			return out[0], out[1], out[2], out[3]
		}
	}
	return s4ArchC8Row(r0, aq, xs, false), s4ArchC8Row(r1, aq, xs, false),
		s4ArchC8Row(r2, aq, xs, false), s4ArchC8Row(r3, aq, xs, false)
}

// s4Q6KRow4Asm is s4ArchQ6KRow4 in assembly, with the same contract as
// s4Q4KRow4Asm except that each r pointer must have ns*210 bytes.
//
//go:noescape
func s4Q6KRow4Asm(r0, r1, r2, r3 *byte, aq *int8, xb *int16, dx *float64, ns int, out *[4]float32) (ok bool)

// s4Q6KRow4 is s4Q4KRow4 for Q6_K.
func s4Q6KRow4(r0, r1, r2, r3 []byte, aq []int8, xb []int16, dx []float64) (y0, y1, y2, y3 float32) {
	ns := len(dx)
	if ns > 0 {
		_, _, _, _ = r0[ns*210-1], r1[ns*210-1], r2[ns*210-1], r3[ns*210-1]
		_, _ = aq[ns*256-1], xb[ns*16-1]
		var out [4]float32
		if s4Q6KRow4Asm(&r0[0], &r1[0], &r2[0], &r3[0], &aq[0], &xb[0], &dx[0], ns, &out) {
			return out[0], out[1], out[2], out[3]
		}
	}
	return s4ArchQ6KRow4(r0, r1, r2, r3, aq, xb, dx)
}
