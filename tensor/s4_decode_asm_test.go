//go:build amd64 && s4asm

package tensor

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"testing"
)

// TestS4Q4KRow4AsmMatchesArchsimd compares the assembly four-row Q4_K kernel
// with the archsimd one bit for bit, on random codes, scale bytes and
// activations, over every class of F16 block scale. Signed zeros must be
// decoded by the assembly; subnormal, Inf and NaN scales must be declined.
func TestS4Q4KRow4AsmMatchesArchsimd(t *testing.T) {
	if len(s4Paths) == 0 {
		t.Skip("no optimised paths on this CPU")
	}
	r := rand.New(rand.NewPCG(85, 4))
	normal := func() uint16 { return uint16(r.IntN(2))<<15 | uint16(1+r.IntN(30))<<10 | uint16(r.IntN(1024)) }
	special := []uint16{0x0000, 0x8000, 0x0001, 0x83ff, 0x0200, 0x7c00, 0xfc00, 0x7e00, 0x7c01, 0xffff, 0x0400, 0x8400, 0x7bff, 0xfbff}
	declines := func(h uint16) bool {
		a := h & 0x7fff
		return a > 0x7bff || (a > 0 && a < 0x400)
	}
	accepted, declined := 0, 0
	for trial := 0; trial < 20000; trial++ {
		ns := 1 + r.IntN(9)
		var rows [4][]byte
		wantDecline := false
		for i := range rows {
			// off-by-one start: the kernel must not need alignment
			rows[i] = make([]byte, ns*144+1)[1:]
			for j := range rows[i] {
				rows[i][j] = byte(r.Uint32())
			}
			for s := 0; s < ns; s++ {
				for o := 0; o < 4; o += 2 {
					h := normal()
					if trial%2 == 1 && r.IntN(12) == 0 {
						h = special[r.IntN(len(special))]
					}
					binary.LittleEndian.PutUint16(rows[i][s*144+o:], h)
					wantDecline = wantDecline || declines(h)
				}
			}
		}
		aq := make([]int8, ns*256)
		xb := make([]int16, ns*16)
		for i := range aq {
			aq[i] = int8(r.IntN(255) - 127)
			if trial%7 == 0 {
				aq[i] = 127 // the largest pair sums
			}
			xb[i/16] += int16(aq[i])
		}
		dx := make([]float64, ns)
		for i := range dx {
			dx[i] = float64(float32(r.NormFloat64() * 1e-2))
		}
		var want, got [4]float32
		want[0], want[1], want[2], want[3] = s4ArchQ4KRow4(rows[0], rows[1], rows[2], rows[3], aq, xb, dx)
		var out [4]float32
		ok := s4Q4KRow4Asm(&rows[0][0], &rows[1][0], &rows[2][0], &rows[3][0], &aq[0], &xb[0], &dx[0], ns, &out)
		if ok == wantDecline {
			t.Fatalf("trial %d: assembly ok=%v, a declined scale present=%v", trial, ok, wantDecline)
		}
		if ok {
			accepted++
		} else {
			declined++
		}
		got[0], got[1], got[2], got[3] = s4Q4KRow4(rows[0], rows[1], rows[2], rows[3], aq, xb, dx)
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("trial %d (ns=%d, ok=%v) row %d: %g (%#x), archsimd %g (%#x)", trial, ns, ok, i,
					got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
			}
		}
	}
	if accepted < 1000 || declined < 1000 {
		t.Fatalf("coverage: %d accepted, %d declined", accepted, declined)
	}
}

// TestS4Q5Q8Row4AsmMatchesArchsimd is the same comparison for the Q5_0 and
// Q8_0 assembly kernels against the archsimd row kernels, with Q8_0 codes
// over the whole int8 range (−128 included).
func TestS4Q5Q8Row4AsmMatchesArchsimd(t *testing.T) {
	if len(s4Paths) == 0 {
		t.Skip("no optimised paths on this CPU")
	}
	r := rand.New(rand.NewPCG(85, 5))
	normal := func() uint16 { return uint16(r.IntN(2))<<15 | uint16(1+r.IntN(30))<<10 | uint16(r.IntN(1024)) }
	special := []uint16{0x0000, 0x8000, 0x0001, 0x83ff, 0x0200, 0x7c00, 0xfc00, 0x7e00, 0x7c01, 0xffff, 0x0400, 0x8400, 0x7bff, 0xfbff}
	for _, q5 := range []bool{true, false} {
		size, name := 34, "Q8_0"
		if q5 {
			size, name = 22, "Q5_0"
		}
		accepted, declined := 0, 0
		for trial := 0; trial < 20000; trial++ {
			nb := 1 + r.IntN(40)
			var rows [4][]byte
			wantDecline := false
			for i := range rows {
				rows[i] = make([]byte, nb*size+1)[1:]
				for j := range rows[i] {
					rows[i][j] = byte(r.Uint32())
					if !q5 && trial%11 == 0 {
						rows[i][j] = 0x80 // every code −128
					}
				}
				for b := 0; b < nb; b++ {
					h := normal()
					if trial%2 == 1 && r.IntN(60) == 0 {
						h = special[r.IntN(len(special))]
					}
					binary.LittleEndian.PutUint16(rows[i][b*size:], h)
					a := h & 0x7fff
					wantDecline = wantDecline || a > 0x7bff || (a > 0 && a < 0x400)
				}
			}
			aq := make([]int8, nb*32)
			as := make([]int32, nb)
			for i := range aq {
				aq[i] = int8(r.IntN(255) - 127)
				if trial%7 == 0 {
					aq[i] = 127
				} else if trial%11 == 0 {
					aq[i] = -127
				}
				as[i/32] += int32(aq[i])
			}
			xs := make([]float32, nb)
			for i := range xs {
				xs[i] = float32(r.NormFloat64() * 1e-2)
			}
			var want, got, out [4]float32
			var ok bool
			if q5 {
				for i := range want {
					want[i] = s4ArchQ5Row(rows[i], aq, xs, as, false)
				}
				ok = s4Q5Row4Asm(&rows[0][0], &rows[1][0], &rows[2][0], &rows[3][0], &aq[0], &xs[0], &as[0], nb, &out)
				got[0], got[1], got[2], got[3] = s4Q5Row4(rows[0], rows[1], rows[2], rows[3], aq, xs, as)
			} else {
				for i := range want {
					want[i] = s4ArchC8Row(rows[i], aq, xs, false)
				}
				ok = s4Q8Row4Asm(&rows[0][0], &rows[1][0], &rows[2][0], &rows[3][0], &aq[0], &xs[0], nb, &out)
				got[0], got[1], got[2], got[3] = s4Q8Row4(rows[0], rows[1], rows[2], rows[3], aq, xs)
			}
			if ok == wantDecline {
				t.Fatalf("%s trial %d: assembly ok=%v, a declined scale present=%v", name, trial, ok, wantDecline)
			}
			if ok {
				accepted++
			} else {
				declined++
			}
			for i := range want {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("%s trial %d (nb=%d, ok=%v) row %d: %g (%#x), archsimd %g (%#x)", name, trial, nb, ok, i,
						got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
				}
			}
		}
		if accepted < 1000 || declined < 1000 {
			t.Fatalf("%s coverage: %d accepted, %d declined", name, accepted, declined)
		}
	}
}

// TestS4Q6KRow4AsmMatchesArchsimd is the same comparison for Q6_K, with
// random scales over the whole int8 range.
func TestS4Q6KRow4AsmMatchesArchsimd(t *testing.T) {
	if len(s4Paths) == 0 {
		t.Skip("no optimised paths on this CPU")
	}
	r := rand.New(rand.NewPCG(85, 6))
	normal := func() uint16 { return uint16(r.IntN(2))<<15 | uint16(1+r.IntN(30))<<10 | uint16(r.IntN(1024)) }
	special := []uint16{0x0000, 0x8000, 0x0001, 0x83ff, 0x0200, 0x7c00, 0xfc00, 0x7e00, 0x7c01, 0xffff, 0x0400, 0x8400, 0x7bff, 0xfbff}
	accepted, declined := 0, 0
	for trial := 0; trial < 20000; trial++ {
		ns := 1 + r.IntN(9)
		var rows [4][]byte
		wantDecline := false
		for i := range rows {
			rows[i] = make([]byte, ns*210+1)[1:]
			for j := range rows[i] {
				rows[i][j] = byte(r.Uint32())
				if trial%13 == 0 {
					rows[i][j] = 0x80 // scales of −128
				} else if trial%13 == 1 {
					rows[i][j] = 0xff // codes of 63
				}
			}
			for s := 0; s < ns; s++ {
				h := normal()
				if trial%2 == 1 && r.IntN(12) == 0 {
					h = special[r.IntN(len(special))]
				}
				binary.LittleEndian.PutUint16(rows[i][s*210+208:], h)
				a := h & 0x7fff
				wantDecline = wantDecline || a > 0x7bff || (a > 0 && a < 0x400)
			}
		}
		aq := make([]int8, ns*256)
		xb := make([]int16, ns*16)
		for i := range aq {
			aq[i] = int8(r.IntN(255) - 127)
			if trial%7 == 0 {
				aq[i] = 127
			}
			xb[i/16] += int16(aq[i])
		}
		dx := make([]float64, ns)
		for i := range dx {
			dx[i] = float64(float32(r.NormFloat64() * 1e-2))
		}
		var want, got, out [4]float32
		want[0], want[1], want[2], want[3] = s4ArchQ6KRow4(rows[0], rows[1], rows[2], rows[3], aq, xb, dx)
		ok := s4Q6KRow4Asm(&rows[0][0], &rows[1][0], &rows[2][0], &rows[3][0], &aq[0], &xb[0], &dx[0], ns, &out)
		if ok == wantDecline {
			t.Fatalf("trial %d: assembly ok=%v, a declined scale present=%v", trial, ok, wantDecline)
		}
		if ok {
			accepted++
		} else {
			declined++
		}
		got[0], got[1], got[2], got[3] = s4Q6KRow4(rows[0], rows[1], rows[2], rows[3], aq, xb, dx)
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("trial %d (ns=%d, ok=%v) row %d: %g (%#x), archsimd %g (%#x)", trial, ns, ok, i,
					got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
			}
		}
	}
	if accepted < 1000 || declined < 1000 {
		t.Fatalf("coverage: %d accepted, %d declined", accepted, declined)
	}
}
