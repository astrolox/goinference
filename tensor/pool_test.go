package tensor

import (
	"testing"
)

// lcg is a tiny deterministic byte source for synthetic block content.
type lcg struct{ s uint32 }

func (c *lcg) next() byte {
	c.s = c.s*1664525 + 1013904223
	return byte(c.s >> 24)
}

// acceptedDtypes lists every stored dtype the decoders accept.
func acceptedDtypes() []Dtype {
	return []Dtype{D_F32, D_F16, D_BF16, D_Q4_0, D_Q4_1, D_Q5_0, D_Q5_1,
		D_Q8_0, D_Q2_K, D_Q3_K, D_Q4_K, D_Q5_K, D_Q6_K}
}

// synthPlane builds a rows × cols matrix of deterministic bytes. The bytes of
// F16 and BF16 fields are kept finite, because the payload of a NaN can
// depend on register placement.
func synthPlane(rows, cols int, dt Dtype) []byte {
	be, bp, _ := geom(dt)
	if cols%be != 0 {
		panic("synthPlane: cols not a multiple of the block size")
	}
	per := (cols / be) * bp
	out := make([]byte, rows*per)
	for r := 0; r < rows; r++ {
		c := lcg{s: uint32(r)*2654435761 + 7}
		for i := 0; i < per; i++ {
			out[r*per+i] = c.next()
		}
	}
	if dt != D_F32 {
		fixtureFiniteF16(out)
	}
	return out
}

// fixtureFiniteF16 clamps the exponent field of little-endian f16/bf16
// elements below the Inf/NaN exponent: the high byte's low 5 bits hold
// f16's exp[4:0] (mask 0x03) and bf16's exp[2:0] (the same mask keeps the
// exponent ≤ 3 — finite for both, since bf16's exp lives in bits 14:7).
func fixtureFiniteF16(out []byte) {
	for i := 1; i < len(out); i += 2 {
		out[i] &= 0x03
	}
}

func newPool(t *testing.T, n int) *Pool {
	t.Helper()
	p, err := NewPool(n)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// TestPoolSplitsDeterministically: chunk boundaries depend only on the thread
// count and total. Chunks finish in any order, so each records into its own
// slot.
func TestPoolSplitsDeterministically(t *testing.T) {
	p := newPool(t, 4)
	const total = 10
	expect := func(start, end int) bool {
		// chunks are contiguous pieces of ceil(total/n)
		n := p.N()
		chunk := (total + n - 1) / n
		return end-start <= chunk && start%chunk == 0 && (end == total || end == start+chunk)
	}
	var seen [3][]int
	for run := 0; run < 3; run++ {
		ends := make([]int, total) // slot per index → chunk end if start (unique starts)
		p.Range(total, func(start, end int) {
			if !expect(start, end) {
				t.Errorf("run %d: unexpected chunk [%d,%d) — the partition must be the documented contiguous split", run, start, end)
			}
			ends[start] = end
		})
		starts := make([]int, 0, 8)
		for s := 0; s < total; s++ {
			if ends[s] != 0 { // only real chunk starts store an end (> 0)
				starts = append(starts, s)
			}
		}
		insertionSort(starts)
		seen[run] = starts
		// adjacent chunks must tile [0,total) without gaps/overlaps
		at := 0
		for _, s := range starts {
			if s != at {
				t.Fatalf("run %d: chunks do not tile (%d then %d)", run, at, s)
			}
			at = ends[s]
		}
		if at != total {
			t.Fatalf("run %d: chunks end at %d, want %d", run, at, total)
		}
	}
	for i := 1; i < len(seen); i++ {
		if !equalInts(seen[0], seen[i]) {
			t.Fatalf("partition is not deterministic: %v vs %v", seen[0], seen[i])
		}
	}
	// coverage: every index visited exactly once
	counts := make([]int, total)
	p.Range(total, func(start, end int) {
		for i := start; i < end; i++ {
			counts[i]++
		}
	})
	for i, c := range counts {
		if c != 1 {
			t.Fatalf("index %d visited %d times", i, c)
		}
	}
}

func insertionSort(s []int) {
	for i := 1; i < len(s); i++ {
		for j := i; j > 0 && s[j] < s[j-1]; j-- {
			s[j], s[j-1] = s[j-1], s[j]
		}
	}
}

func equalInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
