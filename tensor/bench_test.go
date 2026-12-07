package tensor

import (
	"fmt"
	"runtime"
	"testing"
)

// Benchmarks of the pool's overhead and of block decoding, over synthetic
// payloads: decode cost is the same arithmetic whatever the byte values.

// synthBytes fills n bytes deterministically (a mixed bit pattern — decoder
// branch coverage is byte-value independent, so only span matters).
func synthBytes(n int) []byte {
	b := make([]byte, n)
	x := uint64(0x9e3779b97f4a7c15)
	for i := range b {
		x ^= x << 13
		x ^= x >> 7
		x ^= x << 17
		b[i] = byte(x)
	}
	return b
}

// BenchmarkPoolLease measures the fixed cost of one Range call: one row per
// worker and an empty body, per thread count.
func BenchmarkPoolLease(b *testing.B) {
	for _, n := range leaseThreadCounts() {
		p, _ := NewPool(n)
		b.Run(fmt.Sprintf("th%d", n), func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				p.Range(n, func(start, end int) {
					if start == -1 { // no-op body (defeat the optimizer)
						b.Fatal("unreachable")
					}
				})
			}
		})
	}
}

// BenchmarkDecodeBlock measures the decoding of one block, per dtype.
func BenchmarkDecodeBlock(b *testing.B) {
	for _, dt := range []Dtype{D_Q4_K, D_Q8_0, D_Q6_K, D_Q4_0} {
		_, bp, _ := geom(dt)
		raw := synthBytes(bp)
		dst := make([]float32, 256)
		b.Run(dtypeNameB(dt), func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				decodeBlock(dst, dt, raw)
			}
		})
	}
}

// dtypeNameB names a dtype in benchmark labels.
func dtypeNameB(dt Dtype) string {
	switch dt {
	case D_Q4_K:
		return "4_k"
	case D_Q8_0:
		return "8_0"
	case D_Q6_K:
		return "6_k"
	case D_Q4_0:
		return "4_0"
	}
	return fmt.Sprintf("id%d", uint32(dt))
}

// leaseThreadCounts lists the thread counts probed: every count up to
// min(GOMAXPROCS, 8).
func leaseThreadCounts() []int {
	g := runtime.GOMAXPROCS(0)
	if g > 8 {
		g = 8
	}
	out := make([]int, 0, 4)
	for _, n := range []int{1, 2, 4, 8} {
		if n <= g {
			out = append(out, n)
		}
	}
	return out
}
