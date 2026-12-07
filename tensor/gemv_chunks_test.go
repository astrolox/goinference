package tensor

import (
	"sync"
	"testing"
)

// TestPoolFinerChunks: chunks tile [0, total) exactly on whole units, a big
// section gets more than one chunk per thread but at most pChunksPerThread, a
// small one gets one, and the split is the same every run.
func TestPoolFinerChunks(t *testing.T) {
	for _, n := range []int{2, 3, 4, 8} {
		p := newPool(t, n)
		n = p.N() // the pool caps at the machine's physical cores
		for _, tc := range []struct{ total, align int }{
			{10, 1}, {n * 8, 1}, {n * pMinChunk * 2, 1}, {576, 1}, {960, 64}, {2048, 1}, {5632, 1}, {5632, 2}, {32000, 1}, {1000003, 1},
		} {
			var first [][2]int
			for run := 0; run < 3; run++ {
				var mu sync.Mutex
				var got [][2]int
				p.RangeAlign(tc.total, tc.align, func(start, end int) {
					mu.Lock()
					got = append(got, [2]int{start, end})
					mu.Unlock()
				})
				for i := range got { // order claimed is free; sort by start
					for j := i + 1; j < len(got); j++ {
						if got[j][0] < got[i][0] {
							got[i], got[j] = got[j], got[i]
						}
					}
				}
				at := 0
				for _, c := range got {
					if c[0] != at || c[1] <= c[0] || c[1] > tc.total {
						t.Fatalf("n=%d total=%d align=%d: chunk %v after %d does not tile", n, tc.total, tc.align, c, at)
					}
					unit := 8
					if tc.align > 1 {
						unit = tc.align
					}
					if c[1] != tc.total && (c[1]-c[0])%unit != 0 && len(got) > n {
						t.Fatalf("n=%d total=%d align=%d: chunk %v is not whole units of %d", n, tc.total, tc.align, c, unit)
					}
					at = c[1]
				}
				if at != tc.total {
					t.Fatalf("n=%d total=%d align=%d: chunks end at %d", n, tc.total, tc.align, at)
				}
				if len(got) > n*pChunksPerThread {
					t.Fatalf("n=%d total=%d: %d chunks, more than %d per thread", n, tc.total, len(got), pChunksPerThread)
				}
				if tc.total < n*pMinChunk && len(got) > n {
					t.Fatalf("n=%d total=%d: %d chunks for a small section", n, tc.total, len(got))
				}
				if n > 1 && tc.total >= n*pMinChunk*pChunksPerThread && tc.align == 1 && len(got) <= n {
					t.Fatalf("n=%d total=%d: a big section kept %d chunks", n, tc.total, len(got))
				}
				if run == 0 {
					first = got
				} else if len(got) != len(first) {
					t.Fatalf("n=%d total=%d: partition changed between runs", n, tc.total)
				} else {
					for i := range got {
						if got[i] != first[i] {
							t.Fatalf("n=%d total=%d: partition changed between runs", n, tc.total)
						}
					}
				}
			}
		}
	}
}
