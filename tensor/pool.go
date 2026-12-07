package tensor

import (
	"fmt"
	"sync"
	"sync/atomic"
)

// Pool is a fixed set of workers that outlive the calls they serve. Range
// publishes one job and joins before returning. Work is split only across
// independent outputs, so each output's sum runs on one worker in one order.
// Callers must not overlap output writes across chunks, and kernels must not
// call Range from inside Range.
//
// A job is described once and published with an atomic sequence number;
// workers and the caller claim chunks from it with an atomic counter. Both
// sides spin for a bounded time before parking. The job is read through an
// atomic pointer, so a worker's counters always match the job it read. Only
// one Range runs at a time, which allows one WaitGroup to be reused.
type Pool struct {
	n         int         // computing threads incl. the caller: the split's width
	workers   int         // persistent worker goroutines: n-1, the caller is one
	pinned    atomic.Bool // any pin succeeded (workers set it at start)
	requested int         // the caller's ask, before the physical-core cap

	scratch [][]byte // Scratch's per-tag buffers (see Scratch)

	mu     sync.Mutex
	idle   *sync.Cond // broadcasts a published job or a Close
	quit   bool       // mu-guarded
	asleep int        // mu-guarded count of workers in idle.Wait

	seq  atomic.Uint64 // each publish increments it; workers obey seq > seen
	head atomic.Pointer[poolJob]
	wg   sync.WaitGroup // one Add per chunk, one Done per completed chunk
}

// poolJob is one published parallel section, immutable after publication.
type poolJob struct {
	seq    uint64              // the Pool.seq it was published as
	total  int                 // the Range total
	chunk  int                 // elements per chunk
	chunks int                 // how many chunks there are
	fn     func(start, end int)
	claim  atomic.Uint32      // counter of claimed chunks
	done   atomic.Uint32      // counter of COMPLETED chunks
}

// How many times an idle worker re-reads the sequence number before parking:
// long enough to bridge the gaps between a token's sections, but bounded so
// that an oversubscribed machine does not collapse.
var pParkSpin = 2000000

// How many times the caller re-reads the completion counter before parking.
var pWaitSpin = 200000

// The target number of chunks per thread and the smallest chunk worth
// cutting, in rows.
const (
	pChunksPerThread = 8
	pMinChunk        = 16
)

// NewPool starts the workers. n counts computing threads including the
// caller, so NewPool(8) starts seven workers. n is capped at the number of
// physical cores.
func NewPool(n int) (*Pool, error) {
	if n < 1 {
		return nil, fmt.Errorf("pool needs at least 1 worker, got %d", n)
	}
	requested := n
	if len(pinList) > 0 && n > len(pinList) {
		n = len(pinList)
	}
	p := &Pool{n: n, workers: n - 1, requested: requested}
	p.idle = sync.NewCond(&p.mu)
	for i := 0; i < p.workers; i++ {
		go func() {
			if pinThread() {
				p.pinned.Store(true)
			}
			p.work()
		}()
	}
	if n > 1 {
		// The caller computes too, so pin it like the workers.
		if pinThread() {
			p.pinned.Store(true)
		}
	}
	return p, nil
}

// work is one worker: claim and run chunks, spin for a while, then park until
// the next job or Close.
func (p *Pool) work() {
	seen := uint64(0)
	idle := false
	for {
		if idle {
			p.mu.Lock()
			for p.seq.Load() == seen && !p.quit {
				p.asleep++
				p.idle.Wait()
				p.asleep--
			}
			quit := p.quit
			p.mu.Unlock()
			if quit {
				return
			}
			idle = false
		}
		// Claim from the newest job the worker has not exhausted.
		for {
			k := p.seq.Load()
			if k == seen {
				break
			}
			// head is stored before seq advances, so a reader that sees seq k sees job k.
			j := p.head.Load()
			if j == nil || j.seq != k {
				break // the descriptor is not there yet; spin, then park
			}
			c := int(j.claim.Add(1)) - 1
			if c < 0 || c >= j.chunks {
				seen = k // exhausted; wait for a newer job
				break
			}
			start := c * j.chunk
			end := start + j.chunk
			if end > j.total {
				end = j.total
			}
			j.fn(start, end)
			p.wg.Done()
			j.done.Add(1)
			continue // greedily take the next chunk of the same job
		}
		// Spin on the sequence number for a bounded time, then park.
		broke := false
		for i := 0; i < pParkSpin; i++ {
			if p.seq.Load() != seen {
				broke = true
				break
			}
		}
		if broke {
			continue
		}
		idle = true
	}
}


// Close stops the workers; without it their goroutines leak.
func (p *Pool) Close() {
	if p == nil {
		return
	}
	p.mu.Lock()
	p.quit = true
	p.idle.Broadcast()
	p.mu.Unlock()
}

// N is the number of computing threads, including the caller.
func (p *Pool) N() int {
	if p == nil {
		return 1
	}
	return p.n
}

// Pinned reports whether the pool's threads are pinned one per physical core.
func (p *Pool) Pinned() bool {
	return p != nil && p.pinned.Load()
}

// Threads is the number of computing threads after the core cap; Requested is
// what the caller asked for.
func (p *Pool) Threads() int {
	if p == nil {
		return 1
	}
	return p.n
}

func (p *Pool) Requested() int {
	if p == nil {
		return 1
	}
	return p.requested
}

// Scratch returns a reusable buffer of n bytes. tag selects the buffer, so a
// call may hold several. It is valid only for the call in progress and must
// not be written by workers.
func (p *Pool) Scratch(tag, n int) []byte {
	if tag >= len(p.scratch) {
		bufs := make([][]byte, tag+1)
		copy(bufs, p.scratch)
		p.scratch = bufs
	}
	b := p.scratch[tag]
	if len(b) < n {
		b = make([]byte, n)
		p.scratch[tag] = b
	}
	return b[:n]
}

// Range splits [0, total) into contiguous chunks and runs fn on each,
// returning when all are done. The split depends only on the thread count and
// total (see rangeSplit).
func (p *Pool) Range(total int, fn func(start, end int)) {
	p.rangeSplit(total, 1, fn)
}

// RangeAlign is Range with chunk boundaries at multiples of align, for work
// that must not split a block.
func (p *Pool) RangeAlign(total, align int, fn func(start, end int)) {
	if align <= 1 {
		p.rangeSplit(total, 1, fn)
		return
	}
	p.rangeSplit(total, align, fn)
}

// rangeSplit splits and runs with chunk sizes a multiple of align.
func (p *Pool) rangeSplit(total, align int, fn func(start, end int)) {
	n := p.N()
	if n <= 1 || total <= 1 {
		fn(0, total)
		return
	}
	if n > total {
		n = total
	}
	chunk := (total + n - 1) / n
	if align > 1 {
		chunk = ((chunk + align - 1) / align) * align
	}
	// A large enough section is cut into several chunks per thread, so that a
	// slow or descheduled thread holds only a small piece. Rows are independent,
	// so no result depends on the split.
	if fine := (total + n*pChunksPerThread - 1) / (n * pChunksPerThread); fine >= pMinChunk {
		unit := 8 // whole 4-row groups, and a multiple of 8 rows
		if align > 1 {
			unit = align
		}
		fine = ((fine + unit - 1) / unit) * unit
		if fine < chunk {
			chunk = fine
		}
	}
	chunks := (total + chunk - 1) / chunk
	j := &poolJob{seq: p.seq.Load() + 1, total: total, chunk: chunk, chunks: chunks, fn: fn}
	// Fill the job before it becomes visible, add to the WaitGroup first, and
	// store head before seq.
	p.wg.Add(chunks)
	p.head.Store(j)
	p.seq.Add(1)
	// wake parked workers
	p.mu.Lock()
	if p.asleep > 0 {
		p.idle.Broadcast()
	}
	p.mu.Unlock()
	// The caller claims chunks too, until none are left.
	for {
		c := int(j.claim.Add(1)) - 1
		if c < 0 || c >= chunks {
			break
		}
		start := c * chunk
		end := start + chunk
		if end > total {
			end = total
		}
		fn(start, end)
		j.done.Add(1)
		p.wg.Done()
	}
	// spin on the completion counter, then park
	for i := 0; i < pWaitSpin; i++ {
		if j.done.Load() == uint32(chunks) {
			return
		}
	}
	p.wg.Wait()
}
