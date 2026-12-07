package engine

import (
	"fmt"
	"math"
	"sync"

	"github.com/astrolox/goinference/model"
	"github.com/astrolox/goinference/tensor"
)

// Batched prefill: the same per-layer maths as Forward, with the projections
// run once per layer over all prompt rows. No logits are computed, because
// only the pending token's are ever used.
//
// The batched product's output is [features][batch] while the per-row
// kernels work on [batch][features], so each projection's output is
// transposed.
//
// The per-row steps run on the session's pool, one row per task. Each row
// reads and writes only its own planes and cache rows, so the values do not
// depend on which worker computes which row, and attention sees every row's
// keys and values because the sections between projections are barriers.

// batchScratch holds the batch planes (rows × width) for one prefill call.
type batchScratch struct {
	rows     int
	xB, t1B  []float32 // hidden per row
	t2B      []float32 // hidden per row
	qB, attB []float32 // heads·headDim per row
	kB, vB   []float32 // kvHeads·headDim per row
	mB, uB   []float32 // FFNSize per row
}

func newBatchScratch(rows int, hidden, qDim, kvDim, ffn int) *batchScratch {
	return &batchScratch{
		rows: rows,
		xB:   make([]float32, rows*hidden),
		t1B:  make([]float32, rows*hidden),
		t2B:  make([]float32, rows*hidden),
		qB:   make([]float32, rows*qDim),
		attB: make([]float32, rows*qDim),
		kB:   make([]float32, rows*kvDim),
		vB:   make([]float32, rows*kvDim),
		mB:   make([]float32, rows*ffn),
		uB:   make([]float32, rows*ffn),
	}
}

// rowsParallel runs fn(i) for every i in [0, total) on the session's
// pool, in contiguous chunks. fn must touch only row i's data. The
// error returned is the failing row's with the smallest index, so the
// report does not depend on scheduling.
func (s *Session) rowsParallel(total int, fn func(i int) error) error {
	var mu sync.Mutex
	errRow, firstErr := total, error(nil)
	s.pool.Range(total, func(start, end int) {
		for i := start; i < end; i++ {
			if err := fn(i); err != nil {
				mu.Lock()
				if i < errRow {
					errRow, firstErr = i, err
				}
				mu.Unlock()
				return
			}
		}
	})
	return firstErr
}

// rowsParallelPaired is rowsParallel for work whose cost grows with the
// row index (causal attention: row i attends to i+1 cache rows): the
// pool's contiguous split would hand the last chunk about twice the
// average work, so each task takes rows k and total−1−k together.
func (s *Session) rowsParallelPaired(total int, fn func(i int) error) error {
	var mu sync.Mutex
	errRow, firstErr := total, error(nil)
	s.pool.Range((total+1)/2, func(start, end int) {
		for k := start; k < end; k++ {
			pair := [2]int{k, total - 1 - k}
			n := 2
			if pair[1] == pair[0] { // the middle row of an odd total
				n = 1
			}
			for _, i := range pair[:n] {
				if err := fn(i); err != nil {
					mu.Lock()
					if i < errRow {
						errRow, firstErr = i, err
					}
					mu.Unlock()
					return
				}
			}
		}
	})
	return firstErr
}

// transposeInto copies src ([features][batch]) into dst ([batch][features]).
func transposeInto(dst, src []float32, batch, features int) {
	for f := 0; f < features; f++ {
		col := src[f*batch : (f+1)*batch]
		for i := 0; i < batch; i++ {
			dst[i*features+f] = col[i]
		}
	}
}

// forwardBatch processes ids through every layer with batched projections.
// It writes cache rows pos..pos+rows−1 and advances the position by rows.
// It computes no logits.
func (s *Session) forwardBatch(rows int, ids []int32) error {
	cfg := s.cfg
	w := s.w
	hidden := cfg.HiddenSize
	qDim := cfg.NumHeads * cfg.HeadDim
	kvDim := cfg.NumKVHeads * cfg.HeadDim
	kvRow := kvDim
	if len(ids) != rows {
		return fmt.Errorf("engine: forwardBatch has %d ids, want rows=%d", len(ids), rows)
	}
	if s.pos+rows > cfg.ContextLen {
		return fmt.Errorf("engine: prefill reaches position %d beyond ContextLen %d (ErrContextExhausted)", s.pos+rows, cfg.ContextLen)
	}
	eps := float32(cfg.NormEps)
	scale := float32(1) / float32(math.Sqrt(float64(cfg.HeadDim)))
	pairing := pairingFor(w)

	bs := newBatchScratch(rows, hidden, qDim, kvDim, cfg.FFNSize)
	W := rows

	// 1. embeddings, one per row
	for i := 0; i < W; i++ {
		if err := w.Row("TokEmb", int(ids[i]), bs.xB[i*hidden:(i+1)*hidden]); err != nil {
			return fmt.Errorf("engine: embed id %d: %w", ids[i], err)
		}
	}

	// Product output buffers ([features][batch]) and their row-major tensors.
	outQ := make([]float32, qDim*W)
	outK := make([]float32, kvDim*W)
	outV := make([]float32, kvDim*W)
	outH := make([]float32, hidden*W)  // attn_output and ffn_down outputs
	outG := make([]float32, cfg.FFNSize*W)
	outU := make([]float32, cfg.FFNSize*W)
	qOut, err := tensor.NewTensorFrom(outQ, qDim, W)
	if err != nil {
		return fmt.Errorf("engine: batch qOut: %w", err)
	}
	kOut, err := tensor.NewTensorFrom(outK, kvDim, W)
	if err != nil {
		return fmt.Errorf("engine: batch kOut: %w", err)
	}
	vOut, err := tensor.NewTensorFrom(outV, kvDim, W)
	if err != nil {
		return fmt.Errorf("engine: batch vOut: %w", err)
	}
	hOut, err := tensor.NewTensorFrom(outH, hidden, W)
	if err != nil {
		return fmt.Errorf("engine: batch hOut: %w", err)
	}
	uOut, err := tensor.NewTensorFrom(outU, cfg.FFNSize, W)
	if err != nil {
		return fmt.Errorf("engine: batch uOut: %w", err)
	}
	gOut, err := tensor.NewTensorFrom(outG, cfg.FFNSize, W)
	if err != nil {
		return fmt.Errorf("engine: batch gOut: %w", err)
	}
	t1, err := tensor.NewTensorFrom(bs.t1B, rows, hidden)
	if err != nil {
		return fmt.Errorf("engine: batch t1: %w", err)
	}
	att, err := tensor.NewTensorFrom(bs.attB, rows, qDim)
	if err != nil {
		return fmt.Errorf("engine: batch att: %w", err)
	}
	mm, err := tensor.NewTensorFrom(bs.mB, rows, cfg.FFNSize)
	if err != nil {
		return fmt.Errorf("engine: batch m: %w", err)
	}

	// per-row attention score buffers (heads × cache rows), shared by the
	// pool's workers; s.scores is the one-token path's single buffer
	scorePool := sync.Pool{New: func() any {
		b := make([]float32, len(s.scores))
		return &b
	}}

	// addBranch closes a block branch whose projection is in outH: norm it
	// per row when the layer has a post-norm, then x += y.
	addBranch := func(l int, post []float32) error {
		transposeInto(bs.t2B, outH, W, hidden)
		if post != nil {
			if err := s.rowsParallel(W, func(i int) error {
				r := bs.t2B[i*hidden : (i+1)*hidden]
				return tensor.RMSNorm(r, r, post, eps)
			}); err != nil {
				return fmt.Errorf("engine: layer %d post norm: %w", l, err)
			}
		}
		addIntoRowwise(bs.xB, bs.t2B)
		return nil
	}

	var gateRows []float32
	var gOutHeads *tensor.Tensor
	if cfg.HeadGate {
		gateRows = make([]float32, cfg.NumHeads*W)
		if gOutHeads, err = tensor.NewTensor(cfg.NumHeads, W); err != nil {
			return fmt.Errorf("engine: batch gate: %w", err)
		}
	}

	// attendBatch is attend for the batch's rows, on the normed t1.
	attendBatch := func(l int) error {
		ls := s.sources[l]
		theta, factors := s.ropeFor(l)
		// WQ/WK/WV, batched.
		clear(outQ)
		if err := s.dotBatch(ls.q, t1, qOut); err != nil {
			return fmt.Errorf("engine: layer %d attn q batch: %w", l, err)
		}
		transposeInto(bs.qB, outQ, W, qDim)
		clear(outK)
		if err := s.dotBatch(ls.k, t1, kOut); err != nil {
			return fmt.Errorf("engine: layer %d attn k batch: %w", l, err)
		}
		transposeInto(bs.kB, outK, W, kvDim)
		clear(outV)
		if err := s.dotBatch(ls.v, t1, vOut); err != nil {
			return fmt.Errorf("engine: layer %d attn v batch: %w", l, err)
		}
		transposeInto(bs.vB, outV, W, kvDim)
		// QK-norm, RoPE and the cache writes, per row.
		if err := s.rowsParallel(W, func(i int) error {
			pos := s.pos + i
			q, k := bs.qB[i*qDim:(i+1)*qDim], bs.kB[i*kvDim:(i+1)*kvDim]
			if s.qNorms != nil {
				if err := normHeads(q, s.qNorms[l], eps); err != nil {
					return fmt.Errorf("engine: layer %d row %d q norm: %w", l, i, err)
				}
				if err := normHeads(k, s.kNorms[l], eps); err != nil {
					return fmt.Errorf("engine: layer %d row %d k norm: %w", l, i, err)
				}
			}
			if err := tensor.RoPEScaled(q, cfg.HeadDim, pos, theta, pairing, cfg.PartialRotaryFactor, factors); err != nil {
				return fmt.Errorf("engine: layer %d row %d rope q: %w", l, i, err)
			}
			if err := tensor.RoPEScaled(k, cfg.HeadDim, pos, theta, pairing, cfg.PartialRotaryFactor, factors); err != nil {
				return fmt.Errorf("engine: layer %d row %d rope k: %w", l, i, err)
			}
			kvOff := s.kvBase[l] + pos*kvRow
			copy(s.kc[kvOff:kvOff+kvDim], k)
			copy(s.vc[kvOff:kvOff+kvDim], bs.vB[i*kvDim:(i+1)*kvDim])
			return nil
		}); err != nil {
			return err
		}
		if ls.headGate != nil {
			clear(gOutHeads.Data)
			if err := s.dotBatch(ls.headGate, t1, gOutHeads); err != nil {
				return fmt.Errorf("engine: layer %d head gate batch: %w", l, err)
			}
			transposeInto(gateRows, gOutHeads.Data, W, cfg.NumHeads)
		}
		// Attention per row over the cache rows the layer sees, up to the row's own
		// position.
		if err := s.rowsParallelPaired(W, func(i int) error {
			pos := s.pos + i
			first := s.windowStart(l, pos)
			rows1 := pos + 1 - first
			layerK := s.kc[s.kvBase[l]+first*kvRow : s.kvBase[l]+(pos+1)*kvRow]
			layerV := s.vc[s.kvBase[l]+first*kvRow : s.kvBase[l]+(pos+1)*kvRow]
			scp := scorePool.Get().(*[]float32)
			defer scorePool.Put(scp)
			sc := (*scp)[:cfg.NumHeads*rows1]
			if err := tensor.AttentionScores(bs.qB[i*qDim:(i+1)*qDim], layerK, cfg.NumKVHeads, cfg.HeadDim, scale, sc); err != nil {
				return fmt.Errorf("engine: layer %d row %d scores: %w", l, i, err)
			}
			for h := 0; h < cfg.NumHeads; h++ {
				if err := tensor.Softmax(sc[h*rows1:(h+1)*rows1], sc[h*rows1:(h+1)*rows1]); err != nil {
					return fmt.Errorf("engine: layer %d row %d softmax h%d: %w", l, i, h, err)
				}
			}
			if err := tensor.AttentionWeightedV(layerV, cfg.NumKVHeads, cfg.HeadDim, sc, bs.attB[i*qDim:(i+1)*qDim]); err != nil {
				return fmt.Errorf("engine: layer %d row %d weighted v: %w", l, i, err)
			}
			if ls.headGate != nil {
				gateHeads(bs.attB[i*qDim:(i+1)*qDim], gateRows[i*cfg.NumHeads:(i+1)*cfg.NumHeads], cfg.HeadDim)
			}
			return nil
		}); err != nil {
			return err
		}
		// WO batched, then the residual add per row.
		clear(outH)
		if err := s.dotBatch(ls.o, att, hOut); err != nil {
			return fmt.Errorf("engine: layer %d attn output batch: %w", l, err)
		}
		return addBranch(l, s.postAttn(l))
	}

	// convolveBatch is convolve for the batch's rows: the projections
	// batched, the convolution over the rows in sequence order.
	var zRows, yRows []float32
	var zOut, yIn *tensor.Tensor
	if hasConv(cfg) {
		outZ := make([]float32, 3*hidden*W)
		zRows, yRows = make([]float32, 3*hidden*W), make([]float32, hidden*W)
		if zOut, err = tensor.NewTensorFrom(outZ, 3*hidden, W); err != nil {
			return fmt.Errorf("engine: batch zOut: %w", err)
		}
		if yIn, err = tensor.NewTensorFrom(yRows, W, hidden); err != nil {
			return fmt.Errorf("engine: batch yIn: %w", err)
		}
	}
	convolveBatch := func(l int) error {
		c := s.conv[l]
		clear(zOut.Data)
		if err := s.dotBatch(c.in, t1, zOut); err != nil {
			return fmt.Errorf("engine: layer %d conv input batch: %w", l, err)
		}
		transposeInto(zRows, zOut.Data, W, 3*hidden)
		for i := 0; i < W; i++ {
			if err := c.convStep(zRows[i*3*hidden:(i+1)*3*hidden], s.bx, yRows[i*hidden:(i+1)*hidden], cfg.ConvLCache); err != nil {
				return fmt.Errorf("engine: layer %d row %d convolution: %w", l, i, err)
			}
		}
		clear(outH)
		if err := s.dotBatch(c.out, yIn, hOut); err != nil {
			return fmt.Errorf("engine: layer %d conv output batch: %w", l, err)
		}
		return addBranch(l, s.postAttn(l))
	}

	for l := 0; l < cfg.NumLayers; l++ {
		ls := s.sources[l]

		// Pre-attention norm per row.
		if err := s.rowsParallel(W, func(i int) error {
			if err := tensor.RMSNorm(bs.t1B[i*hidden:(i+1)*hidden], bs.xB[i*hidden:(i+1)*hidden], s.attnNorms[l], eps); err != nil {
				return fmt.Errorf("engine: layer %d row %d attn norm: %w", l, i, err)
			}
			return nil
		}); err != nil {
			return err
		}
		if cfg.LayerTypes[l] == model.CausalConv {
			if err := convolveBatch(l); err != nil {
				return err
			}
		} else if err := attendBatch(l); err != nil {
			return err
		}

		// Feed-forward: norm and gated activation per row, projections batched.
		if err := s.rowsParallel(W, func(i int) error {
			if err := tensor.RMSNorm(bs.t1B[i*hidden:(i+1)*hidden], bs.xB[i*hidden:(i+1)*hidden], s.ffnNorms[l], eps); err != nil {
				return fmt.Errorf("engine: layer %d row %d ffn norm: %w", l, i, err)
			}
			return nil
		}); err != nil {
			return err
		}
		clear(outG)
		if err := s.dotBatch(ls.gate, t1, gOut); err != nil {
			return fmt.Errorf("engine: layer %d gate batch: %w", l, err)
		}
		transposeInto(bs.mB, outG, W, cfg.FFNSize)
		clear(outU)
		if err := s.dotBatch(ls.up, t1, uOut); err != nil {
			return fmt.Errorf("engine: layer %d up batch: %w", l, err)
		}
		transposeInto(bs.uB, outU, W, cfg.FFNSize)
		if err := s.rowsParallel(W, func(i int) error {
			mr := bs.mB[i*cfg.FFNSize : (i+1)*cfg.FFNSize]
			ur := bs.uB[i*cfg.FFNSize : (i+1)*cfg.FFNSize]
			if cfg.Activation == model.GeLUGated {
				if err := tensor.GeLU(mr, mr); err != nil {
					return fmt.Errorf("engine: layer %d row %d gelu: %w", l, i, err)
				}
			} else {
				if err := tensor.SiLU(mr, mr); err != nil {
					return fmt.Errorf("engine: layer %d row %d silu: %w", l, i, err)
				}
			}
			if err := tensor.Mul(mr, mr, ur); err != nil {
				return fmt.Errorf("engine: layer %d row %d gating: %w", l, i, err)
			}
			return nil
		}); err != nil {
			return err
		}
		clear(outH)
		if err := s.dotBatch(ls.down, mm, hOut); err != nil {
			return fmt.Errorf("engine: layer %d down batch: %w", l, err)
		}
		if err := addBranch(l, s.postFFN(l)); err != nil {
			return err
		}
	}

	s.pos += W
	return nil
}

// addIntoRowwise computes x[i] += y[i] over whole batch planes.
func addIntoRowwise(x, y []float32) {
	for i, val := range y {
		x[i] += val
	}
}
