package engine

import (
	"cmp"
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/astrolox/goinference/model"
	"github.com/astrolox/goinference/sample"
	"github.com/astrolox/goinference/tensor"
)

// Session is one inference sequence: the weights, a worker pool and the
// sequence state. It is not safe for concurrent use; one *Weights may back
// many sessions. Construct it with NewSession.

// Options configure a session; zero values are defaults.
type Options struct {
	// Threads is the kernel worker count; zero means GOMAXPROCS.
	Threads int
	// Policy sets the arithmetic and placement of the matrix products; unset
	// settings take tensor.S4DefaultPolicy's values.
	Policy tensor.S4Policy
	// Sampler chooses each token in Decode; nil means greedy.
	Sampler *sample.Chain
}

// layerSources are one block's weight matrices. q, k, v and o are nil on a
// convolution layer.
type layerSources struct {
	q, k, v, o     tensor.WeightSource
	headGate       tensor.WeightSource // [heads × D] when Config.HeadGate
	gate, up, down tensor.WeightSource
}

// Session holds the decoded norms, the per-layer planes, the KV state, and
// stable scratch buffers.
type Session struct {
	cfg    *model.Config
	w      *model.Weights
	pool   *tensor.Pool
	policy tensor.S4Policy
	pos    int
	logit  tensor.WeightSource // the output projection, or the token embedding when tied
	chain  *sample.Chain       // chooses each token

	// At most one token is consumed but not yet processed.
	pending    int32
	pendingSet bool
	lastLogits []float32
	// eog holds the end-of-generation ids from the checkpoint metadata.
	eog     map[int32]bool
	eogStop bool

	attnNorms [][]float32
	ffnNorms  [][]float32
	outNorm   []float32
	sources   []layerSources

	// KV state of the attention layers: row j of layer l occupies
	// kvHeads·headDim floats at kvBase[l] + j·kvHeads·headDim.
	kc, vc []float32
	kvBase []int

	qNorms, kNorms              [][]float32  // QK-norm gains per layer (nil without)
	postAttnNorms, postFFNNorms [][]float32  // norms on branch outputs (nil without)
	conv                        []*convLayer // per layer; nil on attention layers

	ropeFactors []float32      // full-attention layers' frequency factors (nil = 1)
	hg          *tensor.Tensor // one gate value per head

	// convolution scratch: in_proj's output, B⊙X and out_proj's input
	z, cy *tensor.Tensor
	bx    []float32

	// Scratch buffers, allocated once. Products accumulate (y += A·x), so every
	// output is cleared before use.
	x, t1, t2, q, k, v, att, m, u, logits *tensor.Tensor
	scores                                []float32
}

// NewSession prepares a session. It refuses layer types the forward pass
// does not run.
func NewSession(w *model.Weights, opts Options) (*Session, error) {
	cfg := w.Config
	if cfg.NumLayers <= 0 || cfg.HiddenSize <= 0 || cfg.NumHeads <= 0 ||
		cfg.NumKVHeads <= 0 || cfg.HeadDim <= 0 || cfg.FFNSize <= 0 || cfg.VocabSize <= 0 {
		return nil, fmt.Errorf("engine: config is not usable: %+v", cfg)
	}
	if len(cfg.LayerTypes) != cfg.NumLayers {
		return nil, fmt.Errorf("engine: LayerTypes has %d entries, want NumLayers %d", len(cfg.LayerTypes), cfg.NumLayers)
	}
	for i, lt := range cfg.LayerTypes {
		switch {
		case lt == model.FullAttention:
		case lt == model.SlidingWindow && cfg.SlidingWindowSize > 0:
		case lt == model.CausalConv && cfg.ConvLCache >= 2:
		default:
			return nil, fmt.Errorf("engine: layer %d is %v (ConvLCache %d); the forward pass does not run it", i, lt, cfg.ConvLCache)
		}
	}
	threads := opts.Threads
	if threads <= 0 {
		threads = runtime.GOMAXPROCS(0)
	}
	pool, err := tensor.NewPool(threads)
	if err != nil {
		return nil, fmt.Errorf("engine: %w", err)
	}

	policy := opts.Policy.WithDefaults(tensor.S4DefaultPolicy())
	if err := policy.Validate(); err != nil {
		pool.Close()
		return nil, err
	}
	// The policy resolves per matrix, so files may mix formats. Its load
	// setting must match what the loader actually put in memory.
	if !w.Satisfies(model.Load(cmp.Or(policy.Load, string(model.LoadNative)))) {
		pool.Close()
		return nil, fmt.Errorf("engine: S4 policy load=%s but the weights were loaded with load=%s; no silent conversion", policy.Load, w.Load)
	}
	if n, _ := w.Conversion(); n > 0 && w.ConversionRounding() != policy.Rounding {
		pool.Close()
		return nil, fmt.Errorf("engine: S4 policy rounding=%s but the load conversion used rounding=%s (one encoder per target: load and read must round alike)", policy.Rounding, w.ConversionRounding())
	}
	s := &Session{cfg: cfg, w: w, pool: pool, chain: opts.Sampler, policy: policy}
	if s.chain == nil {
		s.chain = sample.NewGreedy()
	}

	// The 1-D norms are decoded once.
	s.attnNorms = make([][]float32, cfg.NumLayers)
	s.ffnNorms = make([][]float32, cfg.NumLayers)
	for l := 0; l < cfg.NumLayers; l++ {
		if s.attnNorms[l], err = s.vec(blockName(l, "attn_norm.weight")); err != nil {
			return nil, fmt.Errorf("engine: %w", err)
		}
		if s.ffnNorms[l], err = s.vec(blockName(l, "ffn_norm.weight")); err != nil {
			return nil, fmt.Errorf("engine: %w", err)
		}
	}
	if s.outNorm, err = s.vec("FinalNorm"); err != nil {
		return nil, fmt.Errorf("engine: %w", err)
	}

	if cfg.NormStyle == model.SandwichRMS {
		s.postAttnNorms, s.postFFNNorms = make([][]float32, cfg.NumLayers), make([][]float32, cfg.NumLayers)
		for l := 0; l < cfg.NumLayers; l++ {
			if _, ok := w.Tensor(blockName(l, "post_attention_norm.weight")); !ok {
				continue
			}
			if s.postAttnNorms[l], err = s.vec(blockName(l, "post_attention_norm.weight")); err != nil {
				return nil, fmt.Errorf("engine: %w", err)
			}
			if s.postFFNNorms[l], err = s.vec(blockName(l, "post_ffw_norm.weight")); err != nil {
				return nil, fmt.Errorf("engine: %w", err)
			}
		}
	}
	if _, ok := w.Tensor("RopeFreqs"); ok {
		if s.ropeFactors, err = s.vec("RopeFreqs"); err != nil {
			return nil, fmt.Errorf("engine: %w", err)
		}
	}
	if cfg.HeadGate {
		s.hg = pickTensor(cfg.NumHeads)
	}
	if cfg.QKNorm {
		s.qNorms, s.kNorms = make([][]float32, cfg.NumLayers), make([][]float32, cfg.NumLayers)
	}
	s.conv = make([]*convLayer, cfg.NumLayers)
	for l, lt := range cfg.LayerTypes {
		if lt == model.CausalConv {
			if s.conv[l], err = s.newConvLayer(l); err != nil {
				return nil, fmt.Errorf("engine: %w", err)
			}
		} else if cfg.QKNorm {
			if s.qNorms[l], err = s.vec(blockName(l, "attn_q_norm.weight")); err != nil {
				return nil, fmt.Errorf("engine: %w", err)
			}
			if s.kNorms[l], err = s.vec(blockName(l, "attn_k_norm.weight")); err != nil {
				return nil, fmt.Errorf("engine: %w", err)
			}
		}
	}
	s.sources = make([]layerSources, cfg.NumLayers)
	for l := range s.sources {
		ls, err := s.planes(l)
		if err != nil {
			return nil, fmt.Errorf("engine: %w", err)
		}
		s.sources[l] = ls
	}
	if cfg.TieWordEmbeddings {
		s.logit, err = s.src("TokEmb")
	} else {
		s.logit, err = s.src("OutProj")
	}
	if err != nil {
		return nil, fmt.Errorf("engine: %w", err)
	}

	// The key/value state covers the whole context length.
	kvRow := cfg.NumKVHeads * cfg.HeadDim
	if kvRow <= 0 {
		return nil, fmt.Errorf("engine: degenerate KV row %d", kvRow)
	}
	s.kvBase = make([]int, cfg.NumLayers)
	size := 0
	for l, lt := range cfg.LayerTypes {
		if lt == model.CausalConv {
			continue
		}
		s.kvBase[l] = size
		size += cfg.ContextLen * kvRow
	}
	s.kc = make([]float32, size)
	s.vc = make([]float32, size)
	if hasConv(cfg) {
		s.z = pickTensor(3 * cfg.HiddenSize)
		s.cy = pickTensor(cfg.HiddenSize)
		s.bx = make([]float32, cfg.HiddenSize)
	}

	// End-of-generation ids come from the checkpoint metadata; -1 means unset.
	if m := w.TokenizerMeta(); true {
		s.eog = map[int32]bool{}
		for _, id := range []int32{m.EOS, m.EOM, m.EOT} {
			if id != -1 && id != 0 {
				s.eog[id] = true
			}
		}
	}
	s.x = pickTensor(cfg.HiddenSize)
	s.t1 = pickTensor(cfg.HiddenSize)
	s.t2 = pickTensor(cfg.HiddenSize)
	s.q = pickTensor(cfg.NumHeads * cfg.HeadDim)
	s.k = pickTensor(cfg.NumKVHeads * cfg.HeadDim)
	s.v = pickTensor(cfg.NumKVHeads * cfg.HeadDim)
	s.att = pickTensor(cfg.NumHeads * cfg.HeadDim)
	s.m = pickTensor(cfg.FFNSize)
	s.u = pickTensor(cfg.FFNSize)
	s.scores = make([]float32, cfg.NumHeads*cfg.ContextLen)
	s.logits = pickTensor(cfg.VocabSize)
	return s, nil
}

func pickTensor(n int) *tensor.Tensor {
	t, err := tensor.NewTensor(n)
	if err != nil {
		panic(err) // dims are Config-validated at NewSession entry
	}
	return t
}

func blockName(l int, suffix string) string {
	return fmt.Sprintf("blk.%d.%s", l, suffix)
}

func (s *Session) src(name string) (tensor.WeightSource, error) {
	src, err := s.w.Source(name)
	if err != nil {
		return nil, err
	}
	if _, err := tensor.NewS4Source(src, s.policy); err != nil {
		return nil, fmt.Errorf("S4 %s: %w", name, err)
	}
	return src, nil
}

// S4Description describes the precision settings and the kernel path they
// take on the first attention layer's query projection. Other matrices of a
// mixed file may take other paths.
func (s *Session) S4Description() (string, error) {
	first := 0
	for first < s.cfg.NumLayers-1 && s.cfg.LayerTypes[first] == model.CausalConv {
		first++
	}
	src, err := s.w.Source(blockName(first, "attn_q.weight"))
	if err != nil {
		return "", err
	}
	return s.policy.Description(src), nil
}

func (s *Session) vec(name string) ([]float32, error) {
	return s.w.Vector(name)
}

// planes fetches one layer's weight matrices.
func (s *Session) planes(l int) (layerSources, error) {
	get := func(name string) (tensor.WeightSource, error) {
		return s.src(name)
	}
	var ls layerSources
	var err error
	if s.cfg.LayerTypes[l] != model.CausalConv {
		if ls.q, err = get(blockName(l, "attn_q.weight")); err != nil {
			return ls, err
		}
		if ls.k, err = get(blockName(l, "attn_k.weight")); err != nil {
			return ls, err
		}
		if ls.v, err = get(blockName(l, "attn_v.weight")); err != nil {
			return ls, err
		}
		if ls.o, err = get(blockName(l, "attn_output.weight")); err != nil {
			return ls, err
		}
		if s.cfg.HeadGate {
			if ls.headGate, err = get(blockName(l, "attn_gate.weight")); err != nil {
				return ls, err
			}
		}
	}
	if ls.gate, err = get(blockName(l, "ffn_gate.weight")); err != nil {
		return ls, err
	}
	if ls.up, err = get(blockName(l, "ffn_up.weight")); err != nil {
		return ls, err
	}
	if ls.down, err = get(blockName(l, "ffn_down.weight")); err != nil {
		return ls, err
	}
	return ls, nil
}

// Forward processes one position: it embeds id, runs every layer, writes the
// key/value state and returns a copy of the logits.
func (s *Session) Forward(id int32) ([]float32, error) {
	cfg := s.cfg
	w := s.w
	pos := s.pos
	if pos >= cfg.ContextLen {
		return nil, fmt.Errorf("engine: position %d reached ContextLen %d (ErrContextExhausted)", pos, cfg.ContextLen)
	}
	if id < 0 || int(id) >= cfg.VocabSize {
		return nil, fmt.Errorf("engine: token id %d outside [0,%d)", id, cfg.VocabSize)
	}
	eps := float32(cfg.NormEps)

	// 1. x = TokEmb[id]
	if err := w.Row("TokEmb", int(id), s.x.Data); err != nil {
		return nil, fmt.Errorf("engine: embed id %d: %w", id, err)
	}

	for l := 0; l < cfg.NumLayers; l++ {
		ls := s.sources[l]

		// The mixer: norm, then attention or convolution, added to x.
		if err := tensor.RMSNorm(s.t1.Data, s.x.Data, s.attnNorms[l], eps); err != nil {
			return nil, fmt.Errorf("engine: layer %d attn norm: %w", l, err)
		}
		if cfg.LayerTypes[l] == model.CausalConv {
			if err := s.convolve(l); err != nil {
				return nil, err
			}
		} else if err := s.attend(l, pos); err != nil {
			return nil, err
		}

		// Feed-forward: norm, gated activation, down projection.
		if err := tensor.RMSNorm(s.t1.Data, s.x.Data, s.ffnNorms[l], eps); err != nil {
			return nil, fmt.Errorf("engine: layer %d ffn norm: %w", l, err)
		}
		// Gate and up run as one section, with the gated activation as its
		// epilogue.
		act := tensor.SiLU
		if cfg.Activation == model.GeLUGated {
			act = tensor.GeLU
		}
		if err := s.dotPairEp(ls.gate, ls.up, s.t1, s.m, s.u, 1, func(start, end int) {
			if a, b := max(start, 0), min(end, len(s.m.Data)); a < b {
				m := s.m.Data[a:b]
				act(m, m)
				tensor.Mul(m, m, s.u.Data[a:b])
			}
		}); err != nil {
			return nil, fmt.Errorf("engine: layer %d gate/up: %w", l, err)
		}
		if err := s.addBranch(ls.down, s.m, s.postFFN(l)); err != nil {
			return nil, fmt.Errorf("engine: layer %d down: %w", l, err)
		}
	}

	// 3. FinalNorm → OutProj → softcap
	if err := tensor.RMSNorm(s.t1.Data, s.x.Data, s.outNorm, eps); err != nil {
		return nil, fmt.Errorf("engine: final norm: %w", err)
	}
	clear(s.logits.Data)
	if err := s.dot(s.logit, s.t1, s.logits); err != nil {
		return nil, fmt.Errorf("engine: output proj: %w", err)
	}
	if cfg.LogitSoftcap > 0 {
		if err := tensor.Softcap(s.logits.Data, cfg.LogitSoftcap); err != nil {
			return nil, fmt.Errorf("engine: softcap: %w", err)
		}
	}
	s.pos++
	out := make([]float32, len(s.logits.Data))
	copy(out, s.logits.Data)
	return out, nil
}

// attend runs the grouped-query attention of layer l at position pos on
// the normed input in t1 and adds its output to x.
func (s *Session) attend(l, pos int) error {
	cfg := s.cfg
	ls := s.sources[l]
	eps := float32(cfg.NormEps)
	scale := float32(1) / float32(math.Sqrt(float64(cfg.HeadDim)))
	theta, factors := s.ropeFor(l)
	pairing := pairingFor(s.w)
	// Row counts of q and of k and v in the shared section.
	headDim := cfg.HeadDim
	qn := cfg.NumHeads * headDim
	kn := cfg.NumKVHeads * headDim
	kvAt := s.kvBase[l] + pos*kn

	// WQ, WK and WV run as one section, with QK-norm, RoPE and the cache write
	// as its epilogue. errs keeps the first epilogue failure.
	var errs epilogueErrs
	if err := s.dotSharedEp([]tensor.WeightSource{ls.q, ls.k, ls.v}, s.t1, []*tensor.Tensor{s.q, s.k, s.v}, headDim, func(start, end int) {
		// start and end are multiples of headDim, so a head never straddles a
		// chunk.
		if a, b := max(start, 0), min(end, qn); a < b {
			if s.qNorms != nil {
				errs.trap(normHeads(s.q.Data[a:b], s.qNorms[l], eps))
			}
			if err := tensor.RoPEScaled(s.q.Data[a:b], headDim, pos, theta, pairing, cfg.PartialRotaryFactor, factors); err != nil {
				errs.trap(fmt.Errorf("engine: layer %d rope q: %w", l, err))
			}
		}
		// k is normed and rotated before it is cached; v is cached as it is.
		if a, b := max(start, qn), min(end, qn+kn); a < b {
			if s.kNorms != nil {
				errs.trap(normHeads(s.k.Data[a-qn:b-qn], s.kNorms[l], eps))
			}
			if err := tensor.RoPEScaled(s.k.Data[a-qn:b-qn], headDim, pos, theta, pairing, cfg.PartialRotaryFactor, factors); err != nil {
				errs.trap(fmt.Errorf("engine: layer %d rope k: %w", l, err))
			}
		}
		// Copy this chunk's k and v features into the cache row for pos.
		if a, b := max(start, qn), min(end, qn+kn); a < b {
			dst := kvAt + (a - qn)
			copy(s.kc[dst:dst+(b-a)], s.k.Data[a-qn:b-qn])
		}
		if a, b := max(start, qn+kn), min(end, qn+2*kn); a < b {
			dst := kvAt + (a - qn - kn)
			copy(s.vc[dst:dst+(b-a)], s.v.Data[a-qn-kn:b-qn-kn])
		}
	}); err != nil {
		return fmt.Errorf("engine: layer %d attn q/k/v: %w", l, err)
	}
	if err := errs.get(); err != nil {
		return err
	}

	// Scores, softmax and the weighted sum of v over the cache rows the layer
	// sees.
	first := s.windowStart(l, pos)
	rows := pos + 1 - first
	layerK := s.kc[s.kvBase[l]+first*kn : s.kvBase[l]+(pos+1)*kn]
	layerV := s.vc[s.kvBase[l]+first*kn : s.kvBase[l]+(pos+1)*kn]
	sc := s.scores[:cfg.NumHeads*rows]
	if err := tensor.Attention(s.pool, s.q.Data, layerK, layerV, cfg.NumKVHeads, cfg.HeadDim, scale, sc, s.att.Data); err != nil {
		return fmt.Errorf("engine: layer %d attention: %w", l, err)
	}
	if ls.headGate != nil {
		clear(s.hg.Data)
		if err := s.dot(ls.headGate, s.t1, s.hg); err != nil {
			return fmt.Errorf("engine: layer %d head gate: %w", l, err)
		}
		gateHeads(s.att.Data, s.hg.Data, headDim)
	}
	// WO and the residual add.
	if err := s.addBranch(ls.o, s.att, s.postAttn(l)); err != nil {
		return fmt.Errorf("engine: layer %d attn output: %w", l, err)
	}
	return nil
}

// pairingFor resolves the RoPE pairing the loader declared. GGUF files
// rotate adjacent pairs; safetensors checkpoints rotate paired halves.
func pairingFor(w *model.Weights) tensor.RoPEMode {
	if w.RopePairing == model.AdjacentPairs {
		return tensor.RoPEAdjacentPairs
	}
	return tensor.RoPEPairedHalves
}

// epilogueErrs keeps the first error from the chunk epilogues of one
// section, to be reported after the section ends.
type epilogueErrs struct {
	mu  sync.Mutex
	err error
}

func (e *epilogueErrs) trap(err error) {
	if err == nil {
		return
	}
	e.mu.Lock()
	if e.err == nil {
		e.err = err
	}
	e.mu.Unlock()
}

func (e *epilogueErrs) get() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.err
}

// addInto computes x[i] += y[i].
func addInto(x, y []float32) {
	for i, v := range y {
		x[i] += v
	}
}

// Pinned reports whether the pool pinned its threads one per physical core.
func (s *Session) Pinned() bool { return s.pool.Pinned() }

// ThreadCounts reports the session's computing-thread count after the
// physical-core cap and the count the caller asked for (they differ
// when the ask exceeded the machine's cores).
func (s *Session) ThreadCounts() (used, requested int) {
	return s.pool.Threads(), s.pool.Requested()
}

// Prefill processes all of ids but the last, which it holds as the pending
// token for the first Decode.
func (s *Session) Prefill(ids []int32) error {
	if s.pendingSet {
		return fmt.Errorf("engine: prefill with a pending token (start a new session)")
	}
	if len(ids) == 0 {
		return fmt.Errorf("engine: prefill of no ids")
	}
	if len(ids) > 1 {
		if err := s.forwardBatch(len(ids)-1, ids[:len(ids)-1]); err != nil {
			return fmt.Errorf("engine: prefill: %w", err)
		}
	}
	s.pending = ids[len(ids)-1]
	s.pendingSet = true
	return nil
}

// Decode processes the pending token and returns the next one, which
// becomes the new pending token.
func (s *Session) Decode() (int32, error) {
	if !s.pendingSet {
		return 0, fmt.Errorf("engine: decode with no pending token (call Prefill first)")
	}
	id := s.pending
	s.pendingSet = false
	logits, err := s.Forward(id)
	if err != nil {
		return 0, fmt.Errorf("engine: decode at position %d: %w", s.pos-1, err)
	}
	s.lastLogits = logits
	next, err := s.chain.Sample(logits)
	if err != nil {
		return 0, fmt.Errorf("engine: sampler: %w", err)
	}
	s.pending = next
	s.pendingSet = true
	s.eogStop = s.eog[next]
	return next, nil
}

// LastLogits returns a copy of the most recent Decode's logits.
func (s *Session) LastLogits() []float32 {
	if s.lastLogits == nil {
		return nil
	}
	out := make([]float32, len(s.lastLogits))
	copy(out, s.lastLogits)
	return out
}

// GreedyRuns decodes up to n tokens, stopping after an end-of-generation id.
func (s *Session) GreedyRuns(n int) ([]int32, error) {
	out := make([]int32, 0, n)
	for i := 0; i < n; i++ {
		id, err := s.Decode()
		if err != nil {
			return nil, err
		}
		out = append(out, id)
		if s.eogStop {
			break
		}
	}
	return out, nil
}

// StoppedByEOG reports whether the last sampled id is in the EOG set.
func (s *Session) StoppedByEOG() bool { return s.eogStop }

// Close releases the session's resources.
func (s *Session) Close() { s.pool.Close() }
