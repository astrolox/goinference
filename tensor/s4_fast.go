package tensor

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"
)

// S4 optimised paths. Each serves particular combinations on particular
// hardware. It may fuse steps and keep values in registers, as long as every
// result is bit-identical to the reference.
//
// The first registered path that serves the combination and the CPU is used,
// unless the policy is forced onto the reference.

// s4Path is one optimised path, chosen for one weight plane and policy.
type s4Path struct {
	name  string // e.g. "archsimd-c8"
	fused string // which steps it fuses, for the report
	arith string // per step: native or emulated arithmetic, for the report
	prep  func(p *Pool, s S4Source, x, y []float32, batch int, tag int) (*s4Job, error)
}

// s4Job is one prepared product: rows computes output rows [start, end), each
// row entirely, so any split gives the same results. errs holds the first
// failing row.
type s4Job struct {
	rows func(start, end int)
	errs *s4Errs
}

// gemm runs the path's product as one parallel section.
func (k *s4Path) gemm(p *Pool, s S4Source, x, y []float32, batch int) error {
	job, err := k.prep(p, s, x, y, batch, 0)
	if err != nil {
		return err
	}
	p.Range(s.Rows(), job.rows)
	return job.errs.get()
}

type s4PathEntry struct {
	prio  int
	serve func(s S4Source) *s4Path
}

var s4Paths []s4PathEntry

// s4Register adds an optimised path; lower prio is tried first.
func s4Register(prio int, serve func(s S4Source) *s4Path) {
	s4Paths = append(s4Paths, s4PathEntry{prio, serve})
	sort.SliceStable(s4Paths, func(i, j int) bool { return s4Paths[i].prio < s4Paths[j].prio })
}

// s4Select picks the optimised path for s, or nil for the reference.
func s4Select(s S4Source) *s4Path {
	if s.policy.reference {
		return nil
	}
	// The choice depends only on the policy and what memory holds, so cache it.
	key := s4SelectKey{pol: s.policy, mem: s4MemKind(s.src)}
	if q, ok := s.src.(QuantView); ok {
		key.dtype = q.dtype
	} else {
		key.f32src = true
	}
	if k, ok := s4Selected.Load(key); ok {
		return k.(*s4Path)
	}
	var k *s4Path
	for _, e := range s4Paths {
		if k = e.serve(s); k != nil {
			break
		}
	}
	s4Selected.Store(key, k)
	return k
}

type s4SelectKey struct {
	pol    S4Policy
	mem    string
	dtype  Dtype
	f32src bool
}

var s4Selected sync.Map // s4SelectKey → *s4Path (nil: the reference)

func s4Run(p *Pool, s S4Source, x, y []float32, batch int) error {
	return s4RunEp(p, s, x, y, batch, 1, nil)
}

// s4RunEp runs the product and calls epilogue, if set, once per chunk inside
// the parallel section that produced the chunk's rows. Chunk boundaries are
// multiples of align. The epilogue must read and write only rows [start, end)
// of its operands. The reference has no chunks, so there it runs once over
// the whole range.
func s4RunEp(p *Pool, s S4Source, x, y []float32, batch int, align int, epilogue func(start, end int)) error {
	if k := s4Select(s); k != nil {
		if epilogue == nil {
			return k.gemm(p, s, x, y, batch)
		}
		job, err := k.prep(p, s, x, y, batch, 0)
		if err != nil {
			return err
		}
		p.RangeAlign(s.Rows(), align, func(start, end int) {
			job.rows(start, end)
			epilogue(start, end)
		})
		return job.errs.get()
	}
	if err := s4RefGEMM(p, s, x, y, batch); err != nil {
		return err
	}
	if epilogue != nil {
		epilogue(0, s.Rows())
	}
	return nil
}

// S4PathReport names the path that runs for src under the policy, the steps
// it fuses and how each step's arithmetic runs.
func S4PathReport(src WeightSource, policy S4Policy) string {
	const ref = "path=reference (pure software; every box stored in its real width)"
	s, err := NewS4Source(src, policy)
	if err != nil {
		return ref
	}
	k := s4Select(s)
	if k == nil {
		why := ""
		if policy.reference {
			why = ", forced"
		} else if len(s4Paths) == 0 {
			why = ", no optimised paths in this build"
		} else {
			why = ", no optimised path serves this combination"
		}
		return strings.TrimSuffix(ref, ")") + why + ")"
	}
	return fmt.Sprintf("path=%s (fused: %s; arithmetic: %s)", k.name, k.fused, k.arith)
}

// What the optimised paths share: tests on the combination, and the steps
// after the multiply-accumulate, computed as the reference does without its
// per-value memory traffic. All paths need ties to even.

// s4FastRounding reports whether the policy's rounding is one the
// optimised paths implement.
func s4FastRounding(p S4Policy) bool { return p.Rounding == RoundNearestEven }

// s4CodeMax is the largest magnitude a code can have in each codes type:
// weights may hold any code of the type (a Q8_0 file holds −128), the
// activation encoders clamp symmetrically.
var (
	s4WeightCodeMax = map[string]int64{"c4": 8, "c8": 128, "c16": 32768,
		"q5_0": 16, "q4_1": 15, "q5_1": 15, "q4_k": 15, "q5_k": 31, "q6_k": 32, "q2_k": 3, "q3_k": 4, "k8": 128}
	s4ActCodeMax = map[string]int64{"c4": 8, "c8": 127, "c16": 32767, "k8": 128}
)

// s4ExactCodes reports whether a codes combination's block sums are exact in
// any order: every code fits the products type, products saturate one by one,
// and 32 of them cannot saturate the accumulator. A saturating accumulator
// depends on order, so those combinations use the reference.
//
// The final check bounds a stretch of 32. It does not by itself prove
// exactness for a 256-element K-quant stretch.
func s4ExactCodes(wk, xk string, p S4Policy) bool {
	kp, ka := s4KindOf(p.Products), s4KindOf(p.Accumulator)
	plo, phi := kp.intRange()
	if s4WeightCodeMax[wk] > -plo || s4ActCodeMax[xk] > phi {
		return false
	}
	prod := s4WeightCodeMax[wk] * s4ActCodeMax[xk]
	prod = min(prod, -plo)
	_, ahi := ka.intRange()
	// This bounds a stretch of 32. A 256-element K-quant stretch is bounded by
	// its scaled super-block sum, which this check does not compute.
	return 32*prod <= ahi
}

// s4ProductClamp is the products type's range.
func s4ProductClamp(wk, xk string, p S4Policy) (lo, hi int64, clamp bool) {
	lo, hi = s4KindOf(p.Products).intRange()
	m := s4WeightCodeMax[wk] * s4ActCodeMax[xk]
	return lo, hi, m > hi
}

// s4Tail configures the Scale and Total-and-output steps, for ties to even.
type s4Tail struct {
	ks, ka, ko s4Kind
	lanes      bool
}

func newS4Tail(p S4Policy, wMult string) s4Tail {
	t := s4Tail{ks: kF32, ka: s4KindOf(p.Accumulator), ko: s4KindOf(p.Output), lanes: p.order() == OrderLanes}
	// As in the reference: F32 for the legacy kinds and k8, F64 for c16 and the
	// K-quants whose sums need the width.
	if wMult == "c16" || wMult == "q4_k" || wMult == "q5_k" || wMult == "q6_k" {
		t.ks = kF64
	}
	return t
}

// s4F16RNE rounds an F32 value to F16 (ties to even) and widens it back. NaN
// becomes 0x7e00, as the reference stores it.
func s4F16RNE(x float32) float32 {
	b := math.Float32bits(x)
	sign := uint16(b >> 16 & 0x8000)
	exp := int((b >> 23) & 255)
	m := b & 0x7fffff
	if exp == 255 {
		if m != 0 {
			return F16ToF32(0x7e00)
		}
		return F16ToF32(sign | 0x7c00)
	}
	e := exp - 127 + 15
	if e >= 31 {
		return F16ToF32(sign | 0x7c00)
	}
	if e <= 0 {
		if e < -10 {
			return F16ToF32(sign)
		}
		if exp != 0 {
			m |= 1 << 23
		}
		shift := uint(14 - e)
		h := m >> shift
		rem := m & ((uint32(1) << shift) - 1)
		half := uint32(1) << (shift - 1)
		if rem > half || (rem == half && h&1 != 0) {
			h++
		}
		return F16ToF32(sign | uint16(h))
	}
	h := m >> 13
	rem := m & 0x1fff
	if rem > 0x1000 || (rem == 0x1000 && h&1 != 0) {
		h++
	}
	if h == 1024 {
		e++
		h = 0
	}
	if e >= 31 {
		return F16ToF32(sign | 0x7c00)
	}
	return math.Float32frombits(uint32(sign)<<16 | uint32(e+112)<<23 | h<<13)
}

// s4WireRNE converts a float to type k with ties to even.
func s4WireRNE(v float64, k s4Kind) float64 {
	switch k {
	case kF16:
		return s4RoundTo(v, s4FmtF16, false)
	case kF32:
		return float64(float32(v))
	}
	return v
}

// s4Box is a value as type k stores it; F16 holds NaN as 0x7e00.
func s4Box(v float64, k s4Kind) float64 {
	if k == kF16 && v != v {
		return float64(F16ToF32(0x7e00))
	}
	return v
}

// out stores the total, converted from k, in the output type ko and returns
// it as F32.
func (t *s4Tail) out(v float64, k s4Kind) float32 {
	v = s4Box(v, k)
	return float32(s4WireRNE(s4Box(s4WireRNE(v, t.ko), t.ko), kF32))
}

// s4AddRNE is k's addition under ties to even.
func s4AddRNE(a, b float64, k s4Kind) float64 {
	switch k {
	case kF16:
		return s4RoundTo(a+b, s4FmtF16, false)
	case kF32:
		return float64(float32(a) + float32(b))
	}
	return a + b
}

// sum adds n values (got by get, already in k) in k, in the policy's order
// and from zero, as the reference's sumF does.
func (t *s4Tail) sum(n int, get func(i int) float64, k s4Kind) float64 {
	if !t.lanes {
		var s float64
		for i := 0; i < n; i++ {
			s = s4AddRNE(s, get(i), k)
		}
		return s
	}
	var p [8]float64
	for i := 0; i < n; i++ {
		p[i%8] = s4AddRNE(p[i%8], get(i), k)
	}
	add := func(a, b float64) float64 { return s4AddRNE(a, b, k) }
	return add(add(add(p[0], p[1]), add(p[2], p[3])), add(add(p[4], p[5]), add(p[6], p[7])))
}

// codes computes the Scale and Total steps for one output of a codes read:
// sums are the exact block sums, ws and xs the block scales.
func (t *s4Tail) codes(sums []int64, ws, xs []float32) float32 {
	if !t.lanes && t.ko == kF32 {
		var acc float32
		if t.ks == kF32 {
			for b, s := range sums {
				acc += float32(float32(ws[b]*xs[b]) * float32(s))
			}
		} else {
			for b, s := range sums {
				acc += float32(float64(ws[b]) * float64(xs[b]) * float64(s))
			}
		}
		return acc
	}
	term := func(b int) float64 {
		var v float64
		if t.ks == kF32 {
			v = float64(float32(ws[b]*xs[b]) * float32(sums[b]))
		} else {
			v = float64(ws[b]) * float64(xs[b]) * float64(sums[b])
		}
		return s4WireRNE(v, t.ko)
	}
	return t.out(t.sum(len(sums), term, t.ko), t.ko)
}

// float computes the Accumulate and Total steps for one output of a float
// read; prods are exact values of the products type.
func (t *s4Tail) float(prods []float32) float32 {
	if !t.lanes && t.ka == kF32 {
		var acc float32
		for _, v := range prods {
			acc += v
		}
		return t.out(float64(acc), kF32)
	}
	return t.out(t.sum(len(prods), func(i int) float64 { return s4WireRNE(float64(prods[i]), t.ka) }, t.ka), t.ka)
}

// float64s is float for F64 products.
func (t *s4Tail) float64s(prods []float64) float32 {
	return t.out(t.sum(len(prods), func(i int) float64 { return s4WireRNE(prods[i], t.ka) }, t.ka), t.ka)
}

// s4ArithNote says how type k's arithmetic runs on an optimised path.
func s4ArithNote(box string, k s4Kind, lane string) string {
	names := map[s4Kind]string{kI8: "i8", kI16: "i16", kI32: "i32", kI64: "i64", kF16: "f16", kF32: "f32", kF64: "f64"}
	switch {
	case k == kF16:
		return box + " f16: 16-bit storage, arithmetic emulated in F32/F64 (no F16 arithmetic reachable from Go)"
	case lane != "" && lane != names[k]:
		return fmt.Sprintf("%s %s: emulated in %s lanes, saturating to %s", box, names[k], lane, names[k])
	}
	return box + " " + names[k] + ": native"
}

// s4ActRows encodes every activation row once per call, as the reference
// does.
func s4ActRows(s S4Source, x []float32, batch int) ([]*s4Operand, error) {
	if m := s.memo; m != nil {
		return m.get(s, x, batch)
	}
	return s4EncodeActRows(s, x, batch)
}

// s4ActMemo holds the activations encoded for one multi-matrix call, one per
// activation kind, since matrices of a mixed file can differ. Operands are
// read-only once encoded.
type s4ActMemo struct {
	mu   sync.Mutex
	done map[string]bool
	acts map[string][]*s4Operand
	errs map[string]error
}

func (m *s4ActMemo) get(s S4Source, x []float32, batch int) ([]*s4Operand, error) {
	key := s.plan.act
	if s.policy.f32ActScale {
		key += "+f32scale"
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.done == nil {
		m.done, m.acts, m.errs = map[string]bool{}, map[string][]*s4Operand{}, map[string]error{}
	}
	if !m.done[key] {
		m.acts[key], m.errs[key] = s4EncodeActRows(s, x, batch)
		m.done[key] = true
	}
	return m.acts[key], m.errs[key]
}

func s4EncodeActRows(s S4Source, x []float32, batch int) ([]*s4Operand, error) {
	n := s.Cols()
	kind := s.plan.act // the policy resolved for this matrix
	shim := s.policy.f32ActScale
	acts := make([]*s4Operand, batch)
	for j := range acts {
		acts[j] = newS4Operand(kind, n, shim)
		xj := x[j*n : (j+1)*n]
		var err error
		if shim || !s4EncodeRNE(acts[j], xj) {
			err = acts[j].encode(xj, false, shim)
		}
		if err != nil {
			return nil, fmt.Errorf("s4: activations: %w", err)
		}
	}
	return acts, nil
}

// s4EncodeRNE is the reference's encoder for ties to even, written as tight
// loops with the same operations in the same order. It returns false when a
// block holds a non-finite value, or for reads it does not cover; the caller
// then uses the reference encoder.
func s4EncodeRNE(o *s4Operand, x []float32) bool {
	switch o.kind {
	case "f32":
		copy(o.f32, x)
		return true
	case "c4":
		var c [32]int8
		for b := 0; b < len(x)/32; b++ {
			xb := x[b*32:][:32]
			amax, maxv, ok := s4AmaxFiniteImpl(xb)
			if !ok {
				return false
			}
			var h uint16
			if amax == 0 {
				clear(c[:])
			} else {
				h = s4F16(float64(maxv/-8), false)
				s4CodesRNEImpl(xb, float64(F16ToF32(h)), -8, 7, c[:])
			}
			s4PackC4(o.c4[b*18:], h, c[:])
		}
		return true
	case "c8":
		for b := 0; b < len(x)/32; b++ {
			xb, cb := x[b*32:][:32], o.c8[b*32:][:32]
			amax, _, ok := s4AmaxFiniteImpl(xb)
			if !ok {
				return false
			}
			if amax == 0 {
				clear(cb)
				o.scaleH[b] = 0
				continue
			}
			h := s4F16(float64(amax/127), false)
			o.scaleH[b] = h
			s4CodesRNEImpl(xb, float64(F16ToF32(h)), -127, 127, cb)
		}
		return true
	case "c16":
		for b := 0; b < len(x)/32; b++ {
			xb, cb := x[b*32:][:32], o.c16[b*32:][:32]
			amax, _, ok := s4AmaxFinite(xb)
			if !ok {
				return false
			}
			if amax == 0 {
				clear(cb)
				o.scaleF[b] = 0
				continue
			}
			d := amax / 32767
			o.scaleF[b] = d
			if d == 0 {
				clear(cb)
				continue
			}
			for i, v := range xb {
				q := math.RoundToEven(float64(v) / float64(d))
				if q > 32767 {
					q = 32767
				} else if q < -32767 {
					q = -32767
				}
				cb[i] = int16(q)
			}
		}
		return true
	case "k8":
		// k8: blocks of 256 (the final one short), an F32 scale of amax/127, codes in
		// −127..127, the sums of each 16 codes, and zeros in the unused tails. A zero
		// block, or a scale that underflows, codes as zeros with scale 0.
		for b := 0; b < k8Blocks(len(x)); b++ {
			lo := b * 256
			hi := min(lo+256, len(x))
			xb := x[lo:hi]
			amax, ok := s4AmaxK8Impl(xb)
			if !ok {
				return false
			}
			cb := o.k8c[lo:hi]
			clear(cb)
			for j := 0; j < 16; j++ {
				o.k8s[b*16+j] = 0
			}
			if amax == 0 {
				o.k8d[b] = 0
				continue
			}
			d := amax / 127
			o.k8d[b] = d
			if d == 0 {
				continue // underflow: the block codes as zeros
			}
			s4CodesRNEImpl(xb, float64(d), -127, 127, cb)
			for j := 0; j < 16; j++ {
				slo := 16 * j
				if slo >= len(xb) {
					break
				}
				var s int32
				for _, c := range cb[slo:min(slo+16, len(xb))] {
					s += int32(c)
				}
				o.k8s[b*16+j] = int16(s)
			}
		}
		return true
	}
	return false
}

// s4AmaxFiniteImpl and s4CodesRNEImpl are the block helpers s4EncodeRNE
// runs: these scalar ones, or vector ones the CPU's path installs
// (s4_archsimd.go), which compute the same values.
var (
	s4AmaxFiniteImpl = s4AmaxFinite
	s4CodesRNEImpl   = s4CodesRNE
	s4AmaxK8Impl     = s4AmaxOnly
)

// s4AmaxOnly is s4AmaxFinite without the value that holds the maximum (the
// k8 encoder does not use it); the CPU's path installs a vector one.
func s4AmaxOnly(x []float32) (float32, bool) {
	amax, _, ok := s4AmaxFinite(x)
	return amax, ok
}

// s4AmaxFinite is s4Amax for a block known to need no error: the largest
// magnitude and the first value holding it, or ok=false for a non-finite
// value.
func s4AmaxFinite(x []float32) (amax, maxv float32, ok bool) {
	for _, v := range x {
		bits := math.Float32bits(v) & 0x7fffffff
		if bits >= 0x7f800000 {
			return 0, 0, false
		}
		if a := math.Float32frombits(bits); a > amax {
			amax, maxv = a, v
		}
	}
	return amax, maxv, true
}

// s4CodesRNE is s4Codes for round-to-nearest-even into int8 codes.
func s4CodesRNE(x []float32, scale float64, lo, hi float64, codes []int8) {
	if scale == 0 {
		clear(codes)
		return
	}
	for i, v := range x {
		q := math.RoundToEven(float64(v) / scale)
		if q > hi {
			q = hi
		} else if q < lo {
			q = lo
		}
		codes[i] = int8(q)
	}
}

// s4Errs holds the first failing row's error of a parallel run (the
// lowest row, as the reference reports it), without a slot per row.
type s4Errs struct {
	mu  sync.Mutex
	r   int
	err error
}

func (e *s4Errs) set(r int, err error) {
	e.mu.Lock()
	if e.err == nil || r < e.r {
		e.r, e.err = r, err
	}
	e.mu.Unlock()
}

func (e *s4Errs) get() error {
	if e.err == nil {
		return nil
	}
	return fmt.Errorf("s4: weight row %d: %w", e.r, e.err)
}

// s4NaNRows recomputes with the reference every row in which an optimised
// path produced NaN. Which NaN a sum of two NaNs keeps depends on operand
// order, which compiled loops cannot promise. NaN never disappears along the
// chain, so a NaN output marks every affected row.
type s4NaNRows struct {
	s     S4Source
	x     []float32
	batch int
	once  sync.Once
	acts  []*s4Operand
	err   error
}

func newS4NaNRows(s S4Source, x []float32, batch int) *s4NaNRows {
	return &s4NaNRows{s: s, x: x, batch: batch}
}

// fix recomputes row r if any of its outputs is NaN.
func (f *s4NaNRows) fix(r int, y []float32) error {
	nan := false
	for j := 0; j < f.batch; j++ {
		v := y[r*f.batch+j]
		nan = nan || v != v
	}
	if !nan {
		return nil
	}
	f.once.Do(func() { f.acts, f.err = s4ActRows(f.s, f.x, f.batch) })
	if f.err != nil {
		return f.err
	}
	n := f.s.Cols()
	w := newS4Operand(f.s.plan.read, n, false)
	if err := s4ReadWeights(w, f.s.src, r, make([]float32, n), false); err != nil {
		return err
	}
	c := newS4Chain(f.s.plan, n)
	for j := 0; j < f.batch; j++ {
		y[r*f.batch+j] = c.run(w, f.acts[j], n)
	}
	return nil
}

// scalesF32 returns block b's scales of an operand as F32 values (exact).
func (o *s4Operand) scalesF32(dst []float32) {
	for b := range dst {
		dst[b] = float32(o.scale(b * 32))
	}
}
