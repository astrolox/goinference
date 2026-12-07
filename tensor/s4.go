package tensor

import (
	"fmt"
	"strings"
)

// S4Policy is the arithmetic of a matrix product. Each type setting names the
// number type of one step; every combination is valid unless a combination
// rule says otherwise, and nothing is refused without a stated reason.
type S4Policy struct {
	Load, Read, Products, Accumulator, Output string
	Rounding, Overflow, Order                 string

	// Activations is the type the incoming F32 activations are converted to for
	// the multiply. Empty means the same as Read; under read=native that resolves
	// to matched, per matrix. ShortName shows it as `read:activations` when it
	// differs.
	Activations string

	// f32ActScale makes the c8 activation encoder carry an F32 scale (unrounded
	// amax/127, and 1 for a zero block) instead of an F16 one. It exists only to
	// reproduce the logit recordings and is not a setting.
	f32ActScale bool

	// reference forces the reference implementation instead of an optimised path.
	// It selects how the result is computed, not what it is, so it is not a
	// setting.
	reference bool
}

// Setting values.
const (
	RoundNearestEven = "round-to-nearest-even"
	RoundHalfAway    = "round-half-away-from-zero"
	OverflowSaturate = "saturate"
	OrderElement     = "element"
	OrderLanes       = "lanes"
)

var s4Values = map[string][]string{
	"load":        {"native", "f32", "f16", "c4", "c8", "c16", "auto", "k8"},
	"read":        {"f32", "f16", "c4", "c8", "c16", "native", "k8"},
	"activations": {"read", "matched", "c4", "c8", "k8", "c16", "f16", "f32"},
	"products":    {"i8", "i16", "i32", "i64", "f16", "f32", "f64"},
	"accumulator": {"i8", "i16", "i32", "i64", "f16", "f32", "f64"},
	"output":      {"f16", "f32", "f64"},
	"rounding":    {RoundNearestEven, RoundHalfAway},
	"overflow":    {OverflowSaturate},
	"order":       {OrderElement, OrderLanes},
}

// s4OutOfScope lists values that are deliberately unsupported, with the
// reason.
func s4OutOfScope(setting, v string) string {
	switch {
	case v == "bf16" || v == "tf32":
		if setting == "load" || setting == "read" || setting == "products" || setting == "accumulator" || setting == "output" {
			return "bf16 and tf32 are not supported"
		}
	case v == "f64" && (setting == "load" || setting == "read"):
		return "f64 for load and read is not supported"
	case setting == "output" && (v == "i8" || v == "i16" || v == "i32" || v == "i64"):
		return "integer output types need a scale passed between operations; not supported"
	case setting == "activations" && v == "native":
		return "native is not an activations value: the activations are always F32 before the Read box, so native would only mean f32; use f32, or matched under read=native"
	}
	return ""
}

// s4Renamed maps former value names to current ones.
var s4Renamed = map[string]string{
	"codes8": "c8", "codes16": "c16", "codes4": "c4",
	"int8": "i8", "int16": "i16", "int32": "i32", "int64": "i64",
	"as-stored": "native",
}

func (p S4Policy) field(setting string) string {
	switch setting {
	case "load":
		return p.Load
	case "read":
		return p.Read
	case "activations":
		return p.Activations
	case "products":
		return p.Products
	case "accumulator":
		return p.Accumulator
	case "output":
		return p.Output
	case "rounding":
		return p.Rounding
	case "overflow":
		return p.Overflow
	}
	return p.Order
}

func s4IsCodes(v string) bool { return v == "c4" || v == "c8" || v == "c16" }
func s4IsInt(v string) bool   { return v == "i8" || v == "i16" || v == "i32" || v == "i64" }

// s4KindOfDtype names the operand kind each stored dtype reads as.
var s4KindOfDtype = map[Dtype]string{
	D_F32: "f32", D_F16: "f16", D_Q4_0: "c4", D_Q4_1: "q4_1", D_Q5_0: "q5_0",
	D_Q5_1: "q5_1", D_Q8_0: "c8", D_Q2_K: "q2_k", D_Q3_K: "q3_k",
	D_Q4_K: "q4_k", D_Q5_K: "q5_k", D_Q6_K: "q6_k", D_S4_Q16_0: "c16",
	D_S4_K8: "k8",
}

// s4MatchedAct gives, for activations=matched, the activation type that lines
// up with the weights' format in memory.
func s4MatchedAct(mem string) string {
	switch mem {
	case "k8", "q2_k", "q3_k", "q4_k", "q5_k", "q6_k":
		return "k8"
	case "c4", "c8", "q5_0", "q4_1", "q5_1":
		return "c8"
	case "c16":
		return "c16"
	case "f32", "f16":
		return "f32"
	}
	panic("s4: no matched activation for memory kind " + mem)
}

// s4WireCode is the code type a float operand is encoded to for an integer
// multiply: the widest whose products the multiply type holds exactly.
var s4WireCode = map[string]string{"i8": "c4", "i16": "c8", "i32": "c16", "i64": "c16"}

// s4ScaleSpan is how many elements one float scale covers for a codes
// operand kind: 32 for the 32-block types, 256 for k8 and the K-quants.
func s4ScaleSpan(kind string) int {
	switch kind {
	case "k8", "q2_k", "q3_k", "q4_k", "q5_k", "q6_k":
		return 256
	}
	return 32
}

// s4SubSize is a K-quant weight kind's sub-block size for the
// accumulator's integer scale step (0 for everything else).
func s4SubSize(kind string) int {
	switch kind {
	case "q4_k", "q5_k":
		return 32
	case "q2_k", "q3_k", "q6_k":
		return 16
	}
	return 0
}

// Validate checks the setting values and the combination rules. load, order
// and activations may be empty (native, element, read); every other setting
// is required.
func (p S4Policy) Validate() error {
	for _, setting := range []string{"load", "read", "activations", "products", "accumulator", "output", "rounding", "overflow", "order"} {
		v := p.field(setting)
		if v == "" && (setting == "load" || setting == "order" || setting == "activations") {
			continue
		}
		if v == "" {
			return fmt.Errorf("s4: %s is required (values: %s)", setting, strings.Join(s4Values[setting], ", "))
		}
		ok := false
		for _, allowed := range s4Values[setting] {
			ok = ok || v == allowed
		}
		if ok {
			continue
		}
		if reason := s4OutOfScope(setting, v); reason != "" {
			return fmt.Errorf("s4: %s=%s refused: %s", setting, v, reason)
		}
		if n, renamed := s4Renamed[v]; renamed {
			return fmt.Errorf("s4: %s=%s is not a value; use %s", setting, v, n)
		}
		return fmt.Errorf("s4: %q is not a value of %s (values: %s)", v, setting, strings.Join(s4Values[setting], ", "))
	}
	// An operand whose family differs from products is converted on the way into
	// the multiply: codes are decoded for a float multiply, and floats are
	// encoded for an integer one. So no pairing of families is refused.
	return nil
}

// ShortName is `read:activations-products-accumulator-output`, omitting
// trailing f32 segments after the first. `:activations` appears only when it
// is set and differs from read.
func (p S4Policy) ShortName() string {
	seg := []string{p.Read, p.Products, p.Accumulator, p.Output}
	if a := p.Activations; a != "" && a != "read" && a != p.Read {
		seg[0] = p.Read + ":" + a
	}
	for len(seg) > 1 && seg[len(seg)-1] == "f32" {
		seg = seg[:len(seg)-1]
	}
	return strings.Join(seg, "-")
}

func (p S4Policy) order() string {
	if p.Order == "" {
		return OrderElement
	}
	return p.Order
}

func (p S4Policy) load() string {
	if p.Load == "" {
		return "native"
	}
	return p.Load
}

// WithF32ActivationScale returns the policy with the F32-scale c8 activation
// encoder, for reproducing the logit recordings.
func (p S4Policy) WithF32ActivationScale() S4Policy {
	p.f32ActScale = true
	return p
}

// WithReference returns the policy forced onto the reference
// implementation. Optimised paths are bit-identical to it, so only speed
// changes.
func (p S4Policy) WithReference() S4Policy {
	p.reference = true
	return p
}

// Description is the effective path printed on S4 session startup, for
// weights held like src (S4 refuses weights whose matrices mix formats, so
// one matrix stands for all).
func (p S4Policy) Description(src WeightSource) string {
	d := fmt.Sprintf("s4 %s load=%s rounding=%s overflow=%s order=%s %s",
		p.ShortName(), p.load(), p.Rounding, p.Overflow, p.order(), S4PathReport(src, p))
	if p.f32ActScale {
		d += " [F32 c8 activation scale]"
	}
	return d
}

// DebugLedger describes each step and conversion of the chain for a row of
// cols values.
func (p S4Policy) DebugLedger(cols int) (string, error) {
	if err := p.Validate(); err != nil {
		return "", err
	}
	if cols <= 0 {
		return "", fmt.Errorf("s4: debug cols must be positive")
	}
	scale := "none (float read)"
	switch p.Read {
	case "c4", "c8":
		scale = "f32"
	case "c16":
		scale = "f64"
	case "native":
		// Under read=native the kind depends on the matrix, so name the rule.
		scale = "f64 for q4_k/q5_k/q6_k, f32 otherwise (per matrix)"
	}
	acts := p.Activations
	if acts == "" || acts == "read" {
		acts = "read (follows read; under read=native this resolves to matched per matrix)"
	}
	return fmt.Sprintf("load: %s; read: %s (weights converted from memory at every multiply when it differs; as stored under native); activations: %s; products: %s; accumulator: %s (per block of 32 for codes reads — per superblock of 256 for K-quant weights with k8 activations — per row for float reads; order %s); scale: %s; total and output: %s; handoff to the next operation: F32; overflow: %s; rounding: %s; row cols: %d",
		p.load(), p.Read, acts, p.Products, p.Accumulator, p.order(), scale, p.Output, p.Overflow, p.Rounding, cols), nil
}

// S4DefaultPolicy reads each matrix as stored, with matched activations, i16
// products, an i32 accumulator, f32 output, ties to even and element order.
// Defaults exist so that a call without settings works.
func S4DefaultPolicy() S4Policy {
	return S4Policy{Read: "native", Products: "i16", Accumulator: "i32", Output: "f32",
		Rounding: RoundNearestEven, Overflow: OverflowSaturate, Order: OrderElement}
}

// WithDefaults returns p with every empty setting taken from d. Settings that
// are set are never replaced.
func (p S4Policy) WithDefaults(d S4Policy) S4Policy {
	if p.Load == "" {
		p.Load = d.Load
	}
	if p.Read == "" {
		p.Read = d.Read
	}
	if p.Activations == "" {
		p.Activations = d.Activations
	}
	if p.Products == "" {
		p.Products = d.Products
	}
	if p.Accumulator == "" {
		p.Accumulator = d.Accumulator
	}
	if p.Output == "" {
		p.Output = d.Output
	}
	if p.Rounding == "" {
		p.Rounding = d.Rounding
	}
	if p.Overflow == "" {
		p.Overflow = d.Overflow
	}
	if p.Order == "" {
		p.Order = d.Order
	}
	return p
}

// S4Source pairs a weight matrix with a validated policy, resolved for what
// this matrix holds in memory.
type S4Source struct {
	src    WeightSource
	policy S4Policy
	plan   s4Plan
	memo   *s4ActMemo // shares encoded activations across GEMVS4Multi's matrices
}

// s4LoadDtype is the in-memory dtype each converting `load` value produces.
var s4LoadDtype = map[string]Dtype{"f16": D_F16, "c4": D_Q4_0, "c8": D_Q8_0, "c16": D_S4_Q16_0, "k8": D_S4_K8}

// s4NativeDtypes are the stored formats read=native accepts: every decodable
// one except BF16.
var s4NativeDtypes = map[Dtype]bool{
	D_F32: true, D_F16: true, D_Q4_0: true, D_Q4_1: true, D_Q5_0: true,
	D_Q5_1: true, D_Q8_0: true, D_Q2_K: true, D_Q3_K: true, D_Q4_K: true,
	D_Q5_K: true, D_Q6_K: true, D_S4_Q16_0: true, D_S4_K8: true,
}

// NewS4Source validates the policy and that the plane is what `load` puts
// in memory.
func NewS4Source(src WeightSource, policy S4Policy) (S4Source, error) {
	if err := policy.Validate(); err != nil {
		return S4Source{}, err
	}
	l := policy.load()
	switch s := src.(type) {
	case F32Source:
		if l != "f32" && l != "native" {
			return S4Source{}, fmt.Errorf("s4: load=%s does not hold F32 planes (got a materialized F32 plane)", l)
		}
	case QuantView:
		if _, _, ok := geom(s.dtype); !ok {
			return S4Source{}, fmt.Errorf("s4: unsupported weight dtype id %d", uint32(s.dtype))
		}
		switch l {
		case "native":
		case "f32":
			if s.dtype != D_F32 {
				return S4Source{}, fmt.Errorf("s4: load=f32 requires F32 weights, got dtype id %d", uint32(s.dtype))
			}
		case "auto":
			return S4Source{}, fmt.Errorf("s4: load=auto must be resolved by the loader before a session")
		default:
			if s.dtype != s4LoadDtype[l] {
				return S4Source{}, fmt.Errorf("s4: load=%s requires weights converted at load (dtype id %d), got dtype id %d", l, uint32(s4LoadDtype[l]), uint32(s.dtype))
			}
		}
	default:
		return S4Source{}, fmt.Errorf("s4: unsupported weight source %T", src)
	}
	// read=native uses the weights as stored, so memory must hold a supported
	// format.
	if policy.Read == "native" {
		q, ok := src.(QuantView)
		if ok && !s4NativeDtypes[q.dtype] {
			if q.dtype == D_BF16 {
				return S4Source{}, fmt.Errorf("s4: read=native on bf16: bf16 is out of scope for S4; use read=f32 or another type")
			}
			return S4Source{}, fmt.Errorf("s4: read=native: dtype id %d is not a format S4 reads as stored", uint32(q.dtype))
		}
	}
	// A read type that differs from memory converts at every multiply. Codes
	// reads of unblocked F32 matrices need a row length that is a multiple of 32.
	if policy.Read == "c4" || policy.Read == "c8" || policy.Read == "c16" {
		if src.Cols()%32 != 0 {
			return S4Source{}, fmt.Errorf("s4: read=%s needs rows in whole blocks of 32, got %d columns", policy.Read, src.Cols())
		}
	}
	// A float read feeding integer products encodes in blocks of 32 and cannot
	// yet handle a shorter final block, so it is refused.
	if s4IsInt(policy.Products) {
		read := policy.Read
		if read == "native" {
			read = s4MemKind(src)
		}
		if (read == "f32" || read == "f16") && src.Cols()%32 != 0 {
			return S4Source{}, fmt.Errorf("s4: %s read with integer products needs rows in whole blocks of 32 (got %d columns; shorter final blocks are not supported)", policy.Read, src.Cols())
		}
	}
	s := S4Source{src: src, policy: policy}
	s.plan = s4Resolve(policy, s4MemKind(src))
	return s, nil
}

func (s S4Source) Rows() int { return s.src.Rows() }
func (s S4Source) Cols() int { return s.src.Cols() }

// GEMVS4 computes y = A·x, by an optimised path when one serves the
// combination and otherwise by the reference. Both give the same bits.
func GEMVS4(p *Pool, src WeightSource, x, y *Tensor, policy S4Policy) error {
	return GEMVS4WithEpilogue(p, src, x, y, policy, 1, nil)
}

// GEMVS4WithEpilogue is GEMVS4 that also calls epilogue(start, end) for each
// chunk of rows, on the chunk's own worker, after writing them. Chunk
// boundaries are multiples of align. The epilogue must read and write only
// rows [start, end) of its operands. Batches are not supported.
func GEMVS4WithEpilogue(p *Pool, src WeightSource, x, y *Tensor, policy S4Policy, align int, epilogue func(start, end int)) error {
	if epilogue != nil && !(len(x.Dims) == 1 && len(y.Dims) == 1) {
		return fmt.Errorf("s4: GEMVS4WithEpilogue needs rank-1 x and y (batch loops through its own sections)")
	}
	s, err := NewS4Source(src, policy)
	if err != nil {
		return err
	}
	if len(x.Dims) != 1 || len(y.Dims) != 1 || x.Numel() != s.Cols() || y.Numel() != s.Rows() {
		return fmt.Errorf("s4: GEMV shape mismatch: A=%dx%d x=%v y=%v", s.Rows(), s.Cols(), x.Dims, y.Dims)
	}
	return s4RunEp(p, s, x.Data, y.Data, 1, align, epilogue)
}

// GEMVS4Multi computes ys[i] = srcs[i]·x for matrices sharing the input, in
// one parallel section and encoding the activations once. The results are
// those of GEMVS4. If a matrix has no optimised path, each runs separately.
func GEMVS4Multi(p *Pool, srcs []WeightSource, x *Tensor, ys []*Tensor, policy S4Policy) error {
	return GEMVS4MultiWithEpilogue(p, srcs, x, ys, policy, 1, nil)
}

// GEMVS4MultiWithEpilogue is GEMVS4Multi with an epilogue over the merged row
// space: matrix i's rows are [offs[i], offs[i+1]). Chunk boundaries are
// multiples of align, so with every row count a multiple of align each
// matrix's part of a chunk is whole blocks. The epilogue must be row-local in
// every operand, since other chunks run concurrently.
func GEMVS4MultiWithEpilogue(p *Pool, srcs []WeightSource, x *Tensor, ys []*Tensor, policy S4Policy, align int, epilogue func(start, end int)) error {
	if len(srcs) != len(ys) {
		return fmt.Errorf("s4: GEMVS4Multi: %d matrices but %d outputs", len(srcs), len(ys))
	}
	ss := make([]S4Source, len(srcs))
	ks := make([]*s4Path, len(srcs))
	sequential := false
	for i, src := range srcs {
		s, err := NewS4Source(src, policy)
		if err != nil {
			return err
		}
		y := ys[i]
		if len(x.Dims) != 1 || len(y.Dims) != 1 || x.Numel() != s.Cols() || y.Numel() != s.Rows() {
			return fmt.Errorf("s4: GEMV shape mismatch: A=%dx%d x=%v y=%v", s.Rows(), s.Cols(), x.Dims, y.Dims)
		}
		ss[i], ks[i] = s, s4Select(s)
		sequential = sequential || ks[i] == nil
	}
	if sequential {
		for i, s := range ss {
			if err := s4Run(p, s, x.Data, ys[i].Data, 1); err != nil {
				return err
			}
		}
		if epilogue != nil {
			// The epilogue covers the merged row space, so its range is the sum of all
			// the row counts.
			total := 0
			for _, s := range ss {
				total += s.Rows()
			}
			epilogue(0, total)
		}
		return nil
	}
	memo := &s4ActMemo{}
	jobs := make([]*s4Job, len(ss))
	offs := make([]int, len(ss)+1)
	for i, s := range ss {
		s.memo = memo
		job, err := ks[i].prep(p, s, x.Data, ys[i].Data, 1, i*4)
		if err != nil {
			return err
		}
		jobs[i], offs[i+1] = job, offs[i]+s.Rows()
	}
	p.RangeAlign(offs[len(ss)], align, func(start, end int) {
		for i, job := range jobs {
			if a, b := max(start, offs[i]), min(end, offs[i+1]); a < b {
				job.rows(a-offs[i], b-offs[i])
			}
		}
		if epilogue != nil {
			epilogue(start, end)
		}
	})
	for _, job := range jobs {
		if err := job.errs.get(); err != nil {
			return err
		}
	}
	return nil
}

// GEMVS4Paired computes two same-shaped products of one input in one section:
// chunk [a, b) computes rows [a, b) of both outputs, then calls epilogue(a,
// b), which may therefore read and write both.
func GEMVS4Paired(p *Pool, srcA, srcB WeightSource, x *Tensor, yA, yB *Tensor, policy S4Policy, align int, epilogue func(start, end int)) error {
	sA, err := NewS4Source(srcA, policy)
	if err != nil {
		return err
	}
	sB, err := NewS4Source(srcB, policy)
	if err != nil {
		return err
	}
	xn := len(x.Dims) == 1 && x.Numel() == sA.Cols() && x.Numel() == sB.Cols()
	same := len(yA.Dims) == 1 && len(yB.Dims) == 1
	if !xn || !same || yA.Numel() != sA.Rows() || yB.Numel() != sB.Rows() || sA.Rows() != sB.Rows() {
		return fmt.Errorf("s4: GEMVS4Paired shape mismatch: A=%dx%d B=%dx%d x=%v yA=%v yB=%v",
			sA.Rows(), sA.Cols(), sB.Rows(), sB.Cols(), x.Dims, yA.Dims, yB.Dims)
	}
	kA, kB := s4Select(sA), s4Select(sB)
	if kA == nil || kB == nil {
		// Without an optimised path for both, they run one after the other.
		if err := s4Run(p, sA, x.Data, yA.Data, 1); err != nil {
			return err
		}
		if err := s4Run(p, sB, x.Data, yB.Data, 1); err != nil {
			return err
		}
		if epilogue != nil {
			epilogue(0, sA.Rows())
		}
		return nil
	}
	memo := &s4ActMemo{}
	sA.memo, sB.memo = memo, memo
	jobA, err := kA.prep(p, sA, x.Data, yA.Data, 1, 0)
	if err != nil {
		return err
	}
	jobB, err := kB.prep(p, sB, x.Data, yB.Data, 1, 4)
	if err != nil {
		return err
	}
	p.RangeAlign(sA.Rows(), align, func(start, end int) {
		jobA.rows(start, end)
		jobB.rows(start, end)
		if epilogue != nil {
			epilogue(start, end)
		}
	})
	if err := jobA.errs.get(); err != nil {
		return err
	}
	return jobB.errs.get()
}

// GEMMS4 runs the batched product (y is [features][batch]).
func GEMMS4(p *Pool, src WeightSource, x, y *Tensor, policy S4Policy) error {
	s, err := NewS4Source(src, policy)
	if err != nil {
		return err
	}
	if len(x.Dims) != 2 || len(y.Dims) != 2 || x.Dims[1] != s.Cols() || y.Dims[0] != s.Rows() || y.Dims[1] != x.Dims[0] {
		return fmt.Errorf("s4: GEMM shape mismatch: A=%dx%d x=%v y=%v", s.Rows(), s.Cols(), x.Dims, y.Dims)
	}
	return s4Run(p, s, x.Data, y.Data, x.Dims[0])
}
