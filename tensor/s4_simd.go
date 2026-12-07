package tensor

import (
	"math"
	"simd"
)

// The portable-simd S4 path, for any architecture Go's `simd` package
// supports. It uses the reference's Read step, runs Multiply and Accumulate
// in vector lanes and the rest in the shared tail.
//
// The portable package cannot convert between widths, so codes widen to int32
// in a scalar pass; int32 products are exact for every code type. Block sums
// accumulate in int32 lanes when they cannot overflow there. Float reads
// multiply in F32 lanes, and F64 products are computed per element.
//
// It serves codes reads whose block sums are exact and float reads (f32 or
// f16), for any memory and order, with ties to even.

func init() { s4Register(50, s4ServeSIMD) }

func s4ServeSIMD(s S4Source) *s4Path {
	p := s.policy
	if !s4FastRounding(p) {
		return nil
	}
	mem := s4MemKind(s.src)
	read := "read: no conversion (memory holds " + s.plan.read + ")"
	if mem != s.plan.read {
		read = "read: reference wires from " + mem + " to " + s.plan.read + " per row"
	}
	// The branch follows the resolved read kind.
	if s4IsCodes(s.plan.read) {
		// The codes kernel needs integer products and accumulator, and activations
		// coded in blocks of 32, since it pairs each block sum with that block's
		// scale.
		if !s4ExactCodes(s.plan.wMult, s.plan.xMult, p) || !s4IsInt(p.Products) || !s4IsInt(p.Accumulator) || !s4IsCodes(s.plan.act) {
			return nil
		}
		return &s4Path{name: "simd", fused: read + "; multiply+accumulate in i32 lanes; scale+total",
			arith: s4ArithNote("products", s4KindOf(p.Products), "i32") + "; " + s4ArithNote("accumulator", s4KindOf(p.Accumulator), "i64") + "; scale " + map[bool]string{true: "f64", false: "f32"}[s.plan.wMult == "c16"] + ": native; " + s4ArithNote("output", s4KindOf(p.Output), ""),
			prep:  s4SIMDGEMMCodes}
	}
	// The float kernel needs float products and accumulator, and float operands,
	// since it does not decode codes.
	plan := s.plan
	if s4IsInt(p.Products) || s4IsInt(p.Accumulator) ||
		(plan.read != "f32" && plan.read != "f16") ||
		(plan.act != "f32" && plan.act != "f16") {
		return nil
	}
	return &s4Path{name: "simd", fused: read + "; multiply in F32 lanes; accumulate+total",
		arith: s4ArithNote("products", s4KindOf(p.Products), "") + "; " + s4ArithNote("accumulator", s4KindOf(p.Accumulator), "") + "; " + s4ArithNote("output", s4KindOf(p.Output), ""),
		prep:  s4SIMDGEMMFloat}
}

// s4CodesI32 widens an operand's codes to int32.
func s4CodesI32(o *s4Operand, dst []int32) {
	switch o.kind {
	case "c8":
		for i, c := range o.c8 {
			dst[i] = int32(c)
		}
	case "c16":
		for i, c := range o.c16 {
			dst[i] = int32(c)
		}
	default:
		for i := range dst {
			dst[i] = int32(o.code(i))
		}
	}
}

func s4SIMDGEMMCodes(p *Pool, s S4Source, x, y []float32, batch int, tag int) (*s4Job, error) {
	acts, err := s4ActRows(s, x, batch)
	if err != nil {
		return nil, err
	}
	pol := s.policy
	n := s.Cols()
	nb := n / 32
	aq := make([]int32, batch*n)
	xs := make([]float32, batch*nb)
	for j, a := range acts {
		s4CodesI32(a, aq[j*n:(j+1)*n])
		a.scalesF32(xs[j*nb : (j+1)*nb])
	}
	lo, hi, clamp := s4ProductClamp(s.plan.wMult, s.plan.xMult, pol)
	pmax := min(s4WeightCodeMax[s.plan.wMult]*s4ActCodeMax[s.plan.xMult], -lo)
	L := simd.BroadcastInt32s(0).Len()
	inLanes := 32%L == 0 && int64(32/L)*pmax <= math.MaxInt32
	t := newS4Tail(pol, s.plan.wMult)
	nan := newS4NaNRows(s, x, batch)
	var errs s4Errs
	job := &s4Job{errs: &errs}
	job.rows = func(start, end int) {
		w := newS4Operand(s.plan.read, n, false)
		tmp := make([]float32, n)
		wq := make([]int32, n)
		sums := make([]int64, batch*nb)
		ws := make([]float32, nb)
		lanes := make([]int32, max(L, 32))
		lov, hiv := simd.BroadcastInt32s(int32(max(lo, math.MinInt32))), simd.BroadcastInt32s(int32(min(hi, math.MaxInt32)))
		for r := start; r < end; r++ {
			if err := s4ReadWeights(w, s.src, r, tmp, false); err != nil {
				errs.set(r, err)
				return
			}
			s4CodesI32(w, wq)
			w.scalesF32(ws)
			for j := 0; j < batch; j++ {
				q := aq[j*n:][:n]
				for b := 0; b < nb; b++ {
					var sum int64
					if inLanes {
						var acc simd.Int32s
						for i := b * 32; i < b*32+32; i += L {
							prod := simd.LoadInt32s(wq[i:]).Mul(simd.LoadInt32s(q[i:]))
							if clamp {
								prod = prod.Max(lov).Min(hiv)
							}
							acc = acc.Add(prod)
						}
						acc.Store(lanes)
						for _, v := range lanes[:L] {
							sum += int64(v)
						}
					} else {
						for i := b * 32; i < b*32+32; {
							prod, k := simd.LoadInt32sPart(wq[i : b*32+32])
							qv, _ := simd.LoadInt32sPart(q[i : b*32+32])
							prod = prod.Mul(qv)
							if clamp {
								prod = prod.Max(lov).Min(hiv)
							}
							prod.Store(lanes)
							for _, v := range lanes[:k] {
								sum += int64(v)
							}
							i += k
						}
					}
					sums[j*nb+b] = sum
				}
				y[r*batch+j] = t.codes(sums[j*nb:(j+1)*nb], ws, xs[j*nb:(j+1)*nb])
			}
			if err := nan.fix(r, y); err != nil {
				errs.set(r, err)
				return
			}
		}
	}
	return job, nil
}

// s4FloatsF32 returns a float operand's values as F32 (exact for f16).
func s4FloatsF32(o *s4Operand, dst []float32) []float32 {
	if o.kind == "f32" {
		return o.f32
	}
	for i, h := range o.f16 {
		dst[i] = F16ToF32(h)
	}
	return dst
}

func s4SIMDGEMMFloat(p *Pool, s S4Source, x, y []float32, batch int, tag int) (*s4Job, error) {
	acts, err := s4ActRows(s, x, batch)
	if err != nil {
		return nil, err
	}
	pol := s.policy
	n := s.Cols()
	kp := s4KindOf(pol.Products)
	av := make([]float32, batch*n)
	for j, a := range acts {
		copy(av[j*n:(j+1)*n], s4FloatsF32(a, av[j*n:(j+1)*n]))
		if kp == kF16 && s.plan.act == "f32" {
			for i := j * n; i < (j+1)*n; i++ {
				av[i] = s4F16RNE(av[i]) // the wire from f32 activations into the f16 products box
			}
		}
	}
	t := newS4Tail(pol, s.plan.wMult)
	L := simd.BroadcastFloat32s(0).Len()
	nan := newS4NaNRows(s, x, batch)
	var errs s4Errs
	job := &s4Job{errs: &errs}
	job.rows = func(start, end int) {
		w := newS4Operand(s.plan.read, n, false)
		tmp := make([]float32, n)
		wbuf := make([]float32, n)
		prods := make([]float32, n)
		prods64 := make([]float64, n)
		lanes := make([]float32, L)
		for r := start; r < end; r++ {
			if err := s4ReadWeights(w, s.src, r, tmp, false); err != nil {
				errs.set(r, err)
				return
			}
			wv := s4FloatsF32(w, wbuf)
			if kp == kF16 && s.plan.read == "f32" {
				if &wv[0] != &wbuf[0] {
					copy(wbuf, wv)
					wv = wbuf
				}
				for i, v := range wv {
					wv[i] = s4F16RNE(v)
				}
			}
			for j := 0; j < batch; j++ {
				act := av[j*n:][:n]
				if kp == kF64 {
					for i := range prods64 {
						prods64[i] = float64(wv[i]) * float64(act[i])
					}
					y[r*batch+j] = t.float64s(prods64)
					continue
				}
				i := 0
				if t.lanes && t.ka == kF32 && kp == kF32 && L == 8 {
					var acc simd.Float32s
					for ; i+L <= n; i += L {
						acc = acc.Add(simd.LoadFloat32s(wv[i:]).Mul(simd.LoadFloat32s(act[i:])))
					}
					acc.Store(lanes)
					for ; i < n; i++ {
						lanes[i%8] += float32(wv[i] * act[i])
					}
					v := lanes
					sum := ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]))
					y[r*batch+j] = t.out(float64(sum), kF32)
					continue
				}
				for ; i+L <= n; i += L {
					simd.LoadFloat32s(wv[i:]).Mul(simd.LoadFloat32s(act[i:])).Store(prods[i:])
				}
				for ; i < n; i++ {
					prods[i] = float32(wv[i] * act[i])
				}
				if kp == kF16 {
					for i, v := range prods {
						prods[i] = s4F16RNE(v)
					}
				}
				y[r*batch+j] = t.float(prods)
			}
			if err := nan.fix(r, y); err != nil {
				errs.set(r, err)
				return
			}
		}
	}
	return job, nil
}
