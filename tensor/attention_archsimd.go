package tensor

import "simd/archsimd"

func init() {
	if !archsimd.X86.AVX2() {
		return
	}
	attentionVHeadVec = attentionVHeadAVX2
}

// attentionVHeadAVX2 is attentionVHeadVec on 8-lane vectors: the lanes are
// output dimensions d, which are independent, so each lane runs its own
// ascending-j chain acc += p[j]·V[j][d] with the multiply and the add
// separate (no FMA), as the scalar loop's. Blocks of 32 floats keep four
// chains in flight. It handles headDim rounded down to a multiple of 32
// and returns that count; with rows == 0 it writes zeros.
func attentionVHeadAVX2(oh []float32, vcache []float32, kvOff, stride, rows int, p []float32) int {
	n := len(oh) &^ 31
	p = p[:rows]
	for d0 := 0; d0 < n; d0 += 32 {
		a0, a1 := archsimd.BroadcastFloat32x8(0), archsimd.BroadcastFloat32x8(0)
		a2, a3 := a0, a1
		for j, w := range p {
			wv := archsimd.BroadcastFloat32x8(w)
			v := vcache[j*stride+kvOff+d0:][:32]
			a0 = a0.Add(wv.Mul(archsimd.LoadFloat32x8(v[0:8])))
			a1 = a1.Add(wv.Mul(archsimd.LoadFloat32x8(v[8:16])))
			a2 = a2.Add(wv.Mul(archsimd.LoadFloat32x8(v[16:24])))
			a3 = a3.Add(wv.Mul(archsimd.LoadFloat32x8(v[24:32])))
		}
		a0.Store(oh[d0 : d0+8])
		a1.Store(oh[d0+8 : d0+16])
		a2.Store(oh[d0+16 : d0+24])
		a3.Store(oh[d0+24 : d0+32])
	}
	return n
}
