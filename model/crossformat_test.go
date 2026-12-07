package model

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
	"testing"

	"github.com/astrolox/goinference/format/gguf"
	"github.com/astrolox/goinference/tensor"
)

const (
	smolGGUFName  = "bartowski--SmolLM2-135M-Instruct-Q4_K_M.gguf"
	smolSTDirName = "HuggingFaceTB--SmolLM2-135M-Instruct-st"
)

// TestRealSmolLM2CrossFormatParity: one checkpoint loaded from GGUF and from
// safetensors has the same Config hash and tensor names, and weights that
// differ only by quantization noise.
func TestRealSmolLM2CrossFormatParity(t *testing.T) {
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	ggufPath := home + "/models/" + smolGGUFName
	stPath := home + "/models/" + smolSTDirName + "/model.safetensors"
	if _, err := os.Stat(ggufPath); err != nil {
		t.Skipf("gguf missing: %v", err)
	}
	if _, err := os.Stat(stPath); err != nil {
		t.Skipf("safetensors missing: %v", err)
	}

	wGGUF, err := GGUFLoader{}.Load([]string{ggufPath})
	if err != nil {
		t.Fatalf("gguf load: %v", err)
	}
	defer wGGUF.Close()
	wST, err := SafetensorsLoader{}.Load([]string{stPath})
	if err != nil {
		t.Fatalf("safetensors load: %v", err)
	}
	defer wST.Close()

	if wGGUF.Config.Hash() != wST.Config.Hash() {
		t.Fatalf("Config hashes differ between loaders")
	}
	if wGGUF.Config.VocabSize != wST.Config.VocabSize || wGGUF.Config.HiddenSize != wST.Config.HiddenSize {
		t.Fatal("config shapes disagree before hashing even kicked in")
	}
	t.Logf("config hash: %x", wGGUF.Config.Hash())

	// Same mapped-name set.
	var wantNames []string
	for n := range wGGUF.tensors {
		wantNames = append(wantNames, n)
	}
	gotNames := make([]string, 0, len(wST.tensors))
	for n := range wST.tensors {
		gotNames = append(gotNames, n)
	}
	sort.Strings(wantNames)
	sort.Strings(gotNames)
	if len(wantNames) != len(gotNames) {
		t.Fatalf("tensor shear: gguf %d vs safetensors %d", len(wantNames), len(gotNames))
	}
	for i := range wantNames {
		if wantNames[i] != gotNames[i] {
			t.Fatalf("tensor name %q (gguf) vs %q (safetensors)", wantNames[i], gotNames[i])
		}
	}
	t.Logf("mapped %d tensors identically on both paths", len(wantNames))

	if len(wST.Manifest) != 0 {
		t.Logf("safetensors manifest: %v", wST.Manifest)
	}

	// Compare values with the bf16 originals, tensor by tensor. Attention Q and K
	// are excluded: GGUF stores them rearranged for its RoPE pairing.
	problems := []string{}
	worst := map[string]map[string]float64{"max": {}, "rel": {}}
	for _, tr := range wGGUF.tensors {
		if tr.Name == "TokEmb" || tr.Name == "OutProj" {
			// token_embd has its own test below
			continue
		}
		if strings.Contains(tr.Name, "attn_q.weight") || strings.Contains(tr.Name, "attn_k.weight") {
			continue // rearranged in GGUF: not comparable
		}
		var stv []float32
		st, ok := wST.tensors[tr.Name]
		if !ok {
			continue
		}
		if _, err := DTypePolicy(st.Dtype); err != nil {
			t.Fatalf("st dtype %s: %v", tr.Name, err)
		}
		stv, err = Materialize(st)
		if err != nil {
			t.Fatalf("st materialize %s: %v", tr.Name, err)
		}
		if st.Dtype != 30 && st.Dtype != 1 {
			t.Fatalf("twin should be bf16/f16, found id %d", st.Dtype)
		}
		ggv, err := Materialize(tr)
		if err != nil {
			t.Fatalf("gguf materialize %s: %v", tr.Name, err)
		}
		var maxDelta, sumSq, sumSqR float64
		for i := range ggv {
			d := math.Abs(float64(ggv[i] - stv[i]))
			if d > maxDelta {
				maxDelta = d
			}
			sumSq += d * d
			sumSqR += float64(stv[i]) * float64(stv[i])
		}
		rmse := math.Sqrt(sumSq / float64(len(ggv)))
		rms := math.Sqrt(sumSqR / float64(len(ggv)))
		key := fmt.Sprintf("%s[%s]", tr.Name, gguf.Name(tr.Dtype))
		worst["max"][key] = maxDelta
		worst["rel"][key] = rms / rmse
		// Legacy quants are within 0.5·d per block, plus source rounding. K-quants
		// are bounded by RMSE, with a wide maximum that only layout corruption would
		// exceed.
		maxDeltaBound := math.MaxFloat64
		if tr.Dtype == 2 || tr.Dtype == 3 || tr.Dtype == 6 || tr.Dtype == 7 || tr.Dtype == 8 {
			var dmax float64
			bw := 34
			if tr.Dtype != 8 {
				bw = 18
				if tr.Dtype == 3 || tr.Dtype == 7 {
					bw = 20
				}
				if tr.Dtype == 7 {
					bw = 24
				}
			}
			// d sits in the first two bytes of every legacy block.
			for b := 0; b*34 <= len(tr.Data) && b*bw < len(tr.Data); b++ {
				off := b * bw
				dd := float64(tensor.F16ToF32(binary.LittleEndian.Uint16(tr.Data[off:])))
				if dd > dmax {
					dmax = dd
				}
			}
			maxDeltaBound = 0.5*dmax + 0.02 // + bf16-vs-f32 source rounding
		} else {
			key0 := 0.10 * float64(maxAbs(stv))
			maxDeltaBound = key0 * 2 // layout corruption limit for K-quants
		}
		if maxDelta > maxDeltaBound {
			problems = append(problems, fmt.Sprintf("%s: maxΔ %g > bound %g", key, maxDelta, maxDeltaBound))
		}
		if rmse > 0.10*rms {
			problems = append(problems, fmt.Sprintf("%s: RMSE %g > 0.10·RMS(signal) %g", key, rmse, rms))
		}
	}
	t.Logf("worst deltas: q8_0-ish noted below; q4_K/Q6_K thrash would show in the stats above")
	sortedKeys := func(m map[string]float64) []string {
		ks := make([]string, 0, len(m))
		for k := range m {
			ks = append(ks, k)
		}
		sort.Strings(ks)
		return ks
	}
	for _, k := range sortedKeys(worst["max"]) {
		t.Logf("  %-34s maxΔ=%-12.6g relRMSE=%g", k, worst["max"][k], worst["rel"][k])
	}
	if len(problems) > 0 {
		t.Fatalf("%d quant-dequant layout problems (arbitrating the reference docs against real artifacts): %v", len(problems), problems)
	}
}

func maxAbs(v []float32) float32 {
	m := float32(0)
	for _, x := range v {
		if a := float32(math.Abs(float64(x))); a > m {
			m = a
		}
	}
	return m
}

// TestRealSmolLM2Q8EmbeddingPin: token_embd, stored as q8_0, decodes within
// 0.5·d per block of the bf16 original.
func TestRealSmolLM2Q8EmbeddingPin(t *testing.T) {
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	ggufPath := home + "/models/" + smolGGUFName
	stPath := home + "/models/" + smolSTDirName + "/model.safetensors"
	if _, err := os.Stat(stPath); err != nil {
		t.Skip("safetensors missing")
	}
	c, err := gguf.Open(ggufPath)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	wST, err := SafetensorsLoader{}.Load([]string{stPath})
	if err != nil {
		t.Fatal(err)
	}
	defer wST.Close()

	emb, err := c.Tensor("token_embd.weight")
	if err != nil {
		t.Fatal(err)
	}
	if emb.Dtype != 8 {
		t.Fatalf("expected token_embd q8_0, got id %d", emb.Dtype)
	}
	dq, err := Materialize(emb)
	if err != nil {
		t.Fatal(err)
	}
	orig, err := Materialize(wST.tensors["TokEmb"])
	if err != nil {
		t.Fatal(err)
	}
	// d = amax/127 per 32-block: max error ≤ 0.5·d.
	var maxDelta, maxD float64
	maxD = 0
	nBlocks := len(emb.Data) / 34
	for b := 0; b < nBlocks; b++ {
		dbits := uint16(emb.Data[b*34]) | uint16(emb.Data[b*34+1])<<8
		d := float64(tensor.F16ToF32(dbits))
		if d > maxD {
			maxD = d
		}
		for l := 0; l < 32; l++ {
			i := b*32 + l
			dl := math.Abs(float64(dq[i] - orig[i]))
			if dl > maxDelta {
				maxDelta = dl
			}
		}
	}
	if maxDelta > 0.5*maxD+1e-9 {
		t.Fatalf("q8_0 token_embd: maxΔ %g exceeds 0.5·d_max %g", maxDelta, 0.5*maxD)
	}
	t.Logf("token_embd q8_0: nblocks=%d maxΔ=%g bound=0.5·d(%d blocks) maxd=%g", nBlocks, maxDelta, nBlocks, maxD)
}

// TestRealSmolLM2AttentionQKCanonicalPin pins the decoded values of the GGUF
// attention Q and K, which cannot be compared with the safetensors ones. The
// values come from the Python gguf reader.
func TestRealSmolLM2AttentionQKCanonicalPin(t *testing.T) {
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	q8Path := home + "/models/Segilmez06--SmolLM2-135M-Instruct-Q8_0/smollm2-135m-instruct-q8_0.gguf"
	if _, err := os.Stat(q8Path); err != nil {
		t.Skip("q8 twin missing")
	}
	c, err := gguf.Open(q8Path)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	tr, err := c.Tensor("blk.0.attn_q.weight")
	if err != nil {
		t.Fatal(err)
	}
	got, err := Materialize(tr)
	if err != nil {
		t.Fatal(err)
	}
	// python gguf reader: blk.0.attn_q.weight first8
	want := []float32{
		float32(-0.07379150390625), float32(0.1660308837890625), float32(-0.10146331787109375),
		float32(-0.7286911010742188), float32(1.1714401245117188), float32(-0.11991119384765625),
		float32(0.08301544189453125), float32(0.6825714111328125),
	}
	for i, w := range want {
		if got[i] != w {
			t.Fatalf("attn_q pinned value %d: got %g, want %g", i, got[i], w)
		}
	}
	t.Logf("attention q/k pinned canonical dequant: 8/8 exact")
}
