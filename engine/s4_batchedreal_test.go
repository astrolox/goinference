package engine

import (
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"sort"
	"testing"

	"github.com/astrolox/goinference/model"
	"github.com/astrolox/goinference/tensor"
)

// TestS4BatchedRealMatrices compares the fast paths with the reference, bit
// for bit, on every matrix of real files that a fast path serves, at batch 1,
// 3 and 5. Several files are used so that every stored format meets real
// bytes; the log lists the matrices checked per format. An absent file skips
// its subtest.
func TestS4BatchedRealMatrices(t *testing.T) {
	if testing.Short() {
		t.Skip("slow: real-model matrices")
	}
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	hub := filepath.Join(home, ".cache", "huggingface", "hub")
	snap := func(repo, file string) string {
		m, _ := filepath.Glob(filepath.Join(hub, "models--unsloth--"+repo, "snapshots", "*", file))
		if len(m) == 0 {
			return ""
		}
		return m[0]
	}
	for _, f := range []struct{ name, path string }{
		{"SmolLM2-135M-Q4_K_M", filepath.Join(home, "models", "bartowski--SmolLM2-135M-Instruct-Q4_K_M.gguf")},
		{"SmolLM2-360M-Q5_K_M", snap("SmolLM2-360M-Instruct-GGUF", "SmolLM2-360M-Instruct-Q5_K_M.gguf")},
		{"SmolLM2-1.7B-Q5_K_M", snap("SmolLM2-1.7B-Instruct-GGUF", "SmolLM2-1.7B-Instruct-Q5_K_M.gguf")},
		{"SmolLM2-1.7B-Q3_K_M", snap("SmolLM2-1.7B-Instruct-GGUF", "SmolLM2-1.7B-Instruct-Q3_K_M.gguf")},
		{"SmolLM2-1.7B-Q2_K", snap("SmolLM2-1.7B-Instruct-GGUF", "SmolLM2-1.7B-Instruct-Q2_K.gguf")},
	} {
		t.Run(f.name, func(t *testing.T) {
			if f.path == "" {
				t.Skip("checkpoint missing from the Hugging Face cache")
			}
			if _, err := os.Stat(f.path); err != nil {
				t.Skipf("checkpoint missing: %v", err)
			}
			s4BatchedRealFile(t, f.path)
		})
	}
}

func s4BatchedRealFile(t *testing.T, file string) {
	w, err := (model.GGUFLoader{LoadAs: model.LoadNative}).Load([]string{file})
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	p, err := tensor.NewPool(4)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	pol := s4NativeReadPolicy("native", "")
	refPol := pol.WithReference()
	rng := rand.New(rand.NewPCG(91, 2))
	names := []string{"OutProj", "TokEmb"}
	for l := 0; l < w.Config.NumLayers; l++ {
		for _, pat := range []string{"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_down", "ffn_up"} {
			names = append(names, fmt.Sprintf("blk.%d.%s.weight", l, pat))
		}
	}
	checked := map[string]int{} // dtype → matrices a fast path served
	notServed := map[string]int{}
	total := 0
	for _, name := range names {
		t0, ok := w.Tensor(name)
		if !ok {
			continue
		}
		src, err := w.Source(name)
		if err != nil {
			t.Fatal(err)
		}
		s, err := tensor.NewS4Source(src, pol)
		if err != nil {
			t.Fatal(err)
		}
		dt := fmt.Sprint(t0.Dtype)
		// only matrices a fast path serves: otherwise both legs run the
		// reference and the comparison is vacuous
		if tensor.S4PathReport(src, pol) == "path=reference (pure software; every box stored in its real width)" {
			notServed[dt]++
			continue
		}
		cols := s.Cols()
		rows := s.Rows()
		// 1: the single-row kernels; 3: below a four-row group; 5: one four-row
		// group and a remainder row
		for _, batch := range []int{1, 3, 5} {
			x := make([]float32, batch*cols)
			for i := range x {
				x[i] = float32(rng.NormFloat64())
				if i%41 == 0 {
					x[i] = 0
				}
			}
			xt, err := tensor.NewTensorFrom(x, batch, cols)
			if err != nil {
				t.Fatal(err)
			}
			yFast := make([]float32, rows*batch)
			ytFast, err := tensor.NewTensorFrom(yFast, rows, batch)
			if err != nil {
				t.Fatal(err)
			}
			if err := tensor.GEMMS4(p, src, xt, ytFast, pol); err != nil {
				t.Fatalf("%s (%s, %d bytes, %s) b%d: %v", name, dt, len(t0.Data), tensor.S4PathReport(src, pol), batch, err)
			}
			yRef := make([]float32, rows*batch)
			ytRef, err := tensor.NewTensorFrom(yRef, rows, batch)
			if err != nil {
				t.Fatal(err)
			}
			if err := tensor.GEMMS4(p, src, xt, ytRef, refPol); err != nil {
				t.Fatalf("%s (%s) b%d: reference: %v", name, dt, batch, err)
			}
			for i := range yFast {
				if yFast[i] != yRef[i] {
					t.Fatalf("%s (%s) %dx%d b%d: yFast[%d] = %v, reference %v", name, dt, rows, cols, batch, i, yFast[i], yRef[i])
				}
			}
		}
		checked[dt]++
		total++
	}
	if total == 0 {
		t.Fatal("no matrix was served by a fast path")
	}
	summary := func(m map[string]int) string {
		keys := make([]string, 0, len(m))
		for k := range m {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		out := ""
		for _, k := range keys {
			out += fmt.Sprintf(" %s×%d", k, m[k])
		}
		return out
	}
	t.Logf("%d served matrices bit-identical at batch 1, 3 and 5 —%s; reference-served (not compared):%s",
		total, summary(checked), summary(notServed))
}
