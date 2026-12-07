package engine

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/astrolox/goinference/conversion"
	"github.com/astrolox/goinference/format/gguf"
	"github.com/astrolox/goinference/model"
	"github.com/astrolox/goinference/tensor"
)

// s4RecordedPolicy returns a named policy of the logit recordings. Its c8 rows use an
// F32 activation scale (WithF32ActivationScale).
func s4RecordedPolicy(name string) tensor.S4Policy {
	p := tensor.S4Policy{Rounding: tensor.RoundNearestEven, Overflow: tensor.OverflowSaturate, Order: tensor.OrderElement, Output: "f32"}
	switch name {
	case "all-32", "f32-planar":
		p.Load, p.Read, p.Products, p.Accumulator = "native", "f32", "f32", "f32"
		if name == "f32-planar" {
			p.Load = "f32"
		}
	case "i8-i32", "i8-i16", "codes8-i8", "codes8-i16":
		p.Load, p.Read, p.Products, p.Accumulator = "native", "c8", "i8", "i32"
		if strings.HasPrefix(name, "codes8") {
			p.Load = "c8"
		}
		if strings.HasSuffix(name, "i16") {
			p.Products = "i16"
		}
		return p.WithF32ActivationScale()
	case "i16-i32":
		p.Load, p.Read, p.Products, p.Accumulator = "c16", "c16", "i32", "i64"
	default:
		panic("unknown recorded policy " + name)
	}
	return p
}

func TestS4LoadAndOfflineConversionAgree(t *testing.T) {
	path := raceFixture(t)
	w, err := (model.GGUFLoader{LoadAs: model.LoadC8}).Load([]string{path})
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	count, bytes := w.Conversion()
	if count == 0 || bytes == 0 {
		t.Fatal("no rank-two tensors converted")
	}
	dest := filepath.Join(t.TempDir(), "q8.gguf")
	if _, err := conversion.ConvertQ8_0(path, dest); err != nil {
		t.Fatal(err)
	}
	c, err := gguf.Open(dest)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	converted, err := (model.GGUFLoader{LoadAs: model.LoadNative}).Load([]string{dest})
	if err != nil {
		t.Fatal(err)
	}
	defer converted.Close()
	for _, name := range []string{"TokEmb", "OutProj", "blk.0.attn_q.weight", "blk.0.ffn_down.weight"} {
		loaded, ok := w.Tensor(name)
		if !ok {
			t.Fatalf("missing mapped tensor %s", name)
		}
		fromFile, ok := converted.Tensor(name)
		if !ok {
			t.Fatalf("converted file missing %s", name)
		}
		if loaded.Dtype != fromFile.Dtype || len(loaded.Data) != len(fromFile.Data) {
			t.Fatalf("%s shape/type mismatch", name)
		}
		for i, v := range loaded.Data {
			if v != fromFile.Data[i] {
				t.Fatalf("%s byte %d differs", name, i)
			}
		}
	}
	s, err := NewSession(w, Options{Policy: s4RecordedPolicy("codes8-i16"), Threads: 2})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.Prefill([]int32{3, 7}); err != nil {
		t.Fatal(err)
	}
}

func TestS4RealConvertedParity(t *testing.T) {
	path := os.Getenv("GOINFERENCE_S4_Q4_GGUF")
	if path == "" {
		t.Skip("set GOINFERENCE_S4_Q4_GGUF")
	}
	dest := filepath.Join(t.TempDir(), "converted.gguf")
	if _, err := conversion.ConvertQ8_0(path, dest); err != nil {
		t.Fatal(err)
	}
	resident, err := (model.GGUFLoader{LoadAs: model.LoadC8}).Load([]string{path})
	if err != nil {
		t.Fatal(err)
	}
	defer resident.Close()
	count, bytes := resident.Conversion()
	t.Logf("load converted %d tensors, %d allocated bytes", count, bytes)
	file, err := (model.GGUFLoader{LoadAs: model.LoadNative}).Load([]string{dest})
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	resident.Config.ContextLen = 64
	file.Config.ContextLen = 64
	var residentLogits []float32
	for _, entry := range []struct {
		label string
		w     *model.Weights
	}{{"load", resident}, {"file", file}} {
		label, w := entry.label, entry.w
		policy := s4RecordedPolicy("i8-i16")
		if label == "load" {
			policy = s4RecordedPolicy("codes8-i16")
		}
		s, err := NewSession(w, Options{Policy: policy, Threads: 4})
		if err != nil {
			t.Fatal(err)
		}
		if err := s.Prefill([]int32{1, 2}); err != nil {
			t.Fatal(err)
		}
		if _, err := s.Decode(); err != nil {
			t.Fatal(err)
		}
		got := append([]float32(nil), s.LastLogits()...)
		s.Close()
		if label == "load" {
			residentLogits = got
		} else {
			for i, v := range got {
				if math.Float32bits(v) != math.Float32bits(residentLogits[i]) {
					t.Fatalf("load vs offline logit[%d] = %g vs %g", i, residentLogits[i], v)
				}
			}
		}
	}
}

// TestS4MixedWeightsLoad: a file mixing Q4_K and Q6_K matrices runs both as
// stored and converted to c16.
func TestS4MixedWeightsLoad(t *testing.T) {
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	path := filepath.Join(home, "models", "bartowski--SmolLM2-135M-Instruct-Q4_K_M.gguf")
	if _, err := os.Stat(path); err != nil {
		t.Skipf("mixed checkpoint missing: %v", err)
	}
	native, err := (model.GGUFLoader{LoadAs: model.LoadNative}).Load([]string{path})
	if err != nil {
		t.Fatal(err)
	}
	defer native.Close()
	if !native.Mixed() {
		t.Fatal("Q4_K_M file not reported as mixed")
	}
	// The policy resolves per matrix, so a mixed file runs as stored.
	s, err := NewSession(native, Options{Policy: s4NativeReadPolicy("native", ""), Threads: 2})
	if err != nil {
		t.Fatalf("S4 on mixed native weights: %v", err)
	}
	l, err := s.Forward(1)
	if err != nil {
		t.Fatal(err)
	}
	if l[0] == 0 {
		t.Fatal("S4 on mixed native weights: zero first logit")
	}
	s.Close()
	conv, err := (model.GGUFLoader{LoadAs: model.LoadC16}).Load([]string{path})
	if err != nil {
		t.Fatal(err)
	}
	defer conv.Close()
	if conv.Mixed() {
		t.Fatal("c16 load still mixed")
	}
	s2, err := NewSession(conv, Options{Policy: s4RecordedPolicy("i16-i32"), Threads: 2})
	if err != nil {
		t.Fatalf("S4 on the c16-loaded mixed file: %v", err)
	}
	s2.Close()
}
