package engine

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/astrolox/goinference/model"
)

// Session-level benchmarks over a fixed workload: a fixed 64-token prompt,
// 128 greedy decode steps and the default thread count. Decode and prefill
// tok/s are measured separately, on a small model for quick iteration and a
// larger one.

const (
	benchDecodeSteps  = 128
	benchPromptTokens = 64
)

// benchModelPath resolves a checkpoint, skipping when it is absent.
func benchModelPath(b *testing.B, name string) string {
	b.Helper()
	home, err := os.UserHomeDir()
	if err != nil {
		b.Skip("no home dir")
	}
	p := filepath.Join(home, "models", name)
	if _, err := os.Stat(p); err != nil {
		b.Skipf("checkpoint %s not present", name)
	}
	return p
}

// benchPrompt is the fixed prompt, in TinyLlama's token ids.
var benchPrompt = []int32{
	1, 450, 7483, 310, 3444, 338, 3681, 29889,
	450, 4996, 17354, 1701, 29916, 12500, 29879, 975,
	278, 17366, 11203, 29889, 13062, 1045, 2719, 472,
	697, 9074, 7707, 287, 14496, 14227, 1039, 375,
	472, 3918, 12959, 29889, 26647, 11955, 1207, 263,
	17251, 17729, 29901, 2654, 21481, 865, 29872, 8007,
	645, 340, 7933, 7254, 1399, 5973, 5537, 300,
	29889, 24728, 1065, 27822, 12603, 267, 3250, 15050,
}

// benchPromptIDs returns the fixed prompt and logs its hash, so that a
// result can be tied to its workload.
func benchPromptIDs(b *testing.B) []int32 {
	b.Helper()
	ids := benchPrompt[:benchPromptTokens]
	sum := sha256.Sum256(encodeIDS(ids))
	b.Logf("pinned prompt ids sha256:%s (%d ids)", hex.EncodeToString(sum[:8]), len(ids))
	return ids
}

func encodeIDS(ids []int32) []byte {
	b := make([]byte, len(ids)*4)
	for i, id := range ids {
		b[i*4] = byte(id)
		b[i*4+1] = byte(id >> 8)
		b[i*4+2] = byte(id >> 16)
		b[i*4+3] = byte(id >> 24)
	}
	return b
}

// benchWorkload runs Prefill and benchDecodeSteps decodes on a fresh session
// per operation, so that every operation does identical work.
// GOINFERENCE_BENCH_THREADS overrides the thread count.
func benchWorkload(b *testing.B, w *model.Weights, prompt []int32) {
	b.Helper()
	getThreads := func() int {
		if v := os.Getenv("GOINFERENCE_BENCH_THREADS"); v != "" {
			var n int
			fmt.Sscanf(v, "%d", &n)
			return n
		}
		return 0
	}
	for i := 0; i < b.N; i++ {
		s, err := NewSession(w, Options{Threads: getThreads()})
		if err != nil {
			b.Fatal(err)
		}
		if err := s.Prefill(prompt); err != nil {
			b.Fatal(err)
		}
		for st := 0; st < benchDecodeSteps; st++ {
			if _, err := s.Decode(); err != nil {
				b.Fatalf("decode step %d: %v", st, err)
			}
		}
		s.Close()
	}
	nsPerOp := b.Elapsed().Nanoseconds() / int64(max(b.N, 1))
	b.ReportMetric(float64(benchDecodeSteps)*1e9/float64(nsPerOp), "tok/s")
}

// BenchmarkWorkload measures decode throughput through Prefill and Decode.
func BenchmarkWorkload(b *testing.B) {
	prompt := benchPromptIDs(b)
	for _, tier := range []struct {
		name, ckpt string
	}{
		{"smollm2_135m", "bartowski--SmolLM2-135M-Instruct-Q4_K_M.gguf"},
		{"tinyllama_1b", "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"},
	} {
		path := benchModelPath(b, tier.ckpt)
		w, err := (model.GGUFLoader{LoadAs: model.LoadNative}).Load([]string{path})
		if err != nil {
			b.Fatal(err)
		}
		b.Run(fmt.Sprintf("%s_th%d", tier.name, runtime.GOMAXPROCS(0)), func(b *testing.B) {
			benchWorkload(b, w, prompt)
		})
		w.Close()
	}
}

// BenchmarkPrefill measures prompt processing alone, in prompt tokens/s.
func BenchmarkPrefill(b *testing.B) {
	prompt := benchPromptIDs(b)
	for _, tier := range []struct {
		name, ckpt string
	}{
		{"smollm2_135m", "bartowski--SmolLM2-135M-Instruct-Q4_K_M.gguf"},
		{"tinyllama_1b", "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"},
	} {
		path := benchModelPath(b, tier.ckpt)
		w, err := (model.GGUFLoader{LoadAs: model.LoadNative}).Load([]string{path})
		if err != nil {
			b.Fatal(err)
		}
		b.Run(fmt.Sprintf("%s_th%d", tier.name, runtime.GOMAXPROCS(0)), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				s, err := NewSession(w, Options{})
				if err != nil {
					b.Fatal(err)
				}
				if err := s.Prefill(prompt); err != nil {
					b.Fatal(err)
				}
				s.Close()
			}
			nsPerOp := b.Elapsed().Nanoseconds() / int64(max(b.N, 1))
			b.ReportMetric(float64(benchPromptTokens-1)*1e9/float64(nsPerOp), "tok/s")
		})
		w.Close()
	}
}
