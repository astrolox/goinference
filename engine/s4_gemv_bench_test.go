package engine

import (
	"fmt"
	"os"
	"testing"

	"github.com/astrolox/goinference/model"
	"github.com/astrolox/goinference/tensor"
)

// BenchmarkGEMVCeiling measures matrix-vector throughput on a real Q4_K_M
// file (GOINFERENCE_S4_Q4_GGUF), in GB/s of weights read, to compare with
// memory bandwidth.
//
// Each matrix family runs two ways:
//   - "one": one layer's matrix repeatedly, so it may be read from cache.
//   - "all": every layer's matrix in turn, as decode reads them.
func BenchmarkGEMVCeiling(b *testing.B) {
	path := os.Getenv("GOINFERENCE_S4_Q4_GGUF")
	if path == "" {
		b.Skip("set GOINFERENCE_S4_Q4_GGUF")
	}
	const threads = 8
	p, err := tensor.NewPool(threads)
	if err != nil {
		b.Fatal(err)
	}
	defer p.Close()

	type family struct{ name, pattern string }
	families := []family{
		{"ffn_gate", "blk.%d.ffn_gate.weight"},
		{"ffn_down", "blk.%d.ffn_down.weight"},
		{"attn_q", "blk.%d.attn_q.weight"},
		{"output", "OutProj"},
	}
	type planes struct {
		srcs  []tensor.WeightSource
		bytes []int64
	}
	collect := func(w *model.Weights, f family) planes {
		var out planes
		for l := 0; ; l++ {
			name := f.pattern
			if f.name != "output" {
				name = fmt.Sprintf(f.pattern, l)
			}
			t, ok := w.Tensor(name)
			if !ok && f.name == "output" {
				t, ok = w.Tensor("TokEmb") // tied embeddings
				name = "TokEmb"
			}
			if !ok {
				break
			}
			src, err := w.Source(name)
			if err != nil {
				b.Fatal(err)
			}
			out.srcs = append(out.srcs, src)
			out.bytes = append(out.bytes, int64(len(t.Data)))
			if f.name == "output" {
				break
			}
		}
		return out
	}
	type gemvPath struct {
		name string
		load model.Load
		pol  tensor.S4Policy
	}
	s4 := func(read, products string, load string) tensor.S4Policy {
		return tensor.S4Policy{Load: load, Read: read, Products: products, Accumulator: "i32", Output: "f32",
			Rounding: tensor.RoundNearestEven, Overflow: tensor.OverflowSaturate, Order: tensor.OrderElement}
	}
	paths := []gemvPath{
		{"c4-i16-i32", model.LoadC4, s4("c4", "i16", "c4")},
		{"c8-i16-i32", model.LoadC8, s4("c8", "i16", "c8")},
		// The native path reads the file's own formats. Every path's load runs
		// before the -bench filter applies, so isolate one path for a clean profile.
		{"native-i16-i32", model.LoadNative, s4("native", "i16", "native")},
	}
	for _, pa := range paths {
		w, err := (model.GGUFLoader{LoadAs: pa.load}).Load([]string{path})
		if err != nil {
			b.Fatal(err)
		}
		for _, f := range families {
			pl := collect(w, f)
			if len(pl.srcs) == 0 {
				continue
			}
			cols, rows := pl.srcs[0].Cols(), pl.srcs[0].Rows()
			x, _ := tensor.NewTensor(cols)
			for i := range x.Data {
				x.Data[i] = float32(i%31-15) / 19
			}
			y, _ := tensor.NewTensor(rows)
			call := func(src tensor.WeightSource) error {
				return tensor.GEMVS4(p, src, x, y, pa.pol)
			}
			dt := pl.srcs[0].(tensor.QuantView).Dtype()
			for _, mode := range []string{"one", "all"} {
				n := 1
				if mode == "all" {
					if len(pl.srcs) == 1 {
						continue
					}
					n = len(pl.srcs)
				}
				var total int64
				for i := 0; i < n; i++ {
					total += pl.bytes[i]
				}
				name := fmt.Sprintf("%s/%s_%dx%d_%s/%s_x%d_%.1fMB_th%d", pa.name, f.name, rows, cols, gemvDtypeName(dt), mode, n, float64(total)/1e6, threads)
				b.Run(name, func(b *testing.B) {
					for i := 0; i < n; i++ { // warm the pages
						if err := call(pl.srcs[i]); err != nil {
							b.Fatal(err)
						}
					}
					b.ResetTimer()
					for it := 0; it < b.N; it++ {
						for i := 0; i < n; i++ {
							if err := call(pl.srcs[i]); err != nil {
								b.Fatal(err)
							}
						}
					}
					sec := b.Elapsed().Seconds()
					b.ReportMetric(float64(total)*float64(b.N)/sec/1e9, "GB/s")
					b.ReportMetric(sec/float64(b.N*n)*1e6, "µs/call")
				})
			}
		}
		w.Close()
	}
}

func gemvDtypeName(dt tensor.Dtype) string {
	switch dt {
	case tensor.D_Q4_0:
		return "q4_0"
	case tensor.D_Q8_0:
		return "q8_0"
	case tensor.D_Q4_K:
		return "q4_K"
	case tensor.D_Q5_0:
		return "q5_0"
	case tensor.D_Q6_K:
		return "q6_K"
	}
	return fmt.Sprintf("dtype%d", uint32(dt))
}
