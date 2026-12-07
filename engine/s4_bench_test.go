package engine

import (
	"os"
	"strings"
	"testing"

	"github.com/astrolox/goinference/model"
	"github.com/astrolox/goinference/tensor"
)

// loadS4BenchWeights picks the loader by file family: a Q8_0 GGUF, or its
// unquantized safetensors twin. The second result reports whether the file
// carries integer weight codes.
func loadS4BenchWeights(path string, mode model.Load) (*model.Weights, bool, error) {
	if strings.HasSuffix(path, ".safetensors") {
		w, err := (model.SafetensorsLoader{LoadAs: mode}).Load([]string{path})
		return w, false, err
	}
	w, err := (model.GGUFLoader{LoadAs: mode}).Load([]string{path})
	return w, true, err
}

// s4BenchRow is one benchmark row: a policy and its load setting.
type s4BenchRow struct {
	short, load                 string
	read, products, accumulator string
	order                       string // "" is element
}

func (r s4BenchRow) name() string {
	n := r.short + "/load=" + r.load
	if r.order != "" {
		n += "/order=" + r.order
	}
	return n
}

func (r s4BenchRow) policy() tensor.S4Policy {
	return tensor.S4Policy{Load: r.load, Read: r.read, Products: r.products, Accumulator: r.accumulator, Output: "f32",
		Rounding: tensor.RoundNearestEven, Overflow: tensor.OverflowSaturate, Order: r.orderValue()}
}

func (r s4BenchRow) orderValue() string {
	if r.order == "" {
		return tensor.OrderElement
	}
	return r.order
}

// withLanes adds an order=lanes row after every row.
func withLanes(rows []s4BenchRow) []s4BenchRow {
	var out []s4BenchRow
	for _, r := range rows {
		l := r
		l.order = tensor.OrderLanes
		out = append(out, r, l)
	}
	return out
}

// BenchmarkS4Policies compares policies on equal work over one local model
// (GOINFERENCE_S4_Q8_GGUF: a Q8_0 GGUF, or its safetensors twin). Time
// includes session setup, a two-id prefill and eight decodes, but not
// loading.
func BenchmarkS4Policies(b *testing.B) {
	path := os.Getenv("GOINFERENCE_S4_Q8_GGUF")
	if path == "" {
		b.Skip("set GOINFERENCE_S4_Q8_GGUF")
	}
	run := func(b *testing.B, w *model.Weights, policy tensor.S4Policy) {
		for n := 0; n < b.N; n++ {
			s, err := NewSession(w, Options{Policy: policy, Threads: 8})
			if err != nil {
				b.Fatal(err)
			}
			if err := s.Prefill([]int32{1, 2}); err != nil {
				b.Fatal(err)
			}
			for i := 0; i < 8; i++ {
				if _, err := s.Decode(); err != nil {
					b.Fatal(err)
				}
			}
			s.Close()
		}
		b.ReportMetric(float64(8*b.N)/b.Elapsed().Seconds(), "amortized-tok/s")
	}
	for _, mode := range []model.Load{model.LoadNative, model.LoadF32, model.LoadF16, model.LoadC4, model.LoadC8, model.LoadC16} {
		w, hasCodes, err := loadS4BenchWeights(path, mode)
		if err != nil {
			b.Fatal(err)
		}
		w.Config.ContextLen = 64
		var rows []s4BenchRow
		switch mode {
		case model.LoadNative:
			rows = []s4BenchRow{{"f32", "native", "f32", "f32", "f32", ""}, {"f32-f16", "native", "f32", "f16", "f32", ""}}
			if hasCodes {
				rows = append(rows, s4BenchRow{"c8-i8-i32", "native", "c8", "i8", "i32", ""}, s4BenchRow{"c8-i16-i32", "native", "c8", "i16", "i32", ""})
			}
		case model.LoadF32:
			rows = []s4BenchRow{{"f32", "f32", "f32", "f32", "f32", ""}}
		case model.LoadF16:
			rows = []s4BenchRow{{"f16", "f16", "f16", "f32", "f32", ""}}
		case model.LoadC4:
			rows = []s4BenchRow{{"c4-i16-i32", "c4", "c4", "i16", "i32", ""}}
		case model.LoadC8:
			rows = []s4BenchRow{{"c8-i8-i32", "c8", "c8", "i8", "i32", ""}, {"c8-i16-i32", "c8", "c8", "i16", "i32", ""}}
		case model.LoadC16:
			rows = []s4BenchRow{{"c16-i32-i64", "c16", "c16", "i32", "i64", ""}}
		}
		if mode == model.LoadNative && w.Mixed() {
			rows = nil // no policy rows for a mixed file
		}
		for _, r := range withLanes(rows) {
			b.Run(r.name(), func(b *testing.B) { run(b, w, r.policy()) })
		}
		w.Close()
	}
}
