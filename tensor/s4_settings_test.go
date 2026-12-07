package tensor

import (
	"strings"
	"testing"
)

// The settings' values, defaults and short names.

func TestS4ShortNames(t *testing.T) {
	for _, tc := range []struct {
		p    S4Policy
		want string
	}{
		// Short names.
		{S4Policy{Read: "c8", Products: "i16", Accumulator: "i32", Output: "f32", Rounding: RoundNearestEven, Overflow: OverflowSaturate}, "c8-i16-i32"},
		{S4Policy{Read: "c4", Products: "i16", Accumulator: "i32", Output: "f32", Rounding: RoundNearestEven, Overflow: OverflowSaturate}, "c4-i16-i32"},
		{S4Policy{Read: "c4", Activations: "k8", Products: "i16", Accumulator: "i32", Output: "f32", Rounding: RoundNearestEven, Overflow: OverflowSaturate}, "c4:k8-i16-i32"},
		{S4Policy{Read: "native", Products: "i16", Accumulator: "i32", Output: "f32", Rounding: RoundNearestEven, Overflow: OverflowSaturate}, "native-i16-i32"},
		// read and activations agreeing, and the empty default, are not shown.
		{S4Policy{Read: "c4", Activations: "c4", Products: "i16", Accumulator: "i32", Output: "f32", Rounding: RoundNearestEven, Overflow: OverflowSaturate}, "c4-i16-i32"},
		{S4Policy{Read: "c4", Activations: "read", Products: "i16", Accumulator: "i32", Output: "f32", Rounding: RoundNearestEven, Overflow: OverflowSaturate}, "c4-i16-i32"},
		// An explicit matched is shown, though read=native defaults to it.
		{S4Policy{Read: "native", Activations: "matched", Products: "i16", Accumulator: "i32", Output: "f32", Rounding: RoundNearestEven, Overflow: OverflowSaturate}, "native:matched-i16-i32"},
		// Activations are independent of the read family.
		{S4Policy{Read: "c8", Activations: "f32", Products: "i16", Accumulator: "i32", Output: "f32", Rounding: RoundNearestEven, Overflow: OverflowSaturate}, "c8:f32-i16-i32"},
		// Cross-family combinations are valid; only trailing f32 segments drop.
		{S4Policy{Read: "f32", Products: "i16", Accumulator: "i32", Output: "f32", Rounding: RoundNearestEven, Overflow: OverflowSaturate}, "f32-i16-i32"},
		{S4Policy{Read: "c8", Products: "f32", Accumulator: "f32", Output: "f32", Rounding: RoundNearestEven, Overflow: OverflowSaturate}, "c8"},
		{S4Policy{Read: "f32", Products: "i8", Accumulator: "i32", Output: "f32", Rounding: RoundNearestEven, Overflow: OverflowSaturate}, "f32-i8-i32"},
	} {
		if err := tc.p.Validate(); err != nil {
			t.Errorf("%+v: refused: %v", tc.p, err)
			continue
		}
		if got := tc.p.ShortName(); got != tc.want {
			t.Errorf("%+v: ShortName %q, want %q", tc.p, got, tc.want)
		}
	}
}

func TestS4ActivationsValues(t *testing.T) {
	for _, tc := range []struct {
		a    string
		want string // empty: valid
	}{
		{"read", ""}, {"matched", ""}, {"c4", ""}, {"c8", ""}, {"k8", ""},
		{"c16", ""}, {"f16", ""}, {"f32", ""},
		{"native", "native is not an activations value"},
		{"", ""}, // empty is the default (read)
	} {
		p := S4Policy{Read: "c8", Activations: tc.a, Products: "i16", Accumulator: "i32", Output: "f32", Rounding: RoundNearestEven, Overflow: OverflowSaturate}
		err := p.Validate()
		if tc.want == "" && err != nil {
			t.Errorf("activations=%q: refused: %v", tc.a, err)
		}
		if tc.want != "" && (err == nil || !strings.Contains(err.Error(), tc.want)) {
			t.Errorf("activations=%q: %v, want %q", tc.a, err, tc.want)
		}
	}
}

// TestS4NativeSources: read=native accepts every stored format except
// BF16, and read=k8 reads k8 or converts to it.
func TestS4NativeSources(t *testing.T) {
	const rows, cols = 2, 256
	mk := func(t *testing.T, dt Dtype) QuantView {
		t.Helper()
		be, bp, _ := geom(dt)
		v, err := NewQuantView(rows, cols, dt, make([]byte, rows*(cols/be)*bp))
		if err != nil {
			t.Fatalf("NewQuantView dtype %d: %v", uint32(dt), err)
		}
		return v
	}
	base := S4Policy{Read: "native", Products: "i16", Accumulator: "i32", Output: "f32", Rounding: RoundNearestEven, Overflow: OverflowSaturate}
	for _, dt := range []Dtype{D_F16, D_Q4_0, D_Q4_1, D_Q5_0, D_Q5_1, D_Q8_0, D_Q2_K, D_Q3_K, D_Q4_K, D_Q5_K, D_Q6_K, D_S4_Q16_0, D_S4_K8} {
		if _, err := NewS4Source(mk(t, dt), base); err != nil {
			t.Errorf("read=native on dtype %d: %v", uint32(dt), err)
		}
	}
	if _, err := NewS4Source(mk(t, D_BF16), base); err == nil || !strings.Contains(err.Error(), "out of scope for S4") {
		t.Errorf("read=native on bf16: %v, want the out-of-scope reason", err)
	}
	// Block alignment is checked by NewQuantView. read=k8 is available on any
	// matrix, converting at each multiply where it is not k8 already.
	k8 := base
	k8.Read = "k8"
	if _, err := NewS4Source(mk(t, D_Q8_0), k8); err != nil {
		t.Errorf("read=k8 on a Q8_0 plane: %v", err)
	}
	if _, err := NewS4Source(mk(t, D_S4_K8), k8); err != nil {
		t.Errorf("read=k8 on a k8 plane: %v", err)
	}
	// load=native accepts F32 matrices.
	f32src, err := NewF32Source(rows, cols, make([]float32, rows*cols))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := NewS4Source(f32src, base); err != nil {
		t.Errorf("read=native on an F32 plane: %v", err)
	}
	c8 := base
	c8.Read = "c8"
	c8.Load = "c8"
	if _, err := NewS4Source(f32src, c8); err == nil || !strings.Contains(err.Error(), "does not hold F32 planes") {
		t.Errorf("load=c8 on an F32 plane: %v, want the load refusal", err)
	}
}

// TestS4WithDefaults: set values are kept; only empty ones take the defaults.
func TestS4WithDefaults(t *testing.T) {
	d := S4DefaultPolicy()
	// An explicit value survives, everything else fills.
	got := S4Policy{Read: "c8", Products: "i32"}.WithDefaults(d)
	if got.Read != "c8" || got.Products != "i32" || got.Accumulator != "i32" ||
		got.Output != "f32" || got.Rounding != RoundNearestEven || got.Order != OrderElement {
		t.Fatalf("WithDefaults lost an explicit value or took a default: %+v", got)
	}
	// An empty policy becomes the default policy.
	if got := (S4Policy{}).WithDefaults(d); got != d {
		t.Fatalf("WithDefaults on empty: %+v, want %+v", got, d)
	}
}
