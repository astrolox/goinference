package tensor

import (
	"strings"
	"testing"
)

// A float read feeding integer products on a row length that is not a
// multiple of 32 is refused, because the encoder cannot code the tail.
func TestS4FloatReadOddWidthRefused(t *testing.T) {
	vals := make([]float32, 2*33)
	for i := range vals {
		vals[i] = float32(i%7) - 3
	}
	src, err := NewF32Source(2, 33, vals)
	if err != nil {
		t.Fatal(err)
	}
	pol := S4Policy{Read: "f32", Products: "i16", Accumulator: "i32", Output: "f32",
		Rounding: RoundNearestEven, Overflow: OverflowSaturate, Order: OrderElement}
	pol.Load = "f32"
	_, err = NewS4Source(src, pol)
	if err == nil || !strings.Contains(err.Error(), "blocks of 32") {
		t.Fatalf("odd width under integer products: %v, want the width refusal", err)
	}
	// A float-products chain on the same width is fine: no scale wire.
	fp := pol
	fp.Products = "f32"
	if _, err := NewS4Source(src, fp); err != nil {
		t.Fatalf("odd width under float products: %v", err)
	}
}
