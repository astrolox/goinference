package model

import (
	"fmt"

	"github.com/astrolox/goinference/format"
	"github.com/astrolox/goinference/tensor"
)

// Materialize converts one stored tensor to F32. dst must hold exactly ∏Dims
// floats.
func Materialize(t format.NamedRaw) ([]float32, error) {
	n := int64(1)
	for _, d := range t.Dims {
		n *= d
	}
	dst := make([]float32, n)
	if err := MaterializeInto(dst, t); err != nil {
		return nil, err
	}
	return dst, nil
}

// MaterializeInto is Materialize into a caller's buffer, refusing dtypes that
// are not accepted.
func MaterializeInto(dst []float32, t format.NamedRaw) error {
	if _, err := DTypePolicy(t.Dtype); err != nil {
		return fmt.Errorf("tensor %q: %w", t.Name, err)
	}
	n := int64(1)
	for _, d := range t.Dims {
		n *= d
	}
	if int64(len(dst)) != n {
		return fmt.Errorf("tensor %q: dst has %d floats, want %d", t.Name, len(dst), n)
	}
	if err := tensor.DecodeTensor(dst, tensor.Dtype(uint32(t.Dtype)), t.Data); err != nil {
		return fmt.Errorf("tensor %q: %w", t.Name, err)
	}
	return nil
}
