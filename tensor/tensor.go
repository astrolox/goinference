package tensor

import (
	"fmt"
)

// Tensor is a row-major F32 array of up to four dimensions. Views never copy.
type Tensor struct {
	Data []float32
	Dims []int
}

func checkDims(dims []int) error {
	if len(dims) < 1 || len(dims) > 4 {
		return fmt.Errorf("tensor rank %d outside [1,4] (the GGUF limit)", len(dims))
	}
	for _, d := range dims {
		if d <= 0 {
			return fmt.Errorf("tensor dim %d not positive", d)
		}
		// product overflow guard
	}
	n := int64(1)
	for _, d := range dims {
		n *= int64(d)
		if n > 1<<31 {
			return fmt.Errorf("tensor of %d elements exceeds the 2^31 element guard", n)
		}
	}
	return nil
}

func numel(dims []int) int {
	n := 1
	for _, d := range dims {
		n *= d
	}
	return n
}

// NewTensor allocates a zeroed Tensor.
func NewTensor(dims ...int) (*Tensor, error) {
	if err := checkDims(dims); err != nil {
		return nil, err
	}
	return &Tensor{Data: make([]float32, numel(dims)), Dims: append([]int(nil), dims...)}, nil
}

// NewTensorFrom adopts data as the backing of a Tensor (no copy).
func NewTensorFrom(data []float32, dims ...int) (*Tensor, error) {
	if err := checkDims(dims); err != nil {
		return nil, err
	}
	if len(data) != numel(dims) {
		return nil, fmt.Errorf("data has %d floats, want %d for dims %v", len(data), numel(dims), dims)
	}
	return &Tensor{Data: data, Dims: append([]int(nil), dims...)}, nil
}

// Numel is the element count.
func (t *Tensor) Numel() int { return len(t.Data) }
