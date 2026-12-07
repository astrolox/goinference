package tensor

import "fmt"

// WeightSource is a rows × cols weight matrix; each row feeds one output of a
// matrix product.
type WeightSource interface {
	Rows() int
	Cols() int
}

// F32Source is an F32 matrix, row after row.
type F32Source struct {
	rows, cols int
	data       []float32
}

// NewF32Source adopts an F32 image (no copy).
func NewF32Source(rows, cols int, data []float32) (F32Source, error) {
	if rows <= 0 || cols <= 0 {
		return F32Source{}, fmt.Errorf("f32 source needs positive dims, got %d×%d", rows, cols)
	}
	if len(data) != rows*cols {
		return F32Source{}, fmt.Errorf("f32 source has %d floats, want %d for %d×%d", len(data), rows*cols, rows, cols)
	}
	return F32Source{rows: rows, cols: cols, data: data}, nil
}

func (s F32Source) Rows() int { return s.rows }
func (s F32Source) Cols() int { return s.cols }
