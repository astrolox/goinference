package tensor

import (
	"encoding/binary"
	"testing"
)

// BenchmarkS4Q8GEMV measures one 512×512 Q8_0 product per precision policy,
// on the path dispatch picks and forced onto the reference ("/ref").
func BenchmarkS4Q8GEMV(b *testing.B) {
	const rows, cols = 512, 512
	data := make([]byte, rows*cols/32*34)
	for block := 0; block < len(data)/34; block++ {
		raw := data[block*34:][:34]
		binary.LittleEndian.PutUint16(raw, 0x3400)
		for i := 0; i < 32; i++ {
			raw[2+i] = byte((block*11 + i*7) % 255)
		}
	}
	v, err := NewQuantView(rows, cols, D_Q8_0, data)
	if err != nil {
		b.Fatal(err)
	}
	x, _ := NewTensor(cols)
	y, _ := NewTensor(rows)
	for i := range x.Data {
		x.Data[i] = float32(i%31-15) / 19
	}
	p, err := NewPool(4)
	if err != nil {
		b.Fatal(err)
	}
	defer p.Close()
	for _, c := range []struct {
		name                            string
		read, products, accumulator, ld string
	}{
		{"f32", "f32", "f32", "f32", "native"},
		{"c8-i8-i32", "c8", "i8", "i32", "native"},
		{"c8-i16-i32", "c8", "i16", "i32", "native"},
		{"f32-f16", "f32", "f16", "f32", "native"},
	} {
		pol := S4Policy{Load: c.ld, Read: c.read, Products: c.products, Accumulator: c.accumulator, Output: "f32",
			Rounding: RoundNearestEven, Overflow: OverflowSaturate, Order: OrderElement}
		for _, ref := range []bool{false, true} {
			name, run := c.name, pol
			if ref {
				name, run = c.name+"/ref", pol.WithReference()
			}
			b.Run(name, func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					if err := GEMVS4(p, v, x, y, run); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
