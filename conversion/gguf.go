package conversion

import (
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/astrolox/goinference/format"
	"github.com/astrolox/goinference/format/gguf"
	"github.com/astrolox/goinference/tensor"
)

// ConvertQ8_0 writes a new GGUF with the rank-two tensors converted to Q8_0
// and everything else copied unchanged; general.file_type is set to Q8_0. It
// never overwrites an existing file.
func ConvertQ8_0(source, dest string) (int, error) {
	if _, err := os.Stat(dest); err == nil {
		return 0, fmt.Errorf("s4: destination already exists: %s", dest)
	} else if !os.IsNotExist(err) {
		return 0, err
	}
	c, err := gguf.Open(source)
	if err != nil {
		return 0, err
	}
	defer c.Close()
	type rec struct {
		raw    format.NamedRaw
		data   []byte
		dtype  format.Dtype
		offset uint64
	}
	recs := make([]rec, len(c.Tensors))
	converted := 0
	for i, t := range c.Tensors {
		recs[i] = rec{raw: t, data: t.Data, dtype: t.Dtype}
		if len(t.Dims) != 2 {
			continue
		}
		if t.Dims[0]%32 != 0 {
			return 0, fmt.Errorf("s4: tensor %q has %d columns; Q8_0 needs 32-element blocks", t.Name, t.Dims[0])
		}
		if tensor.Dtype(t.Dtype) != tensor.D_Q8_0 {
			data, err := tensor.S4EncodeQ8_0(tensor.Dtype(t.Dtype), t.Data)
			if err != nil {
				return 0, fmt.Errorf("s4: tensor %q: %w", t.Name, err)
			}
			recs[i].data = data
			recs[i].dtype = format.Dtype(tensor.D_Q8_0)
			converted++
		}
	}
	meta, err := c.S4MetadataQ8()
	if err != nil {
		return 0, err
	}
	f, err := os.CreateTemp(filepath.Dir(dest), ".s4-gguf-*")
	if err != nil {
		return 0, err
	}
	defer os.Remove(f.Name())
	defer f.Close()
	if _, err = f.Write(meta); err != nil {
		return 0, err
	}
	var offset uint64
	for i := range recs {
		recs[i].offset = offset
		if err = writeGGUFString(f, recs[i].raw.Name); err != nil {
			return 0, err
		}
		if err = binary.Write(f, binary.LittleEndian, uint32(len(recs[i].raw.Dims))); err != nil {
			return 0, err
		}
		for _, dim := range recs[i].raw.Dims {
			if err = binary.Write(f, binary.LittleEndian, uint64(dim)); err != nil {
				return 0, err
			}
		}
		if err = binary.Write(f, binary.LittleEndian, uint32(recs[i].dtype)); err != nil {
			return 0, err
		}
		if err = binary.Write(f, binary.LittleEndian, offset); err != nil {
			return 0, err
		}
		offset = alignConversion(offset+uint64(len(recs[i].data)), c.Alignment)
	}
	pos, err := f.Seek(0, io.SeekCurrent)
	if err != nil {
		return 0, err
	}
	if err = padTo(f, uint64(pos), c.Alignment); err != nil {
		return 0, err
	}
	for _, t := range recs {
		if _, err = f.Write(t.data); err != nil {
			return 0, err
		}
		pos, err = f.Seek(0, io.SeekCurrent)
		if err != nil {
			return 0, err
		}
		if err = padTo(f, uint64(pos), c.Alignment); err != nil {
			return 0, err
		}
	}
	if err = f.Sync(); err != nil {
		return 0, err
	}
	if err = f.Close(); err != nil {
		return 0, err
	}
	// Link gives atomic no-overwrite behavior in the destination directory.
	if err = os.Link(f.Name(), dest); err != nil {
		return 0, fmt.Errorf("s4: destination link: %w", err)
	}
	return converted, nil
}

func alignConversion(pos, alignment uint64) uint64 { return (pos + alignment - 1) & ^(alignment - 1) }
func padTo(w io.Writer, pos, alignment uint64) error {
	n := alignConversion(pos, alignment) - pos
	if n == 0 {
		return nil
	}
	_, err := w.Write(make([]byte, n))
	return err
}
func writeGGUFString(w io.Writer, s string) error {
	if err := binary.Write(w, binary.LittleEndian, uint64(len(s))); err != nil {
		return err
	}
	_, err := io.WriteString(w, s)
	return err
}
