//go:build unix

package safetensors

import (
	"fmt"
	"os"
	"syscall"
)

// mapFile maps the whole file read-only.
func mapFile(path string) (*os.File, []byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, fmt.Errorf("safetensors: open: %w", err)
	}
	st, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, nil, fmt.Errorf("safetensors: %s: stat: %w", path, err)
	}
	if st.Size() == 0 {
		f.Close()
		return nil, nil, fmt.Errorf("safetensors: %s: empty file", path)
	}
	if st.Size() > int64(maxMappingLen) {
		f.Close()
		return nil, nil, fmt.Errorf("safetensors: %s: file too large to map (%d bytes > %d)", path, st.Size(), int64(maxMappingLen))
	}
	data, err := syscall.Mmap(int(f.Fd()), 0, int(st.Size()), syscall.PROT_READ, syscall.MAP_PRIVATE)
	if err != nil {
		f.Close()
		return nil, nil, fmt.Errorf("safetensors: %s: mmap: %w", path, err)
	}
	return f, data, nil
}

func unmap(f *os.File, data []byte) error {
	if err := syscall.Munmap(data); err != nil {
		f.Close()
		return fmt.Errorf("safetensors: munmap: %w", err)
	}
	return f.Close()
}

// maxMappingLen keeps the int cast safe; 16 GiB is far beyond planned
// checkpoints.
const maxMappingLen = uint64(1) << 34
