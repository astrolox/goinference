//go:build unix

package gguf

import (
	"fmt"
	"os"
	"syscall"
)

// mapFile maps the whole file read-only.
func mapFile(path string) (*os.File, []byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, fmt.Errorf("gguf: open: %w", err)
	}
	st, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, nil, fmt.Errorf("gguf: %s: stat: %w", path, err)
	}
	if st.Size() == 0 {
		f.Close()
		return nil, nil, fmt.Errorf("gguf: %s: empty file", path)
	}
	if st.Size() > int64(maxMappingLen) {
		f.Close()
		return nil, nil, fmt.Errorf("gguf: %s: file too large to map (%d bytes > %d)", path, st.Size(), int64(maxMappingLen))
	}
	data, err := syscall.Mmap(int(f.Fd()), 0, int(st.Size()), syscall.PROT_READ, syscall.MAP_PRIVATE)
	if err != nil {
		f.Close()
		return nil, nil, fmt.Errorf("gguf: %s: mmap: %w", path, err)
	}
	return f, data, nil // st.Size() > 0, fit in int by maxMappingLen check
}

func unmap(f *os.File, data []byte) error {
	if err := syscall.Munmap(data); err != nil {
		f.Close()
		return fmt.Errorf("gguf: munmap: %w", err)
	}
	return f.Close()
}

// maxMappingLen keeps the int cast above 32-bit-int safe; 2^34 = 16 GiB is
// far beyond any planned checkpoint.
const maxMappingLen = uint64(1) << 34
