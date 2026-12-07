package gguf

import (
	"encoding/binary"
	"fmt"
	"github.com/astrolox/goinference/format"
)

// S4MetadataQ8 returns the original metadata bytes with only file_type
// changed, for a file converted to Q8_0.
func (c *Container) S4MetadataQ8() ([]byte, error) {
	prefix := append([]byte(nil), c.m[:c.directoryOffset]...)
	r := reader{m: prefix, pos: 24}
	kvCount := binary.LittleEndian.Uint64(prefix[16:24])
	for i := uint64(0); i < kvCount; i++ {
		key, err := r.str("metadata key")
		if err != nil {
			return nil, err
		}
		kind, err := r.u32("metadata kind")
		if err != nil {
			return nil, err
		}
		pos := r.pos
		if _, err = r.value(Kind(kind), key); err != nil {
			return nil, err
		}
		if key == "general.file_type" {
			if Kind(kind) != Kind(format.KindUint32) {
				return nil, fmt.Errorf("s4: general.file_type is not uint32")
			}
			binary.LittleEndian.PutUint32(prefix[pos:pos+4], 7) // MOSTLY_Q8_0
		}
	}
	return prefix, nil
}
