package safetensors

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"os"
	"testing"
)

// spec is one header entry.
type spec struct {
	dtype string
	shape []uint64
	data  []byte
	// explicit offsets (error tests); nil → assigned sequentially
	off *[2]uint64
	// skipInBlob: the entry claims an offset past the data, and the file is not
	// extended to cover it.
	skipInBlob bool
}

// offPair returns a *[2]uint64 for spec.off.
func offPair(a, b uint64) *[2]uint64 { return &[2]uint64{a, b} }

// fb builds a byte-exact safetensors fixture.
type fb struct {
	metadata map[string]string
	entries  []specEntry
	// rawHeader replaces the generated JSON entirely (corrupt cases)
	rawHeader []byte
	mutate    func(out []byte) []byte
	padHeader bool // pad JSON with spaces to an 8-byte multiple (HF-style)
}

type specEntry struct {
	name string
	sp   spec
}

func (f *fb) build() []byte {
	// Compute offsets for entries without explicit ones.
	var cursor uint64
	type named struct {
		name string
		e    headerEntry
		data []byte
		skip bool // skipInBlob passthrough
	}
	entries := make([]named, 0, len(f.entries))
	for _, se := range f.entries {
		var offs [2]uint64
		if se.sp.off != nil {
			offs = *se.sp.off
		} else {
			w := dtypeWidth(se.sp.dtype)
			offs = [2]uint64{cursor, cursor + uint64(len(se.sp.data))}
			cursor += uint64(len(se.sp.data))
			if w == 0 {
				// unknown dtype widths skip payload accounting (error tests)
			}
		}
		entries = append(entries, named{
			name: se.name,
			e: headerEntry{
				Dtype:   se.sp.dtype,
				Shape:   se.sp.shape,
				Offsets: offs,
			},
			data: se.sp.data,
			skip: se.sp.skipInBlob,
		})
	}

	blob := make([]byte, cursor)
	var maxEnd uint64
	for _, e := range entries {
		if e.skip {
			continue
		}
		if end := e.e.Offsets[1]; end > maxEnd {
			maxEnd = end
		}
	}
	blob = make([]byte, maxEnd)
	for _, e := range entries {
		if e.skip {
			continue
		}
		begin, end := e.e.Offsets[0], e.e.Offsets[1]
		if end <= begin {
			continue // inverted/empty span: parser will flag it, no payload
		}
		if end <= uint64(len(blob)) {
			copy(blob[begin:end], e.data)
		}
	}

	hdr := &bytes.Buffer{}
	if f.rawHeader != nil {
		hdr.Write(f.rawHeader)
	} else {
		hdr.WriteByte('{')
		first := true
		if f.metadata != nil {
			first = false
			mb, _ := json.Marshal(f.metadata)
			hdr.WriteString(`"__metadata__": `)
			hdr.Write(mb)
		}
		for _, e := range entries {
			if !first {
				hdr.WriteByte(',')
			}
			first = false
			hdr.WriteString(jsonQuote(e.name))
			hdr.WriteString(": ")
			j, _ := json.Marshal(e.e)
			hdr.Write(j)
		}
		hdr.WriteByte('}')
	}
	if f.padHeader && f.rawHeader == nil {
		for uint64(hdr.Len())%8 != 0 {
			hdr.WriteByte(' ') // HF-style space padding, inside header_len
		}
	}

	out := &bytes.Buffer{}
	var b8 [8]byte
	binary.LittleEndian.PutUint64(b8[:], uint64(hdr.Len()))
	out.Write(b8[:])
	out.Write(hdr.Bytes())
	out.Write(blob)
	if f.mutate != nil {
		return f.mutate(out.Bytes())
	}
	return out.Bytes()
}

func jsonQuote(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}

func dtypeWidth(dt string) uint64 {
	if a, ok := accepted[dt]; ok {
		return a.w
	}
	return 0
}

func openFixture(t *testing.T, f *fb) *Container {
	t.Helper()
	data := f.build()
	path := t.TempDir() + "/fixture.safetensors"
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	c, err := Open(path)
	if err != nil {
		t.Fatalf("fixture should open cleanly, got: %v", err)
	}
	t.Cleanup(func() { _ = c.Close() })
	return c
}

// mustFail asserts an error containing want.
func mustFail(t *testing.T, f *fb, want string) string {
	t.Helper()
	data := f.build()
	path := t.TempDir() + "/bad.safetensors"
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	c, err := Open(path)
	if err == nil {
		_ = c.Close()
		t.Fatalf("expected an error containing %q, got a clean parse", want)
	}
	msg := err.Error()
	if !bytes.Contains([]byte(msg), []byte(want)) {
		t.Fatalf("error %q does not mention %q", msg, want)
	}
	return msg
}
