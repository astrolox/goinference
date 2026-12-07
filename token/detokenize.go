package token

import (
	"fmt"
	"strings"
	"unicode/utf8"
)

// Streaming detokenizer: ids in, text out. Only complete UTF-8 sequences are
// emitted; partial characters, including ones split over byte pieces, are
// held. Control and unknown pieces emit nothing.
type Detokenizer struct {
	b Backend
	s SpecialSet

	// Strip the first piece's leading ▁, once per stream, when the vocabulary
	// adds a space prefix.
	stripped bool
	useStrip bool
	// spmish: convert ▁ to space per piece; byte-level vocabularies map bytes
	// back instead.
	spmish bool

	// pending holds bytes not yet emitted; its tail may be an incomplete
	// character.
	pending []byte
}

// NewDetokenizer returns a detokenizer over a backend.
func NewDetokenizer(b Backend) *Detokenizer {
	var useStrip bool
	if sp, ok := b.(StripsFirstSpace); ok && sp.UsesSpacePrefix() {
		useStrip = true
	}
	return &Detokenizer{b: b, s: b.Specials(), useStrip: useStrip, spmish: useStrip}
}

// Push feeds one id and returns the newly completed text, which may be "".
func (d *Detokenizer) Push(id int32) (string, error) {
	var piece string
	var err error
	if pr, ok := d.b.(interface {
		PieceText(int32) (string, error)
	}); ok {
		full, e := pr.PieceText(id)
		if e != nil {
			return "", e
		}
		piece = full
	} else if piece, err = d.b.Decode([]int32{id}); err != nil {
		return "", err
	}
	if d.useStrip && !d.stripped {
		d.stripped = true
		if strings.HasPrefix(piece, "▁") {
			piece = strings.TrimPrefix(piece, "▁")
		}
	}
	// control and unknown pieces contribute no bytes
	switch ty := d.pieceType(id); ty {
	case TypeControl, TypeUnknownTok:
		return d.emitComplete()
	case TypeByte:
		if raw, ok := bytePieceToken(piece); ok {
			piece = string([]byte{raw}) // raw byte as the pending buffer's bytes
		}
	default:
		if d.spmish {
			piece = strings.ReplaceAll(piece, "▁", " ")
		} else {
			var sb strings.Builder
			for _, r := range piece {
				if raw, ok := byteUnmap(r); ok {
					sb.WriteByte(raw)
				} else {
					sb.WriteRune(r)
				}
			}
			piece = sb.String()
		}
	}
	d.pending = append(d.pending, piece...)
	return d.emitComplete()
}

func (d *Detokenizer) emitComplete() (string, error) {
	if !utf8.Valid(d.pending) {
		n := prefixLen(d.pending)
		out := string(d.pending[:n])
		d.pending = d.pending[n:]
		return out, nil
	}
	out := string(d.pending)
	d.pending = nil
	return out, nil
}

// pieceType asks the backend for a piece's type; 0 if it cannot say.
func (d *Detokenizer) pieceType(id int32) int32 {
	if tp, ok := d.b.(interface {
		TypeAt(id int32) (int32, bool)
	}); ok {
		ty, _ := tp.TypeAt(id)
		return ty
	}
	return 0
}

// prefixLen: the length of the longest valid UTF-8 prefix.
func prefixLen(b []byte) int {
	n := 0
	for n < len(b) {
		ri, size := utf8.DecodeRune(b[n:])
		if ri == utf8.RuneError && size <= 1 {
			if n == 0 {
				// invalid head: never emit broken bytes; hold everything
				return 0
			}
			return n
		}
		n += size
		continue
	}
	return n
}

// Flush emits any complete text still held at the end of the stream.
// Incomplete bytes are dropped.
func (d *Detokenizer) Flush() string {
	if len(d.pending) == 0 {
		return ""
	}
	if utf8.Valid(d.pending) {
		out := string(d.pending)
		d.pending = nil
		return out
	}
	return ""
}

// -----------------------------------------------------------------------
// Stop strings, matched on the decoded text, holding back at most a partial
// match. The matched text is dropped unless includeStop is set.

type StopDetector struct {
	stops       []string
	maxLen      int
	includeStop bool
	window      []byte // the held-back candidate text
}

// NewStopDetector builds a detector; with no stop strings it passes text
// through.
func NewStopDetector(stops []string, includeStop bool) *StopDetector {
	s := &StopDetector{includeStop: includeStop}
	for _, st := range stops {
		if st == "" {
			continue
		}
		s.stops = append(s.stops, st)
		if len(st) > s.maxLen {
			s.maxLen = len(st)
		}
	}
	return s
}

// Push feeds freshly decoded text; returns the text that may be emitted
// now, and whether a stop completed.
func (s *StopDetector) Push(text string) (string, bool) {
	if len(s.stops) == 0 {
		return text, false
	}
	s.window = append(s.window, text...)
	// trigger match anywhere within the window's last chunk
	for _, st := range s.stops {
		if idx := strings.Index(string(s.window), st); idx >= 0 {
			// everything BEFORE the match minus the trailing held portion
			return s.cropText(int64(idx), st), true
		}
	}
	// hold back a suffix that is a prefix of any stop
	hold := 0
	for _, st := range s.stops {
		for k := min(len(st), len(s.window)); k > hold; k-- {
			if strings.HasSuffix(string(s.window), st[:k]) {
				hold = k
				break
			}
		}
	}
	out := string(s.window[:len(s.window)-hold])
	s.window = s.window[len(s.window)-hold:]
	return out, false
}

func (s *StopDetector) cropText(cut int64, match string) string {
	out := string(s.window[:cut])
	if s.includeStop {
		out += match
	}
	s.window = nil
	return out
}

// Flush returns the held text when the stream ends without a stop.
func (s *StopDetector) Flush() string {
	out := string(s.window)
	s.window = nil
	return out
}

var _ = fmt.Errorf

// Stop combines the detokenizer with stop-string detection.
type Stop struct {
	det *Detokenizer
	st  *StopDetector
}

// NewStop combines a Detokenizer with a StopDetector.
func NewStop(d *Detokenizer, s *StopDetector) *Stop {
	return &Stop{det: d, st: s}
}

// Step pushes one id through both and returns the text that may be emitted.
func (c *Stop) Step(id int32) (string, error) {
	det, err := c.det.Push(id)
	if err != nil {
		return "", err
	}
	out, _ := c.st.Push(det)
	return out, nil
}

// Flush drains the held text at end of stream.
func (c *Stop) Flush() string {
	_ = c.det.Flush()
	return c.st.Flush()
}
