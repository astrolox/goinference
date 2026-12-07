package token

import (
	"fmt"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Tokenizer backends. They are stateless; the streaming detokenizer holds the
// pending bytes.

// Files number token types in two ways, one shifted by one from the other.
// typeAt maps both onto the constants below.
const (
	TypeUndefined   int32 = 0
	TypeNormal      int32 = 1
	TypeUnknownTok  int32 = 2
	TypeControl     int32 = 3
	TypeUserDefined int32 = 4
	TypeUnused      int32 = 5
	TypeByte        int32 = 6
)

// Vocab is a checkpoint's vocabulary. Special tokens come from metadata,
// never inferred.
type Vocab struct {
	Tokens []string
	Scores []float32
	Types  []int32
	Model  string   // "llama"/"spm" | "gpt2"/"bpe"
	Pre    string   // pre-tokenizer name (BPE)
	Merges []string // "left right"; index = rank

	BOS, EOS, EOM, EOT, Unk, Pad int32
	AddBOS, AddEOS               bool
	AddSpacePrefix               bool
}

// Backend is a tokenizer.
type Backend interface {
	Encode(text string, addSpecial bool) ([]int32, error)
	Decode(ids []int32) (string, error)
	Specials() SpecialSet
}

// Specials is the special-id set.
type SpecialSet struct {
	BOS, EOS, EOM, EOT, Unk, Pad int32
}

// New selects the backend for the vocabulary's family; unknown families are
// refused.
func New(v Vocab) (Backend, error) {
	switch v.Model {
	case "llama", "spm":
		return newSPM(v)
	case "gpt2", "bpe":
		return newBPE(v)
	default:
		return nil, fmt.Errorf("token: unsupported tokenizer family %q", v.Model)
	}
}

func typeAt(v Vocab, id int32) int32 {
	if id < 0 || int(id) >= len(v.Types) {
		return TypeUndefined
	}
	if int(id) >= len(v.Tokens) {
		return TypeUndefined
	}
	return canonical(v.Types[id], v.Tokens[id])
}

// canonical maps a raw type code onto the constants. The two numberings
// overlap, so a piece written "<0xNN>" is a byte token whatever its code.
func canonical(raw int32, piece string) int32 {
	if _, isByte := bytePieceToken(piece); isByte {
		return TypeByte
	}
	switch raw {
	case 0:
		return TypeUndefined
	case 1:
		return TypeNormal
	case 2:
		return TypeUnknownTok
	case 3:
		return TypeControl
	case 4:
		return TypeUserDefined
	case 5:
		return TypeUnused
	case 6, 7:
		// A byte-shaped piece has already returned, so these are unused.
		return TypeUnused
	default:
		return TypeUndefined
	}
}

func hexVal(c byte) byte {
	switch {
	case c >= '0' && c <= '9':
		return c - '0'
	case c >= 'A' && c <= 'F':
		return c - 'A' + 10
	default:
		return c - 'a' + 10
	}
}

func isHexByte(c byte) bool {
	return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'F') || (c >= 'a' && c <= 'f')
}

// bytePieceToken parses `<0xNN>`; returns the byte.
func bytePieceToken(piece string) (byte, bool) {
	if len(piece) != 6 || piece[0] != '<' || piece[1] != '0' || piece[2] != 'x' ||
		piece[5] != '>' || !isHexByte(piece[3]) || !isHexByte(piece[4]) {
		return 0, false
	}
	return hexVal(piece[3])<<4 | hexVal(piece[4]), true
}

// -----------------------------------------------------------------------
// SentencePiece.

type spmBackend struct {
	v      Vocab
	byStr  map[string]int32 // exact piece → id
	spbyid map[string]int32 // CONTROL and USER_DEFINED → id
	byByte map[byte]int32   // byte → <0xNN> id
}

func newSPM(v Vocab) (Backend, error) {
	b := &spmBackend{v: v,
		byStr:  make(map[string]int32, len(v.Tokens)),
		spbyid: make(map[string]int32),
		byByte: make(map[byte]int32)}
	for id, piece := range v.Tokens {
		if piece != "" {
			if _, dup := b.byStr[piece]; !dup {
				b.byStr[piece] = int32(id)
			}
		}
		ty := typeAt(v, int32(id))
		if ty == TypeControl || ty == TypeUserDefined {
			if _, dup := b.spbyid[piece]; !dup {
				b.spbyid[piece] = int32(id)
			}
		}
		if ty == TypeByte {
			if raw, ok := bytePieceToken(piece); ok {
				if _, dup := b.byByte[raw]; !dup {
					b.byByte[raw] = int32(id)
				}
			}
		}
	}
	return b, nil
}

// scoreOf returns a piece's score; unknown, unused and missing pieces have
// none.
func (b *spmBackend) scoreOf(piece string) (float32, bool) {
	id, ok := b.byStr[piece]
	if !ok {
		return 0, false
	}
	ty := typeAt(b.v, id)
	if ty == TypeUnused || ty == TypeUnknownTok {
		return 0, false
	}
	if int(id) >= len(b.v.Scores) {
		return 0, false
	}
	return b.v.Scores[id], true
}

// fragmentScan splits raw text into special tokens (longest first, ties by
// lower id) and the text between them. Specials are always recognised;
// addSpecial governs only the BOS and EOS appends.
func fragmentScan(text string, sp map[string]int32) []fragment {
	var frags []fragment
	if len(sp) == 0 {
		return []fragment{{text: text}}
	}
	pieces := make([]string, 0, len(sp))
	for p := range sp {
		pieces = append(pieces, p)
	}
	sort.Slice(pieces, func(i, j int) bool {
		if len(pieces[i]) != len(pieces[j]) {
			return len(pieces[i]) > len(pieces[j])
		}
		return sp[pieces[i]] < sp[pieces[j]]
	})
	pos := 0
	rawStart := 0
	for pos < len(text) {
		matched := ""
		for _, piece := range pieces {
			if strings.HasPrefix(text[pos:], piece) {
				matched = piece
				break
			}
		}
		if matched != "" {
			if pos > rawStart {
				frags = append(frags, fragment{text: text[rawStart:pos]})
			}
			frags = append(frags, fragment{special: true, text: matched})
			pos += len(matched)
			rawStart = pos
			continue
		}
		pos++
	}
	if pos > rawStart {
		frags = append(frags, fragment{text: text[rawStart:pos]})
	}
	return frags
}

type fragment struct {
	special bool
	text    string
}

// Encode:
//
//  1. split the text into special tokens and raw fragments;
//  2. merge each raw fragment on its own, so merges never span fragments;
//  3. with add_space_prefix, prefix a space to the first raw fragment and to
//     each one that follows a special token;
//  4. emit special tokens' ids in place;
//  5. append BOS and EOS if addSpecial.
func (b *spmBackend) Encode(text string, addSpecial bool) ([]int32, error) {
	frags := fragmentScan(text, b.spbyid)
	out := make([]int32, 0, len(text)/2+8)
	for i := range frags {
		f := frags[i]
		if f.special {
			out = append(out, b.spbyid[f.text])
			continue
		}
		chunk := f.text
		if b.v.AddSpacePrefix && (i == 0 || frags[i-1].special) {
			chunk = " " + chunk
		}
		if strings.Contains(chunk, " ") {
			chunk = strings.ReplaceAll(chunk, " ", "\u2581")
		}
		symbols := runeSymbols(chunk)
		symbols = b.mergeAll(symbols)
		for _, piece := range symbols {
			var err error
			out, err = b.emitPiece(out, piece)
			if err != nil {
				return nil, err
			}
		}
	}
	if b.v.AddBOS && addSpecial {
		out = append([]int32{b.v.BOS}, out...)
	}
	if b.v.AddEOS && addSpecial {
		out = append(out, b.v.EOS)
	}
	return out, nil
}

// mergeAll repeatedly merges the adjacent pair whose merged form is a scored
// piece, taking the highest merged-piece score first and, among ties, the
// leftmost.
func (b *spmBackend) mergeAll(symbols []string) []string {
	for {
		bestSum := float32(-1e30)
		bi := -1
		for i := 0; i+1 < len(symbols); i++ {
			merged := symbols[i] + symbols[i+1]
			ms, ok := b.scoreOf(merged)
			if !ok {
				continue
			}
			if ms > bestSum || (ms == bestSum && bi >= 0 && i < bi) {
				if bi < 0 || ms > bestSum || (ms == bestSum && i < bi) {
					bestSum, bi = ms, i
				}
			}
		}
		if bi < 0 {
			break
		}
		merged := symbols[bi] + symbols[bi+1]
		symbols = append(symbols[:bi:bi+1], append([]string{merged}, symbols[bi+2:]...)...)
	}
	return symbols
}

// emitPiece appends one symbol's id: the exact piece, or its bytes. A missing
// byte token is a vocabulary defect.
func (b *spmBackend) emitPiece(out []int32, piece string) ([]int32, error) {
	if id, ok := b.byStr[piece]; ok {
		ty := typeAt(b.v, id)
		if ty != TypeUnused && ty != TypeUnknownTok {
			return append(out, id), nil
		}
	}
	for i := 0; i < len(piece); i++ {
		id, ok := b.byByte[piece[i]]
		if !ok {
			return nil, fmt.Errorf("token: SPM byte fallback: no <0x%02X> token in the vocab", piece[i])
		}
		out = append(out, id)
	}
	return out, nil
}

func (b *spmBackend) Specials() SpecialSet {
	return SpecialSet{BOS: b.v.BOS, EOS: b.v.EOS, EOM: b.v.EOM, EOT: b.v.EOT, Unk: b.v.Unk, Pad: b.v.Pad}
}

// PieceText returns a piece's raw text.
func (b *spmBackend) PieceText(id int32) (string, error) {
	if id < 0 || int(id) >= len(b.v.Tokens) {
		return "", fmt.Errorf("token: piece text id %d outside [0,%d)", id, len(b.v.Tokens))
	}
	return b.v.Tokens[id], nil
}

// UsesSpacePrefix reports whether the first piece's leading space is
// stripped.
func (b *spmBackend) UsesSpacePrefix() bool { return b.v.AddSpacePrefix }

// TypeAt returns a piece's type.
func (b *spmBackend) TypeAt(id int32) (int32, bool) { return typeAt(b.v, id), true }

// UsesSpacePrefix reports whether the first piece's leading space is
// stripped.
func (bb *bpeBackend) UsesSpacePrefix() bool { return false }

// TypeAt returns a piece's type.
func (bb *bpeBackend) TypeAt(id int32) (int32, bool) { return typeAt(bb.v, id), true }

// StripsFirstSpace is the interface the detokenizer checks for.
type StripsFirstSpace interface {
	UsesSpacePrefix() bool
}

// Decode turns ids into text. With add_space_prefix the first piece's leading
// ▁ is removed, so that text round-trips.
func (b *spmBackend) Decode(ids []int32) (string, error) {
	var sb strings.Builder
	removeSpace := b.v.AddSpacePrefix
	for _, id := range ids {
		if id < 0 || int(id) >= len(b.v.Tokens) {
			return "", fmt.Errorf("token: decode id %d outside [0,%d)", id, len(b.v.Tokens))
		}
		piece := b.v.Tokens[id]
		switch typeAt(b.v, id) {
		case TypeControl, TypeUnknownTok:
			continue
		case TypeByte:
			raw, ok := bytePieceToken(piece)
			if !ok {
				return "", fmt.Errorf("token: decode: BYTE-typed token %q without the <0xNN> form", piece)
			}
			sb.WriteByte(raw)
		default:
			if removeSpace && strings.HasPrefix(piece, "▁") {
				piece = strings.TrimPrefix(piece, "▁")
			}
			removeSpace = false
			sb.WriteString(strings.ReplaceAll(piece, "▁", " "))
		}
	}
	return sb.String(), nil
}

// runeSymbols splits text into per-rune symbols.
func runeSymbols(text string) []string {
	sym := make([]string, 0, utf8.RuneCountInString(text))
	for _, r := range text {
		sym = append(sym, string(r))
	}
	return sym
}

// -----------------------------------------------------------------------
// Byte-level BPE.

type bpeBackend struct {
	v      Vocab
	byStr  map[string]int32
	spbyid map[string]int32
	byByte map[byte]int32
	merges map[string]int32
	pre    string
}

func newBPE(v Vocab) (Backend, error) {
	b := &bpeBackend{v: v, byStr: make(map[string]int32, len(v.Tokens)),
		spbyid: make(map[string]int32), byByte: make(map[byte]int32),
		merges: make(map[string]int32, len(v.Merges)), pre: v.Pre}
	for id, piece := range v.Tokens {
		if piece == "" {
			continue
		}
		if _, dup := b.byStr[piece]; !dup {
			b.byStr[piece] = int32(id)
		}
		ty := typeAt(v, int32(id))
		if ty == TypeControl || ty == TypeUserDefined {
			if _, dup := b.spbyid[piece]; !dup {
				b.spbyid[piece] = int32(id)
			}
		}
		if ty == TypeByte {
			if raw, ok := bytePieceToken(piece); ok {
				if _, dup := b.byByte[raw]; !dup {
					b.byByte[raw] = int32(id)
				}
			}
		}
	}
	for i, m := range v.Merges {
		if _, dup := b.merges[m]; !dup {
			b.merges[m] = int32(i)
		}
	}
	if b.pre == "" {
		b.pre = "gpt2"
	}
	return b, nil
}

// Encode splits out special tokens, pre-splits the rest into chunks, maps
// bytes to characters and merges by rank within each chunk, falling back to
// bytes.
func (bb *bpeBackend) Encode(text string, addSpecial bool) ([]int32, error) {
	out := make([]int32, 0, len(text)/2+8)
	for _, f := range fragmentScan(text, bb.spbyid) {
		if f.special {
			out = append(out, bb.spbyid[f.text])
			continue
		}
		chunks, err := preSplit(f.text, bb.pre)
		if err != nil {
			return nil, err
		}
		for _, chunk := range chunks {
			ids, err := bb.encodeChunk(chunk)
			if err != nil {
				return nil, err
			}
			out = append(out, ids...)
		}
	}
	if bb.v.AddBOS && addSpecial && !bb.startsWithBOS(out) {
		out = append([]int32{bb.v.BOS}, out...)
	}
	if bb.v.AddEOS && addSpecial {
		out = append(out, bb.v.EOS)
	}
	return out, nil
}

// startsWithBOS reports whether BOS is already present. Normally any leading
// control token counts; lfm2 vocabularies take BOS in front of other control
// tokens.
func (bb *bpeBackend) startsWithBOS(ids []int32) bool {
	if len(ids) == 0 {
		return false
	}
	if bb.pre == "lfm2" {
		return ids[0] == bb.v.BOS
	}
	return typeAt(bb.v, ids[0]) == TypeControl
}

func (bb *bpeBackend) encodeChunk(chunk string) ([]int32, error) {
	// "ignore merges": a chunk that is itself a vocabulary entry is that entry.
	if bb.pre == "lfm2" {
		var whole strings.Builder
		for i := 0; i < len(chunk); i++ {
			whole.WriteRune(byteMap(chunk[i]))
		}
		if id, ok := bb.byStr[whole.String()]; ok {
			return []int32{id}, nil
		}
	}
	mapped := make([]string, 0, len(chunk))
	for i := 0; i < len(chunk); i++ {
		mapped = append(mapped, string(byteMap(chunk[i])))
	}
	for {
		bestRank := int32(-1)
		bestI := -1
		for i := 0; i+1 < len(mapped); i++ {
			rank, ok := bb.merges[mapped[i]+" "+mapped[i+1]]
			if ok && (bestRank < 0 || rank < bestRank) {
				bestRank, bestI = rank, i
			}
		}
		if bestI < 0 {
			break
		}
		merged := mapped[bestI] + mapped[bestI+1]
		mapped = append(mapped[:bestI:bestI+1], append([]string{merged}, mapped[bestI+2:]...)...)
	}
	out := make([]int32, 0, len(mapped))
	for _, piece := range mapped {
		if id, ok := bb.byStr[piece]; ok {
			out = append(out, id)
			continue
		}
		for _, r := range piece {
			raw, ok := byteUnmap(r)
			if !ok {
				return nil, fmt.Errorf("token: BPE fallback: unmapped rune %q", r)
			}
			id, ok := bb.byByte[raw]
			if !ok {
				return nil, fmt.Errorf("token: BPE fallback: no byte token for 0x%02X", raw)
			}
			out = append(out, id)
		}
	}
	return out, nil
}

// preSplit splits text with the vocabulary's declared pre-tokenizer; unknown
// names are refused.
func preSplit(text, pre string) ([]string, error) {
	switch pre {
	case "gpt2":
		return splitGPT2(text), nil
	case "llama3", "lfm2": // the llama3 pattern
		return splitLlama3(text), nil
	case "smollm":
		return splitSmolLM(text), nil
	default:
		return nil, fmt.Errorf("token: unsupported pretokenizer %q (supported: gpt2, llama3, smollm)", pre)
	}
}

// splitSmolLM makes every number character its own chunk, then splits the
// text between them with
// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)`
// Contractions are case-sensitive.
func splitSmolLM(text string) []string {
	var chunks []string
	runes := []rune(text)
	start := 0
	for i, r := range runes {
		if !unicode.IsNumber(r) {
			continue
		}
		if i > start {
			chunks = append(chunks, splitGPT2(string(runes[start:i]))...)
		}
		chunks = append(chunks, string(r))
		start = i + 1
	}
	if start < len(runes) {
		chunks = append(chunks, splitGPT2(string(runes[start:]))...)
	}
	return chunks
}

// splitGPT2 implements
// `'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
// Contractions are case-sensitive and \p{N} is any number character.
func splitGPT2(text string) []string {
	var chunks []string
	runes := []rune(text)
	other := func(r rune) bool { return !isSpaceR(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r) }
	i := 0
	for i < len(runes) {
		start := i
		// `'(?:[sdmt]|ll|ve|re)`
		if runes[i] == '\'' && i+1 < len(runes) {
			third := rune(0)
			if i+2 < len(runes) {
				third = runes[i+2]
			}
			n := 0
			switch c := runes[i+1]; {
			case c == 's' || c == 'd' || c == 'm' || c == 't':
				n = 2
			case c == 'l' && third == 'l', (c == 'v' || c == 'r') && third == 'e':
				n = 3
			}
			if n > 0 {
				chunks = append(chunks, string(runes[i:i+n]))
				i += n
				continue
			}
		}
		adv := i
		if runes[adv] == ' ' {
			adv++
		}
		var class func(rune) bool
		if adv < len(runes) {
			switch r := runes[adv]; {
			case unicode.IsLetter(r): // ` ?\p{L}+`
				class = unicode.IsLetter
			case unicode.IsNumber(r): // ` ?\p{N}+`
				class = unicode.IsNumber
			case other(r): // ` ?[^\s\p{L}\p{N}]+`
				class = other
			}
		}
		if class != nil {
			j := adv
			for j < len(runes) && class(runes[j]) {
				j++
			}
			chunks = append(chunks, string(runes[start:j]))
			i = j
			continue
		}
		// `\s+(?!\S)|\s+`: all whitespace except the final char when
		// followed by a non-space
		j := i
		for j < len(runes) && isSpaceR(runes[j]) {
			j++
		}
		if j < len(runes) && j-i > 1 {
			j--
		}
		chunks = append(chunks, string(runes[start:j]))
		i = j
	}
	return chunks
}

// splitLlama3 implements, trying the alternatives in order at each position:
// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|`
// ` ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
func splitLlama3(text string) []string {
	var chunks []string
	runes := []rune(text)
	n := len(runes)
	isNL := func(r rune) bool { return r == '\r' || r == '\n' }
	other := func(r rune) bool { return !isSpaceR(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r) }
	// while returns the end of the run of in() starting at j.
	while := func(j int, in func(rune) bool) int {
		for j < n && in(runes[j]) {
			j++
		}
		return j
	}
	match := func(i int) int { // end of the chunk starting at i
		r := runes[i]
		if r == '\'' {
			for _, suf := range []string{"s", "t", "re", "ve", "m", "ll", "d"} {
				if end := i + 1 + len(suf); end <= n && strings.EqualFold(string(runes[i+1:end]), suf) {
					return end
				}
			}
		}
		// `[^\r\n\p{L}\p{N}]?\p{L}+`
		if !isNL(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r) && i+1 < n && unicode.IsLetter(runes[i+1]) {
			return while(i+1, unicode.IsLetter)
		}
		if unicode.IsLetter(r) {
			return while(i, unicode.IsLetter)
		}
		// `\p{N}{1,3}`
		if unicode.IsNumber(r) {
			return min(while(i, unicode.IsNumber), i+3)
		}
		// ` ?[^\s\p{L}\p{N}]+[\r\n]*`
		j := i
		if r == ' ' {
			j++
		}
		if j < n && other(runes[j]) {
			return while(while(j, other), isNL)
		}
		// whitespace: `\s*[\r\n]+` ends after the run's last newline,
		// `\s+(?!\S)` leaves the last space for the next chunk, `\s+`
		end := while(i, isSpaceR)
		for k := end - 1; k >= i; k-- {
			if isNL(runes[k]) {
				return k + 1
			}
		}
		if end < n && end-i > 1 {
			return end - 1
		}
		return end
	}
	for i := 0; i < n; {
		end := match(i)
		chunks = append(chunks, string(runes[i:end]))
		i = end
	}
	return chunks
}

func isSpaceR(r rune) bool {
	return unicode.IsSpace(r)
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// GPT-2's byte-to-character map.
var (
	byteMapTable   map[byte]rune
	byteUnmapTable map[rune]byte
)

func init() {
	bs := make([]int, 0, 256)
	cs := make([]rune, 0, 256)
	for b := 0x21; b < 0x7F; b++ {
		bs, cs = append(bs, b), append(cs, rune(b))
	}
	for b := 0xA1; b < 0xAD; b++ {
		bs, cs = append(bs, b), append(cs, rune(b))
	}
	for b := 0xAE; b < 0x100; b++ {
		bs, cs = append(bs, b), append(cs, rune(b))
	}
	n := 0
	for b := 0x00; b < 0x100; b++ {
		had := false
		for _, x := range bs {
			if x == b {
				had = true
				break
			}
		}
		if !had {
			bs, cs = append(bs, b), append(cs, rune(256+n))
			n++
		}
	}
	byteMapTable = make(map[byte]rune, len(bs))
	byteUnmapTable = make(map[rune]byte, len(cs))
	for i, b := range bs {
		byteMapTable[byte(b)] = cs[i]
		byteUnmapTable[cs[i]] = byte(b)
	}
}

func byteMap(b byte) rune { return byteMapTable[b] }

func byteUnmap(r rune) (byte, bool) {
	b, ok := byteUnmapTable[r]
	return b, ok
}

// Decode turns ids into bytes through the byte map; control and unknown
// tokens emit nothing.
func (bb *bpeBackend) Decode(ids []int32) (string, error) {
	var sb strings.Builder
	for _, id := range ids {
		if id < 0 || int(id) >= len(bb.v.Tokens) {
			return "", fmt.Errorf("token: decode id %d outside [0,%d)", id, len(bb.v.Tokens))
		}
		piece := bb.v.Tokens[id]
		switch typeAt(bb.v, id) {
		case TypeControl, TypeUnknownTok:
			continue
		case TypeByte:
			raw, ok := bytePieceToken(piece)
			if !ok {
				return "", fmt.Errorf("token: decode: BYTE-typed token %q without the <0xNN> form", piece)
			}
			sb.WriteByte(raw)
		default:
			for _, r := range piece {
				if raw, ok := byteUnmap(r); ok {
					sb.WriteByte(raw)
				} else {
					sb.WriteRune(r)
				}
			}
		}
	}
	return sb.String(), nil
}

func (bb *bpeBackend) Specials() SpecialSet {
	return SpecialSet{BOS: bb.v.BOS, EOS: bb.v.EOS, EOM: bb.v.EOM, EOT: bb.v.EOT, Unk: bb.v.Unk, Pad: bb.v.Pad}
}
