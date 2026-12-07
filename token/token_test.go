package token

import (
	"encoding/json"
	"fmt"
	"os"
	"math/rand/v2"
	"strings"
	"testing"
	"unicode/utf8"
)

// fixtureVocabSPM builds a small synthetic SPM vocab with byte fallback.
func fixtureVocabSPM() Vocab {
	pieces := []string{"▁the", "▁capital", "▁of", "▁Paris", "▁France", "▁is"}
	scores := []float32{-2.1, -2.9, -3.1, -2.4, -2.2, -3.0}
	toks := []string{"<unk>", "<s>", "</s>", "<0x0A>"}
	var tokens []string
	var types []int32
	var allScores []float32
	// specials first: unk/2/bos/eos, then <0x0A> byte
	tokens = append(tokens, toks[:3]...)
	types = append(types, TypeUnknownTok, TypeControl, TypeControl)
	allScores = append(allScores, 0, 0, 0)
	tokens = append(tokens, "<0x0A>")
	types = append(types, TypeByte)
	allScores = append(allScores, 0)
	for i, p := range pieces {
		tokens = append(tokens, p)
		types = append(types, TypeNormal)
		allScores = append(allScores, scores[i])
	}
	// byte tokens for <0x00>..<0xFF> so fallback works
	for x := 0; x < 0x100; x++ {
		tokens = append(tokens, fmt.Sprintf("<0x%02X>", x))
		types = append(types, TypeByte)
		allScores = append(allScores, 0)
	}
	// singles every char carries a scored piece in real SPM vocabs (incl.
	// the metaspace ▁) with LOW scores so longer pieces win the merge
	for _, p := range strings.Split("▁|a|b|e|f|h|i|l|n|o|p|r|s|t|c|F|z| ", "|") {
		tokens = append(tokens, p)
		types = append(types, TypeNormal)
		allScores = append(allScores, -14)
	}
	// intermediates: the merge chain up to "▁the" (score-ladder; the heap
	// pops the largest merged-piece score first)
	inters := []struct {
		p string
		s float32
	}{
		{"th", -10}, {"the", -8}, {"he", -10},
		{"▁t", -11}, {"▁th", -9}, {"▁the", -2.1},
		{"ca", -10}, {"al", -10}, {"capital", -6},
		{"ital", -10}, {"isi", -10}, {"is", -10},
	}
	for _, e := range inters {
		tokens = append(tokens, e.p)
		types = append(types, TypeNormal)
		allScores = append(allScores, e.s)
	}
	// byte tokens (the fallback tier) — after the scored pieces so the
	// piece lookups stay scoreable above
	// single-char pieces (real SPM vocabs always carry every character)
	for _, ch := range "abcdefghinorstuvxpА-z " {
		_ = ch
	}
	for _, ch := range []rune("abcdefghinorstuvxpАz ") {
		tokens = append(tokens, string(ch))
		types = append(types, TypeNormal)
		allScores = append(allScores, -4.0)
	}
	return Vocab{
		Tokens: tokens, Scores: allScores, Types: types, Model: "llama",
		BOS: 1, EOS: 2, Unk: 0, AddBOS: false, AddEOS: false, AddSpacePrefix: true,
	}
}

func TestSPMRoundTrip(t *testing.T) {
	b, err := New(fixtureVocabSPM())
	if err != nil {
		t.Fatal(err)
	}
	texts := []string{
		"the capital of France",
		" Paris is nice",
		"",
		"Ünicode ✓家 bytes…",
	}
	for _, text := range texts {
		ids, err := b.Encode(text, false)
		if err != nil {
			t.Fatalf("encode %q: %v", text, err)
		}
		got, err := b.Decode(ids)
		if err != nil {
			t.Fatal(err)
		}
		if got != text {
			t.Fatalf("round trip: got %q want %q", got, text)
		}
	}
}

func TestSPMViterbiOrdering(t *testing.T) {
	b, err := New(fixtureVocabSPM())
	if err != nil {
		t.Fatal(err)
	}
	ids, err := b.Encode("capital", false)
	if err != nil {
		t.Fatal(err)
	}
	// normalization adds the ▁ prefix; pieces missing from the vocabulary come
	// out as bytes
	var parts []string
	for _, id := range ids {
		parts = append(parts, fmt.Sprint(id))
	}
	t.Logf("capital ids: %v (%v)", ids, strings.Join(parts, ","))
	got, err := b.Decode(ids)
	if got != "capital" {
		t.Fatalf("normalize: got %q want %q (the first-piece ▁ strip per the reference detokenize)", got, "capital")
	}
}

func TestSPMDecodeSpecialsSilent(t *testing.T) {
	b, err := New(fixtureVocabSPM())
	if err != nil {
		t.Fatal(err)
	}
	// id 2 is a control token and decodes to nothing
	out, err := b.Decode([]int32{5, 2, 5}) // id 5 is "▁the"
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(out, "</s>") || strings.Contains(out, "<s>") {
		t.Fatalf("specials leaked: %q", out)
	}
}

// byte fallback must reassemble
func TestSPMByteFallbackSplitCodepoints(t *testing.T) {
	nv := fixtureVocabSPM()
	nv.AddSpacePrefix = false // "家" plain: 3 bytes, no ▁
	b, err := New(nv)
	if err != nil {
		t.Fatal(err)
	}
	// "家" is a 3-byte rune, no piece matches each byte but the bytes
	// combine: encode "家" → 3 <0xNN> tokens → decode = "家"
	ids, err := b.Encode("家", false)
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) != 3 {
		t.Fatalf("byte fallback count %d, want 3", len(ids))
	}
	got, err := b.Decode(ids)
	if got != "家" {
		t.Fatalf("byte reassembly: %q", got)
	}
}

// -----------------------------------------------------------------------
// byte-level BPE — fixture vocab with GPT-2-style pieces.

func fixtureVocabBPE() Vocab {
	// pieces in their GPT-2-mapped forms (Ġ = the mapped 0x20 byte)
	merges := []string{
		"t h",      // th
		"th e",     // the
		"Ġt he",    // Ġthe
		"ĠFr ance", // ĠFrance
		"ĠPa ris",  // ĠParis
	}
	toks := []string{"<unk>", "<s>", "</s>", "<0x0A>"}
	var tokens []string
	var types []int32
	tokens = append(tokens, toks[:3]...)
	types = append(types, TypeUnknownTok, TypeControl, TypeControl)
	tokens = append(tokens, "<0x0A>")
	types = append(types, TypeByte)
	// byte tier for all 0x00..0xFF
	for x := 0; x < 0x100; x++ {
		tokens = append(tokens, fmt.Sprintf("<0x%02X>", x))
		types = append(types, TypeByte)
	}
	// singles (mapped alphabet incl. Ġ) + the merge-ready pieces
	extras := []string{"t", "h", "e", "Ġ", "F", "r", "a", "n", "c", "s", "i", "P",
		"th", "the", "Ġt", "he", "Ġthe", "ĠFr", "ance", "ĠFrance", "ĠPa", "ris", "ĠParis"}
	for _, p := range extras {
		tokens = append(tokens, p)
		types = append(types, TypeNormal)
	}
	return Vocab{
		Tokens: tokens, Types: types, Model: "gpt2", Pre: "gpt2", Merges: merges,
		BOS: 1, EOS: 2, Unk: 0, AddBOS: false, AddEOS: false,
	}
}

func TestBPERoundTrip(t *testing.T) {
	v := fixtureVocabBPE()
	b, err := New(v)
	if err != nil {
		t.Fatal(err)
	}
	texts := []string{
		"the capital of France",
		"The quick brown fox",
		"",
		"Paris }, 2024! ✓家",
	}
	for _, text := range texts {
		ids, err := b.Encode(text, false)
		if err != nil {
			t.Fatalf("encode %q: %v", text, err)
		}
		got, err := b.Decode(ids)
		if err != nil {
			t.Fatal(err)
		}
		if got != text {
			t.Fatalf("round trip: got %q want %q", got, text)
		}
	}
}

func TestBPEPreSplitGPT2(t *testing.T) {
	// gpt2 splitting: contractions, words, digits, punctuation runs and trailing
	// space
	cases := []struct {
		in   string
		want []string
	}{
		{"Hello's", []string{"Hello", "'s"}},
		{"big ll", []string{"big", " ll"}},
		{"to ve", []string{"to", " ve"}},
		{"a1b", []string{"a", "1", "b"}},
		{"  ", []string{"  "}}, // trailing whitespace is one \s+ piece
		{"word ", []string{"word", " "}},
		{"fun!!", []string{"fun", "!!"}},
		{"a  b", []string{"a", " ", " b"}},
	}
	for _, tc := range cases {
		got := splitGPT2(tc.in)
		if !eqStrs(got, tc.want) {
			t.Errorf("gpt2 split %q = %v, want %v", tc.in, got, tc.want)
		}
	}
}

// smollmGolden is testdata/smollm2_tokenizer_golden.json: text split and
// encoded by SmolLM2's own tokenizer.
type smollmGolden struct {
	Artifact string `json:"artifact"`
	Cases    []struct {
		Text   string   `json:"text"`
		Chunks []string `json:"chunks"`
		IDs    []int32  `json:"ids"`
	} `json:"cases"`
}

// TestBPEPreSplitSmolLM checks the smollm splitter chunk for chunk: one chunk
// per number character, case-sensitive contractions, non-ASCII letters and
// numbers, and whitespace runs.
func TestBPEPreSplitSmolLM(t *testing.T) {
	raw, err := os.ReadFile("../testdata/smollm2_tokenizer_golden.json")
	if err != nil {
		t.Fatal(err)
	}
	var g smollmGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	for _, c := range g.Cases {
		if c.Chunks == nil {
			continue // a case with special tokens, covered by the encode check
		}
		got := splitSmolLM(c.Text)
		if len(got) == 0 && len(c.Chunks) == 0 {
			continue
		}
		if !eqStrs(got, c.Chunks) {
			t.Errorf("smollm split %q = %q, want %q", c.Text, got, c.Chunks)
		}
	}
}

// TestBPEPreSplitGPT2MatchesHF checks the gpt2 splitter chunk for chunk:
// case-sensitive contractions, non-ASCII numbers and Unicode whitespace.
func TestBPEPreSplitGPT2MatchesHF(t *testing.T) {
	raw, err := os.ReadFile("../testdata/gpt2_pretokenizer_golden.json")
	if err != nil {
		t.Fatal(err)
	}
	var g struct {
		Cases []struct {
			Text   string   `json:"text"`
			Chunks []string `json:"chunks"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	for _, c := range g.Cases {
		got := splitGPT2(c.Text)
		if len(got) == 0 && len(c.Chunks) == 0 {
			continue
		}
		if !eqStrs(got, c.Chunks) {
			t.Errorf("gpt2 split %q = %q, want %q", c.Text, got, c.Chunks)
		}
	}
}

func eqStrs(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestBPEMergesSpanNeverChunks(t *testing.T) {
	v := fixtureVocabBPE()
	b, _ := New(v)
	ids, err := b.Encode("the capital", false)
	if err != nil {
		t.Fatal(err)
	}
	_ = ids
	// decode must round-trip "the capital" exactly (merges can't bridge
	// the "the"→" capital" chunk boundary)
	got, _ := b.Decode(ids)
	if got != "the capital" {
		t.Fatalf("chunk-span control: %q", got)
	}
}

// -----------------------------------------------------------------------
// Streaming detokenizer: never emits invalid UTF-8, and characters split over
// ids reassemble.

func TestDetokSplitCodepoints(t *testing.T) {
	nv := fixtureVocabSPM()
	nv.AddSpacePrefix = false
	b, err := New(nv)
	if err != nil {
		t.Fatal(err)
	}
	d := NewDetokenizer(b)
	// encode "家" (bytes as fallback ids); decode one id at a time through
	// the detokenizer: nothing until complete
	ids, err := b.Encode("家", false)
	if err != nil || len(ids) != 3 {
		t.Fatalf("precondition: %v (%d ids)", err, len(ids))
	}
	var out strings.Builder
	for _, id := range ids {
		text, err := d.Push(id)
		if err != nil {
			t.Fatal(err)
		}
		out.WriteString(text)
		if i := len([]byte(out.String())); i >= 1 {
			if !isValidUTF8([]byte(out.String())) {
				t.Fatalf("invalid prefix emitted at step for id %d: %q", id, out.String())
			}
		}
	}
	if out.String() != "家" {
		t.Fatalf("streamed %q", out.String())
	}
	if d.Flush() != "" {
		t.Fatalf("flush leftover: %q", d.Flush())
	}
}

func TestDetokSPMNormalText(t *testing.T) {
	b, err := New(fixtureVocabSPM())
	if err != nil {
		t.Fatal(err)
	}
	d := NewDetokenizer(b)
	ids, err := b.Encode("the capital of Paris", false)
	if err != nil {
		t.Fatal(err)
	}
	var got strings.Builder
	for _, id := range ids {
		text, _ := d.Push(id)
		got.WriteString(text)
	}
	got.WriteString(d.Flush())
	if got.String() != "the capital of Paris" {
		t.Fatalf("streamed %q, want %q (the first-piece strip)", got.String(), "the capital of Paris")
	}
}

func TestDetokSPMByteSplitRuns(t *testing.T) {
	b, err := New(fixtureVocabSPM())
	if err != nil {
		t.Fatal(err)
	}
	d := NewDetokenizer(b)
	// a 4-byte emoji as bytes: every byte arrives as its own id; the
	// detokenizer emits nothing incomplete
	ids, err := b.Encode("🎯", false)
	if err != nil || len(ids) < 2 {
		t.Fatalf("precondition %v %d", err, len(ids))
	}
	var interim strings.Builder
	for i := 0; i < len(ids)-1; i++ {
		text, err := d.Push(ids[i])
		if err != nil {
			t.Fatal(err)
		}
		interim.WriteString(text)
		if isValidUTF8([]byte(interim.String())) && interim.String() != "" {
			t.Fatalf("partial rune emitted at byte %d: %q", i, interim.String())
		}
	}
	last, err := d.Push(ids[len(ids)-1])
	if err != nil {
		t.Fatal(err)
	}
	total := interim.String() + last
	if total != "🎯" {
		t.Fatalf("final: %q", total)
	}
}

// Stop strings: partial matches are held across pushes, and the matched text
// is not emitted by default.
func TestStopDetectorBasic(t *testing.T) {
	s := NewStopDetector([]string{" the end", "GO."}, false)
	out, stop := s.Push("What happens")
	if stop {
		t.Fatal("no stop should trigger yet")
	}
	if out != "What happens" {
		t.Fatalf("unchanged piece: %q", out)
	}
	out2, stop := s.Push(" at th")
	if stop {
		t.Fatal("partial match must hold back, not stop")
	}
	if out2 != " at" {
		t.Fatalf("held the stop-prefix tail unexpectedly: %q", out2)
	}
	out3, stop := s.Push("e end NOW")
	if !stop {
		t.Fatalf("the stop completes across the held candidate")
	}
	if out3 != "" {
		t.Fatalf("the match must not emit by default: %q", out3)
	}
}

// includeStop emits the matched text; a stream that ends without a stop
// releases the held text.
func TestStopDetectorCompleteAtEnd(t *testing.T) {
	s := NewStopDetector([]string{"|end|"}, true)
	_, _ = s.Push("hello")
	out, stop := s.Push("|end|")
	if !stop {
		t.Fatal("must stop")
	}
	if !strings.Contains(out, "|end|") {
		t.Fatalf("includeStop must emit the match: %q", out)
	}
	s2 := NewStopDetector([]string{"MISSING"}, false)
	a, _ := s2.Push("part")
	bx := s2.Flush()
	if a+bx != "part" {
		t.Fatalf("flush holds candidate: %q+%q", a, bx)
	}
}

// round-trip fuzz over random text, for both backends
func TestRoundTripFuzz(t *testing.T) {
	rnd := rand.New(rand.NewPCG(7, 12))
	runePool := []rune{
		'a', 'b', 'z', ' ', 'T', 'Ⅹ', '日', '本',
		0x2000, 0x1F600, 0x10FFFF, '\t', '\n', 0x00, 0x7F,
	}
	for iter := 0; iter < 64; iter++ {
		var sb strings.Builder
		n := 1 + rnd.IntN(24)
		for i := 0; i < n; i++ {
			sb.WriteRune(runePool[rnd.IntN(len(runePool))])
		}
		text := sb.String()
		for _, fix := range []func() (Backend, error){
			func() (Backend, error) { return New(fixtureVocabSPM()) },
			func() (Backend, error) { return New(fixtureVocabBPE()) },
		} {
			b, err := fix()
			if err != nil {
				t.Fatal(err)
			}
			ids, err := b.Encode(text, false)
			if err != nil {
				t.Errorf("encode %q: %v", text, err)
				continue
			}
			got, err := b.Decode(ids)
			if err != nil {
				t.Errorf("decode %q: %v", text, err)
				continue
			}
			if got != text {
				t.Errorf("round trip %q → %q", text, got)
			}
		}
	}
}

func isValidUTF8(b []byte) bool { return utf8.Valid(b) }
