package token

import (
	"reflect"
	"testing"
)

// lfm2Vocab has merges that stop at ["Ġa","b"] although "Ġab" is itself an
// entry: only "ignore merges" reaches it.
func lfm2Vocab(pre string) Vocab {
	return Vocab{
		Model: "gpt2", Pre: pre,
		Tokens: []string{"<|startoftext|>", "<|im_start|>", "Ġ", "a", "b", "Ġa", "Ġab"},
		Types:  []int32{TypeControl, TypeControl, TypeNormal, TypeNormal, TypeNormal, TypeNormal, TypeNormal},
		Merges: []string{"Ġ a"},
		BOS:    0, EOS: -1, AddBOS: true,
	}
}

func encodeIDs(t *testing.T, v Vocab, text string, special bool) []int32 {
	t.Helper()
	b, err := New(v)
	if err != nil {
		t.Fatal(err)
	}
	ids, err := b.Encode(text, special)
	if err != nil {
		t.Fatal(err)
	}
	return ids
}

func TestLFM2WholeChunkEntrySkipsMerges(t *testing.T) {
	if got := encodeIDs(t, lfm2Vocab("lfm2"), " ab", false); !reflect.DeepEqual(got, []int32{6}) {
		t.Fatalf("lfm2: ids %v, want [6]", got)
	}
	// llama3 keeps the rank-ordered merges: no whole-chunk shortcut
	if got := encodeIDs(t, lfm2Vocab("llama3"), " ab", false); !reflect.DeepEqual(got, []int32{5, 4}) {
		t.Fatalf("llama3: ids %v, want [5 4]", got)
	}
}

// BOS is prepended to text that starts with another control token, and an
// explicit BOS is not doubled.
func TestLFM2AddBOSUnlessAlreadyThere(t *testing.T) {
	v := lfm2Vocab("lfm2")
	if got := encodeIDs(t, v, "<|im_start|> ab", true); !reflect.DeepEqual(got, []int32{0, 1, 6}) {
		t.Fatalf("control first: ids %v, want [0 1 6]", got)
	}
	if got := encodeIDs(t, v, "<|startoftext|> ab", true); !reflect.DeepEqual(got, []int32{0, 6}) {
		t.Fatalf("BOS first: ids %v, want [0 6]", got)
	}
}

// Cases follow the llama3 split pattern, which lfm2 shares.
func TestSplitLlama3FollowsThePattern(t *testing.T) {
	for _, c := range []struct {
		in   string
		want []string
	}{
		{"The capital of", []string{"The", " capital", " of"}},
		{"a\tb (c)", []string{"a", "\tb", " (", "c", ")"}},
		{"I'LL 'x '", []string{"I", "'LL", " '", "x", " '"}},
		{"pay 12345 now", []string{"pay", " ", "123", "45", " now"}},
		{"x² ½ⅫⅫⅫ", []string{"x", "²", " ", "½ⅫⅫ", "Ⅻ"}},
		{"a.\r\nb", []string{"a", ".\r\n", "b"}},
		{"a  \n\n  b", []string{"a", "  \n\n", " ", " b"}},
		{"a   ", []string{"a", "   "}},
		{"a   1", []string{"a", "  ", " ", "1"}},
		{"\n", []string{"\n"}},
	} {
		if got := splitLlama3(c.in); !reflect.DeepEqual(got, c.want) {
			t.Errorf("%q: %q, want %q", c.in, got, c.want)
		}
	}
}
