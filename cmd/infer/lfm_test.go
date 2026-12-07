package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/astrolox/goinference/model"
	"github.com/astrolox/goinference/token"
)

// lfmTextGolden is testdata/lfm*_text_golden.json: tokenizer and chat
// template results to match.
type lfmTextGolden struct {
	Tokenize []struct {
		Text   string  `json:"text"`
		IDs    []int32 `json:"ids"`
		IDsBOS []int32 `json:"ids_bos"`
	} `json:"tokenize"`
	Chat []struct {
		Conversation []Message `json:"conversation"`
		OracleText   string    `json:"oracle_text"`
		OracleIDs    []int32   `json:"oracle_ids"`
	} `json:"chat"`
}

// lfmCase loads one captured model: its golden and its weights' metadata.
func lfmCase(t *testing.T, name string) (lfmTextGolden, model.TokenizerMeta) {
	t.Helper()
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	pattern := map[string]string{
		"lfm25": home + "/models/LiquidAI--LFM2.5-1.2B-Instruct-Q4_K_M.gguf",
		"lfm3":  home + "/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B-GGUF/snapshots/*/LFM3-1.7B-Q4_K_M.gguf",
	}[name]
	paths, _ := filepath.Glob(pattern)
	if len(paths) == 0 {
		t.Skipf("checkpoint missing: %s", pattern)
	}
	raw, err := os.ReadFile("../../testdata/" + name + "_text_golden.json")
	if err != nil {
		t.Fatal(err)
	}
	var g lfmTextGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	w, err := (model.GGUFLoader{}).Load(paths[:1])
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { w.Close() })
	return g, w.TokenizerMeta()
}

func checkLFMTokenizer(t *testing.T, name string) {
	g, m := lfmCase(t, name)
	b, err := token.New(tokenVocabFrom(m))
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range g.Tokenize {
		for _, mode := range []struct {
			special bool
			want    []int32
		}{{false, c.IDs}, {true, c.IDsBOS}} {
			got, err := b.Encode(c.Text, mode.special)
			if err != nil {
				t.Errorf("%q: %v", c.Text, err)
				continue
			}
			if !reflect.DeepEqual(got, mode.want) && (len(got) != 0 || len(mode.want) != 0) {
				t.Errorf("%q add_special=%v:\n got %v\nwant %v", c.Text, mode.special, got, mode.want)
			}
		}
	}
}

func TestLFM25TokenizerMatchesOracle(t *testing.T) { checkLFMTokenizer(t, "lfm25") }

// checkLFMChat renders each captured conversation with the file's own
// template and requires the expected text and ids. The reference's
// /apply-template drops the leading BOS when the tokenizer adds one itself.
func checkLFMChat(t *testing.T, name string) {
	g, m := lfmCase(t, name)
	b, err := token.New(tokenVocabFrom(m))
	if err != nil {
		t.Fatal(err)
	}
	for i, c := range g.Chat {
		text, err := (GonjaRenderer{}).Render(m.ChatTemplate, c.Conversation, true, bosString(m), eosString(m))
		if err != nil {
			t.Fatalf("conversation %d: %v", i, err)
		}
		seen := text
		if m.AddBOS {
			seen = strings.TrimPrefix(text, bosString(m))
		}
		if seen != c.OracleText {
			t.Errorf("conversation %d rendered\n %q\nwant\n %q", i, seen, c.OracleText)
		}
		ids, err := b.Encode(text, true)
		if err != nil {
			t.Fatal(err)
		}
		// equal ids also show BOS appears exactly once
		if !reflect.DeepEqual(ids, c.OracleIDs) {
			t.Errorf("conversation %d ids\n %v\nwant\n %v", i, ids, c.OracleIDs)
		}
	}
}

func TestLFM25ChatMatchesOracle(t *testing.T) { checkLFMChat(t, "lfm25") }

func TestLFM3TokenizerMatchesOracle(t *testing.T) { checkLFMTokenizer(t, "lfm3") }
func TestLFM3ChatMatchesOracle(t *testing.T)      { checkLFMChat(t, "lfm3") }
