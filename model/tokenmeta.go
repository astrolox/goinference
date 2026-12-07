package model

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"

	"github.com/astrolox/goinference/format"
)

// TokenizerMeta is the checkpoint's tokenizer data, copied out at load. model
// does not depend on token; the caller passes this to the tokenizer.
type TokenizerMeta struct {
	Model string // "llama"/"spm", "gpt2"/"bpe", ...
	Pre   string // pre-tokenizer name (BPE)

	Tokens []string
	Scores []float32
	Types  []int32

	Merges []string // BPE merges, "left right"; index = rank

	BOS, EOS, EOM, EOT, Unk, Pad int32 // -1 when absent, never inferred
	AddBOS, AddEOS               bool
	AddSpacePrefix               bool // true by default for SentencePiece
	ChatTemplate                 string
}

const unsetSpecial int32 = -1

func i32of(kv map[string]format.TypedValue, key string) int32 {
	v, ok := kv[key]
	if !ok || v.Kind != format.KindInt32 && v.Kind != format.KindUint32 {
		return unsetSpecial
	}
	switch v.Kind {
	case format.KindInt32:
		return v.Scalar.(int32)
	default:
		return int32(v.Scalar.(uint32))
	}
}

func boolOf(kv map[string]format.TypedValue, key string, def bool) bool {
	v, ok := kv[key]
	if !ok || v.Kind != format.KindBool {
		return def
	}
	return v.Scalar.(bool)
}

func strOf(kv map[string]format.TypedValue, key string) string {
	v, ok := kv[key]
	if !ok || v.Kind != format.KindString {
		return ""
	}
	return v.String
}

// tokenizerMetaFromKV fills the meta from GGUF metadata. Special ids stay -1
// when absent; add_space_prefix defaults to true for SentencePiece.
func tokenizerMetaFromKV(kv map[string]format.TypedValue) (TokenizerMeta, error) {
	var m TokenizerMeta
	tm, ok := kv["tokenizer.ggml.model"]
	if ok && tm.Kind == format.KindString {
		m.Model = tm.String
	}
	m.Pre = strOf(kv, "tokenizer.ggml.pre")
	toks, ok := kv["tokenizer.ggml.tokens"]
	if ok && toks.Kind == format.KindArray {
		for _, e := range toks.Array {
			m.Tokens = append(m.Tokens, e.String)
		}
	}
	if mg, ok := kv["tokenizer.ggml.merges"]; ok && mg.Kind == format.KindArray {
		for _, e := range mg.Array {
			m.Merges = append(m.Merges, e.String)
		}
	}
	if sc, ok := kv["tokenizer.ggml.scores"]; ok && sc.Kind == format.KindArray {
		for _, e := range sc.Array {
			m.Scores = append(m.Scores, scalarF32(e))
		}
	}
	if ty, ok := kv["tokenizer.ggml.token_type"]; ok && ty.Kind == format.KindArray {
		for _, e := range ty.Array {
			m.Types = append(m.Types, int32(scalarU32(e)))
		}
	}
	m.BOS = i32of(kv, "tokenizer.ggml.bos_token_id")
	m.EOS = i32of(kv, "tokenizer.ggml.eos_token_id")
	m.EOM = i32of(kv, "tokenizer.ggml.eom_token_id")
	m.EOT = i32of(kv, "tokenizer.ggml.eot_token_id")
	m.Unk = i32of(kv, "tokenizer.ggml.unk_token_id")
	m.Pad = i32of(kv, "tokenizer.ggml.padding_token_id")
	m.AddBOS = boolOf(kv, "tokenizer.ggml.add_bos_token", false)
	m.AddEOS = boolOf(kv, "tokenizer.ggml.add_eos_token", false)
	m.AddSpacePrefix = boolOf(kv, "tokenizer.ggml.add_space_prefix", spmFamily(m.Model))
	m.ChatTemplate = strOf(kv, "tokenizer.chat_template")
	return m, nil
}

func spmFamily(model string) bool { return model == "llama" || model == "spm" }

func scalarU32(tv format.TypedValue) uint32 {
	switch tv.Scalar.(type) {
	case uint32:
		return tv.Scalar.(uint32)
	case uint8:
		return uint32(tv.Scalar.(uint8))
	case int32:
		return uint32(tv.Scalar.(int32))
	default:
		return 0
	}
}

func scalarF32(tv format.TypedValue) float32 {
	switch tv.Scalar.(type) {
	case float32:
		return tv.Scalar.(float32)
	case int32:
		return float32(tv.Scalar.(int32))
	default:
		return 0
	}
}

// TokenizerMeta returns the tokenizer data; the arrays are not copied.
func (w *Weights) TokenizerMeta() TokenizerMeta {
	return w.meta
}

// Meta returns the whole metadata struct.
func (w *Weights) Meta() TokenizerMeta { return w.meta }

// attachMeta attaches the metadata after the loader's resolve.
func attachMeta(w *Weights, meta TokenizerMeta) {
	w.meta = meta
}

// loadSidecarMeta reads the vocabulary, merges and special ids from
// tokenizer.json and config.json. merges[i] is "left right" and i is its
// rank.
func loadSidecarMeta(dir string) (TokenizerMeta, error) {
	var m TokenizerMeta
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		return m, fmt.Errorf("model: tokenizer meta: %w", err)
	}
	// tokenizer.json
	tjPath := filepath.Join(dir, "tokenizer.json")
	tjr, err := os.ReadFile(tjPath)
	if err != nil {
		return m, fmt.Errorf("model: tokenizer meta: %w", err)
	}
	var tj struct {
		Model struct {
			Type   string            `json:"type"`
			Vocab  map[string]uint32 `json:"vocab"`
			Merges []any             `json:"merges"`
		} `json:"model"`
		Added []struct {
			ID      uint32 `json:"id"`
			Content string `json:"content"`
			Special bool   `json:"special"`
		} `json:"added_tokens"`
		PreTokenizer json.RawMessage `json:"pre_tokenizer"`
	}
	if err := json.Unmarshal(tjr, &tj); err != nil {
		return m, fmt.Errorf("model: tokenizer.json: %w", err)
	}
	if tj.Model.Type != "BPE" {
		return m, fmt.Errorf("model: tokenizer.json model type %q — only byte-level BPE is supported for safetensors", tj.Model.Type)
	}
	m.Model = "gpt2" // byte-level BPE
	n := len(tj.Model.Vocab)
	for _, at := range tj.Added {
		n = max(n, int(at.ID)+1)
	}
	m.Tokens = make([]string, n)
	m.Types = make([]int32, n)
	for i := range m.Types {
		m.Types[i] = 1 // NORMAL
	}
	for piece, id := range tj.Model.Vocab {
		if int(id) < len(m.Tokens) {
			m.Tokens[id] = piece
		}
	}
	for _, mv := range tj.Model.Merges {
		switch mv := mv.(type) {
		case string:
			m.Merges = append(m.Merges, mv)
		case []any:
			parts := make([]string, 0, len(mv))
			for _, p := range mv {
				if s, ok := p.(string); ok {
					parts = append(parts, s)
				}
			}
			m.Merges = append(m.Merges, parts[0]+" "+parts[1])
		}
	}
	m.Pre = preFromTokenizerJSON(tj.PreTokenizer)
	tmpl, err := sidecarChatTemplate(dir)
	if err != nil {
		return m, err
	}
	m.ChatTemplate = tmpl
	// Special ids come from config.json, never inferred.
	m.BOS = sidecarSpecialID(dir, "bos_token_id")
	m.EOS = sidecarSpecialID(dir, "eos_token_id")
	m.Pad = sidecarSpecialID(dir, "pad_token_id")
	m.Unk = sidecarSpecialID(dir, "unk_token_id")
	// Added tokens: control for specials, user-defined for the others, at their
	// own ids.
	for _, at := range tj.Added {
		id := int(at.ID)
		m.Tokens[id] = at.Content
		if at.Special {
			m.Types[id] = 3 // CONTROL
		} else {
			m.Types[id] = 4 // USER_DEFINED
		}
	}
	return m, nil
}

// sidecarChatTemplate reads the HF chat template: tokenizer_config.json's
// chat_template (a string, or a list of named templates of which
// "default" is the one applied), else a chat_template.jinja file. Neither
// present is no template, as for a GGUF without tokenizer.chat_template.
func sidecarChatTemplate(dir string) (string, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "tokenizer_config.json"))
	if err == nil {
		var tc struct {
			ChatTemplate json.RawMessage `json:"chat_template"`
		}
		if err := json.Unmarshal(raw, &tc); err != nil {
			return "", fmt.Errorf("model: tokenizer_config.json: %w", err)
		}
		if len(tc.ChatTemplate) > 0 && string(tc.ChatTemplate) != "null" {
			var one string
			if json.Unmarshal(tc.ChatTemplate, &one) == nil {
				return one, nil
			}
			var named []struct {
				Name     string `json:"name"`
				Template string `json:"template"`
			}
			if err := json.Unmarshal(tc.ChatTemplate, &named); err != nil {
				return "", fmt.Errorf("model: tokenizer_config.json chat_template: %w", err)
			}
			for _, t := range named {
				if t.Name == "default" {
					return t.Template, nil
				}
			}
			return "", fmt.Errorf("model: tokenizer_config.json chat_template: %d named templates, none named \"default\"", len(named))
		}
	} else if !os.IsNotExist(err) {
		return "", fmt.Errorf("model: tokenizer_config.json: %w", err)
	}
	jr, err := os.ReadFile(filepath.Join(dir, "chat_template.jinja"))
	if err == nil {
		return string(jr), nil
	}
	if !os.IsNotExist(err) {
		return "", fmt.Errorf("model: chat_template.jinja: %w", err)
	}
	return "", nil
}

// hfPreTokenizers maps a tokenizer.json pre_tokenizer to the name GGUF uses.
// The whole form must match, except trim_offsets.
var hfPreTokenizers = []struct {
	name string
	form string
}{
	{"gpt2", `{"type":"ByteLevel","add_prefix_space":false,"use_regex":true}`},
	{"smollm", `{"type":"Sequence","pretokenizers":[{"type":"Digits","individual_digits":true},` +
		`{"type":"ByteLevel","add_prefix_space":false,"use_regex":true}]}`},
	{"llama3", `{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":` +
		`"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},` +
		`"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]}`},
	{"qwen2", `{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":` +
		`"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},` +
		`"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]}`},
}

// preFromTokenizerJSON names the declared pre_tokenizer. An unknown form is
// named by its JSON, so the tokenizer refuses it instead of splitting with
// the wrong rules.
func preFromTokenizerJSON(raw json.RawMessage) string {
	got := canonicalPreTokenizer(raw)
	for _, p := range hfPreTokenizers {
		if got == canonicalPreTokenizer(json.RawMessage(p.form)) {
			return p.name
		}
	}
	if len(raw) == 0 {
		return "tokenizer.json pre_tokenizer: absent"
	}
	return "tokenizer.json pre_tokenizer: " + got
}

// canonicalPreTokenizer re-encodes the JSON with sorted keys and without
// trim_offsets.
func canonicalPreTokenizer(raw json.RawMessage) string {
	var v any
	if len(raw) == 0 || json.Unmarshal(raw, &v) != nil {
		return string(raw)
	}
	var strip func(any)
	strip = func(v any) {
		switch v := v.(type) {
		case map[string]any:
			delete(v, "trim_offsets")
			for _, e := range v {
				strip(e)
			}
		case []any:
			for _, e := range v {
				strip(e)
			}
		}
	}
	strip(v)
	out, err := json.Marshal(v)
	if err != nil {
		return string(raw)
	}
	return string(out)
}

func sidecarSpecialID(dir, key string) int32 {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return unsetSpecial
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return unsetSpecial
	}
	v, ok := cfg[key]
	if !ok {
		return unsetSpecial
	}
	switch v := v.(type) {
	case float64:
		return int32(v)
	case string:
		// id rendered as a string occasionally in sidecars
		if n, err := strconv.Atoi(v); err == nil {
			return int32(n)
		}
	}
	return unsetSpecial
}
