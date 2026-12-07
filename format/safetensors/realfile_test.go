package safetensors

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/astrolox/goinference/format"
)

// realSTPath finds a cached Qwen2.5-0.5B-Instruct checkpoint, skipping when
// absent.
func realSTPath(t *testing.T) (string, string) {
	t.Helper()
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	base := home + "/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots"
	dirs, err := os.ReadDir(base)
	if err != nil {
		t.Skip("HF cache checkpoint not present")
	}
	for _, d := range dirs {
		p := filepath.Join(base, d.Name(), "model.safetensors")
		if st, err := os.Stat(p); err == nil && st.Size() > 1<<20 {
			tok := filepath.Join(base, d.Name(), "tokenizer.json")
			if _, err := os.Stat(tok); err != nil {
				t.Skipf("sidecar tokenizer.json missing at %s", d.Name())
			}
			return p, tok
		}
	}
	t.Skip("no usable snapshot found")
	return "", ""
}

// TestRealQwen25Safetensors parses a real checkpoint and checks that its
// sidecar files are present.
func TestRealQwen25Safetensors(t *testing.T) {
	modelPath, tokPath := realSTPath(t)
	c, err := Open(modelPath)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer c.Close()

	// Every tensor must have an accepted dtype and sensible dimensions.
	dtypeHist := map[string]int{}
	var total int64
	for i, tr := range c.Tensors {
		if tr.Dtype != format.Dtype(0) && tr.Dtype != format.Dtype(1) && tr.Dtype != format.Dtype(30) {
			t.Fatalf("tensor %d %q dtype id %d is outside the accepted set", i, tr.Name, tr.Dtype)
		}
		if len(tr.Data) == 0 {
			t.Fatalf("tensor %d %q has empty data", i, tr.Name)
		}
		total += int64(len(tr.Data))
		for _, n := range tr.Name {
			if n <= ' ' || n >= 0x7F {
				t.Fatalf("tensor name %q has a control byte", tr.Name)
			}
		}
		dtypeHist[tr.Name[strings.LastIndex(tr.Name, ".")+1:]]++
	}
	st, err := os.Stat(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("parsed %d tensors, %d tensor bytes, file %d B", len(c.Tensors), total, st.Size())
	t.Logf("name-suffix sample histogram (first iteration only, diagnostic): %d entries", len(dtypeHist))

	// Spot-check the embedding's size: bf16, 151936 × 896 × 2 bytes.
	emb, err := c.Tensor("model.embed_tokens.weight")
	if err != nil {
		t.Fatalf("embed_tokens missing: %v", err)
	}
	if len(emb.Data) != 151936*896*2 {
		t.Fatalf("embed span %d, want %d", len(emb.Data), 151936*896*2)
	}
	if !reflectDims(emb.Dims, []int64{151936, 896}) {
		t.Fatalf("embed dims %v, want [151936 896] (HF [vocab, hidden])", emb.Dims)
	}

	// Sidecar files.
	if _, err := os.Stat(tokPath); err != nil {
		t.Fatalf("tokenizer.json missing: %v", err)
	}
	if b, err := os.ReadFile(tokPath); err != nil || !bytes.Contains(b[:32], []byte("{")) {
		t.Fatalf("tokenizer.json is not JSON: %v", err)
	}
}

func reflectDims(got, want []int64) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if got[i] != want[i] {
			return false
		}
	}
	return true
}
