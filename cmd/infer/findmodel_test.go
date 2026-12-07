package main

import (
	"os"
	"path/filepath"
	"testing"
)

// TestFindModel: the preferred family wins, then the largest model, then the
// preferred quantisation. The files are empty stand-ins.
func TestFindModel(t *testing.T) {
	cases := []struct {
		name  string
		files []string // "dir index/relative path"
		want  string   // "" = nothing found
	}{
		{"family order beats directory order", []string{
			"0/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
			"1/LiquidAI--LFM2-1.2B-Q4_K_M.gguf",
			"2/models--LiquidAI--LFM3-1.7B-GGUF/snapshots/abc/LFM3-1.7B-Q4_K_M.gguf",
		}, "2/models--LiquidAI--LFM3-1.7B-GGUF/snapshots/abc/LFM3-1.7B-Q4_K_M.gguf"},
		{"LFM2.5 before LFM2", []string{
			"0/LFM2-1.2B-Q4_K_M.gguf",
			"1/LFM2.5-1.2B-Instruct-Q4_K_M.gguf",
		}, "1/LFM2.5-1.2B-Instruct-Q4_K_M.gguf"},
		{"largest SmolLM2, then quantisation", []string{
			"0/SmolLM2-135M-Instruct-Q4_K_M.gguf",
			"2/x/SmolLM2-1.7B-Instruct-F16.gguf",
			"2/x/SmolLM2-1.7B-Instruct-Q4_K_M.gguf",
			"2/y/SmolLM2-360M-Instruct-Q4_K_M.gguf",
		}, "2/x/SmolLM2-1.7B-Instruct-Q4_K_M.gguf"},
		{"safetensors is named by its directory", []string{
			"2/models--TinyLlama--TinyLlama-1.1B-Chat-v1.0/snapshots/abc/model.safetensors",
		}, "2/models--TinyLlama--TinyLlama-1.1B-Chat-v1.0/snapshots/abc/model.safetensors"},
		{"projectors, vision variants, shards and other models are not picked", []string{
			"0/mmproj-LFM2-1.2B-F16.gguf",
			"0/LFM2-VL-1.6B-Q4_K_M.gguf",
			"0/LFM3-8B-Q4_K_M-00001-of-00002.gguf",
			"0/Qwen3-0.6B-Q8_0.gguf",
		}, ""},
	}
	for _, c := range cases {
		root := t.TempDir()
		for _, f := range c.files {
			p := filepath.Join(root, f)
			if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(p, nil, 0o644); err != nil {
				t.Fatal(err)
			}
		}
		dirs := []string{filepath.Join(root, "0"), filepath.Join(root, "1"), filepath.Join(root, "2")}
		want := ""
		if c.want != "" {
			want = filepath.Join(root, c.want)
		}
		if got := findModel(dirs); got != want {
			t.Errorf("%s: found %q, want %q", c.name, got, want)
		}
	}
}
