package main

import (
	"strings"
	"testing"
)

// The reply stands apart from the startup lines and the metrics line, and a
// chat model's reasoning apart from its answer.
func TestReplyLayout(t *testing.T) {
	for _, c := range []struct {
		name   string
		chat   bool
		prompt string
		pieces []string
		want   string
	}{
		{"reasoning", true, "<|im_start|>assistant\n<think>", []string{"Hmm.", "</think>", "Paris."},
			"\n<think>\nHmm.\n</think>\n\nParis.\n\n"},
		{"model's own newlines", true, "<think>", []string{"Hmm.\n", "</think>", "\n", "\nParis.\n"},
			"\n<think>\nHmm.\n</think>\n\nParis.\n\n"},
		{"tag and text in one piece", true, "<think>", []string{"Hmm.</think>Paris."},
			"\n<think>\nHmm.\n</think>\n\nParis.\n\n"},
		{"chat without reasoning", true, "<|im_start|>assistant\n", []string{"Par", "is."}, "\nParis.\n\n"},
		{"raw completion is left alone", false, "A tag <think>", []string{" x </think> y"}, "\n x </think> y\n\n"},
		{"empty", true, "", nil, "\n\n"},
	} {
		var out strings.Builder
		r := newReply(&out, c.chat, c.prompt)
		for _, p := range c.pieces {
			r.write(p)
		}
		r.close()
		if out.String() != c.want {
			t.Errorf("%s: %q, want %q", c.name, out.String(), c.want)
		}
	}
}
