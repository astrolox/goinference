package main

import (
	"io"
	"strings"
)

// reply lays out the generated text on the terminal: a blank line before and
// after it and, in chat mode, a model's reasoning set apart from its answer.
type reply struct {
	out   io.Writer
	chat  bool
	last  byte // the last byte written
	after bool // just past </think>: the layout's newlines replace the model's
}

// newReply opens the reply. A chat template that ends by opening a reasoning
// block leaves the tag out of the generated text, so it is shown here.
func newReply(out io.Writer, chat bool, prompt string) *reply {
	r := &reply{out: out, chat: chat}
	r.raw("\n")
	if chat && strings.HasSuffix(strings.TrimRight(prompt, " \n"), "<think>") {
		r.raw("<think>\n")
	}
	return r
}

func (r *reply) raw(s string) {
	if s == "" {
		return
	}
	io.WriteString(r.out, s)
	r.last = s[len(s)-1]
}

func (r *reply) write(text string) {
	const end = "</think>"
	if !r.chat {
		r.raw(text)
		return
	}
	for {
		if r.after {
			text = strings.TrimLeft(text, "\n")
			r.after = text == ""
		}
		before, rest, found := strings.Cut(text, end)
		r.raw(before)
		if !found {
			return
		}
		if r.last != '\n' {
			r.raw("\n")
		}
		r.raw(end + "\n\n")
		r.after, text = true, rest
	}
}

// close ends the reply with a blank line.
func (r *reply) close() {
	if r.last != '\n' {
		r.raw("\n")
	}
	if !r.after {
		r.raw("\n")
	}
}
