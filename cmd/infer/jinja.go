package main

// What the LFM chat templates need on top of the template library: it does
// not parse a conditional expression inside parentheses or a chain of them
// in `set`, and has no `generation` tag. These are rewritten in the template
// text before parsing.

import (
	"strings"

	"github.com/nikolalohinski/gonja/v2/exec"
)

// ifElseName is the function the rewritten conditionals call.
const ifElseName = "goinference_ifelse"

// jinjaIfElse is `a if cond else b` as a call (cond, a, b). Both branches
// are evaluated, which only matters to a branch that fails to evaluate.
func jinjaIfElse(_ *exec.Evaluator, params *exec.VarArgs) *exec.Value {
	if len(params.Args) != 3 {
		return exec.AsValue("")
	}
	if params.Args[0].IsTrue() {
		return params.Args[1]
	}
	return params.Args[2]
}

// adaptTemplate rewrites the tags of a template; text outside tags and
// comments is copied as it is.
func adaptTemplate(src string) string {
	var out strings.Builder
	for i := 0; i < len(src); {
		open := ""
		for _, o := range []string{"{{", "{%", "{#"} {
			if strings.HasPrefix(src[i:], o) {
				open = o
			}
		}
		if open == "" {
			out.WriteByte(src[i])
			i++
			continue
		}
		end := tagEnd(src, i+2, open)
		if end < 0 { // unterminated: the library reports it
			out.WriteString(src[i:])
			break
		}
		body := src[i+2 : end]
		switch {
		case open == "{#":
			out.WriteString(src[i : end+2])
		case open == "{%" && isGenerationTag(body):
			// an empty comment that keeps the tag's whitespace control
			out.WriteString("{#")
			if body != "" && (body[0] == '-' || body[0] == '+') {
				out.WriteByte(body[0])
			}
			out.WriteByte(' ')
			if c := body[len(body)-1]; c == '-' || c == '+' {
				out.WriteByte(c)
			}
			out.WriteString("#}")
		default:
			body = rewriteGroups(body)
			if open == "{%" {
				body = rewriteSetChain(body)
			}
			out.WriteString(open + body + src[end:end+2])
		}
		i = end + 2
	}
	return out.String()
}

func isGenerationTag(body string) bool {
	word := strings.Trim(body, "-+ \t\r\n")
	return word == "generation" || word == "endgeneration"
}

// tagEnd finds where the tag opened by open closes, skipping string
// literals and the braces of dict literals.
func tagEnd(src string, from int, open string) int {
	if open == "{#" {
		if n := strings.Index(src[from:], "#}"); n >= 0 {
			return from + n
		}
		return -1
	}
	closing := map[string]string{"{{": "}}", "{%": "%}"}[open]
	depth := 0
	for i := from; i < len(src); i++ {
		switch c := src[i]; {
		case c == '"' || c == '\'':
			i = stringEnd(src, i)
		case depth == 0 && strings.HasPrefix(src[i:], closing):
			return i
		case c == '{':
			depth++
		case c == '}':
			depth--
		}
	}
	return -1
}

// stringEnd returns the index of the quote closing the literal at i.
func stringEnd(s string, i int) int {
	for j := i + 1; j < len(s); j++ {
		switch s[j] {
		case '\\':
			j++
		case s[i]:
			return j
		}
	}
	return len(s) - 1
}

// rewriteSetChain replaces `a if c else b if d else e` on the right of a
// `set` tag.
func rewriteSetChain(body string) string {
	start, end := 0, len(body)
	if start < end && (body[start] == '-' || body[start] == '+') {
		start++
	}
	if end > start && (body[end-1] == '-' || body[end-1] == '+') {
		end--
	}
	if !strings.HasPrefix(strings.TrimSpace(body[start:end]), "set ") {
		return body
	}
	eq := strings.IndexByte(body[start:end], '=')
	if eq < 0 {
		return body
	}
	rhs := body[start+eq+1 : end]
	elseAt := topWord(rhs, "else", 0)
	if elseAt < 0 || topWord(rhs, "if", elseAt) < 0 {
		return body
	}
	call, ok := conditional(rhs)
	if !ok {
		return body
	}
	return body[:start+eq+1] + " " + call + " " + body[end:]
}

// rewriteGroups replaces every grouping `(a if c else b)` in an expression.
func rewriteGroups(expr string) string {
	var out strings.Builder
	for i := 0; i < len(expr); i++ {
		switch c := expr[i]; c {
		case '"', '\'':
			j := stringEnd(expr, i)
			out.WriteString(expr[i : j+1])
			i = j
		case '(':
			j := groupEnd(expr, i)
			if j < 0 {
				out.WriteString(expr[i:])
				return out.String()
			}
			inner := rewriteGroups(expr[i+1 : j])
			if !isCall(expr[:i]) {
				if call, ok := conditional(inner); ok {
					out.WriteString(call)
					i = j
					continue
				}
			}
			out.WriteString("(" + inner + ")")
			i = j
		default:
			out.WriteByte(c)
		}
	}
	return out.String()
}

func groupEnd(s string, open int) int {
	depth := 0
	for i := open; i < len(s); i++ {
		switch s[i] {
		case '"', '\'':
			i = stringEnd(s, i)
		case '(':
			depth++
		case ')':
			if depth--; depth == 0 {
				return i
			}
		}
	}
	return -1
}

func isWordByte(c byte) bool {
	return c == '_' || c >= '0' && c <= '9' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z'
}

// isCall reports whether a "(" after before opens an argument list.
func isCall(before string) bool {
	before = strings.TrimRight(before, " \t\r\n")
	if before == "" {
		return false
	}
	if c := before[len(before)-1]; c == ')' || c == ']' {
		return true
	}
	start := len(before)
	for start > 0 && isWordByte(before[start-1]) {
		start--
	}
	switch before[start:] {
	case "", "in", "not", "if", "elif", "else", "and", "or", "set", "print":
		return false
	}
	return true
}

// conditional turns `a if c else b` (at the top level of s) into a call.
func conditional(s string) (string, bool) {
	ifAt := topWord(s, "if", 0)
	if ifAt <= 0 {
		return "", false
	}
	elseAt := topWord(s, "else", ifAt+2)
	if elseAt < 0 {
		return "", false
	}
	a, cond, b := s[:ifAt], s[ifAt+2:elseAt], s[elseAt+4:]
	if nested, ok := conditional(b); ok {
		b = nested
	}
	return ifElseName + "(" + strings.TrimSpace(cond) + ", " + strings.TrimSpace(a) + ", " + strings.TrimSpace(b) + ")", true
}

// topWord finds word outside brackets and strings.
func topWord(s, word string, from int) int {
	depth := 0
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '"', '\'':
			i = stringEnd(s, i)
		case '(', '[', '{':
			depth++
		case ')', ']', '}':
			depth--
		default:
			if depth == 0 && i >= from && strings.HasPrefix(s[i:], word) &&
				(i == 0 || !isWordByte(s[i-1])) &&
				(i+len(word) == len(s) || !isWordByte(s[i+len(word)])) {
				return i
			}
		}
	}
	return -1
}
