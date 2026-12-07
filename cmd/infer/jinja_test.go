package main

import (
	"testing"

	"github.com/nikolalohinski/gonja/v2/exec"
)

// The constructs the LFM chat templates use that the template library does
// not handle by itself.
func TestTemplateConstructs(t *testing.T) {
	for _, c := range []struct{ src, want string }{
		{`{{ "x" + ("n" if false else "y") + "z" }}`, "xyz"},
		{`{%- set a = "x" + ("\n" if a else "") + "List: [" -%}{{ a }}`, "xList: ["},
		{`{{ ("a)b" if true else "(if else)") }}`, "a)b"},
		{`{{ "q" not in ("q" if true else "") }}`, "False"},
		{`{{ ("o" + ("i" if true else "e") if true else "n") }}`, "oi"},
		{`text (if this else that) stays`, "text (if this else that) stays"},
		{`{%- set t = a if a is defined else b if b is defined else "c" -%}{{ t }}`, "c"},
		{`{% set b = "B" %}{%- set t = a if a is defined else b if b is defined else "c" %}{{ t }}`, "B"},
		{`{% if "a" is string %}s{% endif %}{% if 1 is not string %}n{% endif %}`, "sn"},
		{`{% if x is none %}0{% endif %}{% if true is boolean %}b{% endif %}`, "0b"},
		{`{% set d = {"k": 1} %}{% if d is mapping %}m{% endif %}{% if [1] is sequence %}q{% endif %}{% if [1] is iterable %}i{% endif %}{% if [1] is mapping %}!{% endif %}`, "mqi"},
		{"a\n{%- generation -%}\n b {%- endgeneration -%}\nc", "abc"},
	} {
		out, err := renderChatTemplate(c.src, exec.EmptyContext())
		if err != nil {
			t.Errorf("%q: %v", c.src, err)
			continue
		}
		if out != c.want {
			t.Errorf("%q: %q, want %q", c.src, out, c.want)
		}
	}
}
