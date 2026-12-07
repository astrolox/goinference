package main

import (
	"fmt"
	"strings"

	controlStructures "github.com/nikolalohinski/gonja/v2/builtins/control_structures"
	methodspkg "github.com/nikolalohinski/gonja/v2/builtins/methods"
	"github.com/nikolalohinski/gonja/v2/config"
	"github.com/nikolalohinski/gonja/v2/exec"
	"github.com/nikolalohinski/gonja/v2/loaders"
)

// Message is one conversation turn, an element of the template's `messages`.
type Message struct {
	Role    string
	Content string
}

// TemplateRenderer renders the checkpoint's own chat template.
type TemplateRenderer interface {
	Render(template string, messages []Message, addGeneration bool, bosToken, eosToken string) (string, error)
}

// Licensing: the template library's built-in filters depend on modules under
// licences this project does not link. The renderer therefore uses the
// library's execution engine with an environment built here, with our own
// filters and tests. The licence audit test holds this.
var chatEnv = &exec.Environment{
	Context:           exec.EmptyContext(),
	Filters:           chatFilters(),
	Tests:             chatTests(),
	ControlStructures: controlStructures.All,
	Methods:           methodspkg.All,
}

// chatRendererConfig matches the Jinja environment that chat templates are
// written for: trim_blocks and lstrip_blocks on.
func chatRendererConfig() *config.Config {
	cfg := config.New()
	cfg.TrimBlocks = true
	cfg.LeftStripBlocks = true
	return cfg
}

// renderChatTemplate builds the template with the chat environment.
func renderChatTemplate(template string, ctx *exec.Context) (string, error) {
	rootID := "chat-template"
	loader, err := loaders.NewFileSystemLoader("")
	if err != nil {
		return "", fmt.Errorf("chat template: %w", err)
	}
	shifted, err := loaders.NewShiftedLoader(rootID, strings.NewReader(adaptTemplate(template)), loader)
	if err != nil {
		return "", fmt.Errorf("chat template: %w", err)
	}
	tpl, err := exec.NewTemplate(rootID, chatRendererConfig(), shifted, chatEnv)
	if err != nil {
		return "", fmt.Errorf("chat template: %w", err)
	}
	ctx.Set("namespace", jinjaNamespace)
	ctx.Set(ifElseName, jinjaIfElse)
	out, err := tpl.ExecuteToString(ctx)
	if err != nil {
		return "", fmt.Errorf("chat template render: %w", err)
	}
	return out, nil
}

// GonjaRenderer renders with the template library.
type GonjaRenderer struct{}

// Render implements TemplateRenderer.
func (GonjaRenderer) Render(template string, messages []Message, addGeneration bool, bosToken, eosToken string) (string, error) {
	ctx := exec.EmptyContext()
	ctx.Set("add_generation_prompt", addGeneration)
	msgs := []any{}
	for _, m := range messages {
		msgs = append(msgs, map[string]any{"role": m.Role, "content": m.Content})
	}
	ctx.Set("bos_token", bosToken)
	ctx.Set("eos_token", eosToken)
	// Earlier turns keep their reasoning, where a template offers the choice.
	ctx.Set("preserve_thinking", true)
	ctx.Set("messages", msgs)
	return renderChatTemplate(template, ctx)
}

// jinjaNamespace is Jinja's namespace(): a mutable object, the only way a
// template can carry a value out of a loop.
func jinjaNamespace(_ *exec.Evaluator, params *exec.VarArgs) *exec.Value {
	fields := map[string]any{}
	for name, v := range params.KwArgs {
		fields[name] = v.Interface()
	}
	return exec.AsValue(fields)
}

// chatFilters are the filters chat templates commonly use.
func chatFilters() *exec.FilterSet {
	return exec.NewFilterSet(map[string]exec.FilterFunction{
		"lower": stringFilter(strings.ToLower),
		"upper": stringFilter(strings.ToUpper),
		"trim":  stringFilter(strings.TrimSpace),
		"capitalize": stringFilter(func(s string) string {
			if s == "" {
				return s
			}
			return strings.ToUpper(s[:1]) + s[1:]
		}),
		"title":  stringFilter(strings.Title),
		"string": stringFilter(func(s string) string { return s }),
		"replace": func(_ *exec.Evaluator, in *exec.Value, params *exec.VarArgs) *exec.Value {
			p := params.Args
			if len(p) < 2 {
				return in
			}
			return exec.AsValue(strings.ReplaceAll(in.String(), p[0].String(), p[1].String()))
		},
		"join": func(_ *exec.Evaluator, in *exec.Value, params *exec.VarArgs) *exec.Value {
			sep := ""
			if len(params.Args) > 0 {
				sep = params.Args[0].String()
			}
			strs := []string{}
			if in.CanSlice() {
				for i := 0; i < in.Len(); i++ {
					strs = append(strs, in.Index(i).String())
				}
			}
			return exec.AsValue(strings.Join(strs, sep))
		},
		"indent": func(_ *exec.Evaluator, in *exec.Value, params *exec.VarArgs) *exec.Value {
			padding := 4
			if len(params.Args) > 0 {
				padding = params.Args[0].Integer()
			}
			pad := strings.Repeat(" ", padding)
			return exec.AsValue(strings.ReplaceAll(in.String(), "\\n", "\\n"+pad))
		},
		"int": func(_ *exec.Evaluator, in *exec.Value, _ *exec.VarArgs) *exec.Value {
			return exec.AsValue(in.Integer())
		},
		"float": func(_ *exec.Evaluator, in *exec.Value, _ *exec.VarArgs) *exec.Value {
			return exec.AsValue(in.Float())
		},
		"length": func(_ *exec.Evaluator, in *exec.Value, _ *exec.VarArgs) *exec.Value {
			return exec.AsValue(in.Len())
		},
		"first": func(_ *exec.Evaluator, in *exec.Value, _ *exec.VarArgs) *exec.Value {
			if in.Len() == 0 || !in.CanSlice() {
				return exec.AsValue(nil)
			}
			return in.Index(0)
		},
		"last": func(_ *exec.Evaluator, in *exec.Value, _ *exec.VarArgs) *exec.Value {
			n := in.Len()
			if n == 0 || !in.CanSlice() {
				return exec.AsValue(nil)
			}
			return in.Index(n - 1)
		},
		"default": func(_ *exec.Evaluator, in *exec.Value, params *exec.VarArgs) *exec.Value {
			if in.IsTrue() {
				return in
			}
			if len(params.Args) > 0 {
				return params.Args[0]
			}
			return exec.AsValue("")
		},
	})
}

func stringFilter(p func(string) string) exec.FilterFunction {
	return func(_ *exec.Evaluator, in *exec.Value, _ *exec.VarArgs) *exec.Value {
		return exec.AsValue(p(in.String()))
	}
}

// chatTests: the tests chat templates use (presence, equality and types).
func chatTests() *exec.TestSet {
	is := func(p func(v *exec.Value) bool) func(*exec.Context, *exec.Value, *exec.VarArgs) (bool, error) {
		return func(_ *exec.Context, v *exec.Value, _ *exec.VarArgs) (bool, error) { return p(v), nil }
	}
	// Jinja counts strings and mappings as sequences and iterables
	container := func(v *exec.Value) bool { return v.IsString() || v.IsList() || v.IsDict() }
	return exec.NewTestSet(map[string]exec.TestFunction{
		"string":   is((*exec.Value).IsString),
		"boolean":  is((*exec.Value).IsBool),
		"mapping":  is((*exec.Value).IsDict),
		"sequence": is(container),
		"iterable": is(container),
		"in": func(_ *exec.Context, v *exec.Value, params *exec.VarArgs) (bool, error) {
			if len(params.Args) < 1 {
				return false, fmt.Errorf("in test needs one argument")
			}
			return params.Args[0].Contains(v), nil
		},
		"defined": func(_ *exec.Context, v *exec.Value, _ *exec.VarArgs) (bool, error) {
			return !v.IsNil(), nil
		},
		"none": func(_ *exec.Context, v *exec.Value, _ *exec.VarArgs) (bool, error) {
			return v.IsNil(), nil
		},
		"eq": func(_ *exec.Context, v *exec.Value, params *exec.VarArgs) (bool, error) {
			if len(params.Args) < 1 {
				return false, fmt.Errorf("eq test needs one argument")
			}
			return v.EqualValueTo(params.Args[0]), nil
		},
		"equalto": func(_ *exec.Context, v *exec.Value, params *exec.VarArgs) (bool, error) {
			if len(params.Args) < 1 {
				return false, fmt.Errorf("equalto test needs one argument")
			}
			return v.EqualValueTo(params.Args[0]), nil
		},
	})
}

// builtinLlamaTemplate is used for llama models whose checkpoint has no
// template.
func builtinLlamaTemplate(messages []Message, addGeneration bool) string {
	var sb strings.Builder
	systemSeen := false
	for i, m := range messages {
		switch m.Role {
		case "system":
			if i == 0 {
				sb.WriteString("<<SYS>>\\n" + m.Content + "\\n<</SYS>>\\n\\n")
				systemSeen = true
			}
		case "user":
			sb.WriteString("[INST] ")
			sb.WriteString(m.Content)
			sb.WriteString(" [/INST]")
			if addGeneration {
				return sb.String()
			}
		case "assistant":
			sb.WriteString(m.Content)
			sb.WriteString("</s>\\n")
		}
	}
	_ = systemSeen
	return sb.String()
}

var _ TemplateRenderer = GonjaRenderer{}
