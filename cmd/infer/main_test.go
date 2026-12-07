// Tests of the command line: chat template and tokenizer fidelity, the
// dependency licence audit and the binary itself.
package main

import (
	"encoding/json"
	"os"
	osexec "os/exec"
	"slices"
	"strings"
	"testing"

	"github.com/astrolox/goinference/model"
	"github.com/astrolox/goinference/token"
)

// chatArtifact is the schema of testdata/tinyllama_chat_golden.json.
type chatArtifact struct {
	Artifact     string    `json:"artifact"`
	Conversation []Message `json:"conversation"`
	OracleText   string    `json:"oracle_text"`
	OracleIDs    []int32   `json:"oracle_ids"`
	OracleIDsBOS []int32   `json:"oracle_ids_bos"`
}

func loginChatGolden(t *testing.T) *chatArtifact {
	t.Helper()
	raw, err := os.ReadFile("../../testdata/tinyllama_chat_golden.json")
	if err != nil {
		t.Skipf("chat golden missing: %v", err)
	}
	var a chatArtifact
	if err := json.Unmarshal(raw, &a); err != nil {
		t.Fatal(err)
	}
	return &a
}

// tinyLlamaPath is the TinyLlama checkpoint under the home directory; the
// test is skipped when it is absent.
func tinyLlamaPath(t *testing.T) string {
	t.Helper()
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	p := home + "/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
	if _, err := os.Stat(p); err != nil {
		t.Skipf("checkpoint missing: %v", err)
	}
	return p
}

// TestChatTemplateFidelity: the checkpoint's own template renders to
// byte-identical text, and that text encodes to the expected ids.
func TestChatTemplateFidelity(t *testing.T) {
	t.Parallel()
	a := loginChatGolden(t)
	path := tinyLlamaPath(t)
	w, err := (model.GGUFLoader{LoadAs: model.LoadNative}).Load([]string{path})
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()

	tmpl := w.Meta().ChatTemplate
	if tmpl == "" {
		t.Fatal("TinyLlama must carry a chat_template (this test renders it)")
	}
	m := w.TokenizerMeta()
	eos := ""
	if m.EOS >= 0 && int(m.EOS) < len(m.Tokens) {
		eos = m.Tokens[m.EOS]
	}
	rendered, err := (GonjaRenderer{}).Render(tmpl, a.Conversation, true, bosString(m), eos)
	if err != nil {
		t.Fatal(err)
	}
	if rendered != a.OracleText {
		t.Fatalf("rendered text differs from the oracle:\n got %q\nwant %q", rendered, a.OracleText)
	}

	b, err := token.New(tokenVocabFrom(m))
	if err != nil {
		t.Fatal(err)
	}
	ids, err := b.Encode(rendered, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) != len(a.OracleIDs) {
		t.Fatalf("ids %d, want the oracle's %d", len(ids), len(a.OracleIDs))
	}
	for i := range ids {
		if ids[i] != a.OracleIDs[i] {
			t.Fatalf("ids[%d] = %d, want %d (oracle) — token-for-token break", i, ids[i], a.OracleIDs[i])
		}
	}
}

// TestSmolLM2TokenizerMatchesHF checks that SmolLM2's vocabulary, as read by
// each loader, encodes the golden cases to the same ids as its own
// tokenizer.json.
func TestSmolLM2TokenizerMatchesHF(t *testing.T) {
	t.Parallel()
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	raw, err := os.ReadFile("../../testdata/smollm2_tokenizer_golden.json")
	if err != nil {
		t.Fatal(err)
	}
	var g struct {
		Cases []struct {
			Text string  `json:"text"`
			IDs  []int32 `json:"ids"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	for _, src := range []struct {
		name, path string
		loader     model.Loader
	}{
		{"gguf", home + "/models/bartowski--SmolLM2-135M-Instruct-Q4_K_M.gguf", model.GGUFLoader{LoadAs: model.LoadNative}},
		{"safetensors", home + "/models/HuggingFaceTB--SmolLM2-135M-Instruct-st/model.safetensors", model.SafetensorsLoader{LoadAs: model.LoadNative}},
	} {
		t.Run(src.name, func(t *testing.T) {
			if _, err := os.Stat(src.path); err != nil {
				t.Skipf("checkpoint missing: %v", err)
			}
			w, err := src.loader.Load([]string{src.path})
			if err != nil {
				t.Fatal(err)
			}
			defer w.Close()
			m := w.TokenizerMeta()
			if m.Pre != "smollm" {
				t.Fatalf("pretokenizer %q, want smollm", m.Pre)
			}
			b, err := token.New(tokenVocabFrom(m))
			if err != nil {
				t.Fatal(err)
			}
			for _, c := range g.Cases {
				ids, err := b.Encode(c.Text, false)
				if err != nil {
					t.Fatalf("%q: %v", c.Text, err)
				}
				if len(ids) != len(c.IDs) {
					t.Errorf("%q: %d ids %v, want %d %v", c.Text, len(ids), ids, len(c.IDs), c.IDs)
					continue
				}
				for i := range ids {
					if ids[i] != c.IDs[i] {
						t.Errorf("%q: ids[%d] = %d, want %d", c.Text, i, ids[i], c.IDs[i])
						break
					}
				}
			}
		})
	}
}

// TestSmolLM2ChatTemplateMatchesHF: the template each loader reads renders
// byte-identically to transformers' apply_chat_template, and encodes to the
// same ids.
func TestSmolLM2ChatTemplateMatchesHF(t *testing.T) {
	t.Parallel()
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	raw, err := os.ReadFile("../../testdata/smollm2_chat_golden.json")
	if err != nil {
		t.Fatal(err)
	}
	var g struct {
		Cases []struct {
			Conversation []Message `json:"conversation"`
			OracleText   string    `json:"oracle_text"`
			OracleIDs    []int32   `json:"oracle_ids"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	for _, src := range []struct {
		name, path string
		loader     model.Loader
	}{
		{"gguf", home + "/models/bartowski--SmolLM2-135M-Instruct-Q4_K_M.gguf", model.GGUFLoader{LoadAs: model.LoadNative}},
		{"safetensors", home + "/models/HuggingFaceTB--SmolLM2-135M-Instruct-st/model.safetensors", model.SafetensorsLoader{LoadAs: model.LoadNative}},
	} {
		t.Run(src.name, func(t *testing.T) {
			if _, err := os.Stat(src.path); err != nil {
				t.Skipf("checkpoint missing: %v", err)
			}
			w, err := src.loader.Load([]string{src.path})
			if err != nil {
				t.Fatal(err)
			}
			defer w.Close()
			tmpl := w.Meta().ChatTemplate
			if tmpl == "" {
				t.Fatal("no chat template")
			}
			b, err := token.New(tokenVocabFrom(w.TokenizerMeta()))
			if err != nil {
				t.Fatal(err)
			}
			for i, c := range g.Cases {
				text, err := (GonjaRenderer{}).Render(tmpl, c.Conversation, true, bosString(w.Meta()), eosString(w.Meta()))
				if err != nil {
					t.Fatal(err)
				}
				if text != c.OracleText {
					t.Errorf("case %d: rendered text differs from the oracle:\n got %q\nwant %q", i, text, c.OracleText)
					continue
				}
				ids, err := b.Encode(text, false)
				if err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(ids, c.OracleIDs) {
					t.Errorf("case %d: ids %v, want %v", i, ids, c.OracleIDs)
				}
			}
		})
	}
}

// TestLicenseAudit checks that every third-party module linked into the
// binary is on the vetted MIT/BSD list. The template library's built-in
// filters pull in Apache-licensed modules and must not be linked.
func TestLicenseAudit(t *testing.T) {
	out, err := execGoList(t)
	if err != nil {
		t.Skipf("go list unavailable: %v", err)
	}
	pinned := map[string]string{
		"github.com/MakeNowJust/heredoc":     "MIT",
		"github.com/dustin/go-humanize":      "MIT",
		"github.com/nikolalohinski/gonja/v2": "MIT", // and its subpackages below
		"github.com/pkg/errors":              "BSD",
		"github.com/sirupsen/logrus":         "MIT",
		"github.com/yargevad/filepathx":      "MIT",
	}
	for _, dep := range strings.Fields(out) {
		// Only third-party modules are audited, not the standard library.
		if !strings.HasPrefix(dep, "github.com/") {
			continue
		}
		if strings.HasPrefix(dep, "github.com/astrolox/") {
			continue // our own module
		}
		if strings.HasPrefix(dep, "github.com/nikolalohinski/gonja/v2/") {
			continue // subpackages of the template library: MIT
		}
		lic, ok := pinned[dep]
		if !ok {
			t.Errorf("runtime dependency %q is not in the vetted table: check its LICENSE before linking it", dep)
			continue
		}
		if lic != "MIT" && lic != "BSD" {
			t.Errorf("runtime dependency %q's license %s is not MIT or BSD", dep, lic)
		}
	}
	// the rejected modules must not be linked
	for _, dep := range strings.Fields(out) {
		if strings.HasPrefix(dep, "github.com/json-iterator") || strings.HasPrefix(dep, "github.com/modern-go") {
			t.Errorf("a rejected module is linked into the binary: %s", dep)
		}
	}
}

// execGoList lists the runtime github dependencies of the cmd package.
func execGoList(t *testing.T) (string, error) {
	t.Helper()
	// the test runs with cmd/infer as the working directory; list
	// this package directly
	cmd := osexec.Command("go", "list", "-deps", ".")
	out, err := cmd.Output()
	if err != nil {
		return "", err
	}
	return string(out), nil
}

// TestMemoryReportFidelity: the reported weight memory is within 15% of the
// file's size.
func TestMemoryReportFidelity(t *testing.T) {
	path := tinyLlamaPath(t)
	st, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	w, err := (model.GGUFLoader{LoadAs: model.LoadNative}).Load([]string{path})
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	rep, err := w.MemoryReport()
	if err != nil {
		t.Fatal(err)
	}
	fileSize := st.Size()
	delta := rep.WeightBytes - fileSize
	if delta < 0 {
		delta = -delta
	}
	frac := float64(delta) / float64(fileSize)
	if frac > 0.15 {
		t.Fatalf("memory report %d B vs on-disk %d B — %.1f%% off (want ≤ 15%%)",
			rep.WeightBytes, fileSize, frac*100)
	}
	t.Logf("memory report within %.2f%% of the on-disk checkpoint (%d vs %d B)", frac*100, rep.WeightBytes, fileSize)
}

// TestCLIBenchmarkLine builds the command, generates two tokens and checks
// the metrics line.
func TestCLIBenchmarkLine(t *testing.T) {
	path := tinyLlamaPath(t)
	dir := t.TempDir()
	binPath := dir + "/infer"
	bin := osexec.Command("go", "build", "-o", binPath, ".")
	if out, err := bin.CombinedOutput(); err != nil {
		t.Fatalf("build: %v\n%s", err, out)
	}
	run := osexec.Command(binPath,
		"-model", path, "-prompt", "The capital of France is", "-max-tokens", "2", "-no-stream")
	out, err := run.CombinedOutput()
	if err != nil {
		t.Fatalf("run: %v\n%s", err, out)
	}
	line := ""
	for _, l := range strings.Split(string(out), "\n") {
		if strings.Contains(l, "tok/s") {
			line = l
			break
		}
	}
	if line == "" {
		t.Fatalf("no metrics line in CLI output:\n%s", out)
	}
	if !strings.Contains(line, "generated 2 tokens") || !strings.Contains(line, "native") {
		t.Fatalf("metrics line lacks the benchmark facts: %q", line)
	}
	t.Logf("CLI metrics line: %q", line)
}

// TestCLIDefaultPolicy: a setting given alone runs, the others taking
// their defaults.
func TestCLIDefaultPolicy(t *testing.T) {
	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatal(err)
	}
	path := home + "/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
	if _, err := os.Stat(path); err != nil {
		t.Skip("checkpoint missing")
	}
	binPath := t.TempDir() + "/infer"
	if out, err := osexec.Command("go", "build", "-o", binPath, ".").CombinedOutput(); err != nil {
		t.Fatalf("build: %v\n%s", err, out)
	}
	out, err := osexec.Command(binPath, "-model", path, "-prompt", "The capital of France is",
		"-max-tokens", "1", "-no-stream", "-activations", "c8", "-verbose").CombinedOutput()
	if err != nil {
		t.Fatalf("run: %v\n%s", err, out)
	}
	if !strings.Contains(string(out), "s4 native:c8-i16-i32") {
		t.Fatalf("no settings line in output:\n%s", out)
	}
}
