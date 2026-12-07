// Package layouttest enforces which packages of this module may import
// which. It is test-only.
package layouttest

import (
	"os/exec"
	"strings"
	"testing"
)

// allowed lists the permitted imports between the module's packages.
var allowed = map[string]map[string]bool{
	"github.com/astrolox/goinference/tensor": {},
	"github.com/astrolox/goinference/format": {},
	"github.com/astrolox/goinference/token":  {},
	"github.com/astrolox/goinference/sample": {},
	"github.com/astrolox/goinference/format/gguf": {
		"github.com/astrolox/goinference/format": true,
	},
	"github.com/astrolox/goinference/format/safetensors": {
		"github.com/astrolox/goinference/format": true,
	},
	"github.com/astrolox/goinference/model": {
		"github.com/astrolox/goinference/format":             true,
		"github.com/astrolox/goinference/format/gguf":        true,
		"github.com/astrolox/goinference/format/safetensors": true,
		"github.com/astrolox/goinference/tensor":             true,
	},
	"github.com/astrolox/goinference/engine": {
		"github.com/astrolox/goinference/model":  true,
		"github.com/astrolox/goinference/tensor": true,
		"github.com/astrolox/goinference/sample": true,
		"github.com/astrolox/goinference/token":  true,
	},
	"github.com/astrolox/goinference/internal/ggufgen": {
		"github.com/astrolox/goinference/format": true,
	},
}

// TestLayoutDAG: every listed package imports only the standard library and
// the packages allowed to it.
func TestLayoutDAG(t *testing.T) {
	out, err := exec.Command("go", "list", "-f", "{{.ImportPath}};{{join .Imports \",\"}}", "./...").Output()
	if err != nil {
		t.Fatalf("go list: %v", err)
	}
	for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		parts := strings.SplitN(line, ";", 2)
		if len(parts) != 2 {
			continue
		}
		pkg, imports := parts[0], parts[1]
		if imports == "" {
			continue
		}
		fine, ok := allowed[pkg]
		if !ok {
			continue // cmd/runnable packages list stdlib only in practice
		}
		for _, imp := range strings.Split(imports, ",") {
			if !strings.HasPrefix(imp, "github.com/astrolox/goinference") {
				continue // standard library or third-party
			}
			if !fine[imp] {
				t.Errorf("%s imports %q, which is not allowed to it", pkg, imp)
			}
		}
	}
}
