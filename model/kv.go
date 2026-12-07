package model

import (
	"fmt"
	"sort"

	"github.com/astrolox/goinference/format"
)

// kvView reads typed metadata keys. Every required key must exist with the
// expected kind; all violations are collected into one error, and nothing
// silently defaults.
type kvView struct {
	kv     map[string]format.TypedValue
	errors []string
	// consumed records the keys read.
	consumed map[string]bool
}

func newKVView(kv map[string]format.TypedValue) *kvView {
	return &kvView{kv: kv, consumed: map[string]bool{}}
}

func (v *kvView) fail(key, what string) {
	v.errors = append(v.errors, fmt.Sprintf("key %q: %s", key, what))
}

func (v *kvView) require(kind format.Kind, name string) (format.TypedValue, bool) {
	tv, ok := v.kv[name]
	v.consumed[name] = true
	if !ok {
		v.fail(name, "missing (required by the selected profile)")
		return tv, false
	}
	if tv.Kind != kind {
		v.fail(name, fmt.Sprintf("value type %s, want %s", tv.Kind, kind))
		return tv, false
	}
	return tv, true
}

func (v *kvView) u32(name string, def *uint32) uint32 {
	if def != nil {
		// absent-with-default: still a kind check when present
		if tv, ok := v.kv[name]; ok {
			v.consumed[name] = true
			if tv.Kind != format.KindUint32 {
				v.fail(name, fmt.Sprintf("value type %s, want uint32", tv.Kind))
				return *def
			}
			return tv.Scalar.(uint32)
		}
		return *def
	}
	tv, ok := v.require(format.KindUint32, name)
	if !ok {
		return 0
	}
	return tv.Scalar.(uint32)
}

func (v *kvView) f32(name string, def *float64) float64 {
	if def != nil {
		if tv, ok := v.kv[name]; ok {
			v.consumed[name] = true
			if tv.Kind != format.KindFloat32 {
				v.fail(name, fmt.Sprintf("value type %s, want float32", tv.Kind))
				return *def
			}
			return float64(tv.Scalar.(float32))
		}
		return *def
	}
	tv, ok := v.require(format.KindFloat32, name)
	if !ok {
		return 0
	}
	return float64(tv.Scalar.(float32))
}

func (v *kvView) done() error {
	if len(v.errors) == 0 {
		return nil
	}
	sort.Strings(v.errors)
	out := v.errors[0]
	for _, e := range v.errors[1:] {
		out += "; " + e
	}
	return fmt.Errorf("profile metadata check failed (%d problems): %s", len(v.errors), out)
}
