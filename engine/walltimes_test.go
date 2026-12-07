package engine

import (
	"flag"
	"fmt"
	"os"
	"strings"
	"testing"
	"time"
)

// Expected wall times for this package's tests. TestMain prints them and
// fails at once if -timeout is below them, instead of letting a long run be
// cut off part way.
const (
	engineFull   = 70 * time.Minute
	engineGolden = 8 * time.Minute
)

func TestMain(m *testing.M) {
	fmt.Fprintf(os.Stderr, "engine tests: full suite ≤ %v, policy logit golden ≈ %v — a harness timeout must clear the largest run in scope.\n",
		engineFull, engineGolden)
	if err := engineGuardTimeout(engineFull); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	os.Exit(m.Run())
}

// Floors for named long tests, checked when -run names one. A floor of 0
// means the test must run with -timeout 0.
var engineSuiteFloors = []struct {
	name  string // matched as a substring of the -run pattern
	floor time.Duration
	note  string
}{
	{"TestS4PolicyLogitGolden", 8 * time.Minute, "measured 408 s"},
	{"TestS4NativeLogitGolden", 3 * time.Minute, "measured 55 s (simd)"},
}

func engineGuardTimeout(fullFloor time.Duration) error {
	flag.Parse()
	run := ""
	if r := flag.Lookup("test.run"); r != nil {
		run = r.Value.String()
	}
	tstr := "0"
	if t := flag.Lookup("test.timeout"); t != nil {
		tstr = t.Value.String()
	}
	d, err := time.ParseDuration(tstr)
	if err != nil || d == 0 {
		return nil // no timeout set
	}
	for _, s := range engineSuiteFloors {
		if run != "" && strings.Contains(run, s.name) {
			if s.floor == 0 {
				return fmt.Errorf("%s is %s — refusing to run with -timeout %v: use -timeout 0 in the background with no harness timeout", s.name, s.note, d)
			}
			if d < s.floor {
				return fmt.Errorf("go-test timeout %v is below the recorded floor %v for %s (%s) — raise it or run without a timeout", d, s.floor, s.name, s.note)
			}
			return nil
		}
	}
	if run == "" && fullFloor != 0 && d < fullFloor {
		return fmt.Errorf("go-test timeout %v is below the recorded floor %v for the engine suite's full run — raise it or run without a timeout", d, fullFloor)
	}
	return nil
}
