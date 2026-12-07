package tensor

import (
	"flag"
	"fmt"
	"os"
	"testing"
	"time"
)

// Expected wall times for this package's tests.
const tensorFull = 11 * time.Minute

func TestMain(m *testing.M) {
	fmt.Fprintf(os.Stderr, "tensor tests: full suite ≤ %v.\n", tensorFull)
	if err := tensorGuardTimeout(tensorFull); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	os.Exit(m.Run())
}

// tensorGuardTimeout fails when -timeout is below the full run's floor. Runs
// with a -run pattern are exempt.
func tensorGuardTimeout(floor time.Duration) error {
	flag.Parse()
	if floor == 0 {
		return nil
	}
	if run := flag.Lookup("test.run"); run != nil && run.Value.String() != "" {
		return nil
	}
	if t := flag.Lookup("test.timeout"); t != nil {
		if d, err := time.ParseDuration(t.Value.String()); err == nil && d > 0 && d < floor {
			return fmt.Errorf("go-test timeout %v is below the recorded floor %v for the tensor suite's full run — raise it or run without a timeout", d, floor)
		}
	}
	return nil
}
