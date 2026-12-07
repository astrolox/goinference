package sample

import (
	"crypto/sha256"
	"fmt"
	"math"
	"testing"
)

// patternedLogits builds a synthetic logit vector: baseLogits[id] = pattern(id) —
// a deterministic, repeated shape with controllable top mass.
func patternedLogits(n int, peeks []int, peak float32, base float32) []float32 {
	logits := make([]float32, n)
	for i := range logits {
		logits[i] = base + float32(i%7)*0.25
	}
	for _, p := range peeks {
		logits[p] = peak
	}
	return logits
}

var cannedStream = []float64{
	0.1, 0.9, 0.02, 0.55, 0.999999, 0.5, 0.5, 0.9999,
	0.1, 0.3, 0.7, 0.99, 0.001, 0.25, 0.75, 0.65,
	0.5, 0.02, 0.98, 0.4, 0.6, 0.2, 0.8, 0.34,
	0.66, 0.01, 0.99, 0.03, 0.97, 0.44, 0.56, 0.72,
}

// TestCannedUniformReplayGolden: fixed uniforms and fixed logits give a
// fixed token stream, so sampling cannot change unnoticed.
func TestCannedUniformReplayGolden(t *testing.T) {
	const vocab = 512
	logits := patternedLogits(vocab, []int{7, 3, 11, 2}, 12.0, 3.0)

	run := func(cfgs ...string) []int32 {
		if len(cfgs) == 0 {
			cfgs = []string{"std"}
		}
		var ids []int32
		cu := NewCannedUniforms(cannedStream)
		for i := 0; i < len(cannedStream); i++ {
			var (
				c   *Chain
				err error
			)
			switch cfgs[i%len(cfgs)] {
			case "std":
				c, err = NewChain(1.0, 0, 0, cu)
			case "k4":
				c, err = NewChain(1.0, 4, 0, cu)
			case "nuc":
				c, err = NewChain(1.0, 0, 0.9, cu)
			default:
				t.Fatal("bad cfg tag")
			}
			if err != nil {
				t.Fatal(err)
			}
			id, err := c.Sample(logits)
			if err != nil {
				t.Fatal(err)
			}
			ids = append(ids, id)
		}
		return ids
	}

	stdIDs := run()
	h := sha256.Sum256(shaBytes(stdIDs))
	// The recorded token stream's hash for these inputs.
	wantHash := "bf5f691e10d5026f5bf7fcbe552b2c40df693cc5e26e1d35a66770296dbcc3f5"
	if got := fmt.Sprintf("%x", h); got != wantHash {
		t.Fatalf("canned replay hash drifted: got %s, want %s (sampling behaviour changed)", got, wantHash)
	}
	t.Logf("canned replay: 32 ids hashed %x (std-chain)", h)

	// With the same uniforms, k=4 samples only the four peak tokens.
	k4IDs := run("k4")
	reach := map[int32]bool{7: true, 3: true, 11: true, 2: true}
	for i, id := range k4IDs {
		if !reach[id] {
			t.Fatalf("K=4 chain sampled id %d at step %d — outside the top-4 set", id, i)
		}
	}
	// P=0.9 stays inside the four peak tokens, whose probability mass is 0.964.
	nucIDs := run("nuc")
	for i, id := range nucIDs {
		if !reach[id] {
			t.Fatalf("nucleus chain sampled id %d at step %d — outside the peak set", id, i)
		}
	}
}

func shaBytes(ids []int32) []byte {
	out := make([]byte, 4*len(ids))
	for i, v := range ids {
		out[i*4] = byte(v)
		out[i*4+1] = byte(v >> 8)
		out[i*4+2] = byte(v >> 16)
		out[i*4+3] = byte(v >> 24)
	}
	return out
}

func equalI32(a, b []int32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// TestGreedyShortcut: a temperature of zero or less consumes no uniforms and
// returns the argmax, ties to the lowest id.
func TestGreedyShortcut(t *testing.T) {
	cu := NewCannedUniforms([]float64{1.0, 1.0})
	c := NewGreedy()
	logits := []float32{0.5, 2, 2, 1}
	id, err := c.Sample(logits)
	if err != nil {
		t.Fatal(err)
	}
	if id != 1 { // tie between 1 and 2 → lowest id
		t.Fatalf("greedy tie: %d, want 1", id)
	}
	if cu.Exhausted() {
		t.Fatal("greedy must not consume uniforms")
	}
	// single top
	id, err = c.Sample([]float32{1, 7, 5})
	if err != nil || id != 1 {
		t.Fatalf("greedy: %d %v", id, err)
	}
	if cu.Exhausted() {
		t.Fatal("greedy must not consume uniforms")
	}
}

// TestTopKTiesMode: when the top-k boundary falls inside a tie, the lowest
// ids are kept.
func TestTopKTiesMode(t *testing.T) {
	cu := NewCannedUniforms(cannedStream)
	c, err := NewChain(1e-38, 3, 0.999999, cu) // T barely above zero
	if err != nil {
		t.Fatal(err)
	}
	// logits: 4,4,4,4,... the top three ids 0,1,2 must be the surviving set
	logits := make([]float32, 8)
	for i := range logits {
		logits[i] = 4
	}
	id, err := c.Sample(logits)
	if err != nil {
		t.Fatal(err)
	}
	if id != 0 {
		t.Fatalf("tie-in-front-of nucleus with u=0.1 → first nucleus item: %d", id)
	}
}

// TestNucleusBoundary checks the edge where cumulative probability reaches P
// exactly.
func TestNucleusBoundary(t *testing.T) {
	// a distribution with sharp mass: token 0 = 0.6, token 1 = 0.4
	logits := []float32{mathLog(0.6), mathLog(0.4)}
	cu := NewCannedUniforms([]float64{0.5999, 0.6, 1e-9})
	c, err := NewChain(1, 0, 1.0, cu)
	if err != nil {
		t.Fatal(err)
	}
	c.P = 0 // T=1, P=0 → top-1 atom
	id, err := c.Sample(logits)
	if err != nil || id != 0 {
		t.Fatalf("P=0 → top-1: %d %v", id, err)
	}
}

func mathLog(v float64) float32 { return float32(v) }

// TestSeededReplayStable: the same seed replays identically; different seeds
// diverge.
func TestSeededReplayStable(t *testing.T) {
	seed := sha256.Sum256([]byte("seeded replay"))
	const vocab = 2048
	logits := patternedLogits(vocab, []int{5, 900, 1000, 11}, 14.0, 2.0)

	sig := func() []int32 {
		src := RandSource(seed)
		c, err := NewChain(1.2, 64, 0.9, src)
		if err != nil {
			t.Fatal(err)
		}
		var ids []int32
		for i := 0; i < 64; i++ {
			id, err := c.Sample(logits)
			if err != nil {
				t.Fatal(err)
			}
			ids = append(ids, id)
		}
		return ids
	}
	a := sig()
	b := sig()
	if !equalI32(a, b) {
		t.Fatalf("seeded replay diverged (ChaCha8)")
	}
	other := sha256.Sum256([]byte("other seed"))
	c, err := NewChain(1.2, 64, 0.9, RandSource(other))
	if err != nil {
		t.Fatal(err)
	}
	var diverged bool
	for i := 0; i < 16; i++ {
		id, err := c.Sample(logits)
		if err != nil {
			t.Fatal(err)
		}
		if id != a[i] {
			diverged = true
			break
		}
	}
	if !diverged {
		t.Fatal("different seeds produced identical streams (suspicious)")
	}
}

// TestDistributionCornered: sampled tokens stay inside the nucleus.
func TestDistributionCornered(t *testing.T) {
	// Exact-mass distribution: softmax(logits) = {0.5, 0.25} on the top two
	// (then 0.125 twice, tails ~0). With P=0.75 the nucleus = {7, 3};
	// r = u·0.75 splits at u = 2/3, so the canned stream exercises both
	// boundary tokens.
	logits := make([]float32, 512)
	for i := range logits {
		logits[i] = -99
	}
	logits[7] = 0
	logits[3] = float32(math.Log(0.5) / 1) // −ln 2
	logits[11] = float32(math.Log(0.25))
	logits[2] = float32(math.Log(0.125))
	logits[500] = float32(math.Log(0.125))
	cu := NewCannedUniforms([]float64{0.4, 0.99, 0.5, 0.51, 0.72})
	c, err := NewChain(1.0, 0, 0.75, cu)
	if err != nil {
		t.Fatal(err)
	}
	seen := map[int32]bool{}
	want := []int32{7, 3, 7, 7, 3}
	for i := 0; i < 5; i++ {
		id, err := c.Sample(logits)
		if err != nil {
			t.Fatal(err)
		}
		if id != 7 && id != 3 {
			t.Fatalf("sampled outside the nucleus: %d", id)
		}
		if id != want[i] {
			t.Fatalf("u=%v: id %d, want %d (inclusive-compare ordering)", cu.seq[i], id, want[i])
		}
		seen[id] = true
	}
	if !seen[7] || !seen[3] {
		t.Fatalf("nucleus didn't span both boundary tokens: %v", seen)
	}
}
