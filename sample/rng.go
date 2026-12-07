package sample

import "math/rand/v2"

// NewSource returns the session's random source: one ChaCha8 stream per
// seed, used only by the sampler. The algorithm is fixed here so that a seed
// reproduces a stream.
func NewSource(seed [32]byte) *rand.ChaCha8 {
	return rand.NewChaCha8(seed)
}
