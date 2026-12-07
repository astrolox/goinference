// Package gguf parses the GGUF container: header, typed metadata, tensor
// directory and the aligned tensor data.
//
// Structural violations (wrong magic, byte-swapped versions, nested arrays,
// duplicate keys, unknown value types, bad dimensions or sizes, data past the
// end) are errors; a file never parses into partial state.
//
// Tensor data is exposed as zero-copy views into a read-only mapping of the
// file.
package gguf
