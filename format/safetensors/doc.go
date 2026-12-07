// Package safetensors parses the safetensors container: the 8-byte header
// length, the JSON header giving each tensor's dtype, shape and offsets, and
// the data.
//
// The accepted dtypes are F32, F16 and BF16. Offsets must be in bounds and
// must not overlap, and each tensor's byte span must match its shape and
// dtype.
//
// Tensor data is exposed as zero-copy views into a read-only mapping of the
// file.
package safetensors
