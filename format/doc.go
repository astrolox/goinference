// Package format defines the parse result that every weight-file loader
// produces: typed key/value metadata and named raw tensors.
//
// Packages format/gguf and format/safetensors produce Scan values; all
// interpretation belongs to package model. Package format knows nothing about
// either container.
package format
