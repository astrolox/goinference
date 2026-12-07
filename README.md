# goinference

This is a toy inference engine, designed for experimentation and learning.

A single-binary, pure-Go, CPU-only, text-in/text-out LLM engine that runs
GGUF checkpoints from the command line. It is deterministic and built
readable before fast.

## asciinema

[![asciicast](docs/asciicast.svg)](https://asciinema.org/a/DiwZ1FcCNDcx6KpE)

## Building

Requires **Go 1.27** (the `toolchain` line in `go.mod` fetches it
automatically) and a Unix-like host (linux/amd64 for the fast kernels).

The engine uses Go's experimental SIMD packages and builds only with the
experiment on:

```
GOEXPERIMENT=simd go build -o infer ./cmd/infer
```

Add `-tags s4asm` to use the hand-written assembly decode kernels.

## Running

To get the full flag list:

```
infer -h
```

You also need a supported GGUF model checkpoint on disk (for example
TinyLlama-1.1B-Chat or SmolLM2-135M in Q4_K_M).
Then, minimally:

```
infer -prompt "What is the capital of France?"
```

Without `-model`, a model is looked for in `./models/`, `~/models/` and
`~/.cache/huggingface/hub/`, preferring LFM3, then LFM2.5, LFM2, SmolLM2
and TinyLlama. Use `-model path/to/file.gguf` to choose one yourself.

The prompt is sent through the checkpoint's chat template; `-no-chat`
continues it as raw text instead. `-verbose` prints the startup details. `infer -h` also lists the precision settings
(`-read`, `-products`, `-accumulator` and the rest).

## Performance

Best decode speeds seen, in tokens per second (higher is better), on an
Intel Core i7-10875H (8 cores) using 8 threads:

| Model (Q4_K_M)    | goinference | llama.cpp |
|-------------------|------------:|----------:|
| LFM2-1.2B-Extract |        18.4 |      21.4 |
| LFM2.5-1.2B       |        15.4 |      19.4 |
| LFM3-1.7B         |        11.8 |      12.4 |

Each figure is the best of three runs of a 64-token chat reply, for both
engines. Model loading and prompt processing are not included.

## License

BSD-style; see [`LICENSE`](LICENSE).
