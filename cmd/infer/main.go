// Command infer is the streaming command line: it loads a checkpoint,
// applies the chat template, streams the generated text with stop strings,
// and reports timings.
package main

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"runtime"
	"strings"
	"time"

	"github.com/astrolox/goinference/engine"
	"github.com/astrolox/goinference/model"
	"github.com/astrolox/goinference/sample"
	"github.com/astrolox/goinference/tensor"
	"github.com/astrolox/goinference/token"
)

// exit codes
var (
	exitLoad     = 3
	exitGenerate = 4
	exitContext  = 5
)

// contextMark is the text by which a context-exhausted error from the engine
// is recognised.
type contextMark struct{}

func (contextMark) Error() string { return "ErrContextExhausted" }

func mapErr(err error) int {
	if errors.Is(err, contextMark{}) {
		return exitContext
	}
	return exitGenerate
}

func main() {
	// The startup clock begins here: it covers loading, conversion, session
	// setup and tokenization.
	wallStart := time.Now()
	var (
		modelPath      = flag.String("model", "", "path to a weight container (GGUF or safetensors, sidecars beside it); default: search ./models, ~/models and the Hugging Face cache")
		prompt         = flag.String("prompt", "", "one-shot prompt (raw text)")
		noChat         = flag.Bool("no-chat", false, "continue the prompt as raw text instead of applying the chat template")
		temperature    = flag.Float64("temperature", 0, "sampling temperature (≤ 0 = greedy)")
		topk           = flag.Int("topk", 0, "top-K (0 = full vocab)")
		topp           = flag.Float64("topp", 0, "nucleus p (0 = top-1)")
		seed           = flag.Uint64("seed", 0, "sampling seed")
		ctxLen         = flag.Int("ctx", 0, "context cap (default: the checkpoint's)")
		threads        = flag.Int("threads", 0, "kernel worker pool (default: GOMAXPROCS)")
		load           = flag.String("load", "", "S4: weights in memory after startup: native (default; the file's own format), f32, f16, c4, c8, c16, k8 or auto (pick from the file)")
		read           = flag.String("read", "", "S4 type both operands of every multiply are read as: f32, f16, c4, c8, c16, native (each matrix as stored) or k8")
		activations    = flag.String("activations", "", "S4 type the activations are converted to: read (default; matched under read=native), matched, c4, c8, k8, c16, f16 or f32")
		products       = flag.String("products", "", "S4 type of each product: i8, i16, i32, i64 (codes reads) or f16, f32, f64 (float reads)")
		accumulator    = flag.String("accumulator", "", "S4 type of the sum before scales: i8, i16, i32, i64 (codes reads) or f16, f32, f64 (float reads)")
		output         = flag.String("output", "", "S4 type of the total and of each result handed on: f16, f32 or f64")
		rounding       = flag.String("rounding", "round-to-nearest-even", "S4 rounding of every lossy conversion and arithmetic step: round-to-nearest-even or round-half-away-from-zero")
		overflow       = flag.String("overflow", "saturate", "S4 integer overflow: saturate")
		order          = flag.String("order", "element", "S4 summation order: element or lanes (8 partial sums)")
		precisionDebug = flag.Bool("precision-debug", false, "S4: print the box-by-box ledger")
		s4Reference    = flag.Bool("s4-reference", false, "S4: run the reference implementation instead of an optimised path (same results, slower)")
		maxTokens      = flag.Int("max-tokens", 256, "generation cap")
		noStream       = flag.Bool("no-stream", false, "buffer the full text")
		includeStop    = flag.Bool("include-stop", false, "emit matched stop text")
		ignoreEOS      = flag.Bool("ignore-eos", false, "keep generating past end-of-generation tokens (for timing runs)")
		stopFlag       = flag.String("stop", "", "comma-separated stop strings")
		verbose        = flag.Bool("verbose", false, "print the startup details: load, memory, threads and precision settings")
	)
	flag.Parse()

	if *prompt == "" {
		flag.Usage()
		os.Exit(2)
	}
	if *modelPath == "" {
		*modelPath = findModel(modelDirs())
		if *modelPath == "" {
			fmt.Fprint(os.Stderr, noModelMessage)
			os.Exit(exitLoad)
		}
		if *verbose {
			fmt.Println("model file:", *modelPath)
		}
	}

	loader, err := model.Detect(*modelPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "load:", err)
		os.Exit(exitLoad)
	}
	loadAs, err := model.ParseLoad(*load)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	policy := tensor.S4Policy{Load: string(loadAs), Read: *read, Activations: *activations, Products: *products, Accumulator: *accumulator, Output: *output, Rounding: *rounding, Overflow: *overflow, Order: *order}
	if *s4Reference {
		policy = policy.WithReference()
	}
	// Fail fast on a bad policy; with load=auto the load value is only
	// known after loading, so that case is validated below.
	if loadAs != model.LoadAuto {
		policy.Load = string(loadAs)
		policy = policy.WithDefaults(tensor.S4DefaultPolicy())
		if err := policy.Validate(); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(2)
		}
	}
	switch l := loader.(type) {
	case model.GGUFLoader:
		l.LoadAs, l.Rounding = loadAs, *rounding
		loader = l
	case model.SafetensorsLoader:
		l.LoadAs, l.Rounding = loadAs, *rounding
		loader = l
	default:
		if loadAs != model.LoadNative {
			fmt.Fprintf(os.Stderr, "load: this loader supports only load=native, not %s\n", loadAs)
			os.Exit(2)
		}
	}
	w, err := loader.Load([]string{*modelPath})
	if err != nil {
		fmt.Fprintln(os.Stderr, "load:", err)
		os.Exit(exitLoad)
	}
	if *verbose {
		if w.Load != loadAs {
			fmt.Fprintf(os.Stderr, "load: %s resolved to %s\n", loadAs, w.Load)
		}
		switch w.Load {
		case model.LoadF32:
			fmt.Fprintln(os.Stderr, "load: weights converted to f32 at startup (file mapping released)")
		case model.LoadF16, model.LoadC4, model.LoadC8, model.LoadC16, model.LoadK8:
			count, bytes := w.Conversion()
			fmt.Fprintf(os.Stderr, "load: %d matrices converted to %s at startup (%d allocated bytes); matrices already in that format stay mapped\n", count, w.Load, bytes)
		}
	}
	policy.Load = string(w.Load)
	// Unset settings take the defaults; explicitly set ones are never replaced.
	policy = policy.WithDefaults(tensor.S4DefaultPolicy())
	policy.Load = string(w.Load)
	if err := policy.Validate(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	if *ctxLen > 0 {
		w.Config.ContextLen = *ctxLen
	}
	if err := report(w, *verbose); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(exitLoad)
	}

	// The command line owns both text ends: encoding and decoding.
	b, err := token.New(tokenVocabFrom(w.TokenizerMeta()))
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(exitLoad)
	}
	chain, err := samplerFrom(*temperature, *topk, *topp, *seed)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	sess, err := engine.NewSession(w, engine.Options{Threads: *threads, Sampler: chain, Policy: policy})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(exitLoad)
	}
	if *verbose {
		used, requested := sess.ThreadCounts()
		if sess.Pinned() {
			fmt.Println("threads: pinned one logical CPU per physical core (GOINFERENCE_PIN=0 disables)")
		} else {
			fmt.Println("threads: unpinned (topology unknown or affinity refused)")
		}
		if requested > used {
			fmt.Printf("threads: asked for %d, capped to %d (physical cores)\n", requested, used)
		}
		d, err := sess.S4Description()
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(exitLoad)
		}
		fmt.Println(d)
	}
	if *precisionDebug {
		ledger, err := policy.DebugLedger(w.Config.HiddenSize)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(2)
		}
		fmt.Println("s4 debug:", ledger)
	}
	defer sess.Close()

	// The chat template is applied here, never in the engine; with -no-chat the
	// prompt stays raw.
	promptText := *prompt
	if !*noChat {
		if template := w.Meta().ChatTemplate; template != "" {
			text, err := (GonjaRenderer{}).Render(template,
				[]Message{{Role: "user", Content: promptText}},
				true, bosString(w.Meta()), eosString(w.Meta()))
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(2)
			}
			promptText = text
		} else {
			// the built-in fallback template
			promptText = builtinLlamaTemplate([]Message{{Role: "user", Content: promptText}}, true)
		}
	}
	ids, err := b.Encode(promptText, true)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}

	stopDetector := newStopDetector(*stopFlag, *includeStop)
	detok := token.NewStop(token.NewDetokenizer(b), &stopDetector)
	var buffered strings.Builder
	out := newReply(os.Stdout, !*noChat, promptText)
	emit := func(text string) {
		if *noStream {
			buffered.WriteString(text)
			return
		}
		out.write(text)
	}
	prefillStart := time.Now()
	if err := sess.Prefill(ids); err != nil {
		fmt.Fprintln(os.Stderr, "prefill:", err)
		os.Exit(mapErr(err))
	}
	prefillElapsed := time.Since(prefillStart)
	decodeStart := time.Now()
	var generated int
	runErr := error(nil)
	for i := 0; i < *maxTokens; i++ {
		id, err := sess.Decode()
		if err != nil {
			runErr = err
			break
		}
		text, err := detok.Step(id)
		if err != nil {
			runErr = err
			break
		}
		if text != "" {
			emit(text)
		}
		generated++
		if sess.StoppedByEOG() && !*ignoreEOS {
			break
		}
	}
	if *noStream {
		out.write(buffered.String() + detok.Flush())
	}
	out.close()
	elapsed := time.Since(decodeStart)
	// The metrics line reports prefill and decode speed separately, and the
	// startup time before them.
	prefillTokS := 0.0
	if len(ids) > 0 {
		prefillTokS = float64(len(ids)) / prefillElapsed.Seconds()
	}
	decodeTokS := 0.0
	if elapsed.Seconds() > 0 {
		decodeTokS = float64(generated) / elapsed.Seconds()
	}
	fmt.Printf("generated %d tokens in %.2f s | startup %.2f s | prefill %d tok at %.1f tok/s | decode %.1f tok/s | %s\n",
		generated, elapsed.Seconds(), prefillStart.Sub(wallStart).Seconds(),
		len(ids), prefillTokS, decodeTokS, w.Load)
	if runErr != nil {
		fmt.Fprintln(os.Stderr, "generation:", runErr)
		os.Exit(mapErr(runErr))
	}
}

// bosString is the BOS piece's text, for the template's bos_token.
func bosString(m model.TokenizerMeta) string {
	if m.BOS >= 0 && int(m.BOS) < len(m.Tokens) {
		return m.Tokens[m.BOS]
	}
	return ""
}

// eosString is the EOS piece's text, for the template's eos_token.
func eosString(m model.TokenizerMeta) string {
	if m.EOS >= 0 && int(m.EOS) < len(m.Tokens) {
		return m.Tokens[m.EOS]
	}
	return ""
}

// tokenVocabFrom copies the model's tokenizer metadata into the tokenizer's
// vocabulary, so that the token package does not depend on model.
func tokenVocabFrom(m model.TokenizerMeta) token.Vocab {
	return token.Vocab{
		Tokens: m.Tokens, Scores: m.Scores, Types: m.Types,
		Model: m.Model, Pre: m.Pre, Merges: m.Merges,
		BOS: m.BOS, EOS: m.EOS, EOM: m.EOM, EOT: m.EOT, Unk: m.Unk, Pad: m.Pad,
		AddBOS: m.AddBOS, AddEOS: m.AddEOS, AddSpacePrefix: m.AddSpacePrefix,
	}
}

// samplerFrom builds the sampling chain from the flags; the seed fills the
// first bytes of the generator's key.
func samplerFrom(t float64, k int, p float64, seed uint64) (*sample.Chain, error) {
	if t <= 0 {
		return sample.NewGreedy(), nil
	}
	var seedArr [32]byte
	for i := 0; i < 8; i++ {
		seedArr[i] = byte(seed >> (8 * i))
	}
	return sample.NewChain(t, k, p, sample.RandSource(seedArr))
}

// report prints the loaded model's details when verbose.
func report(w *model.Weights, verbose bool) error {
	if !verbose {
		return nil
	}
	rep, err := w.MemoryReport()
	if err != nil {
		return err
	}
	fmt.Printf("model: arch=%s profile=%s load=%s\n", w.Arch, w.Profile, w.Load)
	fmt.Printf("memory: weights %d B (%s), params %d\n", rep.WeightBytes, w.Load, rep.Params)
	fmt.Printf("manifest: %d loaded, %d skipped\n", w.LoadedCount(), len(w.Manifest))
	for _, s := range w.Manifest {
		fmt.Printf("  skipped %s: %s (%d B)\n", s.Name, s.Reason, s.RawBytes)
	}
	fmt.Printf("sampler: threads=%d (GOMAXPROCS default)\n", runtime.GOMAXPROCS(0))
	return nil
}

// newStopDetector builds the stop-string detector.
func newStopDetector(stopFlag string, includeStop bool) token.StopDetector {
	var stops []string
	if strings.TrimSpace(stopFlag) != "" {
		for _, s := range strings.Split(stopFlag, ",") {
			if s != "" {
				stops = append(stops, s)
			}
		}
	}
	return *token.NewStopDetector(stops, includeStop)
}
