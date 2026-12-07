package main

import (
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// The models to look for when -model is not given, most preferred first. Each
// pattern is matched against a lower-case path.
var wantedModels = []*regexp.Regexp{
	regexp.MustCompile(`lfm[-_]?3([^0-9]|$)`),
	regexp.MustCompile(`lfm[-_]?2[._]5`),
	regexp.MustCompile(`lfm[-_]?2([^0-9._]|[._][^0-9]|$)`),
	regexp.MustCompile(`smollm[-_]?2([^0-9]|$)`),
	regexp.MustCompile(`tiny[-_]?llama`),
}

var (
	// Files that are not a whole text model: projectors, other modalities and
	// single shards of a split file.
	notTextModel = regexp.MustCompile(`(^|[-_./])(mmproj|vl|audio|embed|embedding|colbert|rerank|reranker)($|[-_./])|-[0-9]{5}-of-[0-9]{5}`)
	// The parameter count in a model's name, such as 135M or 1.7B.
	paramCount = regexp.MustCompile(`(^|[-_.])([0-9]+(\.[0-9]+)?)([mb])($|[-_./])`)
)

// Quantisations in order of preference; anything else ranks after them.
var wantedQuants = []string{"q4_k_m", "q8_0", "q6_k", "q5_k_m", "q4_0"}

const noModelMessage = `No model found in ./models/, ~/models/ or ~/.cache/huggingface/hub/.

Please download a suitable model, such as LFM3 (GGUF), into ./models/,
or use -model to name the model file you want to run.
`

// modelDirs lists where models are looked for.
func modelDirs() []string {
	dirs := []string{"models"}
	if home, err := os.UserHomeDir(); err == nil {
		dirs = append(dirs, filepath.Join(home, "models"), filepath.Join(home, ".cache", "huggingface", "hub"))
	}
	return dirs
}

// findModel returns the best model file under dirs, or "" when there is none.
// The most wanted model wins, then the largest, then the preferred
// quantisation, then the earliest directory.
func findModel(dirs []string) string {
	best, bestFamily, bestSize, bestQuant := "", len(wantedModels), 0.0, 0
	for _, dir := range dirs {
		root, err := filepath.EvalSymlinks(dir)
		if err != nil {
			continue
		}
		// Unreadable entries are passed over: the search is best effort.
		_ = filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() {
				return nil
			}
			rel, err := filepath.Rel(root, path)
			if err != nil {
				return nil
			}
			name := strings.ToLower(filepath.ToSlash(rel))
			switch {
			case strings.HasSuffix(name, ".gguf"):
			case filepath.Base(name) == "model.safetensors":
				name = filepath.ToSlash(filepath.Dir(name)) // named by its directory
			default:
				return nil
			}
			family := slices.IndexFunc(wantedModels, func(re *regexp.Regexp) bool { return re.MatchString(name) })
			if family < 0 || notTextModel.MatchString(name) {
				return nil
			}
			// Following the link rejects a dangling one.
			if st, err := os.Stat(path); err != nil || !st.Mode().IsRegular() {
				return nil
			}
			size, quant := parameters(name), quantRank(name)
			better := family < bestFamily ||
				family == bestFamily && (size > bestSize || size == bestSize && quant < bestQuant)
			if better {
				best, bestFamily, bestSize, bestQuant = filepath.Join(dir, rel), family, size, quant
			}
			return nil
		})
	}
	return best
}

// parameters reads the parameter count from a model's name; 0 when absent.
func parameters(name string) float64 {
	m := paramCount.FindStringSubmatch(name)
	if m == nil {
		return 0
	}
	n, err := strconv.ParseFloat(m[2], 64)
	if err != nil {
		return 0
	}
	if m[4] == "b" {
		return n * 1e9
	}
	return n * 1e6
}

// quantRank is the position of the name's quantisation in wantedQuants.
func quantRank(name string) int {
	if i := slices.IndexFunc(wantedQuants, func(q string) bool { return strings.Contains(name, q) }); i >= 0 {
		return i
	}
	return len(wantedQuants)
}
