// Command convert creates a Q8_0 copy of a GGUF as a new file; it never
// overwrites an existing one.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"runtime/debug"
	"time"

	"github.com/astrolox/goinference/conversion"
)

func main() {
	from := flag.String("from", "", "source GGUF")
	to := flag.String("to", "", "new GGUF (must not exist)")
	flag.Parse()
	if *from == "" || *to == "" {
		flag.Usage()
		os.Exit(2)
	}
	if _, err := os.Stat(*to + ".provenance.json"); err == nil {
		fatal(fmt.Errorf("provenance sidecar already exists: %s", *to+".provenance.json"))
	} else if !os.IsNotExist(err) { fatal(err) }
	f, err := os.Open(*from)
	if err != nil {
		fatal(err)
	}
	h := sha256.New()
	if _, err = io.Copy(h, f); err != nil {
		f.Close()
		fatal(err)
	}
	f.Close()
	count, err := conversion.ConvertQ8_0(*from, *to)
	if err != nil {
		fatal(err)
	}
	version := "unknown"
	if info, ok := debug.ReadBuildInfo(); ok {
		version = info.Main.Path + "@" + info.Main.Version
		for _, setting := range info.Settings {
			if setting.Key == "vcs.revision" || setting.Key == "vcs.modified" {
				version += " " + setting.Key + "=" + setting.Value
			}
		}
	}
	provenance := struct {
		Source           string `json:"source"`
		SourceSHA256     string `json:"source_sha256"`
		Tool             string `json:"tool"`
		UTC              string `json:"utc"`
		TensorsConverted int    `json:"tensors_converted"`
		Status           string `json:"status"`
	}{*from, hex.EncodeToString(h.Sum(nil)), version, time.Now().UTC().Format(time.RFC3339), count, "experimental"}
	b, err := json.MarshalIndent(provenance, "", "  ")
	if err != nil {
		fatal(err)
	}
	sidecar, err := os.OpenFile(*to+".provenance.json", os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
	if err != nil { fatal(fmt.Errorf("output created but provenance creation failed: %w",err)) }
	_, err = sidecar.Write(append(b,'\n'))
	if closeErr := sidecar.Close(); err==nil { err=closeErr }
	if err != nil {
		fatal(fmt.Errorf("output created but provenance write failed: %w", err))
	}
	fmt.Printf("converted %d rank-two tensors to Q8_0: %s (experimental)\n", count, *to)
}

func fatal(err error) { fmt.Fprintln(os.Stderr, err); os.Exit(1) }
