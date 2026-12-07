package tensor

import (
	"fmt"
	"os"
	"runtime"
	"strings"
	"sync/atomic"

	"golang.org/x/sys/unix"
)

// Thread pinning: each of the pool's computing threads is pinned to one
// logical CPU, one per physical core, so that the scheduler does not place a
// section's workers on hyperthread siblings. Where the topology is unreadable
// or affinity is refused, threads run unpinned. GOINFERENCE_PIN=0 disables
// pinning.

var pinList []int // one logical CPU per physical core; nil = unknown
var pinOff atomic.Int64
var pinDisabled = os.Getenv("GOINFERENCE_PIN") == "0"

func init() {
	seen := map[string]bool{}
	for cpu := 0; cpu < 4096; cpu++ {
		b, err := os.ReadFile(fmt.Sprintf("/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu))
		if err != nil {
			break
		}
		sib := strings.TrimSpace(string(b))
		if !seen[sib] {
			seen[sib] = true
			pinList = append(pinList, cpu)
		}
	}
}

// pinThread pins the calling goroutine's OS thread to one CPU. A rotating
// start spreads concurrent pools.
func pinThread() bool {
	if pinDisabled || len(pinList) == 0 {
		return false
	}
	cpu := pinList[int(pinOff.Add(1))%len(pinList)]
	runtime.LockOSThread()
	var set unix.CPUSet
	set.Set(cpu)
	if err := unix.SchedSetaffinity(0, &set); err != nil {
		return false
	}
	return true
}
