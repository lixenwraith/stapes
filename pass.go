package stapes

// A listener's pass: what a listener hears in a span of a rip's bars, given back
// to the rip in the place of what it heard there. Each kind is a row of
// passKinds; a pass is one command line, so a script replays it after the rip.

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/lixenwraith/audio"
)

// ripPass is a pass a rip was given, a span of its bars to exclusive, and the
// line that gave it
type ripPass struct {
	what     string
	from, to int
	line     string
	says     string // what it changed, in a line
}

// passKind is a kind of pass: its words after the span, and what it does
type passKind struct {
	usage string
	run   func(s *Session, name string, rp *ripped, from, to int, words []string) (*ripped, string, error)
}

// passKinds are the passes, by the word that names each
var passKinds = map[string]passKind{
	doubtBeat: {"<seconds> ...", passBeat},
}

// cmdPass gives a rip a listener's pass over bars from to to, counted from 1
func cmdPass(s *Session, a []string) error {
	name, what := a[0], a[1]
	kind, ok := passKinds[what]
	if !ok {
		return fmt.Errorf("pass: %q is no pass: %s", what, strings.Join(passNames(), " or "))
	}
	rp := s.rips[name]
	switch {
	case rp == nil:
		return fmt.Errorf("pass: no rip of this session is named %q", name)
	case rp.x == nil:
		return fmt.Errorf("pass: %s is a score, given and not heard: a pass changes what a recording's rip heard", name)
	}
	from, err1 := strconv.Atoi(a[2])
	to, err2 := strconv.Atoi(a[3])
	if err := errors.Join(err1, err2); err != nil || from < 1 || to < from || to > len(rp.rip.Bars) {
		return fmt.Errorf("pass: bars %s to %s: want two bars of %s's 1 to %d, the first not after the second", a[2], a[3], name, len(rp.rip.Bars))
	}
	line := "pass " + strings.Join(a, " ")
	next, says, err := kind.run(s, name, rp, from-1, to, a[4:])
	if errors.Is(err, errStopped) {
		return stoppedAs("pass", err, name+"'s rip stands as it was")
	}
	if err != nil {
		return fmt.Errorf("pass: %w; %s's rip stands", err, name)
	}
	next.opts, next.opts.again = rp.opts, true
	next.passes = append(slices.Clone(rp.passes), ripPass{what: what, from: from - 1, to: to, line: line, says: says})
	if err := s.takeRip(rp.file, name, next, next.opts.patternBars(), next.opts.nodrums); err != nil {
		return fmt.Errorf("pass: %w; %s's rip stands", err, name)
	}
	fmt.Fprintf(s.out, "%s, %s: %s\n", name, ripDoubt{from: from - 1, to: to}.span(), says)
	return nil
}

// passNames are the passes' words, sorted
func passNames() []string {
	var out []string
	for w := range passKinds {
		out = append(out, w)
	}
	slices.Sort(out)
	return out
}

// ripOnsetLeadSec is how far a rip's beats read before the sound they are of:
// audio reads an event ripOnsetLead frames early under its centered window and
// gives a grid's beats that early, so a beat of the rip's given back as a grid
// is given that much later, or it moves by it each time
const ripOnsetLeadSec = 2 * audio.RipFrameSec

// passBeat rips the recording again on the beats a listener tapped over the
// span, in seconds of the recording, the rip's own beats kept outside it
func passBeat(s *Session, name string, rp *ripped, from, to int, words []string) (*ripped, string, error) {
	taps := make([]float64, 0, len(words))
	for _, w := range words {
		t, err := strconv.ParseFloat(w, 64)
		if err != nil || !finite(t) || t < 0 {
			return nil, "", fmt.Errorf("%q is no second of the recording", w)
		}
		taps = append(taps, t)
	}
	r := rp.rip
	bpb := r.Meter.Steps() / r.Meter.Beat()
	span, filled, err := tappedBeats(r.Beats, bpb, from, to, taps)
	if err != nil {
		return nil, "", err
	}
	given := make([]float64, 0, len(r.Beats))
	for i, b := range r.Beats {
		switch {
		case i == from*bpb:
			given = append(given, span...)
		case i > from*bpb && i < to*bpb:
		default:
			given = append(given, b+ripOnsetLeadSec)
		}
	}
	lead := s.lead
	if rp.opts.lead != nil {
		s.lead = *rp.opts.lead
	}
	defer func() { s.lead = lead }()
	meter := r.Meter
	next, err := s.hearSamples(rp.file, rp.x, rp.rate, rp.channels, &audio.RipGrid{Beats: given}, &meter)
	if err != nil {
		return nil, "", err
	}
	says := fmt.Sprintf("the beat as tapped, %s", plural(len(taps), "tap"))
	if filled > 0 {
		says += fmt.Sprintf(", %d filled in", filled)
	}
	return next, says, nil
}

// tappedBeats is the beats of bars from to to, to exclusive and bpb beats a
// bar, as tapped: a tap each, from the first bar's downbeat to the last bar's
// last beat, between the rip's beats around the span. A gap of one and a half
// of the taps' beats or more is a tap or more missed, filled in evenly. A rip
// reads a bar's beats from its bar lines alone, so each bar's taps are read as
// the line that fits them best, its downbeat where the line starts: one tap
// early or late moves the bar line by a share of its error, not the whole.
func tappedBeats(beats []float64, bpb, from, to int, taps []float64) (span []float64, filled int, err error) {
	i0, i1 := from*bpb, to*bpb
	if bpb < 1 || i1 >= len(beats) {
		return nil, 0, fmt.Errorf("the rip's beats do not reach the span's end")
	}
	want := i1 - i0
	taps = slices.Sorted(slices.Values(taps))
	if len(taps) < 2 {
		return nil, 0, fmt.Errorf("a pass of the beat takes two taps or more, a tap a beat")
	}
	lo, hi := math.Inf(-1), beats[i1]
	if i0 > 0 {
		lo = beats[i0-1]
	}
	if taps[0] <= lo || taps[len(taps)-1] >= hi {
		return nil, 0, fmt.Errorf("taps from %.3fs to %.3fs: the span's beats lie after %.3fs and before %.3fs", taps[0], taps[len(taps)-1], max(lo, 0), hi)
	}
	gaps := make([]float64, len(taps)-1)
	for i := range gaps {
		gaps[i] = taps[i+1] - taps[i]
	}
	beat := slices.Sorted(slices.Values(gaps))[(len(gaps)-1)/2] // the lower middle: a missed tap's gap is long
	if beat <= 0 {
		return nil, 0, fmt.Errorf("two taps at one time: tap each beat once")
	}
	all := []float64{taps[0]}
	for i, g := range gaps {
		if n := int(math.Round(g / beat)); n >= 2 && g >= 1.5*beat {
			for k := 1; k < n; k++ {
				all = append(all, taps[i]+g*float64(k)/float64(n))
			}
			filled += n - 1
		}
		all = append(all, taps[i+1])
	}
	if len(all) != want {
		return nil, 0, fmt.Errorf("%s for %s, %d beats: tap each beat once", plural(len(all), "beat"), ripDoubt{from: from, to: to}.span(), want)
	}
	for b := 0; b < want; b += bpb {
		tapLineFit(all[b : b+bpb])
	}
	return all, filled, nil
}

// tapLineFit puts ys on the straight line through them, at 0, 1, ... in order, that
// fits them best by least squares
func tapLineFit(ys []float64) {
	n := float64(len(ys))
	if len(ys) < 2 {
		return
	}
	var sx, sy, sxx, sxy float64
	for i, y := range ys {
		x := float64(i)
		sx, sy, sxx, sxy = sx+x, sy+y, sxx+x*x, sxy+x*y
	}
	slope := (n*sxy - sx*sy) / (n*sxx - sx*sx)
	at := (sy - slope*sx) / n
	for i := range ys {
		ys[i] = at + slope*float64(i)
	}
}
