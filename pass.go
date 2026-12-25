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
	says     string    // what it changed, in a line
	at       []float64 // where, in seconds of the recording: a tap each, or a note's start
	of       [32]byte  // that recording's checksum, zero where none was taken
}

// passKind is a kind of pass: its words after the span, and what it does
type passKind struct {
	usage string
	run   func(s *Session, name string, rp *ripped, from, to int, words []string) (*ripped, ripPass, error)
}

// passKinds are the passes, by the word that names each
var passKinds = map[string]passKind{
	doubtBeat:   {"<seconds> ...", passBeat},
	doubtPlayer: {"<line>", passPlayer},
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
	next, pass, err := kind.run(s, name, rp, from-1, to, a[4:])
	if errors.Is(err, errStopped) {
		return stoppedAs("pass", err, name+"'s rip stands as it was")
	}
	if err != nil {
		return fmt.Errorf("pass: %w; %s's rip stands", err, name)
	}
	next.opts, next.opts.again = rp.opts, true
	pass.what, pass.from, pass.to, pass.line, pass.of = what, from-1, to, line, rp.sum
	next.passes = append(slices.Clone(rp.passes), pass)
	if err := s.takeRip(rp.file, name, next, next.opts.patternBars(), next.opts.nodrums); err != nil {
		return fmt.Errorf("pass: %w; %s's rip stands", err, name)
	}
	fmt.Fprintf(s.out, "%s, %s: %s\n", name, ripDoubt{from: from - 1, to: to}.span(), pass.says)
	return nil
}

// ripPassesSaid is how many passes a rip was given, as undo names it
func ripPassesSaid(rp *ripped) string {
	if len(rp.passes) == 0 {
		return ""
	}
	if len(rp.passes) == 1 {
		return " with its pass"
	}
	return fmt.Sprintf(" with %d passes", len(rp.passes))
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
func passBeat(s *Session, name string, rp *ripped, from, to int, words []string) (*ripped, ripPass, error) {
	taps := make([]float64, 0, len(words))
	for _, w := range words {
		t, err := strconv.ParseFloat(w, 64)
		if err != nil || !finite(t) || t < 0 {
			return nil, ripPass{}, fmt.Errorf("%q is no second of the recording", w)
		}
		taps = append(taps, t)
	}
	r := rp.rip
	bpb := r.Meter.Steps() / r.Meter.Beat()
	span, filled, err := tappedBeats(r.Beats, bpb, feltBeats(r.Meter), from, to, taps)
	if err != nil {
		return nil, ripPass{}, err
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
	next, err := s.hearSamples(rp.file, rp.x, rp.rate, rp.channels, &audio.RipGrid{Beats: given}, &meter, "")
	if err != nil {
		return nil, ripPass{}, err
	}
	next.sum = rp.sum
	says := fmt.Sprintf("the beat as tapped, %s", plural(len(taps), "tap"))
	if filled > 0 {
		says += fmt.Sprintf(", %d filled in", filled)
	}
	return next, ripPass{says: says, at: slices.Sorted(slices.Values(taps))}, nil
}

// feltBeats is how many of a rip's beats a beat the bar is felt in holds: three of
// 6/8's eighths, one of 4/4's quarters
func feltBeats(m audio.Meter) int {
	_, per := m.Felt()
	return per / m.Beat()
}

// tapEarly is how far before the recording a beat may lie and still be heard as it
// starts, and tapped
const tapEarly = 0.05

// tapsWanted is how many taps bars from to to take, to exclusive: a felt beat each,
// but for those of a pickup that lie before the recording
func tapsWanted(r *audio.Rip, from, to int) int {
	n, felt := 0, feltBeats(r.Meter)
	for i := from * r.Meter.Steps() / r.Meter.Beat(); i < min(to*r.Meter.Steps()/r.Meter.Beat(), len(r.Beats)); i += felt {
		if r.Beats[i] >= -tapEarly {
			n++
		}
	}
	return n
}

// tappedBeats is the beats of bars from to to, to exclusive and bpb beats a
// bar, as tapped: a tap each, or one each felt beats of them, from the first bar's
// downbeat to the last bar's last beat, between the rip's beats around the span. A
// gap of one and a half of the taps' beats or more is a tap or more missed, filled
// in evenly, and beats before the recording lead in at the taps' own pace. A rip
// reads a bar's beats from its bar lines alone, so each bar's taps are read as
// the line that fits them best, its downbeat where the line starts: one tap
// early or late moves the bar line by a share of its error, not the whole.
func tappedBeats(beats []float64, bpb, felt, from, to int, taps []float64) (span []float64, filled int, err error) {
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
	for _, k := range []int{1, felt} { // as the rip counts its beats, and as they are felt
		early := 0
		for i := i0; i < i1 && beats[i] < -tapEarly; i += k {
			early++
		}
		if len(all) == want || len(all)+early != want/k {
			continue
		}
		for range early {
			all = slices.Insert(all, 0, all[0]-beat)
		}
		all = splitBeats(all, beat, k)
	}
	if len(all) != want {
		return nil, 0, fmt.Errorf("%s for %s, %d beats: tap each beat once", plural(len(all), "beat"), ripDoubt{from: from, to: to}.span(), want/felt)
	}
	for b := 0; b < want; b += bpb {
		tapLineFit(all[b : b+bpb])
	}
	return all, filled, nil
}

// splitBeats parts each beat into k, evenly, the last as long as beat
func splitBeats(beats []float64, beat float64, k int) []float64 {
	out := make([]float64, 0, len(beats)*k)
	for i, b := range beats {
		next := b + beat
		if i+1 < len(beats) {
			next = beats[i+1]
		}
		for j := range k {
			out = append(out, b+(next-b)*float64(j)/float64(k))
		}
	}
	return out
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

// passPlayer gives the notes over the bass the span holds that the front end
// named no player of surely to the line named, a player's or melody and under,
// in the transcript and on the bars: the rest stay where the rip put them. Where
// they all stand on that line the pass says so, and settles the span as another does.
func passPlayer(_ *Session, name string, rp *ripped, from, to int, words []string) (*ripped, ripPass, error) {
	r := rp.rip
	var names []string
	for _, l := range r.Lines {
		names = append(names, l.Name)
	}
	if len(r.Lines) == 0 {
		return nil, ripPass{}, fmt.Errorf("%s has no line over the bass to give a note to", name)
	}
	if len(words) != 1 || !slices.Contains(names, words[0]) {
		return nil, ripPass{}, fmt.Errorf("a pass of the player names one line of %s: %s", r.Lines[0].Name, strings.Join(names, " or "))
	}
	line := slices.Index(names, words[0])
	next := *rp
	next.compress = false // a song made before is of the notes as they were
	nr := *r
	nr.Notes = slices.Clone(r.Notes)
	nr.Bars = slices.Clone(r.Bars)
	for b := from; b < to; b++ {
		nr.Bars[b].Lines = make([][]audio.Step, max(len(r.Bars[b].Lines), line+1))
		for l := range r.Bars[b].Lines {
			nr.Bars[b].Lines[l] = slices.Clone(r.Bars[b].Lines[l])
		}
	}
	x, steps := axisOf(r), r.Meter.Steps()
	var at, there []float64
	for i, n := range nr.Notes {
		b := ripBarOf(r, x, n.Start)
		if b < from || b >= to || !unsurePlayer(n) {
			continue
		}
		if n.Line == line {
			there = append(there, n.Start)
			continue
		}
		// its step on the bars, where they kept it: at its start's step, of its pitch
		pos := int(math.Round(x.step(n.Start))) - b*steps
		bar := &nr.Bars[b]
		if n.Line < len(bar.Lines) {
			at := slices.IndexFunc(bar.Lines[n.Line], func(st audio.Step) bool {
				return abs(st.Pos-pos) <= 1 && audio.StepPitch(r.Root, r.Scale, st.Deg, st.Oct, st.Acc) == n.MIDI
			})
			if at >= 0 {
				st := bar.Lines[n.Line][at]
				bar.Lines[n.Line] = slices.Delete(bar.Lines[n.Line], at, at+1)
				bar.Lines[line] = append(bar.Lines[line], st)
				slices.SortStableFunc(bar.Lines[line], func(a, b audio.Step) int { return a.Pos - b.Pos })
			}
		}
		nr.Notes[i].Line, nr.Notes[i].Second = line, line != 0
		at = append(at, n.Start)
	}
	switch {
	case len(at)+len(there) == 0:
		return nil, ripPass{}, fmt.Errorf("%s holds no note of no sure player off %s's line", ripDoubt{from: from, to: to}.span(), names[line])
	case len(at) == 0:
		next.compress = rp.compress
		return &next, ripPass{says: fmt.Sprintf("%s of no sure player left with %s", plural(len(there), "note"), names[line]), at: there}, nil
	}
	next.rip = &nr
	return &next, ripPass{says: fmt.Sprintf("%s of no sure player given to %s", plural(len(at), "note"), names[line]), at: at}, nil
}

// passAgain gives a rip ripped again the passes the rip in its place was given,
// each over the bars of the new rip that hold the seconds it acted at: the
// taps of a beat's, the notes of a player's. A pass the new rip cannot take,
// its beats counted otherwise or no note of no sure player left there, is
// said and dropped, the rest kept in order.
func (s *Session) passAgain(name string, passes []ripPass) {
	for _, p := range passes {
		rp := s.rips[name]
		if rp == nil || rp.x == nil || len(p.at) == 0 {
			return
		}
		if p.of != [32]byte{} && rp.sum != [32]byte{} && p.of != rp.sum {
			fmt.Fprintf(s.out, "%s's pass over %s is not kept: it was given another recording\n", name, ripDoubt{from: p.from, to: p.to}.span())
			continue
		}
		r := rp.rip
		from, to := p.barsIn(r)
		words := []string{name, p.what, strconv.Itoa(from + 1), strconv.Itoa(to + 1)}
		switch p.what {
		case doubtBeat:
			if from >= 0 && to >= 0 && !beatsAlike(r, p.at, from, to+1) {
				fmt.Fprintf(s.out, "%s's pass over %s is not kept: the new rip counts its beats otherwise there\n", name, ripDoubt{from: p.from, to: p.to}.span())
				continue
			}
			for _, t := range p.at {
				words = append(words, strconv.FormatFloat(t, 'f', 3, 64))
			}
		default:
			f := strings.Fields(p.line)
			words = append(words, f[len(f)-1])
		}
		was := ripDoubt{from: p.from, to: p.to}.span()
		if from < 0 || to < 0 {
			fmt.Fprintf(s.out, "%s's pass over %s is not kept: the new rip's bars do not hold it\n", name, was)
			continue
		}
		err := cmdPass(s, words)
		if errors.Is(err, errStopped) {
			fmt.Fprintf(s.out, "stopped: %s's rip again stands, without the passes it was still to be given\n", name)
			return
		}
		if err != nil {
			fmt.Fprintf(s.out, "%s's pass over %s is not kept: %v\n", name, was, strings.TrimPrefix(err.Error(), "pass: "))
		}
	}
}

// barsIn are the bars of a rip that hold what a pass acted at, the first and the last, -1
// outside its bars: a note is of the bar it starts in, and a tap of the beat it is nearest
// to, which a hand is before as often as after
func (p ripPass) barsIn(r *audio.Rip) (from, to int) {
	x, first, last, half := axisOf(r), slices.Min(p.at), slices.Max(p.at), 0.0
	if p.what == doubtBeat {
		_, felt := r.Meter.Felt()
		half = min(float64(felt), (x.step(last)-x.step(first))/float64(max(len(p.at)-1, 1))) / 2
	}
	return ripBarOf(r, x, x.at(x.step(first)+half)), ripBarOf(r, x, x.at(x.step(last)+half))
}

// beatsAlike says whether taps fall about as far apart as the rip's beats of
// bars from to to, to exclusive, or as those the bar is felt in: within a quarter of
// them either way
func beatsAlike(r *audio.Rip, taps []float64, from, to int) bool {
	bpb := r.Meter.Steps() / r.Meter.Beat()
	i0, i1 := from*bpb, min(to*bpb, len(r.Beats)-1)
	if len(taps) < 2 || i1 <= i0 {
		return false
	}
	t := slices.Sorted(slices.Values(taps))
	tap := (t[len(t)-1] - t[0]) / float64(len(t)-1)
	beat := (r.Beats[i1] - r.Beats[i0]) / float64(i1-i0)
	felt := beat * float64(feltBeats(r.Meter))
	return tap >= 0.75*beat && tap <= 1.25*beat || tap >= 0.75*felt && tap <= 1.25*felt
}
