package stapes

// A listener's pass in Rip: y on a row that ends in a ? offers the pass its
// doubt asks for, the recording heard from the bar before the span. The
// player's asks on the line which line plays the notes no player was sure of;
// the beat's has b tap each beat as it is heard, and Enter gives the taps to
// pass.

import (
	"cmp"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/terminal"
)

// tuiNow is the clock a tap is read by, a test's own where it sets one
var tuiNow = time.Now

// tapLate is how late a tap is pressed after the sound it answers left the
// mixer: a buffer handed to the mixer sounds a period on, which the listener
// hears and taps to then. The device's own wait after that is not known here.
func (s *Session) tapLate() time.Duration {
	return cmp.Or(s.files.buffer, audio.AudioBufferDuration)
}

// tapPass is a beat pass while its taps are given: the rip and its span, the second of
// the recording its hearing started at and when, and each tap's second
type tapPass struct {
	rip   *audio.Rip
	span  ripDoubt
	lead  float64
	start time.Time
	taps  []float64
}

// want is the beats the span holds, a tap each
func (tp *tapPass) want(rp *ripped) int { return tapsWanted(rp.rip, tp.span.from, tp.span.to) }

// passOffer is y on the cursor's row: the pass its doubt asks for, the one
// doubtAt names; nothing where the row doubts nothing
func (a *tuiApp) passOffer(rp *ripped) {
	rv := &a.rv
	row := &rv.rows[rv.rowAt()]
	d, ok := doubtAt(row.doubts, rv.barAt(rp.rip))
	switch {
	case !ok:
		fmt.Fprintf(a.log, "%s doubts nothing here: y helps a row that ends in a ?\n", row.name)
	case d.what == doubtBeat:
		rv.tap = &tapPass{rip: rp.rip, span: d}
		a.tapPlay(rp)
	default:
		a.playerPass(rp, d)
	}
}

// hearBefore hears the recording from the bar before span to the beat after
// it, however long, stopping what sounds first; the second it starts at, and
// false where it did not
func (a *tuiApp) hearBefore(rp *ripped, span ripDoubt) (float64, bool) {
	r := rp.rip
	bpb := r.Meter.Steps() / r.Meter.Beat()
	at := 0.0 // of the first bar, what the recording holds before it
	if span.from > 0 {
		at = max(r.Beats[(span.from-1)*bpb], 0)
	}
	end := r.Beats[min(span.to*bpb+1, len(r.Beats)-1)]
	if a.s.sounding() {
		a.execQ("hear stop")
	}
	if l := a.s.heard.loop; l[1] > l[0] {
		a.execQ("hear loop off")
	}
	err := a.exec(fmt.Sprintf("hear %s recording from %s to %s", a.rv.name, strconv.FormatFloat(at, 'f', 3, 64), strconv.FormatFloat(end, 'f', 3, 64)))
	return at, err == nil
}

// playerPass hears the span and asks on the line which line plays the notes of
// no sure player there, Enter giving the answer to pass
func (a *tuiApp) playerPass(rp *ripped, d ripDoubt) {
	name := a.rv.name
	var lines []string
	for _, l := range rp.rip.Lines {
		lines = append(lines, l.Name)
	}
	a.hearBefore(rp, d)
	takes := strings.Join(lines, " or ") + " · the notes there of no sure player go to it"
	var ask func(text string)
	ask = func(text string) {
		a.openPrompt("who plays "+d.span()+": ", text, func(v string) {
			back := func() { ask(v) }
			if !slices.Contains(lines, v) {
				fmt.Fprintf(a.log, "error: %q: want %s\n", v, strings.Join(lines, " or "))
				back()
				a.promptHint = ""
				return
			}
			if a.s.sounding() {
				a.execQ("hear stop")
				a.s.hist.press++ // the pass undoes as itself
			}
			line := fmt.Sprintf("pass %s %s %d %d %s", name, doubtPlayer, d.from+1, d.to, v)
			a.overEdits(name, "passes", func() { a.exec(line) }, back)
		})
		a.promptHint = takes
	}
	ask("")
}

// tapPlay hears the recording from the bar before the beat pass's span, the
// taps given so far dropped
func (a *tuiApp) tapPlay(rp *ripped) {
	tp := a.rv.tap
	tp.taps = nil
	at, ok := a.hearBefore(rp, tp.span)
	if !ok {
		a.rv.tap = nil
		return
	}
	tp.lead, tp.start = at, tuiNow()
}

// tapKey takes the keys while a beat pass is given: b taps, space hears the
// span again from the bar before it, Enter gives the taps, Esc drops them
func (a *tuiApp) tapKey(ev terminal.Event, r rune, rp *ripped) {
	rv := &a.rv
	tp := rv.tap
	switch {
	case ev.Key == terminal.KeyEscape:
		rv.tap = nil
		if a.s.sounding() {
			a.execQ("hear stop")
		}
		fmt.Fprintf(a.log, "the beat's pass is dropped: %s stands as it was\n", rv.name)
	case r == 'b': // no earlier than the recording, whose first beat may sound as it starts
		tp.taps = append(tp.taps, max(tp.lead+(tuiNow().Sub(tp.start)-a.s.tapLate()).Seconds()*a.s.heard.speed, 0))
	case r == ' ':
		a.tapPlay(rp)
	case ev.Key == terminal.KeyEnter:
		if len(tp.taps) < 2 {
			fmt.Fprintf(a.log, "%s so far, and a pass takes two or more: b on each beat of %s as it plays\n", plural(len(tp.taps), "tap"), tp.span.span())
			return
		}
		words := []string{"pass", rv.name, doubtBeat, strconv.Itoa(tp.span.from + 1), strconv.Itoa(tp.span.to)}
		for _, t := range slices.Sorted(slices.Values(tp.taps)) {
			words = append(words, strconv.FormatFloat(t, 'f', 3, 64))
		}
		line := strings.Join(words, " ")
		rv.tap = nil
		if a.s.sounding() {
			a.execQ("hear stop")
			a.s.hist.press++ // the pass undoes as itself
		}
		a.overEdits(rv.name, "passes", func() {
			a.tapGiven = tp // back in hand where the pass is refused
			a.exec(line)
		}, func() { rv.tap = tp })
	default:
		fmt.Fprintf(a.log, "b taps the beat · space hears %s again · enter keeps the taps · esc drops them\n", tp.span.span())
	}
}

// tapLine is the line over the keys while a beat pass is given
func (a *tuiApp) tapLine(rp *ripped) string {
	tp := a.rv.tap
	return fmt.Sprintf("b on each beat of %s as it plays: %d of %d tapped · enter keeps them · esc drops them", tp.span.span(), len(tp.taps), tp.want(rp))
}
