package stapes

// A rip's doubt, as stapes measures it: a span of bars is in doubt where what
// the rip heard there could as well have gone another way. Two doubts are
// measured, each a listener's pass can settle: who plays the notes over the
// bass, where the front end named no player surely, and where the beat falls.

import (
	"fmt"
	"math"
	"slices"

	"github.com/lixenwraith/audio"
)

// Doubt's kinds, by the row of the stack each marks
const (
	doubtPlayer = "player" // the lines row: who plays a note
	doubtBeat   = "beat"   // the grid row: where the beat falls
)

// ripDoubt is a span of bars a rip is unsure of, to exclusive
type ripDoubt struct {
	what     string
	from, to int
}

// span is the doubt's bars as a reader counts them, from 1
func (d ripDoubt) span() string {
	if d.to-d.from == 1 {
		return fmt.Sprintf("bar %d", d.from+1)
	}
	return fmt.Sprintf("bars %d to %d", d.from+1, d.to)
}

// says is what the rip is unsure of, in a line
func (d ripDoubt) says() string {
	if d.what == doubtPlayer {
		return "unsure who plays some notes in " + d.span()
	}
	return "unsure where the beat falls in " + d.span()
}

// The bounds doubt is measured on. A bar's player is in doubt where it holds
// playerDoubtNotes notes over the bass or more that the front end heard and
// named no family of surely (RipVoice.Family ""), and they are playerDoubtShare
// of its notes over the bass or more: such a note went to the line of the
// family it said most of, or of the note told nearest it. A span of
// beatDoubtBars bars is in doubt of its beat where it holds beatDoubtOnsets
// strong onsets a bar or more and they hold to a phase on the steps
// beatPhaseOff of a step or more from the rip's own, held at beatPhaseHeld or
// more, or hold to none, under beatPhaseNone (beatDoubts): onsets thrown at
// random hold to about one over the root of their count, a third of eight. A
// rip whose onsets hold to its phase under beatPhaseRip, on the whole, gives no
// phase to hold a span to, and doubts no beat.
const (
	playerDoubtNotes = 2
	playerDoubtShare = 0.25
	beatDoubtOnsets  = 4
	beatDoubtBars    = 2
	beatPhaseHeld    = 0.5
	beatPhaseNone    = 0.15
	beatPhaseOff     = 0.3
	beatPhaseRip     = 0.3
)

// ripDoubts are a rip's doubts, the player's and then the beat's, each in the
// order of its bars, but for the bars a listener's pass of its kind settled. A
// score is given, not heard, so it doubts nothing.
func ripDoubts(rp *ripped) []ripDoubt {
	if rp == nil || rp.rip == nil || rp.x == nil {
		return nil
	}
	var out []ripDoubt
	for _, d := range append(playerDoubts(rp.rip), beatDoubts(rp.rip)...) {
		out = append(out, runsOf(d.what, d.to, 1, func(b int) bool {
			return b >= d.from && !slices.ContainsFunc(rp.passes, func(p ripPass) bool { return p.what == d.what && p.from <= b && b < p.to })
		})...)
	}
	return out
}

// ripBarOf is the bar second t starts in on axis x, -1 outside the rip's bars
func ripBarOf(r *audio.Rip, x ripAxis, t float64) int {
	b := int(math.Floor(x.step(t) / float64(r.Meter.Steps())))
	if b < 0 || b >= len(r.Bars) {
		return -1
	}
	return b
}

// unsurePlayer is a note over the bass the front end heard and named no
// player of surely
func unsurePlayer(n audio.RipNote) bool {
	return !n.Bass && !n.Further && n.Line >= 0 && n.Voice != nil && n.Voice.Family == ""
}

// playerDoubts are the bars where the rip is unsure who plays its notes over
// the bass, where it has two lines or more to give them to
func playerDoubts(r *audio.Rip) []ripDoubt {
	if len(r.Lines) < 2 || len(r.Bars) == 0 {
		return nil
	}
	x := axisOf(r)
	unsure, all := make([]int, len(r.Bars)), make([]int, len(r.Bars))
	for _, n := range r.Notes {
		if n.Bass || n.Further || n.Line < 0 {
			continue
		}
		if b := ripBarOf(r, x, n.Start); b >= 0 {
			all[b]++
			if unsurePlayer(n) {
				unsure[b]++
			}
		}
	}
	return runsOf(doubtPlayer, len(r.Bars), 1, func(b int) bool {
		return unsure[b] >= playerDoubtNotes && float64(unsure[b]) >= playerDoubtShare*float64(all[b])
	})
}

// beatDoubts are the spans of bars, beatDoubtBars at a time, where the rip's
// beats and its strong onsets disagree. A strong onset is a strike of no pitch
// as the front end timed it, a drum's or none's, or the start of a note at the
// rip's median velocity or over that does not glide: a soft note, a grace note
// or a slide's start may lie off the steps in a steady take, a struck drum or
// an accent seldom does. Each onset is a phase on the steps of the beats, and a
// front end that reads onsets early or late throughout reads them all at one
// phase, the rip's own, which a span is held to: a span is in doubt where its
// onsets hold to a phase of their own, beatPhaseOff of a step or more from the
// rip's, as a beat misplaced there would, or to no phase at all, as onsets on
// no grid would.
func beatDoubts(r *audio.Rip) []ripDoubt {
	if len(r.Beats) < 2 || len(r.Bars) < beatDoubtBars {
		return nil
	}
	x := axisOf(r)
	vels := make([]float64, 0, len(r.Notes))
	for _, n := range r.Notes {
		vels = append(vels, n.Vel)
	}
	loud := median(vels)
	var all onsetPhase
	bars := make([]onsetPhase, len(r.Bars))
	onset := func(t float64) {
		if b := ripBarOf(r, x, t); b >= 0 {
			bars[b].add(x.step(t))
			all.add(x.step(t))
		}
	}
	for _, n := range r.Notes {
		if n.Vel >= loud && n.Bend == 0 {
			onset(n.Start)
		}
	}
	for _, h := range r.Struck {
		onset(h.Start)
	}
	if all.n < beatDoubtOnsets*len(r.Bars) || all.held() < beatPhaseRip {
		return nil // too few onsets, or none on one phase, to hold a span to
	}
	at := all.at()
	var out []ripDoubt
	for b := 0; b+beatDoubtBars <= len(r.Bars); b += beatDoubtBars {
		var span onsetPhase
		for _, p := range bars[b : b+beatDoubtBars] {
			span.sin, span.cos, span.n = span.sin+p.sin, span.cos+p.cos, span.n+p.n
		}
		if span.n < beatDoubtOnsets*beatDoubtBars {
			continue
		}
		off := math.Abs(math.Remainder(span.at()-at, 1))
		if span.held() < beatPhaseNone || span.held() >= beatPhaseHeld && off >= beatPhaseOff {
			if n := len(out); n > 0 && out[n-1].to == b {
				out[n-1].to = b + beatDoubtBars
			} else {
				out = append(out, ripDoubt{what: doubtBeat, from: b, to: b + beatDoubtBars})
			}
		}
	}
	return out
}

// onsetPhase sums onsets as phases on the steps of the beats, a step a turn
type onsetPhase struct {
	sin, cos float64
	n        int
}

func (p *onsetPhase) add(step float64) {
	a := 2 * math.Pi * (step - math.Floor(step))
	p.sin, p.cos, p.n = p.sin+math.Sin(a), p.cos+math.Cos(a), p.n+1
}

// held is how far the onsets hold to one phase, from 0 for none to 1 for all
// at one
func (p onsetPhase) held() float64 {
	if p.n == 0 {
		return 0
	}
	return math.Hypot(p.sin, p.cos) / float64(p.n)
}

// at is the phase they hold to, in steps, from -0.5 to 0.5
func (p onsetPhase) at() float64 { return math.Atan2(p.sin, p.cos) / (2 * math.Pi) }

// runsOf is each run of bars of n that doubt holds over, least bars long
func runsOf(what string, n, least int, doubt func(b int) bool) []ripDoubt {
	var out []ripDoubt
	for b := 0; b < n; {
		if !doubt(b) {
			b++
			continue
		}
		e := b
		for e < n && doubt(e) {
			e++
		}
		if e-b >= least {
			out = append(out, ripDoubt{what: what, from: b, to: e})
		}
		b = e
	}
	return out
}

// doubtAt is the doubt of a row to name with the cursor at bar: the one over
// the bar, else the next after it, else the first; false where it has none
func doubtAt(ds []ripDoubt, bar int) (ripDoubt, bool) {
	if len(ds) == 0 {
		return ripDoubt{}, false
	}
	for _, d := range ds {
		if bar < d.to {
			return d, true
		}
	}
	return ds[0], true
}

// doubtMark is a row's ? at its end: the doubt doubtAt names, and how many
// more the row has; "" for a row with none
func doubtMark(ds []ripDoubt, bar int) string {
	d, ok := doubtAt(ds, bar)
	if !ok {
		return ""
	}
	mark := "? " + d.what + ", " + d.span()
	if len(ds) > 1 {
		mark += fmt.Sprintf(" +%d", len(ds)-1)
	}
	return mark
}
