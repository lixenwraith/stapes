package stapes

// A rip's doubt, as stapes measures it: the rip says how sure it is of
// nothing, so a span of bars is in doubt where what it heard there could as
// well have gone another way. Two doubts are measured, each a listener's pass
// can settle: which line over the bass leads, and where the beat falls.

import (
	"fmt"
	"math"

	"github.com/lixenwraith/audio"
)

// Doubt's kinds, by the row of the stack each marks
const (
	doubtLead = "lead" // the lines row: which line leads
	doubtBeat = "beat" // the grid row: where the beat falls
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
	if d.what == doubtLead {
		return "unsure which line leads in " + d.span()
	}
	return "unsure where the beat falls in " + d.span()
}

// The bounds doubt is measured on. A lead is in doubt over leadDoubtBars bars
// in a row, or more, where the two lines over the bass both sound and the
// fewer notes are at least leadNear of the more's. A bar's beat is in doubt
// where it holds beatDoubtOnsets onsets or more and fewer than beatNearShare
// of them start within beatNearStep of a step of its beats: onsets thrown at
// random land so a half of the time, so a bar under it is read no better than
// a guess.
const (
	leadDoubtBars   = 2
	leadNear        = 0.8
	beatDoubtOnsets = 4
	beatNearStep    = 0.25
	beatNearShare   = 0.5
)

// ripDoubts are a rip's doubts, the lead's and then the beat's, each in the
// order of its bars. A score is given, not heard, so it doubts nothing.
func ripDoubts(rp *ripped) []ripDoubt {
	if rp == nil || rp.rip == nil || rp.x == nil {
		return nil
	}
	return append(leadDoubts(rp.rip), beatDoubts(rp.rip)...)
}

// ripBarOf is the bar second t starts in on axis x, -1 outside the rip's bars
func ripBarOf(r *audio.Rip, x ripAxis, t float64) int {
	b := int(math.Floor(x.step(t) / float64(r.Meter.Steps())))
	if b < 0 || b >= len(r.Bars) {
		return -1
	}
	return b
}

// leadDoubts are the spans where the melody and the line under it are as busy
// as each other, so either could lead there
func leadDoubts(r *audio.Rip) []ripDoubt {
	if len(r.Lines) < 2 || len(r.Bars) == 0 {
		return nil
	}
	x := axisOf(r)
	n := make([][2]int, len(r.Bars))
	for _, note := range r.Notes {
		if note.Bass || note.Further || note.Line < 0 || note.Line > 1 {
			continue
		}
		if b := ripBarOf(r, x, note.Start); b >= 0 {
			n[b][note.Line]++
		}
	}
	near := func(c [2]int) bool {
		lo, hi := min(c[0], c[1]), max(c[0], c[1])
		return lo > 0 && float64(lo) >= leadNear*float64(hi)
	}
	return runsOf(doubtLead, len(r.Bars), leadDoubtBars, func(b int) bool { return near(n[b]) })
}

// beatDoubts are the bars whose onsets, the notes' and the strikes' of no
// pitch, fall off the steps of the beats as often as on them
func beatDoubts(r *audio.Rip) []ripDoubt {
	if len(r.Beats) < 2 || len(r.Bars) == 0 {
		return nil
	}
	x := axisOf(r)
	on, all := make([]int, len(r.Bars)), make([]int, len(r.Bars))
	onset := func(t float64) {
		b := ripBarOf(r, x, t)
		if b < 0 {
			return
		}
		all[b]++
		s := x.step(t)
		if math.Abs(s-math.Round(s)) <= beatNearStep {
			on[b]++
		}
	}
	for _, note := range r.Notes {
		onset(note.Start)
	}
	for _, h := range r.Struck {
		onset(h.Start)
	}
	return runsOf(doubtBeat, len(r.Bars), 1, func(b int) bool {
		return all[b] >= beatDoubtOnsets && float64(on[b]) < beatNearShare*float64(all[b])
	})
}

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
