package stapes

// Rip seen finely: how much of the sound a cell holds, from all of it down to a few
// milliseconds, the wave of what sounds, the seconds beside the bars, and the note or
// the hit chosen.

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/terminal"
	"github.com/lixenwraith/terminal/tui"
)

// finest is the zoom that halves a step most often, to some 2 ms a cell
const finest = -6

// cellSteps is the steps a cell of the timeline holds at the view's zoom: at 0 a step,
// halved for each zoom under it; at 1 the beat the bar is felt in, as the cursor's line
// counts it, 6/8's dotted quarter; at 2 a bar, doubled for each over it
func (rv *ripView) cellSteps(m audio.Meter) float64 {
	_, beat := m.Felt()
	switch {
	case rv.zoom <= 0:
		return math.Exp2(float64(rv.zoom))
	case rv.zoom == 1:
		return float64(beat)
	}
	return float64(m.Steps()) * math.Exp2(float64(rv.zoom-2))
}

// whole is the least zoom that has all of it on the screen
func (rv *ripView) whole(m audio.Meter) int {
	at := *rv
	for at.zoom = finest; at.zoom < 20 && float64(rv.hi-rv.lo)/at.cellSteps(m) > float64(max(rv.pageW, 1)); at.zoom++ {
	}
	return at.zoom
}

// zoomTo takes the view to a zoom, the step at staying in the column it is drawn in
func (rv *ripView) zoomTo(zoom int, at float64, m audio.Meter) {
	col := cellOf(at, rv.cellSteps(m)) - rv.left
	rv.zoom = min(max(zoom, finest), max(rv.whole(m), 2))
	rv.left = cellOf(at, rv.cellSteps(m)) - min(max(col, 0), max(rv.pageW-1, 0))
}

// zoomWord says what a cell holds
func (rv *ripView) zoomWord(rp *ripped) string {
	x, cs := axisOf(rp.rip), rv.cellSteps(rp.rip.Meter)
	held := x.at(rv.at+cs) - x.at(rv.at)
	word := fmt.Sprintf("%.3g s", held)
	if held < 0.2 {
		word = fmt.Sprintf("%.3g ms", 1000*held)
	}
	switch {
	case !rp.barred():
		return word
	case rv.zoom == 0:
		return "step"
	case rv.zoom == 1:
		return "beat"
	case rv.zoom == 2:
		return "bar"
	case rv.zoom > 2:
		return fmt.Sprintf("%d bars", 1<<(rv.zoom-2))
	}
	return word
}

// cellOf is the cell step s lies in, where a cell holds cs of them; a step short of a
// cell by less than rounding makes is in it
func cellOf(s, cs float64) int { return int(math.Floor(s/cs + 1e-6)) }

// ends are the steps a mark lies between where a cell holds cs of them: the steps it is
// laid on, or under a step a cell where it was heard
func (m *ripMark) ends(cs float64) (from, to float64) {
	if cs < 1 && m.t1 > m.t0 {
		return m.t0, m.t1
	}
	return float64(m.from), float64(m.to)
}

// sounds is whether a mark sounds with the cursor on step at
func (m *ripMark) sounds(at float64) bool {
	from, to := m.t0, m.t1
	if to <= from {
		from, to = float64(m.from), float64(m.to)
	}
	return from <= at+1e-6 && at < to
}

// --- the wave ---

// waveBlock is the frames of the engine's rate a wave's peaks are kept over, 1.5 ms
const waveBlock = 64

// wavePart is one of the sounds a wave adds up, its peaks and how loud it is heard
type wavePart struct {
	peaks []float32
	gain  float64
}

// peaksOf is the peak of each block of a track, of one ear
func peaksOf(t audio.DeckTrack, frames int, right bool) []float32 {
	out := make([]float32, frames/waveBlock+1)
	for _, c := range t.Clips {
		x := c.Left
		if right && c.Right != nil {
			x = c.Right
		}
		for i := max(-c.At, 0); i < len(x) && c.At+i < frames; i++ {
			if v := x[i] * c.Gain; v > out[(c.At+i)/waveBlock] {
				out[(c.At+i)/waveBlock] = v
			} else if -v > out[(c.At+i)/waveBlock] {
				out[(c.At+i)/waveBlock] = -v
			}
		}
	}
	return out
}

// samplePeaks is the same of a recording's own samples, at its rate
func samplePeaks(x []float64, rate int) []float32 {
	per := float64(waveBlock) * float64(rate) / audio.AudioSampleRate
	out := make([]float32, int(float64(len(x))/per)+1)
	for i, v := range x {
		if k := min(int(float64(i)/per), len(out)-1); float32(math.Abs(v)) > out[k] {
			out[k] = float32(math.Abs(v))
		}
	}
	return out
}

// waveLanes are the waves of what is heard of a rip, or would be: its recording in the
// channels the deck has, its notes or its song as their lines are heard, or for both
// the recording over the other
func (a *tuiApp) waveLanes(rp *ripped) []ripLane {
	frames := frameAt(rp.seconds())
	kept := func(key string, make func() []float32) []float32 {
		if rp.waves == nil {
			rp.waves = map[string][]float32{}
		}
		if rp.waves[key] == nil {
			rp.waves[key] = make()
		}
		return rp.waves[key]
	}
	lane := func(name string, parts ...wavePart) ripLane { return ripLane{name: name, level: true, wave: parts} }
	// a sound of one track, the recording or a cut's own, an ear each
	ears := func(kind string, both bool) []ripLane {
		m, made := rp.made[kind]
		if !made || both {
			return []ripLane{lane(kind, wavePart{kept("x", func() []float32 { return samplePeaks(rp.x, rp.rate) }), 1})}
		}
		t := m.sound.Tracks[0]
		left := lane("left", wavePart{kept("left "+kind, func() []float32 { return peaksOf(t, frames, false) }), 1})
		if t.Clips[0].Right == nil {
			left.name = kind
			return []ripLane{left}
		}
		return []ripLane{left, lane("right", wavePart{kept("right "+kind, func() []float32 { return peaksOf(t, frames, true) }), 1})}
	}
	tracks := func(kind string) []ripLane {
		m := rp.made[kind]
		var parts []wavePart
		for i, name := range m.tracks {
			gain := 1.0
			if name != "" {
				gain = rp.gain(name)
			}
			parts = append(parts, wavePart{kept(fmt.Sprint(kind, " ", i, " ", m.of), func() []float32 { return peaksOf(m.sound.Tracks[i], frames, false) }), gain})
		}
		return []ripLane{lane(kind, parts...)}
	}
	what, beside := a.ripSource(a.rv.name, a.rv.src), a.s.heard.beside
	switch {
	case rp.mixes(what) && rp.made[beside].tracks != nil:
		return append(ears(rp.base(), true), tracks(beside)...)
	case rp.takeAt(what) >= 0:
		return ears(what, false)
	case what != hearsRecording && rp.made[what].tracks != nil:
		return tracks(what)
	case rp.x == nil:
		return nil
	}
	return ears(rp.base(), false)
}

// peak is a level lane's peak between two seconds, or of a live rip's between two steps
func (l *ripLane) peak(t0, t1, s0, s1 float64) float64 {
	peak := 0.0
	for _, m := range l.marks {
		if s := float64(m.from); s < s1 && float64(m.to) > s0 {
			peak = max(peak, m.vel)
		}
	}
	a := max(int(t0*audio.AudioSampleRate/waveBlock), 0)
	b := int(math.Ceil(t1 * audio.AudioSampleRate / waveBlock))
	sum := 0.0
	for _, p := range l.wave {
		if from, to := min(a, len(p.peaks)), min(max(b, a+1), len(p.peaks)); p.gain > 0 && from < to {
			v := p.gain * float64(slices.Max(p.peaks[from:to]))
			sum += v * v
		}
	}
	return max(peak, math.Sqrt(sum))
}

// loudest is the peak of the whole of a level lane, which its drawing is as high as
func (l *ripLane) loudest() float64 { return l.peak(0, math.Inf(1), math.Inf(-1), math.Inf(1)) }

// levelAt says a level lane's peak in a cell, in decibels under full scale
func levelAt(lane *ripLane, x ripAxis, cs float64, cell int) string {
	s := float64(cell) * cs
	peak := lane.peak(x.at(s), x.at(s+cs), s, s+cs)
	if peak < 1e-4 {
		return "silent"
	}
	return fmt.Sprintf("peak %.1f dB", 20*math.Log10(peak))
}

// drawWave draws a wave over a lane's rows, as high as its peak in each cell is of its
// loudest, in eighths of a row
func (a *tuiApp) drawWave(r tui.Region, lane *ripLane, x ripAxis, cs float64, cc int, cur bool) {
	th := &a.theme
	most := max(lane.loudest(), 1e-3)
	if len(lane.wave) == 0 { // a live rip's, a step at a time, at its own level
		most = 1
	}
	for i := range r.W {
		s := float64(a.rv.left+i) * cs
		h := int(math.Ceil(lane.peak(x.at(s), x.at(s+cs), s, s+cs) / most * float64(8*r.H)))
		if s >= float64(a.rv.hi) || s+cs <= float64(a.rv.lo) {
			h = 0
		}
		for y := range r.H {
			bg := th.Bg
			switch {
			case a.rv.left+i == cc:
				bg = th.CursorBg
			case cur:
				bg = th.FocusBg
			}
			r.Cell(i, y, eighths[min(max(h-8*(r.H-1-y), 0), 8)], th.HintFg, bg, terminal.AttrNone)
		}
	}
}

// --- the seconds ---

// tickOf is the seconds between the numbers of a ruler whose cell holds held seconds: 1,
// 2 or 5 of a power of ten, wide enough for a number and a space
func tickOf(held float64) float64 {
	for p := 0.001; ; p *= 10 {
		for _, k := range []float64{1, 2, 5} {
			if d := k * p; d >= held*float64(len(secondLabel(1000, d))+2) {
				return d
			}
		}
	}
}

// secondLabel is a second as a ruler of ticks dt apart numbers it
func secondLabel(t, dt float64) string {
	places := max(int(math.Ceil(-math.Log10(dt)-1e-9)), 0)
	if t < 60 {
		return strconv.FormatFloat(t, 'f', places, 64)
	}
	return fmt.Sprintf("%d:%0*.*f", int(t)/60, places+2+min(places, 1), places, math.Mod(t, 60))
}

// drawSeconds draws the seconds under the bars, each number from the cell its second
// falls in, with a line along what loops and a light one along a stretch chosen
func (a *tuiApp) drawSeconds(r tui.Region, rp *ripped, cs float64, cc int) {
	th := &a.theme
	x := axisOf(rp.rip)
	at := func(i int) float64 { return x.at(float64(a.rv.left+i) * cs) }
	dt := tickOf((at(r.W) - at(0)) / float64(max(r.W, 1)))
	cells := []rune(strings.Repeat(" ", r.W))
	for i := range cells {
		cells[i] = a.alongside(rp, (at(i)+at(i+1))/2, ' ')
	}
	number := make([]bool, r.W)
	free := 0
	for i := range cells {
		k := math.Floor(at(i+1)/dt - 1e-9)
		if t := k * dt; i < free || t < 0 || at(i) > t+1e-9*dt && i > 0 || at(i) > t+1e-6 {
			continue
		} else if label := []rune(secondLabel(t, dt)); i+len(label) <= r.W {
			copy(cells[i:], label)
			for j := range label {
				number[i+j] = true
			}
			free = i + len(label) + 1
		}
	}
	for i, ch := range cells {
		fg, bg := th.Unselected, th.Bg
		if number[i] {
			fg = th.HintFg
		}
		if a.rv.left+i == cc {
			bg = th.CursorBg
		}
		r.Cell(i, 0, ch, fg, bg, terminal.AttrNone)
	}
}

// alongside is what a ruler draws at second t: a line where what is heard loops, a light
// one where a stretch is chosen, else rest
func (a *tuiApp) alongside(rp *ripped, t float64, rest rune) rune {
	in := func(of [2]float64) bool { return of[1] > of[0] && t >= of[0] && t < of[1] }
	switch {
	case a.busy == "" && a.onDeck(rp) && in(a.s.heard.loop):
		return '═'
	case in(a.rv.stretch):
		return '─'
	}
	return rest
}

// --- the note chosen ---

// chosenNote is a note or a hit chosen in the lanes: the line or the drum it is of, its
// key, -1 for a hit, and where it sounds, in seconds
type chosenNote struct {
	part          string
	key           int
	start, length float64
	vel           float64
}

func (n chosenNote) String() string {
	if n.key < 0 {
		return fmt.Sprintf("%s, %s", n.part, stamp(n.start))
	}
	return fmt.Sprintf("%s %s, %s to %s, vel %.2f", n.part, noteName(n.key), stamp(n.start), stamp(n.start+n.length), n.vel)
}

// noteLanes is whether the opened row's lanes are notes and hits, which can be chosen
func (rv *ripView) noteLanes() bool {
	return rv.open && notesRow(rv.rows[rv.rowAt()].name)
}

// chose is whether a lane's mark is chosen
func (rv *ripView) chose(l *ripLane, m *ripMark) bool {
	return len(rv.notes) > 0 && slices.Contains(rv.notes, chosenOf(l, m))
}

// chosenOf is a lane's mark as it is chosen
func chosenOf(l *ripLane, m *ripMark) chosenNote {
	n := chosenNote{part: l.name, key: m.midi, start: m.start, length: m.dur, vel: m.vel}
	if l.drum {
		n.key = -1
	}
	return n
}

// chooseNote chooses the note or the hit of the lane at a step, or takes it back where it
// is chosen; more keeps those chosen before. False where the lane holds none there.
func (a *tuiApp) chooseNote(rp *ripped, lane int, at float64, more bool) bool {
	rv := &a.rv
	if lanes := rv.curLanes(); !rv.noteLanes() || lane >= len(lanes) {
		return false
	}
	l := &rv.curLanes()[lane]
	m := noteIn(l, at, rv.cellSteps(rp.rip.Meter))
	if m == nil {
		return false
	}
	n := chosenOf(l, m)
	if i := slices.Index(rv.notes, n); i >= 0 {
		rv.notes = slices.Delete(rv.notes, i, i+1)
		return true
	}
	if !more {
		rv.notes = nil
	}
	rv.notes = append(rv.notes, n)
	slices.SortFunc(rv.notes, func(a, b chosenNote) int { return cmp.Compare(a.start, b.start) })
	return true
}

// stepNote takes the cursor to the start of the lane's next note or hit, or of the one
// before
func (a *tuiApp) stepNote(rp *ripped, back bool) {
	rv := &a.rv
	lanes := rv.curLanes()
	if row := rv.rows[rv.rowAt()].name; !rv.noteLanes() && row != rowBeside && row != rowMarks || rv.lane >= len(lanes) {
		fmt.Fprintln(a.log, "( and ) step through a line's notes, or what differs: enter on their row opens its lanes")
		return
	}
	l := &lanes[rv.lane]
	to, found := 0.0, false
	for i := range l.marks {
		from, _ := l.marks[i].ends(0.5)
		if back && from < rv.at-1e-3 && (!found || from > to) || !back && from > rv.at+1e-3 && (!found || from < to) {
			to, found = from, true
		}
	}
	if !found {
		fmt.Fprintf(a.log, "no %s %s here\n", l.name, map[bool]string{true: "before", false: "after"}[back])
		return
	}
	rv.at = to
	a.seek(rp)
}

// chosenWords says what is chosen
func (rv *ripView) chosenWords() string {
	switch n := len(rv.notes); n {
	case 0:
		return ""
	case 1:
		return rv.notes[0].String()
	default:
		var parts []string
		for _, c := range rv.notes {
			name := c.part
			if c.key >= 0 {
				name += " " + noteName(c.key)
			}
			parts = append(parts, name)
		}
		return fmt.Sprintf("%d chosen: %s", n, strings.Join(parts, ", "))
	}
}
