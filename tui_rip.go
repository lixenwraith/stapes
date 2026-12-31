package stapes

// Rip, the second of the two places: the rips, and one open as a stack of rows
// from its sound to its song, a row a decoder's stage, each said whole or at
// the cursor and opened into lanes; a cursor to hear it from, keys that rip it
// again corrected, the verbs that go on from it, and the line a rip is asked
// for on. Every key is a command line through Execute, as everywhere in the TUI.

import (
	"cmp"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/color"
	"github.com/lixenwraith/terminal"
	"github.com/lixenwraith/terminal/tui"
)

// ripView is the rip view's state: the rip it shows and where its cursor is
type ripView struct {
	name   string   // the rip shown, by the name it was ripped under
	zoom   int      // what a cell holds (cellSteps): 0 a step, under it less, over it more
	src    string   // what Space plays, the last of recording, song and notes heard; "" the rip's first
	at     float64  // the cursor's step, counted from the first bar's downbeat, and its share
	row    string   // the cursor's row of the stack, by its name
	open   bool     // the cursor's row is opened: its lanes drawn, the keys in them
	here   bool     // a row says what it holds at the cursor, not of the whole rip
	lane   int      // the cursor's lane, of the opened row's
	left   int      // the first cell shown
	top    int      // the first line of the stack shown
	pageW  int      // the cells the last frame showed, a screen for PgUp and PgDn
	follow bool     // the cursor on the sound heard last, of a live rip, until it is moved
	tap    *tapPass // a beat's pass while its taps are given, nil otherwise
	// stretch is the stretch chosen, in seconds, none where its end is not past its
	// start, and began the second the last hearing began at
	stretch [2]float64
	began   float64
	// stretchBy is how it was chosen, and about the line it was drawn on, as a mark says
	stretchBy, about string
	notes            []chosenNote // the notes and hits chosen, by their start
	was              int          // the zoom before w showed the whole
	fit              bool         // the whole is shown as it is next drawn
	drawn            ripDrawn     // where the last frame drew what the mouse points at
	// pressed is a button held since it was pressed at step pressAt, dragged since it
	// moved, and wheeled that the wheel has moved the cells shown from the cursor
	pressed, dragged, wheeled bool
	pressAt                   float64
	// against is the other rip of the recording it is drawn against, by name, "" for none,
	// other that rip, and others the names of all there are
	against string
	other   *ripped
	others  []string
	marked  *ripRow // the listener's marks, nil for none
	// spectrum is the sound's row drawn as one, its bands as read, and midway that the
	// keys go to the middle of them as they are first drawn
	spectrum, midway bool
	bands            *spectra
	// held is the seconds a cell held before the last flip took it to another's bars, which
	// zoomed heldAt come nearest to it
	held   float64
	heldAt int
	// the lanes of the rip they were laid out from, laid out again for another
	lanesOf      *audio.Rip
	chosenIn     *audio.Rip // whose notes are
	lanes        []ripLane
	rows         []ripRow
	lo, hi       int // the steps the lanes span, hi exclusive
	cursorPlaced bool
}

// ripLane is a lane of the view, on steps: a line's notes or a drum's hits, and
// under a stage's row what it did, a cell showing how many, or the sound's level
type ripLane struct {
	name  string
	drum  bool
	tally bool       // what a stage did, a mark each
	level bool       // the sound's level, a live rip's a mark a step
	band  [2]float64 // of a spectrogram, the hertz of its at-th band, whose cells heat reads
	at    int
	heat  *spectra
	said  bool      // the listener's marks, each its words
	marks []ripMark // by their start
	there []ripMark // what the rip it is drawn against has and it lacks
	wave  []wavePart
}

// ripMark is a note or a hit on the view's steps, to exclusive
type ripMark struct {
	from, to int
	vel      float64
	note     string  // a note's name, "" for a hit; what a stage did it to, and why
	dur      float64 // a note's seconds
	t0, t1   float64 // the steps it was heard at, between two; none where it is of a step
	start    float64 // its second
	midi     int
	unlike   string // how it lies against the other's, in words, "" as that has it
	extra    bool   // which that has not
	id       string // of a listener's mark
}

// ripRow is a row of the stack: a stage of the rip, what it holds of the whole
// rip in a line, what a stage of the decoders did as a lane a kind, and the
// lanes Enter draws under it, none where it draws nothing. still is a line said
// whole and at the cursor alike, of a row a live rip has nothing in yet.
type ripRow struct {
	name   string
	whole  string
	still  string
	did    []ripLane
	lanes  []ripLane
	doubts []ripDoubt // the spans the rip is unsure of in this row, a ? each
	passed []ripPass  // the listener's passes that changed this row
}

// The rows of no decoder's stage, by name; the bars' is the stage's own name
const (
	rowSound    = "sound"
	rowBeside   = "beside"
	rowGiven    = "notes"
	rowGrid     = "grid"
	rowYou      = "you"
	rowLines    = "lines"
	rowBars     = "bars"
	rowPatterns = "patterns"
	rowSong     = "song"
)

// ripDid names what a stage did to a note or a hit, by audio.RipChangeKind;
// the bars lay a hit on a step where another stage moves a note's end
var ripDid = [...]string{"made", "dropped", "moved", "refused"}

const ripLaid = "laid"

// ripStageSays is each row in a line, a decoder's stage as the library says it
var ripStageSays = map[string]string{
	rowSound:      "the wave of what is heard, or after z its bands, Z hearing one alone",
	rowBeside:     "what the other has and this lacks, a lane a kind",
	rowGiven:      "the notes of each line and the hits of each drum, as the file gives them",
	rowMarks:      "what you marked, a kind of fault and words each",
	rowYou:        "the passes you gave the rip, each in the place of what it heard there",
	rowGrid:       "the beats and bars the notes are laid on, drawn as the ruler",
	"strikes":     "a note a strike starts, to its end",
	"glides":      "a sound followed across its cells, parted into the notes it rests on",
	"path":        "a pitch track's note, or a bass note no strike answers",
	"own pitch":   "a low note whose own pitch stands under its next partials",
	"steady rise": "a low note that rises not over its pitch's steady level",
	"settle":      "a note both registers heard, given to one line",
	"accounting":  "the notes held to the recording, and the strikes it brings back",
	"music start": "what starts before the music does",
	"highest key": "a note over the highest key, not written",
	rowLines:      "each line's notes as heard, before the bars",
	"picks":       "a drum's hits picked off its strength",
	rowBars:       "each line's notes and each drum's hits on their steps",
}

// ripLabW is the cells before the timeline: the cursor's mark, a row's name, or
// under an opened row a lane's, indented
const ripLabW = 14

// ripAxis places a rip's seconds on its steps: the meter's sixteenths between
// its beats, a time outside them at the nearest beat's length
type ripAxis struct {
	beats []float64
	sub   int // the steps a beat holds
}

func axisOf(r *audio.Rip) ripAxis {
	b := r.Beats
	if len(b) < 2 { // no beat heard: a beat at its tempo from its downbeat
		b = []float64{r.Downbeat, r.Downbeat + 60/float64(cmp.Or(r.BPM, audio.DefaultBPM))}
	}
	return ripAxis{beats: b, sub: r.Meter.Beat()}
}

// step is the step second t falls at, fractional
func (x ripAxis) step(t float64) float64 {
	b := x.beats
	j := min(max(sort.Search(len(b), func(k int) bool { return b[k] > t })-1, 0), len(b)-2)
	span := max(b[j+1]-b[j], 1e-6)
	return (float64(j) + (t-b[j])/span) * float64(x.sub)
}

// at is the second step s falls at
func (x ripAxis) at(s float64) float64 {
	b := x.beats
	j := min(max(int(math.Floor(s/float64(x.sub))), 0), len(b)-2)
	return b[j] + (s/float64(x.sub)-float64(j))*(b[j+1]-b[j])
}

// ripLanes lays a rip out as the view's lanes: its lines over the bass in their
// order, the bass, then each drum struck, a line or a drum with nothing left out;
// lo and hi are the steps it spans, the recording's start or its first note to
// the later of its last bar's end, the recording's and its last note's
func ripLanes(rp *ripped, seconds float64) (lanes []ripLane, lo, hi int) {
	r := rp.rip
	x := axisOf(r)
	steps := r.Meter.Steps()
	lines := make([]ripLane, len(r.Lines)+1)
	for i, l := range r.Lines {
		lines[i].name = l.Name
	}
	lines[len(r.Lines)].name = "bass"
	lo = min(0, int(math.Floor(x.step(0))))
	hi = max(len(r.Bars)*steps, int(math.Ceil(x.step(seconds))), 1)
	for _, n := range r.Notes {
		i := len(r.Lines)
		if !n.Bass {
			if n.Further || n.Line < 0 || n.Line >= len(r.Lines) {
				continue
			}
			i = n.Line
		}
		from := int(math.Round(x.step(n.Start)))
		to := max(int(math.Round(x.step(n.End))), from+1)
		lines[i].marks = append(lines[i].marks, ripMark{from: from, to: to, vel: n.Vel, note: noteName(n.MIDI), dur: n.End - n.Start,
			t0: x.step(n.Start), t1: x.step(n.End), start: n.Start, midi: n.MIDI})
		lo, hi = min(lo, from), max(hi, to)
	}
	byStart := func(a, b ripMark) int { return cmp.Compare(a.from, b.from) }
	for _, l := range lines {
		if len(l.marks) > 0 || rp.given != nil && slices.ContainsFunc(rp.given.lines, func(g givenLine) bool { return g.name == l.name }) {
			slices.SortStableFunc(l.marks, byStart)
			lanes = append(lanes, l)
		}
	}
	add := func(lane ripLane) {
		if len(lane.marks) > 0 {
			slices.SortStableFunc(lane.marks, byStart)
			lanes = append(lanes, lane)
			lo, hi = min(lo, lane.marks[0].from), max(hi, lane.marks[len(lane.marks)-1].to)
		}
	}
	if rp.given != nil { // whose hits are on no bar's steps
		for _, d := range rp.given.drums {
			lane := ripLane{name: d.name, drum: true}
			for _, h := range d.hits {
				at := x.step(h.Start)
				lane.marks = append(lane.marks, ripMark{from: int(math.Round(at)), to: int(math.Round(at)) + 1, vel: h.Vel, start: h.Start, t0: at, t1: at + 1})
			}
			if add(lane); len(lane.marks) == 0 {
				lanes = append(lanes, lane)
			}
		}
		return lanes, lo, hi
	}
	var heard [audio.DrumCount][]float64 // the steps each drum's hits were heard at, where the rip keeps them
	for _, h := range r.Drums {
		if h.Drum >= 0 && h.Drum < audio.DrumCount {
			heard[h.Drum] = append(heard[h.Drum], x.step(h.Start))
		}
	}
	for d := range audio.DrumCount {
		slices.Sort(heard[d])
		lane := ripLane{name: audio.InstrumentName(d), drum: true}
		for b, bar := range r.Bars {
			for _, st := range bar.Drums[d] {
				s := float64(b*steps + st.Pos)
				m := ripMark{from: int(s), to: int(s) + 1, vel: st.Vel, start: x.at(s)}
				if at, ok := nearest(heard[d], s); ok && math.Abs(at-s) < 1 {
					m.start, m.t0, m.t1 = x.at(at), at, at+1
				}
				lane.marks = append(lane.marks, m)
			}
		}
		add(lane)
	}
	return lanes, lo, hi
}

// nearest is the one of ascending values nearest to v, false for none
func nearest(of []float64, v float64) (float64, bool) {
	i, _ := slices.BinarySearch(of, v)
	switch {
	case len(of) == 0:
		return 0, false
	case i == len(of) || i > 0 && v-of[i-1] <= of[i]-v:
		i--
	}
	return of[i], true
}

// layout lays the rip out once for each rip it is shown, the cursor placed on
// its first bar's downbeat the first time
func (rv *ripView) layout(rp *ripped) {
	if rv.lanesOf == rp.rip {
		return
	}
	chosen := rv.notes
	if rv.chosenIn != rp.rip { // chosen of another rip than this
		chosen = nil
	}
	rv.lanesOf, rv.chosenIn = rp.rip, rp.rip
	if rv.tap != nil && rv.tap.rip != rp.rip { // its span is of a rip that is no more
		rv.tap = nil
	}
	rv.lanes, rv.lo, rv.hi = ripLanes(rp, rp.seconds())
	if !rp.barred() { // its beats are the seconds, which run past it
		rv.hi = max(int(math.Ceil(axisOf(rp.rip).step(rp.seconds()))), 1)
	}
	var beside ripRow
	rv.lanes, beside = rv.layBeside(rp)
	rv.rows, rv.notes = ripRows(rp, rv.name, rv.lanes, ripLane{name: "recording", level: true}), chosen
	if len(rv.others) > 0 && !rp.plain { // under the sound both are of
		rv.rows = slices.Insert(rv.rows, 1, beside)
	}
	if rv.marked != nil {
		at := 0
		for at < len(rv.rows) && (rv.rows[at].name == rowSound || rv.rows[at].name == rowBeside) {
			at++
		}
		rv.rows = slices.Insert(rv.rows, at, *rv.marked)
	}
	if !rv.cursorPlaced { // a rip comes up on its bars, opened where it heard anything
		rv.at, rv.cursorPlaced = 0, true
		switch rv.row, rv.open = rowBars, len(rv.lanes) > 0; {
		case rp.plain: // a recording alone, whole
			rv.row, rv.open, rv.fit = rowSound, true, true
		case rp.given != nil:
			rv.row, rv.fit = rowGiven, !rp.barred()
		}
	}
	rv.at = min(max(rv.at, float64(rv.lo)), float64(rv.hi-1))
	rv.open = rv.open && len(rv.rows[rv.rowAt()].lanes) > 0
	rv.lane = min(rv.lane, max(len(rv.curLanes())-1, 0))
}

// liveShow is a live rip as a screen draws it while the verb runs: laid out on
// the verb's goroutine at each bar the stream freezes, then handed over whole
// and never changed after, so the screen reads it and not the session
type liveShow struct {
	name, file   string
	pace         bool    // fed at the recording's own pace
	total, heard float64 // the recording's seconds, and those heard
	closing      bool    // all heard, and ripped again whole for its patterns
	rp           *ripped // the bars frozen, nil before the first; its rip the screen's copy
	lanes        []ripLane
	rows         []ripRow
	lo, hi       int
	level        ripLane // the sound's peaks a step
	kept         int     // the steps the frozen bars hold, whose peaks stand
}

// lay lays r, the bars the stream has frozen, out as the stack, the sound in x
// heard to now over them and open bars past them still revised. The screen's
// rip is a copy cut off from the slices the stream goes on appending to, and
// the peaks of the steps frozen bars hold are the last layout's, as their beats
// are frozen too: each layout reads only the sound after them.
func (ls *liveShow) lay(r *audio.Rip, x []float64, rate, open int) {
	rp := &ripped{rip: r, x: x, rate: rate, file: ls.file}
	lanes, lo, hi := ripLanes(rp, rp.seconds())
	from := lo
	if ls.rp != nil && lo >= ls.lo {
		from = max(ls.kept, lo)
	}
	i, _ := slices.BinarySearchFunc(ls.level.marks, from, func(m ripMark, s int) int { return cmp.Compare(m.from, s) })
	fresh := levelLane(rp, axisOf(r), from, hi)
	ls.level = ripLane{name: fresh.name, level: true, marks: append(slices.Clone(ls.level.marks[:i]), fresh.marks...)}
	ls.kept = len(r.Bars) * r.Meter.Steps()
	rows := ripRows(rp, ls.name, lanes, ls.level)
	if i := slices.IndexFunc(rows, func(r ripRow) bool { return r.name == rowGrid }); i >= 0 {
		rows[i].whole = gridLine(rp.rip, false)
	}
	n := plural(len(r.Bars), "bar")
	frozen := n + " frozen"
	if open > 0 {
		frozen += fmt.Sprintf(", %d more still revised", open)
	}
	for i := range rows {
		switch rows[i].name {
		case rowSound:
			rows[i].whole = fmt.Sprintf("%s kHz · drawn to %s", strconv.FormatFloat(float64(rate)/1000, 'g', 4, 64), clock(rp.seconds()))
		case rowBars:
			rows[i].whole = strings.Replace(rows[i].whole, n, frozen, 1)
		case rowPatterns:
			rows[i].still = "written once the whole recording is heard"
			if ls.closing {
				rows[i].still = "being written from the whole recording"
			}
		case rowSong:
			rows[i].still = "c compresses the rip into one once it is made"
		}
	}
	cp := *r
	cp.Beats, cp.Progression, cp.Bars = slices.Clone(r.Beats), slices.Clone(r.Progression), slices.Clone(r.Bars)
	cp.Notes, cp.Lines, cp.Stages, cp.Strikes, cp.Struck = nil, nil, nil, nil, nil
	rp.rip = &cp
	ls.rp, ls.lanes, ls.rows, ls.lo, ls.hi = rp, lanes, rows, lo, hi
}

// layoutLive takes the stack the live verb laid out last. While the cursor
// follows, it is on the sound heard last in the sound's row, and on the last
// frozen bar's end in any other, as the bars come a bar or two behind the sound.
func (rv *ripView) layoutLive(ls *liveShow) {
	if rv.lanesOf != ls.rp.rip {
		rv.lanesOf, rv.lanes, rv.rows, rv.lo, rv.hi = ls.rp.rip, ls.lanes, ls.rows, ls.lo, ls.hi
		if !rv.cursorPlaced && len(ls.lanes) > 0 { // on its bars, opened once they hold anything, as a rip comes up
			rv.cursorPlaced, rv.row, rv.open = true, rowBars, true
		}
	}
	if rv.follow {
		rv.at = float64(rv.hi - 1)
		if rv.rows[rv.rowAt()].name != rowSound {
			rv.at = min(rv.at, float64(ls.kept-1))
		}
	}
	rv.open = rv.open && len(rv.rows[rv.rowAt()].lanes) > 0
	rv.clamp(ls.rp.rip.Meter)
}

// rowAt is the cursor's row among the stack's, the bars' where a rip ripped
// again has none of its name
func (rv *ripView) rowAt() int {
	at := func(name string) int {
		return slices.IndexFunc(rv.rows, func(r ripRow) bool { return r.name == name })
	}
	if i := at(rv.row); i >= 0 {
		return i
	}
	return max(at(rowBars), 0)
}

// curLanes are the lanes the keys are in, the opened row's
func (rv *ripView) curLanes() []ripLane {
	if !rv.open || len(rv.rows) == 0 {
		return nil
	}
	return rv.rows[rv.rowAt()].lanes
}

// ripRows lays a rip out as the stack, in the order a rip runs: the sound, the
// grid, each of the notes' stages that did anything, the lines, the drums'
// picks, the bars, and what they were written as, the patterns and the song.
// A stage that changed nothing has no row, and a score has no sound; the
// sound's row draws level, the recording's peaks.
func ripRows(rp *ripped, name string, lanes []ripLane, level ripLane) []ripRow {
	r := rp.rip
	x := axisOf(r)
	var rows []ripRow
	if rp.x != nil {
		rows = append(rows, ripRow{name: rowSound, whole: soundLine(rp), lanes: []ripLane{level}})
	}
	switch {
	case rp.plain:
		return rows
	case rp.given != nil:
		return append(rows, ripRow{name: rowGiven, whole: givenCounts(lanes), lanes: lanes})
	}
	var player, beat []ripDoubt
	for _, d := range ripDoubts(rp) {
		if d.what == doubtPlayer {
			player = append(player, d)
		} else {
			beat = append(beat, d)
		}
	}
	var beats, players []ripPass
	for _, p := range rp.passes {
		if p.what == doubtBeat {
			beats = append(beats, p)
		} else {
			players = append(players, p)
		}
	}
	if len(rp.passes) > 0 {
		rows = append(rows, ripRow{name: rowYou, whole: youLine(rp.passes), lanes: []ripLane{youLane(rp, x)}})
	}
	rows = append(rows, ripRow{name: rowGrid, whole: gridLine(r, true), doubts: beat, passed: beats})
	stage := func(st audio.RipStage) {
		if did := stageLanes(r, x, st); len(did) > 0 {
			rows = append(rows, ripRow{name: st.String(), whole: stageLine(st, did), did: did, lanes: did})
		}
	}
	for st := audio.StageStrikes; st <= audio.StageHighest; st++ {
		stage(st)
	}
	var notes []ripLane
	for _, l := range lanes {
		if !l.drum {
			notes = append(notes, l)
		}
	}
	rows = append(rows, ripRow{name: rowLines, whole: linesLine(notes), lanes: notes, doubts: player, passed: players})
	stage(audio.StagePicks)
	did := stageLanes(r, x, audio.StageBars)
	return append(rows,
		ripRow{name: rowBars, whole: barsLine(rp, lanes, did), did: did, lanes: lanes},
		ripRow{name: rowPatterns, whole: patternsLine(rp, name)},
		ripRow{name: rowSong})
}

// stageLanes is what a stage of the decoders did, a lane a kind in the order
// made, dropped, moved and refused, a mark named for its note or hit and why.
// A hit the bars laid on a step is marked where they laid it.
func stageLanes(r *audio.Rip, x ripAxis, st audio.RipStage) []ripLane {
	var by [len(ripDid)]ripLane
	for _, c := range r.Stages {
		if c.Stage != st || c.Kind < 0 || int(c.Kind) >= len(by) {
			continue
		}
		name, t := noteName(c.MIDI), c.Start
		if c.MIDI < 0 {
			name = audio.InstrumentName(c.Drum)
			if c.Kind == audio.RipMoved {
				t = c.End
			}
		}
		if c.Why != audio.WhyNone {
			name += ": " + c.Why.String()
		}
		from := int(math.Round(x.step(t)))
		by[c.Kind].marks = append(by[c.Kind].marks, ripMark{from: from, to: from + 1, note: name})
	}
	var out []ripLane
	for k, l := range by {
		if len(l.marks) == 0 {
			continue
		}
		l.name, l.tally = ripDid[k], true
		if st == audio.StageBars && audio.RipChangeKind(k) == audio.RipMoved {
			l.name = ripLaid
		}
		slices.SortStableFunc(l.marks, func(a, b ripMark) int { return cmp.Compare(a.from, b.from) })
		out = append(out, l)
	}
	return out
}

// stageLine is what a stage did of the whole rip: the drums' picks a count a
// drum, any other how many it made, dropped, moved and refused
func stageLine(st audio.RipStage, did []ripLane) string {
	unit := "note"
	if st >= audio.StagePicks {
		unit = "hit"
	}
	var parts []string
	for _, l := range did {
		n := len(l.marks)
		switch l.name {
		case ripDid[audio.RipMade]:
			if st != audio.StagePicks {
				parts = append(parts, "made "+plural(n, unit))
				continue
			}
			by := map[string]int{}
			for _, m := range l.marks {
				by[m.note]++
			}
			var each []string
			for d := range audio.DrumCount {
				if c := by[audio.InstrumentName(d)]; c > 0 {
					each = append(each, fmt.Sprintf("%s %d", audio.InstrumentName(d), c))
				}
			}
			parts = append(parts, "made "+plural(n, unit), strings.Join(each, ", "))
		case ripDid[audio.RipDropped]:
			parts = append(parts, "dropped "+plural(n, unit)+mostWhy(l.marks))
		case ripDid[audio.RipMoved]:
			parts = append(parts, "moved "+plural(n, "end"))
		case ripDid[audio.RipRefused]:
			parts = append(parts, "refused "+plural(n, "strike")+mostWhy(l.marks))
		}
	}
	return strings.Join(parts, " · ")
}

// mostWhy says the reason most of a lane's marks carry, where any carries one
func mostWhy(marks []ripMark) string {
	by := map[string]int{}
	for _, m := range marks {
		if _, why, ok := strings.Cut(m.note, ": "); ok {
			by[why]++
		}
	}
	whys := slices.Sorted(maps.Keys(by))
	if len(whys) == 0 {
		return ""
	}
	most := slices.MaxFunc(whys, func(a, b string) int { return cmp.Compare(by[a], by[b]) })
	if len(whys) == 1 {
		return ", " + most
	}
	return ", most " + most
}

// soundLine is the recording a rip heard: how long, at what rate, and how many
// channels heard as one, where that is known: a stream gives them mixed
func soundLine(rp *ripped) string {
	ch := ""
	switch {
	case (rp.plain || rp.given != nil) && rp.channels > 1: // which nothing mixed yet
		ch = fmt.Sprintf(" · %d channels", rp.channels)
	case rp.channels == 1:
		ch = " · one channel"
	case rp.channels == 2:
		ch = " · two channels, ripped as one"
	case rp.channels > 2:
		ch = fmt.Sprintf(" · %d channels, ripped as one", rp.channels)
	}
	return fmt.Sprintf("%s · %s kHz%s", clock(rp.seconds()), strconv.FormatFloat(float64(rp.rate)/1000, 'g', 4, 64), ch)
}

// levelLane is the sound's peak a step, what the sound's row draws; a step of
// silence has no mark
func levelLane(rp *ripped, x ripAxis, lo, hi int) ripLane {
	lane := ripLane{name: "level", level: true}
	at := func(s int) int { return min(max(int(x.at(float64(s))*float64(rp.rate)), 0), len(rp.x)) }
	for s := lo; s < hi; s++ {
		peak := 0.0
		for _, v := range rp.x[at(s):max(at(s+1), at(s))] {
			peak = max(peak, math.Abs(v))
		}
		if peak >= 1e-4 {
			lane.marks = append(lane.marks, ripMark{from: s, to: s + 1, vel: min(peak, 1)})
		}
	}
	return lane
}

// gridLine is the grid a rip heard: its beats and how far apart they fall, once it
// stands what tempo that is where the rip has another, and the chords of its bars in
// the order they first sound
func gridLine(r *audio.Rip, stands bool) string {
	var parts []string
	if n := len(r.Beats) - 1; n < 1 {
		parts = append(parts, "no beat heard: its tempo's beats from the downbeat")
	} else {
		lo, hi := math.Inf(1), 0.0
		for i := range n {
			d := r.Beats[i+1] - r.Beats[i]
			lo, hi = min(lo, d), max(hi, d)
		}
		if hi-lo < 0.005 {
			parts = append(parts, fmt.Sprintf("%s, %.2fs apart", plural(n, "beat"), (lo+hi)/2))
		} else {
			parts = append(parts, fmt.Sprintf("%s, %.2f to %.2fs apart", plural(n, "beat"), lo, hi))
		}
	}
	if n := len(r.Beats) - 1; stands && n > 0 && r.BPM > 0 { // one typed is the rip's, whatever its beats fall at
		own := 60 * float64(n) / (r.Beats[n] - r.Beats[0]) * float64(r.Meter.Beat()) / audio.StepsPerBeat
		if math.Abs(own-float64(r.BPM)) > 0.03*float64(r.BPM) {
			parts = append(parts, fmt.Sprintf("which is %.0f bpm, not %d", own, r.BPM))
		}
	}
	var chords []string
	for b := range r.Progression {
		if c := ripChordAt(r, b); !slices.Contains(chords, c) {
			chords = append(chords, c)
		}
	}
	switch len(chords) {
	case 0:
	case 1:
		parts = append(parts, "one chord, "+chords[0])
	default:
		parts = append(parts, "chords "+strings.Join(chords, " "))
	}
	return strings.Join(parts, " · ")
}

// ripChordAt names the chord of bar b, the degree of its key the rip heard there;
// "" for a bar it heard none in
func ripChordAt(r *audio.Rip, b int) string {
	if b < 0 || b >= len(r.Progression) {
		return ""
	}
	return pitchNames[((audio.StepPitch(r.Root, r.Scale, r.Progression[b], 0, 0)%12)+12)%12]
}

// givenCounts counts what a file gives, by line and by drum
func givenCounts(lanes []ripLane) string {
	var parts []string
	for _, l := range lanes {
		if len(l.marks) > 0 {
			parts = append(parts, fmt.Sprintf("%s %d", l.name, len(l.marks)))
		}
	}
	return strings.Join(parts, ", ")
}

// linesLine counts each line's notes heard
func linesLine(notes []ripLane) string {
	var parts []string
	n := 0
	for _, l := range notes {
		if len(l.marks) > 0 {
			parts = append(parts, fmt.Sprintf("%s %d", l.name, len(l.marks)))
		}
		n += len(l.marks)
	}
	if n == 0 {
		return "no note heard"
	}
	return plural(n, "note") + " · " + strings.Join(parts, ", ")
}

// barsLine is what the bars hold: how many, their notes and hits or what was
// heard of neither, and the hits the bars dropped
func barsLine(rp *ripped, lanes, did []ripLane) string {
	notes, hits := 0, 0
	for _, l := range lanes {
		if l.drum {
			hits += len(l.marks)
		} else {
			notes += len(l.marks)
		}
	}
	parts := []string{plural(len(rp.rip.Bars), "bar")}
	switch {
	case notes == 0 && hits == 0 && rp.opts.nodrums: // what is missing before the bars it is missing from
		return "no note heard · drums off (6 turns them on) · " + parts[0]
	case notes == 0 && hits == 0:
		return "nothing heard: no note and no drum hit · " + parts[0]
	case notes == 0:
		parts = append(parts, "no note heard")
	default:
		parts = append(parts, plural(notes, "note"))
	}
	switch {
	case notes == 0 && hits == 0:
	case rp.opts.nodrums:
		parts = append(parts, "drums off (6 turns them on)")
	case hits == 0:
		parts = append(parts, "no drum hit heard")
	default:
		parts = append(parts, plural(hits, "hit"))
	}
	for _, l := range did {
		switch {
		case l.name != ripDid[audio.RipDropped]:
		case hits > 0: // the hits are named just before
			parts = append(parts, fmt.Sprintf("dropped %d%s", len(l.marks), mostWhy(l.marks)))
		default:
			parts = append(parts, "dropped "+plural(len(l.marks), "hit")+mostWhy(l.marks))
		}
	}
	return strings.Join(parts, " · ")
}

// ripPatternBars is the bars a pattern the rip wrote holds at most
func ripPatternBars(rp *ripped) int {
	return min(max(rp.opts.patternBars(), 1), max(audio.MaxPatternLen/rp.rip.Meter.Steps(), 1))
}

// patternsLine counts the patterns a rip wrote, by part
func patternsLine(rp *ripped, name string) string {
	if len(rp.wrote) == 0 {
		return "no pattern written"
	}
	var each []string
	for _, part := range audio.RipPartNames {
		n := 0
		for w := range rp.wrote {
			if strings.HasPrefix(w, name+"_"+part+"_") {
				n++
			}
		}
		if n > 0 {
			each = append(each, fmt.Sprintf("%s %d", part, n))
		}
	}
	return fmt.Sprintf("%s of up to %s · %s", plural(len(rp.wrote), "pattern"), plural(ripPatternBars(rp), "bar"), strings.Join(each, ", "))
}

// ripPatternsAt are the patterns a rip wrote that hold bar b, the melody's
// before the beat's and the bass's
func ripPatternsAt(rp *ripped, name string, b int) []string {
	var out []string
	for _, part := range [...]audio.RipPart{audio.RipMelody, audio.RipBeat, audio.RipBass} {
		if n := fmt.Sprintf("%s_%s_%d", name, audio.RipPartNames[part], b/ripPatternBars(rp)+1); rp.wrote[n] != nil {
			out = append(out, n)
		}
	}
	return out
}

// barAt is the bar of the rip the cursor is in, the first for a pickup and the last
// past them all
func (rv *ripView) barAt(r *audio.Rip) int {
	return min(max(cellOf(rv.at, float64(r.Meter.Steps())), 0), max(len(r.Bars)-1, 0))
}

// past is whether the cursor is on sound after the rip's last bar, as a live rip's is
// while its bars come behind
func (rv *ripView) past(r *audio.Rip) bool {
	return cellOf(rv.at, float64(r.Meter.Steps())) >= len(r.Bars)
}

// listOf joins names as a cell holds them, a name that repeats counted, the
// first few said and the rest counted
func listOf(names []string, most int) string {
	var order []string
	n := map[string]int{}
	for _, name := range names {
		if n[name] == 0 {
			order = append(order, name)
		}
		n[name]++
	}
	var out []string
	for i, name := range order {
		if i == most {
			out = append(out, fmt.Sprintf("+%d", len(order)-most))
			break
		}
		if n[name] > 1 {
			name = fmt.Sprintf("%s ×%d", name, n[name])
		}
		out = append(out, name)
	}
	return strings.Join(out, ", ")
}

// showRip puts the row's cursor on the rip ripped under name, or on what an
// earlier session left of one, which Rip then shows under the row; the rip's
// own cursor stays where it was for the same name
func (a *tuiApp) showRip(name string) {
	rv := &a.rv
	if rv.name != name {
		zoom := rv.zoom
		if rp := a.shown(); rp != nil && rp.plain { // whose zoom is its length's
			zoom = 0
		}
		*rv = ripView{name: name, zoom: zoom}
	}
	rv.lanesOf = nil // laid out again: a correction may have ripped it again
	a.ripNew = false
}

// openRip shows Rip on that rip, the keys in it
func (a *tuiApp) openRip(name string) {
	if a.s.rips[name] == nil && a.s.hasRipRecord(name) {
		if err := a.exec("reopen " + name); err != nil { // it opens as an earlier session's
			if a.refused == nil {
				a.refused = map[string]diskState{}
			}
			a.refused[name] = diskOf(a.ripRecording(name)) // until the file there is another
			if !strings.Contains(err.Error(), name) {      // a reader's own words name neither
				fmt.Fprintf(a.log, "error: the recording of %s does not read: %v · it is %s\n", name, err, a.ripRecording(name))
			}
		} else {
			delete(a.refused, name)
			rp := a.s.rips[name]
			as := "is back as it was left"
			if !a.setTransport(rp.rip) {
				as = "is back · the tempo and key stay the session's"
			}
			others := slices.DeleteFunc(a.s.ripWrote(name), func(n string) bool { return !a.s.pats.has(n) || rp.wrote[n] != nil || len(a.made.wrote[n]) > 0 })
			if len(others) > 0 { // the document is of before the save its record is of
				as = "is back as it was last kept, which made no " + listOf(others, 2)
			}
			fmt.Fprintf(a.log, "%s %s · its earlier passes and corrections are past undo\n", name, as)
		}
	}
	a.showRip(name)
	a.view, a.ripOpen = viewRip, true
}

// setTransport puts the transport at a rip's meter, tempo, key and tuning, as rip did,
// a line each, where the session stands as it started and nothing plays: its patterns
// are written in that key. False where the session stands at others.
func (a *tuiApp) setTransport(r *audio.Rip) bool {
	s := a.s
	if s.bpm != audio.DefaultBPM || s.root != audio.DefaultRootNote || s.scale != audio.ScalePhrygian || s.meter.Doc() != "" || len(s.prog) > 0 || s.eng.Tuning() != 0 || s.eng.IsMusicPlaying() || s.alone != nil {
		return s.bpm == r.BPM && s.root == r.Root && s.scale == r.Scale
	}
	a.playAs(r)
	return true
}

// followRips gives the session the tempo, meter and key of a rip that undo or redo put
// in another's place, where it played at that one's; was are the rips before it
func (a *tuiApp) followRips(was map[string]*ripped) {
	s := a.s
	for name, old := range was {
		now := s.rips[name]
		if now == nil || now.rip == old.rip || s.bpm != old.rip.BPM || s.root != old.rip.Root || s.scale != old.rip.Scale || s.meter != old.rip.Meter ||
			s.bpm == now.rip.BPM && s.root == now.rip.Root && s.scale == now.rip.Scale && s.meter == now.rip.Meter {
			continue
		}
		said, _, _ := a.log.newest()
		a.playAs(now.rip)
		fmt.Fprintf(a.log, "%s · at its tempo and key again\n", said)
		return
	}
}

// playAs runs the lines that set the tempo, meter, key and tuning a rip was heard at
func (a *tuiApp) playAs(r *audio.Rip) {
	s := a.s
	if r.Meter != s.meter {
		a.exec("meter " + r.Meter.String())
	}
	a.exec(fmt.Sprintf("bpm %d", r.BPM))
	key := fmt.Sprintf("key %d %s", r.Root, scaleName(r.Scale))
	for _, deg := range r.Progression {
		key += " " + strconv.Itoa(deg)
	}
	a.exec(key)
	if r.Tuning != s.tuning {
		a.exec("tuning " + strconv.FormatFloat(r.Tuning, 'g', -1, 64))
	}
}

// ripDone is what is said as a rip ends: the passes it could not take first, and what
// goes on from it, which is not the same for a score or where nothing was heard
func (a *tuiApp) ripDone(name string, asked bool) string {
	rp := a.s.rips[name]
	var parts []string
	for _, l := range slices.Backward(a.log.Lines()) {
		if strings.HasPrefix(l, "> ") {
			break
		}
		if strings.HasPrefix(l, name+"'s pass over ") && strings.Contains(l, " is not kept: ") || strings.HasPrefix(l, "stopped: "+name+"'s rip again stands") {
			parts = append([]string{l}, parts...)
		}
	}
	if asked && len(parts) > 0 { // the stop came once the new rip stood
		parts = append(parts, "^Z takes the rip back with its passes")
	}
	switch {
	case len(rp.wrote) == 0:
		parts = append(parts, name+" heard nothing", "0 rips it again under other words", "esc goes back to the rips")
	case rp.x == nil:
		parts = append(parts, name+": space plays its notes", "c compresses it into a song", "6 takes its drums off or on", "^S saves its patterns")
	default:
		back := "esc goes back to the rips"
		if a.lay(rp); a.rv.open { // as a first rip comes up, and one whose lanes were open
			back = "esc goes to its rows"
		}
		parts = append(parts, name+": space plays it from the cursor", "c compresses it into a song", "1 to 6 correct it", "^S saves its patterns", back)
	}
	return strings.Join(parts, " · ")
}

// ripSel is the rips of the row and where its cursor is among them: on the rip
// shown, on the first where that one is gone or none was shown yet, and past
// them all, on the plus, where a rip is to start or there is none
func (a *tuiApp) ripSel() (names []string, at int) {
	names = a.ripNames()
	at = slices.Index(names, a.rv.name)
	switch {
	case a.ripNew || len(names) == 0:
		at, a.ripOpen = len(names), false
	case at < 0:
		at, a.ripOpen = 0, false
		a.showRip(names[0])
	}
	return names, at
}

// ripNames are the rips Rip lists, by name, this session's and those the documents'
// patterns and songs are named as of, then the recordings opened with none, and the cuts
// of the set opened
func (a *tuiApp) ripNames() []string {
	seen := map[string]bool{}
	if a.busyRip != "" {
		seen[a.busyRip] = true
	}
	for n := range a.s.rips {
		seen[n] = true
	}
	for _, n := range a.s.songs.order {
		if a.s.ripFrom(n) != "" {
			seen[n] = true
		}
	}
	asked := map[string]bool{}
	for _, n := range a.s.pats.order {
		if name, _, _ := ripNamed(n); name != "" && !seen[name] && !asked[name] {
			asked[name] = true
			if a.s.ripStood(name) {
				seen[name] = true
			}
		}
	}
	opened := slices.SortedFunc(maps.Keys(a.s.opened), func(x, y string) int {
		return cmp.Or(cmp.Compare(filepath.Base(x), filepath.Base(y)), cmp.Compare(x, y))
	})
	names := append(slices.Sorted(maps.Keys(seen)), slices.DeleteFunc(opened, func(n string) bool { return a.s.review.cut(n) >= 0 })...)
	if r := a.s.review; r != nil { // whose order is its own
		for i := range r.set.Clips {
			names = append(names, r.name(i))
		}
	}
	return names
}

// ripsKey takes the keys of the row of rips: the cursor, which the rip under
// the row follows, Space, which plays that rip from its start and stops what
// sounds, and Enter, which goes into the rip, or on the plus to the files, where
// a recording or a score is picked
func (a *tuiApp) ripsKey(ev terminal.Event, r rune, names []string, at int) {
	space := r == ' '
	if rp := a.shown(); rp != nil && r != 0 && strings.ContainsRune("<>,.", r) {
		a.hearKey(rp, r)
		return
	}
	if at < len(names) && a.s.review.cut(names[at]) >= 0 {
		switch {
		case space && a.s.sounding():
			a.exec("hear stop")
			return
		case space, ev.Key == terminal.KeyEnter:
			a.exec("review go " + quotePath(recordingWord(names[at])))
			return
		case isDelete(ev):
			a.exec("review close")
			return
		case r != 0 && !strings.ContainsRune("hlgG<>,.", r):
			fmt.Fprintf(a.log, "enter takes %s in hand, and %c works there\n", recordingWord(names[at]), r)
			return
		}
	}
	switch {
	case at < len(names) && a.s.opened[names[at]] != nil && (ev.Key == terminal.KeyEnter || isDelete(ev) || r == '0'):
		if isDelete(ev) {
			a.closeShown()
			return
		}
		if a.ripOpen = true; r == '0' {
			a.promptRip(a.shown().file, "", "")
		}
		return
	case a.undoes(ev): // which may take the rip under the row, or bring one back
		return
	case space && a.s.sounding():
		a.exec("hear stop")
	case space && at < len(names):
		switch rp := a.shown(); {
		case rp != nil:
			a.hearFrom(rp, a.ripSource(names[at], ""), 0)
		case a.bringsBack(names[at]):
			fmt.Fprintf(a.log, "enter brings %s back from its record, and then space plays it\n", names[at])
		default:
			fmt.Fprintf(a.log, "no record of %s brings it back: %s\n", names[at], a.earlierRip(names[at]))
		}
	case ev.Key == terminal.KeyEnter && at < len(names):
		a.openRip(names[at])
	case ev.Key == terminal.KeyEnter:
		a.openFiles()
	case ev.Key == terminal.KeyLeft || r == 'h':
		at--
	case ev.Key == terminal.KeyRight || r == 'l':
		at++
	case r == 'g' || ev.Key == terminal.KeyHome:
		at = 0
	case r == 'G' || ev.Key == terminal.KeyEnd:
		at = len(names)
	case at < len(names) && strings.ContainsRune("0123456cpfFxrsnyt", r):
		n, how := names[at], "enter goes into %s, and it works there"
		switch file, rp := a.ripRecording(n), a.s.rips[n]; {
		case rp != nil && rp.x == nil && (r == 'f' || r == 'r'):
			fmt.Fprintf(a.log, "%c is no key of %s: a score has no recording\n", r, n)
			return
		case rp != nil:
		case a.bringsBack(n):
			how = "enter brings %s back, and it works there"
		case r == '0' && file != "" && fileThere(a.s.path(file)), (r == 'p' || r == 'x') && a.s.songs.has(n):
		default:
			fmt.Fprintf(a.log, "%c is no key of %s\n", r, strings.TrimPrefix(a.earlierRip(n), "enter goes into "))
			return
		}
		fmt.Fprintf(a.log, "%c is a key of the rip: "+how+"\n", r, n)
	}
	at = min(max(at, 0), len(names))
	if a.ripNew = at == len(names); !a.ripNew {
		a.showRip(names[at])
	}
}

// ripKey takes Rip's keys: the row's while the keys are on it, else those of the
// rip under it, the cursor, hearing from it, corrections and the verbs that go
// on from the rip. Esc backs out of the rip to the row.
func (a *tuiApp) ripKey(ev terminal.Event) {
	rv := &a.rv
	r := rune(0)
	if ev.Key == terminal.KeyRune {
		r = ev.Rune
	}
	if names, at := a.ripSel(); !a.ripOpen {
		a.ripsKey(ev, r, names, at)
		return
	}
	rp := a.shown()
	if rp != nil {
		a.lay(rp)
		a.followSound(rp)
	}
	if rv.tap != nil && rp != nil {
		a.tapKey(ev, r, rp)
		return
	}
	rv.tap = nil
	switch {
	case rp != nil && len(rp.takes) > 0 && a.cutKey(rp, ev, r):
		return
	case rp != nil && (rp.plain || !heardNothing(rp)) && a.hearKey(rp, r):
		return
	case rp != nil && (a.besideKey(rp, r) || a.saidKey(rp, r)):
		return
	case rp != nil && isDelete(ev) && a.onMark():
		a.delMark(rp)
		return
	case rp != nil && (rp.plain || rp.given != nil):
		a.plainKey(rp, ev, r)
		return
	case ev.Key == terminal.KeyEscape && rv.unchoose():
		return
	case ev.Key == terminal.KeyEscape:
		if rp != nil && rv.open { // out of a row's lanes, then out of the rip
			rv.open = false
			return
		}
		a.ripOpen = false
		return
	case r == '0':
		a.ripAgain()
		return
	case r == ' ':
		a.ripSpace(rp)
		return
	case rp != nil && r != 0 && strings.ContainsRune("ra<>,.iouzZ", r): // of a rip that heard nothing
		a.hearKey(rp, r)
		return
	case r == 'p' && !a.s.songs.has(rv.name) && rp == nil:
		fmt.Fprintf(a.log, "no song of %s is in the documents · %s\n", rv.name, a.ripWayBack())
		return
	case rp != nil && heardNothing(rp) && r != 0 && strings.ContainsRune("psnbxcfF{}", r):
		fmt.Fprintf(a.log, "%s heard nothing, and nothing is made of that · 0 rips it again under other words\n", rv.name)
		return
	case r == 'p' && !a.s.songs.has(rv.name):
		fmt.Fprintf(a.log, "%s has no song yet: c compresses the rip into one\n", rv.name)
		return
	case r == 'p':
		a.playSongOf(rv.name)
		return
	case r == 'x':
		a.promptExport()
		return
	case a.undoes(ev):
		return
	}
	if rp == nil {
		if strings.ContainsRune("hl[]jkgG=+-rsnba123456cfFty<>,.{}ioumSJKTwv()edN!WzZ", r) || ev.Key != terminal.KeyRune {
			fmt.Fprintf(a.log, "%s was ripped in an earlier session: %s, and then the keys work\n", rv.name, a.ripWayBack())
		}
		return
	}
	a.lay(rp)
	m, at := rp.rip.Meter, rv.at
	switch {
	case r == 'y':
		a.passOffer(rp)
		return
	case a.noteKey(rp, r):
		return
	case ev.Key == terminal.KeyEnter:
		a.ripEnter(rp)
		return
	case rv.move(ev, r, m):
		if rv.clamp(m); rv.at != at {
			a.seek(rp)
		}
	case r >= '1' && r <= '6':
		a.correct(rp, r)
	case r == 'c':
		a.compressRip(rp)
	case r == 'f' || r == 'F':
		a.fitRip(rp, map[rune]string{'f': "fit", 'F': "refine"}[r])
	}
	rv.clamp(m)
}

// askLong asks before a key starts what takes a while, what it does said first and
// then how long, as the recording's own length tells it
func (a *tuiApp) askLong(rp *ripped, does, keeps string, run func()) {
	a.ask(does+a.takesWords(rp)+" · enter starts it · esc "+keeps, run, nil)
}

// takesWords is what a search over a rip takes: by its length, as machines differ
func (a *tuiApp) takesWords(rp *ripped) string {
	if rp.x == nil {
		return ""
	}
	return ", a while for " + clock(rp.seconds()) + " of sound"
}

// compressRip is c: the song made of what was ripped, always asked for first, and
// where a hand edited what the last one wrote, or a pattern of the rip, which the
// song would lack, saying so
func (a *tuiApp) compressRip(rp *ripped) {
	name := a.rv.name
	run := func() { a.exec("compress " + name) }
	song := slices.DeleteFunc(a.s.ripEntries(name), func(n string) bool { return !writes("compress", name, n) })
	if edited := a.byHand(song); len(edited) > 0 {
		a.overLost(edited, "it was made", "makes the song anew over the edits", run, nil)
		return
	}
	for _, n := range song { // named as the song's are, and of no song, or a copy, which no verb wrote
		made := len(a.made.wrote[n]) > 0
		d, ok := a.s.pats.get(n)
		switch known := len(a.made.wrote[name]) > 0; {
		case ok && (!slices.Contains(d.Groups, name) || known && !made):
			a.ask(n+" is a pattern of your own, and the song's take its place · enter makes the song · esc keeps it", run, nil)
			return
		case a.s.sounds.has(n) && !made && (known || !a.s.songs.has(name)):
			a.ask(n+" is a sound of your own, and the song's drum takes its place · enter makes the song · esc keeps it", run, nil)
			return
		}
	}
	if edited := a.editedPats(name); len(edited) > 0 {
		a.overLost(edited, "the rip", "makes the song without the edits", run, nil)
		return
	}
	a.askLong(rp, "make a song of "+name, "leaves it", run)
}

// fitRip is f and F: the voices fitted to the recording, and the song refined, which
// has to be this rip's; asked for first where a hand edited what they write
func (a *tuiApp) fitRip(rp *ripped, verb string) {
	name := a.rv.name
	switch {
	case rp.x == nil:
		fmt.Fprintf(a.log, "%s is a score: its voices are its own, with no recording to %s them to\n", name, verb)
		return
	case verb == "refine" && a.s.songs.has(name) && !rp.compress:
		fmt.Fprintf(a.log, "song %s is an earlier rip's: c compresses this one in its place, and then F refines it\n", name)
		return
	}
	run := func() { a.exec(verb + " " + name) }
	own := a.ownVoices(name)
	for _, l := range ripLines(rp.rip) {
		if n := name + "_" + l.word + "_voice"; slices.Contains(own, n) {
			a.ask(n+" is a voice of your own, and the fit's takes its place · enter "+verb+"s · esc keeps it", run, nil)
			return
		}
	}
	made := slices.DeleteFunc(a.s.ripEntries(name), func(n string) bool { return !writes(verb, name, n) })
	if edited := a.byHand(made); len(edited) > 0 {
		a.overLost(edited, "it was made", map[string]string{"fit": "fits the voices over the edits", "refine": "refines the song over the edits"}[verb], run, nil)
		return
	}
	a.askLong(rp, map[string]string{"fit": "fit " + name + "'s voices to the recording", "refine": "refine the song " + name}[verb], "leaves them", run)
}

// move takes the keys that move about a rip's stack: t, the cursor in time,
// which a live rip's then no longer follows the sound with until G, the rows,
// an opened row's lanes, and the zoom; false for any other key
func (rv *ripView) move(ev terminal.Event, r rune, m audio.Meter) bool {
	cs, bar := rv.cellSteps(m), float64(m.Steps())
	ri := rv.rowAt()
	to := func(s float64) { // the start of the cell there, a pickup's from its first step
		s = min(max(s, float64(rv.lo)), float64(rv.hi)-min(cs, 1))
		rv.at, rv.follow, rv.wheeled = max(float64(cellOf(s, cs))*cs, float64(rv.lo)), false, false
	}
	switch {
	case r == 't':
		rv.here = !rv.here
	case ev.Key == terminal.KeyLeft || r == 'h':
		to(rv.at - cs)
	case ev.Key == terminal.KeyRight || r == 'l':
		to(rv.at + cs)
	case r == '[':
		to(float64(cellOf(rv.at-1e-3, bar)) * bar)
	case r == ']':
		to(float64(cellOf(rv.at, bar)+1) * bar)
	case ev.Key == terminal.KeyPageUp:
		to(rv.at - float64(max(rv.pageW-1, 1))*cs)
	case ev.Key == terminal.KeyPageDown:
		to(rv.at + float64(max(rv.pageW-1, 1))*cs)
	case r == 'g' || ev.Key == terminal.KeyHome:
		to(float64(rv.lo))
	case r == 'G' || ev.Key == terminal.KeyEnd:
		to(float64(rv.hi))
		rv.follow = true
	case (ev.Key == terminal.KeyUp || r == 'k') && rv.open:
		rv.lane--
	case (ev.Key == terminal.KeyDown || r == 'j') && rv.open:
		rv.lane++
	case ev.Key == terminal.KeyUp || r == 'k':
		rv.row = rv.rows[max(ri-1, 0)].name
	case ev.Key == terminal.KeyDown || r == 'j':
		rv.row = rv.rows[min(ri+1, len(rv.rows)-1)].name
	case r == '=' || r == '+':
		rv.zoomTo(rv.zoom-1, rv.at, m)
	case r == '-':
		rv.zoomTo(rv.zoom+1, rv.at, m)
	case r == 'w' && rv.zoom == rv.whole(m):
		rv.zoomTo(rv.was, rv.at, m)
	case r == 'w':
		rv.was = rv.zoom
		rv.zoomTo(rv.whole(m), rv.at, m)
	default:
		return false
	}
	return true
}

// clamp keeps the cursor on the rip's steps, and on a lane of the opened row
func (rv *ripView) clamp(m audio.Meter) {
	rv.at = min(max(rv.at, float64(rv.lo)), float64(rv.hi)-min(rv.cellSteps(m), 1))
	rv.lane = min(max(rv.lane, 0), max(len(rv.curLanes())-1, 0))
}

// ripEnter is Enter on a row of the stack: its lanes drawn under it and the
// keys in them, and where it draws none, the cursor's bar's pattern in hand in
// Synth for the patterns, the song in Synth's list for the song
func (a *tuiApp) ripEnter(rp *ripped) {
	rv := &a.rv
	row := &rv.rows[rv.rowAt()]
	switch {
	case rv.open && row.name == rowMarks:
		if m := a.markHere(rp); m != nil {
			a.askFault(rp, m.id, "")
		}
	case rv.open:
	case len(row.lanes) > 0:
		rv.open, rv.lane = true, 0
	case row.name == rowBeside && rv.against == "":
		a.compareNext(rp, rv.others)
	case row.name == rowPatterns:
		for _, n := range ripPatternsAt(rp, rv.name, rv.barAt(rp.rip)) {
			if a.s.pats.has(n) {
				a.files.open = false
				a.openEditor(n, focusGrid)
				return
			}
		}
		fmt.Fprintf(a.log, "no pattern of %s holds bar %d\n", rv.name, rv.barAt(rp.rip)+1)
	case row.name == rowSong:
		a.kind, a.files.open = kindPattern, false
		at := slices.IndexFunc(a.listRows(), func(r listRow) bool { return r.name == rv.name && r.song })
		if at < 0 {
			fmt.Fprintf(a.log, "%s has no song yet: c compresses the rip into one\n", rv.name)
			return
		}
		if a.ed != nil {
			a.closeEditor()
		}
		a.view, a.focus, a.fresh, a.listCursor[a.kind] = viewList, focusMain, "", at
	default:
		fmt.Fprintf(a.log, "%s draws no lanes: t says what it holds at the cursor\n", row.name)
	}
}

// ripWayBack is how an earlier session's rip comes back to hand: from its record,
// where one is kept that its documents and its file still answer, else ripped again
func (a *tuiApp) ripWayBack() string {
	if file := a.ripRecording(a.rv.name); file == "" || !fileThere(file) {
		return "^O picks what it was ripped from, and enter there rips it"
	}
	return "0 rips it again"
}

// ripRecording is the file an earlier session's rip was made of, as its song says or
// its record; "" where neither does
func (a *tuiApp) ripRecording(name string) string {
	file, known := a.recordOf["of "+name]
	if !known {
		if file = a.s.ripFrom(name); file == "" {
			if rec, _, err := a.s.ripRecordOf(name); err == nil {
				file = rec.File
			}
		}
		if a.recordOf == nil {
			a.recordOf = map[string]string{}
		}
		a.recordOf["of "+name] = file
	}
	return file
}

// making is whether the lines so far have changed a document since the last edit was closed
func (s *Session) making() bool {
	return s.pats.edit != nil || s.songs.edit != nil || s.sounds.edit != nil || s.voices.edit != nil
}

// lastEdit is the verbs of the edit undo would take back, the one in the making among
// them
func (s *Session) lastEdit() []string {
	switch h := &s.hist; {
	case h.open && s.making():
		return h.verbs
	case len(h.edits) > 0:
		return h.edits[len(h.edits)-1].verbs
	}
	return nil
}

// lastPass is whether undo would take back a pass over the rip of name
func (s *Session) lastPass(name string) bool {
	if last := slices.Compact(slices.Clone(s.lastEdit())); !slices.Equal(last, []string{"pass"}) {
		return false
	}
	if s.ripEdit != nil { // the edit in the making
		_, of := s.ripEdit.was[name]
		return of
	}
	return slices.ContainsFunc(s.hist.edits[len(s.hist.edits)-1].docs, func(u undoer) bool {
		e, rips := u.(*ripsEdit)
		if !rips {
			return false
		}
		_, of := e.was[name]
		return of
	})
}

// bringsBack is whether Enter on an earlier session's rip brings it back from its
// record: one is kept, and has not refused since
func (a *tuiApp) bringsBack(name string) bool {
	if at, refused := a.refused[name]; refused && diskOf(at.path) == at || !a.s.hasRipRecord(name) {
		return false
	}
	file, known := a.recordOf["record "+name]
	if !known {
		if rec, _, err := a.s.ripRecordOf(name); err == nil { // none reads, or none is of this document's
			file = rec.File
		}
		if a.recordOf == nil {
			a.recordOf = map[string]string{}
		}
		a.recordOf["record "+name] = file
	}
	return file != "" && fileThere(a.s.path(file))
}

// earlierRip is what Enter does on the row on a rip of an earlier session that no record
// brings back, and what works there
func (a *tuiApp) earlierRip(name string) string {
	there := "0 there rips it again"
	switch file := a.ripRecording(name); {
	case file == "":
		there = "its patterns alone are kept"
	case !fileThere(a.s.path(file)):
		there = "its recording is gone, and ^O picks another"
	}
	return "enter goes into " + name + ", ripped in an earlier session: " + there
}

// correct rips the recording again under the rip's words with one changed: half
// or double the tempo, a tempo, a meter or a lead rule asked for, the drums off
// or on, each on Enter. The earlier rip stands until the new one does.
func (a *tuiApp) correct(rp *ripped, key rune) {
	name := a.rv.name
	if rp.x == nil && key != '6' {
		fmt.Fprintf(a.log, "%s is a score: its tempo, meter and lead are its own; 6 takes its drums off or on, 0 rips it again under other words\n", name)
		return
	}
	o := rp.opts
	o.again = true
	bpm := rp.rip.BPM
	lineOf := func(o ripOpts) string {
		return "rip " + quotePath(rp.file) + " " + name + " " + strings.Join(o.words(), " ")
	}
	run := func(as string, o ripOpts) {
		again := func() { a.exec(lineOf(o)) }
		if edited := a.lost(name); len(edited) > 0 || rp.x == nil { // a score is read again at once
			a.overLost(edited, "the rip", "rips it "+as+" over them", again, nil)
			return
		}
		a.askLong(rp, "rip "+name+" again "+as, "keeps the rip", again)
	}
	// a word asked for is read as rip reads it; over hand edits, enter is asked again
	var ask func(takes, text string, read func(string) error)
	ask = func(takes, text string, read func(string) error) {
		label := "rip " + fitName(name, max(a.w/2-15, 8)) + " again at: " // half the row, the rest what is typed
		a.openPrompt(label, text, func(v string) {
			back := func() { ask(takes, v, read) }
			if err := read(v); err != nil {
				fmt.Fprintf(a.log, "error: %v; the rip stands\n", err)
				back()
				a.promptHint = "" // the refusal is said over the line, open again on what was typed
				return
			}
			line := lineOf(o)
			a.overEdits(name, "rips", func() { a.exec(line) }, back)
		})
		a.promptHint = takes
	}
	as := ""
	switch key {
	case '1':
		if bpm/2 < audio.MinBPM {
			fmt.Fprintf(a.log, "half of %d bpm is %d, under %d: the rip stands\n", bpm, bpm/2, audio.MinBPM)
			return
		}
		o.bpm = bpm / 2
		as = fmt.Sprintf("at %d bpm", o.bpm)
	case '2':
		if bpm*2 > audio.MaxBPM {
			fmt.Fprintf(a.log, "double %d bpm is %d, over %d: the rip stands\n", bpm, bpm*2, audio.MaxBPM)
			return
		}
		o.bpm = bpm * 2
		as = fmt.Sprintf("at %d bpm", o.bpm)
	case '3':
		ask(fmt.Sprintf("a tempo, %d to %d", audio.MinBPM, audio.MaxBPM), strconv.Itoa(bpm), func(v string) error {
			n, err := ripBPM(v)
			o.bpm = n
			return err
		})
		return
	case '4':
		ask("a meter, as 3/4 or 6/8", rp.rip.Meter.String(), func(v string) error {
			m, err := audio.ParseMeter(v)
			if err != nil {
				return err
			}
			o.meter = &m
			if o.bars > ripMostBars(&m) {
				o.bars = 0 // a pattern holds fewer bars of a longer bar
			}
			return nil
		})
		return
	case '5':
		ask("a lead: sung busy high low loud soft long short", cmp.Or(o.lead, &a.s.lead).String(), func(v string) error {
			rule, err := ripLead(v)
			o.lead = &rule
			return err
		})
		return
	case '6':
		o.nodrums = !o.nodrums
		as = map[bool]string{true: "with no drums", false: "with its drums"}[o.nodrums]
	}
	run(as, o)
}

// overEdits runs what would write name's patterns and voices again, at once where
// they stand as the rip wrote them, and asked for first where one was edited since
func (a *tuiApp) overEdits(name, does string, run, back func()) {
	a.overLost(a.lost(name), "the rip", does+" over the edits", run, back)
}

// ripAgain asks on the line for the rip shown again, its name and words there to
// change; after a restart, of the recording its song says it was ripped from
func (a *tuiApp) ripAgain() {
	name := a.rv.name
	if rp := a.s.rips[name]; rp != nil {
		o := rp.opts
		o.again = false
		a.promptRip(rp.file, strings.TrimSpace(name+" "+strings.Join(o.words(), " ")), name)
		return
	}
	file, words := a.ripRecording(name), ""
	if file == "" {
		fmt.Fprintf(a.log, "nothing says which recording %s was ripped from: ^O picks one, and enter there rips it\n", name)
		return
	}
	if rec, _, err := a.s.ripRecordOf(name); err == nil {
		words = strings.Join(slices.DeleteFunc(slices.Clone(rec.Words), func(w string) bool { return w == "again" }), " ")
	}
	a.promptRip(file, strings.TrimSpace(name+" "+words), name)
}

// ripFrom is the file the song of an earlier session's rip says it was ripped
// from, "" where no song says
func (s *Session) ripFrom(name string) string {
	if d, ok := s.songs.get(name); ok {
		if file, ok := strings.CutPrefix(d.Desc, ripDesc); ok {
			return file
		}
	}
	return ""
}

// promptExport asks where x writes the song, or the notes of a rip with none of
// its own, and asks again before it writes over a file
func (a *tuiApp) promptExport() {
	name := a.rv.name
	rp := a.s.rips[name]
	song := a.s.songs.has(name) && (rp == nil || rp.compress)
	dir := "."
	switch {
	case rp != nil:
		dir = filepath.Dir(rp.file)
	case song:
		d, _ := a.s.songs.get(name)
		if f, ok := strings.CutPrefix(d.Desc, ripDesc); ok {
			dir = filepath.Dir(f)
		}
	}
	verb, what, takes := "song "+name, "song", ".wav is its sound, .mid its notes"
	if !song {
		if rp == nil {
			fmt.Fprintf(a.log, "%s has no song, and was ripped in an earlier session: %s\n", name, a.ripWayBack())
			return
		}
		verb, what, takes = "notes "+name, "notes", "a .mid; c first makes a song, which exports as sound too"
	}
	label := "export " + name + "'s " + what + " to: "
	var ask func(string)
	ask = func(offer string) {
		a.openPrompt(label, offer, func(typed string) {
			file, why := homePath(typed), ""
			switch ext, of := strings.ToLower(filepath.Ext(file)), a.rippedFrom(file); {
			case of != "": // the one file no export may write over
				why = fmt.Sprintf("%s is what %s was ripped from: name the export otherwise", filepath.Base(file), of)
			case what == "notes" && !isMIDI(file):
				why = fmt.Sprintf("the notes export as a .mid; as a .wav on recorded notes, :notes %s <file.wav> sampled <dir>", name)
			case what == "song" && !isMIDI(file) && ext != ".wav":
				why = "the song exports as a .mid or a .wav, not as " + filepath.Base(file)
			default:
				a.overFile(file, func() { a.exec(verb + " " + quotePath(file)) }, func() { ask(typed) })
				return
			}
			fmt.Fprintf(a.log, "error: %s\n", why)
			ask(typed)
			a.promptHint = "" // the refusal is said over the line
		})
		a.promptHint = takes
	}
	offer := filepath.Join(dir, name+".mid")
	if a.rippedFrom(offer) != "" { // a score's own
		offer = filepath.Join(dir, name+"_"+what+".mid")
	}
	ask(offer)
}

// rippedFrom is the rip whose recording or score a file is, of this session or of an
// earlier one; "" for none
func (a *tuiApp) rippedFrom(file string) string {
	if of := a.s.rippedFrom(file); of != "" {
		return of
	}
	names, _ := a.ripSel()
	for _, n := range names { // an earlier session's, whose record names it
		if a.s.opened[n] == nil && a.sameFile(file, a.ripRecording(n)) {
			return n
		}
	}
	return ""
}

// rippedFrom is the rip of this session, or the song of the documents, a file was
// ripped as, "" for neither
func (s *Session) rippedFrom(file string) string {
	at, err := os.Stat(s.path(file))
	if err != nil {
		return ""
	}
	same := func(f string) bool {
		fi, err := os.Stat(f)
		return f != "" && err == nil && os.SameFile(at, fi)
	}
	for _, n := range slices.Sorted(maps.Keys(s.rips)) {
		if same(s.path(s.rips[n].file)) {
			return n
		}
	}
	for _, n := range s.songs.order {
		if same(s.ripFrom(n)) {
			return n
		}
	}
	return ""
}

// overFile writes a file at once where none is there, and where one is asks first,
// Esc going back to the line its name was typed on
func (a *tuiApp) overFile(file string, write, back func()) {
	if _, err := os.Stat(a.s.path(file)); err != nil {
		write()
		return
	}
	a.ask(filepath.Base(file)+" is there · enter writes over it · esc keeps it", write, back)
}

// renderRip lays Rip out in the body: the row of rips, and under it the rip the
// row's cursor is on, a line of what it heard, what Space plays and the zoom,
// then the counts, the bar ruler, a lane a line and a drum and the cursor's line
func (a *tuiApp) renderRip(frame tui.Region) {
	names, at := a.ripSel()
	a.renderRipRow(frame.Sub(0, 0, frame.W, 1), names, at)
	frame = frame.Sub(0, 1, frame.W, frame.H-1)
	rv := &a.rv
	rp := a.shown()
	switch {
	case at == len(names):
		a.renderRipNew(frame)
		return
	case rv.name == a.busyRip && a.busyRip != "":
		a.renderRipBusy(frame)
		return
	case rp == nil && a.cutShown() >= 0:
		a.renderCut(frame, a.cutShown())
		return
	case rp == nil:
		a.renderRipGone(frame)
		return
	}
	if !rp.recalled {
		a.s.recall(rv.name, rp)
	}
	a.lay(rp)
	a.followSound(rp)
	if i := slices.IndexFunc(rv.rows, func(r ripRow) bool { return r.name == rowSound }); i >= 0 {
		if rv.rows[i].lanes = a.waveLanes(rp); rv.spectrum {
			rv.rows[i].lanes = a.bandLanes(rp, frame.H-3-rulers(rp, frame.H-1)-len(rv.rows))
			if rv.midway {
				rv.lane, rv.midway = len(rv.rows[i].lanes)/2, false
			}
		}
		rv.lane = min(rv.lane, max(len(rv.curLanes())-1, 0))
	}
	if rv.fit {
		rv.fit, rv.pageW = false, frame.W-2-ripLabW // as drawStack lays it
		rv.zoomTo(rv.whole(rp.rip.Meter), rv.at, rp.rip.Meter)
	}
	hint := rv.zoomWord(rp)
	if rv.here && !rp.plain {
		hint = "here · " + hint
	}
	hint = a.hearHint(rp) + " · " + hint
	a.drawStack(frame, rp, func(room int) string { return a.ripTitle(rp, room) }, hint)
}

// drawStack draws a rip under the row of rips: its title, the hint at its right
// end, the ruler, the stack's rows with an opened row's lanes, and the cursor's
// line. A live rip's is drawn here too, so it reads nothing of the session.
func (a *tuiApp) drawStack(frame tui.Region, rp *ripped, title func(room int) string, hint string) {
	rv := &a.rv
	th := &a.theme
	titleFg, attr := th.Fg, terminal.AttrNone
	if a.ripOpen { // the keys are in the rip
		titleFg, attr = th.HeaderFg, terminal.AttrBold
	}
	room := frame.W - columns(hint) - 4
	frame.Text(1, 0, fitEnd(title(max(room, 8)), max(room, 1)), titleFg, th.Bg, attr)
	frame.Text(max(frame.W-columns(hint)-1, 1), 0, hint, th.HintFg, th.Bg, terminal.AttrNone)
	c := frame.Sub(1, 1, frame.W-2, frame.H-1)
	if c.W < ripLabW+8 || c.H < 4 {
		return
	}
	m := rp.rip.Meter
	on := a.busy == "" && a.playing(rp)
	w := c.W - ripLabW
	rv.pageW = w
	cs := rv.cellSteps(m)
	// the bars, or for a recording with no rip the seconds, and where there is room both
	head := rulers(rp, c.H)
	rows := c.H - 1 - head
	// the cursor's cell kept on screen, the screen kept on the rip
	cc := cellOf(rv.at, cs)
	first, last := cellOf(float64(rv.lo), cs), cellOf(float64(rv.hi)-min(cs, 1), cs)
	rv.keepInView(cc, w, first, last)
	// the stack as lines: a row, and under the cursor's while it is opened its
	// lanes; the cursor's line kept on screen, an opened row's name over it
	ri := rv.rowAt()
	lanes := rv.curLanes()
	tall := 1 // a wave has the rows the stack leaves
	if len(lanes) > 0 && lanes[0].wave != nil {
		tall = min(max((rows-len(rv.rows))/len(lanes), 1), 6)
	}
	var lines []ripDrawnLine
	hdr := 0
	for i := range rv.rows {
		if i == ri {
			hdr = len(lines)
		}
		lines = append(lines, ripDrawnLine{row: i, lane: -1})
		for l := range lanes {
			for part := range tall {
				if i == ri {
					lines = append(lines, ripDrawnLine{i, l, part})
				}
			}
		}
	}
	cur := hdr
	if rv.open {
		cur += 1 + rv.lane*tall
	}
	if cur < rv.top {
		rv.top = cur
	}
	if cur >= rv.top+rows {
		rv.top = cur - rows + 1
	}
	if hdr < rv.top && cur-hdr < rows {
		rv.top = hdr
	}
	// an opened row and its lanes whole where the rows hold them
	if n := len(lanes) * tall; rv.open && n < rows {
		rv.top = max(rv.top, hdr+n-rows+1)
	}
	rv.top = max(min(rv.top, len(lines)-rows), 0)
	along := min(w, last-rv.left+1)
	if rp.barred() {
		c.Text(2, 0, "bar", th.HintFg, th.Bg, terminal.AttrNone)
		a.drawRipRuler(c.Sub(ripLabW, 0, along, 1), rp, cs, cc)
	}
	if !rp.barred() || head == 2 {
		c.Text(2, head-1, "second", th.HintFg, th.Bg, terminal.AttrNone)
		a.drawSeconds(c.Sub(ripLabW, head-1, along, 1), rp, cs, cc)
	}
	x := axisOf(rp.rip)
	rv.drawn = ripDrawn{x: c.X + ripLabW, y: c.Y + head, w: along, ruler: c.Y, lines: lines[rv.top:min(rv.top+rows, len(lines))]}
	c = c.Sub(0, head-1, c.W, c.H-head+1) // whose first line is the last ruler's
	for y := 0; y < rows && rv.top+y < len(lines); y++ {
		ln := lines[rv.top+y]
		row := &rv.rows[ln.row]
		switch {
		case y == 0 && rv.top > 0:
			c.Cell(1, 1+y, '↑', th.HintFg, th.Bg, terminal.AttrNone)
		case y == rows-1 && rv.top+y < len(lines)-1:
			c.Cell(1, 1+y, '↓', th.HintFg, th.Bg, terminal.AttrNone)
		}
		fg, attr := th.HintFg, terminal.AttrNone
		if ln.lane >= 0 {
			lane := &row.lanes[ln.lane]
			if ln.lane == rv.lane {
				fg, attr = th.HeaderFg, terminal.AttrBold
			}
			if lane.heat != nil {
				if b := a.s.heard.band; b[1] > 0 && lane.band[0] >= b[0]-1 && lane.band[1] <= b[1]+1 {
					c.Cell(3, 1+y, '●', th.Selected, th.Bg, terminal.AttrBold)
				}
				c.Text(4, 1+y, fitEnd(lane.name, ripLabW-5), fg, th.Bg, attr)
				a.drawBand(c.Sub(ripLabW, 1+y, along, 1), lane, x, cs, cc, ln.lane == rv.lane)
				continue
			}
			if lane.level {
				if ln.part == 0 || y == 0 {
					c.Text(4, 1+y, fitEnd(lane.name, ripLabW-5), fg, th.Bg, attr)
					part := c.Sub(ripLabW, 1+y, w, min(tall-ln.part, rows-y))
					a.drawWave(part, lane, x, cs, cc, ln.lane == rv.lane)
				}
				continue
			}
			sounds := on && !lane.tally && slices.ContainsFunc(lane.marks, func(m ripMark) bool { return m.sounds(rv.at) })
			silent := false
			if notesRow(row.name) {
				ch := rp.mix[lane.name]
				if silent = rp.gain(lane.name) == 0; silent {
					fg, sounds = th.Unselected, false
				}
				switch {
				case ch.Mute:
					c.Cell(3, 1+y, '×', th.Warning, th.Bg, terminal.AttrBold)
				case ch.Solo:
					c.Cell(3, 1+y, '●', th.Selected, th.Bg, terminal.AttrBold)
				}
			}
			if sounds {
				fg = th.Selected
			}
			c.Text(4, 1+y, fitEnd(lane.name, ripLabW-5), fg, th.Bg, attr)
			a.drawRipLane(c.Sub(ripLabW, 1+y, w, 1), lane, cs, cc, ln.lane == rv.lane, sounds, silent)
			continue
		}
		fg = th.Fg
		if ln.row == ri {
			fg, attr = th.HeaderFg, terminal.AttrBold
			c.Cell(0, 1+y, '›', th.Selected, th.Bg, terminal.AttrBold)
		}
		c.Text(2, 1+y, fitEnd(row.name, ripLabW-3), fg, th.Bg, attr)
		text, tfg := a.ripRowText(rp, row, cs)
		room := w
		mark, mfg := doubtMark(row.doubts, rv.barAt(rp.rip)), th.Warning
		if mark == "" {
			mark, mfg = passedMark(row.passed), th.Selected
		}
		if mark != "" && w > columns(mark)+8 {
			room -= columns(mark) + 1
			c.Text(c.W-columns(mark), 1+y, mark, mfg, th.Bg, terminal.AttrBold)
		}
		c.Text(ripLabW, 1+y, fitParts(text, room), tfg, th.Bg, terminal.AttrNone)
	}
	a.drawRipCursor(c.Sub(0, 1+min(rows, len(lines)), c.W, 1), rp, ripLabW, cc-rv.left)
}

// rulers are how many a rip is drawn under with rows of the screen: its bars and its
// seconds, or one of them
func rulers(rp *ripped, rows int) int {
	if rp.barred() && rows >= 14 {
		return 2
	}
	return 1
}

// ripRowText is a row's line: what it holds of the whole rip, or at the cursor
func (a *tuiApp) ripRowText(rp *ripped, row *ripRow, cs float64) (string, color.RGB) {
	th := &a.theme
	switch {
	case row.still != "":
		return row.still, th.HintFg
	case row.name == rowSong:
		return a.ripSongRow(rp)
	case row.name == rowPatterns && !a.rv.here:
		return a.ripPatternsRow(rp, row)
	case !a.rv.here:
		return row.whole, th.Fg
	}
	if s := a.ripHere(rp, row, cs); s != "" {
		return s, th.Fg
	}
	return "—", th.Unselected
}

// ripPatternsRow is the patterns' row: those the rip wrote, and how many of them the
// document holds no more
func (a *tuiApp) ripPatternsRow(rp *ripped, row *ripRow) (string, color.RGB) {
	gone := 0
	for n := range rp.wrote {
		if !a.s.pats.has(n) {
			gone++
		}
	}
	switch {
	case gone == 0:
		return row.whole, a.theme.Fg
	case gone == len(rp.wrote):
		return "none in the document: 0 rips them again", a.theme.Warning
	}
	return fmt.Sprintf("%d of them gone from the document · %s", gone, row.whole), a.theme.Warning
}

// heardNothing is whether a rip holds no note and no hit, as of a silent recording
func heardNothing(rp *ripped) bool { return len(rp.rip.Notes) == 0 && len(rp.rip.Hits()) == 0 }

// ripSongRow is the song's row: how the song of the rip stands, and at the
// cursor the patterns the bar there plays
func (a *tuiApp) ripSongRow(rp *ripped) (string, color.RGB) {
	th := &a.theme
	d, ok := a.s.songs.get(a.rv.name)
	switch {
	case !ok && heardNothing(rp):
		return "none, as nothing was heard", th.HintFg
	case !ok:
		return "none yet: c compresses the rip into one", th.HintFg
	case !rp.compress:
		return "an earlier rip's: c compresses this one in its place", th.Warning
	case len(d.Bars) == 0:
		return "no bar", th.HintFg
	}
	pats := map[string]bool{}
	for i := range d.Bars {
		for _, p := range d.Patterns(i) {
			if p != "" {
				pats[p] = true
			}
		}
	}
	if !a.rv.here {
		return fmt.Sprintf("%s in %s · %s", plural(len(d.Bars), "bar"), plural(len(pats), "pattern"), a.voicesSay(rp)), th.Fg
	}
	if a.rv.past(rp.rip) {
		return "past its last bar", th.HintFg
	}
	bar := min(a.rv.barAt(rp.rip), len(d.Bars)-1)
	var names []string
	for _, p := range d.Patterns(bar) {
		if p != "" {
			names = append(names, p)
		}
	}
	if len(names) == 0 {
		return fmt.Sprintf("bar %d of %d · silent", bar+1, len(d.Bars)), th.Fg
	}
	return fmt.Sprintf("bar %d of %d · %s", bar+1, len(d.Bars), strings.Join(names, ", ")), th.Fg
}

// voicesSay says what plays a rip's song, and the key that goes on from there: a song
// made before a fit that gave its lines voices plays on those it was made with
func (a *tuiApp) voicesSay(rp *ripped) string {
	switch {
	case rp.x == nil:
		return "voices the score's own"
	case rp.voices == "" || a.s.voicesSum(a.rv.name) == "": // a refinement may keep none of its
		return "voices as heard (f fits them to the recording)"
	case rp.compress && !a.songOnVoices(a.rv.name):
		return "voices " + rp.voices + ": c puts them in the song"
	case rp.voices == "fitted":
		return "voices fitted (F refines the song)"
	}
	return "voices " + rp.voices
}

// songOnVoices is whether a pattern of the song under name plays on a voice of its rip's
func (a *tuiApp) songOnVoices(name string) bool {
	own := ripVoices(name)
	return slices.ContainsFunc(a.songPatterns(name), func(p string) bool {
		d, _ := a.s.pats.get(p)
		return slices.ContainsFunc(d.Track, func(t audio.TrackDef) bool { return slices.Contains(own, t.Instr) })
	})
}

// ripHere is what a row holds at the cursor's cell: where the cursor is in a
// row of no stage, and what a stage did there, the hits the bars laid left to
// their lanes; "" where it holds nothing there
func (a *tuiApp) ripHere(rp *ripped, row *ripRow, cs float64) string {
	rv := &a.rv
	r := rp.rip
	cell, bar := cellOf(rv.at, cs), rv.barAt(r)
	var parts []string
	if rv.past(r) && slices.Contains([]string{rowGrid, rowBars, rowPatterns}, row.name) {
		return "past the last bar"
	}
	switch row.name {
	case rowSound:
		if len(row.lanes) == 0 || rv.spectrum {
			return ""
		}
		return levelAt(&row.lanes[0], axisOf(r), cs, cell)
	case rowGrid: // in the beats the bar is felt in, as the cursor's line counts them
		x := axisOf(r)
		_, felt := r.Meter.Felt()
		k := felt / r.Meter.Beat()
		n := max((len(x.beats)-1+k-1)/k, 1)
		beat := min(max(cellOf(rv.at, float64(felt)), 0), n-1)
		long := x.beats[min((beat+1)*k, len(x.beats)-1)] - x.beats[beat*k]
		parts = append(parts, fmt.Sprintf("beat %d of %d, %.2fs long", beat+1, n, long))
		if c := ripChordAt(r, bar); c != "" {
			parts = append(parts, "chord "+c)
		}
	case rowYou:
		for _, p := range rp.passes {
			if p.from <= bar && bar < p.to {
				parts = append(parts, p.says)
			}
		}
	case rowMarks:
		for _, l := range row.lanes {
			if s := l.marksAt(rv.at, cs); s != "" {
				parts = append(parts, s)
			}
		}
		return strings.Join(parts, " | ")
	case rowLines, rowGiven:
		for _, l := range row.lanes {
			if m := noteIn(&l, rv.at, cs); m != nil {
				parts = append(parts, strings.TrimSpace(l.name+" "+m.note))
			}
		}
	case rowBars:
		parts = append(parts, fmt.Sprintf("bar %d of %d", bar+1, len(r.Bars)))
		notes, hits := 0, 0
		for _, l := range row.lanes {
			for _, m := range l.marks {
				switch {
				case min(max(floorDiv(m.from, r.Meter.Steps()), 0), max(len(r.Bars)-1, 0)) != bar:
				case l.drum:
					hits++
				default:
					notes++
				}
			}
		}
		parts = append(parts, plural(notes, "note"), plural(hits, "hit"))
	case rowPatterns:
		parts = slices.DeleteFunc(ripPatternsAt(rp, rv.name, bar), func(n string) bool { return !a.s.pats.has(n) })
	}
	for _, l := range row.did {
		var names []string
		for _, m := range l.marks {
			if m.cell(cs) == cell && l.name != ripLaid {
				names = append(names, m.note)
			}
		}
		if len(names) > 0 {
			parts = append(parts, l.name+" "+listOf(names, 3))
		}
	}
	return strings.Join(parts, " · ")
}

// ripTitle is the line over a rip: the file, the tempo and meter, the key and
// the bars from the downbeat. What the room has no place for goes whole from
// the end, and a file's name is cut only where the tempo would not fit after it.
func (a *tuiApp) ripTitle(rp *ripped, room int) string {
	switch {
	case rp.plain:
		return fitParts(plainTitle(rp), room)
	case a.cutShown() >= 0:
		return a.cutTitle(a.cutShown(), room)
	case rp.given != nil:
		return fitParts(recordingWord(a.rv.name)+" · notes given of "+filepath.Base(rp.file)+" · "+clock(rp.seconds()), room)
	}
	r := rp.rip
	bars := fmt.Sprintf("%d bars", len(r.Bars))
	if len(r.Bars) == 1 {
		bars = "1 bar"
	}
	switch {
	case rp.x == nil:
	case r.Downbeat < 0:
		bars += fmt.Sprintf(", a pickup %.2fs before", -r.Downbeat)
	default:
		bars += fmt.Sprintf(" from %.2fs", r.Downbeat)
	}
	tempo := fmt.Sprintf(" · %d bpm %s", r.BPM, r.Meter)
	file := fitName(filepath.Base(rp.file), max(room-columns(tempo), 8))
	return fitParts(fmt.Sprintf("%s%s · %s %s · %s", file, tempo, pitchNames[((r.Root%12)+12)%12], scaleName(r.Scale), bars), room)
}

// noteIn is the note a lane draws in the cursor's cell: the one sounding at its first
// step, else the first that starts in it; nil for none
func noteIn(l *ripLane, at, cs float64) *ripMark {
	var in *ripMark
	for i := range l.marks {
		m := &l.marks[i]
		switch from, to := m.ends(cs); {
		case from <= at+1e-6 && at < to:
			in = m
		case in == nil && cellOf(from, cs) == cellOf(at, cs):
			return m
		}
	}
	return in
}

// cell is the cell a mark begins in where one holds cs steps
func (m *ripMark) cell(cs float64) int {
	from, _ := m.ends(cs)
	return cellOf(from, cs)
}

// ripSongLine says how the song of the rip stands and what its voices are
func (a *tuiApp) ripSongLine(rp *ripped) (string, color.RGB) {
	th := &a.theme
	name := a.rv.name
	voices := a.voicesSay(rp)
	d, ok := a.s.songs.get(name)
	switch {
	case !ok:
		return "no song yet: c compresses the rip into one · " + voices, th.HintFg
	case !rp.compress:
		return fmt.Sprintf("song %s is an earlier rip's: c compresses this one in its place · %s", name, voices), th.Warning
	}
	pats := map[string]bool{}
	for i := range d.Bars {
		for _, p := range d.Patterns(i) {
			if p != "" {
				pats[p] = true
			}
		}
	}
	return fmt.Sprintf("song %s: %d bar(s) in %d pattern(s) · %s", name, len(d.Bars), len(pats), voices), th.Fg
}

// drawRipRuler numbers the bars over the lanes where a number fits, a line at a bar's
// start where none does, a dot a beat and under a step a cell a step, the cursor's cell
// lit, and what alongside says between
func (a *tuiApp) drawRipRuler(r tui.Region, rp *ripped, cs float64, cc int) {
	th := &a.theme
	m, x := rp.rip.Meter, axisOf(rp.rip)
	steps := float64(m.Steps())
	_, sub := m.Felt()
	if cs < 1 {
		sub = 1
	}
	begins := func(i int, each float64) bool { // whether a cell holds the start of one of each steps
		s := float64(a.rv.left+i) * cs
		return math.Floor((s+cs)/each-1e-6)*each >= s-1e-6
	}
	cells := make([]rune, r.W)
	bold := make([]bool, r.W)
	for i := range cells {
		s := float64(a.rv.left+i) * cs
		along := a.alongside(rp, x.at(s+cs/2), ' ')
		switch {
		case begins(i, steps):
			cells[i] = '│'
		case along == '═' || !begins(i, float64(sub)):
			cells[i] = along
		default:
			cells[i] = '·'
		}
	}
	free := 0 // the first cell a number may start at
	for i := range cells {
		s := float64(a.rv.left+i) * cs
		if s+cs <= 1e-6 || !begins(i, steps) || i < free {
			continue
		}
		label := []rune(strconv.Itoa(int(math.Floor((s+cs)/steps-1e-6)) + 1))
		if cs > steps {
			label = []rune(strconv.Itoa(max(int(math.Ceil(s/steps-1e-6)), 0) + 1))
		}
		if i+len(label) > len(cells) {
			break
		}
		copy(cells[i:], label)
		for k := range label {
			bold[i+k] = true
		}
		free = i + len(label) + 1
	}
	for i, ch := range cells {
		bg := th.Bg
		if a.rv.left+i == cc {
			bg = th.CursorBg
		}
		fg, attr := th.Unselected, terminal.AttrNone
		if bold[i] {
			fg, attr = th.HeaderFg, terminal.AttrBold
		}
		r.Cell(i, 0, ch, fg, bg, attr)
	}
}

// drawRipLane draws a lane on the cells shown: a note as its name from its cell held
// by a line to its end, cut where the next note's cell begins, a sharp's to one cell
// small as the grid writes it; zoomed out, only the first name of a cell shows. A hit
// is a block as high as its velocity, the loudest of a cell. What sounds is lit, and
// a channel not heard dimmed.
func (a *tuiApp) drawRipLane(r tui.Region, lane *ripLane, cs float64, cc int, cur, sounds, silent bool) {
	th := &a.theme
	left, w := a.rv.left, r.W
	runes := make([]rune, w)
	fgs := make([]color.RGB, w)
	for i := range runes {
		runes[i] = ' '
	}
	chosen := make([]bool, w)
	dim := make([]bool, w)
	put := func(c int, ch rune, fg color.RGB) {
		if i := c - left; i >= 0 && i < w {
			runes[i], fgs[i] = ch, fg
		}
	}
	switch {
	case lane.tally:
		n := make([]int, w)
		for _, m := range lane.marks {
			if i := m.cell(cs) - left; i >= 0 && i < w {
				n[i]++
			}
		}
		for i, c := range n {
			if c > 0 {
				put(left+i, eighths[min(2*c, 8)], th.HintFg)
			}
		}
	case lane.drum:
		peak := make([]float64, w)
		hit := make([]bool, w)
		unlike := make([]bool, w)
		for k := range lane.marks {
			m := &lane.marks[k]
			if i := m.cell(cs) - left; i >= 0 && i < w {
				peak[i], hit[i] = max(peak[i], m.vel), true
				chosen[i] = chosen[i] || a.rv.chose(lane, m)
				unlike[i] = unlike[i] || m.unlike != ""
			}
		}
		for i := range hit {
			if fg := th.HintFg; hit[i] {
				if unlike[i] {
					fg = th.Warning
				}
				if sounds && left+i == cc {
					fg = th.Selected
				}
				put(left+i, velGlyph(peak[i]), fg)
			}
		}
	default:
		last := math.MinInt
		for k := range lane.marks {
			m := &lane.marks[k]
			c0 := m.cell(cs)
			_, to := m.ends(cs)
			if c0 == last {
				continue
			}
			if c0 >= left+w {
				break
			}
			last = c0
			next := math.MaxInt
			for _, n := range lane.marks[k+1:] {
				if c := n.cell(cs); c > c0 {
					next = c
					break
				}
			}
			end := min(max(cellOf(to-min(cs, 1)/2, cs), c0), next-1)
			if end < left {
				continue
			}
			room := next - c0
			if cs <= 1 {
				room = min(room, end-c0+1)
			}
			name := []rune(cutNote(m.note, max(room, 1)))
			n := len(name)
			fg, held, line := th.Fg, th.Unselected, '─'
			if m.unlike != "" {
				fg, held = th.Warning, th.Warning
			}
			if m.extra {
				line = '═'
			}
			if sounds && m.sounds(a.rv.at) {
				fg, held = th.Selected, th.Selected
			}
			for i := range n {
				put(c0+i, name[i], fg)
			}
			for c := c0 + n; c <= end; c++ {
				put(c, line, held)
			}
			if a.rv.chose(lane, m) {
				for c := max(c0, left); c <= min(end, left+w-1); c++ {
					chosen[c-left] = true
				}
			}
		}
	}
	for k := range lane.there { // dotted to its end where it holds nothing itself, a hit a ring
		m := &lane.there[k]
		_, to := m.ends(cs)
		c0 := m.cell(cs)
		end := max(cellOf(to-min(cs, 1)/2, cs), c0)
		name := []rune("○")
		if !lane.drum {
			name = []rune(cutNote(m.note, end-c0+1))
		}
		for c := max(c0, left); c <= end && c < left+w; c++ {
			ch, on := '·', runes[c-left]
			if c-c0 < len(name) {
				ch = name[c-c0]
			} else if lane.drum {
				break
			}
			if on != ' ' && (ch == '·' || on != '─' && on != '═') { // a start is seen over what is held
				break
			}
			put(c, ch, th.Error)
			dim[c-left] = true
		}
	}
	for i, ch := range runes {
		bg := th.Bg
		switch {
		case left+i == cc:
			bg = th.CursorBg
		case cur:
			bg = th.FocusBg
		}
		fg := fgs[i]
		if fg == (color.RGB{}) {
			fg = th.Unselected
		}
		attr := terminal.AttrNone
		if chosen[i] {
			attr = terminal.AttrReverse
		}
		if silent {
			fg = th.Unselected
		}
		if dim[i] {
			attr |= terminal.AttrDim
		}
		if fg == th.Selected { // which sounds, said without a color too
			attr |= terminal.AttrBold
		}
		r.Cell(i, 0, ch, fg, bg, attr)
	}
}

// drawRipCursor draws the cursor's line: a mark under its cell, then where it
// is, bar.beat.sixteenth, its second, and what its lane holds there
func (a *tuiApp) drawRipCursor(r tui.Region, rp *ripped, labW, col int) {
	th := &a.theme
	rv := &a.rv
	m := rp.rip.Meter
	t := axisOf(rp.rip).at(rv.at)
	bar := cellOf(rv.at, float64(m.Steps()))
	pos := transportPos(int64(bar), cellOf(rv.at, 1)-bar*m.Steps(), m) + " · "
	if a.busy == "" && a.onDeck(rp) { // the moment itself, finer than a step
		t = a.s.heardAt()
	}
	if !rp.barred() {
		pos = ""
	}
	text := pos + stamp(t)
	if rv.cellSteps(m) < 1 { // finer than the hundredth a stamp says
		text = pos + fmt.Sprintf("%.3fs", t)
	}
	if u := rv.under(axisOf(rp.rip), rv.cellSteps(m)); u != "" {
		text += " · " + u
	}
	x := labW + col
	r.Cell(x, 0, '▲', th.Selected, th.Bg, terminal.AttrBold)
	right, left := r.W-x-2, x-1
	fit := func(w int) string { // what the lane holds loses its last words before it goes whole
		for s := text; ; {
			i := strings.LastIndex(s, ", ")
			if columns(s) <= w || i < 0 {
				return fitParts(s, w)
			}
			s = s[:i]
		}
	}
	if n := columns(text); n <= right || n > left && right >= left {
		r.Text(x+2, 0, fit(right), th.HeaderFg, th.Bg, terminal.AttrNone)
		return
	}
	text = fit(left)
	r.Text(left-columns(text), 0, text, th.HeaderFg, th.Bg, terminal.AttrNone)
}

// under says what the cursor's lane holds at the cursor: the note sounding
// there, its name, length and velocity; the loudest hit in its cell
func (rv *ripView) under(x ripAxis, cs float64) string {
	lanes := rv.curLanes()
	if rv.lane >= len(lanes) {
		return ""
	}
	lane := &lanes[rv.lane]
	c := cellOf(rv.at, cs)
	switch {
	case lane.heat != nil:
		return lane.bandAt(x, cs, c)
	case lane.level:
		return lane.name + ", " + levelAt(lane, x, cs, c)
	case lane.said:
		return cmp.Or(lane.marksAt(rv.at, cs), "no mark here")
	case lane.tally:
		var names []string
		for _, m := range lane.marks {
			if m.cell(cs) == c {
				names = append(names, m.note)
			}
		}
		if len(names) == 0 {
			return lane.name + " —"
		}
		return lane.name + " " + listOf(names, 3)
	case lane.name == rowYou: // a tap, or a note given a player
		n := 0
		for _, m := range lane.marks {
			if m.cell(cs) == c {
				n++
			}
		}
		if n == 0 {
			return "no mark of yours here"
		}
		return "you, " + plural(n, "mark") + " here"
	case lane.drum:
		peak, hit, unlike := 0.0, false, ""
		for _, m := range lane.marks {
			if m.cell(cs) == c {
				peak, hit, unlike = max(peak, m.vel), true, cmp.Or(unlike, m.unlike)
			}
		}
		if !hit {
			return lane.name + " —" + rv.thereAt(lane, cs)
		}
		return fmt.Sprintf("%s, vel %.2f", lane.name, peak) + said(unlike) + rv.thereAt(lane, cs)
	}
	at := noteIn(lane, rv.at, cs)
	if at == nil {
		return lane.name + " —" + rv.thereAt(lane, cs)
	}
	return fmt.Sprintf("%s %s, %.2fs, vel %.2f", lane.name, at.note, at.dur, at.vel) + said(at.unlike) + rv.thereAt(lane, cs)
}

// said is words after those before them, nothing for none
func said(words string) string {
	if words == "" {
		return ""
	}
	return " · " + words
}

// thereAt says what the other alone has at the cursor
func (rv *ripView) thereAt(l *ripLane, cs float64) string {
	other := ripLane{marks: l.there}
	switch m := noteIn(&other, rv.at, cs); {
	case m == nil:
		return ""
	case l.drum:
		return said(recordingWord(rv.against) + " has one here")
	default:
		return said(fmt.Sprintf("%s has %s, %.2fs", recordingWord(rv.against), m.note, m.dur))
	}
}

// stamp is a second as the cursor line reads it: to the hundredth, past a
// minute m:ss.hh
func stamp(sec float64) string {
	if sec < 60 {
		return fmt.Sprintf("%.2fs", sec)
	}
	return fmt.Sprintf("%d:%05.2f", int(sec)/60, math.Mod(sec, 60))
}

// renderRipGone is what Rip shows of a rip an earlier session made: what of it
// stays, what needs it ripped again, and the recording its song says it was
// ripped from
func (a *tuiApp) renderRipGone(frame tui.Region) {
	th := &a.theme
	name := a.rv.name
	titleFg, attr := th.Fg, terminal.AttrNone
	if a.ripOpen {
		titleFg, attr = th.HeaderFg, terminal.AttrBold
	}
	frame.Text(1, 0, fitEnd(name+" · ripped in an earlier session", max(frame.W-2, 1)), titleFg, th.Bg, attr)
	c := frame.Sub(1, 1, frame.W-2, frame.H-1)
	file := a.ripRecording(name)
	holds := "its patterns are in the documents"
	if a.s.songs.has(name) {
		if holds = "its patterns and its song are in the documents"; a.ripOpen {
			holds += ": p plays the song, x exports it"
		}
	}
	var say []string
	switch {
	case !a.ripOpen && a.bringsBack(name):
		say = append(say, "enter brings it back whole from its record: what it heard, your passes, and every key", holds)
	case file == "":
		say = append(say, holds, "nothing here says which recording it was ripped from: ^O picks one, and enter there rips it; under this name with again after it, it takes its place")
	case !fileThere(file):
		say = append(say, holds, "it was ripped from "+file+", which is gone: ^O picks the recording, and enter there rips it")
	default:
		say = append(say, holds, "0 rips it again in its place, and then its rows and the other keys are back", "it was ripped from "+file)
	}
	y := 0
	for _, l := range say {
		y = sayWrapped(c, y, l, th.Fg, th.Bg)
	}
}

// sayWrapped writes s into r from row y, wrapped to its width, and gives the
// row after the blank one under it
func sayWrapped(r tui.Region, y int, s string, fg, bg color.RGB) int {
	for _, w := range wrapped(s, max(r.W, 1)) {
		r.Text(0, y, w, fg, bg, terminal.AttrNone)
		y++
	}
	return y + 1
}

// ripPlus is the row's last item, where a rip starts
const ripPlus = "+ a recording or a score"

// renderRipRow draws the rips as one row over the rip its cursor is on: a name
// each, a dot on one of this session, whose hearing the rip's keys work on, and
// the plus. The cursor's item is lit where the keys are on the row, and the row
// starts as late as keeps that item on it.
func (a *tuiApp) renderRipRow(r tui.Region, names []string, at int) {
	th := &a.theme
	r.Text(1, 0, "rips", th.HeaderFg, th.Bg, terminal.AttrBold)
	items := make([]string, 0, len(names)+1)
	for _, n := range names {
		switch {
		case n == a.busyRip: // open until it stands
			n += " ○"
		case a.s.rips[n] != nil:
			n += " ●"
		case a.s.opened[n] != nil || a.s.review.cut(n) >= 0:
			n = filepath.Base(n)
		}
		items = append(items, n)
	}
	items = append(items, ripPlus)
	const x0, lead = 7, 2                     // the cursor's mark and a blank before an item
	for i, it := range items[:len(items)-1] { // a long name leaves the row to the others too
		items[i] = fitName(it, max((r.W-x0)/2, 12))
	}
	first, used := 0, 0
	for i := 0; i <= at; i++ {
		used += lead + columns(items[i]) + 1
	}
	for ; first < at && used > r.W-x0; first++ {
		used -= lead + columns(items[first]) + 1
	}
	if first > 0 {
		r.Text(x0-1, 0, "…", th.HintFg, th.Bg, terminal.AttrNone)
	}
	x := x0
	for i := first; i < len(items) && x+lead < r.W-1; i++ {
		room := r.W - 1 - x - lead
		if i != at && columns(items[i]) > room && room < 10 { // too little of a name to tell it by
			r.Text(x+lead, 0, "…", th.HintFg, th.Bg, terminal.AttrNone)
			return
		}
		sign, sfg := "", th.Fg
		if i < len(names) && a.s.review.cut(names[i]) >= 0 {
			sign, sfg = a.cutSign(a.s.review.cut(names[i]))
		}
		text := fitEnd(items[i], room-columns(sign))
		fg, bg, attr := th.HintFg, th.Bg, terminal.AttrNone
		switch {
		case i == at && !a.ripOpen:
			fg, bg, attr = th.HeaderFg, th.CursorBg, terminal.AttrBold
		case i == at:
			fg, attr = th.HeaderFg, terminal.AttrBold
		case i < len(names) && (a.s.heardAs(names[i]) != nil || names[i] == a.busyRip || a.s.review.cut(names[i]) >= 0):
			fg = th.Fg
		}
		if i == at {
			r.Text(x, 0, "› ", th.Selected, bg, terminal.AttrBold)
		}
		r.Text(x+lead, 0, text, fg, bg, attr)
		r.Text(x+lead+columns(text), 0, sign, sfg, bg, terminal.AttrBold)
		x += lead + columns(text) + columns(sign) + 1
		if i < len(items)-1 && x+lead >= r.W-1 { // more follow
			r.Text(r.W-1, 0, "…", th.HintFg, th.Bg, terminal.AttrNone)
		}
	}
}

// renderRipNew is what stands under the row's plus: how a rip starts, and what
// would stop a recording's
func (a *tuiApp) renderRipNew(r tui.Region) {
	th := &a.theme
	c := r.Sub(1, 1, r.W-2, r.H-1)
	y := sayWrapped(c, 0, "enter opens the files, in Synth. Enter there on a recording opens it here, to hear it, and r on one or on a .mid score asks its rip's name on the line, and rips it: what it heard comes up here, and its patterns in Synth's list.", th.Fg, th.Bg)
	if err := a.s.ripRefusal(); err != nil {
		sayWrapped(c, y, "a recording cannot be ripped: "+err.Error(), th.Warning, th.Bg)
	}
}

// renderRipBusy is the rip being made, under the row: where from, that what it
// hears comes up here, as it is heard for a live one, an earlier rip under its
// name standing until it ends, and the keys that stop it and show the log
func (a *tuiApp) renderRipBusy(r tui.Region) {
	th := &a.theme
	f := a.busyArgs
	name, how, say := a.rv.name, "being ripped from ", "what it hears comes up here when it ends, and its patterns in Synth's list"
	if f[0] == "live" {
		how, say = "live from ", "its rows fill here as it is heard, a bar at a time, and its patterns go to Synth's list when it ends"
	}
	r.Text(1, 0, fitEnd(name+" · "+how+filepath.Base(f[1]), max(r.W-2, 1)), th.HeaderFg, th.Bg, terminal.AttrBold)
	c := r.Sub(1, 1, r.W-2, r.H-1)
	y := sayWrapped(c, 0, say, th.Fg, th.Bg)
	if a.s.rips[name] != nil {
		y = sayWrapped(c, y, "the rip "+name+" made before stands until this one does", th.Fg, th.Bg)
	}
	sayWrapped(c, y, "esc stops it, and nothing of it is kept · : shows the log", th.HintFg, th.Bg)
}

// liveShown is the live rip the verb handed over last, while Rip shows it under
// the row; nil otherwise, and for a rip of a file, which hands nothing over
func (a *tuiApp) liveShown() *liveShow {
	if a.busyRip == "" || a.view != viewRip || a.rv.name != a.busyRip || a.help {
		return nil
	}
	return a.s.live.Load()
}

// renderRipLive is a live rip as it is heard, under the row of rips: the stack
// of the bars frozen so far, the cursor following the sound until it is moved,
// and before the first bar freezes how far it is heard. It draws the show the
// verb handed over, never the session, which is the verb's while it runs.
func (a *tuiApp) renderRipLive(frame tui.Region, ls *liveShow) {
	th := &a.theme
	if ls.rp == nil {
		frame.Text(1, 0, fitEnd(liveTitle(ls, max(frame.W-2, 1)), max(frame.W-2, 1)), th.HeaderFg, th.Bg, terminal.AttrBold)
		c := frame.Sub(1, 1, frame.W-2, frame.H-1)
		y := sayWrapped(c, 0, "no bar is frozen yet: the rows fill once the beat is heard, a bar at a time", th.Fg, th.Bg)
		sayWrapped(c, y, "esc stops it, and nothing of it is kept · : shows the log", th.HintFg, th.Bg)
		return
	}
	rv := &a.rv
	rv.layoutLive(ls)
	hint := rv.zoomWord(ls.rp)
	if rv.here {
		hint = "here · " + hint
	}
	if rv.follow {
		hint += " · follows"
	}
	a.drawStack(frame, ls.rp, func(room int) string { return liveTitle(ls, room) }, hint)
}

// liveTitle is the line over a live rip: its name, how far it is heard, or that
// all is and it is ripped again whole, the recording it is heard from, and the
// tempo, meter and key the frozen bars hold. What has no room goes from the end,
// so how far it is heard goes second.
func liveTitle(ls *liveShow, room int) string {
	how := "live from "
	if ls.pace {
		how = "live in real time from "
	}
	parts := []string{ls.name, clock(ls.heard) + " of " + clock(ls.total), how + filepath.Base(ls.file)}
	if ls.closing {
		parts[1] = "all heard, ripping it whole"
	}
	if ls.rp != nil {
		r := ls.rp.rip
		parts = append(parts, fmt.Sprintf("%d bpm %s", r.BPM, r.Meter), pitchNames[((r.Root%12)+12)%12]+" "+scaleName(r.Scale))
	}
	return fitParts(strings.Join(parts, " · "), room)
}

// liveKey takes the keys that move about a live rip's stack as it is heard,
// Rip's own, none of which reads the session: Enter opens a row into its lanes
// and Esc closes it, before Esc asks to stop the rip. It is false for a key it
// does not take, Esc over no opened row among them.
func (a *tuiApp) liveKey(ev terminal.Event) bool {
	ls := a.liveShown()
	if ls == nil || ls.rp == nil || !a.ripOpen {
		return false
	}
	rv := &a.rv
	rv.layoutLive(ls)
	r := rune(0)
	if ev.Key == terminal.KeyRune {
		r = ev.Rune
	}
	m := ls.rp.rip.Meter
	switch row := &rv.rows[rv.rowAt()]; {
	case ev.Key == terminal.KeyEscape && rv.open:
		rv.open = false
	case ev.Key == terminal.KeyEnter && rv.open:
	case ev.Key == terminal.KeyEnter && len(row.lanes) > 0:
		rv.open, rv.lane = true, 0
	case !rv.move(ev, r, m):
		return false
	}
	rv.cursorPlaced = true // where the keys put it, not where the rip comes up
	rv.clamp(m)
	return true
}

// ripLine is Rip's line above the keys: what Enter does on the row of rips, or
// in a rip on the cursor's row of the stack
func (a *tuiApp) ripLine() (string, color.RGB) {
	th := &a.theme
	names, at := a.ripSel()
	name := a.rv.name
	switch rp := a.shown(); {
	case at == len(names):
		return "enter picks a recording or a score, in the files", th.Fg
	case a.cutShown() >= 0 && rp != nil && a.ripOpen && (len(a.rv.rows) == 0 || a.rv.rows[a.rv.rowAt()].name != rowBeside):
		return a.cutLine(rp, a.cutShown())
	case a.cutShown() >= 0 && !a.ripOpen:
		return "enter takes " + recordingWord(name) + " in hand, and hears it · del closes the set, what was said of it kept", th.Fg
	case rp != nil && rp.plain && a.ripOpen && a.chosenLine(rp) != "":
		return a.chosenLine(rp), th.Fg
	case rp != nil && rp.plain && a.ripOpen && len(a.besideOf(rp)) > 0:
		return "a recording with no rip of its own here: e goes to those beside it · 0 asks for one on the line", th.Fg
	case rp != nil && rp.plain && a.ripOpen:
		return "a recording with no rip: 0 asks for one on the line · N lays a file's notes on it", th.Fg
	case rp != nil && rp.plain:
		return "enter goes into " + recordingWord(name) + ", to hear it · 0 rips it · del closes it", th.Fg
	case rp != nil && rp.given != nil && !a.ripOpen:
		return "enter goes into " + recordingWord(name) + ", the notes given of " + filepath.Base(rp.file) + " · del closes it", th.Fg
	case !a.ripOpen && rp == nil && a.bringsBack(name):
		return "enter brings back " + name + " from its record, as it was left", th.Fg
	case !a.ripOpen && rp == nil:
		return a.earlierRip(name), th.Fg
	case !a.ripOpen:
		return "enter goes into " + name + ", to hear it and correct it", th.Fg
	case rp != nil:
		return a.ripStackLine(rp)
	}
	if d, ok := a.s.songs.get(name); ok {
		return fmt.Sprintf("song %s, %s, is in the pattern document: p plays it", name, plural(len(d.Bars), "bar")), th.HintFg
	}
	return a.ripWayBack() + " · esc goes back to the rips", th.HintFg
}

// ripStackLine is the line over the keys while they are in a rip: what Enter
// does on the cursor's row and what the row is, and in a row's lanes what they
// are, the bars' how the song stands, as the next thing a rip is for
func (a *tuiApp) ripStackLine(rp *ripped) (string, color.RGB) {
	th := &a.theme
	rv := &a.rv
	a.lay(rp)
	row := &rv.rows[rv.rowAt()]
	bar := rv.barAt(rp.rip)
	says := row.name + ": " + ripStageSays[row.name]
	if row.name == rowYou && a.passesHere(rp) && a.s.lastPass(rv.name) {
		says += " · ^Z takes the last back"
	}
	d, unsure := doubtAt(row.doubts, bar)
	switch {
	case rv.tap != nil:
		return a.tapLine(rp), th.Warning
	case a.chosenLine(rp) != "":
		return a.chosenLine(rp), th.Fg
	case unsure && !rv.open:
		line := row.name + " is " + d.says()
		if d.what == doubtBeat {
			line += " · y: hear it and tap the beat"
		} else {
			line += " · y: hear it and name the player"
		}
		if n := len(row.doubts) - 1; n > 0 {
			line += fmt.Sprintf(" · %s more", plural(n, "span"))
		}
		return line, th.Warning
	case rv.open && a.channelHere() != "" && (len(rp.mix) > 0 || rp.made[hearsNotes].tracks != nil || row.name == rowLines):
		line := a.channelHere()
		return line + " " + a.s.channelWords(rv.name, rp, line) + " · m mutes it, S hears it alone, J K its level, T its sound", th.Fg
	case rv.open && row.name == rowBeside:
		return "( and ) go to what differs: " + rv.curLanes()[rv.lane].name + " · e hears and shows " + recordingWord(rv.against) + " here · d the next", th.Fg
	case row.name == rowBeside && rv.against == "":
		return "enter draws what differs from " + recordingWord(rv.others[0]) + ", as d does · e shows it at this moment", th.Fg
	case row.name == rowBeside && len(row.lanes) == 0:
		return "nothing differs from " + recordingWord(rv.against), th.Fg
	case rv.open && row.name == rowBars:
		return a.ripSongLine(rp)
	case rv.open:
		return says + " · esc closes it", th.Fg
	case row.name == rowPatterns:
		for _, n := range ripPatternsAt(rp, rv.name, bar) {
			if a.s.pats.has(n) {
				return fmt.Sprintf("enter opens %s in Synth · the pattern bar %d is in", n, bar+1), th.Fg
			}
		}
		return fmt.Sprintf("no pattern holds bar %d", bar+1), th.HintFg
	case row.name == rowSong:
		if _, ok := a.s.songs.get(rv.name); ok {
			return "enter goes to the song " + rv.name + " in Synth's list", th.Fg
		}
		if heardNothing(rp) {
			return "no song: nothing was heard · 0 rips it again under other words", th.HintFg
		}
		return "no song yet: c compresses the rip into one", th.HintFg
	case row.name == rowGrid:
		return says, th.HintFg
	case len(row.lanes) == 0:
		return "nothing heard, as a quiet recording rips · 0 rips it again under other words", th.HintFg
	}
	return "enter draws " + says, th.Fg
}

// passesHere is whether the rip was given a pass in this session, which undo can take
// back: those its record brought back with it, it cannot
func (a *tuiApp) passesHere(rp *ripped) bool { return len(rp.passes) > a.made.passes[rp] }

func fileThere(p string) bool {
	info, err := os.Stat(p)
	return err == nil && !info.IsDir()
}

// ripBar is Rip's keys as the frame shows them: the row's, on a rip or on the
// plus, or those of the rip the keys are in, a recording's, a score's, or an
// earlier session's rip's
func (a *tuiApp) ripBar() []keyHelp {
	names, at := a.ripSel()
	rp := a.shown()
	space := keyHelp{"space", "play"}
	if a.s.sounding() {
		space.what = "stop"
	}
	switch {
	case at == len(names):
		return []keyHelp{{"←→", "move"}, {"enter", "pick a file"}}
	case a.cutShown() >= 0 && !a.ripOpen:
		return []keyHelp{space, {"←→", "move"}, {"enter", "open"}, {"del", "close the set"}, {"^O", "files"}}
	case a.cutShown() >= 0 && rp != nil:
		return a.cutBar(rp)
	case !a.ripOpen && rp == nil:
		return []keyHelp{{"←→", "move"}, {"enter", "open"}, {"^O", "files"}}
	case !a.ripOpen && (rp.plain || rp.given != nil):
		return []keyHelp{space, {"←→", "move"}, {"enter", "open"}, {"0", "rip it"}, {"del", "close"}, {"^O", "files"}}
	case !a.ripOpen:
		return []keyHelp{space, {"←→", "move"}, {"enter", "open"}, {"^O", "files"}}
	case rp != nil && (rp.plain || rp.given != nil):
		keys := []keyHelp{space, {"←→", "time"}, {"- = w", "zoom"}}
		if rp.given != nil {
			keys = []keyHelp{space, {"r n b", "hear"}, {"←→", "time"}, {"- = w", "zoom"}}
		}
		keys = append(append(append(keys, a.besideBar(rp)...), keyHelp{"N", "notes of a file"}), hearBar...)
		if rp.given != nil && a.channelHere() != "" {
			keys = append(keys, laneBar...)
		}
		return append(keys, keyHelp{"0", "rip it"}, keyHelp{"del", "close"}, keyHelp{"^O", "files"})
	case rp == nil:
		var keys []keyHelp
		if file := a.ripRecording(a.rv.name); file != "" && fileThere(file) {
			keys = append(keys, keyHelp{"0", "rip it again"})
		}
		if a.s.songs.has(a.rv.name) {
			keys = append(keys, keyHelp{"p", "play the song"}, keyHelp{"x", "export"})
		}
		return append(keys, keyHelp{"^O", "files"}, keyHelp{"^Z", "undo"})
	}
	if a.rv.tap != nil {
		return []keyHelp{{"b", "tap"}, {"space", "again"}, {"enter", "keep"}}
	}
	// the stack's keys: Enter where the cursor's row opens, and t, which turns
	// every row between the whole rip and the cursor
	depth := keyHelp{"t", "here"}
	if a.rv.here {
		depth.what = "whole"
	}
	a.lay(rp)
	stack := []keyHelp{{"↑↓", "rows"}, {"enter", "open"}, depth}
	switch row := a.rv.rows[a.rv.rowAt()]; {
	case a.rv.open:
		stack = []keyHelp{{"↑↓", "lanes"}, depth}
	case len(row.lanes) == 0 && row.name != rowPatterns && (row.name != rowSong || !a.s.songs.has(a.rv.name)):
		stack = []keyHelp{{"↑↓", "rows"}, depth} // enter draws nothing of it
	}
	// what listens first, then what moves about, and last what makes it anew
	_, song := a.s.songs.get(a.rv.name)
	own := a.s.songMade(a.rv.name)
	keys := append([]keyHelp{space, {"r n s b", "hear"}, {"←→", "time"}, {"- = w", "zoom"}}, hearBar...)
	if a.rv.src == hearsBoth {
		keys = append(keys, keyHelp{"{ }", "balance"})
	}
	switch {
	case len(a.rv.lanes) == 0:
		return append([]keyHelp{space, {"r", "hear"}, {"0", "again"}, {"1-6", "correct"}}, stack...)
	case rp.x == nil:
		keys[1].keys = "n s"
	}
	if song {
		keys = append(keys, keyHelp{"p", "song"})
	}
	if !a.rv.open {
		if _, ok := doubtAt(a.rv.rows[a.rv.rowAt()].doubts, a.rv.barAt(rp.rip)); ok {
			keys = append(keys, keyHelp{"y", "help it"})
		}
	}
	if i := slices.IndexFunc(stack, func(k keyHelp) bool { return k.keys == "enter" }); i >= 0 { // which the least of rows has yet
		keys, stack = slices.Insert(keys, 2, stack[i]), slices.Delete(stack, i, i+1)
	}
	keys = append(keys, stack...)
	if a.channelHere() != "" {
		keys = append(keys, laneBar...)
	}
	if a.passesHere(rp) {
		keys = append(keys, keyHelp{"^Z", "undo"})
	}
	keys = append(keys, a.besideBar(rp)...)
	if rp.x != nil {
		keys = append(keys, keyHelp{"c", "compress"}, keyHelp{"1-6", "correct"}, keyHelp{"0", "again"}, keyHelp{"f", "fit"})
	} else {
		keys = append(keys, keyHelp{"c", "compress"}, keyHelp{"6", "drums"}, keyHelp{"0", "again"})
	}
	if rp.x != nil && own { // the song it refines
		keys = append(keys, keyHelp{"F", "refine"})
	}
	if keys = append(keys, keyHelp{"x", "export"}); rp.x != nil {
		keys = append(keys, keyHelp{"N", "notes of a file"})
	}
	return keys
}

// laneBar is the keys of a line's or a drum's lane
var laneBar = []keyHelp{{"( )", "notes"}, {"v", "choose"}, {"m S", "mute, solo"}, {"J K", "its level"}, {"T", "its sound"}}

// besideBar is the keys that mark what is shown, and those of what stands beside it
func (a *tuiApp) besideBar(rp *ripped) []keyHelp {
	keys := []keyHelp{{"!", "mark"}}
	if len(a.besideOf(rp)) > 0 {
		if keys = append(keys, keyHelp{"e", "the other"}); !rp.plain {
			keys = append(keys, keyHelp{"d", "differences"})
		}
	}
	return keys
}

// hearBar is the keys that hear what is shown otherwise
var hearBar = []keyHelp{{"< >", "speed"}, {"u", "loop"}, {"i o", "stretch"}, {", .", "level"}, {"z", "bands"}}

// --- a rip asked for ---

// ripSpec is what the line a rip is asked for on takes, as rip's usage writes it
const ripSpec = "name [bars] [nodrums] [bpm n] [meter n/d] [lead rule]"

// promptRip asks on the line for the name and words of a rip of file, the file
// refused first where rip would refuse it. text is what the line starts with,
// "" for the first free name after the file's own; under againOf's name the rip
// goes in that rip's place.
func (a *tuiApp) promptRip(file, text, againOf string) {
	length, costs, err := a.s.ripAbout(file)
	if err != nil {
		fmt.Fprintf(a.log, "error: %v\n", err)
		return
	}
	label, hint := "rip "+filepath.Base(file), ripSpec
	if length != "" {
		label += " (" + length + ")"
	}
	if againOf != "" {
		label += " again"
	}
	switch {
	case isMIDI(file):
		hint = "a score's tempo, meter and lead are its own · name [bars] [nodrums]"
	case costs != "":
		hint = costs + " · " + hint
	}
	a.askRip(label+" as: ", hint, file, cmp.Or(text, a.s.freeRipName(ripWordOf(file))), againOf)
	a.promptHint = hint
}

// askRip opens the line a rip is asked for on. Enter reads it as rip would before
// it hears: a file gone since closes it, what else it refuses is said with the
// line open again on what was typed, and in the place of patterns edited by
// hand, or of no rip of this session, enter is asked once more.
func (a *tuiApp) askRip(label, hint, file, text, againOf string) {
	defer func() { a.promptBare = true }() // an empty line is refused in words, as any other rip takes no name of
	a.openPrompt(label, text, func(typed string) {
		if _, _, err := a.s.ripAbout(file); err != nil {
			fmt.Fprintf(a.log, "error: %v\n", err)
			return
		}
		line, over, err := a.s.ripLineOf(file, typed, againOf)
		if err != nil {
			fmt.Fprintf(a.log, "error: %v\n", err)
			a.askRip(label, hint, file, typed, againOf)
			return
		}
		run := func() { a.exec(line) } // which leaves the files, where it is a rip that stands
		back := func() {
			a.askRip(label, hint, file, typed, againOf)
			a.promptHint = hint
		}
		if over != "" && a.s.rips[over] == nil && len(a.s.ripWrote(over)) > 0 {
			a.ask(over+"'s patterns are of no rip of this session · enter rips in their place · esc keeps them", run, back)
			return
		}
		a.overEdits(over, "rips", run, back)
	})
}

// ripAbout reads what a rip would make of a file from its header alone: a
// recording's length, with how much of one too long a rip hears, and what a
// long one's rip costs, or why rip would refuse the file
func (s *Session) ripAbout(file string) (length, costs string, err error) {
	base := filepath.Base(file)
	if !isMIDI(file) && !isSound(file) {
		return "", "", fmt.Errorf("%s: a rip reads %s or a .mid score", base, soundWords)
	}
	info, err := os.Stat(s.path(file))
	switch {
	case errors.Is(err, fs.ErrNotExist):
		return "", "", fmt.Errorf("%s is gone: nothing is at that path now", base)
	case err != nil:
		return "", "", err
	case info.IsDir():
		return "", "", fmt.Errorf("%s is a directory, not a file", base)
	case isMIDI(file):
		return "", "", nil
	}
	if err := s.ripRefusal(); err != nil {
		return "", "", err
	}
	_, _, sec, _, err := soundForm(s.stopCtx(), s.path(file))
	switch {
	case err != nil && decoded(file):
		return "", "", err
	case err != nil:
		return "", "", fmt.Errorf("%s: %w (a rip reads a WAV of PCM or float samples)", base, err)
	case sec == 0: // its file does not say
		return "", "", nil
	case sec < 4:
		return "", "", fmt.Errorf("%s is %s long: a rip needs four seconds or more", base, stamp(math.Floor(sec*100)/100))
	}
	length = clock(sec)
	if sec > ripMostSeconds {
		length = "first " + clock(ripMostSeconds) + " of " + length
	}
	if sec >= longRecording {
		costs = "its rip takes minutes"
	}
	return length, costs, nil
}

// ripLineOf is the rip line a name and words typed for a file make, read as rip
// reads them before it hears. Under againOf's name the rip goes in that rip's
// place, as under any name with again typed: over is that name, "" for a new
// rip, whose name is refused where it is taken, the next free one offered.
func (s *Session) ripLineOf(file, typed, againOf string) (line, over string, err error) {
	f, end := scanArgs(typed)
	if end < len(typed) { // a '#' no quote holds starts no comment here: its word is read as typed
		f = strings.Fields(typed)
	}
	open := strings.HasPrefix(typed, `"`) || strings.Contains(typed, ` "`) // one in a word is the word's
	switch {
	case open && strings.Count(typed, `"`)%2 == 1:
		return "", "", fmt.Errorf("%s: a quote opens and none closes it", typed)
	case len(f) == 0 || f[0] == "":
		return "", "", errors.New("a rip needs a name: its patterns are <name>_beat_1 and on")
	}
	name := f[0]
	if err := badName(name); err != nil {
		return "", "", err
	}
	if len(name) > maxRipName {
		if utf8.RuneCountInString(name) < len(name) { // counted in bytes, which a reader does not see
			return "", "", fmt.Errorf("a name is %d bytes at most, and a letter past a to z takes two or more: %q takes %d", maxRipName, name, len(name))
		}
		return "", "", fmt.Errorf("%q: at most %d characters, so the names of its voices fit", name, maxRipName)
	}
	o, err := readRipWords(file, f[1:])
	if err != nil {
		return "", "", err
	}
	o.again = o.again || againOf != "" && name == againOf
	switch {
	case o.again:
		over = name
	case s.ripNameFree(name) != nil || s.songs.has(name):
		return "", "", fmt.Errorf("%q is taken: %s is free, or add again to rip in its place", name, s.freeRipName(name))
	case s.has(name): // its song would share the name, and del would take the other
		return "", "", fmt.Errorf("%q is the name of another entry of the documents: %s is free", name, s.freeRipName(name))
	}
	return strings.TrimSpace("rip " + quotePath(file) + " " + name + " " + strings.Join(o.words(), " ")), over, nil
}

// freeRipName is base, cut to a rip name's length, or the first of base_2,
// base_3 … that no rip, earlier rip's patterns or other entry holds
func (s *Session) freeRipName(base string) string {
	for i := 1; ; i++ {
		n := cutTo(base, maxRipName)
		if i > 1 {
			suf := "_" + strconv.Itoa(i)
			n = cutTo(base, maxRipName-len(suf)) + suf
		}
		if s.ripNameFree(n) == nil && !s.has(n) {
			return n
		}
	}
}

// cutTo is s cut to at most n bytes, at the start of a rune
func cutTo(s string, n int) string {
	if n >= len(s) {
		return s
	}
	for n > 0 && !utf8.RuneStart(s[n]) {
		n--
	}
	return s[:max(n, 0)]
}

// maxRipName is the longest name a rip takes: its voices are named
// <name>_<line>_voice, within the longest name a voice holds
var maxRipName = func() int {
	n := 0
	for _, v := range ripVoices("") {
		n = max(n, len(v))
	}
	return audio.MaxSoundNameLen - n
}()

// ripMostSeconds is as much of a recording as a rip hears, audio's twenty
// minutes; the rest is left unheard
const ripMostSeconds = 20 * 60

// wavForm reads what a WAV's header says without its samples: its rate, its channels
// and its seconds, refused where ReadWAV would refuse the header
func wavForm(path string) (rate, channels int, seconds float64, err error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, 0, 0, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return 0, 0, 0, err
	}
	size := info.Size()
	var head [12]byte
	if _, err := f.ReadAt(head[:], 0); err != nil || string(head[0:4]) != "RIFF" || string(head[8:12]) != "WAVE" {
		return 0, 0, 0, errors.New("wav: not a RIFF WAVE stream")
	}
	le16 := func(b []byte) int { return int(b[0]) | int(b[1])<<8 }
	format, bits, data := 0, 0, int64(-1)
	for off := int64(12); off+8 <= size; {
		var ch [8]byte
		if _, err := f.ReadAt(ch[:], off); err != nil {
			break
		}
		n := int64(uint32(ch[4]) | uint32(ch[5])<<8 | uint32(ch[6])<<16 | uint32(ch[7])<<24)
		n = min(n, size-off-8) // a header written before the stream ended
		switch string(ch[:4]) {
		case "fmt ":
			if n < 16 {
				return 0, 0, 0, errors.New("wav: short fmt chunk")
			}
			b := make([]byte, min(n, 26))
			if _, err := f.ReadAt(b, off+8); err != nil {
				return 0, 0, 0, err
			}
			format, channels = le16(b), le16(b[2:])
			rate, bits = le16(b[4:])|le16(b[6:])<<16, le16(b[14:])
			if format == 0xFFFE && n >= 26 {
				format = le16(b[24:])
			}
		case "data":
			data = n
		}
		off += 8 + n + n&1
	}
	if data < 0 || channels < 1 || channels > 32 || rate < 8000 || rate > 192000 {
		return 0, 0, 0, fmt.Errorf("wav: no data, %d channels or %d Hz", channels, rate)
	}
	if !(format == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32) || format == 3 && (bits == 32 || bits == 64)) {
		return 0, 0, 0, fmt.Errorf("wav: format %d at %d bits is not PCM or float", format, bits)
	}
	return rate, channels, float64(data/int64(bits/8*channels)) / float64(rate), nil
}

// youLine is the row of the listener's passes: how many, and each in its span
func youLine(passes []ripPass) string {
	parts := []string{fmt.Sprintf("pass %d", len(passes))}
	if len(passes) != 1 {
		parts[0] = fmt.Sprintf("%d passes", len(passes))
	}
	for _, p := range slices.Backward(passes) {
		parts = append(parts, ripDoubt{from: p.from, to: p.to}.span()+", "+p.says)
	}
	return strings.Join(parts, " · ")
}

// youLane marks where the passes acted, a tap or a note given a player a mark,
// on the rip's steps
func youLane(rp *ripped, x ripAxis) ripLane {
	lane := ripLane{name: rowYou, drum: true}
	for _, p := range rp.passes {
		for _, t := range p.at {
			s := int(math.Round(x.step(t)))
			lane.marks = append(lane.marks, ripMark{from: s, to: s + 1, vel: 1})
		}
	}
	slices.SortStableFunc(lane.marks, func(a, b ripMark) int { return cmp.Compare(a.from, b.from) })
	return lane
}

// passedMark is a row's mark of the passes that changed it, the last first;
// "" for a row none changed
func passedMark(passes []ripPass) string {
	if len(passes) == 0 {
		return ""
	}
	p := passes[len(passes)-1]
	mark := "‹ you, " + ripDoubt{from: p.from, to: p.to}.span()
	if len(passes) > 1 {
		mark += fmt.Sprintf(" +%d", len(passes)-1)
	}
	return mark
}
