package stapes

// What Rip has beside what it shows: another rip of the same recording, or the notes a
// file gives of it. Both are on the recording's own seconds: a key goes from one to the
// other at the moment, and what one has and the other lacks is drawn in the lanes.

import (
	"cmp"
	"fmt"
	"maps"
	"math"
	"path/filepath"
	"slices"
	"strings"

	"github.com/lixenwraith/audio"
)

// besideOf are the names of the other rips of a recording and of the notes laid on it
func (a *tuiApp) besideOf(rp *ripped) (names []string) {
	if rp.x == nil {
		return nil
	}
	for i, p := range rp.pictures { // the notes of a cut's other sounds, each once
		if p.rip != rp.rip && !slices.ContainsFunc(rp.pictures[:i], func(o picture) bool { return o.rip == p.rip }) {
			names = append(names, filepath.Join(a.rv.name, rp.takes[i].name))
		}
	}
	for _, of := range []map[string]*ripped{a.s.rips, a.s.opened} {
		for _, n := range slices.Sorted(maps.Keys(of)) {
			if o := of[n]; o != rp && !o.plain && sameRecording(o, rp) {
				names = append(names, n)
			}
		}
	}
	return names
}

// lay lays out what is shown, and against what it is compared with while that is there
func (a *tuiApp) lay(rp *ripped) {
	rv := &a.rv
	others := a.besideOf(rp)
	var other *ripped
	if slices.Contains(others, rv.against) {
		other = a.s.heardAs(rv.against)
	} else {
		rv.against = ""
	}
	if other != rv.other || !slices.Equal(others, rv.others) {
		rv.lanesOf = nil
	}
	rv.other, rv.others = other, others
	if rv.lanesOf != rp.rip {
		rv.marked = a.marksRow(rp)
	}
	rv.layout(rp)
}

// The kinds of difference between a rip and another of its recording, a lane each where
// there is one
const (
	unlikeMissing = iota
	unlikeExtra
	unlikeMoved
	unlikeLength
	unlikePlayer
)

var unlikeWords = [...]string{"missing", "extra", "moved", "length", "player"}

// movedBy is the seconds two starts lie apart from where they are heard as two
const movedBy = 0.03

// layBeside marks in the lanes of what is shown what the other has and it lacks, what it
// has and the other lacks, and what lies otherwise there, and gives the row that says how
// many of each
func (rv *ripView) layBeside(rp *ripped) ([]ripLane, ripRow) {
	row := ripRow{name: rowBeside}
	if rv.other == nil {
		names := make([]string, len(rv.others))
		for i, n := range rv.others {
			names[i] = recordingWord(n)
		}
		row.still = listOf(names, 4) + " · d draws what differs, e goes there"
		return rv.lanes, row
	}
	x, o := axisOf(rp.rip), rv.other
	var by [len(unlikeWords)]ripLane
	alike := 0
	add := func(kind int, name, words string, at float64) {
		if words != "" {
			name += ": " + words
		}
		s := x.step(at)
		by[kind].marks = append(by[kind].marks, ripMark{from: int(math.Round(s)), to: int(math.Round(s)) + 1, note: name, start: at, t0: s, t1: s + 1})
	}
	lanes := slices.Clone(rv.lanes)
	laneOf := func(name string) *ripLane {
		if i := slices.IndexFunc(lanes, func(l ripLane) bool { return l.name == name }); i >= 0 {
			return &lanes[i]
		}
		return nil
	}
	for i := range lanes {
		lanes[i].marks = slices.Clone(lanes[i].marks)
	}
	// say gives words to the mark of a line that begins at a second, of a key
	say := func(line string, midi int, start float64, extra bool, words []string) {
		l := laneOf(line)
		if l == nil {
			return
		}
		var m *ripMark
		for i := range l.marks {
			if k := &l.marks[i]; k.midi == midi && (m == nil || math.Abs(k.start-start) < math.Abs(m.start-start)) {
				m = k
			}
		}
		if m != nil && math.Abs(m.start-start) < 1e-3 {
			m.unlike, m.extra = strings.Join(words, ", "), extra
		}
	}
	// what the other alone has, in the lane of its line, a lane added where there is none
	there := func(line string, drum bool, m ripMark) {
		l := laneOf(line)
		if l == nil {
			at := len(lanes)
			if i := slices.IndexFunc(lanes, func(l ripLane) bool { return l.drum }); i >= 0 && !drum {
				at = i
			}
			lanes = slices.Insert(lanes, at, ripLane{name: line, drum: drum})
			l = &lanes[at]
		}
		m.t0 = x.step(m.start)
		m.t1 = max(x.step(m.start+m.dur), m.t0+0.01)
		m.from = int(math.Round(m.t0))
		m.to = max(int(math.Round(m.t1)), m.from+1)
		l.there = append(l.there, m)
	}

	// what one of the two says nothing of, its notes or its hits, differs in nothing
	own, theirs := rp.rip.Notes, o.rip.Notes
	drums, others := rp.drums(), o.drums()
	silent := ""
	if len(own) == 0 || len(theirs) == 0 {
		own, theirs, silent = nil, nil, " · no notes to compare"
	}
	if len(drums) == 0 || len(others) == 0 {
		drums, others, silent = nil, nil, silent+" · no hits to compare"
	}
	ag := audio.MatchNotes(own, theirs, true)
	known := map[string]int{} // the lines each of the two names
	for bit, r := range []*audio.Rip{rp.rip, o.rip} {
		for _, n := range r.Notes {
			known[lineOf(r, n)] |= 1 << bit
		}
	}
	for _, n := range ag.All.OnlyA {
		line := lineOf(rp.rip, n)
		add(unlikeExtra, noteName(n.MIDI), line, n.Start)
		say(line, n.MIDI, n.Start, true, []string{"not in " + recordingWord(rv.against)})
	}
	for _, n := range ag.All.OnlyB {
		line := lineOf(o.rip, n)
		add(unlikeMissing, noteName(n.MIDI), line, n.Start)
		there(line, false, ripMark{note: noteName(n.MIDI), midi: n.MIDI, vel: n.Vel, start: n.Start, dur: n.End - n.Start})
	}
	for _, p := range ag.All.Pairs {
		n, m := p[0], p[1]
		line, on := lineOf(rp.rip, n), lineOf(o.rip, m)
		var words []string
		if d := n.Start - m.Start; math.Abs(d) > movedBy {
			words = append(words, movedWords(d))
			add(unlikeMoved, noteName(n.MIDI), movedWords(d), n.Start)
		}
		if long := m.End - m.Start; math.Abs(n.End-n.Start-long) > max(audio.EndShare*long, audio.EndFloor) {
			w := fmt.Sprintf("%.2fs longer", n.End-n.Start-long)
			if n.End-n.Start < long {
				w = fmt.Sprintf("%.2fs shorter", long-(n.End-n.Start))
			}
			words = append(words, w)
			add(unlikeLength, noteName(n.MIDI), w, n.Start)
		}
		// lines two rips name apart, as a melody and a guitar, are no two players
		if on != line && (known[line] == 3 || known[on] == 3) {
			words = append(words, on+" there")
			add(unlikePlayer, noteName(n.MIDI), line+", "+on+" there", n.Start)
		}
		if len(words) == 0 {
			alike++
			continue
		}
		say(line, n.MIDI, n.Start, false, words)
	}
	tol := 30 / float64(cmp.Or(rp.rip.BPM, audio.DefaultBPM)) / audio.StepsPerBeat
	for _, d := range others {
		if !slices.Contains(drums, d) {
			drums = append(drums, d)
		}
	}
	for _, d := range drums {
		one := func(rp *ripped) []audio.RipHit { // a drum of any name as the one the matching is asked of
			hits, _ := rp.drum(d)
			hits = slices.Clone(hits)
			for i := range hits {
				hits[i].Drum = 0
			}
			return hits
		}
		hl := audio.MatchHits(one(rp), one(o), tol, true).Drums[0]
		for _, h := range hl.OnlyA {
			add(unlikeExtra, d, "", h.Start)
			say(d, 0, h.Start, true, []string{"not in " + recordingWord(rv.against)})
		}
		for _, h := range hl.OnlyB {
			add(unlikeMissing, d, "", h.Start)
			there(d, true, ripMark{vel: h.Vel, start: h.Start})
		}
		for _, p := range hl.Pairs {
			by := p[0].Start - p[1].Start
			if math.Abs(by) <= movedBy {
				alike++
				continue
			}
			add(unlikeMoved, d, movedWords(by), p[0].Start)
			say(d, 0, p[0].Start, false, []string{movedWords(by)})
		}
	}
	for i := range lanes {
		slices.SortStableFunc(lanes[i].there, func(a, b ripMark) int { return cmp.Compare(a.from, b.from) })
	}
	parts := []string{fmt.Sprintf("%s: %d alike", recordingWord(rv.against), alike)}
	for k, l := range by {
		if len(l.marks) == 0 {
			continue
		}
		l.name, l.tally = unlikeWords[k], true
		slices.SortStableFunc(l.marks, func(a, b ripMark) int { return cmp.Compare(a.start, b.start) })
		parts = append(parts, fmt.Sprintf("%s %d", l.name, len(l.marks)))
		row.lanes = append(row.lanes, l)
	}
	row.did, row.whole = row.lanes, strings.Join(parts, " · ")+silent
	return lanes, row
}

// movedWords says how far a start lies from the other's
func movedWords(d float64) string {
	if d < 0 {
		return fmt.Sprintf("%.0f ms early", -1000*d)
	}
	return fmt.Sprintf("%.0f ms late", 1000*d)
}

// notesRow is whether a row's lanes are notes and hits: what is heard line by line, and
// chosen
func notesRow(name string) bool { return name == rowLines || name == rowBars || name == rowGiven }

// besideKey takes the keys of what is beside what is shown: e goes to the other, d draws
// what differs, N lays the notes a file gives; false for any other
func (a *tuiApp) besideKey(rp *ripped, r rune) bool {
	rv := &a.rv
	switch r {
	case 'e', 'd':
		others := a.besideOf(rp)
		switch {
		case len(others) == 0 && rp.x == nil:
			fmt.Fprintf(a.log, "%s is a score, of no recording: another rip of one, or the notes a file gives of it, stand beside a rip\n", recordingWord(rv.name))
		case len(others) == 0:
			fmt.Fprintf(a.log, "nothing is beside %s: N lays the notes a file gives on it, and a rip of its recording under another name stands there\n", recordingWord(rv.name))
		case r == 'e':
			a.flip(rp, others)
		case rp.plain:
			fmt.Fprintf(a.log, "%s has no notes to compare: e goes to those beside it\n", recordingWord(rv.name))
		default:
			a.compareNext(rp, others)
		}
	case 'N':
		if rp.x == nil {
			fmt.Fprintf(a.log, "%s is a score, of no recording to lay a file's notes on\n", recordingWord(rv.name))
			return true
		}
		a.askLabel(rp, notesBeside(a.s.path(rp.file)))
	default:
		return false
	}
	return true
}

// compareNext draws what is shown against the next of those beside it, and after the last
// against none
func (a *tuiApp) compareNext(rp *ripped, others []string) {
	rv := &a.rv
	if at := slices.Index(others, rv.against) + 1; at < len(others) {
		rv.against = others[at]
	} else {
		rv.against = ""
	}
	if a.lay(rp); rv.against == "" {
		fmt.Fprintln(a.log, "drawn alone")
		return
	}
	fmt.Fprintf(a.log, "drawn against %s\n", rv.rows[1].whole)
}

// flip shows the one compared with, or with none the next beside, where the cursor and
// the cells shown are, and what sounds goes on as the same sound of it
func (a *tuiApp) flip(rp *ripped, others []string) {
	was := a.rv
	name := was.against
	if !slices.Contains(others, name) { // each in its turn, what is shown among them
		all := slices.Sorted(slices.Values(append(slices.Clone(others), was.name)))
		name = all[(slices.Index(all, was.name)+1)%len(all)]
	}
	to := a.s.heardAs(name)
	x, y := axisOf(rp.rip), axisOf(to.rip)
	cs, m := was.cellSteps(rp.rip.Meter), to.rip.Meter
	left, held := x.at(float64(was.left)*cs), x.at(was.at+cs)-x.at(was.at)
	if was.held > 0 && was.heldAt == was.zoom { // which no zoom of this one's bars came to
		held = was.held
	}
	at := x.at(was.at)

	rv := &a.rv
	rv.name, rv.lanesOf, rv.against = name, nil, ""
	if was.against != "" {
		rv.against = was.name
	}
	switch row := was.rows[was.rowAt()].name; {
	case !notesRow(row):
	case to.given != nil:
		rv.row = rowGiven
	case row == rowGiven:
		rv.row = rowBars
	}
	lane := ""
	if lanes := was.curLanes(); was.lane < len(lanes) {
		switch lane = lanes[was.lane].name; {
		case was.rows[was.rowAt()].name != rowBeside:
		case lane == unlikeWords[unlikeMissing]: // what one lacks the other has over
			lane = unlikeWords[unlikeExtra]
		case lane == unlikeWords[unlikeExtra]:
			lane = unlikeWords[unlikeMissing]
		}
	}
	a.lay(to)
	rv.lane = max(slices.IndexFunc(rv.curLanes(), func(l ripLane) bool { return l.name == lane }), 0)
	best := math.Inf(1)
	for z := finest; z < 20; z++ { // the zoom whose cell holds as long
		rv.zoom = z
		s := y.step(at)
		if off := math.Abs(math.Log(max(y.at(s+rv.cellSteps(m))-at, 1e-6) / max(held, 1e-6))); off < best-1e-9 {
			best, was.zoom = off, z
		}
	}
	rv.zoom, rv.held, rv.heldAt = was.zoom, held, was.zoom
	rv.at = y.step(at) + 1e-9
	rv.left = int(math.Round(y.step(left) / rv.cellSteps(m)))
	rv.clamp(m)
	src := a.ripSource(name, rv.src)
	if a.playing(to) && src != hearsRecording {
		if a.exec("hear "+a.hearName()+" "+src) == nil {
			rv.src = src
		}
	}
}

// askLabel asks on the line for the file whose notes are laid on what is shown
func (a *tuiApp) askLabel(rp *ripped, file string) {
	on := a.hearName()
	hint := "a .mid, a .jams, a corpus label's or a set's .json, or text as notes prints it"
	a.openPrompt("notes on "+recordingWord(a.rv.name)+" from: ", file, func(v string) {
		words := quotePath(homePath(v))
		if at := strings.LastIndex(v, " cut "); at > 0 { // a cut of a set, named after its file
			words = quotePath(homePath(v[:at])) + " of " + on + v[at:]
		} else {
			words += " of " + on
		}
		if a.exec("label "+words) != nil {
			a.askLabel(rp, v)
			a.promptHint = "" // the refusal is said over the line
		}
	})
	a.promptHint = hint
}

// showLabel brings Rip up on notes laid on a recording: those of a rip shown are drawn
// against them, and else they are shown themselves
func (a *tuiApp) showLabel(name string) {
	to, rp := a.s.heardAs(name), a.shown()
	a.view, a.ripOpen, a.files.open = viewRip, true, false
	switch {
	case rp == nil || rp == to || !sameRecording(rp, to):
		a.showRip(name)
		a.rv.src = hearsRecording
	case rp.plain:
		a.lay(rp)
		a.rv.against = name
		a.flip(rp, a.besideOf(rp))
		a.rv.row, a.rv.open = rowGiven, true
	default:
		a.rv.against = name
		a.lay(rp)
		fmt.Fprintf(a.log, "drawn against %s\n", a.rv.rows[1].whole)
	}
}

// labelRecording is the recording the files' N lays notes on, what Rip shows; nil for none
func (a *tuiApp) labelRecording() *ripped {
	if rp := a.shown(); rp != nil && rp.x != nil {
		return rp
	}
	return nil
}

// filesLabel is N in the files: the notes of the file the cursor is on laid on the
// recording Rip shows
func (a *tuiApp) filesLabel() {
	row, ok := a.files.selected()
	switch {
	case !ok || row.dir || row.odd || !givesNotes(row.name):
		fmt.Fprintf(a.log, "N lays the notes of a .mid, a .jams, a .json or a .txt on the recording Rip shows: %s\n", a.filesLine())
	case a.labelRecording() == nil:
		fmt.Fprintf(a.log, "N lays %s on the recording Rip shows, and it shows none: enter on one opens it there\n", row.name)
	default:
		a.exec("label " + quotePath(filepath.Join(a.files.dir, row.name)) + " of " + a.hearName())
	}
}
