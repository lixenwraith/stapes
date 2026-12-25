package stapes

// The pattern in hand, drawn in the list's place under a line that says where it
// sounds: its tracks on a step grid, or one tonal track as a piano roll. Enter
// places or removes a note and space hears the pattern; i brings the keyboard up,
// where letters are notes until Esc. Every edit issues a command line through
// Execute (set/add/del/take), so a script can make it and dirty tracking is free.

import (
	"cmp"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/color"
	"github.com/lixenwraith/terminal"
	"github.com/lixenwraith/terminal/tui"
)

const gridDefaultVel = 0.8

// chances are the probabilities c walks, 1 being always
var chances = []float64{1, 0.75, 0.5, 0.25}

// editState is the pattern in hand and the grid's cursor over it; the focus says
// whether the grid or the keyboard has the keys
type editState struct {
	name      string
	trk, step int
	roll      bool      // the cursor's tonal track as a piano roll
	pitch     int       // the roll's cursor: octave*len(scale) + degree
	top       int       // the first track row shown, or the roll's highest pitch
	left      int       // the first step shown when the pattern is wider than the view
	rh        int       // rows a track takes, more on a tall screen
	onName    bool      // the cursor is on its track's name, left of the steps
	back      focusArea // where Esc goes from it: the list, or the mix it was opened in
	// what the next note placed takes, carried from the last one touched
	deg, oct, acc, dur int
}

// openEditor takes the document's pattern n in hand, under the keyboard or as
// the grid, closing the one in hand first
func (a *tuiApp) openEditor(n string, tab focusArea) {
	d, ok := a.s.pats.get(n)
	if !ok {
		return
	}
	if !gridSteps(d) {
		fmt.Fprintf(a.log, "%q: steps %d — set %s.steps first\n", n, d.Steps, n)
		return
	}
	if a.ed != nil {
		a.closeEditor()
	}
	a.ed = &editState{name: n, oct: 2, dur: 2}
	a.view, a.focus, a.kind = viewEdit, tab, kindPattern
	a.cursorTo(n)
}

// closeEditor goes back to the list, on the pattern, writing a take being
// recorded into it first
func (a *tuiApp) closeEditor() {
	if a.keys.rec {
		a.finishRecording()
	}
	if d, ok := a.s.pats.get(a.ed.name); ok && !gridSteps(d) { // closed on it by a line
		fmt.Fprintf(a.log, "%q: steps %d — set %s.steps to 1 to %d to open it\n", d.Name, d.Steps, d.Name, audio.MaxPatternLen)
	}
	a.view, a.focus, a.ed, a.fresh = viewList, a.ed.back, nil, ""
}

// editDelete deletes the pattern in hand, asked for twice, and takes it out of
// its slot
func (a *tuiApp) editDelete() {
	ed := a.ed
	if !a.armDelete("pattern:"+ed.name, ed.name, "the pattern, out of its slot too, ^Z brings it back") {
		return
	}
	a.clearSlots(ed.name)
	a.keys.rec, a.keys.take = false, a.keys.take[:0] // a take goes with its pattern
	a.exec("del " + ed.name)
	a.closeEditor()
}

// homeSlot is the slot the editor plays a pattern in: the one it plays in, its
// role's, the first silent one, else slot 2, the free layer; melody_gen's is the
// melody's, the only one the sequencer writes it in
func (a *tuiApp) homeSlot(n string) int {
	if slot := a.slotOf(n); slot >= 0 {
		return slot
	}
	if audio.PatternIDByName(n) == audio.PatternMelodyGen {
		return keysSlot
	}
	if slot := a.roleSlot(n); slot >= 0 {
		return slot
	}
	if i := slices.Index(a.s.slots[:], audio.PatternSilence); i >= 0 {
		return i
	}
	return 2
}

// editorKey takes the keys of the pattern in hand: its own, then the keyboard's
// or the grid's. Esc backs out a level, the keyboard to the grid, a take being
// recorded written first, and the grid to the list. Space hears and edits nothing;
// enter places or removes a note, and at the keyboard starts or writes a take.
func (a *tuiApp) editorKey(ev terminal.Event) {
	d := a.edPat()
	if d == nil { // deleted out from under the editor via :del
		a.closeEditor()
		return
	}
	r := rune(0)
	if ev.Key == terminal.KeyRune {
		r = ev.Rune
	}
	switch {
	case ev.Key == terminal.KeyEscape && a.focus == focusKeys:
		if a.keys.rec {
			a.finishRecording()
		}
		a.focus = focusGrid
	case ev.Key == terminal.KeyEscape:
		a.closeEditor()
	case r == ' ':
		a.editHear()
	case ev.Key == terminal.KeyEnter && a.focus == focusKeys:
		a.toggleRecord(d)
	case isDelete(ev) && a.focus == focusKeys:
		a.dropTakeNote() // the take's, the only thing at the keyboard a delete can mean
	case a.focus == focusKeys:
		a.keysKey(ev)
	case ev.Key == terminal.KeyEnter:
		a.gridToggle(d)
		a.editClamp()
	case r == 'i':
		a.focus = focusKeys
	default:
		a.gridKey(ev, d, r)
	}
}

// editHear is space on the pattern in hand. In the mix it plays with the mix: an
// edit is applied and heard at once, and with none to apply space stops the mix.
// Out of the mix it sounds alone, as on the list.
func (a *tuiApp) editHear() {
	n := a.ed.name
	if !a.inMix(n) {
		a.hearAlone(n)
		return
	}
	edited := a.s.pats.isDirty(n)
	if edited && a.exec("apply "+n) != nil {
		return // an older registered copy must not play as this one; the log says why
	}
	switch playing := a.musicOn(); {
	case !playing && a.s.eng.IsMusicMuted():
		fmt.Fprintln(a.log, "music is muted — :mute none to hear it")
	case !playing:
		a.startMusic()
	case !edited:
		a.stopMusic()
	}
}

// inMix says whether a slot is asked to play the pattern named
func (a *tuiApp) inMix(n string) bool { return a.slotOf(n) >= 0 }

// edPat re-reads the document on every access: edits go through Execute, which
// replaces what a held pointer would show. nil when the pattern was deleted, or
// left with steps no grid lays out, which openEditor refuses.
func (a *tuiApp) edPat() *audio.PatternDef {
	if a.ed == nil {
		return nil
	}
	if d, ok := a.s.pats.get(a.ed.name); ok && gridSteps(d) {
		return d
	}
	return nil
}

func gridSteps(d *audio.PatternDef) bool { return d.Steps > 0 && d.Steps <= audio.MaxPatternLen }

// eventAt finds the event index at (trk, step); -1 when the cell is empty.
func eventAt(d *audio.PatternDef, trk, step int) int {
	if trk < 0 || trk >= len(d.Track) {
		return -1
	}
	for i := range d.Track[trk].Event {
		if d.Track[trk].Event[i].Pos == step {
			return i
		}
	}
	return -1
}

// scaleLen is the degrees an octave of the mirrored key holds
func (a *tuiApp) scaleLen() int { return len(audio.ScaleIntervals(a.s.scale)) }

// pitchOf is an event's place in the roll, its octave and degree as one number
func (a *tuiApp) pitchOf(e audio.StepDef) int { return e.Oct*a.scaleLen() + e.Deg }

// splitPitch is a roll pitch's octave and degree
func (a *tuiApp) splitPitch(p int) (oct, deg int) {
	n := a.scaleLen()
	oct = p / n
	if deg = p - oct*n; deg < 0 {
		deg += n
		oct--
	}
	return oct, deg
}

// pitchEnds are the lowest and highest pitch of the roll a note of a track may take:
// the octaves a step holds, and of a track the chord does not move, MIDI's notes
func (a *tuiApp) pitchEnds(follow bool) (lo, hi int) {
	n := a.scaleLen()
	lo, hi = audio.MinStepOctave*n, audio.MaxStepOctave*n+n-1
	if follow {
		return lo, hi
	}
	midi := func(p int) int {
		oct, deg := a.splitPitch(p)
		return a.s.root + 12*oct + audio.ScaleIntervals(a.s.scale)[deg]
	}
	for lo < hi && midi(lo) < 0 {
		lo++
	}
	for lo < hi && midi(hi) > 127 {
		hi--
	}
	return lo, hi
}

// gridRemove takes away the notes or the hit at idx, the cursor's or the note held
// through it, and says whether any was there
func (a *tuiApp) gridRemove(idx []int) bool {
	for i := len(idx) - 1; i >= 0; i-- { // highest first: a delete shifts the rest
		a.exec(fmt.Sprintf("del %s.track.%d.event.%d", a.ed.name, a.ed.trk, idx[i]))
	}
	return len(idx) > 0
}

// gridDelete is Delete in the grid: the note or the hit under the cursor goes at
// once, a note held through its step as one that starts there. On a step with none
// it is the track that is asked for, and in a pattern with no track the pattern, each
// deleted by a second press.
func (a *tuiApp) gridDelete(d *audio.PatternDef) {
	b := a.ed
	switch at := a.elsewhere(d); {
	case len(d.Track) == 0:
		a.editDelete()
	case a.gridRemove(a.targets(d)), a.gridRemove(a.heldAt(d)):
	case at != "":
		fmt.Fprintf(a.log, "no note here: %s on this step, ↑ ↓ go to it\n", at)
	default:
		tr := &d.Track[b.trk]
		if a.armDelete(fmt.Sprintf("track:%s.%d", b.name, b.trk),
			fmt.Sprintf("track %d, %s with %s", b.trk, tr.Instr, a.trackHolds(tr)), "^Z brings it back") {
			a.exec(fmt.Sprintf("del %s.track.%d", b.name, b.trk))
		}
	}
}

// trackHolds says what a track holds, hits for a drum, notes for a voice
func (a *tuiApp) trackHolds(tr *audio.TrackDef) string {
	if !tonalVoice(tr.Instr) {
		return plural(len(tr.Event), "hit")
	}
	return plural(len(tr.Event), "note")
}

// tonalVoice is whether a track's voice is no drum: a tonal one, or one the session
// lacks, as it has every drum
func tonalVoice(instr string) bool {
	i, ok := audio.InstrumentByName(instr)
	return !ok || !i.IsDrum()
}

// trackName is how the screen names a track: its number, from 0 as in a
// command's path and as the slots count, and its voice
func trackName(i int, tr *audio.TrackDef) string { return fmt.Sprintf("track %d %s", i, tr.Instr) }

// targets are the events the cursor edits: every one starting at its step on its
// track, or in the roll the one at its pitch
func (a *tuiApp) targets(d *audio.PatternDef) []int {
	b := a.ed
	if b.onName || b.trk < 0 || b.trk >= len(d.Track) {
		return nil
	}
	var out []int
	for i, e := range d.Track[b.trk].Event {
		if e.Pos == b.step && (!b.roll || a.pitchOf(e) == b.pitch) {
			out = append(out, i)
		}
	}
	return out
}

// heldAt is the note of the cursor's track that sounds on through its step from an
// earlier one, in the roll the one at its pitch: none for a drum, whose hits are
// drawn on their steps alone
func (a *tuiApp) heldAt(d *audio.PatternDef) []int {
	b := a.ed
	if b.onName || !a.tonalTrack(d) {
		return nil
	}
	at := -1
	for i, e := range d.Track[b.trk].Event {
		if e.Pos < b.step && b.step < e.Pos+e.Dur && (!b.roll || a.pitchOf(e) == b.pitch) && (at < 0 || e.Pos > d.Track[b.trk].Event[at].Pos) {
			at = i
		}
	}
	if at < 0 {
		return nil
	}
	return []int{at}
}

// elsewhere names the notes on the cursor's step at other pitches than the roll's
// cursor, "" for none
func (a *tuiApp) elsewhere(d *audio.PatternDef) string {
	b := a.ed
	if !b.roll || len(a.targets(d)) > 0 {
		return ""
	}
	var names []string
	for _, e := range d.Track[b.trk].Event {
		if e.Pos == b.step {
			names = append(names, a.pitchWord(&d.Track[b.trk], e))
		}
	}
	if len(names) == 0 {
		return ""
	}
	return listOf(names, 3) + map[bool]string{true: " is", false: " are"}[len(names) == 1]
}

func (a *tuiApp) tonalTrack(d *audio.PatternDef) bool {
	return a.ed.trk >= 0 && a.ed.trk < len(d.Track) && tonalVoice(d.Track[a.ed.trk].Instr)
}

// trackKeys edit the cursor's track, and noteKeys what is at its step
const trackKeys, noteKeys = "mtTJKyYf", "+=-1234567890c[],.{}"

func (a *tuiApp) gridKey(ev terminal.Event, d *audio.PatternDef, r rune) {
	b := a.ed
	of := func(keys string) bool { return r != 0 && strings.ContainsRune(keys, r) }
	switch {
	case len(d.Track) == 0 && (of(trackKeys+noteKeys+"r") || ev.Key == terminal.KeyCtrlD):
		fmt.Fprintf(a.log, "%s has no track yet: enter adds the first\n", d.Name)
		return
	case b.onName && of(noteKeys):
		fmt.Fprintf(a.log, "the cursor is on track %d's name: → goes to its steps, and there the key edits a note\n", b.trk)
		return
	}
	// Left of a track's first step is its name, where del deletes the track; any
	// move along the steps leaves it, up and down keep to the names
	wasOn := b.onName
	switch {
	case ev.Key == terminal.KeyUp || r == 'k' || ev.Key == terminal.KeyDown || r == 'j':
	case ev.Key == terminal.KeyLeft || r == 'h' || ev.Key == terminal.KeyRight || r == 'l', isDelete(ev):
	case of(trackKeys), ev.Key == terminal.KeyCtrlD:
	default:
		b.onName = false
	}
	switch {
	case (ev.Key == terminal.KeyLeft || r == 'h') && b.step == 0 && !b.roll && len(d.Track) > 0:
		b.onName = true
	case ev.Key == terminal.KeyLeft || r == 'h':
		b.step--
	case (ev.Key == terminal.KeyRight || r == 'l') && wasOn:
		b.onName = false
	case ev.Key == terminal.KeyRight || r == 'l':
		b.step++
	case r == 'H':
		_, beat := d.Signature().Felt()
		b.step -= beat
	case r == 'L':
		_, beat := d.Signature().Felt()
		b.step += beat
	case ev.Key == terminal.KeyUp || r == 'k':
		if b.roll {
			b.pitch++ // up is higher in the roll
		} else {
			b.trk--
		}
	case ev.Key == terminal.KeyDown || r == 'j':
		if b.roll {
			b.pitch--
		} else {
			b.trk++
		}
	case ev.Key == terminal.KeyPageUp:
		if b.roll {
			b.pitch += a.scaleLen()
		} else {
			b.step -= d.Signature().Steps()
		}
	case ev.Key == terminal.KeyPageDown:
		if b.roll {
			b.pitch -= a.scaleLen()
		} else {
			b.step += d.Signature().Steps()
		}
	case r == 'g' || ev.Key == terminal.KeyHome:
		b.step = 0
	case r == 'G' || ev.Key == terminal.KeyEnd:
		b.step = d.Steps - 1
	case r == '+' || r == '=':
		a.gridEach(d, func(e audio.StepDef) stepEdit {
			return stepEdit{"vel", fmtF(e.Vel), fmtF(min(max(e.Vel+0.1, 0.05), 1))}
		})
	case r == '-':
		a.gridEach(d, func(e audio.StepDef) stepEdit {
			return stepEdit{"vel", fmtF(e.Vel), fmtF(min(max(e.Vel-0.1, 0.05), 1))}
		})
	case r >= '0' && r <= '9':
		v := cmpF(float64(r-'0')/10, 1)
		a.gridEach(d, func(e audio.StepDef) stepEdit { return stepEdit{"vel", fmtF(e.Vel), fmtF(v)} })
	case r == 'c':
		a.gridEach(d, func(e audio.StepDef) stepEdit {
			c := slices.Index(chances, cmpF(e.Prob, 1))
			return stepEdit{"prob", fmtF(cmpF(e.Prob, 1)), fmtF(chances[(c+1)%len(chances)])}
		})
	case r == '[' || r == ']':
		dd := 1
		if r == '[' {
			dd = -1
		}
		if !a.tonalTrack(d) {
			fmt.Fprintln(a.log, "a drum has no pitch or length — T moves the track to a voice")
			break
		}
		a.gridEach(d, func(e audio.StepDef) stepEdit {
			b.dur = min(max(max(e.Dur, 1)+dd, 1), audio.MaxPatternLen)
			return stepEdit{"dur", strconv.Itoa(max(e.Dur, 1)), strconv.Itoa(b.dur)}
		})
	case r == ',':
		a.gridShift(d, -1)
	case r == '.':
		a.gridShift(d, 1)
	case r == '{':
		a.gridShift(d, -a.scaleLen())
	case r == '}':
		a.gridShift(d, a.scaleLen())
	case r == 't':
		a.gridCycleInstr(d, false)
	case r == 'T':
		a.gridCycleInstr(d, true)
	case r == 'f' && !a.tonalTrack(d) && !d.Track[b.trk].FollowChord:
		fmt.Fprintln(a.log, "a drum has no pitch for the chord to move — T moves the track to a voice")
	case r == 'f':
		a.exec(fmt.Sprintf("set %s.track.%d.follow_chord %t", b.name, b.trk, !d.Track[b.trk].FollowChord))
	case r == 'a':
		a.addTrack(d)
	case r == 'J' || r == 'K':
		to := b.trk + 1
		if r == 'K' {
			to = b.trk - 1
		}
		if to >= 0 && to < len(d.Track) && a.exec(fmt.Sprintf("mv %s.track.%d %d", b.name, b.trk, to)) == nil {
			b.trk = to
		}
	case r == 'y' || r == 'Y':
		at := slices.IndexFunc(a.yank, func(y yanked) bool { return y.pat == b.name && y.n == b.trk })
		if r == 'Y' && at >= 0 {
			a.yank = slices.Delete(a.yank, at, at+1)
		} else {
			if r == 'y' {
				a.yank = nil
			}
			t := d.Track[b.trk]
			t.Event = slices.Clone(t.Event)
			a.yank = append(a.yank, yanked{b.name, b.trk, t})
		}
		fmt.Fprintf(a.log, "the yank holds %d track(s): p pastes them into a pattern open here, p in the list makes a new one of them\n", len(a.yank))
	case r == 'p':
		if src, ok := a.yankPaths(); ok {
			a.gridMix(d, src, len(a.yank))
		}
	case isDelete(ev):
		a.gridDelete(d)
	case ev.Key == terminal.KeyCtrlD:
		a.gridMix(d, fmt.Sprintf("%s.track.%d", b.name, b.trk), 1)
	case r == 's':
		a.promptSteps(strconv.Itoa(d.Steps))
	case r == 'm':
		switch slot := a.slotOf(b.name); {
		case slot < 0:
			fmt.Fprintf(a.log, "%s is not in the mix — enter on the list puts it in\n", b.name)
		case !tracksAlike(d, audio.GetPattern(audio.PatternIDByName(b.name))): // a track moved, came or went since
			fmt.Fprintf(a.log, "the mix plays %s with its tracks as they were: space applies the edit, and then m mutes track %d\n", b.name, b.trk)
		default:
			a.toggleTrack(slot, b.trk, false)
		}
	case r == 'r':
		if !b.roll && !a.tonalTrack(d) {
			fmt.Fprintln(a.log, "the piano roll shows a tonal track — T moves this one to a voice")
			break
		}
		b.roll = !b.roll
		if b.roll {
			a.rollIn(d)
		}
	}
	a.editClamp()
}

// rollIn turns the roll to its track's notes, those in the middle
func (a *tuiApp) rollIn(d *audio.PatternDef) {
	b := a.ed
	b.pitch = a.rollStart(d)
	lo, hi := a.pitchSpan(d)
	b.top = hi + (a.gridRows(d)-(hi-lo+1))/2
}

// gridMix adds n tracks to the pattern through mix, which puts them last, the cursor
// on the last of them
func (a *tuiApp) gridMix(d *audio.PatternDef, src string, n int) {
	if a.fullOf(d, n) || a.exec(fmt.Sprintf("mix %s %s", src, a.ed.name)) != nil {
		return
	}
	if d2 := a.edPat(); d2 != nil {
		a.ed.trk = len(d2.Track) - 1
	}
}

// gridFollow puts the grid's cursor where undo or redo changed the pattern in hand,
// was being it before: on the track it was on where that moved, on one that came
// back, or on the note of its track that did
func (a *tuiApp) gridFollow(was *audio.PatternDef) {
	b, d := a.ed, a.edPat()
	if b == nil || d == nil || was == nil || was.Name != d.Name || b.trk >= len(d.Track) || b.trk >= len(was.Track) {
		return
	}
	mine := was.Track[b.trk]
	is := func(t audio.TrackDef) bool { return sameTrack(t, mine) }
	came := func(t audio.TrackDef) bool {
		return !slices.ContainsFunc(was.Track, func(o audio.TrackDef) bool { return sameTrack(t, o) })
	}
	switch at := slices.IndexFunc(d.Track, is); {
	case is(d.Track[b.trk]):
	case len(d.Track) > len(was.Track):
		b.trk = max(slices.IndexFunc(d.Track, came), 0)
	case at >= 0:
		b.trk = at
	default:
		for _, e := range d.Track[b.trk].Event {
			if !slices.Contains(mine.Event, e) {
				b.step, b.pitch = e.Pos, a.pitchOf(e)
				break
			}
		}
	}
	a.editClamp()
}

// fullOf is whether a pattern has no room for more tracks, which it then says
func (a *tuiApp) fullOf(d *audio.PatternDef, more int) bool {
	if len(d.Track)+more <= audio.MaxPatternTracks {
		return false
	}
	fmt.Fprintf(a.log, "%s holds %d tracks and a pattern at most %d: there is no room for %d more\n", d.Name, len(d.Track), audio.MaxPatternTracks, more)
	return true
}

// tracksAlike is whether a registered pattern's tracks are the document's in their
// order, a voice each, so that a track's number names the same one in both
func tracksAlike(d *audio.PatternDef, p *audio.Pattern) bool {
	return p != nil && slices.EqualFunc(d.Track, p.Tracks, func(t audio.TrackDef, q audio.Track) bool { return t.Instr == audio.InstrumentName(q.Instr) })
}

// editClamp keeps the cursor on the pattern after a key moved it or an edit
// changed the pattern, and leaves the roll when its track stops being tonal
func (a *tuiApp) editClamp() {
	b := a.ed
	if b == nil {
		return
	}
	d := a.edPat()
	if d == nil {
		a.closeEditor()
		return
	}
	b.trk = min(max(b.trk, 0), max(len(d.Track)-1, 0))
	b.step = min(max(b.step, 0), max(d.Steps-1, 0))
	if b.roll && !a.tonalTrack(d) {
		b.roll = false
	}
	if b.roll {
		lo, hi := a.pitchEnds(d.Track[b.trk].FollowChord)
		b.pitch = min(max(b.pitch, lo), hi)
	}
	if b.roll || len(d.Track) == 0 {
		b.onName = false
	}
}

// rollStart is the pitch the roll opens on: the cursor step's note, else the
// track's lowest, else the second octave's root, where the shipped lines sit
func (a *tuiApp) rollStart(d *audio.PatternDef) int {
	b := a.ed
	evs := d.Track[b.trk].Event
	for _, e := range evs {
		if e.Pos == b.step {
			return a.pitchOf(e)
		}
	}
	if len(evs) > 0 {
		lo := a.pitchOf(evs[0])
		for _, e := range evs {
			lo = min(lo, a.pitchOf(e))
		}
		return lo
	}
	return 2 * a.scaleLen()
}

// addTrack adds a track of the voice in hand, a kick's in a pattern with none,
// and moves the cursor to it
func (a *tuiApp) addTrack(d *audio.PatternDef) {
	b := a.ed
	instr := "kick"
	if len(d.Track) > 0 {
		instr = d.Track[b.trk].Instr // a new lane layers the voice in hand
	}
	if a.fullOf(d, 1) || a.exec(fmt.Sprintf("add %s.track", b.name)) != nil {
		return
	}
	if d2 := a.edPat(); d2 != nil {
		ti := len(d2.Track) - 1
		// A zero TrackDef has no instrument and cannot validate; seed it.
		a.exec(fmt.Sprintf("set %s.track.%d.instr %s", b.name, ti, quoteValue(instr)))
		b.trk = ti
	}
}

// gridToggle adds a hit or note at the cursor, or removes what is there; in a
// pattern with no track yet it adds the first
func (a *tuiApp) gridToggle(d *audio.PatternDef) {
	b := a.ed
	if len(d.Track) == 0 {
		a.addTrack(d)
		return
	}
	if b.onName {
		fmt.Fprintf(a.log, "enter places a note on a step: → goes to track %d's steps\n", b.trk)
		return
	}
	if a.gridRemove(a.targets(d)) {
		return
	}
	tonal, next := a.tonalTrack(d), a.nextNote(d)
	if tonal {
		b.deg, b.oct, b.acc, b.dur = next.Deg, next.Oct, next.Acc, next.Dur
	}
	base := fmt.Sprintf("%s.track.%d.event", b.name, b.trk)
	i := len(d.Track[b.trk].Event) // the index add appends at
	if a.exec("add "+base) != nil {
		return
	}
	a.exec(fmt.Sprintf("set %s.%d.pos %d", base, i, b.step))
	a.exec(fmt.Sprintf("set %s.%d.vel %s", base, i, fmtF(next.Vel)))
	if !tonal {
		return
	}
	for _, f := range []struct {
		key string
		v   int
	}{{"deg", b.deg}, {"oct", b.oct}, {"acc", b.acc}, {"dur", b.dur}} {
		if f.v != 0 {
			a.exec(fmt.Sprintf("set %s.%d.%s %d", base, i, f.key, f.v))
		}
	}
}

// nextNote is the note enter places at the cursor of a track with one: the roll's
// pitch, or in the grid the line's last note before it gone on from, its pitch,
// length and velocity, else the last one touched
func (a *tuiApp) nextNote(d *audio.PatternDef) audio.StepDef {
	b := a.ed
	e := audio.StepDef{Pos: b.step, Vel: gridDefaultVel, Deg: b.deg, Oct: b.oct, Acc: b.acc, Dur: b.dur}
	switch prev := lastBefore(d.Track[b.trk].Event, b.step); {
	case !a.tonalTrack(d):
		e.Deg, e.Oct, e.Acc, e.Dur = 0, 0, 0, 0
	case b.roll:
		e.Oct, e.Deg = a.splitPitch(b.pitch)
		e.Acc = 0
	case prev != nil:
		e.Deg, e.Oct, e.Acc, e.Dur, e.Vel = prev.Deg, prev.Oct, prev.Acc, max(prev.Dur, 1), prev.Vel
	}
	return e
}

// lastBefore is the note sounding last before step, nil when none does
func lastBefore(evs []audio.StepDef, step int) *audio.StepDef {
	var last *audio.StepDef
	for i := range evs {
		if e := &evs[i]; e.Pos < step && (last == nil || e.Pos > last.Pos) {
			last = e
		}
	}
	return last
}

// stepEdit is a note's or a hit's field as a key finds it and as it leaves it
type stepEdit struct{ key, was, to string }

// gridEach edits every note or hit at the cursor as edit says. One the key would
// leave as it is is said to be, with nothing set: a set marks the pattern edited.
func (a *tuiApp) gridEach(d *audio.PatternDef, edit func(audio.StepDef) stepEdit) {
	b := a.ed
	idx := a.targets(d)
	if len(idx) == 0 {
		a.sayNoNote(d)
		return
	}
	for _, i := range idx {
		if e := edit(d.Track[b.trk].Event[i]); e.was != e.to {
			a.exec(fmt.Sprintf("set %s.track.%d.event.%d.%s %s", b.name, b.trk, i, e.key, e.to))
		} else {
			fmt.Fprintf(a.log, "%s is %s already\n", e.key, e.to)
		}
	}
}

// sayNoNote says why a key that edits a note did nothing: its step holds none
func (a *tuiApp) sayNoNote(d *audio.PatternDef) {
	if at := a.elsewhere(d); at != "" {
		fmt.Fprintf(a.log, "no note here: %s on this step, ↑ ↓ go to it\n", at)
		return
	}
	what := "hit"
	if a.tonalTrack(d) {
		what = "note"
	}
	fmt.Fprintf(a.log, "no %s starts at step %d of track %d: enter places one\n", what, a.ed.step+1, a.ed.trk)
}

// gridShift moves the notes at the cursor by dp degrees, carrying across octaves,
// and the roll's cursor with them; past the pitches a step may take none moves
func (a *tuiApp) gridShift(d *audio.PatternDef, dp int) {
	b := a.ed
	if !a.tonalTrack(d) {
		fmt.Fprintln(a.log, "a drum has no pitch — T moves the track to a voice")
		return
	}
	idx, evs := a.targets(d), d.Track[b.trk].Event
	if len(idx) == 0 {
		a.sayNoNote(d)
		return
	}
	lo, hi := a.pitchEnds(d.Track[b.trk].FollowChord)
	for _, i := range idx {
		if p := a.pitchOf(evs[i]) + dp; p < lo || p > hi {
			fmt.Fprintf(a.log, "%s stays: a note goes from %s to %s here\n", a.pitchWord(&d.Track[b.trk], evs[i]), a.pitchAt(d, lo), a.pitchAt(d, hi))
			return
		}
	}
	for _, i := range idx {
		oct, deg := a.splitPitch(a.pitchOf(evs[i]) + dp)
		base, was := fmt.Sprintf("%s.track.%d.event.%d", b.name, b.trk, i), evs[i]
		if oct != was.Oct {
			a.exec(fmt.Sprintf("set %s.oct %d", base, oct))
		}
		if deg != was.Deg {
			a.exec(fmt.Sprintf("set %s.deg %d", base, deg))
		}
		b.oct, b.deg = oct, deg
	}
	if b.roll {
		b.pitch += dp
	}
}

// pitchAt names a pitch of the roll as the cursor's track sounds it
func (a *tuiApp) pitchAt(d *audio.PatternDef, p int) string {
	oct, deg := a.splitPitch(p)
	return a.pitchWord(&d.Track[a.ed.trk], audio.StepDef{Oct: oct, Deg: deg})
}

// gridCycleInstr moves the track to the next voice of its family, drums among
// drums and tonal voices among themselves, or with other to the other family. A
// voice the session lacks goes to the tonal ones' first.
func (a *tuiApp) gridCycleInstr(d *audio.PatternDef, other bool) {
	b := a.ed
	instr := d.Track[b.trk].Instr
	fam := audio.TonalInstruments()
	if tonalVoice(instr) == other {
		fam = instrFamily(audio.InstrKick)
	}
	// from the one after its own, or the first of a family it is not of
	at := slices.IndexFunc(fam, func(v audio.InstrumentType) bool { return audio.InstrumentName(v) == instr })
	a.exec(fmt.Sprintf("set %s.track.%d.instr %s", b.name, b.trk, voiceArg(fam[(at+1)%len(fam)])))
}

// promptSteps asks for the pattern's length; a shorter one drops the events past it,
// which the row over the line and the last thing said say
func (a *tuiApp) promptSteps(offer string) {
	name := a.ed.name
	a.openPrompt("steps, 1 to "+strconv.Itoa(audio.MaxPatternLen)+": ", offer, func(v string) {
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 || n > audio.MaxPatternLen {
			fmt.Fprintf(a.log, "error: steps %q: want 1 to %d\n", v, audio.MaxPatternLen)
			a.promptSteps(v)
			a.promptHint = "" // the refusal is said over the line
			return
		}
		cur := a.edPat()
		if cur == nil || cur.Steps == n {
			return
		}
		cut := 0
		for t := range cur.Track {
			for i := len(cur.Track[t].Event) - 1; i >= 0; i-- {
				if cur.Track[t].Event[i].Pos >= n {
					a.exec(fmt.Sprintf("del %s.track.%d.event.%d", name, t, i))
					cut++
				}
			}
		}
		a.exec(fmt.Sprintf("set %s.steps %d", name, n))
		if cut > 0 {
			fmt.Fprintf(a.log, "%s is %s long, and %s past its end went with the rest · ^Z brings them back\n", name, stepsWord(n), plural(cut, "note"))
		}
		a.editClamp()
	})
	a.promptHint = name + "'s length · a shorter one deletes the notes past its end"
}

// editPlay applies the pattern and plays it in its slot, starting the transport: a
// take is recorded against it, its home slot lent to one that is out of the mix.
// False where apply refuses it, as an older registered copy must not play as this
// one; the log says why.
func (a *tuiApp) editPlay() bool {
	n := a.ed.name
	if a.exec("apply "+n) != nil {
		return false
	}
	switch slot := a.homeSlot(n); {
	case a.s.song != nil && a.musicOn(): // it fills the slots bar by bar, and the take is played against it
	case a.slotOf(n) != slot:
		al := a.s.alone
		a.keys.lent = &lentSlot{slot: slot, held: patName(a.s.slots[slot]), ours: a.s.pats.has(patName(a.s.slots[slot])), tracks: a.s.tracks[slot], ran: a.musicOn() || al != nil && al.resume}
		a.placeInSlot(slot, n)
	case !a.musicOn():
		a.startMusic()
	}
	return true
}

// gridBar is the grid's keys as the frame shows them, the roll's when a tonal
// track is one: those that work where the cursor is
func (a *tuiApp) gridBar() []keyHelp {
	d := a.edPat()
	enter, del := keyHelp{"enter", "place"}, keyHelp{"del", "delete"}
	switch {
	case d == nil:
		return nil
	case len(d.Track) == 0:
		return []keyHelp{{"enter", "add a track"}, {"i", "keyboard"}, {"space", "hear"}, {"s", "steps"}, {"p", "paste"}, {"del del", "delete the pattern"},
			{"^Z", "undo"}, {"^Y", "redo"}}
	case a.ed.onName:
		return []keyHelp{{"↑↓", "track"}, {"→", "steps"}, {"space", "hear"}, {"del del", "delete track"}, {"^D", "duplicate"}, {"t T", "voice"}, {"m", "mute"},
			{"J K", "move it"}, {"y/p", "yank/paste"}, {"a", "track"}, {"^Z", "undo"}, {"s", "steps"}, {"^Y", "redo"}}
	case len(a.targets(d)) > 0:
		enter.what = "remove"
	}
	if a.ed.roll {
		return []keyHelp{{"←→", "step"}, {"↑↓", "pitch"}, enter, {"space", "hear"}, {", .", "shift"}, {"i", "keyboard"},
			{"^Z", "undo"}, del, {"- =", "velocity"}, {"[ ]", "length"}, {"r", "grid"}, {"c", "chance"}, {"^Y", "redo"}}
	}
	keys := []keyHelp{{"↑↓", "track"}, {"←→", "step"}, enter, {"space", "hear"}, {", .", "pitch"}, {"i", "keyboard"},
		{"^Z", "undo"}, del, {"- =", "velocity"}, {"[ ]", "length"}, {"t T", "voice"}, {"a", "track"}, {"r", "roll"},
		{"s", "steps"}, {"m", "mute"}, {"^D", "duplicate"}, {"y/p", "yank/paste"}, {"c", "chance"}, {"^Y", "redo"}}
	if !a.tonalTrack(d) { // a drum has neither pitch nor length nor roll
		keys = slices.DeleteFunc(keys, func(k keyHelp) bool { return k.keys == ", ." || k.keys == "[ ]" || k.keys == "r" })
	}
	return keys
}

// gridFit is how a pattern's steps lie across a width: cw cells a step and a
// gap before each beat, or, when even one cell a step is too wide, a window of
// whole bars from first, of whole beats where not one bar fits; a bar and a beat
// are the pattern's meter's, the beat the one the bar is felt in, 6/8's dotted
// quarter
type gridFit struct{ cw, first, count, bar, beat int }

// gridSpan is the columns n steps take at cw cells a step, a gap every beat steps
func gridSpan(n, cw, beat int) int { return n*cw + max((n-1)/beat, 0) }

func fitGrid(steps, w, cursor, left int, m audio.Meter) gridFit {
	bar := m.Steps()
	_, beat := m.Felt()
	for cw := 8; cw >= 1; cw-- {
		if gridSpan(steps, cw, beat) <= w {
			return gridFit{cw: cw, count: steps, bar: bar, beat: beat}
		}
	}
	unit := bar
	if gridSpan(bar, 1, beat) > w {
		unit = beat
	}
	n := max((w+1)/(gridSpan(unit, 1, beat)+1), 1)
	count := n * unit
	first := left - left%unit
	if cursor < first || cursor >= first+count {
		first = cursor - cursor%unit - (n-1)*unit/2
	}
	last := (max(steps-count, 0) + unit - 1) / unit * unit // the last window starts on a bar too
	first = min(max(first-first%unit, 0), last)
	return gridFit{cw: 1, first: first, count: min(count, steps-first), bar: bar, beat: beat}
}

// x is the column of a step, -1 when it lies outside the window
func (g gridFit) x(step int) int {
	if step < g.first || step >= g.first+g.count {
		return -1
	}
	s := step - g.first
	return s*g.cw + s/g.beat
}

// gridLabW is the least width of the grid's column of track names, the cursor's
// marked, and the width of the roll's pitches; gridLabMost is the names' most
const gridLabW, gridLabMost = 10, 20

// gridLab is the width of the grid's names over w cells: what the longest takes, as
// far as the steps keep the cells they have beside the least
func (a *tuiApp) gridLab(d *audio.PatternDef, w int) int {
	b := a.ed
	lab := gridLabW
	for i := range d.Track {
		if !b.roll || i == b.trk { // the roll names its own alone
			lab = max(lab, columns(a.trackLabel(d, i))+3)
		}
	}
	fit := func(lab int) gridFit { return fitGrid(d.Steps, w-lab, b.step, b.left, d.Signature()) }
	least := fit(gridLabW)
	for lab = min(lab, gridLabMost); lab > gridLabW; lab-- {
		if g := fit(lab); g.cw == least.cw && g.count >= least.count {
			break
		}
	}
	return lab
}

// trackLabel names a track of a pattern in a column: its number, its voice, and ~
// where it follows the chord
func (a *tuiApp) trackLabel(d *audio.PatternDef, i int) string {
	tr := &d.Track[i]
	lab := strconv.Itoa(i) + " " + a.voiceWord(tr.Instr, d.Name)
	if tr.FollowChord {
		lab += "~"
	}
	return lab
}

// voiceWord is a voice's name beside a pattern: a rip's own voice in the rip's
// pattern without the rip's name, which its tracks all share, and anywhere without the
// word all of a rip's end on
func (a *tuiApp) voiceWord(instr, pattern string) string {
	if of, ok := strings.CutPrefix(instr, a.s.ripOf(pattern)+"_"); ok && of != "" {
		instr = of
	}
	return cmp.Or(strings.TrimSuffix(instr, "_voice"), instr)
}

// gridRows is the rows the grid or the roll wants: every track, or the notes'
// span of pitches with an octave's headroom, at least two octaves
func (a *tuiApp) gridRows(d *audio.PatternDef) int {
	if !a.ed.roll {
		return min(max(len(d.Track), 3), 32)
	}
	n := a.scaleLen()
	lo, hi := a.pitchSpan(d)
	return min(max(hi-lo+1+n, 2*n+1), 3*n+1)
}

// pitchSpan is the lowest and highest pitch of the roll's track, the cursor's
// pitch alone when it is empty
func (a *tuiApp) pitchSpan(d *audio.PatternDef) (lo, hi int) {
	lo, hi = a.ed.pitch, a.ed.pitch
	for _, e := range d.Track[a.ed.trk].Event {
		lo, hi = min(lo, a.pitchOf(e)), max(hi, a.pitchOf(e))
	}
	return lo, hi
}

// gridViewH is the height the grid wants: the ruler, the grid or roll, and the
// line that spells out what lies under the cursor
func (a *tuiApp) gridViewH(d *audio.PatternDef) int { return 1 + a.gridRows(d)*a.ed.rh + 1 }

// renderEditor draws the pattern in hand in the list's place: the line that says
// what it is and where it sounds, then its grid, the keyboard under it while that has
// the keys, and the mix beneath where it fits
func (a *tuiApp) renderEditor(r tui.Region) {
	b, d := a.ed, a.edPat()
	if b == nil || d == nil { // deleted out from under the editor via :del
		a.closeEditor()
		a.renderSynth(r)
		return
	}
	a.editClamp() // an edit made or undone anywhere may have taken what the cursor was on
	a.editRule(r.Sub(1, 0, r.W-2, 1), d)
	body := r.Sub(0, 1, r.W, r.H-1)
	inner := func(want int) tui.Region {
		top := a.stackBelow(body, want)
		return top.Sub(1, 0, top.W-2, top.H)
	}
	// A track's rows grow with its cells, to half a cell's width, on a screen tall
	// enough that the view still takes no more than half the body
	lab, play := a.gridLab(d, r.W-2), a.playStep()
	at := b.step
	if play >= 0 && a.focus == focusKeys { // a take is played where the playhead is
		at = play
	}
	g := fitGrid(d.Steps, r.W-2-lab, at, b.left, d.Signature())
	b.rh = 1
	if !b.roll && len(d.Track) > 0 {
		b.rh = min(3, max(g.cw/2, 1), max((r.H/2-3)/len(d.Track), 1))
	}
	if a.focus != focusKeys {
		a.renderGrid(inner(a.gridViewH(d)), d, g, lab, play)
		return
	}
	least, most := a.keysViewH(r.W-2, d)
	for b.rh > 1 && a.gridViewH(d)-1 > body.H-least {
		b.rh--
	}
	gridH := min(a.gridViewH(d)-1, body.H-least) // its last line is the cursor's, which the keyboard has none of
	if gridH < min(1+a.gridRows(d), 3) {         // less than the ruler and two tracks: the keyboard alone
		a.renderKeys(inner(most), d)
		return
	}
	gap := min(max(body.H-gridH-most, 0), 1)
	top := inner(gridH + gap + most)
	a.renderGrid(top.Sub(0, 0, top.W, gridH+1), d, g, lab, play)
	a.renderKeys(top.Sub(0, gridH+gap, top.W, top.H-gridH-gap), d)
}

// playStep is the step the pattern in hand plays, in what the mix plays, which an edit
// not applied may have left at another length; -1 where it does not
func (a *tuiApp) playStep() int {
	if slot := a.slotOf(a.ed.name); slot >= 0 && a.sig.running && !a.waits(slot) {
		if p := audio.GetPattern(a.sig.slots[slot]); p != nil && p.Steps > 0 {
			return a.sig.step % p.Steps
		}
	}
	return -1
}

// editRule is the line over the pattern in hand: its name, whether n just made
// it, its role and length, where it sounds and what the game draws it by, and at
// the right end whether the registry lacks its edits
func (a *tuiApp) editRule(r tui.Region, d *audio.PatternDef) {
	th := &a.theme
	var parts []string
	if a.fresh == d.Name {
		parts = append(parts, "new")
	}
	if d.Role != "" {
		parts = append(parts, d.Role)
	}
	parts = append(parts, lengthWord(d.Steps, d.Signature()))
	if slot := a.slotOf(d.Name); slot >= 0 {
		where := fmt.Sprintf("in the mix, slot %d", slot)
		if a.waits(slot) {
			where += " from its bar line"
		}
		if a.sig.muted[slot] {
			where += ", muted"
		}
		parts = append(parts, where)
	} else {
		where := "not in the mix"
		if id := audio.PatternIDByName(d.Name); a.sig.running && id != audio.PatternSilence && slices.Contains(a.sig.slots[:], id) {
			where = fmt.Sprintf("out of slot %d at its bar line", slices.Index(a.sig.slots[:], id))
		}
		parts = append(parts, where)
	}
	if len(d.Groups) > 0 {
		parts = append(parts, strings.Join(d.Groups, "+"))
	}
	if d.Motif != "" {
		parts = append(parts, "motif "+d.Motif)
	}
	parts = append(parts, d.Tiers...)
	w := r.W
	if a.s.pats.isDirty(d.Name) {
		mark := "● not applied"
		r.TextRight(0, mark, th.Warning, th.Bg, terminal.AttrNone)
		w -= columns(mark) + 1
	}
	name := fitEnd(d.Name, w)
	r.Text(0, 0, name, th.HeaderFg, th.Bg, terminal.AttrBold)
	x := columns(name)
	r.Text(x, 0, fitParts(" · "+strings.Join(parts, " · "), max(w-x, 0)), th.HintFg, th.Bg, terminal.AttrNone)
}

// renderGrid draws the grid: the ruler, the tracks or the roll of one, named beside
// the ruler, and the line that spells out what lies under the cursor. Over the
// keyboard it has no cursor.
func (a *tuiApp) renderGrid(c tui.Region, d *audio.PatternDef, g gridFit, lab, play int) {
	b, th := a.ed, &a.theme
	b.left = g.first
	rows := min(a.gridRows(d)*b.rh, max(c.H-2, 0))
	body := c.Sub(0, 1, c.W, rows)
	switch {
	case len(d.Track) == 0 && a.focus == focusKeys:
		body.Text(2, 0, "no tracks yet — a take makes one", th.HintFg, th.Bg, terminal.AttrNone)
	case len(d.Track) == 0:
		body.Text(2, 0, "no tracks yet — enter adds the first", th.HintFg, th.Bg, terminal.AttrNone)
	case b.roll:
		c.Text(2, 0, fitName(a.trackLabel(d, b.trk), lab-3), th.HeaderFg, th.Bg, terminal.AttrBold)
		a.drawRoll(body, d, g, lab, play)
	default:
		a.drawGrid(body, d, g, lab, play, b.rh)
		names := "tracks"
		if above, below := b.top, len(d.Track)-b.top-max(rows/b.rh, 1); above > 0 || below > 0 { // those out of the window counted
			names = fmt.Sprintf("↑%d ↓%d", above, max(below, 0))
		}
		c.Text(2, 0, names, th.HintFg, th.Bg, terminal.AttrNone)
	}
	a.drawRuler(c.Sub(lab, 0, c.W-lab, 1), g, play)
	if a.focus != focusKeys {
		a.drawCursorLine(c.Sub(0, 1+rows, c.W, 1), d)
	}
}

// lengthWord is a pattern's length in bars of meter m, named when not 4/4, or
// in steps when not whole bars
func lengthWord(steps int, m audio.Meter) string {
	of := ""
	if m.Doc() != "" {
		of = " of " + m.String()
	}
	switch bars := steps / m.Steps(); {
	case steps%m.Steps() != 0 || bars == 0:
		return stepsWord(steps)
	case bars == 1:
		return "1 bar" + of
	default:
		return fmt.Sprintf("%d bars%s", bars, of)
	}
}

// drawRuler numbers the bars and marks the beats over the steps shown
func (a *tuiApp) drawRuler(r tui.Region, g gridFit, play int) {
	th := &a.theme
	for s := g.first; s < g.first+g.count; s++ {
		x := g.x(s)
		ch, fg := ' ', th.Unselected
		switch {
		case s%g.bar == 0:
			label := strconv.Itoa(s/g.bar + 1)
			r.Text(x, 0, label, th.HeaderFg, th.Bg, terminal.AttrBold)
			continue
		case s%g.beat == 0:
			ch = '·'
		}
		if s == play {
			ch, fg = '▾', th.Selected
		}
		r.Cell(x, 0, ch, fg, th.Bg, terminal.AttrNone)
	}
}

// cellBg is the background of a step's cells: the cursor, the playhead, or none
func (a *tuiApp) cellBg(cursor bool, s, play int) color.RGB {
	switch {
	case cursor:
		return a.theme.CursorBg
	case s == play:
		return a.theme.FocusBg
	}
	return a.theme.Bg
}

// drawGrid draws each track over rh rows, the cursor's marked, and a silent one's
// with a ×: a drum's hits as velocity meters, a tonal note as its name (+ for a
// chord) with its length drawn on, a chance under 1 dimmed
func (a *tuiApp) drawGrid(r tui.Region, d *audio.PatternDef, g gridFit, labW, play, rh int) {
	b := a.ed
	th := &a.theme
	vis := max(r.H/rh, 1)
	if b.trk < b.top {
		b.top = b.trk
	}
	if b.trk >= b.top+vis {
		b.top = b.trk - vis + 1
	}
	b.top = min(max(b.top, 0), max(len(d.Track)-vis, 0))
	mid, cur := rh/2, b.trk
	if a.focus == focusKeys {
		cur = -1
	}
	var held trackMutes // of the slot the pattern plays in
	if slot := a.slotOf(b.name); slot >= 0 && tracksAlike(d, audio.GetPattern(audio.PatternIDByName(b.name))) {
		held = a.sig.tracks[slot]
	}
	for row := 0; row < vis && b.top+row < len(d.Track); row++ {
		ti := b.top + row
		y := row * rh
		tr := &d.Track[ti]
		drum := !tonalVoice(tr.Instr)
		mark, silent, labFg, labBg := " ", " ", th.HintFg, th.Bg
		if ti == cur {
			mark, labFg = "›", th.HeaderFg
		}
		if !held.sounds(ti) {
			silent, labFg = "×", th.Unselected
		}
		lab := mark + silent + fitName(a.trackLabel(d, ti), labW-3)
		if ti == cur && b.onName {
			labBg, lab = th.CursorBg, tui.PadRight(lab, labW-1)
		}
		r.Text(0, y+mid, lab, labFg, labBg, terminal.AttrNone)

		held := make([]int, d.Steps) // steps a note started earlier still sounds
		starts := make([]bool, d.Steps)
		for _, e := range tr.Event {
			if e.Pos >= 0 && e.Pos < d.Steps {
				starts[e.Pos] = true
			}
			for s := max(e.Pos+1, 0); s < e.Pos+max(e.Dur, 1) && s < d.Steps; s++ {
				held[s]++
			}
		}
		type spill struct {
			s int
			stepCell
		}
		var spills []spill
		for s := g.first; s < g.first+g.count; s++ {
			var at []audio.StepDef
			for _, e := range tr.Event {
				if e.Pos == s {
					at = append(at, e)
				}
			}
			// A note's name has its step and the ones it holds, short of the next beat
			room := g.cw
			for t := s + 1; len(at) > 0 && t < g.first+g.count && t%g.beat != 0 && held[t] > 0 && !starts[t]; t++ {
				room += g.cw
			}
			c := a.gridCell(at, held[s] > 0, drum, tr.FollowChord, s%g.beat == 0, g.cw, room)
			cursor := ti == cur && s == b.step
			bg := a.cellBg(cursor, s, play)
			if cursor && c.vel > 0 { // a full hit leaves its background unseen
				c.fg = th.Selected
			}
			x := labW + g.x(s)
			pad := max(g.cw-1, 1) // a hit leaves its step's last cell as a gap
			for j := range rh {
				text := []rune(tui.PadRight("", g.cw))
				switch {
				case c.vel > 0:
					for i := range pad {
						text[i] = meterGlyph(c.vel, rh, rh-1-j)
					}
				case j == mid:
					text = []rune(tui.PadRight(c.text, g.cw))
				}
				for i, ch := range text[:g.cw] {
					r.Cell(x+i, y+j, ch, c.fg, bg, terminal.AttrNone)
				}
			}
			if columns(c.text) > g.cw {
				spills = append(spills, spill{s, c})
			}
		}
		// A name longer than its step runs on over the steps its note holds, which
		// are drawn by then
		for _, sp := range spills {
			for i, ch := range []rune(sp.text)[g.cw:] {
				over := sp.s + 1 + i/g.cw
				r.Cell(labW+g.x(over)+i%g.cw, y+mid, ch, sp.fg, a.cellBg(ti == cur && over == b.step, over, play), terminal.AttrNone)
			}
		}
	}
}

// stepCell is what a step of a track draws: a hit's velocity, else a note's
// name, a sustain's line or a rest's dot
type stepCell struct {
	vel  float64
	text string
	fg   color.RGB
}

// gridCell is a step's cell of a track, cw wide, its rest's dot lit on a beat. A
// note says its name in the room cells it has, or its degree on a track that
// follows the chord, where the chord sets the pitch.
func (a *tuiApp) gridCell(at []audio.StepDef, held, drum, follow, beat bool, cw, room int) stepCell {
	th := &a.theme
	if len(at) == 0 {
		switch {
		case held && !drum:
			return stepCell{text: strings.Repeat("─", cw), fg: th.HintFg}
		case beat:
			return stepCell{text: "·", fg: th.HintFg}
		}
		return stepCell{text: "·", fg: th.Unselected}
	}
	vel, chance, fill := 0.0, 1.0, cw-1
	for _, e := range at {
		vel = max(vel, e.Vel)
		chance = min(chance, cmpF(e.Prob, 1))
		if e.Dur > 1 {
			fill = cw // a held note's line runs into the next step
		}
	}
	fg := th.Fg
	if vel >= 0.75 {
		fg = th.HeaderFg
	}
	if chance < 1 {
		fg = th.HintFg
	}
	if drum {
		return stepCell{vel: max(vel, 0.01), fg: fg}
	}
	lo := at[0]
	for _, e := range at {
		if a.pitchOf(e) < a.pitchOf(lo) {
			lo = e
		}
	}
	text := noteLabel(a.s.pitch(lo.Deg, lo.Oct)+lo.Acc, room-min(len(at)-1, 1))
	if follow {
		text = strconv.Itoa(lo.Deg) + accMarks(lo.Acc)
	}
	if len(at) > 1 {
		text += "+"
	}
	if columns(text) > room {
		text = "*"
		if follow && len(at) == 1 && lo.Deg >= 0 && lo.Deg < 10 && lo.Acc == 0 {
			text = strconv.Itoa(lo.Deg)
		}
	}
	return stepCell{text: text + strings.Repeat("─", max(fill-columns(text), 0)), fg: fg}
}

// noteLabel is a note's name cut to room cells
func noteLabel(midi, room int) string { return cutNote(noteName(midi), room) }

// cutNote cuts a note's name to room cells: its octave goes first, and a sharp with
// one cell is its letter written small
func cutNote(name string, room int) string {
	pc := strings.TrimRight(name, "-0123456789")
	switch {
	case len(name) <= room:
		return name
	case len(pc) <= room:
		return pc
	case pc == "":
		return ""
	}
	return strings.ToLower(pc[:1])
}

// eighths fill a cell from the bottom, a level an eighth of it
var eighths = []rune(" ▁▂▃▄▅▆▇█")

// meterGlyph is row up (0 the bottom) of a velocity meter rows tall
func meterGlyph(vel float64, rows, up int) rune {
	total := max(int(vel*float64(8*rows)+0.5), 1)
	return eighths[min(max(total-8*up, 0), 8)]
}

// drawRoll draws the cursor's track as a piano roll: a row per pitch of the
// mirrored key, named and high at the top, each note a bar as long as it sounds, a #
// or a b where it starts off the key's own pitch, and arrows where notes lie past
// the rows shown
func (a *tuiApp) drawRoll(r tui.Region, d *audio.PatternDef, g gridFit, labW, play int) {
	b := a.ed
	th := &a.theme
	tr := &d.Track[b.trk]
	if b.pitch > b.top {
		b.top = b.pitch
	}
	if b.pitch <= b.top-r.H {
		b.top = b.pitch + r.H - 1
	}
	lo, hi := a.pitchEnds(tr.FollowChord)
	b.top = min(max(b.top, lo+r.H-1), hi) // no row past the pitches a note takes
	for row := range min(r.H, b.top-lo+1) {
		p := b.top - row
		oct, deg := a.splitPitch(p)
		lab := fmt.Sprintf("  %d·%d", oct, deg) // the chord sets a following track's pitch
		if !tr.FollowChord {
			lab = "  " + noteName(a.s.pitch(deg, oct))
		}
		labFg := th.Unselected
		switch {
		case p == b.pitch && a.focus != focusKeys:
			lab, labFg = "›"+lab[1:], th.HeaderFg
		case deg == 0:
			labFg = th.HintFg
		}
		r.Text(0, row, fitEnd(lab, labW-1), labFg, th.Bg, terminal.AttrNone)
		out := func(past func(q int) bool) bool {
			return slices.ContainsFunc(tr.Event, func(e audio.StepDef) bool { return past(a.pitchOf(e)) })
		}
		switch {
		case row == 0 && out(func(q int) bool { return q > b.top }):
			r.Cell(1, row, '↑', th.HintFg, th.Bg, terminal.AttrNone)
		case row == r.H-1 && out(func(q int) bool { return q < p }):
			r.Cell(1, row, '↓', th.HintFg, th.Bg, terminal.AttrNone)
		}
		for s := g.first; s < g.first+g.count; s++ {
			ch, fg, acc := '·', th.Unselected, 0
			if s%g.beat != 0 {
				ch = ' '
			}
			for _, e := range tr.Event {
				if a.pitchOf(e) != p || s < e.Pos || s >= e.Pos+max(e.Dur, 1) {
					continue
				}
				ch, fg = '▒', th.Fg
				if s == e.Pos {
					ch, acc = '█', e.Acc
					if e.Vel >= 0.75 {
						fg = th.HeaderFg
					}
				}
				if cmpF(e.Prob, 1) < 1 {
					fg = th.HintFg
				}
			}
			cursor := p == b.pitch && s == b.step && a.focus != focusKeys
			bg := a.cellBg(cursor, s, play)
			if cursor && ch != '·' && ch != ' ' {
				fg = th.Selected
			}
			x := labW + g.x(s)
			for i := range g.cw {
				c := ch
				switch {
				case i == 0 && acc > 0:
					c = '#'
				case i == 0 && acc < 0:
					c = 'b'
				case i == g.cw-1 && g.cw > 1 && ch != '▒':
					c = ' ' // a note's start and an empty step keep their last cell clear
				}
				r.Cell(x+i, row, c, fg, bg, terminal.AttrNone)
			}
		}
	}
}

// drawCursorLine spells out what lies under the cursor: its step, its track's
// voice, and the note or hit there or the note held through it. A narrow row leaves
// out the track, which the grid marks, then where in its bar the step is.
func (a *tuiApp) drawCursorLine(r tui.Region, d *audio.PatternDef) {
	b, th := a.ed, &a.theme
	if len(d.Track) == 0 {
		return
	}
	tr := &d.Track[b.trk]
	m := d.Signature()
	if b.onName {
		r.Text(2, 0, fitParts(fmt.Sprintf("%s · %s · del deletes it · ^D duplicates it · m mutes it · J K move it", trackName(b.trk, tr), a.trackHolds(tr)), r.W-2),
			th.Fg, th.Bg, terminal.AttrNone)
		return
	}
	parts := []string{trackName(b.trk, tr), fmt.Sprintf("step %d/%d (%s)", b.step+1, d.Steps, transportPos(int64(b.step/m.Steps()), b.step, m))}
	if _, ok := audio.InstrumentByName(tr.Instr); !ok && !a.s.voices.has(tr.Instr) { // which a narrow row keeps
		parts = append(parts, "silent: this session lacks its voice")
	}
	idx := a.targets(d)
	switch held, at := a.heldAt(d), a.elsewhere(d); {
	case len(idx) == 0 && len(held) > 0:
		e := tr.Event[held[0]]
		parts = append(parts, fmt.Sprintf("%s held from step %d", a.pitchWord(tr, e), e.Pos+1), "del removes it")
	case len(idx) == 0 && at != "":
		parts = append(parts, a.pitchAt(d, b.pitch), "empty, "+at+" here")
	case len(idx) == 0:
		if b.roll {
			parts = append(parts, a.pitchAt(d, b.pitch))
		}
		parts = append(parts, "empty", fmt.Sprintf("del asks to delete track %d", b.trk))
	default:
		e := tr.Event[idx[0]]
		if a.tonalTrack(d) {
			parts = append(parts, a.pitchWord(tr, e), stepsWord(max(e.Dur, 1)))
		}
		parts = append(parts, "vel "+fmtF(e.Vel))
		if c := cmpF(e.Prob, 1); c < 1 {
			parts = append(parts, "chance "+fmtF(c))
		}
		if len(idx) > 1 {
			parts = append(parts, fmt.Sprintf("%d notes", len(idx)))
		}
	}
	if tr.FollowChord {
		parts = append(parts, "follows the chord")
	}
	if tr.Humanize > 0 {
		parts = append(parts, "humanize "+fmtF(tr.Humanize))
	}
	if a.generated(d, b.trk) {
		parts = append(parts, "the sequencer writes this track anew each bar")
	}
	text, w := strings.Join(parts, " · "), r.W-2
	if columns(text) > w {
		text = strings.Join(parts[1:], " · ")
	}
	if columns(text) > w {
		parts[1] = fmt.Sprintf("step %d/%d", b.step+1, d.Steps)
		text = strings.Join(parts[1:], " · ")
	}
	r.Text(2, 0, fitParts(text, w), th.Fg, th.Bg, terminal.AttrNone)
}

// generated is whether a track is the one the sequencer writes itself while the
// pattern plays in the melody's slot, melody_gen's last
func (a *tuiApp) generated(d *audio.PatternDef, trk int) bool {
	return trk == len(d.Track)-1 && audio.PatternIDByName(d.Name) == audio.PatternMelodyGen && a.slotOf(d.Name) == keysSlot
}

// pitchWord names a note of a track: its pitch, or its degree and octave on a
// track that follows the chord, where the chord sets the pitch
func (a *tuiApp) pitchWord(tr *audio.TrackDef, e audio.StepDef) string {
	if tr.FollowChord {
		return fmt.Sprintf("degree %d%s, octave %d", e.Deg, accMarks(e.Acc), e.Oct)
	}
	return noteName(a.s.pitch(e.Deg, e.Oct) + e.Acc)
}

// accMarks is an accidental as written after a degree, a # or a b a semitone
func accMarks(acc int) string {
	return strings.Repeat("#", max(acc, 0)) + strings.Repeat("b", max(-acc, 0))
}

// cmpF is v, or dflt where v is the zero that means it
func cmpF(v, dflt float64) float64 {
	if v == 0 {
		return dflt
	}
	return v
}

func fmtF(v float64) string { return strconv.FormatFloat(v, 'g', 3, 64) }
