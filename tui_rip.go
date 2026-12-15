package stapes

// Rip, the second of the two places: the rips, and one open on what it heard on
// its bars, a lane a line and a lane a drum, with a cursor to hear it from by
// turns, keys that rip it again corrected, the verbs that go on from it, and the
// line a rip is asked for on. Every key is a command line through Execute, as
// everywhere in the TUI: hear, rip ... again, compress, fit, refine, song, notes.

import (
	"cmp"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"math"
	"os"
	"path/filepath"
	"reflect"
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

// ripZooms are what a cell of the view's timeline holds: a step, a beat or a bar
var ripZooms = [...]string{"step", "beat", "bar"}

// ripView is the rip view's state: the rip it shows and where its cursor is
type ripView struct {
	name  string // the rip shown, by the name it was ripped under
	zoom  int    // into ripZooms
	src   string // what Space plays, the last of recording, song and notes heard; "" the rip's first
	at    int    // the cursor's step, counted from the first bar's downbeat
	lane  int    // the cursor's lane
	left  int    // the first cell shown
	top   int    // the first lane shown
	pageW int    // the cells the last frame showed, a screen for PgUp and PgDn
	armed string // a correction pressed once over hand edits, which the same key again runs
	// the lanes of the rip they were laid out from, laid out again for another
	lanesOf      *audio.Rip
	lanes        []ripLane
	lo, hi       int // the steps the lanes span, hi exclusive
	cursorPlaced bool
}

// ripLane is a row of the view: a line's notes or a drum's hits, on steps
type ripLane struct {
	name  string
	drum  bool
	marks []ripMark // by their start
}

// ripMark is a note or a hit on the view's steps, to exclusive
type ripMark struct {
	from, to int
	vel      float64
	note     string  // a note's name, "" for a hit
	dur      float64 // a note's seconds
}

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
func ripLanes(r *audio.Rip, seconds float64) (lanes []ripLane, lo, hi int) {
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
		lines[i].marks = append(lines[i].marks, ripMark{from: from, to: to, vel: n.Vel, note: noteName(n.MIDI), dur: n.End - n.Start})
		lo, hi = min(lo, from), max(hi, to)
	}
	byStart := func(a, b ripMark) int { return cmp.Compare(a.from, b.from) }
	for _, l := range lines {
		if len(l.marks) > 0 {
			slices.SortStableFunc(l.marks, byStart)
			lanes = append(lanes, l)
		}
	}
	for d := range audio.DrumCount {
		lane := ripLane{name: audio.InstrumentName(d), drum: true}
		for b, bar := range r.Bars {
			for _, st := range bar.Drums[d] {
				s := b*steps + st.Pos
				lane.marks = append(lane.marks, ripMark{from: s, to: s + 1, vel: st.Vel})
			}
		}
		if len(lane.marks) > 0 {
			slices.SortStableFunc(lane.marks, byStart)
			lanes = append(lanes, lane)
			lo, hi = min(lo, lane.marks[0].from), max(hi, lane.marks[len(lane.marks)-1].to)
		}
	}
	return lanes, lo, hi
}

// cellSteps is the steps a cell of the timeline holds at the view's zoom
func (rv *ripView) cellSteps(m audio.Meter) int {
	return [...]int{1, m.Beat(), m.Steps()}[rv.zoom]
}

// layout lays the rip out once for each rip it is shown, the cursor placed on
// its first bar's downbeat the first time
func (rv *ripView) layout(rp *ripped) {
	if rv.lanesOf == rp.rip {
		return
	}
	rv.lanesOf = rp.rip
	rv.lanes, rv.lo, rv.hi = ripLanes(rp.rip, rp.seconds())
	if !rv.cursorPlaced {
		rv.at, rv.cursorPlaced = 0, true
	}
	rv.at = min(max(rv.at, rv.lo), rv.hi-1)
	rv.lane = min(rv.lane, max(len(rv.lanes)-1, 0))
}

// showRip puts the row's cursor on the rip ripped under name, or on what an
// earlier session left of one, which Rip then shows under the row; the rip's
// own cursor stays where it was for the same name
func (a *tuiApp) showRip(name string) {
	rv := &a.rv
	if rv.name != name {
		*rv = ripView{name: name, zoom: rv.zoom}
	}
	rv.lanesOf = nil // laid out again: a correction may have ripped it again
	a.ripNew = false
}

// openRip shows Rip on that rip, the keys in it
func (a *tuiApp) openRip(name string) {
	a.showRip(name)
	a.view, a.ripOpen = viewRip, true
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

// ripNames are the rips Rip lists, by name: this session's, and those the
// documents' patterns and songs are named as of
func (a *tuiApp) ripNames() []string {
	seen := map[string]bool{}
	for n := range a.s.rips {
		seen[n] = true
	}
	for _, names := range [][]string{a.s.pats.order, a.s.songs.order} {
		for _, n := range names {
			if r := a.s.ripOf(n); r != "" {
				seen[r] = true
			}
		}
	}
	return slices.Sorted(maps.Keys(seen))
}

// ripsKey takes the keys of the row of rips: the cursor, which the rip under
// the row follows, Space, which plays that rip from its start and stops what
// sounds, and Enter, which goes into the rip, or on the plus to the files, where
// a recording or a score is picked
func (a *tuiApp) ripsKey(ev terminal.Event, r rune, names []string, at int) {
	space := ev.Key == terminal.KeySpace || r == ' '
	switch {
	case space && a.s.sounding():
		a.exec("hear stop")
	case space && at < len(names):
		if rp := a.s.rips[names[at]]; rp != nil {
			a.exec("hear " + names[at] + " " + ripSource(rp, ""))
		} else {
			fmt.Fprintf(a.log, "%s was ripped in an earlier session: enter goes into it, and 0 there rips it again\n", names[at])
		}
	case ev.Key == terminal.KeyEnter && at < len(names):
		a.ripOpen = true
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
	}
	at = min(max(at, 0), len(names))
	if a.ripNew = at == len(names); !a.ripNew {
		a.showRip(names[at])
	}
}

// ripOf is the rip a document name is of: the longest name of a rip of this
// session it is or begins, else the name an earlier rip's pattern or song was
// ripped under; "" for none
func (s *Session) ripOf(n string) string {
	best := ""
	for name := range s.rips {
		if (n == name || strings.HasPrefix(n, name+"_")) && len(name) > len(best) {
			best = name
		}
	}
	if best != "" {
		return best
	}
	for _, part := range audio.RipPartNames {
		if i := strings.LastIndex(n, "_"+part+"_"); i > 0 {
			return n[:i]
		}
	}
	if d, ok := s.songs.get(n); ok && strings.HasPrefix(d.Desc, ripDesc) {
		return n
	}
	return ""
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
	armed := rv.armed
	rv.armed = ""
	rp := a.s.rips[rv.name]
	switch {
	case ev.Key == terminal.KeyEscape:
		a.ripOpen = false
		return
	case r == '0':
		a.ripAgain()
		return
	case ev.Key == terminal.KeySpace || r == ' ':
		a.ripSpace(rp)
		return
	case r == 'p':
		a.exec("hear stop")
		a.exec("song " + rv.name + " play")
		return
	case r == 'x':
		a.promptExport()
		return
	}
	if rp == nil {
		if strings.ContainsRune("hl[]jkgG=+-rsn123456cfF", r) || ev.Key != terminal.KeyRune {
			fmt.Fprintf(a.log, "%s was ripped in an earlier session: 0 rips it again, and then the keys work\n", rv.name)
		}
		return
	}
	rv.layout(rp)
	m := rp.rip.Meter
	cs := rv.cellSteps(m)
	switch {
	case ev.Key == terminal.KeyLeft || r == 'h':
		rv.at -= cs
	case ev.Key == terminal.KeyRight || r == 'l':
		rv.at += cs
	case r == '[':
		rv.at = (floorDiv(rv.at-1, m.Steps())) * m.Steps()
	case r == ']':
		rv.at = (floorDiv(rv.at, m.Steps()) + 1) * m.Steps()
	case ev.Key == terminal.KeyPageUp:
		rv.at -= max(rv.pageW-1, 1) * cs
	case ev.Key == terminal.KeyPageDown:
		rv.at += max(rv.pageW-1, 1) * cs
	case r == 'g' || ev.Key == terminal.KeyHome:
		rv.at = rv.lo
	case r == 'G' || ev.Key == terminal.KeyEnd:
		rv.at = rv.hi - 1
	case ev.Key == terminal.KeyUp || r == 'k':
		rv.lane--
	case ev.Key == terminal.KeyDown || r == 'j':
		rv.lane++
	case r == '=' || r == '+':
		rv.zoom = max(rv.zoom-1, 0)
	case r == '-':
		rv.zoom = min(rv.zoom+1, len(ripZooms)-1)
	case r == 'r' || r == 's' || r == 'n':
		a.ripHear(rp, map[rune]string{'r': "recording", 's': "song", 'n': "notes"}[r])
	case r >= '1' && r <= '6':
		a.correct(rp, r, armed)
	case r == 'c':
		a.exec("compress " + rv.name)
	case r == 'f' || r == 'F':
		verb := map[rune]string{'f': "fit", 'F': "refine"}[r]
		if rp.x == nil {
			fmt.Fprintf(a.log, "%s is a score: its voices are its own, with no recording to %s them to\n", rv.name, verb)
			return
		}
		a.exec(verb + " " + rv.name)
	}
	cs = rv.cellSteps(m)
	rv.at = max(floorDiv(min(max(rv.at, rv.lo), rv.hi-1), cs)*cs, rv.lo) // a pickup's cell from its first step
	rv.lane = min(max(rv.lane, 0), max(len(rv.lanes)-1, 0))
}

// ripSource is what Space plays of a rip: the one of the recording, the song and
// the notes heard last, and before any the recording, or a score's song
func ripSource(rp *ripped, last string) string {
	switch {
	case last != "":
		return last
	case rp.x == nil:
		return "song"
	}
	return "recording"
}

// ripSpace is Space on the open rip: what sounds stops, and with nothing
// sounding the rip plays from the cursor
func (a *tuiApp) ripSpace(rp *ripped) {
	switch {
	case a.s.sounding():
		a.exec("hear stop")
	case rp == nil:
		fmt.Fprintf(a.log, "%s was ripped in an earlier session: 0 rips it again, and then space plays it\n", a.rv.name)
	default:
		a.ripHear(rp, ripSource(rp, a.rv.src))
	}
}

// ripHear hears the rip from the cursor's time, and makes what it heard the one
// Space plays
func (a *tuiApp) ripHear(rp *ripped, what string) {
	if what == "recording" && rp.x == nil {
		fmt.Fprintf(a.log, "%s is a score: no recording to hear; s plays the song, n the notes\n", a.rv.name)
		return
	}
	a.rv.src = what
	t := max(axisOf(rp.rip).at(float64(a.rv.at)), 0)
	a.exec(fmt.Sprintf("hear %s %s from %s", a.rv.name, what, strconv.FormatFloat(t, 'f', 3, 64)))
}

// correct rips the recording again under the rip's words with one changed: half
// or double the tempo, a tempo, a meter or a lead rule asked for, the drums off
// or on. The earlier rip stands until the new one does; one whose patterns were
// edited by hand asks the same key again first.
func (a *tuiApp) correct(rp *ripped, key rune, armed string) {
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
	run := func(o ripOpts) {
		line := lineOf(o)
		if edited := a.s.ripEdited(name); len(edited) > 0 && armed != line {
			a.rv.armed = line
			fmt.Fprintf(a.log, "%s was edited since %s was ripped: %c again rips over the edits\n", edited[0], name, key)
			return
		}
		a.exec(line)
	}
	// a word asked for is read as rip reads it; over hand edits, enter is asked again
	ask := func(label, prefill string, read func(string) error) {
		a.openPrompt(label, prefill, func(v string) {
			if err := read(v); err != nil {
				fmt.Fprintf(a.log, "error: %v; the rip stands\n", err)
				return
			}
			line := lineOf(o)
			if edited := a.s.ripEdited(name); len(edited) > 0 {
				a.openPrompt(edited[0]+" was edited since the rip: enter rips over the edits, esc keeps them: ", v, func(string) { a.exec(line) })
				return
			}
			a.exec(line)
		})
	}
	switch key {
	case '1':
		if bpm/2 < audio.MinBPM {
			fmt.Fprintf(a.log, "half of %d bpm is %d, under %d: the rip stands\n", bpm, bpm/2, audio.MinBPM)
			return
		}
		o.bpm = bpm / 2
	case '2':
		if bpm*2 > audio.MaxBPM {
			fmt.Fprintf(a.log, "double %d bpm is %d, over %d: the rip stands\n", bpm, bpm*2, audio.MaxBPM)
			return
		}
		o.bpm = bpm * 2
	case '3':
		ask(fmt.Sprintf("rip %s again at a tempo, %d to %d: ", name, audio.MinBPM, audio.MaxBPM), strconv.Itoa(bpm), func(v string) error {
			n, err := ripBPM(v)
			o.bpm = n
			return err
		})
		return
	case '4':
		ask(fmt.Sprintf("rip %s again in a meter, as 3/4 or 6/8: ", name), rp.rip.Meter.String(), func(v string) error {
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
		ask(fmt.Sprintf("rip %s again with the lead, sung busy high low loud soft long or short: ", name), cmp.Or(o.lead, &a.s.lead).String(), func(v string) error {
			rule, err := ripLead(v)
			o.lead = &rule
			return err
		})
		return
	case '6':
		o.nodrums = !o.nodrums
	}
	run(o)
}

// ripEdited is the patterns a rip of this session wrote that differ now from
// what it wrote, by their names, or that are gone
func (s *Session) ripEdited(name string) []string {
	rp := s.rips[name]
	if rp == nil {
		return nil
	}
	var out []string
	for _, n := range slices.Sorted(maps.Keys(rp.wrote)) {
		if d, ok := s.pats.get(n); !ok || !reflect.DeepEqual(d, rp.wrote[n]) {
			out = append(out, n)
		}
	}
	return out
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
	file := a.s.ripFrom(name)
	if file == "" {
		fmt.Fprintf(a.log, "nothing says which recording %s was ripped from: ^O picks one, and enter there rips it\n", name)
		return
	}
	a.promptRip(file, name, name)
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
	verb, what := "song "+name, "song"
	if !song {
		if rp == nil {
			fmt.Fprintf(a.log, "%s has no song, and was ripped in an earlier session: 0 rips it again\n", name)
			return
		}
		verb, what = "notes "+name, "notes"
	}
	var commit func(string)
	commit = func(file string) {
		switch ext := strings.ToLower(filepath.Ext(file)); {
		case what == "notes" && !isMIDI(file):
			fmt.Fprintf(a.log, "%s: the notes export as a .mid; as a .wav on recorded notes, :notes %s <file.wav> sampled <dir>\n", file, name)
			return
		case what == "song" && !isMIDI(file) && ext != ".wav":
			fmt.Fprintf(a.log, "%s: the song exports as a .mid or a .wav\n", file)
			return
		}
		if _, err := os.Stat(a.s.path(file)); err == nil {
			a.openPrompt(filepath.Base(file)+" is there: enter writes over it, esc keeps it: ", file, func(f string) {
				if f != file {
					commit(f) // another name, asked about in its turn
					return
				}
				a.exec(verb + " " + quotePath(file))
			})
			return
		}
		a.exec(verb + " " + quotePath(file))
	}
	a.openPrompt("export "+name+"'s "+what+" to: ", filepath.Join(dir, name+".mid"), commit)
}

// renderRip lays Rip out in the body: the row of rips, and under it the rip the
// row's cursor is on, a line of what it heard, what Space plays and the zoom,
// then the counts, the bar ruler, a lane a line and a drum and the cursor's line
func (a *tuiApp) renderRip(frame tui.Region) {
	names, at := a.ripSel()
	a.renderRipRow(frame.Sub(0, 0, frame.W, 1), names, at)
	frame = frame.Sub(0, 1, frame.W, frame.H-1)
	rv := &a.rv
	rp := a.s.rips[rv.name]
	switch {
	case at == len(names):
		a.renderRipNew(frame)
		return
	case rp == nil:
		a.renderRipGone(frame)
		return
	}
	rv.layout(rp)
	th := &a.theme
	titleFg, attr := th.Fg, terminal.AttrNone
	if a.ripOpen { // the keys are in the rip
		titleFg, attr = th.HeaderFg, terminal.AttrBold
	}
	zoom := "space " + ripSource(rp, rv.src) + " · " + ripZooms[rv.zoom]
	room := frame.W - tui.RuneLen(zoom) - 4
	frame.Text(1, 0, tui.Truncate(a.ripTitle(rp, max(room, 8)), max(room, 1)), titleFg, th.Bg, attr)
	frame.Text(max(frame.W-tui.RuneLen(zoom)-1, 1), 0, zoom, th.HintFg, th.Bg, terminal.AttrNone)
	c := frame.Sub(1, 1, frame.W-2, frame.H-1)
	if c.W < 12 || c.H < 4 {
		return
	}
	c.Text(0, 0, tui.Truncate(ripCounts(rv.lanes, rp), c.W), th.Fg, th.Bg, terminal.AttrNone)
	if len(rv.lanes) == 0 {
		c.TextCenter(c.H/2, tui.Truncate("0 rips it again, under other words asked for on the line", c.W), th.HintFg, th.Bg, terminal.AttrNone)
		return
	}
	m := rp.rip.Meter
	cs := rv.cellSteps(m)
	labW := 0
	for _, l := range rv.lanes {
		labW = max(labW, tui.RuneLen(l.name))
	}
	labW = min(max(labW, 4), 8) + 1
	w := c.W - labW
	rows := c.H - 3
	rv.pageW = w
	// the cursor's cell kept on screen, the screen kept on the rip
	cc := floorDiv(rv.at, cs)
	first, last := floorDiv(rv.lo, cs), floorDiv(rv.hi-1, cs)
	if cc < rv.left {
		rv.left = cc
	}
	if cc >= rv.left+w {
		rv.left = cc - w + 1
	}
	rv.left = max(min(rv.left, last-w+1), first)
	if rv.lane < rv.top {
		rv.top = rv.lane
	}
	if rv.lane >= rv.top+rows {
		rv.top = rv.lane - rows + 1
	}
	rv.top = max(min(rv.top, len(rv.lanes)-rows), 0)
	a.drawRipRuler(c.Sub(labW, 1, min(w, last-rv.left+1), 1), m, cs, cc)
	for y := 0; y < rows && rv.top+y < len(rv.lanes); y++ {
		i := rv.top + y
		lane := rv.lanes[i]
		lab, labFg, attr := lane.name, th.HintFg, terminal.AttrNone
		if i == rv.lane {
			labFg, attr = th.HeaderFg, terminal.AttrBold
		}
		switch {
		case y == 0 && rv.top > 0:
			lab = tui.Truncate(lab, labW-2) + "↑"
		case y == rows-1 && i < len(rv.lanes)-1:
			lab = tui.Truncate(lab, labW-2) + "↓"
		}
		c.Text(0, 2+y, tui.Truncate(lab, labW-1), labFg, th.Bg, attr)
		a.drawRipLane(c.Sub(labW, 2+y, w, 1), lane, cs, cc, i == rv.lane)
	}
	a.drawRipCursor(c.Sub(0, 2+min(rows, len(rv.lanes)), c.W, 1), rp, labW, cc-rv.left)
}

// ripTitle is the line over a rip: the file, the tempo and meter, the key and
// the bars from the downbeat. What the room has no place for goes whole from
// the end, and a file's name is cut only where the tempo would not fit after it.
func (a *tuiApp) ripTitle(rp *ripped, room int) string {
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
	file := tui.TruncateMiddle(filepath.Base(rp.file), max(room-tui.RuneLen(tempo), 8))
	return fitParts(fmt.Sprintf("%s%s · %s %s · %s", file, tempo, pitchNames[((r.Root%12)+12)%12], scaleName(r.Scale), bars), room)
}

// ripCounts is the counts line: each line's notes heard, then each drum's hits,
// or what was heard of neither
func ripCounts(lanes []ripLane, rp *ripped) string {
	var notes, hits []string
	for _, l := range lanes {
		w := fmt.Sprintf("%s %d", l.name, len(l.marks))
		if l.drum {
			hits = append(hits, w)
		} else {
			notes = append(notes, w)
		}
	}
	switch {
	case len(notes) == 0 && len(hits) == 0 && rp.opts.nodrums:
		return "nothing heard: no note, and the drums are off (6 turns them on)"
	case len(notes) == 0 && len(hits) == 0:
		return "nothing heard: no note and no drum hit, as a silent or quiet recording rips"
	case len(notes) == 0:
		notes = []string{"no note heard"}
	}
	switch {
	case rp.opts.nodrums:
		hits = []string{"drums off (6 turns them on)"}
	case len(hits) == 0:
		hits = []string{"no drum hit heard"}
	}
	return "notes " + strings.Join(notes, " · ") + "  │  hits " + strings.Join(hits, " · ")
}

// ripSongLine says how the song of the rip stands and what its voices are
func (a *tuiApp) ripSongLine(rp *ripped) (string, color.RGB) {
	th := &a.theme
	name := a.rv.name
	voices := map[string]string{"": "voices as heard (f fits them to the recording)", "fitted": "voices fitted (F refines the song)", "refined": "voices refined"}[rp.voices]
	if rp.x == nil {
		voices = "voices the score's own"
	}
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

// drawRipRuler numbers the bars over the lanes where a number fits, a line at
// a bar's start where none does, a dot a beat, the cursor's cell lit
func (a *tuiApp) drawRipRuler(r tui.Region, m audio.Meter, cs, cc int) {
	th := &a.theme
	steps, sub := m.Steps(), m.Beat()
	cells := make([]rune, r.W)
	bold := make([]bool, r.W)
	for i := range cells {
		switch s := (a.rv.left + i) * cs; {
		case s%steps == 0:
			cells[i] = '│'
		case s%sub == 0:
			cells[i] = '·'
		default:
			cells[i] = ' '
		}
	}
	free := 0 // the first cell a number may start at
	for i := range cells {
		s := (a.rv.left + i) * cs
		if s < 0 || s%steps != 0 || i < free {
			continue
		}
		label := []rune(strconv.Itoa(s/steps + 1))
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

// drawRipLane draws a lane on the cells shown: a note as its name from its cell
// held by a line to its end, cut where the next note's cell begins, and at a
// step a cell cut to its length, so a sixteenth's name to its letter; zoomed
// out, only the first name of a cell shows. A hit is a block as high as its
// velocity, the loudest of a cell.
func (a *tuiApp) drawRipLane(r tui.Region, lane ripLane, cs, cc int, cur bool) {
	th := &a.theme
	left, w := a.rv.left, r.W
	runes := make([]rune, w)
	fgs := make([]color.RGB, w)
	for i := range runes {
		runes[i] = ' '
	}
	put := func(c int, ch rune, fg color.RGB) {
		if i := c - left; i >= 0 && i < w {
			runes[i], fgs[i] = ch, fg
		}
	}
	if lane.drum {
		peak := make([]float64, w)
		hit := make([]bool, w)
		for _, m := range lane.marks {
			if i := floorDiv(m.from, cs) - left; i >= 0 && i < w {
				peak[i], hit[i] = max(peak[i], m.vel), true
			}
		}
		for i := range hit {
			if hit[i] {
				put(left+i, velGlyph(peak[i]), th.HintFg)
			}
		}
	} else {
		last := math.MinInt
		for k, m := range lane.marks {
			c0 := floorDiv(m.from, cs)
			if c0 == last {
				continue
			}
			if c0 >= left+w {
				break
			}
			last = c0
			next := math.MaxInt
			for _, n := range lane.marks[k+1:] {
				if c := floorDiv(n.from, cs); c > c0 {
					next = c
					break
				}
			}
			end := min(floorDiv(m.to-1, cs), next-1)
			if end < left {
				continue
			}
			room := next - c0
			if cs == 1 {
				room = min(room, end-c0+1)
			}
			name := []rune(m.note)
			n := min(len(name), max(room, 1))
			for i := range n {
				put(c0+i, name[i], th.Fg)
			}
			for c := c0 + n; c <= end; c++ {
				put(c, '─', th.Unselected)
			}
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
		r.Cell(i, 0, ch, fg, bg, terminal.AttrNone)
	}
}

// drawRipCursor draws the cursor's line: a mark under its cell, then where it
// is, bar.beat.sixteenth, its second, and what its lane holds there
func (a *tuiApp) drawRipCursor(r tui.Region, rp *ripped, labW, col int) {
	th := &a.theme
	rv := &a.rv
	m := rp.rip.Meter
	t := axisOf(rp.rip).at(float64(rv.at))
	pos := transportPos(int64(floorDiv(rv.at, m.Steps())), rv.at-floorDiv(rv.at, m.Steps())*m.Steps(), m)
	text := pos + " · " + stamp(t) + " · " + rv.under(rv.cellSteps(m))
	x := labW + col
	r.Cell(x, 0, '▲', th.Selected, th.Bg, terminal.AttrBold)
	if n := tui.RuneLen(text); x+2+n <= r.W || x-1-n < 0 {
		r.Text(x+2, 0, tui.Truncate(text, max(r.W-x-2, 0)), th.HeaderFg, th.Bg, terminal.AttrNone)
	} else {
		r.Text(x-1-n, 0, text, th.HeaderFg, th.Bg, terminal.AttrNone)
	}
}

// under says what the cursor's lane holds at the cursor: the note sounding
// there, its name, length and velocity; the loudest hit in its cell
func (rv *ripView) under(cs int) string {
	if rv.lane >= len(rv.lanes) {
		return ""
	}
	lane := rv.lanes[rv.lane]
	if lane.drum {
		peak, hit := 0.0, false
		c := floorDiv(rv.at, cs)
		for _, m := range lane.marks {
			if floorDiv(m.from, cs) == c {
				peak, hit = max(peak, m.vel), true
			}
		}
		if !hit {
			return lane.name + " —"
		}
		return fmt.Sprintf("%s, vel %.2f", lane.name, peak)
	}
	var at *ripMark
	for i, m := range lane.marks {
		if m.from <= rv.at && rv.at < m.to {
			at = &lane.marks[i]
		}
	}
	if at == nil {
		return lane.name + " —"
	}
	return fmt.Sprintf("%s %s, %.2fs, vel %.2f", lane.name, at.note, at.dur, at.vel)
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
	frame.Text(1, 0, tui.Truncate(name+" · ripped in an earlier session", max(frame.W-2, 1)), titleFg, th.Bg, attr)
	c := frame.Sub(1, 1, frame.W-2, frame.H-1)
	song := a.s.songs.has(name)
	pats := len(a.s.ripWrote(name))
	file := a.s.ripFrom(name)
	var say []string
	switch {
	case !song && pats == 0:
		say = append(say, "nothing in the documents is of a rip named "+name)
	default:
		say = append(say, "what rip heard is kept by the session that ripped it, and that session has ended; the patterns and the song are in the documents")
		switch {
		case file == "":
			say = append(say, "nothing says which recording it was ripped from: ^O picks one, and enter rips it")
		case !fileThere(file):
			say = append(say, "it was ripped from "+file+", which is gone: ^O picks the recording, and enter rips it")
		default:
			say = append(say, "it was ripped from "+file+": 0 rips it again in "+name+"'s place")
		}
		say = append(say, "these need it ripped again: r s n hear, 1 to 6 correct, c compress, f fit, F refine")
		if song {
			say = append(say, "these work as it is: p plays the song, x exports it, ^S saves")
		}
	}
	y := 0
	for _, l := range say {
		y = sayWrapped(c, y, l, th.Fg, th.Bg)
	}
}

// sayWrapped writes s into r from row y, wrapped to its width, and gives the
// row after the blank one under it
func sayWrapped(r tui.Region, y int, s string, fg, bg color.RGB) int {
	for _, w := range tui.WrapText(s, max(r.W, 1)) {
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
		if a.s.rips[n] != nil {
			n += " ●"
		}
		items = append(items, n)
	}
	items = append(items, ripPlus)
	const x0, lead = 7, 2 // the cursor's mark and a blank before an item
	first, used := 0, 0
	for i := 0; i <= at; i++ {
		used += lead + tui.RuneLen(items[i]) + 1
	}
	for ; first < at && used > r.W-x0; first++ {
		used -= lead + tui.RuneLen(items[first]) + 1
	}
	if first > 0 {
		r.Text(x0-1, 0, "…", th.HintFg, th.Bg, terminal.AttrNone)
	}
	x := x0
	for i := first; i < len(items) && x+lead < r.W-1; i++ {
		text := tui.Truncate(items[i], r.W-1-x-lead)
		fg, bg, attr := th.HintFg, th.Bg, terminal.AttrNone
		switch {
		case i == at && !a.ripOpen:
			fg, bg, attr = th.HeaderFg, th.CursorBg, terminal.AttrBold
		case i == at:
			fg, attr = th.HeaderFg, terminal.AttrBold
		case i < len(names) && a.s.rips[names[i]] != nil:
			fg = th.Fg
		}
		if i == at {
			r.Text(x, 0, "› ", th.Selected, bg, terminal.AttrBold)
		}
		r.Text(x+lead, 0, text, fg, bg, attr)
		x += lead + tui.RuneLen(text) + 1
	}
}

// renderRipNew is what stands under the row's plus: how a rip starts, and what
// would stop a recording's
func (a *tuiApp) renderRipNew(r tui.Region) {
	th := &a.theme
	c := r.Sub(1, 1, r.W-2, r.H-1)
	y := sayWrapped(c, 0, "enter opens the files, in Synth. Enter there on a .wav recording or a .mid score asks its rip's name on the line, and rips it: what it heard comes up here, and its patterns in Synth's list.", th.Fg, th.Bg)
	if err := a.s.ripRefusal(); err != nil {
		sayWrapped(c, y, "a recording cannot be ripped: "+err.Error(), th.Warning, th.Bg)
	}
}

// ripLine is Rip's line above the keys: what Enter does on the row, or how the
// song of the rip the keys are in stands
func (a *tuiApp) ripLine() (string, color.RGB) {
	th := &a.theme
	names, at := a.ripSel()
	name := a.rv.name
	switch rp := a.s.rips[name]; {
	case at == len(names):
		return "enter picks a recording or a score to rip, in the files", th.Fg
	case !a.ripOpen && rp == nil:
		return "enter goes into " + name + ", ripped in an earlier session: 0 there rips it again", th.Fg
	case !a.ripOpen:
		return "enter goes into " + name + ", to hear it and correct it", th.Fg
	case rp != nil:
		return a.ripSongLine(rp)
	}
	if d, ok := a.s.songs.get(name); ok {
		return fmt.Sprintf("song %s: %d bar(s), saved in the pattern document", name, len(d.Bars)), th.HintFg
	}
	return "no song: c compresses a rip of this session into one", th.HintFg
}

func fileThere(p string) bool {
	info, err := os.Stat(p)
	return err == nil && !info.IsDir()
}

// ripBar is Rip's keys as the frame shows them: the row's, on a rip or on the
// plus, or those of the rip the keys are in, a recording's, a score's, or an
// earlier session's rip's
func (a *tuiApp) ripBar() []keyHelp {
	names, at := a.ripSel()
	rp := a.s.rips[a.rv.name]
	space := keyHelp{"space", "play"}
	if a.s.sounding() {
		space.what = "stop"
	}
	switch {
	case at == len(names):
		return []keyHelp{{"←→", "move"}, {"enter", "pick a file"}}
	case !a.ripOpen && rp == nil:
		return []keyHelp{{"←→", "move"}, {"enter", "open"}, {"^O", "files"}}
	case !a.ripOpen:
		return []keyHelp{{"←→", "move"}, {"enter", "open"}, space, {"^O", "files"}}
	case rp == nil:
		return []keyHelp{{"0", "rip it again"}, {"p", "play the song"}, {"x", "export"}}
	case rp.x == nil:
		return []keyHelp{space, {"s n", "hear"}, {"6", "drums"}, {"c", "compress"}, {"p", "song"}, {"0", "again"}, {"x", "export"}, {"- =", "zoom"}}
	}
	return []keyHelp{space, {"r s n", "hear"}, {"1-6", "correct"}, {"c", "compress"}, {"p", "song"}, {"f", "fit"}, {"F", "refine"},
		{"0", "again"}, {"x", "export"}, {"- =", "zoom"}}
}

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
	label, hint := "rip "+tui.TruncateMiddle(filepath.Base(file), 20), ripSpec
	if length != "" {
		label += " (" + length + ")"
	}
	if againOf != "" {
		label += " again"
	}
	switch {
	case isMIDI(file):
		hint = "name [bars] [nodrums] · a score's tempo, meter and lead are its own"
	case costs != "":
		hint += " · " + costs
	}
	a.askRip(label+" as: ", file, cmp.Or(text, a.s.freeRipName(wordOf(file))), againOf)
	a.promptHint = hint
}

// askRip opens the line a rip is asked for on. Enter reads it as rip would before
// it hears: a file gone since closes it, what else it refuses is said with the
// line open again on what was typed, and in the place of patterns edited by
// hand, or of no rip of this session, enter is asked once more.
func (a *tuiApp) askRip(label, file, text, againOf string) {
	a.openPrompt(label, text, func(typed string) {
		if _, _, err := a.s.ripAbout(file); err != nil {
			fmt.Fprintf(a.log, "error: %v\n", err)
			return
		}
		line, over, err := a.s.ripLineOf(file, typed, againOf)
		if err != nil {
			fmt.Fprintf(a.log, "error: %v\n", err)
			a.askRip(label, file, typed, againOf)
			return
		}
		run := func(string) {
			a.files.open = false
			a.exec(line)
		}
		switch edited := a.s.ripEdited(over); {
		case len(edited) > 0:
			a.openPrompt(edited[0]+" was edited since the rip: enter rips over the edits, esc keeps them: ", typed, run)
		case over != "" && a.s.rips[over] == nil && len(a.s.ripWrote(over)) > 0:
			a.openPrompt(over+"'s patterns are of no rip of this session: enter rips in their place, esc keeps them: ", typed, run)
		default:
			run(typed)
		}
	})
}

// ripAbout reads what a rip would make of a file from its header alone: a
// recording's length, with how much of one too long a rip hears, and what a
// long one's rip costs, or why rip would refuse the file
func (s *Session) ripAbout(file string) (length, costs string, err error) {
	base := filepath.Base(file)
	if !isMIDI(file) && strings.ToLower(filepath.Ext(file)) != ".wav" {
		return "", "", fmt.Errorf("%s: a rip reads a .wav recording or a .mid score", base)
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
	_, sec, err := wavHead(s.path(file))
	switch {
	case err != nil:
		return "", "", fmt.Errorf("%s: %w (a rip reads a WAV of PCM or float samples)", base, err)
	case sec < 4:
		return "", "", fmt.Errorf("%s is %s long: a rip needs four seconds or more", base, stamp(sec))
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
	f := strings.Fields(typed)
	if len(f) == 0 {
		return "", "", errors.New("a rip needs a name: its patterns are <name>_beat_1 and on")
	}
	name := f[0]
	if err := badName(name); err != nil {
		return "", "", err
	}
	if len(name) > maxRipName {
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
	}
	return strings.TrimSpace("rip " + quotePath(file) + " " + name + " " + strings.Join(o.words(), " ")), over, nil
}

// freeRipName is base, cut to a rip name's length, or the first of base_2,
// base_3 … that no rip, earlier rip's patterns or song holds
func (s *Session) freeRipName(base string) string {
	for i := 1; ; i++ {
		n := cutTo(base, maxRipName)
		if i > 1 {
			suf := "_" + strconv.Itoa(i)
			n = cutTo(base, maxRipName-len(suf)) + suf
		}
		if s.ripNameFree(n) == nil && !s.songs.has(n) {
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

// wavHead reads what a WAV's header says without its samples: its rate and its
// seconds, refused where ReadWAV would refuse the header
func wavHead(path string) (rate int, seconds float64, err error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, 0, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return 0, 0, err
	}
	size := info.Size()
	var head [12]byte
	if _, err := f.ReadAt(head[:], 0); err != nil || string(head[0:4]) != "RIFF" || string(head[8:12]) != "WAVE" {
		return 0, 0, errors.New("wav: not a RIFF WAVE stream")
	}
	le16 := func(b []byte) int { return int(b[0]) | int(b[1])<<8 }
	format, channels, bits, data := 0, 0, 0, int64(-1)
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
				return 0, 0, errors.New("wav: short fmt chunk")
			}
			b := make([]byte, min(n, 26))
			if _, err := f.ReadAt(b, off+8); err != nil {
				return 0, 0, err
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
		return 0, 0, fmt.Errorf("wav: no data, %d channels or %d Hz", channels, rate)
	}
	if !(format == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32) || format == 3 && (bits == 32 || bits == 64)) {
		return 0, 0, fmt.Errorf("wav: format %d at %d bits is not PCM or float", format, bits)
	}
	return rate, float64(data/int64(bits/8*channels)) / float64(rate), nil
}
