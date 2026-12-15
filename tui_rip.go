package stapes

// Rip, the second of the two places: the rips, and one open on what it heard on
// its bars, a lane a line and a lane a drum, with a cursor to hear it from by
// turns, keys that rip it again corrected, the verbs that go on from it, and the
// form a rip starts from. Every key is a command line through Execute, as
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

// openRip shows Rip on the rip ripped under name, or on what an earlier session
// left of one; its cursor stays where it was for the same name
func (a *tuiApp) openRip(name string) {
	rv := &a.rv
	if rv.name != name {
		*rv = ripView{name: name, zoom: rv.zoom}
	}
	rv.lanesOf = nil // laid out again: a correction may have ripped it again
	a.view, a.ripOpen = viewRip, true
	a.ripCur = max(slices.Index(a.ripNames(), name), 0)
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

// ripsKey takes the keys of Rip's list of rips: the cursor, Space, which plays
// the rip it is on from its start and stops what sounds, and Enter, which opens
// that rip
func (a *tuiApp) ripsKey(ev terminal.Event, r rune) {
	names := a.ripNames()
	switch {
	case (ev.Key == terminal.KeySpace || r == ' ') && a.s.sounding():
		a.exec("hear stop")
	case (ev.Key == terminal.KeySpace || r == ' ') && len(names) > 0:
		n := names[min(a.ripCur, len(names)-1)]
		if rp := a.s.rips[n]; rp != nil {
			a.exec("hear " + n + " " + ripSource(rp, ""))
		} else {
			fmt.Fprintf(a.log, "%s was ripped in an earlier session: enter opens it, and 0 there rips it again\n", n)
		}
	case ev.Key == terminal.KeyDown || r == 'j':
		a.ripCur++
	case ev.Key == terminal.KeyUp || r == 'k':
		a.ripCur--
	case r == 'g' || ev.Key == terminal.KeyHome:
		a.ripCur = 0
	case r == 'G' || ev.Key == terminal.KeyEnd:
		a.ripCur = len(names) - 1
	}
	a.ripCur = min(max(a.ripCur, 0), max(len(names)-1, 0))
	if ev.Key == terminal.KeyEnter && len(names) > 0 {
		a.openRip(names[a.ripCur])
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

// ripKey takes Rip's keys: the list's while no rip is open, else the open rip's,
// the cursor, hearing from it, corrections and the verbs that go on from the
// rip. Esc backs out of the rip to the list.
func (a *tuiApp) ripKey(ev terminal.Event) {
	rv := &a.rv
	r := rune(0)
	if ev.Key == terminal.KeyRune {
		r = ev.Rune
	}
	if !a.ripOpen {
		a.ripsKey(ev, r)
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
		a.ripForm()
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
		fmt.Fprintf(a.log, "%s is a score: its tempo, meter and lead are its own; 6 takes its drums off or on, 0 opens its form\n", name)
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

// ripForm opens the form on the rip shown, its words in the fields, to rip it
// again in its place; after a restart, on the recording its song says it was
// ripped from
func (a *tuiApp) ripForm() {
	name := a.rv.name
	if rp := a.s.rips[name]; rp != nil {
		o := rp.opts
		o.again = false
		a.openRipForm(rp.file, name, o, name)
		return
	}
	file := ""
	if d, ok := a.s.songs.get(name); ok {
		file, _ = strings.CutPrefix(d.Desc, ripDesc)
	}
	a.openRipForm(file, name, ripOpts{}, name)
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

// renderRip lays Rip out in the body: the rips, or the open one, the frame titled
// with what the rip heard, what Space plays and the zoom on the border, and in it
// the counts, the bar ruler, a lane a line and a drum and the cursor's line
func (a *tuiApp) renderRip(frame tui.Region) {
	if !a.ripOpen {
		a.renderRips(frame)
		return
	}
	rv := &a.rv
	rp := a.s.rips[rv.name]
	if rp == nil {
		a.renderRipGone(frame)
		return
	}
	rv.layout(rp)
	th := &a.theme
	c := frame.Pane(tui.PaneOpts{Border: tui.LineRounded, BorderFg: th.Selected, Bg: th.Bg})
	zoom := " space " + ripSource(rp, rv.src) + " · " + ripZooms[rv.zoom] + " "
	room := frame.W - tui.RuneLen(zoom) - 6
	frame.Text(2, 0, " "+tui.Truncate(a.ripTitle(rp, max(room-2, 8)), max(room-2, 1))+" ", th.HeaderFg, th.Bg, terminal.AttrBold)
	frame.Text(max(frame.W-tui.RuneLen(zoom)-2, 2), 0, zoom, th.HintFg, th.Bg, terminal.AttrNone)
	if c.W < 12 || c.H < 4 {
		return
	}
	c.Text(0, 0, tui.Truncate(ripCounts(rv.lanes, rp), c.W), th.Fg, th.Bg, terminal.AttrNone)
	if len(rv.lanes) == 0 {
		c.TextCenter(c.H/2, tui.Truncate("0 opens the rip's form, to rip it again under other words", c.W), th.HintFg, th.Bg, terminal.AttrNone)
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

// ripTitle is the frame's title: the file, the tempo and meter, the key and the
// bars from the downbeat, the file's name cut to the room the rest leaves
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
	rest := fmt.Sprintf(" · %d bpm %s · %s %s · %s", r.BPM, r.Meter, pitchNames[((r.Root%12)+12)%12], scaleName(r.Scale), bars)
	return tui.TruncateMiddle(filepath.Base(rp.file), max(room-tui.RuneLen(rest), 8)) + rest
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

// renderRipGone is the rip view of a rip an earlier session made: what of it
// stays, what needs it ripped again, and the recording its song says it was
// ripped from
func (a *tuiApp) renderRipGone(frame tui.Region) {
	th := &a.theme
	name := a.rv.name
	c := frame.Pane(tui.PaneOpts{Border: tui.LineRounded, BorderFg: th.Border, Bg: th.Bg})
	frame.Text(2, 0, " "+tui.Truncate(name+" · ripped in an earlier session", max(frame.W-6, 1))+" ", th.HeaderFg, th.Bg, terminal.AttrBold)
	d, song := a.s.songs.get(name)
	pats := len(a.s.ripWrote(name))
	file := ""
	if song {
		file, _ = strings.CutPrefix(d.Desc, ripDesc)
	}
	var say []string
	switch {
	case !song && pats == 0:
		say = append(say, "nothing in the documents is of a rip named "+name+": esc goes back to the rips")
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
		for _, w := range tui.WrapText(l, max(c.W-2, 1)) {
			c.Text(1, y, w, th.Fg, th.Bg, terminal.AttrNone)
			y++
		}
		y++
	}
}

// renderRips lists the rips, a row each with what it is: what this session's
// heard, or what the documents keep of an earlier session's
func (a *tuiApp) renderRips(r tui.Region) {
	th := &a.theme
	names := a.ripNames()
	r.Text(1, 0, fmt.Sprintf("rips %d", len(names)), th.HeaderFg, th.Bg, terminal.AttrBold)
	list := r.Sub(0, 1, r.W, r.H-1)
	if len(names) == 0 {
		list.TextBlock(1, 1, "none yet — ^O picks a recording or a score, and enter there rips it into patterns", th.HintFg, th.Bg, terminal.AttrNone)
		return
	}
	nameW := 0
	for _, n := range names {
		nameW = max(nameW, tui.RuneLen(n))
	}
	nameW = min(nameW, max(r.W/3, 8))
	items := make([]tui.ListItem, len(names))
	for i, n := range names {
		what, fg := fmt.Sprintf("an earlier session's · %s in the documents", plural(len(a.s.ripWrote(n)), "pattern")), th.HintFg
		if rp := a.s.rips[n]; rp != nil {
			what, fg = a.ripTitle(rp, max(r.W-nameW-6, 8)), th.Fg
		}
		items[i] = tui.ListItem{Indent: 1, Spans: []tui.Span{
			{Text: tui.PadRight(tui.Truncate(n, nameW), nameW+2), Style: tui.Style{Fg: th.HeaderFg, Attr: terminal.AttrBold}},
			{Text: what, Style: tui.Style{Fg: fg}}}}
	}
	a.ripCur = min(max(a.ripCur, 0), len(names)-1)
	top := tui.AdjustScroll(a.ripCur, 0, list.H, len(names))
	list.List(items, a.ripCur, top, tui.ListOpts{CursorBg: th.CursorBg, DefaultBg: th.Bg})
	list.Cell(0, a.ripCur-top, '›', th.Selected, th.CursorBg, terminal.AttrBold)
}

// ripLine is Rip's line above the keys: the rip Enter opens, or how the open
// rip's song stands
func (a *tuiApp) ripLine() (string, color.RGB) {
	th := &a.theme
	name := a.rv.name
	names := a.ripNames()
	switch rp := a.s.rips[name]; {
	case !a.ripOpen && len(names) == 0:
		return "no rips yet · ^O picks a recording or a score to rip", th.HintFg
	case !a.ripOpen:
		return "enter opens " + names[min(a.ripCur, len(names)-1)], th.Fg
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

// ripBar is Rip's keys as the frame shows them: the list's, or the open rip's,
// a recording's, a score's, or an earlier session's rip's
func (a *tuiApp) ripBar() []keyHelp {
	rp := a.s.rips[a.rv.name]
	space := keyHelp{"space", "play"}
	if a.s.sounding() {
		space.what = "stop"
	}
	switch {
	case !a.ripOpen:
		return []keyHelp{{"↑↓", "move"}, {"enter", "open"}, space, {"^O", "files"}}
	case rp == nil:
		return []keyHelp{{"0", "rip it again"}, {"p", "play the song"}, {"x", "export"}}
	case rp.x == nil:
		return []keyHelp{space, {"s n", "hear"}, {"6", "drums"}, {"c", "compress"}, {"p", "song"}, {"0", "form"}, {"x", "export"}, {"- =", "zoom"}}
	}
	return []keyHelp{space, {"r s n", "hear"}, {"1-6", "correct"}, {"c", "compress"}, {"p", "song"}, {"f", "fit"}, {"F", "refine"},
		{"0", "form"}, {"x", "export"}, {"- =", "zoom"}}
}

// --- the form ---

// The rip form's fields, in the order Tab walks them; drums is a switch
const (
	formFile = iota
	formName
	formBars
	formBPM
	formMeter
	formLead
	formDrums
	formFields
)

var formLabels = [formFields]string{"file", "name", "bars", "bpm", "meter", "lead", "drums"}

// ripForm is the form a rip starts from: the file, the name its patterns take
// and its words, each field refused where rip would refuse it, before a rip
// takes minutes to refuse it
type ripForm struct {
	open    bool
	field   [formDrums]*tui.TextFieldState
	nodrums bool
	focus   int
	againOf string             // the name rip ... again rips in the place of, "" for a new rip
	armed   bool               // again over patterns no rip of this session wrote, which a second enter confirms
	why     [formFields]string // each field's refusal, "" where it stands
	about   string             // what the file is, from its header
	note    string             // what enter asks again
}

// openRipForm shows the form on a file, the name and words in it; a name of ""
// offers the file's own, or the first free one after it
func (a *tuiApp) openRipForm(file, name string, o ripOpts, againOf string) {
	f := &a.form
	*f = ripForm{open: true, nodrums: o.nodrums, againOf: againOf, focus: formName}
	for i := range f.field {
		f.field[i] = tui.NewTextFieldState("")
	}
	f.field[formBars].Accept, f.field[formBPM].Accept = tui.AcceptInteger, tui.AcceptInteger
	f.field[formFile].SetValue(file)
	f.field[formName].SetValue(cmp.Or(name, a.s.freeRipName(wordOf(file))))
	if o.bars > 0 {
		f.field[formBars].SetValue(strconv.Itoa(o.bars))
	}
	if o.bpm > 0 {
		f.field[formBPM].SetValue(strconv.Itoa(o.bpm))
	}
	if o.meter != nil {
		f.field[formMeter].SetValue(o.meter.String())
	}
	if o.lead != nil {
		f.field[formLead].SetValue(o.lead.String())
	}
	a.checkFile()
	if f.why[formFile] != "" {
		f.focus = formFile
	}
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

// formMIDI is whether the form's file is a score, whose tempo, meter and lead
// are its own
func (f *ripForm) formMIDI() bool { return isMIDI(strings.TrimSpace(f.field[formFile].Value())) }

// shut is whether a field takes nothing: a score's tempo, meter and lead
func (f *ripForm) shut(i int) bool {
	return f.formMIDI() && (i == formBPM || i == formMeter || i == formLead)
}

// checkFile reads what the form's file is, from its header alone: a recording's
// rate, channels and length, or why rip would refuse it
func (a *tuiApp) checkFile() {
	f := &a.form
	file := strings.TrimSpace(f.field[formFile].Value())
	f.about, f.why[formFile] = "", ""
	ext := strings.ToLower(filepath.Ext(file))
	if file == "" || ext != ".wav" && !isMIDI(file) {
		f.why[formFile] = "a rip reads a .wav recording or a .mid score"
		return
	}
	info, err := os.Stat(a.s.path(file))
	switch {
	case errors.Is(err, fs.ErrNotExist):
		f.why[formFile] = "gone: nothing is at that path now"
		return
	case err != nil:
		f.why[formFile] = err.Error()
		return
	case info.IsDir():
		f.why[formFile] = "a directory, not a file"
		return
	case isMIDI(file):
		f.about = "a score: its lines, tempo and meter are its own, so it is not heard, fitted or refined"
		return
	}
	if err := a.s.ripRefusal(); err != nil {
		f.why[formFile] = err.Error()
		return
	}
	rate, channels, sec, err := wavHead(a.s.path(file))
	switch {
	case err != nil:
		f.why[formFile] = err.Error() + " (a rip reads a WAV of PCM or float samples)"
	case sec < 4:
		f.why[formFile] = stamp(sec) + " long: a rip needs four seconds or more"
	default:
		f.about = fmt.Sprintf("%d Hz · %d channel(s) · %s", rate, channels, clock(sec))
		if sec >= longRecording {
			f.about += " · its rip takes minutes"
		}
		if sec > ripMostSeconds {
			f.about += " · a rip hears its first " + clock(ripMostSeconds)
		}
	}
}

// checkForm reads the form as rip would, each field's refusal in its why, and
// gives the line it runs where every field stands
func (a *tuiApp) checkForm() (string, bool) {
	f := &a.form
	f.why = [formFields]string{}
	a.checkFile()
	val := func(i int) string { return strings.TrimSpace(f.field[i].Value()) }
	name := val(formName)
	again := f.againOf != "" && name == f.againOf
	switch {
	case name == "":
		f.why[formName] = "a rip needs a name: its patterns are <name>_beat_1 and on"
	case badName(name) != nil:
		f.why[formName] = "dots, spaces and '#' are the command line's"
	case len(name) > maxRipName:
		f.why[formName] = fmt.Sprintf("at most %d characters, so its voices' names fit", maxRipName)
	case !again && (a.s.ripNameFree(name) != nil || a.s.songs.has(name)):
		f.why[formName] = "taken: " + a.s.freeRipName(name) + " is free"
	}
	o := ripOpts{nodrums: f.nodrums, again: again}
	if !f.formMIDI() {
		if v := val(formMeter); v != "" {
			if m, err := audio.ParseMeter(v); err != nil {
				f.why[formMeter] = err.Error()
			} else {
				o.meter = &m
			}
		}
		if v := val(formBPM); v != "" {
			var err error
			if o.bpm, err = ripBPM(v); err != nil {
				f.why[formBPM] = err.Error()
			}
		}
		if v := val(formLead); v != "" {
			if rule, err := ripLead(v); err != nil {
				f.why[formLead] = err.Error()
			} else {
				o.lead = &rule
			}
		}
	}
	if v := val(formBars); v != "" {
		var err error
		if o.bars, err = ripBars(v, o.meter); err != nil {
			f.why[formBars] = err.Error()
		}
	}
	for _, w := range f.why {
		if w != "" {
			return "", false
		}
	}
	return strings.TrimSpace("rip " + quotePath(val(formFile)) + " " + name + " " + strings.Join(o.words(), " ")), true
}

// ripFormKey takes the form's keys: a field's own, Tab and the arrows between
// fields, space on drums, Enter to rip and Esc to close
func (a *tuiApp) ripFormKey(ev terminal.Event) {
	f := &a.form
	step := func(d int) {
		for range formFields {
			f.focus = (f.focus + d + formFields) % formFields
			if !f.shut(f.focus) {
				break
			}
		}
		a.checkForm()
	}
	switch {
	case ev.Key == terminal.KeyEscape:
		f.open = false
	case ev.Key == terminal.KeyTab || ev.Key == terminal.KeyDown:
		step(1)
	case ev.Key == terminal.KeyBacktab || ev.Key == terminal.KeyUp:
		step(-1)
	case ev.Key == terminal.KeyEnter:
		a.commitForm()
	case f.focus == formDrums:
		if ev.Key == terminal.KeySpace || ev.Key == terminal.KeyRune && ev.Rune == ' ' {
			f.nodrums = !f.nodrums
		}
	case f.field[f.focus].HandleKey(ev.Key, ev.Rune, ev.Modifiers):
		f.why[f.focus], f.armed, f.note = "", false, ""
		if f.focus == formFile {
			a.checkFile()
		}
	}
}

// commitForm rips where every field stands, the cursor on the first refused
// field where one does not; again over patterns no rip of this session wrote
// asks enter twice
func (a *tuiApp) commitForm() {
	f := &a.form
	line, ok := a.checkForm()
	if !ok {
		for i, w := range f.why {
			if w != "" {
				f.focus = i
				break
			}
		}
		return
	}
	name := strings.TrimSpace(f.field[formName].Value())
	if f.againOf == name && a.s.rips[name] == nil && len(a.s.ripWrote(name)) > 0 && !f.armed {
		f.armed = true
		f.note = name + "'s patterns are of no rip of this session: enter again rips in their place"
		return
	}
	f.open, a.files.open = false, false
	if a.exec(line) != nil {
		f.open = true // refused at once: the form stays, the log says why
	}
}

// renderRipForm lays the form over the screen: a row a field, its value and
// what it takes or why it is refused; under them what the file is, the
// focused field's refusal whole, and what enter asks again
func (a *tuiApp) renderRipForm(root tui.Region) {
	f := &a.form
	th := &a.theme
	title := "rip"
	if f.againOf != "" {
		title = "rip again, in the place of " + f.againOf
	}
	c := th.overlay(root, title, th.Selected, min(root.W-2, 100), min(root.H, formFields+8))
	if c.W < 30 || c.H < 3 {
		return
	}
	const labW = 7
	midi := f.formMIDI()
	most := ripMostBars(nil)
	if m, err := audio.ParseMeter(strings.TrimSpace(f.field[formMeter].Value())); err == nil && !midi {
		most = ripMostBars(&m)
	}
	lead := a.s.lead.String()
	hints := [formFields]string{
		formFile:  "",
		formName:  "its patterns: " + strings.TrimSpace(f.field[formName].Value()) + "_beat_1 and on",
		formBars:  fmt.Sprintf("a pattern's bars, 1 to %d (%d)", most, min(4, most)),
		formBPM:   fmt.Sprintf("%d to %d (as heard)", audio.MinBPM, audio.MaxBPM),
		formMeter: "as 3/4 or 6/8 (as heard)",
		formLead:  "sung busy high low loud soft long short (" + lead + ")",
		formDrums: "space turns them off",
	}
	if f.nodrums {
		hints[formDrums] = "space turns them on"
	}
	if midi {
		hints[formBPM], hints[formMeter], hints[formLead] = "the score's own", "the score's own", "the score's own"
	}
	rows := min(formFields, c.H)
	for i := range rows {
		focused := i == f.focus
		labFg := th.HintFg
		if focused {
			labFg = th.HeaderFg
		}
		c.Text(0, i, formLabels[i], labFg, th.Bg, terminal.AttrNone)
		valW := 8
		switch i {
		case formFile:
			valW = max(c.W-labW-2, 8)
		case formName:
			valW = min(max(c.W-labW-40, 16), maxRipName+1)
		}
		box := c.Sub(labW, i, valW, 1)
		switch {
		case i == formDrums:
			v := "on"
			if f.nodrums {
				v = "off"
			}
			bg := th.Bg
			if focused {
				bg = th.CursorBg
			}
			box.Text(0, 0, tui.PadRight(v, valW), th.Fg, bg, terminal.AttrNone)
		case f.shut(i):
			box.Text(0, 0, tui.PadRight("—", valW), th.Unselected, th.Bg, terminal.AttrNone)
		case focused:
			f.field[i].AdjustScroll(valW)
			box.TextField(f.field[i], tui.TextFieldOpts{Focused: true, Border: tui.LineNone})
		default:
			box.Text(0, 0, tui.PadRight(tui.TruncateLeft(f.field[i].Value(), valW), valW), th.Fg, th.FocusBg, terminal.AttrNone)
		}
		hint, fg := hints[i], th.Unselected
		if f.why[i] != "" {
			hint, fg = f.why[i], th.Error
		}
		x := labW + valW + 2
		c.Text(x, i, tui.Truncate(hint, max(c.W-x, 0)), fg, th.Bg, terminal.AttrNone)
	}
	y := rows + 1
	msg := func(s string, fg color.RGB) {
		for _, w := range tui.WrapText(s, max(c.W, 1)) {
			if y < c.H {
				c.Text(0, y, w, fg, th.Bg, terminal.AttrNone)
				y++
			}
		}
	}
	if f.about != "" && f.why[formFile] == "" {
		msg(filepath.Base(strings.TrimSpace(f.field[formFile].Value()))+": "+f.about, th.HintFg)
	}
	if w := f.why[f.focus]; w != "" {
		msg(formLabels[f.focus]+": "+w, th.Error)
	}
	if f.note != "" {
		msg(f.note, th.Warning)
	}
}

// formBar is the rip form's keys as the frame shows them
var formBar = []keyHelp{{"tab ↓", "next"}, {"⇧tab ↑", "previous"}, {"space", "drums"}, {"enter", "rip"}}

// formLine says what Enter rips, and under which name
func (a *tuiApp) formLine() string {
	f := &a.form
	file := filepath.Base(strings.TrimSpace(f.field[formFile].Value()))
	if f.againOf != "" {
		return "enter rips " + file + " again, in the place of " + f.againOf
	}
	return "enter rips " + file + " as " + strings.TrimSpace(f.field[formName].Value())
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

// wavHead reads what a WAV's header says without its samples: its rate, its
// channels and its seconds, refused where ReadWAV would refuse the header
func wavHead(path string) (rate, channels int, seconds float64, err error) {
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
