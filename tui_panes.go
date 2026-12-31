package stapes

// Data and render side of the TUI: log capture, Synth's list and the mix, the
// reflection-built tree of a row's fields, and the frame every screen stands
// in, the places on its first row and the keys on its last. The tree walks the
// same toml key space path.go addresses, so what it shows is exactly what
// set/add/del/unset can reach.

import (
	"cmp"
	"fmt"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/color"
	"github.com/lixenwraith/terminal"
	"github.com/lixenwraith/terminal/tui"
)

// --- log capture ---

// LogBuffer captures what a session says for the screen, the last max lines.
// A long verb writes it from its own goroutine while the screen reads it, so a
// lock guards it. A partial line (no trailing newline) is held until completed.
type LogBuffer struct {
	mu    sync.Mutex
	lines []string
	part  string
	max   int
	at    time.Time // when the newest line came
}

func NewLogBuffer(max int) *LogBuffer { return &LogBuffer{max: max} }

// logLines is the least a screen's log keeps: a transcript of some minutes whole
const logLines = 5000

// keep has the buffer hold n lines at least
func (l *LogBuffer) keep(n int) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.max = max(l.max, n)
}

// Lines is what the buffer holds, for a host whose screen never opened
func (l *LogBuffer) Lines() []string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return slices.Clone(l.lines)
}

// newest is the newest line and when it came, ok false while the buffer is empty
func (l *LogBuffer) newest() (line string, at time.Time, ok bool) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if len(l.lines) == 0 {
		return "", time.Time{}, false
	}
	return l.lines[len(l.lines)-1], l.at, true
}

// tail is the last n lines, fewer when the buffer holds fewer
func (l *LogBuffer) tail(n int) []string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return slices.Clone(l.lines[max(len(l.lines)-n, 0):])
}

func (l *LogBuffer) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.part += string(p)
	for {
		i := strings.IndexByte(l.part, '\n')
		if i < 0 {
			break
		}
		l.push(l.part[:i])
		l.part = l.part[i+1:]
	}
	return len(p), nil
}

func (l *LogBuffer) push(s string) {
	l.lines, l.at = append(l.lines, s), time.Now()
	if n := len(l.lines) - l.max; n > 0 {
		l.lines = slices.Delete(l.lines, 0, n)
	}
}

// --- selection ---

// kindNames are the entries of the list's kind, in document order
func (a *tuiApp) kindNames() []string {
	switch a.kind {
	case kindSound:
		return a.s.sounds.order
	case kindVoice:
		return a.s.voices.order
	}
	return a.s.pats.order
}

// listRow is a row of Synth's list: an entry of the list's kind, a song, or a
// pattern under the song that plays it
type listRow struct {
	name string
	song bool // a song's own row, which Enter opens and folds
	in   bool // a pattern under its song
}

// listRows are the list's rows: a kind's entries in document order, and of the
// patterns those no song plays, then each song, its patterns under it while it
// is open
func (a *tuiApp) listRows() []listRow {
	return a.rowsOf(func(song string) bool { return a.songOpen[song] })
}

// rowsOf are the list's rows with the patterns shown of each song open says
func (a *tuiApp) rowsOf(open func(song string) bool) []listRow {
	names := a.kindNames()
	rows := make([]listRow, 0, len(names)+len(a.s.songs.order))
	sung := map[string]bool{}
	if a.kind == kindPattern {
		for _, song := range a.s.songs.order {
			for _, p := range a.songPatterns(song) {
				sung[p] = true
			}
		}
	}
	for _, n := range names {
		if !sung[n] {
			rows = append(rows, listRow{name: n})
		}
	}
	if a.kind != kindPattern {
		return rows
	}
	for _, song := range a.s.songs.order {
		rows = append(rows, listRow{name: song, song: true})
		if open(song) {
			for _, p := range a.songPatterns(song) {
				rows = append(rows, listRow{name: p, in: true})
			}
		}
	}
	return rows
}

// songPatterns are the document's patterns a song plays, in the order its bars
// first name them
func (a *tuiApp) songPatterns(song string) []string {
	d, ok := a.s.songs.get(song)
	if !ok {
		return nil
	}
	var out []string
	for i := range d.Bars {
		for _, p := range d.Patterns(i) {
			if a.s.pats.has(p) && !slices.Contains(out, p) {
				out = append(out, p)
			}
		}
	}
	return out
}

// selRow is the row the list's cursor is on; false for an empty list
func (a *tuiApp) selRow() (listRow, bool) {
	rows := a.listRows()
	c := a.listCursor[a.kind]
	if c < 0 || c >= len(rows) {
		return listRow{}, false
	}
	return rows[c], true
}

func (a *tuiApp) selName() string {
	row, _ := a.selRow()
	return row.name
}

// addressableSel is the selection when a command can name it
func (a *tuiApp) addressableSel() (string, bool) {
	row, ok := a.selRow()
	if !ok {
		return "", false
	}
	if why := a.unnamable(row); why != "" {
		fmt.Fprintf(a.log, "error: %s\n", why)
		return "", false
	}
	return row.name, true
}

// unnamable is why no key works on an entry, "" for one a command can name: a loaded
// file may hold a name no line can say, or one a line takes for an entry of another
// kind, as sounds and voices are looked up before patterns
func (a *tuiApp) unnamable(row listRow) string {
	n, other := row.name, ""
	switch {
	case !addressable(n):
		return fmt.Sprintf("%q takes no key: a name with a blank, a dot or a # · rename it in its file", n)
	case !slices.Equal(splitArgs(n), []string{n}):
		return n + " takes no key: a command's line reads the \" in it as its own · rename it in its file"
	case n == "all" || n == "-":
		return fmt.Sprintf("%q takes no key: to a command it is every entry, or none · rename it in its file", n)
	case row.song:
	case a.kind != kindSound && a.s.sounds.has(n):
		other = "sound"
	case a.kind == kindPattern && a.s.voices.has(n):
		other = "voice"
	}
	if other == "" {
		return ""
	}
	return fmt.Sprintf("%s takes no key: a %s has the name too, and a line means that · rename one in its file", n, other)
}

// addressable rejects names the command grammar cannot express. Creation
// guards them out (badName); loaded files can still contain them, so the
// list shows such entries but macro keys refuse to build commands.
func addressable(n string) bool { return n != "" && !strings.ContainsAny(n, " \t.#") }

// cursorTo lands the list's cursor on an entry, opening the song a pattern is
// folded under; false when absent (the command that should have created it
// failed).
func (a *tuiApp) cursorTo(name string) bool {
	at := func() int {
		return slices.IndexFunc(a.listRows(), func(r listRow) bool { return r.name == name && !r.song })
	}
	i := at()
	if i < 0 && a.kind == kindPattern {
		for _, song := range a.s.songs.order {
			if slices.Contains(a.songPatterns(song), name) {
				a.songOpen[song] = true
				break
			}
		}
		i = at()
	}
	if i < 0 {
		return false
	}
	a.listCursor[a.kind] = i
	return true
}

// --- fields tree ---

// nodeMeta rides TreeNode.Data so key handlers know what is legal at the
// cursor without re-walking the spec.
type nodeMeta struct {
	segs  []string
	leaf  bool
	slice bool // slice field node (including empty)
	elem  bool // slice element node
	ro    bool // top-level name: registration identity, mv only
}

func (a *tuiApp) curMeta() (*nodeMeta, string) {
	if a.tree.Cursor < 0 || a.tree.Cursor >= len(a.nodes) {
		return nil, ""
	}
	n := &a.nodes[a.tree.Cursor]
	return n.Data.(*nodeMeta), n.Key
}

func (a *tuiApp) curExpandable() bool {
	if a.tree.Cursor < 0 || a.tree.Cursor >= len(a.nodes) {
		return false
	}
	return a.nodes[a.tree.Cursor].Expandable
}

func (a *tuiApp) buildNodes(name string) {
	a.nodes = a.nodes[:0]
	root, _, err := a.s.docRoot(name)
	if err != nil {
		return
	}
	a.walkStruct(name, reflect.ValueOf(root).Elem(), nil, 0, false)
}

// walkStruct emits one node per toml key, recursing into expanded
// composites. keysOf is alphabetical, matching MarshalSounds' key order, so
// the fields and a saved file read the same way. omitempty is read here:
// it is the exact serialization rule that makes a zero value mean "default".
func (a *tuiApp) walkStruct(name string, sv reflect.Value, segs []string, depth int, unset bool) {
	t := sv.Type()
	idx := tagIndex(t)
	for _, key := range keysOf(t) {
		f := t.Field(idx[key])
		oe := strings.Contains(f.Tag.Get("toml"), "omitempty")
		a.emitField(name, key, sv.Field(idx[key]), append(slices.Clone(segs), key), depth, unset, oe)
	}
}

// emitField renders one field. A nil pointer sub-table (Burst, Vibrato) is walked
// through its zero value so fields that do not exist yet can be browsed and edited
// (set's create-on-write resolve allocates on commit); the substituted subtree
// renders dimmed, as does a zero omitempty leaf, which a save omits as a default.
func (a *tuiApp) emitField(name, key string, fv reflect.Value, segs []string, depth int, unset, omitEmpty bool) {
	full := name + "." + strings.Join(segs, ".")
	for fv.Kind() == reflect.Pointer {
		if fv.IsNil() {
			unset = true
			fv = reflect.Zero(fv.Type().Elem())
			continue
		}
		fv = fv.Elem()
	}
	st := tui.Style{Fg: a.theme.Fg}
	if unset {
		st.Fg = a.theme.HintFg
	}
	sufSt := tui.Style{Fg: a.theme.HintFg}

	switch fv.Kind() {
	case reflect.Struct:
		exp := a.exp.IsExpanded(full)
		suf := summarize(fv)
		if unset {
			suf = "(unset)"
		}
		a.nodes = append(a.nodes, tui.TreeNode{
			Key: full, Label: key, Depth: depth,
			Expandable: true, Expanded: exp,
			Style: st, Suffix: suf, SuffixStyle: sufSt,
			Data: &nodeMeta{segs: segs},
		})
		if exp {
			a.walkStruct(name, fv, segs, depth+1, unset)
		}
	case reflect.Slice:
		n := fv.Len()
		exp := a.exp.IsExpanded(full) && n > 0
		// A list of names shows them; anything else its count, "(n)" not "[n]":
		// bus[1] read as "routed to bus 1" when it meant "one bus defined".
		suf := fmt.Sprintf("(%d)", n)
		if fv.Type().Elem().Kind() == reflect.String && n > 0 {
			words := make([]string, n)
			for i := range n {
				words[i] = fv.Index(i).String()
			}
			suf = "= " + strings.Join(words, " ")
		}
		a.nodes = append(a.nodes, tui.TreeNode{
			Key: full, Label: key, Depth: depth,
			Expandable: n > 0, Expanded: exp,
			Style: st, Suffix: suf, SuffixStyle: sufSt,
			Data: &nodeMeta{segs: segs, slice: true},
		})
		if exp {
			for i := range n {
				a.emitElem(name, fv.Index(i), append(slices.Clone(segs), strconv.Itoa(i)), i, depth+1, unset)
			}
		}
	default:
		lst, val := st, "= "+formatLeaf(fv)
		if omitEmpty && fv.IsZero() { // a save omits it, and what reads it takes its own default
			lst.Fg, val = a.theme.HintFg, val+" (unset)"
		}
		a.nodes = append(a.nodes, tui.TreeNode{
			Key: full, Label: key, Depth: depth,
			Style: lst, Suffix: val, SuffixStyle: sufSt,
			Data: &nodeMeta{segs: segs, leaf: true, ro: depth == 0 && key == "name"},
		})
	}
}

func (a *tuiApp) emitElem(name string, ev reflect.Value, segs []string, i, depth int, unset bool) {
	full := name + "." + strings.Join(segs, ".")
	st := tui.Style{Fg: a.theme.Fg}
	if unset {
		st.Fg = a.theme.HintFg
	}
	sufSt := tui.Style{Fg: a.theme.HintFg}
	label := "[" + strconv.Itoa(i) + "]"

	if ev.Kind() == reflect.Struct {
		exp := a.exp.IsExpanded(full)
		a.nodes = append(a.nodes, tui.TreeNode{
			Key: full, Label: label, Depth: depth,
			Expandable: true, Expanded: exp,
			Style: st, Suffix: summarize(ev), SuffixStyle: sufSt,
			Data: &nodeMeta{segs: segs, elem: true},
		})
		if exp {
			a.walkStruct(name, ev, segs, depth+1, unset)
		}
		return
	}
	a.nodes = append(a.nodes, tui.TreeNode{
		Key: full, Label: label, Depth: depth,
		Style: st, Suffix: "= " + formatLeaf(ev), SuffixStyle: sufSt,
		Data: &nodeMeta{segs: segs, leaf: true, elem: true},
	})
}

// summarize picks a distinguishing field for a composite's suffix, so a list
// of layers or procs is scannable without expanding each one. Generic on
// purpose: the preference list covers Source/Proc (kind), Layer/Bus (name),
// TrackDef (instr), StepDef (pos) without naming any of those types.
var summaryPref = []string{"name", "kind", "instr", "pos"}

func summarize(sv reflect.Value) string {
	idx := tagIndex(sv.Type())
	for _, k := range summaryPref {
		fi, ok := idx[k]
		if !ok {
			continue
		}
		f := sv.Field(fi)
		switch f.Kind() {
		case reflect.String:
			if s := f.String(); s != "" {
				return s
			}
		case reflect.Int:
			return strconv.FormatInt(f.Int(), 10) // pos 0 is the downbeat: always show
		}
	}
	return ""
}

// leafPrefill reads the current document value for the edit field. A path
// through an unset pointer chain has no value yet — return empty and let
// set's create-on-write resolve allocate it on commit.
func (a *tuiApp) leafPrefill(name string, segs []string) string {
	root, _, err := a.s.docRoot(name)
	if err != nil {
		return ""
	}
	v, err := resolve(reflect.ValueOf(root), segs, false)
	if err != nil {
		return ""
	}
	for v.Kind() == reflect.Pointer {
		if v.IsNil() {
			return ""
		}
		v = v.Elem()
	}
	if v.Kind() == reflect.String {
		return v.String() // unquoted: formatLeaf's quotes would round-trip into the value
	}
	return formatLeaf(v)
}

// --- render ---

func (a *tuiApp) render() {
	w, h := a.w, a.h
	if w <= 0 || h <= 0 {
		return
	}
	if len(a.cells) != w*h {
		a.cells = make([]terminal.Cell, w*h)
	}
	// While a verb runs on its goroutine the session is its, so the frame it
	// found stays and only what reads nothing of the session is drawn again
	if a.busy != "" {
		a.drawBusy(w, h)
		a.flush(w, h)
		return
	}
	a.sig = a.engineSig()
	a.draw(w, h)
	a.flush(w, h)
}

// drawNow lays the frame out as the session stands, before a long verb takes
// the session over: the frame that stays while it runs
func (a *tuiApp) drawNow() {
	if a.w <= 0 || a.h <= 0 {
		return
	}
	if len(a.cells) != a.w*a.h {
		a.cells = make([]terminal.Cell, a.w*a.h)
	}
	a.sig = a.engineSig()
	a.draw(a.w, a.h)
}

// draw lays the frame out into the cells: the places and the engine's state on
// the first row, the place's body, and under it the log's last line, the line
// that says what Enter does and the keys
func (a *tuiApp) draw(w, h int) {
	for i := range a.cells {
		a.cells[i] = terminal.Cell{Rune: ' ', Fg: a.theme.Fg, Bg: a.theme.Bg}
	}
	root := tui.NewRegion(a.cells, w, 0, 0, w, h)
	if a.tooSmall() {
		a.renderTooSmall(root)
		return
	}

	header, rest := tui.Dock(root, tui.SideTop, 1)
	foot, body := tui.Dock(rest, tui.SideBottom, footH)
	a.renderHeader(header)
	switch {
	case a.help:
		a.renderHelp(body)
	case a.mode == modeCommand:
		a.renderConsole(body)
	case a.view == viewEdit:
		a.renderEditor(body)
	case a.view == viewRip:
		a.renderRip(body)
	default:
		a.renderSynth(body)
	}
	a.renderFoot(foot)
}

// renderTooSmall centers the shortfall, each line wrapped to the width there is,
// in place of the frame: nothing the keys would act on is drawn
func (a *tuiApp) renderTooSmall(r tui.Region) {
	type line struct {
		s  string
		fg color.RGB
	}
	var ls []line
	add := func(s string, fg color.RGB) {
		for _, w := range wrapped(s, max(r.W-2, 1)) {
			ls = append(ls, line{w, fg})
		}
	}
	add(fmt.Sprintf("stapes needs a terminal of at least %d×%d", minW, minH), a.theme.Warning)
	add(fmt.Sprintf("this one is %d×%d", a.w, a.h), a.theme.Fg)
	if a.busy != "" {
		add(a.busyArgs[0]+" runs on meanwhile", a.theme.Fg)
	}
	if q, _, _ := strings.Cut(a.quitAsk, " · "); a.quitArmed { // what else it offers is of a screen that takes keys
		add(q, a.theme.Warning)
	} else {
		add("enlarge it to go on, or ^Q to quit", a.theme.HintFg)
	}
	y := max((r.H-len(ls))/2, 0)
	for i, l := range ls {
		r.TextCenter(y+i, l.s, l.fg, a.theme.Bg, terminal.AttrNone)
	}
}

// renderHeader names the two places on the left, the one the keys are in lit, and
// the engine's state on the right, dropping the least important sections first
// when narrow
func (a *tuiApp) renderHeader(r tui.Region) {
	th := &a.theme
	r.Fill(th.HeaderBg)
	r.Text(1, 0, "stapes", th.HeaderFg, th.HeaderBg, terminal.AttrBold)
	tw := 10
	for i, place := range []string{"Synth", "Rip"} {
		fg, bg, attr := th.HintFg, th.HeaderBg, terminal.AttrNone
		if (a.view == viewRip) == (i == 1) {
			fg, bg, attr = th.HeaderBg, th.HeaderFg, terminal.AttrBold
		}
		r.Text(tw, 0, " "+place+" ", fg, bg, attr)
		tw += len(place) + 3
	}

	lab := tui.Style{Fg: th.HintFg}
	val := tui.Style{Fg: th.HeaderFg}
	warn := tui.Style{Fg: th.Warning}
	g := a.sig
	sym := "■"
	if g.running {
		sym = "▶"
	}
	secs := []tui.BarSection{
		{Value: sym + " " + transportPos(g.bar, g.step, g.meter), ValueStyle: val, Priority: 5},
		{Label: "bpm ", Value: strconv.Itoa(a.s.bpm), LabelStyle: lab, ValueStyle: val, Priority: 4},
		{Value: a.s.keyName(), ValueStyle: val, Priority: 2},
	}
	if g.musicMuted {
		secs = append(secs, tui.BarSection{Value: "music muted", ValueStyle: warn, Priority: 5})
	}
	if n := len(a.s.sounds.dirty) + len(a.s.voices.dirty) + len(a.s.pats.dirty); n > 0 {
		secs = append(secs, tui.BarSection{Label: "unapplied ", Value: strconv.Itoa(n), LabelStyle: lab, ValueStyle: warn, Priority: 3})
	}
	be := g.backend
	if g.silent || be == "" {
		be = "silent"
	}
	secs = append(secs, tui.BarSection{Value: be, ValueStyle: lab, Priority: 1})
	r.Sub(tw, 0, r.W-tw, 1).StatusBar(0, secs, tui.BarOpts{Theme: th.widgets(), Align: tui.BarAlignRight,
		SepStyle: tui.Style{Fg: th.Border}})
}

// transportPos is a playhead in bars of meter m as bar.beat.sixteenth, counting
// from one, the beat the one the bar is felt in: 6/8's dotted quarter
func transportPos(bar int64, step int, m audio.Meter) string {
	in := step % m.Steps()
	_, per := m.Felt()
	return fmt.Sprintf("%d.%d.%d", bar+1, in/per+1, in%per+1)
}

// wideW is the width from which the mix, or a row's fields, stand beside the
// list. Under it one thing has the width: the list, the mix on the rows its
// entries leave, or the fields while the keys are in them.
const wideW = 80

// renderSynth lays Synth out with no frame around anything: the lists named on
// the first row, the one shown lit, and on the last row what is unsaved, when
// something is. Beside a list of entries stands the mix, or the fields of the
// row: a sound's and a voice's all along, a pattern's while the keys are in
// them. The files have the width, and under wideW so does whatever is shown.
func (a *tuiApp) renderSynth(r tui.Region) {
	th := &a.theme
	x := 1
	counts := [kindCount]int{len(a.s.pats.order), len(a.s.sounds.order), len(a.s.voices.order)}
	for k := 0; k <= kindCount; k++ {
		if k > 0 {
			r.Text(x, 0, " · ", th.Border, th.Bg, terminal.AttrNone)
			x += 3
		}
		tab, lit := "files", a.files.open
		if k < kindCount {
			tab, lit = fmt.Sprintf("%ss %d", kindWord(k), counts[k]), k == a.kind && !a.files.open
		}
		fg, attr := th.HintFg, terminal.AttrNone
		if lit {
			fg, attr = th.HeaderFg, terminal.AttrBold
		}
		r.Text(x, 0, tab, fg, th.Bg, attr)
		x += columns(tab)
	}
	a.listCursor[a.kind] = min(max(a.listCursor[a.kind], 0), max(len(a.listRows())-1, 0)) // which the mix goes by
	rest := r.Sub(0, 1, r.W, r.H-1)
	if docs := a.unsaved(); len(docs) > 0 {
		var last tui.Region
		last, rest = tui.Dock(rest, tui.SideBottom, 1)
		say := "● unsaved " + strings.Join(docs, " and ")
		if a.mode == modeNormal {
			say += " · ^S saves"
		}
		last.Text(1, 0, fitEnd(say, last.W-2), th.Warning, th.Bg, terminal.AttrNone)
	}
	in := a.focus == focusFields
	switch {
	case a.files.open:
		a.renderFiles(rest)
		return
	case in && r.W < wideW:
		a.renderFields(rest.Sub(1, 0, rest.W-2, rest.H))
		return
	case a.focus == focusMix && r.W < wideW:
		a.renderMix(rest.Sub(0, 0, rest.W-1, rest.H), 0)
		return
	case r.W < wideW:
		if a.kind == kindPattern { // the heads, the entries or the word that there are none, a blank row
			rest = a.stackBelow(rest, max(len(a.listRows()), 2)+2)
		}
		a.renderList(rest)
		return
	}
	listR, sideR := tui.Dock(rest, tui.SideLeft, min(max(r.W*2/5, 30), 52)-2)
	a.renderList(listR)
	if in || a.kind != kindPattern && a.selName() != "" && a.focus != focusMix {
		a.renderFields(sideR.Sub(1, 0, sideR.W-1, sideR.H))
		return
	}
	a.renderMix(sideR, a.mixFrom())
}

// column is one fixed-width field of a list row after the name
type column struct {
	head string
	w    int
}

// renderList draws the list under its columns' heads, a mark on the cursor's row
func (a *tuiApp) renderList(r tui.Region) {
	th := &a.theme
	rows := a.listRows()
	if len(rows) == 0 {
		r.TextBlock(1, 1, "empty — n makes one, ^O loads a document, :builtin "+kindWord(a.kind)+" brings the built-ins in", th.HintFg, th.Bg, terminal.AttrNone)
		return
	}
	cols := []column{{"role", 6}, {"steps", 5}, {"trk", 3}}
	switch a.kind {
	case kindSound:
		cols = []column{{"role", 4}, {"layer", 5}, {"secs", 5}}
	case kindVoice:
		cols = []column{{"wave", 6}, {"level", 5}}
	}
	// Columns drop from the right until the name keeps a dozen cells
	avail := r.W - 3
	for len(cols) > 0 && avail-colsWidth(cols) < 12 {
		cols = cols[:len(cols)-1]
	}
	nameW := max(avail-colsWidth(cols), 1)
	r.Text(3, 0, rowText("name", nameW, cols, func(c column) string { return c.head }), th.HintFg, th.Bg, terminal.AttrNone)
	list := r.Sub(0, 1, r.W, r.H-1)

	items := make([]tui.ListItem, len(rows))
	for i, row := range rows {
		items[i] = a.listItem(row, nameW, cols)
	}
	c := a.listCursor[a.kind]
	a.listPageH = list.H
	a.listScroll[a.kind] = tui.AdjustScroll(c, a.listScroll[a.kind], list.H, len(items))
	top := a.listScroll[a.kind]
	cur := th.FocusBg
	switch a.focus {
	case focusMix: // which has the one cursor
		c = -1
	case focusMain:
		cur = th.CursorBg
	}
	list.List(items, c, top, tui.ListOpts{Idle: a.focus != focusMain, Theme: th.widgets()})
	for y, row := range rows[top:min(top+list.H, len(rows))] {
		bg := th.Bg
		if top+y == c {
			bg = cur
			list.Cell(0, y, '›', th.Selected, cur, terminal.AttrBold)
		}
		if a.kind == kindPattern && !row.song && a.s.pats.isDirty(row.name) && a.slotOf(row.name) >= 0 { // its slot's number has the star's place
			list.Cell(items[top+y].Indent+1, y, '*', th.Warning, bg, terminal.AttrNone)
		}
	}
}

// listItem is a row as the list draws it: a song under the mark of whether it is
// open, or an entry's name and columns, its icon the slot it plays in, or a star
// while it is unapplied
func (a *tuiApp) listItem(row listRow, nameW int, cols []column) tui.ListItem {
	th := &a.theme
	n := row.name
	it := tui.ListItem{Indent: 1, TextStyle: tui.Style{Fg: th.Fg}}
	if row.song {
		return a.songItem(n, nameW+colsWidth(cols))
	}
	if row.in {
		it.Indent, nameW = 3, nameW-2
	}
	var field func(column) string
	switch a.kind {
	case kindVoice:
		d, _ := a.s.voices.get(n)
		field = func(c column) string {
			if c.head == "wave" {
				return cmp.Or(d.Wave, "sine")
			}
			return strconv.FormatFloat(cmp.Or(d.Level, 1), 'f', 2, 64)
		}
		if a.s.voices.isDirty(n) {
			it.Icon, it.IconStyle = '*', tui.Style{Fg: th.Warning}
		}
	case kindSound:
		d, _ := a.s.sounds.get(n)
		role := "sfx"
		if i, ok := audio.InstrumentByName(n); ok && i.IsDrum() {
			role = "drum"
		}
		field = func(c column) string {
			switch c.head {
			case "role":
				return role
			case "layer":
				return strconv.Itoa(len(d.Layer))
			}
			return strconv.FormatFloat(soundDur(d), 'f', 2, 64)
		}
		if a.s.sounds.isDirty(n) {
			it.Icon, it.IconStyle = '*', tui.Style{Fg: th.Warning}
		}
	default:
		d, _ := a.s.pats.get(n)
		field = func(c column) string {
			switch c.head {
			case "role":
				return cmp.Or(d.Role, "-")
			case "steps":
				return strconv.Itoa(d.Steps)
			}
			return strconv.Itoa(len(d.Track))
		}
		dirty := a.s.pats.isDirty(n)
		if dirty {
			it.Icon, it.IconStyle = '*', tui.Style{Fg: th.Warning}
		}
		if si := a.slotOf(n); si >= 0 {
			it.Icon, it.IconStyle = rune('0'+si), tui.Style{Fg: th.Selected}
			if a.sig.muted[si] { // silent, as the mix draws it
				it.Icon, it.IconStyle.Fg = '×', th.Unselected
			}
			if dirty {
				it.IconStyle.Fg = th.Warning
			}
		}
	}
	it.Text = rowText(n, nameW, cols, field)
	return it
}

// songItem is a song's row: whether its patterns are shown under it, and its bars
func (a *tuiApp) songItem(n string, nameW int) tui.ListItem {
	th := &a.theme
	d, _ := a.s.songs.get(n)
	it := tui.ListItem{Indent: 1, Icon: '▶', IconStyle: tui.Style{Fg: th.HintFg}, TextStyle: tui.Style{Fg: th.HeaderFg, Attr: terminal.AttrBold}}
	if a.songOpen[n] {
		it.Icon = '▼'
	}
	bars := " song · " + plural(len(d.Bars), "bar")
	it.Text = fitName(n, max(nameW-columns(bars), 8)) + bars
	return it
}

// unapplied is whether the list's entry has an edit the registry lacks
func (a *tuiApp) unapplied(n string) bool {
	switch a.kind {
	case kindSound:
		return a.s.sounds.isDirty(n)
	case kindVoice:
		return a.s.voices.isDirty(n)
	}
	return a.s.pats.isDirty(n)
}

// registered is whether the list's entry n was ever applied, so that the registry
// holds a copy of it
func (a *tuiApp) registered(n string) bool {
	switch a.kind {
	case kindSound:
		return audio.SoundDefByName(n) != nil
	case kindVoice:
		return audio.VoiceDefByName(n) != nil
	}
	return audio.PatternIDByName(n) != audio.PatternSilence
}

func colsWidth(cols []column) int {
	w := 0
	for _, c := range cols {
		w += c.w + 1
	}
	return w
}

// rowText lays a name and its columns out at fixed widths, the columns right-aligned
func rowText(name string, nameW int, cols []column, field func(column) string) string {
	var b strings.Builder
	b.WriteString(tui.PadRight(fitName(name, nameW), nameW))
	for _, c := range cols {
		b.WriteByte(' ')
		b.WriteString(tui.PadLeft(fitEnd(field(c), c.w), c.w))
	}
	return b.String()
}

// slotRoles name what each sequencer slot plays, as a pattern's role names it
var slotRoles = [audio.MusicSlots]string{"rhythm", "melody", "fill", "bass"}

// renderMix shows what each slot sounds on one timeline, under a line that says
// whether the mix plays: as many bars of the sequencer's four-bar cycle as fit,
// around the playhead. Its rows, each slot's title and tracks, part the slots by a
// blank row where they fit, and else start at the title that leaves slot from whole on
// screen, or where the keys are in it follow its cursor, those out of view counted.
func (a *tuiApp) renderMix(r tui.Region, from int) {
	th := &a.theme
	margin := r.Sub(0, 1, 1, r.H-1) // the cursor's mark, the titles taking their whole column
	r = r.Sub(1, 0, r.W-1, r.H)
	if r.H < 2 || r.W < mixLabW+4 {
		return
	}
	state := "stopped"
	switch al := a.s.alone; {
	case al != nil && al.resume:
		state = "waits while " + al.name + " plays alone"
	case al != nil:
		state = al.name + " plays alone"
	case a.sig.musicMuted:
		state = "muted, :mute none lets it sound"
	case a.sig.running:
		state = "playing"
	}
	if a.view == viewList && a.focus == focusMain {
		state += " · x for its keys"
	}
	body := r.Sub(0, 1, r.W, r.H-1)
	rows, at := a.mixOn()
	top, spare := 0, 0
	in := a.view == viewList && a.focus == focusMix
	switch {
	case len(rows) <= body.H:
		spare = min((body.H-len(rows))/audio.MusicSlots, 1)
	case in:
		a.mixTop = tui.AdjustScroll(at, a.mixTop, body.H, len(rows))
		top = a.mixTop
	default:
		// From the first slot's title that leaves the slot wanted whole on screen
		end := len(rows)
		if from+1 < audio.MusicSlots {
			end = slices.Index(rows, mixRow{from + 1, -1})
		}
		for s := 0; s <= from && end-top > body.H; s++ {
			top = slices.Index(rows, mixRow{s, -1})
		}
	}
	if below := len(rows) - top - body.H; below > 0 || top > 0 {
		state = fmt.Sprintf("↑%d ↓%d rows · ", top, max(below, 0)) + state
	}
	r.Text(0, 0, "the mix", th.HeaderFg, th.Bg, terminal.AttrBold)
	r.Text(8, 0, fitParts("· "+state, r.W-8), th.HintFg, th.Bg, terminal.AttrNone)
	tl := fitTimeline(body.W-mixLabW, a.sig.meter)
	for i, y := top, 0; i < len(rows) && y < body.H; i, y = i+1, y+1 {
		if rows[i].trk < 0 && i > top {
			y += spare
		}
		cur := in && i == at
		if cursor := margin.Sub(0, y, 1, 1); cur {
			cursor.Cell(0, 0, '›', th.Selected, th.CursorBg, terminal.AttrBold)
		}
		a.drawMixRow(body.Sub(0, y, body.W, 1), rows[i], tl, cur)
	}
}

// mixFrom is the slot the mix starts at when its rows do not all fit: the one
// the pattern in hand, or the list's selection, plays in or would
func (a *tuiApp) mixFrom() int {
	switch row, ok := a.selRow(); {
	case a.view == viewEdit && a.ed != nil:
		return a.homeSlot(a.ed.name)
	case ok && a.kind == kindPattern && !row.song:
		return a.homeSlot(row.name)
	}
	return 0
}

// mixRow is a row of the mix: a slot's title, trk -1, or one of its tracks
type mixRow struct{ slot, trk int }

// mixRows are the mix's rows for what the slots play
func (a *tuiApp) mixRows() []mixRow {
	rows := make([]mixRow, 0, 4*audio.MusicSlots)
	for slot, id := range a.sig.slots {
		rows = append(rows, mixRow{slot, -1})
		if p := audio.GetPattern(id); p != nil && p.Steps > 0 {
			for t := range p.Tracks {
				rows = append(rows, mixRow{slot, t})
			}
		}
	}
	return rows
}

// mixLabW is the mix's column of slot numbers and roles, and under them the
// tracks' instruments
const mixLabW = 14

// timeline is a window of the sequencer's four-bar cycle: bars of meter m, of cw
// cells a step, a gap between the beats the bar is felt in
type timeline struct {
	bars, cw int
	m        audio.Meter
}

// fitTimeline shows the most bars of meter m that fit w, then widens their steps
func fitTimeline(w int, m audio.Meter) timeline {
	_, per := m.Felt()
	width := func(t timeline) int {
		n := t.bars * m.Steps()
		return n*t.cw + n/per - 1
	}
	t := timeline{bars: 1, cw: 1, m: m}
	for _, b := range []int{4, 2} {
		if width(timeline{b, 1, m}) <= w {
			t.bars = b
			break
		}
	}
	for t.cw < 3 && width(timeline{t.bars, t.cw + 1, m}) <= w {
		t.cw++
	}
	return t
}

// drawMixRow draws a row of the mix: a slot's number and role with what it plays,
// whether it is muted, and under which group, motif and tiers, or one of its
// tracks along the timeline, the pattern repeating as it plays; the cursor's marked
func (a *tuiApp) drawMixRow(r tui.Region, row mixRow, tl timeline, cursor bool) {
	g, th := a.sig, &a.theme
	pat := audio.GetPattern(g.slots[row.slot])
	labBg := th.Bg
	if cursor {
		labBg = th.CursorBg
		r.Sub(0, 0, mixLabW-1, 1).Fill(labBg)
	}
	if row.trk < 0 {
		r.Text(0, 0, fmt.Sprintf("slot %d %s", row.slot, slotRoles[row.slot]), th.HeaderFg, labBg, terminal.AttrBold)
		x := mixLabW
		put := func(s string, fg color.RGB, attr terminal.Attr) {
			s = fitEnd(s, r.W-x)
			r.Text(x, 0, s, fg, th.Bg, attr)
			x += columns(s)
		}
		muted := ""
		if g.muted[row.slot] {
			muted = " · muted"
		}
		waits := ""
		if next := g.asked[row.slot]; g.running && next != g.slots[row.slot] {
			waits = " · then " + patName(next) + ", from its bar line"
			if next == audio.PatternSilence {
				waits = " · out from its bar line"
			}
		}
		if pat == nil || pat.Steps <= 0 {
			put("-", th.Unselected, terminal.AttrNone)
			put(muted, th.Warning, terminal.AttrBold)
			put(waits, th.HintFg, terminal.AttrNone)
			return
		}
		var tiers []string
		for t := range audio.IntensityCount {
			if pat.Tiers&(1<<t) != 0 {
				tiers = append(tiers, audio.Intensity(t).String())
			}
		}
		info := ""
		for _, s := range []string{strings.Join(pat.Groups, "+"), pat.Motif, strings.Join(tiers, " ")} {
			if s != "" {
				info += " · " + s
			}
		}
		if bar := pat.Meter.Steps(); pat.Steps/bar > 1 {
			info += fmt.Sprintf(" · bar %d/%d", g.step%pat.Steps/bar+1, pat.Steps/bar)
		}
		put(fitEnd(pat.Name, r.W-x-columns(muted)), th.Fg, terminal.AttrNone)
		put(muted, th.Warning, terminal.AttrBold)
		put(waits+info, th.HintFg, terminal.AttrNone)
		return
	}
	if pat == nil || pat.Steps <= 0 || row.trk >= len(pat.Tracks) {
		return
	}
	tr := &pat.Tracks[row.trk]
	sounds, labFg := g.tracks[row.slot].sounds(row.trk), th.HintFg
	switch {
	case !sounds:
		labFg = th.Unselected
	case g.tracks[row.slot].soloed&(1<<row.trk) != 0:
		labFg = th.Selected
	}
	if !sounds {
		r.Cell(1, 0, '×', labFg, labBg, terminal.AttrNone)
	}
	r.Text(2, 0, fitName(fmt.Sprintf("%d %s", row.trk, a.voiceWord(audio.InstrumentName(tr.Instr), pat.Name)), mixLabW-3), labFg, labBg, terminal.AttrNone)
	bar := tl.m.Steps()
	_, per := tl.m.Felt()
	span := tl.bars * bar
	first := g.step - g.step%span // the window holding the playhead
	for i := range span {
		c := first + i
		pos := c % pat.Steps
		var vel float64
		for _, ev := range tr.Events {
			if ev.Pos == pos {
				vel = max(vel, ev.Vel)
			}
		}
		ch, fg := velGlyph(vel), th.Fg
		switch {
		case vel == 0:
			ch, fg = '·', th.Unselected
		case g.muted[row.slot] || !sounds:
			fg = th.Unselected
		}
		bg := th.Bg
		if g.running && c == g.step {
			bg = th.CursorBg
		}
		x := mixLabW + i*tl.cw + i/per
		if i > 0 && i%bar == 0 {
			r.Cell(x-1, 0, '│', th.Border, th.Bg, terminal.AttrNone)
		}
		for k := range tl.cw {
			c := ch
			if k > 0 && (vel == 0 || k == tl.cw-1) {
				c = ' ' // a hit fills its step but its last cell; a rest shows one dot
			}
			r.Cell(x+k, 0, c, fg, bg, terminal.AttrNone)
		}
	}
}

// velGlyph draws a velocity as a block's height
func velGlyph(v float64) rune { return meterGlyph(v, 1, 0) }

// logLines wraps the log to width w, oldest first
func (a *tuiApp) logLines(w int) []string {
	if a.wrapW != w || len(a.wraps) > 2*logLines {
		a.wrapW, a.wraps = w, map[string][]string{}
	}
	var out []string
	for _, l := range a.log.Lines() {
		rows, known := a.wraps[l]
		if !known {
			rows = wrapped(l, max(w, 1))
			a.wraps[l] = rows
		}
		out = append(out, rows...)
	}
	return out
}

// renderConsole fills the body with the log while the command line is open, its
// last line over the line being typed
func (a *tuiApp) renderConsole(r tui.Region) {
	lines := a.logLines(r.W - 2)
	if a.logScroll > 0 { // scrolled back, it stays on its lines as more come
		a.logScroll += max(len(lines)-a.logTotal, 0)
	}
	a.logTotal = len(lines)
	a.logScroll = min(a.logScroll, max(len(lines)-r.H, 0))
	start := max(len(lines)-r.H-a.logScroll, 0)
	off := max(r.H-len(lines), 0)
	for y := 0; off+y < r.H && start+y < len(lines); y++ {
		l := lines[start+y]
		r.Text(1, off+y, l, a.logFg(l), a.theme.Bg, terminal.AttrNone)
	}
}

// renderMessage is the frame's row for what was said: a question a second press of
// its key answers, for as long as it is asked, else what a prompt takes, else the
// log's last line
func (a *tuiApp) renderMessage(r tui.Region) {
	if q := a.question(); q != "" {
		r.Text(1, 0, fitParts(q, r.W-2), a.theme.Warning, a.theme.Bg, terminal.AttrBold)
		return
	}
	if a.mode == modeCommand {
		return // the log itself is over the command line
	}
	if a.mode == modePick {
		r.Text(1, 0, fitParts(a.asks, r.W-2), a.theme.Warning, a.theme.Bg, terminal.AttrBold)
		return
	}
	if a.mode == modePrompt && a.promptHint != "" {
		r.Text(1, 0, fitParts(a.promptHint, r.W-2), a.theme.HintFg, a.theme.Bg, terminal.AttrNone)
		return
	}
	line, at, ok := a.log.newest()
	if !ok || line == a.asked { // asked no longer
		return
	}
	until := at.Add(noteShows)
	if a.logFg(line) == a.theme.Error {
		until = at.Add(errorShows)
	}
	if !time.Now().Before(until) {
		return // gone from the line; : shows the log
	}
	a.msgUntil = until
	if columns(line) > r.W-2 {
		line = shortPaths(line)
	}
	r.Text(1, 0, fitParts(line, r.W-2), a.logFg(line), a.theme.Bg, terminal.AttrNone)
}

// shortPaths leaves the last name of each whole path in a line, as the log over the
// body shows the rest: a folder's length would push what is said of the file out
func shortPaths(s string) string {
	const ends = `/:,;"`
	words := strings.Split(s, " ")
	var out []string
	for i := 0; i < len(words); i++ {
		if !strings.HasPrefix(strings.TrimLeft(words[i], `"`), "/") {
			out = append(out, words[i])
			continue
		}
		// a folder's name may hold blanks: on to the last word with a folder's end in it
		last := i
		for j := i + 1; j < len(words) && filepath.Ext(strings.TrimRight(words[j-1], ends)) == "" && !strings.HasPrefix(words[j], "/"); j++ {
			if strings.Contains(words[j], "/") {
				last = j
			}
		}
		w := words[last]
		if at := strings.LastIndexByte(strings.TrimRight(w, ends), '/'); at > 0 || last > i {
			w = "…" + w[max(at, 0):]
		}
		out, i = append(out, w), last
	}
	return strings.Join(out, " ")
}

// noteShows and errorShows are how long the line over the keys shows what the
// session said last, an error for longer; : shows all of it
const (
	noteShows  = 6 * time.Second
	errorShows = 15 * time.Second
)

// drawBusy lays the frame out while a verb runs, reading nothing of the
// session, which is the verb's: the frame the verb found, the log over the body
// while : shows it, and the bottom rows, which say what the verb last said, how
// long it has run and the keys that work meanwhile
func (a *tuiApp) drawBusy(w, h int) {
	th := &a.theme
	kept := a.busyW == w && len(a.busyFrame) == len(a.cells) // a screen that changed size is laid out again at the end
	if kept {
		copy(a.cells, a.busyFrame)
	} else {
		for i := range a.cells {
			a.cells[i] = terminal.Cell{Rune: ' ', Fg: th.Fg, Bg: th.Bg}
		}
	}
	root := tui.NewRegion(a.cells, w, 0, 0, w, h)
	if a.tooSmall() {
		a.renderTooSmall(root)
		return
	}
	header, rest := tui.Dock(root, tui.SideTop, 1)
	foot, body := tui.Dock(rest, tui.SideBottom, footH)
	if !kept {
		header.Fill(th.HeaderBg)
		header.Text(1, 0, "stapes", th.HeaderFg, th.HeaderBg, terminal.AttrBold)
		say := "the screen is laid out for its new size when " + a.busyArgs[0] + " ends"
		body.Text(1, 0, fitEnd(say, max(body.W-2, 0)), th.HintFg, th.Bg, terminal.AttrNone)
	}
	if ls := a.liveShown(); ls != nil && a.mode != modeCommand { // under the row of rips, which stays
		stack := body.Sub(0, 1, body.W, body.H-1)
		stack.Fill(th.Bg)
		a.renderRipLive(stack, ls)
	}
	if a.mode == modeCommand {
		body.Fill(th.Bg)
		a.renderConsole(body)
	}
	foot.Fill(th.Bg)
	a.renderBusyFoot(foot)
}

// renderBusyFoot is the rows under the body while a verb runs: the log's last
// line, which says what the verb last did, the verb with how long it has run
// and a mark turning each tick, or Esc's question, and the keys
func (a *tuiApp) renderBusyFoot(r tui.Region) {
	th := &a.theme
	verb := a.busyArgs[0]
	if q := a.question(); q != "" {
		r.Text(1, 0, fitParts(q, r.W-2), th.Warning, th.Bg, terminal.AttrBold)
	} else if a.mode != modeCommand {
		t := a.log.tail(2)
		if len(t) > 0 && t[len(t)-1] == a.asked { // a question withdrawn
			t = t[:len(t)-1]
		}
		if len(t) > 0 {
			said := t[len(t)-1]
			if len(a.busyArgs) > 1 { // a stage is said after its file's path, which the line under it names
				said = strings.Replace(said, a.busyArgs[1], filepath.Base(a.busyArgs[1]), 1)
			}
			r.Text(1, 0, fitParts(said, r.W-2), a.logFg(said), th.Bg, terminal.AttrNone)
		}
	}
	line := r.Sub(0, 1, r.W, 1)
	line.Fill(th.FocusBg)
	if a.stopAsk {
		ask := fmt.Sprintf("stop %s? · enter stops it at its next step · esc lets it run on", verb)
		line.Text(1, 0, fitParts(ask, max(line.W-2, 0)), th.Warning, th.FocusBg, terminal.AttrBold)
	} else {
		ran := time.Since(a.busySince)
		head := fmt.Sprintf("%c %s  ", `-\|/`[int(ran/tickEvery)%4], clock(ran.Seconds())) // drawn by a console's font too
		say := "> " + a.busy
		if a.stopSent {
			say = "stopping " + verb + " at its next step"
		}
		line.Text(1, 0, head, th.Warning, th.FocusBg, terminal.AttrBold)
		line.Text(1+columns(head), 0, fitEnd(say, max(line.W-2-columns(head), 0)), th.Fg, th.FocusBg, terminal.AttrNone)
	}
	keys, exits := a.busyBar(verb)
	a.renderBar(r.Sub(0, 2, r.W, 2), keys, exits)
}

// busyBar is the keys that work while a verb runs, and the way out
func (a *tuiApp) busyBar(verb string) (keys, exits []keyHelp) {
	log := keyHelp{":", "the log"}
	quit := []keyHelp{{"^Q", "quit"}}
	switch {
	case a.stopAsk:
		return []keyHelp{{"enter", "stop " + verb}}, append([]keyHelp{{"esc", "let it run"}}, quit...)
	case a.mode == modeCommand:
		return []keyHelp{{"PgUp PgDn", "scroll"}}, append([]keyHelp{{"esc", "the screen"}}, quit...)
	case a.stopSent || !canStop(a.busyArgs):
		return []keyHelp{log}, quit
	}
	stop := keyHelp{"esc", "stop " + verb}
	if ls := a.liveShown(); ls != nil && ls.rp != nil && a.ripOpen {
		depth := keyHelp{"t", "here"}
		if a.rv.here {
			depth.what = "whole"
		}
		if a.rv.open {
			return []keyHelp{{"esc", "close"}, {"↑↓", "lanes"}, {"←→", "time"}, {"G", "follow"}, log, depth, {"- =", "zoom"}}, quit
		}
		keys := []keyHelp{stop, {"↑↓", "rows"}, {"←→", "time"}, {"G", "follow"}, log, {"enter", "open"}, depth, {"- =", "zoom"}}
		if at := a.rv.rowAt(); at >= len(a.rv.rows) || len(a.rv.rows[at].lanes) == 0 { // a row that draws nothing yet
			keys = slices.Delete(keys, 5, 6)
		}
		return keys, quit
	}
	return []keyHelp{stop, log}, quit
}

func (a *tuiApp) logFg(l string) color.RGB {
	switch {
	case strings.HasPrefix(l, "> "):
		return a.theme.HintFg
	case strings.HasPrefix(l, "error:"):
		return a.theme.Error
	}
	return a.theme.Fg
}

// stackBelow gives what stands over the mix, the pattern in hand or a narrow
// screen's list, the rows it wants and the rest of the body to the mix, on a
// screen with rows to spare for it. It returns the rows above the mix.
func (a *tuiApp) stackBelow(r tui.Region, want int) tui.Region {
	if r.H-want < 3 { // the mix's line and a slot with a track
		return r
	}
	top, mix := tui.Dock(r, tui.SideTop, want)
	a.renderMix(mix.Sub(0, 0, mix.W-1, mix.H), a.mixFrom())
	return top
}

// fitParts fits a line of parts joined by " · " into w cells by dropping whole
// parts from its end, so that what stays reads whole. A first part too long is
// cut as any text is.
func fitParts(s string, w int) string {
	for columns(s) > w {
		i := strings.LastIndex(s, " · ")
		if i < 0 {
			return fitEnd(s, w)
		}
		s = s[:i]
	}
	return s
}

// footH is the frame's rows under the body: the log's last line, the line that
// says what Enter does, and two of keys
const footH = 4

// renderFoot draws the frame's rows under the body. A line being typed takes the
// place of the one that says what Enter does.
func (a *tuiApp) renderFoot(r tui.Region) {
	th := &a.theme
	a.renderMessage(r.Sub(0, 0, r.W, 1))
	line := r.Sub(0, 1, r.W, 1)
	switch a.mode {
	case modeCommand:
		typedField(line, a.cmdField, tui.TextFieldOpts{Prefix: ":", Focused: true, Theme: th.widgets()})
	case modeEdit, modePrompt:
		room := max(r.W/2, r.W-2-columns(a.editField.Value())) // half the row is the field's where it needs it
		pre := fitLabel(a.promptLabel, room)
		if a.mode == modeEdit {
			pre = fitStart(a.editPath, room-3) + " = " // the field's name is the path's end
		}
		typedField(line, a.editField, tui.TextFieldOpts{Prefix: pre, Focused: true, Theme: th.widgets()})
	case modePick: // under what is asked, the picks from here on
		line.Fill(th.HeaderBg)
	case modeAsk:
		line.Fill(th.FocusBg)
		line.Text(1, 0, fitParts(a.asks, line.W-2), th.Warning, th.FocusBg, terminal.AttrBold)
	default:
		line.Fill(th.FocusBg)
		s, fg := a.enterLine()
		line.Text(1, 0, fitParts(s, line.W-2), fg, th.FocusBg, terminal.AttrNone)
	}
	keys, exits := a.barKeys()
	for x := 1; a.mode == modePick && len(keys) > 0 && x+keys[0].width() <= line.W-1; keys = keys[1:] {
		x = a.putKey(line, x, 0, keys[0])
	}
	a.renderBar(r.Sub(0, 2, r.W, 2), keys, exits)
}

func (k keyHelp) width() int { return columns(k.keys) + 1 + columns(k.what) }

// putKey draws a key and what it does on a row of keys, and gives the column after
func (a *tuiApp) putKey(bar tui.Region, x, y int, k keyHelp) int {
	th := &a.theme
	bar.Text(x, y, k.keys, th.HeaderFg, th.HeaderBg, terminal.AttrNone)
	x += columns(k.keys) + 1
	bar.Text(x, y, k.what, th.HintFg, th.HeaderBg, terminal.AttrNone)
	return x + columns(k.what) + 2
}

// renderBar draws the two rows of keys
func (a *tuiApp) renderBar(bar tui.Region, keys, exits []keyHelp) {
	th := &a.theme
	bar.Fill(th.HeaderBg)
	width := keyHelp.width
	put := func(x, y int, k keyHelp) int { return a.putKey(bar, x, y, k) }
	// The ways out stand at the second row's right end; the keys pack into the
	// first row and what the second has left, in order, and ? has the rest
	out := bar.W + 1
	for _, k := range exits {
		out -= width(k) + 2
	}
	for x := out; len(exits) > 0; exits = exits[1:] {
		x = put(x, 1, exits[0])
	}
	ends := [2]int{bar.W - 1, out - 2}
	x, y := 1, 0
	for _, k := range keys {
		for y < 2 && x+width(k) > ends[y] {
			x, y = 1, y+1
		}
		if y == 2 {
			break
		}
		x = put(x, y, k)
	}
}

// editLine says what Enter does on the pattern in hand, and Space: in the grid the
// note or hit Enter places or removes, at the keyboard the take it starts or writes
func (a *tuiApp) editLine() string {
	b, d := a.ed, a.edPat()
	if d == nil {
		return ""
	}
	if a.focus == focusKeys {
		switch {
		case a.keys.rec:
			return fmt.Sprintf("enter writes the take into %s, %s · esc too, and leaves", d.Name, plural(len(a.keys.take), "note"))
		case len(d.Track) >= audio.MaxPatternTracks:
			return fmt.Sprintf("%s holds %d tracks, as many as a pattern can: no take fits · the letters are notes until esc", d.Name, len(d.Track))
		case a.sig.musicMuted:
			return "the music is muted, and the notes with it: :mute none lets enter record a take · esc goes back"
		case a.s.startErr != nil:
			return "no audio device: a take has no mix to play to, and the letters no sound · esc goes back"
		}
		rec := "enter records a take into " + d.Name
		if audio.PatternIDByName(d.Name) == audio.PatternMelodyGen {
			return "enter records a take, which the sequencer writes over here · n in the list makes a pattern of your own · the letters are notes until esc"
		}
		if song := a.s.song; song != nil && a.sig.running {
			rec += ", played against " + song.name
		} else if slot := a.homeSlot(d.Name); !a.inMix(d.Name) { // where it is to play for the take
			rec += fmt.Sprintf(" · it plays in slot %d meanwhile", slot)
			if held := a.s.slots[slot]; held != audio.PatternSilence {
				rec += ", in place of " + patName(held)
			}
		}
		return rec + " · the letters are notes until esc"
	}
	if len(d.Track) == 0 {
		return "enter adds the first track · i brings the keyboard"
	}
	tr := &d.Track[b.trk]
	if b.onName {
		return fmt.Sprintf("the name of track %d · → goes to its steps · %s", b.trk, a.hearWords(d.Name))
	}
	enter := "enter places a hit"
	switch idx, tonal := a.targets(d), a.tonalTrack(d); {
	case len(idx) > 1 && tonal:
		enter = fmt.Sprintf("enter removes the chord, its %d notes", len(idx))
	case len(idx) > 1:
		enter = fmt.Sprintf("enter removes the %d hits", len(idx))
	case len(idx) > 0 && tonal:
		enter = "enter removes " + a.pitchWord(tr, tr.Event[idx[0]])
	case len(idx) > 0:
		enter = "enter removes the hit"
	case a.generated(d, b.trk):
		enter = "enter places a note, which the sequencer writes over at its next bar"
	case tonal:
		next := a.nextNote(d)
		enter = fmt.Sprintf("enter places %s, %s", a.pitchWord(tr, next), stepsWord(max(next.Dur, 1)))
	}
	return enter + " · " + a.hearWords(d.Name)
}

// hearWords says what Space does on the pattern in hand, as editHear does it
func (a *tuiApp) hearWords(n string) string {
	al := a.s.alone
	switch playing := a.s.eng.IsMusicPlaying(); {
	case !a.inMix(n) && al != nil && al.name == n:
		return "space stops it"
	case !a.inMix(n) && a.silent(n) != "":
		return "nothing of it to hear yet"
	case !a.inMix(n) && a.unapplied(n) && a.registered(n):
		return "space applies the edit and hears " + n + " alone"
	case !a.inMix(n):
		return "space hears " + n + " alone"
	case playing && a.s.pats.isDirty(n):
		return "space plays the edit"
	case playing:
		return "space stops the mix"
	case a.s.eng.IsMusicMuted():
		return "the music is muted: :mute none lets space play it"
	}
	return "space plays " + n + " with the mix"
}

// barKeys are the keys the frame shows where the keyboard is, in the order it
// packs them, and the ways out its last row ends on: Esc where it backs out a
// level, Tab, ? and ^Q
func (a *tuiApp) barKeys() (keys, exits []keyHelp) {
	out := []keyHelp{{"tab", "rip"}, {"?", "keys"}, {"^Q", "quit"}}
	if a.view == viewRip {
		out[0].what = "synth"
	}
	back := ""
	switch {
	case a.help:
		keys, out = []keyHelp{{"↑↓", "scroll"}, {"PgUp PgDn", "a page"}, {"any other key", "closes"}}, out[2:]
	case a.mode == modeCommand:
		keys, back, out = []keyHelp{{"enter", "run"}, {"↑↓", "earlier lines"}, {"PgUp/PgDn", "the log"}}, "close", out[2:]
	case a.mode == modeEdit:
		keys, back, out = []keyHelp{{"enter", "set"}}, "leave it", out[2:]
	case a.mode == modePrompt:
		keys, back, out = []keyHelp{{"enter", "go on"}}, "leave it", out[2:]
	case a.mode == modeAsk: // as the question says, whose end a narrow row cuts
		does := map[string]string{"enter": "go on", "esc": "leave it"}
		for _, p := range strings.Split(a.asks, " · ") {
			if k, what, _ := strings.Cut(p, " "); does[k] != "" && what != "" {
				does[k], _, _ = strings.Cut(what, ",")
			}
		}
		keys, back, out = []keyHelp{{"enter", does["enter"]}}, does["esc"], out[2:]
	case a.mode == modePick:
		keys, back, out = append(slices.Clone(a.picks), keyHelp{"enter", "none"}), "leave it", out[2:]
	case a.inFiles():
		if keys = filesBar; a.s.sounding() {
			keys = slices.Clone(keys)
			keys[1].what = "stop"
		}
	case a.view == viewRip:
		if keys = a.ripBar(); a.ripOpen {
			back = "rips"
			switch rp := a.shown(); {
			case rp != nil && a.rv.tap != nil:
				back = "drop"
			case rp != nil && a.rv.open && !(rp.plain && len(a.rv.rows) < 2):
				back = "rows"
			}
		}
	case a.view == viewEdit && a.focus == focusKeys:
		keys, back = a.keysBar(), "grid"
	case a.view == viewEdit && a.ed != nil && a.ed.back == focusMix:
		keys, back = a.gridBar(), "mix"
	case a.view == viewEdit:
		keys, back = a.gridBar(), "list"
	case a.focus == focusFields:
		keys, back = a.fieldsBar(), "list"
	case a.focus == focusMix:
		keys, back = a.mixBar(), "list"
	default:
		keys = a.listBar()
	}
	if back != "" {
		return keys, append([]keyHelp{{"esc", back}}, out...)
	}
	return keys, out
}

// fieldsBar is the keys of a row's fields, those that work on the one the cursor is on
func (a *tuiApp) fieldsBar() []keyHelp {
	m, _ := a.curMeta()
	keys := []keyHelp{{"↑↓", "move"}, {"←→", "fold"}}
	switch {
	case m == nil:
	case m.ro:
	case m.leaf:
		keys = append(keys, keyHelp{"enter", "edit"})
	case m.slice && !a.curExpandable():
		keys = append(keys, keyHelp{"enter", "add"})
	default:
		keys = append(keys, keyHelp{"enter", "fold"})
	}
	if m != nil && (m.slice || m.elem) {
		keys = append(keys, keyHelp{"a", "add"})
	}
	if m != nil && m.elem {
		keys = append(keys, keyHelp{"del", "delete"})
	}
	return append(keys, keyHelp{"space", "hear"}, keyHelp{"^Z", "undo"}, keyHelp{"^Y", "redo"}, keyHelp{"H L", "fold, unfold all"})
}

// listBar is the keys of Synth's list, those that work on the row the cursor is on
func (a *tuiApp) listBar() []keyHelp {
	row, ok := a.selRow()
	switch {
	case !ok:
		return []keyHelp{{"n", "new"}, {"←→", "lists"}, {"^O", "files"}, {"^Z", "undo"}, {"^S", "save"}, {"^Y", "redo"}}
	case a.unnamable(row) != "":
		return []keyHelp{{"↑↓", "move"}, {"←→", "lists"}, {"n", "new"}, {"x", "the mix"}, {"^Z", "undo"}, {"^S", "save"}, {"/", "find"}, {"^Y", "redo"}}
	case row.song:
		return []keyHelp{{"↑↓", "move"}, {"←→", "lists"}, {"space", "hear"}, {"enter", "patterns"}, {"n", "new"}, {"del del", "delete"},
			{"^Z", "undo"}, {"^S", "save"}, {"/", "find"}, {"^Y", "redo"}}
	case a.kind == kindPattern:
		return []keyHelp{{"↑↓", "move"}, {"←→", "lists"}, {"space", "hear"}, {"enter", "mix"}, {"e", "write"}, {"n", "new"}, {"x", "the mix"},
			{"m", "mute"}, {"0-3", "a slot"}, {"s", "solo"}, {"del del", "delete"}, {"^Z", "undo"}, {"^S", "save"}, {"f", "fields"}, {"^D", "duplicate"},
			{"/", "find"}, {"^Y", "redo"}}
	}
	return []keyHelp{{"↑↓", "move"}, {"←→", "lists"}, {"space", "hear"}, {"enter", "fields"}, {"n", "new"}, {"^D", "duplicate"},
		{"del del", "delete"}, {"^Z", "undo"}, {"/", "find"}, {"^S", "save"}, {"x", "the mix"}, {"^Y", "redo"}}
}

// enterLine says what Enter does where the keys are, the line above them; in Rip,
// which Enter does nothing in yet, how the rip's song stands
func (a *tuiApp) enterLine() (string, color.RGB) {
	th := &a.theme
	switch {
	case a.help && a.helpMore > 0:
		return fmt.Sprintf("the keys here, then the ones everywhere · %s more", plural(a.helpMore, "row")), th.HintFg
	case a.help:
		return "the keys where you are, then the ones that work everywhere", th.HintFg
	case a.inFiles():
		return a.filesLine(), th.Fg
	case a.view == viewRip:
		return a.ripLine()
	case a.view == viewEdit && a.ed != nil:
		return a.editLine(), th.Fg
	case a.focus == focusFields:
		return a.fieldsLine()
	case a.focus == focusMix:
		return a.mixLine()
	}
	return a.listLine()
}

// fieldsLine says what Enter does on the field the cursor is on, named by its path's
// end where the whole has no room
func (a *tuiApp) fieldsLine() (string, color.RGB) {
	th := &a.theme
	m, full := a.curMeta()
	at := func(lead, tail string) string { // the tail goes before the name is cut
		if columns(lead)+columns(full)+columns(tail) > a.w-2 {
			tail = ""
		}
		return lead + fitStart(full, max(a.w-2-columns(lead), 1)) + tail
	}
	switch {
	case m == nil:
		return "esc closes", th.HintFg
	case a.unnamableSel() != "":
		return a.unnamableSel(), th.Warning
	case m.ro:
		return "the name is what the entry is registered under · :mv renames it", th.HintFg
	case m.leaf && a.unapplied(a.selName()):
		return at("enter edits ", " · esc, and then a applies what is edited"), th.Fg
	case m.leaf:
		return at("enter edits ", ""), th.Fg
	case m.slice && !a.curExpandable():
		return at("enter adds the first to ", ""), th.Fg
	}
	return at("enter folds ", ", or unfolds it"), th.Fg
}

func (a *tuiApp) unnamableSel() string {
	row, _ := a.selRow()
	return a.unnamable(row)
}

// listLine says what Enter does on the list's row, and then Space
func (a *tuiApp) listLine() (string, color.RGB) {
	th := &a.theme
	row, ok := a.selRow()
	n := row.name
	hear := " · space hears it alone"
	if al := a.s.alone; al != nil && al.name == n {
		hear = " · space stops it"
	} else if ok && !row.song && a.kind == kindPattern && a.silent(n) != "" {
		hear = ""
	} else if ok && !row.song && a.unapplied(n) && a.registered(n) {
		hear = " · space hears it as edited · a applies it"
		if a.kind == kindPattern { // play applies what it is to sound
			hear = " · space applies its edit and hears it"
		}
	}
	switch {
	case !ok:
		return "nothing here yet · n makes one", th.HintFg
	case a.unnamable(row) != "":
		return a.unnamable(row), th.Warning
	case row.song:
		d, _ := a.s.songs.get(n)
		fold := "shows its patterns"
		if a.songOpen[n] {
			fold = "folds its patterns away"
		}
		if len(a.songPatterns(n)) == 0 {
			fold = "has no pattern of it to show here"
		}
		hear := "space plays it, and takes the slots, tempo and key"
		if a.s.song != nil && a.s.song.name == n {
			hear = "space stops it"
		}
		return fmt.Sprintf("enter %s · %s · song of %s", fold, hear, plural(len(d.Bars), "bar")), th.Fg
	case a.kind == kindVoice:
		return "enter moves into the fields of " + n + strings.Replace(hear, "it alone", "middle C on it", 1), th.Fg
	case a.kind == kindSound:
		return "enter moves into the fields of " + n + strings.Replace(hear, " alone", "", 1), th.Fg
	}
	slot := a.homeSlot(n)
	switch {
	case a.slotOf(n) < 0:
	case a.waits(slot) && a.sig.slots[slot] != audio.PatternSilence:
		return "enter has " + patName(a.sig.slots[slot]) + " play on, where " + n + " waits for its bar line" + hear, th.Fg
	case a.waits(slot):
		return "enter takes " + n + " out of the mix, where it waits for its slot's bar line" + hear, th.Fg
	default:
		return "enter takes " + n + " out of the mix" + hear, th.Fg
	}
	if held := a.slots()[slot]; held != audio.PatternSilence {
		// both names said, whatever they take from each other
		room := max((a.w-2-columns("enter puts  in slot 0, in place of "))/2, 8)
		return fmt.Sprintf("enter puts %s in slot %d, in place of %s", fitName(n, room), slot, fitName(patName(held), room)) + hear, th.Fg
	}
	return fmt.Sprintf("enter puts %s in the mix, slot %d", n, slot) + hear, th.Fg
}

// renderHelp lays the key reference of where the keys are, then the keys that
// work everywhere, out in the place's stead: keys in a column, what they do
// wrapped beside them
func (a *tuiApp) renderHelp(r tui.Region) {
	th := &a.theme
	secs := append(a.helpFor(), helpGlobal)
	keyW := 0
	for _, sec := range secs {
		for _, l := range sec.lines {
			keyW = max(keyW, columns(l.keys))
		}
	}
	c := r.Sub(1, 0, r.W-2, r.H)
	whatW := max(min(c.W, 96)-keyW-3, 10)
	type row struct {
		keys, what string
		title      bool
	}
	var rows []row
	for _, sec := range secs {
		rows = append(rows, row{keys: sec.title, title: true})
		for _, l := range sec.lines {
			for i, w := range wrapped(l.what, whatW) {
				k := ""
				if i == 0 {
					k = l.keys
				}
				rows = append(rows, row{keys: k, what: w})
			}
		}
	}
	a.helpTop = min(a.helpTop, max(len(rows)-c.H, 0))
	a.helpMore = max(len(rows)-a.helpTop-c.H, 0)
	for y := 0; y < c.H && a.helpTop+y < len(rows); y++ {
		r := rows[a.helpTop+y]
		if r.title {
			c.Text(0, y, r.keys, th.HeaderFg, th.Bg, terminal.AttrBold)
			continue
		}
		c.Text(1, y, r.keys, th.Selected, th.Bg, terminal.AttrNone)
		c.Text(3+keyW, y, r.what, th.Fg, th.Bg, terminal.AttrNone)
	}
}

// renderFields lays the selection's fields out beside the list, or in its stead
// on a narrow screen, under a line that names the entry. The cursor is in them
// while the keys are, from Enter or f until Esc.
func (a *tuiApp) renderFields(r tui.Region) {
	th := &a.theme
	if r.H < 2 {
		return
	}
	name := a.selName()
	in := a.focus == focusFields
	fg, attr := th.HintFg, terminal.AttrNone
	if in {
		fg, attr = th.HeaderFg, terminal.AttrBold
	}
	r.Text(0, 0, "fields", fg, th.Bg, attr)
	what := "· " + kindWord(a.kind) + " " + name
	switch {
	case name == "":
		what = "· nothing is selected in the list"
	case a.fresh == name:
		what += " · new"
	case a.unapplied(name):
		what += " · edited, not applied"
	}
	r.Text(7, 0, fitEnd(what, r.W-7), th.HintFg, th.Bg, terminal.AttrNone)
	if name == "" {
		a.nodes = a.nodes[:0]
		return
	}
	content := r.Sub(0, 1, r.W, r.H-1)
	// Rebuild every frame: specs are bounded small (MaxSoundLayers etc.) and
	// a fresh walk is what keeps the tree honest after any Execute mutation.
	if key := fmt.Sprintf("%d/%s", a.kind, name); key != a.selKey {
		a.selKey = key
		a.tree.JumpStart()
	}
	a.buildNodes(name)
	a.tree.SetVisible(content.H)
	if a.tree.Cursor >= len(a.nodes) {
		a.tree.JumpEnd(len(a.nodes))
	}
	a.tree.AdjustScroll(len(a.nodes))
	cur := -1
	if in {
		cur = a.tree.Cursor
	}
	content.Tree(a.nodes, cur, a.tree.Scroll, tui.TreeOpts{Theme: th.widgets(), LineMode: tui.TreeLinesNone})
}
