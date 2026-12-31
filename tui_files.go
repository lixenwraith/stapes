package stapes

// The files, Synth's last list (^O from anywhere): a directory's entries, newest
// first, to load or merge a document, play or rip a recording, or save a document into it
// under a name. Each action is a command line through Execute, as every key's is,
// a path with a space quoted.

import (
	"cmp"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"
	"unicode"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/terminal"
	"github.com/lixenwraith/terminal/tui"
)

// fileRow is one entry of the files
type fileRow struct {
	name  string
	dir   bool
	up    bool
	odd   bool // no regular file: a pipe or a device, whose opening may wait for good
	size  int64
	mtime time.Time
}

// fileBrowser is the files' state: whether Synth's list is them, the directory
// shown, its rows and the cursor
type fileBrowser struct {
	open   bool
	dir    string
	rows   []fileRow
	cur    int
	scroll int
	pageH  int
	err    string
}

// load reads dir: the parent first, then directories, then files, each group
// most recently modified first, the file just written being the one wanted, and
// those of one time by name; hidden files stay hidden, hidden directories show
func (b *fileBrowser) load(dir string) {
	if abs, err := filepath.Abs(dir); err == nil {
		dir = abs
	}
	b.dir, b.err, b.rows, b.cur, b.scroll = dir, "", b.rows[:0], 0, 0
	des, err := os.ReadDir(dir)
	if err != nil {
		b.err = err.Error()
	}
	if parent := filepath.Dir(dir); parent != dir {
		b.rows = append(b.rows, fileRow{name: "..", dir: true, up: true})
	}
	rows := make([]fileRow, 0, len(des))
	for _, de := range des {
		fi, err := os.Stat(filepath.Join(dir, de.Name())) // follows a link, so a linked directory is entered
		if err != nil {
			continue
		}
		if !fi.IsDir() && strings.HasPrefix(de.Name(), ".") {
			continue
		}
		rows = append(rows, fileRow{name: de.Name(), dir: fi.IsDir(), odd: !fi.IsDir() && !fi.Mode().IsRegular(), size: fi.Size(), mtime: fi.ModTime()})
	}
	slices.SortFunc(rows, func(x, y fileRow) int {
		if x.dir != y.dir {
			if x.dir {
				return -1
			}
			return 1
		}
		return cmp.Or(y.mtime.Compare(x.mtime), strings.Compare(x.name, y.name))
	})
	b.rows = append(b.rows, rows...)
}

// reload reads the directory again, the cursor on the entry it was on
func (b *fileBrowser) reload() {
	on, _ := b.selected()
	scroll := b.scroll
	b.load(b.dir)
	b.goTo(on.name)
	b.scroll = scroll
}

// goTo puts the cursor on an entry by its name, where there is one
func (b *fileBrowser) goTo(name string) {
	b.cur = max(slices.IndexFunc(b.rows, func(r fileRow) bool { return r.name == name }), 0)
}

func (b *fileBrowser) selected() (fileRow, bool) {
	if b.cur < 0 || b.cur >= len(b.rows) {
		return fileRow{}, false
	}
	return b.rows[b.cur], true
}

// openFiles makes the files the list Synth shows, on the directory they last
// showed, else the pattern document's, else the working directory. A pattern in
// hand closes for them.
func (a *tuiApp) openFiles() {
	if a.ed != nil {
		a.closeEditor()
	}
	a.view, a.focus, a.fresh = viewList, focusMain, ""
	dir := a.files.dir
	if dir == "" {
		dir = "."
		if src := a.s.pats.src; src != "" {
			dir = filepath.Dir(src)
		}
	}
	a.files.load(dir)
	a.files.open = true
}

// inFiles is whether the keys are in the files: they are Synth's list, and
// Synth the place
func (a *tuiApp) inFiles() bool { return a.files.open && a.view == viewList }

// filesKey takes the keys of the files, a list as Synth's others are: it moves
// through the directory, opens what the cursor is on, merges a document, saves
// a document here, goes up a directory, or steps to the list before or after
func (a *tuiApp) filesKey(ev terminal.Event) {
	b := &a.files
	r := rune(0)
	if ev.Key == terminal.KeyRune {
		r = ev.Rune
	}
	switch {
	case ev.Key == terminal.KeyDown || r == 'j':
		b.cur++
	case ev.Key == terminal.KeyUp || r == 'k':
		b.cur--
	case ev.Key == terminal.KeyPageDown:
		b.cur += max(b.pageH-1, 1)
	case ev.Key == terminal.KeyPageUp:
		b.cur -= max(b.pageH-1, 1)
	case r == 'g' || ev.Key == terminal.KeyHome:
		b.cur = 0
	case r == 'G' || ev.Key == terminal.KeyEnd:
		b.cur = len(b.rows) - 1
	case ev.Key == terminal.KeyLeft || r == 'h':
		a.stepList(-1)
	case ev.Key == terminal.KeyRight || r == 'l':
		a.stepList(1)
	case ev.Key == terminal.KeyBackspace || ev.Key == terminal.KeyCtrlH:
		b.load(filepath.Dir(b.dir))
	case ev.Key == terminal.KeyEnter:
		a.filesEnter(false)
	case r == ' ':
		a.filesPlay()
	case r == 'r':
		a.filesRip()
	case r == 'N':
		a.filesLabel()
	case r == 'm':
		a.filesEnter(true)
	case r == 's':
		a.promptSaveHere("pattern")
	case r == 'S':
		a.promptSaveHere("sound")
	case r == '/' || ev.Key == terminal.KeyCtrlF:
		a.openPrompt("find: ", a.search, func(term string) {
			a.search = term
			names := make([]string, len(b.rows))
			for i, row := range b.rows {
				names[i] = row.name
			}
			if at := findNext(names, b.cur, term); at >= 0 {
				b.cur = at
			} else {
				fmt.Fprintf(a.log, "no name here contains %q\n", term)
			}
		})
	}
	b.cur = min(max(b.cur, 0), max(len(b.rows)-1, 0))
}

// filesPlay is Space in the files: the recording the cursor is on played from its
// start, unripped, and what sounds stopped
func (a *tuiApp) filesPlay() {
	row, ok := a.files.selected()
	switch {
	case a.s.sounding():
		a.exec("hear stop")
	case !ok || row.up || row.dir || row.odd || !isSound(row.name):
		fmt.Fprintf(a.log, "space plays a recording: %s\n", a.filesLine())
	default:
		a.exec("play " + quotePath(filepath.Join(a.files.dir, row.name)))
	}
}

// filesRip is r in the files: a recording or a score ripped, asked for on the line
func (a *tuiApp) filesRip() {
	row, ok := a.files.selected()
	if !ok || row.up || row.dir || row.odd || !isSound(row.name) && !isMIDI(row.name) {
		fmt.Fprintf(a.log, "r rips a recording or a score: %s\n", a.filesLine())
		return
	}
	a.promptRip(filepath.Join(a.files.dir, row.name), "", "")
}

// filesEnter descends into a directory, loads or merges a document by the tables
// it holds, opens a recording to hear it in Rip, or asks for a score's rip on the line
func (a *tuiApp) filesEnter(merge bool) {
	row, ok := a.files.selected()
	if !ok {
		return
	}
	if row.up {
		a.files.load(filepath.Dir(a.files.dir))
		return
	}
	path := filepath.Join(a.files.dir, row.name)
	if row.dir && merge {
		fmt.Fprintf(a.log, "m merges a document onto the one in hand: enter opens %s/\n", row.name)
		return
	}
	if row.dir {
		a.files.load(path)
		return
	}
	if row.odd {
		fmt.Fprintln(a.log, a.filesLine())
		return
	}
	refuse := func(err error) { fmt.Fprintf(a.log, "error: %s: %v\n", row.name, err) }
	switch ext := soundExt(row.name); {
	case row.name == reviewFile && !merge:
		a.exec("review " + quotePath(path))
	case isSound(row.name):
		if merge {
			fmt.Fprintln(a.log, "a recording is heard or ripped, not merged — enter opens it, r rips it")
			return
		}
		a.exec("hear " + quotePath(path) + " recording")
	case isMIDI(row.name):
		if merge {
			a.promptMergeMIDI(path)
			return
		}
		a.promptRip(path, "", "")
	case ext == ".toml":
		kind, err := sniffDocument(path)
		if err != nil {
			refuse(err)
			return
		}
		read := func(verb string) {
			var err error
			if a.andSlots(false, func() { err = a.exec(verb + " " + kind + " " + quotePath(path)) }); err != nil {
				return
			}
			a.files.open = false
			a.kind = kindPattern
			if kind == "sound" {
				a.kind = kindSound
			}
			a.listCursor[a.kind] = 0
		}
		lost, owed := a.s.patsModified(), a.owedOver(path)
		if kind == "sound" {
			lost, owed = a.s.soundsModified(), nil
		}
		switch {
		case merge:
			read("merge")
		case lost: // the load's document is no longer theirs, and a quit after it asks nothing
			a.ask("unsaved "+kind+"s give way to "+row.name+" · enter loads it · esc keeps them", func() { read("load") }, nil)
		case len(owed) > 0:
			a.ask("the unsaved record of "+listOf(owed, 2)+" gives way to "+row.name+" · enter loads it · esc keeps it", func() { read("load") }, nil)
		default:
			read("load")
		}
	case ext == ".slab":
		if merge {
			fmt.Fprintln(a.log, "a script is run, not merged — enter runs it")
			return
		}
		run := func() { a.exec("run " + quotePath(path)) } // behind the screen, the files left where it made something
		var docs []string
		for i, o := range loadsOver(path) {
			if o && a.modified(i) {
				docs = append(docs, kindWords[i]+"s")
			}
		}
		if len(docs) > 0 {
			a.ask("unsaved "+strings.Join(docs, " and ")+" may give way to what "+row.name+" loads · enter runs it · esc keeps them", run, nil)
			return
		}
		run()
	default:
		refuse(errors.New("not a .toml document, a recording, a .mid score or a .slab script"))
	}
}

// scriptDeep is how deep a script is read for the scripts it runs
const scriptDeep = 4

// scriptLines are the lines of a script, those of one it runs in their place, as many
// deep
func scriptLines(script string, deep int) (lines [][]string) {
	text, _ := os.ReadFile(script)
	for l := range strings.SplitSeq(string(text), "\n") {
		f := lineArgs(l)
		switch {
		case len(f) == 0:
		case len(f) > 1 && (f[0] == "run" || loadsScript(f)) && deep > 0: // from the folder of this one, or of the first
			for _, file := range []string{filepath.Join(filepath.Dir(script), f[1]), f[1]} {
				lines = append(lines, scriptLines(file, deep-1)...)
			}
		default:
			lines = append(lines, f)
		}
	}
	return lines
}

// loadsOver is whether a script loads a document, or the built-ins, in the place of the
// one in hand, by its kind
func loadsOver(script string) (over [2]bool) {
	for _, f := range scriptLines(script, scriptDeep) {
		if len(f) < 2 || f[0] != "load" && f[0] != "builtin" {
			continue
		}
		kind := f[1] // a kind, or a file, whose tables say it, and either where it is not there to ask
		for _, file := range []string{filepath.Join(filepath.Dir(script), f[1]), f[1]} {
			if of, err := sniffDocument(file); err == nil {
				kind = of
				break
			}
		}
		over[kindPattern] = over[kindPattern] || kind != kindWords[kindSound] && kind != kindWords[kindVoice]
		over[kindSound] = over[kindSound] || kind != kindWords[kindPattern] && !isMIDI(kind)
	}
	return over
}

// promptMergeMIDI asks the name a MIDI file's patterns and song join the
// document under, the file's own offered, and lands the list on them
func (a *tuiApp) promptMergeMIDI(path string) {
	a.askMergeMIDI(path, ripWordOf(path))
}

func (a *tuiApp) askMergeMIDI(path, offer string) {
	a.openPrompt("merge "+filepath.Base(path)+" as: ", offer, func(name string) {
		if err := badName(name); err != nil {
			fmt.Fprintf(a.log, "error: %v\n", err)
			a.askMergeMIDI(path, name)
			return
		}
		if a.exec("merge "+quotePath(path)+" "+name) != nil {
			a.askMergeMIDI(path, name)
			return
		}
		a.files.open = false
		a.kind = kindPattern
		for _, part := range audio.RipPartNames {
			if a.cursorTo(name + "_" + part + "_a") {
				break
			}
		}
	})
}

// ripWordOf is a file's name as a rip's is offered after it: its letters, small, and
// digits, of any script, and a _ for what else it holds; rip where nothing is left
func ripWordOf(path string) string {
	base := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
	name := strings.Map(func(r rune) rune {
		switch {
		case unicode.IsLetter(r) || unicode.IsDigit(r):
			return unicode.ToLower(r)
		case unicode.Is(unicode.M, r): // an accent written after its letter
			return -1
		}
		return '_'
	}, base)
	return cmp.Or(strings.Trim(name, "_"), "rip")
}

// promptSaveHere asks for the name a document, the patterns or the sounds, is
// saved under in the directory shown, the document's own name offered
func (a *tuiApp) promptSaveHere(kind string) {
	src := a.s.pats.src
	if kind == "sound" {
		src = a.s.sounds.src
	}
	name := kind + "s.toml"
	if src != "" {
		name = filepath.Base(src)
	}
	dir := a.files.dir
	if kind == "sound" && len(a.s.sounds.include) > 0 && filepath.Dir(src) != dir { // read from beside the document
		fmt.Fprintf(a.log, "error: the sounds include %s, which stand beside %s: a copy saved here could not be read\n", listOf(a.s.sounds.include, 2), src)
		return
	}
	a.askInvalid(kind, func() {
		var ask func(offer string)
		ask = func(offer string) {
			a.promptSavePath("save "+kind+" -> "+filepath.Base(dir)+string(filepath.Separator), dir, offer, src, docEnds, func(file string) {
				if a.exec("save "+kind+" "+quotePath(file)) != nil {
					ask(file)
					return
				}
				a.files.load(dir)
			})
		}
		ask(name)
	})
}

// homePath is a path typed on a line with the ~ it opens with read as a shell reads
// it, the home of whoever types; a command line's own ~ is a name like any other
func homePath(p string) string {
	if p == "~" || strings.HasPrefix(p, "~"+string(filepath.Separator)) {
		if home, err := os.UserHomeDir(); err == nil {
			return filepath.Join(home, p[1:])
		}
	}
	return p
}

// quoteValue puts a value typed in a field in quotes where set would lose part of
// it: a '#' opens a comment, a quote goes and blanks in a row are one
func quoteValue(v string) string {
	if strings.ContainsAny(v, "#\"\t") || strings.Contains(v, "  ") {
		return quotePath(v)
	}
	return v
}

// quotePath puts a path in quotes where the command line would read it
// otherwise: a blank would split it, a '#' start a comment and a quote open
// one; a quote in it is doubled, as splitArgs reads one
func quotePath(p string) string {
	if p == "" || strings.ContainsAny(p, " \t\r\n#\"") {
		return `"` + strings.ReplaceAll(p, `"`, `""`) + `"`
	}
	return p
}

// filesBar is the files' keys as the frame shows them
var filesBar = []keyHelp{{"↑↓", "move"}, {"space", "play"}, {"enter", "open"}, {"r", "rip"}, {"bksp", "up"}, {"m", "merge"}, {"N", "lay notes on a recording"}, {"s", "save patterns here"}, {"S", "sounds"},
	{"←→", "lists"}, {"^S", "save"}, {"/", "find"}, {"^Z", "undo"}}

// filesLine says what Enter does to the entry the files' cursor is on, whose name is
// cut in its middle where the row has no room for what is done to it
func (a *tuiApp) filesLine() string {
	row, ok := a.files.selected()
	does := func(verb, then string) string {
		first, _, _ := strings.Cut(then, " · ")
		return verb + fitName(row.name, max(a.w-2-columns(verb+first), 16)) + then
	}
	switch ext := soundExt(row.name); {
	case !ok:
		return "nothing here · bksp goes up a directory"
	case row.up:
		return "enter goes up a directory"
	case row.dir:
		return does("enter opens ", "/")
	case row.odd:
		return does("", " is no regular file: a pipe or a device")
	case isSound(row.name) && a.s.ripRefusal() != nil:
		return does("enter opens ", " in Rip, to hear it · space plays it here · no model here rips it")
	case isSound(row.name) && a.s.sounding():
		return does("enter opens ", " in Rip, to hear it · space stops what sounds · r rips it")
	case isSound(row.name):
		return does("enter opens ", " in Rip, to hear it · space plays it here · r rips it")
	case isMIDI(row.name):
		return does("enter rips ", " · m merges its patterns and song in"+a.laysOn())
	case ext == ".toml":
		return does("enter loads ", " in the document's place · m merges it in")
	case ext == ".slab":
		return does("enter runs ", "")
	}
	if row.name == reviewFile {
		return does("enter opens the set of cuts ", ", to judge them by ear"+a.laysOn())
	}
	if on := a.laysOn(); givesNotes(row.name) && on != "" {
		return does("", on)
	} else if givesNotes(row.name) {
		return does("", " gives notes, perhaps, of a recording: open one, and N here lays them on it")
	}
	return does("", " is not a document, a recording, a score or a script")
}

// laysOn says that N lays a file's notes on the recording Rip shows, nothing for none
func (a *tuiApp) laysOn() string {
	if rp := a.labelRecording(); rp != nil {
		return " · N lays its notes on " + filepath.Base(rp.file)
	}
	return ""
}

// renderFiles lays the directory out where Synth's lists stand, the width its
// own: the directory on the first row, what would stop a rip or a read under it,
// then a row an entry, directories first, the size and the time beside a file
func (a *tuiApp) renderFiles(r tui.Region) {
	b := &a.files
	th := &a.theme
	c := r.Sub(1, 0, r.W-2, r.H)
	if c.W < 24 || c.H < 2 {
		return
	}
	c.Text(0, 0, fitStart(b.dir, c.W), th.HintFg, th.Bg, terminal.AttrNone)
	c = c.Sub(0, 1, c.W, c.H-1)
	warn := b.err
	if err := a.s.ripRefusal(); warn == "" && err != nil {
		warn = "a recording cannot be ripped: " + err.Error()
	}
	if warn != "" && c.H > 3 {
		c.Text(0, 0, fitEnd(warn, c.W), th.Warning, th.Bg, terminal.AttrNone)
		c = c.Sub(0, 1, c.W, c.H-1)
	}
	b.pageH = c.H
	b.cur = min(max(b.cur, 0), max(len(b.rows)-1, 0))
	b.scroll = tui.AdjustScroll(b.cur, b.scroll, b.pageH, len(b.rows))
	const markW, sizeW, timeW = 2, 7, 16
	nameW := max(8, c.W-markW-sizeW-timeW-2)
	for y := 0; y < b.pageH; y++ {
		i := b.scroll + y
		if i >= len(b.rows) {
			break
		}
		row := b.rows[i]
		bg := th.Bg
		if i == b.cur {
			bg = th.CursorBg
			c.Sub(0, y, c.W, 1).Fill(bg)
			c.Cell(0, y, '›', th.Selected, bg, terminal.AttrBold)
		}
		name, fg, attr := row.name, th.Fg, terminal.AttrNone
		if row.dir {
			name, fg, attr = name+"/", th.HintFg, terminal.AttrBold
		}
		c.Text(markW, y, tui.PadRight(fitName(name, nameW), nameW), fg, bg, attr)
		if !row.dir {
			c.Text(markW+nameW+1, y, tui.PadLeft(humanSize(row.size), sizeW), th.Fg, bg, terminal.AttrNone)
		}
		if !row.up {
			at := th.Unselected
			if i == b.cur { // lit, as the cursor's row is
				at = th.HintFg
			}
			c.Text(markW+nameW+sizeW+2, y, row.mtime.Format("2006-01-02 15:04"), at, bg, terminal.AttrNone)
		}
	}
}

// humanSize is a byte count in at most six characters
func humanSize(n int64) string {
	const unit = 1024
	if n < unit {
		return fmt.Sprintf("%dB", n)
	}
	div, exp := int64(unit), 0
	for m := n / unit; m >= unit; m /= unit {
		div *= unit
		exp++
	}
	v := float64(n) / float64(div)
	if v < 10 {
		return fmt.Sprintf("%.1f%c", v, "KMGTPE"[exp])
	}
	return fmt.Sprintf("%.0f%c", v, "KMGTPE"[exp])
}
