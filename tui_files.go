package stapes

// The files, Synth's last list (^O from anywhere): a directory's entries, newest
// first, to load or merge a document, rip a recording, or save a document into it
// under a name. Each action is a command line through Execute, as every key's is,
// a path with a space quoted.

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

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
// most recently modified first, the file just written being the one wanted;
// hidden files stay hidden, hidden directories show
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
		return y.mtime.Compare(x.mtime)
	})
	b.rows = append(b.rows, rows...)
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
	case r == 'm':
		a.filesEnter(true)
	case r == 's':
		a.promptSaveHere("pattern")
	case r == 'S':
		a.promptSaveHere("sound")
	}
	b.cur = min(max(b.cur, 0), max(len(b.rows)-1, 0))
}

// filesEnter descends into a directory, loads or merges a document by the tables
// it holds, or rips a recording under a name a prompt asks for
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
	if row.dir {
		a.files.load(path)
		return
	}
	if row.odd {
		fmt.Fprintln(a.log, a.filesLine())
		return
	}
	switch strings.ToLower(filepath.Ext(row.name)) {
	case ".wav":
		if merge {
			fmt.Fprintln(a.log, "a recording is ripped, not merged — enter asks its rip's name")
			return
		}
		a.promptRip(path, "", "")
	case ".mid", ".midi":
		if merge {
			a.promptMergeMIDI(path)
			return
		}
		a.promptRip(path, "", "")
	case ".toml":
		kind, err := sniffDocument(path)
		if err != nil {
			fmt.Fprintf(a.log, "%s: %v\n", row.name, err)
			return
		}
		read := func(verb string) {
			if a.exec(verb+" "+kind+" "+quotePath(path)) != nil {
				return
			}
			a.files.open = false
			a.kind = kindPattern
			if kind == "sound" {
				a.kind = kindSound
			}
			a.listCursor[a.kind] = 0
		}
		lost := a.s.patsModified()
		if kind == "sound" {
			lost = a.s.soundsModified()
		}
		switch {
		case merge:
			read("merge")
		case lost: // the load's document is no longer theirs, and a quit after it asks nothing
			a.ask("unsaved "+kind+"s give way to "+row.name+" · enter loads it · esc keeps them, ^S saves", func() { read("load") }, nil)
		default:
			read("load")
		}
	case ".slab":
		if a.exec("run "+quotePath(path)) == nil { // runs behind the screen; its loads land in the list
			a.files.open = false
		}
	default:
		fmt.Fprintf(a.log, "%s: not a .toml document, a .wav recording, a .mid score or a .slab script\n", row.name)
	}
}

// promptMergeMIDI asks the name a MIDI file's patterns and song join the
// document under, the file's own offered, and lands the list on them
func (a *tuiApp) promptMergeMIDI(path string) {
	a.openPrompt("merge "+filepath.Base(path)+" as: ", wordOf(path), func(name string) {
		if a.exec("merge "+quotePath(path)+" "+name) != nil {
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
	a.askInvalid(kind, func() {
		a.promptSavePath("save "+kind+" -> "+filepath.Base(dir)+string(filepath.Separator), dir, name, src, docEnds, func(file string) {
			if a.exec("save "+kind+" "+quotePath(file)) == nil {
				a.files.load(dir)
			}
		})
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
var filesBar = []keyHelp{{"↑↓", "move"}, {"enter", "open"}, {"bksp", "up"}, {"m", "merge"}, {"s", "save patterns here"}, {"S", "sounds"},
	{"←→", "lists"}, {"^S", "save"}, {"^Z", "undo"}}

// filesLine says what Enter does to the entry the files' cursor is on
func (a *tuiApp) filesLine() string {
	row, ok := a.files.selected()
	switch ext := strings.ToLower(filepath.Ext(row.name)); {
	case !ok:
		return "nothing here · bksp goes up a directory"
	case row.up:
		return "enter goes up a directory"
	case row.dir:
		return "enter opens " + row.name + "/"
	case row.odd:
		return row.name + " is no regular file: a pipe or a device"
	case ext == ".wav":
		return "enter rips " + row.name + ", its name and words asked for first"
	case ext == ".mid" || ext == ".midi":
		return "enter rips " + row.name + " · m merges its patterns and song in"
	case ext == ".toml":
		return "enter loads " + row.name + " in the document's place · m merges it in"
	case ext == ".slab":
		return "enter runs " + row.name
	}
	return row.name + " is not a document, a recording, a score or a script"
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
	c.Text(0, 0, tui.TruncateLeft(b.dir, c.W), th.HintFg, th.Bg, terminal.AttrNone)
	c = c.Sub(0, 1, c.W, c.H-1)
	warn := b.err
	if err := a.s.ripRefusal(); warn == "" && err != nil {
		warn = "a recording cannot be ripped: " + err.Error()
	}
	if warn != "" && c.H > 3 {
		c.Text(0, 0, tui.Truncate(warn, c.W), th.Warning, th.Bg, terminal.AttrNone)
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
		c.Text(markW, y, tui.Truncate(name, nameW), fg, bg, attr)
		if !row.dir {
			c.Text(markW+nameW+1, y, tui.PadLeft(humanSize(row.size), sizeW), th.Fg, bg, terminal.AttrNone)
		}
		if !row.up {
			c.Text(markW+nameW+sizeW+2, y, row.mtime.Format("2006-01-02 15:04"), th.Unselected, bg, terminal.AttrDim)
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
