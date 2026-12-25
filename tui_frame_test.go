package stapes

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
	"unicode"

	"github.com/lixenwraith/terminal"
)

// TestTheKeysShownAreThoseInHand: ? opens on the keys of where the keys are, the
// keyboard's, the grid's or the fields' first, and PgDn, End and Home move through them
// where another key closes them.
func TestTheKeysShownAreThoseInHand(t *testing.T) {
	a := newApp(t, 100, 24)
	runs(t, a, "new pattern p")
	first := func(what, want string) {
		t.Helper()
		press(a, terminal.KeyRune, '?')
		if got := strings.TrimSpace(rowOf(a, 1)); got != want {
			t.Errorf("? %s opens on %q, want %q", what, got, want)
		}
		press(a, terminal.KeyEscape, 0)
	}
	first("in the list", "list")
	press(a, terminal.KeyRune, 'f')
	first("in the fields", "fields")
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyRune, 'e')
	first("in the grid", "grid")
	typeIn(a, "i")
	first("at the keyboard", "keyboard")
	press(a, terminal.KeyRune, '?')
	press(a, terminal.KeyPageDown, 0)
	if !a.help || a.helpTop < 5 {
		t.Fatalf("PgDn: shown %v from row %d", a.help, a.helpTop)
	}
	press(a, terminal.KeyEnd, 0)
	a.render()
	if a.helpMore != 0 || !strings.Contains(screenOf(a), "h j k l g G") {
		t.Errorf("End: %d rows more\n%s", a.helpMore, screenOf(a))
	}
	press(a, terminal.KeyHome, 0)
	if !a.help || a.helpTop != 0 {
		t.Errorf("Home: shown %v from row %d", a.help, a.helpTop)
	}
}

// TestANameTakesTheColumnsItsRunesDo: names in a script of wide runes, or with accents
// written apart, are laid out whole, a pair of cells a wide rune, and what stands after
// them in their row's columns stays there; a control character in a name reaches no
// terminal, nor does one that turns the line round.
func TestANameTakesTheColumnsItsRunesDo(t *testing.T) {
	a := newApp(t, 100, 24)
	dir := t.TempDir()
	for _, n := range []string{"録音一.toml", "録音二.toml", "Cafe\u0301.toml", "plain.toml", "red\x1b[31m\n.toml", "tur\u202en.toml"} {
		writeFile(t, filepath.Join(dir, n), "[[pattern]]\nname = \"x\"\nsteps = 16\n")
	}
	a.files.dir = dir
	press(a, terminal.KeyCtrlO, 0)
	cols := map[string]int{}
	for y := range a.h {
		row := a.cells[y*a.w : (y+1)*a.w]
		var b strings.Builder
		at := -1
		for x, c := range row {
			switch {
			case c.Attrs&terminal.AttrSpacer != 0:
				if x == 0 || row[x-1].Attrs&terminal.AttrWide == 0 {
					t.Errorf("a spacer after no wide rune in %q", b.String())
				}
				continue
			case terminal.RuneWidth(c.Rune) == 2 && c.Attrs&terminal.AttrWide == 0:
				t.Errorf("a wide rune in one cell in %q", b.String())
			}
			if c.Rune == 'B' && at < 0 && x > 40 {
				at = x
			}
			if c.Rune != 0 && (unicode.IsControl(c.Rune) || c.Rune == '\u202e') {
				t.Errorf("%U on row %d", c.Rune, y)
			}
			b.WriteRune(c.Rune)
		}
		for _, n := range []string{"録音一.toml", "録音二.toml", "Café.toml", "plain.toml", "turn.toml"} {
			if strings.Contains(b.String(), n+" ") {
				cols[n] = at
			}
		}
	}
	if len(cols) != 5 || cols["録音一.toml"] != cols["plain.toml"] || cols["Café.toml"] != cols["plain.toml"] || cols["turn.toml"] != cols["plain.toml"] {
		t.Errorf("the names and where their sizes stand: %v\n%s", cols, screenOf(a))
	}
	press(a, terminal.KeyRune, '/')
	typeIn(a, "録音")
	row := a.cells[(a.h+lineRow)*a.w : (a.h+lineRow+1)*a.w]
	if at := slices.IndexFunc(row, func(c terminal.Cell) bool { return c.Bg == a.theme.Fg }); at != len("find: ")+4 {
		t.Errorf("after two wide letters the line's cursor is in column %d", at)
	}
}

// TestTheCursorShowsWithoutColor: on a terminal of 16 colors or none the grid's, the
// roll's and the fields' cursor is in reverse video, and a silent track has a mark.
func TestTheCursorShowsWithoutColor(t *testing.T) {
	for _, mode := range []terminal.ColorMode{terminal.ColorMode16, terminal.ColorModeNone} {
		a := inGrid(t, 100, 30, "new pattern p", "set p.track.0.instr piano", "mix p.track.0 p", "slot 0 p", "music start")
		a.colors = mode
		waitFor(t, func() bool { a.render(); return !a.waits(0) && a.sig.slots[0] != 0 }, "p must play")
		runs(t, a, "mute track 0 1 on")
		lit := func() (n int) {
			a.dirty = true
			press(a, terminal.KeyNone, 0)
			for _, c := range a.cells {
				if c.Attrs&terminal.AttrReverse != 0 && c.Bg == a.theme.CursorBg {
					n++
				}
			}
			return n
		}
		if lit() == 0 || !strings.Contains(screenOf(a), " ×1 piano") {
			t.Errorf("mode %d, the grid: %d cells\n%s", mode, lit(), screenOf(a))
		}
		typeIn(a, "r")
		if lit() == 0 {
			t.Errorf("mode %d, the roll shows no cursor", mode)
		}
		press(a, terminal.KeyEscape, 0)
		press(a, terminal.KeyRune, 'f')
		if lit() == 0 {
			t.Errorf("mode %d, the fields show no cursor", mode)
		}
	}
}

// TestTheLogStaysWhereItIsScrolledTo: scrolled back, the log keeps its lines as more
// are written; opened again it is at its end; and : on an empty line closes it.
func TestTheLogStaysWhereItIsScrolledTo(t *testing.T) {
	a := newApp(t, 100, 20)
	a.log.max = 500
	line(a, "help")
	press(a, terminal.KeyRune, ':')
	press(a, terminal.KeyPageUp, 0)
	was := rowOf(a, 5)
	for range 5 {
		a.log.Write([]byte("a line more\n"))
	}
	a.dirty = true
	press(a, terminal.KeyNone, 0)
	if got := rowOf(a, 5); got != was {
		t.Errorf("five lines later the log's row reads %q, not %q", got, was)
	}
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyRune, ':')
	shows(t, a, "opened again", -5, "a line more")
}

// TestALongVerbsStageIsReadBeforeItsPath: under a running verb the row over the line
// says its stage, the file's folder left to the line that names it.
func TestALongVerbsStageIsReadBeforeItsPath(t *testing.T) {
	a := newApp(t, 60, 16)
	file := "/" + strings.Repeat("folder/", 12) + "take.wav"
	a.busy, a.busyArgs, a.busySince = "rip "+file+" take", []string{"rip", file, "take"}, time.Now()
	a.busyDone = make(chan error, 1)
	a.log.Write([]byte("rip " + file + ": hearing 12.0s at 44100 Hz\n"))
	shows(t, a, "a rip", saidRow, "rip take.wav: hearing 12.0s")
	a.busyDone <- nil
	settle(t, a)
}

// TestAnAnswerThatComesLateGoesNowhere: Enter to a question whether to stop a verb that
// has just ended by itself does nothing in the place that is back.
func TestAnAnswerThatComesLateGoesNowhere(t *testing.T) {
	release := stopVerb(t)
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern p")
	a.exec("hold")
	press(a, terminal.KeyEscape, 0)
	close(release)
	settle(t, a)
	press(a, terminal.KeyEnter, 0)
	if a.slotOf("p") >= 0 {
		t.Errorf("the late enter put p in the mix:\n%s", logOf(a))
	}
	press(a, terminal.KeyEnter, 0)
	if a.slotOf("p") < 0 {
		t.Error("the next enter did nothing")
	}
}

// TestTheFilesFindNameAndRefuse: / finds a file, those of one time stand by name, a
// long name is told from its neighbor on the smallest screen, a refusal is an error, a
// recording no model rips is said to be, a script is not merged, and sounds that
// include files beside their document are saved nowhere else.
func TestTheFilesFindNameAndRefuse(t *testing.T) {
	a := newApp(t, 60, 16)
	dir := t.TempDir()
	long := "2026-05-12_band_rehearsal_at_the_old_mill_take_"
	at := time.Unix(1700000000, 0)
	for i := range 20 {
		n := filepath.Join(dir, long+string(rune('a'+i))+".wav")
		sparseWAV(t, n, 8000, 1, 5)
		if err := os.Chtimes(n, at, at); err != nil {
			t.Fatal(err)
		}
	}
	writeFile(t, filepath.Join(dir, "zebra.slab"), "new pattern run\n")
	writeFile(t, filepath.Join(dir, "broken.toml"), "[[pattern\n")
	a.files.dir = dir
	press(a, terminal.KeyCtrlO, 0)
	var names []string
	for _, r := range a.files.rows {
		if strings.HasSuffix(r.name, ".wav") {
			names = append(names, r.name)
		}
	}
	for i, n := range names {
		if n != long+string(rune('a'+i))+".wav" {
			t.Fatalf("files of one time in the order %v", names)
		}
	}
	press(a, terminal.KeyRune, '/')
	answer(a, "_c.wav")
	if row, _ := a.files.selected(); row.name != long+"c.wav" {
		t.Fatalf("/ went to %q", row.name)
	}
	if scr := screenOf(a); !strings.Contains(scr, "take_c.wav") || !strings.Contains(scr, "take_d.wav") || !strings.Contains(rowOf(a, lineRow), "take_c.wav") {
		t.Errorf("two takes read alike:\n%s", scr)
	}
	a.s.harness = nil
	shows(t, a, "a recording and no model", lineRow, "is a recording: no model here rips it")
	press(a, terminal.KeyRune, '/')
	answer(a, "broken")
	press(a, terminal.KeyEnter, 0)
	shows(t, a, "a broken document", saidRow, "error: broken.toml: ")
	press(a, terminal.KeyRune, '/')
	answer(a, "zebra")
	press(a, terminal.KeyRune, 'm')
	if a.busy != "" || a.s.pats.has("run") {
		t.Error("m ran a script")
	}
	a.s.sounds.include, a.s.sounds.src = []string{"parts.toml"}, "/elsewhere/sounds.toml"
	press(a, terminal.KeyRune, 'S')
	shows(t, a, "S with an include", saidRow, "error: the sounds include parts.toml")
}

// TestAScriptLeavesTheFilesWhereItMadeNothing: a script run from the files that makes
// no entry gives the files back, its row under the cursor, and one that does the list.
func TestAScriptLeavesTheFilesWhereItMadeNothing(t *testing.T) {
	a := newApp(t, 100, 30)
	a.files.dir = t.TempDir()
	writeFile(t, filepath.Join(a.files.dir, "tempo.slab"), "bpm 90\n")
	writeFile(t, filepath.Join(a.files.dir, "make.slab"), "new pattern made\n")
	press(a, terminal.KeyCtrlO, 0)
	for name, stays := range map[string]bool{"tempo": true, "make": false} {
		press(a, terminal.KeyCtrlO, 0)
		press(a, terminal.KeyRune, '/')
		answer(a, name)
		press(a, terminal.KeyEnter, 0)
		settle(t, a)
		if row, _ := a.files.selected(); a.files.open != stays || stays && row.name != name+".slab" {
			t.Errorf("%s left the files open %v, on %q", name, a.files.open, row.name)
		}
	}
}

// TestASaveSaysWhatDidNotLoad: a save over a sound document that holds an entry no load
// took asks first, as the entry would be gone from the file.
func TestASaveSaysWhatDidNotLoad(t *testing.T) {
	a := newApp(t, 100, 30)
	file := filepath.Join(inFolder(t, a), "s.toml")
	runs(t, a, "builtin sound", "save sound "+file)
	text := fileText(t, file)
	writeFile(t, file, text+"\n[[sound]]\nname = \"gong\"\n[[sound.layer]]\nlength = 0.5\n[sound.layer.source]\nkind = \"osk\"\n")
	Execute(a.s, "load sound "+file)
	runs(t, a, "set kick.duration 0.4")
	press(a, terminal.KeyCtrlS, 0)
	shows(t, a, "^S over what did not load", lineRow, "s.toml holds what did not load, and a save drops it")
	press(a, terminal.KeyEscape, 0)
	if !strings.Contains(fileText(t, file), "gong") {
		t.Error("the save went on unasked")
	}
}

// TestALineSaidShowsWhatOfAFile: the row of what was last said has the file's name and
// what is said of it where a whole path would push that out, and the log all of it.
func TestALineSaidShowsWhatOfAFile(t *testing.T) {
	a := newApp(t, 60, 16)
	long := "/home/someone/music/projects/the evening song/" + strings.Repeat("deeper/", 6) + "take.toml"
	fmt.Fprintf(a.log, "error: %s: line 3: a value is missing\n", long)
	press(a, terminal.KeyNone, 0)
	shows(t, a, "a long path", saidRow, "take.toml: line 3: a value is missing")
	if !strings.Contains(logOf(a), long) {
		t.Error("the log lost the path")
	}
	fmt.Fprintln(a.log, "bar 1/2 of 3/4 in /tmp/x.toml")
	press(a, terminal.KeyNone, 0)
	shows(t, a, "a line that fits", saidRow, "bar 1/2 of 3/4 in /tmp/x.toml")
}

// TestANameWrittenApartReadsAsOne: accents, voicing marks and the parts of a Hangul
// syllable written after their letter, as a file system may hold them, are drawn as the
// letters they make, in the columns those take.
func TestANameWrittenApartReadsAsOne(t *testing.T) {
	for apart, whole := range map[string]string{"cafe\u0301 u\u0308ber": "café über", "\u306f\u3099\u306f\u309a": "ばぱ", "\u1112\u1161\u11ab\u1100\u116e\u11a8": "한국", "x\u0301y": "xy"} {
		row := make([]terminal.Cell, 24)
		for i := range row {
			row[i].Rune = ' '
		}
		for i, r := range []rune(apart) {
			row[i].Rune = r
		}
		widen(row)
		got := ""
		for _, c := range row {
			if c.Attrs&terminal.AttrSpacer == 0 {
				got += string(c.Rune)
			}
		}
		if got = strings.TrimRight(got, " "); got != whole || columns(apart) != columns(whole) {
			t.Errorf("%q is drawn %q in %d columns, want %q in %d", apart, got, columns(apart), whole, columns(whole))
		}
	}
}

// TestALineInWideLettersKeepsItsEnd: a line being typed in letters of two columns shows
// its cursor's end, a log's line breaks before the edge, and a title keeps what stands at
// its right end.
func TestALineInWideLettersKeepsItsEnd(t *testing.T) {
	long := strings.Repeat("夜の歌", 12)
	a := newApp(t, 60, 16)
	press(a, terminal.KeyRune, 'n')
	retype(a, long+"終")
	a.render()
	if row := rowOf(a, lineRow); !strings.Contains(row, "終") {
		t.Errorf("the typed end is off the row: %q", row)
	}
	press(a, terminal.KeyEscape, 0)
	for _, l := range wrapped(long+" "+long, 40) {
		if columns(l) > 40 {
			t.Errorf("a row of %d columns: %q", columns(l), l)
		}
	}
	for w := range 30 {
		for _, cut := range []string{fitEnd(long, w), fitStart(long, w), fitName(long, max(w, 1))} {
			if columns(cut) > max(w, 1) {
				t.Errorf("%q takes %d columns of %d", cut, columns(cut), w)
			}
		}
	}
}

// TestAPromptsLabelIsCutInItsNameAlone: the label of a line being typed is whole where the
// row has the room, and else loses the middle of its longest name, and nothing twice.
func TestAPromptsLabelIsCutInItsNameAlone(t *testing.T) {
	label := "rip evening_song_take_two.wav (first 20:00 of 66:40) as: "
	for w, want := range map[int]string{80: label, 50: "rip evening_…two.wav (first 20:00 of 66:40) as: "} {
		if got := fitLabel(label, w); got != want && (w == 80 || strings.Count(got, "…") != 1 || columns(got) > w || !strings.HasSuffix(got, " (first 20:00 of 66:40) as: ")) {
			t.Errorf("at %d columns: %q", w, got)
		}
	}
}
