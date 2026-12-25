package stapes

import (
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/terminal"
)

// The rows under a place, from the screen's end
const (
	saidRow = -4 // what was said, or a question
	lineRow = -3 // what Enter does, or a line being typed
)

// rowOf is a row of the last frame, from its end where y is negative
func rowOf(a *tuiApp, y int) string {
	rows := strings.Split(strings.TrimSuffix(screenOf(a), "\n"), "\n")
	return rows[(y+len(rows))%len(rows)]
}

// line types a command line as a person does: :, the words, Enter, Esc
func line(a *tuiApp, words string) {
	typeIn(a, ":"+words)
	press(a, terminal.KeyEnter, 0)
	press(a, terminal.KeyEscape, 0)
}

// TestAPatternInHandOutlivesWhatIsTypedOfIt: a note before the first step, which
// the fields and set take, and steps no grid lays out, typed with the pattern in
// hand as its grid or at the keyboard over a take, end no program: the grid draws
// what it can, and a pattern of no steps closes to the list, which says why.
func TestAPatternInHandOutlivesWhatIsTypedOfIt(t *testing.T) {
	a := newApp(t, 100, 30)
	for _, l := range []string{"new pattern p", "set p.track.0.event.0.pos -2", "set p.track.0.event.0.dur 4"} {
		if err := Execute(a.s, l); err != nil {
			t.Fatal(err)
		}
	}
	a.openEditor("p", focusGrid)
	press(a, terminal.KeyRight, 0)
	if !strings.Contains(screenOf(a), "› 0 kick") {
		t.Fatalf("a note before the first step:\n%s", screenOf(a))
	}
	for _, c := range []struct {
		at    focusArea
		steps string
	}{{focusGrid, "0"}, {focusGrid, "-4"}, {focusKeys, "0"}} {
		if err := Execute(a.s, "set p.steps 16"); err != nil {
			t.Fatal(err)
		}
		a.openEditor("p", c.at)
		a.keys.rec, a.keys.take = c.at == focusKeys, nil
		press(a, terminal.KeyNone, 0)
		line(a, "set p.steps "+c.steps)
		if a.view != viewList || a.keys.rec || !strings.Contains(logOf(a), `"p": steps `+c.steps+" — set p.steps to 1 to 64 to open it") {
			t.Errorf("steps %s under view %d:\n%s", c.steps, a.view, logOf(a))
		}
	}
}

// TestAQuestionStaysUntilItIsAnswered: what a second ^Q or Delete would do stands
// over the keys at every size, what it does first and whole, in a prompt and over
// the command line too, until that press or any other key; and a quit typed again
// on the command line quits as ^Q does.
func TestAQuestionStaysUntilItIsAnswered(t *testing.T) {
	for _, w := range []int{60, 80, 120} {
		a := newApp(t, w, 24)
		if err := Execute(a.s, "new pattern mine"); err != nil {
			t.Fatal(err)
		}
		const ask = "unsaved patterns: ^Q again quits without them"
		for _, open := range []string{"", "n", ":"} {
			typeIn(a, open)
			press(a, terminal.KeyCtrlQ, 0)
			if a.quit || !strings.Contains(rowOf(a, saidRow), ask) {
				t.Errorf("%d wide, ^Q after %q: quit %v\n%s", w, open, a.quit, screenOf(a))
			}
			press(a, terminal.KeyEscape, 0)
			if a.quitArmed || strings.Contains(screenOf(a), ask) {
				t.Errorf("%d wide, esc left the question:\n%s", w, screenOf(a))
			}
		}
		press(a, terminal.KeyDelete, 0)
		if !strings.Contains(rowOf(a, saidRow), "del again deletes bass_rolling") && !strings.Contains(rowOf(a, saidRow), "del again deletes mine") {
			t.Errorf("%d wide, del asks:\n%s", w, screenOf(a))
		}
		typeIn(a, ":quit")
		press(a, terminal.KeyEnter, 0)
		typeIn(a, "stat")
		press(a, terminal.KeyEnter, 0)
		typeIn(a, "quit")
		if press(a, terminal.KeyEnter, 0); a.quit {
			t.Errorf("%d wide, a quit after another line quit over unsaved work", w)
		}
		typeIn(a, "quit")
		if press(a, terminal.KeyEnter, 0); !a.quit {
			t.Errorf("%d wide, quit typed twice did not quit:\n%s", w, logOf(a))
		}
	}
}

// TestAScriptOrAPrefixedVerbRunsBehindTheScreen: a script loaded as run runs one,
// and a long verb under the - or the ! a script marks it with, go behind the screen
// as the bare verb does, and a script loaded stops where run does.
func TestAScriptOrAPrefixedVerbRunsBehindTheScreen(t *testing.T) {
	slab := filepath.Join(t.TempDir(), "slow.slab")
	writeFile(t, slab, "wait 200\nnew pattern after\n")
	a := newApp(t, 100, 30)
	for _, l := range []string{"load " + slab, "merge " + slab, "-run " + slab, "! run " + slab} {
		a.exec(l)
		if a.busy == "" {
			t.Fatalf("%s held the screen", l)
		}
		press(a, terminal.KeyEscape, 0)
		press(a, terminal.KeyEnter, 0)
		settle(t, a)
		if a.s.pats.has("after") {
			t.Fatalf("%s stopped ran its last line:\n%s", l, logOf(a))
		}
	}
}

// TestAScreenTooSmallTakesNoKeyButQuitOverAVerb: under the smallest size Esc and
// Enter, unseen, stop no running verb, the notice names it, and ^Q asks over it in
// its own words.
func TestAScreenTooSmallTakesNoKeyButQuitOverAVerb(t *testing.T) {
	release := stopVerb(t)
	a := newApp(t, 59, 15)
	a.exec("hold")
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyEnter, 0)
	press(a, terminal.KeyCtrlQ, 0)
	scr := strings.Join(strings.Fields(screenOf(a)), " ")
	if a.stopSent || a.quit || !strings.Contains(scr, "hold runs on meanwhile") || !strings.Contains(scr, "hold still runs: ^Q again cuts it short and quits") || strings.Contains(scr, "unsaved") {
		t.Errorf("a verb under a small screen, stopped %v, quit %v:\n%s", a.stopSent, a.quit, screenOf(a))
	}
	press(a, terminal.KeyRune, 'x')
	press(a, terminal.KeyCtrlQ, 0)
	if a.quit {
		t.Error("a key between two ^Q left the first standing")
	}
	close(release)
	settle(t, a)
}

// TestAResizeOverAVerbDrawsNoOldFrame: a screen of another width over a running
// verb shows no frame laid out for the old one, though it holds as many cells, and
// a live rip's rows go on filling under it.
func TestAResizeOverAVerbDrawsNoOldFrame(t *testing.T) {
	release := holdVerb(t)
	a := newApp(t, 80, 24)
	a.exec("hold")
	a.handle(terminal.Event{Type: terminal.EventResize, Width: 96, Height: 20})
	a.render()
	if scr := screenOf(a); !strings.Contains(scr, "the screen is laid out for its new size when hold ends") || strings.Contains(scr, "the mix · stopped") {
		t.Errorf("the frame at its new size:\n%s", scr)
	}
	release <- struct{}{}
	settle(t, a)
	a.busy, a.busyArgs, a.busyRip, a.rv.name, a.view, a.ripOpen = "live x take", []string{"live", "x", "take"}, "take", "take", viewRip, true
	ls := &liveShow{name: "take", file: "x"}
	ls.lay(stagedRip(4, []string{"melody"}), make([]float64, 900), 100, 0)
	a.s.live.Store(ls)
	a.render()
	if scr := screenOf(a); !strings.Contains(scr, "4 bars frozen") {
		t.Errorf("a live rip's rows after a resize:\n%s", scr)
	}
	a.busy, a.busyRip = "", ""
	a.s.live.Store(nil)
}

// TestWhatIsNoFileIsNotOpened: enter on a pipe under a document's or a
// recording's name, whose opening would wait for a writer for good, says what it is.
func TestWhatIsNoFileIsNotOpened(t *testing.T) {
	dir := t.TempDir()
	for _, n := range []string{"pipe.toml", "pipe.wav"} {
		if err := syscall.Mkfifo(filepath.Join(dir, n), 0o644); err != nil {
			t.Skip("no pipe here: ", err)
		}
	}
	a := newApp(t, 100, 30)
	a.files.dir = dir
	press(a, terminal.KeyCtrlO, 0)
	for range a.files.rows {
		press(a, terminal.KeyDown, 0)
		if row, _ := a.files.selected(); !row.dir {
			press(a, terminal.KeyEnter, 0)
			if want := row.name + " is no regular file"; a.mode != modeNormal || !strings.Contains(logOf(a), want) || !strings.Contains(rowOf(a, lineRow), want) {
				t.Errorf("enter on %s, want %q:\n%s", row.name, want, screenOf(a))
			}
		}
	}
}

// retype puts text in the line being typed, in the place of what it offered
func retype(a *tuiApp, text string) {
	a.editField.SetValue("")
	typeIn(a, text)
}

// inFolder gives an app folders of its own: a search path's documents land in the
// folder returned, and its files open there
func inFolder(t *testing.T, a *tuiApp) string {
	dir := t.TempDir()
	a.s.files.musicTarget, a.s.files.soundsTarget = filepath.Join(dir, musicFile), filepath.Join(dir, soundsFile)
	a.files.dir = dir
	return dir
}

func fileText(t *testing.T, file string) string {
	t.Helper()
	data, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

// TestAPathTypedIsTheFileWritten: whatever a path holds, blanks, a '#' or a quote,
// the first save, a save into the files' directory and a write of one entry write
// that file and no other, under .toml where the name says no ending and in the home
// a ~ names; another ending and vif's bank are refused, and a path refused stays on
// its line.
func TestAPathTypedIsTheFileWritten(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	t.Setenv("HOME", dir)
	if err := os.Mkdir(filepath.Join(dir, `my "songs" #1`), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := Execute(a.s, "new pattern mine"); err != nil {
		t.Fatal(err)
	}
	a.cursorTo("mine")
	for _, c := range []struct {
		key         func()
		typed, file string
	}{
		{func() { press(a, terminal.KeyCtrlS, 0) }, filepath.Join(dir, `my "songs" #1`, "take 2"), filepath.Join(dir, `my "songs" #1`, "take 2.toml")},
		{func() { typeIn(a, "w") }, "~/one #2.toml", filepath.Join(dir, "one #2.toml")},
		{func() { press(a, terminal.KeyCtrlO, 0); typeIn(a, "s") }, "take #3", filepath.Join(dir, "take #3.toml")},
	} {
		c.key()
		retype(a, c.typed)
		press(a, terminal.KeyEnter, 0)
		if text := fileText(t, c.file); a.mode != modeNormal || !strings.Contains(text, `name = "mine"`) {
			t.Errorf("%q wrote no pattern to %s, mode %d:\n%s", c.typed, c.file, a.mode, logOf(a))
		}
	}
	press(a, terminal.KeyCtrlO, 0)
	take := filepath.Join(dir, "take.wav")
	writeFile(t, take, "a recording")
	a.s.files.bankDirs = []string{filepath.Join(dir, "bank")}
	for _, c := range []struct{ typed, says string }{
		{"take.wav", "error: take.wav: want a name ending in .toml"},
		{"bank/music", "/bank is vif's bank, which no save lands in"},
	} {
		typeIn(a, "s")
		retype(a, c.typed)
		if press(a, terminal.KeyEnter, 0); a.mode != modePrompt || a.editField.Value() != c.typed || !strings.Contains(rowOf(a, saidRow), c.says) {
			t.Errorf("s took %q, mode %d on %q:\n%s", c.typed, a.mode, a.editField.Value(), logOf(a))
		}
		press(a, terminal.KeyEscape, 0)
	}
	if fileText(t, take) != "a recording" {
		t.Error("s wrote over a recording")
	}
	b := newApp(t, 100, 30)
	inFolder(t, b)
	if err := Execute(b.s, "new pattern mine"); err != nil {
		t.Fatal(err)
	}
	press(b, terminal.KeyCtrlS, 0)
	refused := filepath.Join(dir, "one #2.toml", "under a file.toml")
	retype(b, refused)
	press(b, terminal.KeyEnter, 0)
	if b.mode != modePrompt || b.editField.Value() != refused || !strings.Contains(rowOf(b, saidRow), "error: ") {
		t.Errorf("a first save refused left mode %d on %q:\n%s", b.mode, b.editField.Value(), screenOf(b))
	}
}

// TestNoSaveOrLoadLosesWorkUnasked: a save onto a file that is not the document's,
// one onto the document's file changed on disk since, one of a sound no load takes,
// and a load in the place of unsaved work ask first, and Esc leaves everything as it
// was; the document's own file is written unasked, and written again where it is
// gone.
func TestNoSaveOrLoadLosesWorkUnasked(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	other := filepath.Join(dir, "other.toml")
	writeFile(t, other, "# another's\n[[pattern]]\nname = \"theirs\"\nsteps = 16\n")
	for _, l := range []string{"new pattern mine", "new sound blip"} {
		if err := Execute(a.s, l); err != nil {
			t.Fatal(err)
		}
	}
	a.cursorTo("mine")
	was := fileText(t, other)
	asks := func(what, question string) {
		t.Helper()
		if !strings.Contains(rowOf(a, lineRow), question) {
			t.Errorf("%s asked nothing of %q:\n%s", what, question, screenOf(a))
		}
		press(a, terminal.KeyEscape, 0)
		if a.mode == modePrompt { // the line its name was typed on
			press(a, terminal.KeyEscape, 0)
		}
	}
	typeIn(a, "w")
	retype(a, other)
	press(a, terminal.KeyEnter, 0)
	asks("w", "other.toml is there · enter writes over it · esc keeps it")
	press(a, terminal.KeyCtrlO, 0)
	typeIn(a, "s")
	retype(a, "other")
	press(a, terminal.KeyEnter, 0)
	asks("s", "other.toml is there")
	a.files.cur = slices.IndexFunc(a.files.rows, func(r fileRow) bool { return r.name == "other.toml" })
	press(a, terminal.KeyEnter, 0)
	asks("a load", "unsaved patterns give way to other.toml · enter loads it · esc keeps them")
	if fileText(t, other) != was || !a.s.pats.has("mine") || a.s.pats.has("theirs") {
		t.Fatal("esc wrote over the file, or loaded it")
	}

	music, sounds := filepath.Join(dir, "a", musicFile), filepath.Join(dir, "a", soundsFile)
	for _, l := range []string{"save pattern " + music, "save sound " + sounds} {
		a.exec(l)
	}
	line(a, "set mine.desc one")
	press(a, terminal.KeyCtrlS, 0)
	if !strings.Contains(fileText(t, music), `desc = "one"`) || a.mode != modeNormal {
		t.Fatalf("^S asked over the document's own file:\n%s", screenOf(a))
	}
	theirs := fileText(t, music) + "\n[[pattern]]\nname = \"by_hand\"\nsteps = 16\n"
	writeFile(t, music, theirs)
	line(a, "set mine.desc two")
	press(a, terminal.KeyCtrlS, 0)
	asks("^S", "music.toml changed on disk since it was read · enter writes over it · esc leaves it")
	if fileText(t, music) != theirs {
		t.Error("esc wrote over what changed on disk")
	}
	press(a, terminal.KeyCtrlS, 0)
	press(a, terminal.KeyEnter, 0)
	if !strings.Contains(fileText(t, music), `desc = "two"`) {
		t.Errorf("enter saved nothing:\n%s", logOf(a))
	}
	os.Remove(music)
	press(a, terminal.KeyCtrlS, 0)
	if !strings.Contains(fileText(t, music), `desc = "two"`) {
		t.Errorf("^S left a file gone unwritten:\n%s", logOf(a))
	}
	line(a, "set blip.duration 99")
	press(a, terminal.KeyCtrlS, 0)
	asks("^S over a sound no load takes", "blip does not validate, and a load leaves it out")
}

// TestAFailedSaveIsTheLastThingSaid: where the patterns' save fails and the sounds'
// after it does not, the failure is what the screen says.
func TestAFailedSaveIsTheLastThingSaid(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	for _, l := range []string{"new pattern mine", "new sound blip", "save pattern " + filepath.Join(dir, "d", musicFile), "save sound " + filepath.Join(dir, soundsFile), "set mine.desc x", "set blip.duration 0.3"} {
		a.exec(l)
	}
	os.RemoveAll(filepath.Join(dir, "d"))
	writeFile(t, filepath.Join(dir, "d"), "a file where the folder was")
	press(a, terminal.KeyCtrlS, 0)
	if !strings.Contains(rowOf(a, saidRow), "error: the patterns are not saved: ") || !strings.Contains(fileText(t, filepath.Join(dir, soundsFile)), "duration = 0.3") {
		t.Errorf("both saved, the patterns refused:\n%s\n%s", screenOf(a), logOf(a))
	}
}

// TestADocumentOfVoicesOrSongsAloneIsNotSeededOver: the TUI seeds the built-ins only
// over a document that holds nothing, so an override of voices alone, or of songs
// alone, keeps its entries and its file; and an override that does not load is said
// over the seeding.
func TestADocumentOfVoicesOrSongsAloneIsNotSeededOver(t *testing.T) {
	dir := t.TempDir()
	voices, songs := filepath.Join(dir, "v.toml"), filepath.Join(dir, "s.toml")
	writeFile(t, voices, "[[voice]]\nname = \"mine\"\nwave = \"saw\"\nlevel = 0.5\n")
	writeFile(t, songs, "[[song]]\nname = \"tune\"\nbpm = 120\nroot = 40\nscale = \"phrygian\"\nbars = [[\"\", \"\", \"\", \"\"]]\n")
	a := newApp(t, 100, 30)
	for _, l := range []string{"load sound " + voices, "load pattern " + songs} {
		if err := Execute(a.s, l); err != nil {
			t.Fatal(err)
		}
	}
	a.seed()
	if !a.s.voices.has("mine") || a.s.sounds.src != voices || !a.s.songs.has("tune") || a.s.pats.src != songs {
		t.Errorf("seeded over: voices %v of %q, songs %v of %q", a.s.voices.order, a.s.sounds.src, a.s.songs.order, a.s.pats.src)
	}
	b := newApp(t, 100, 30)
	b.s.files.music = filepath.Join(dir, "broken.toml") // as adoptOverrides leaves one it refused
	b.seed()
	b.render()
	if !b.s.pats.has("bass_rolling") || !strings.Contains(rowOf(b, saidRow), "/broken.toml does not load, so the built-ins stand in its place") {
		t.Errorf("an override that does not load:\n%s", screenOf(b))
	}
	c := newApp(t, 100, 30) // its cause is the last word over the patterns that lack its voices
	runs(t, c, "new pattern p", "set p.track.0.instr my_voice")
	c.s.files.sounds = filepath.Join(dir, "broken.toml")
	c.seed()
	c.render()
	if !c.unapplied("p") || !strings.Contains(rowOf(c, saidRow), "/broken.toml does not load") {
		t.Errorf("over a pattern that lacks its voice:\n%s", screenOf(c))
	}
}

// TestAValueTypedInAFieldIsWhole: a '#', quotes and blanks in a row typed in a field
// are its value's, and enter on a value as it stands leaves it.
func TestAValueTypedInAFieldIsWhole(t *testing.T) {
	a := newApp(t, 100, 30)
	if err := Execute(a.s, "new pattern p"); err != nil {
		t.Fatal(err)
	}
	const val = `take #2, the "good"  one`
	desc := func() string { d, _ := a.s.pats.get("p"); return d.Desc }
	a.cursorTo("p")
	for range 2 {
		typeIn(a, "f")
		for i := range a.nodes {
			if a.nodes[i].Key == "p.desc" {
				a.tree.Cursor = i
			}
		}
		press(a, terminal.KeyEnter, 0)
		if a.editPath != "p.desc" {
			t.Fatalf("enter on desc edits %q", a.editPath)
		}
		if desc() == "" {
			typeIn(a, val)
		}
		press(a, terminal.KeyEnter, 0)
		press(a, terminal.KeyEscape, 0)
		if desc() != val {
			t.Fatalf("desc is %q, want %q:\n%s", desc(), val, logOf(a))
		}
	}
}

// TestATakeOutlivesWhatIsPressedOverIt: over a take being recorded undo and a change
// of length wait for it, ^Q asks, ^S and tab write it first, a pattern cut short
// under it loses the notes past its end alone, and a pattern with no track left for
// one records none.
func TestATakeOutlivesWhatIsPressedOverIt(t *testing.T) {
	a := newApp(t, 100, 30)
	inFolder(t, a)
	if err := Execute(a.s, "new pattern p"); err != nil {
		t.Fatal(err)
	}
	take := func() {
		a.openEditor("p", focusKeys)
		a.keys.rec, a.keys.take = true, []takeNote{{pos: 0, midi: 52, dur: 2, vel: 0.8}, {pos: 12, midi: 55, dur: 2, vel: 0.8}}
		for i := range a.keys.take {
			a.keys.take[i].instr = audio.InstrPiano
		}
		a.render()
	}
	tracks := func() int { d, _ := a.s.pats.get("p"); return len(d.Track) }
	take()
	press(a, terminal.KeyCtrlZ, 0)
	typeIn(a, `\`)
	if !a.s.pats.has("p") || !a.keys.rec || len(a.keys.take) != 2 || strings.Contains(screenOf(a), "^Z undo") {
		t.Fatalf("^Z and \\ over a take:\n%s", logOf(a))
	}
	press(a, terminal.KeyCtrlS, 0)
	press(a, terminal.KeyEscape, 0)
	if a.keys.rec || tracks() != 2 {
		t.Errorf("^S left the take unwritten, %d tracks:\n%s", tracks(), logOf(a))
	}
	a.exec("save pattern")
	take()
	press(a, terminal.KeyCtrlQ, 0)
	if a.quit || !strings.Contains(rowOf(a, saidRow), "^Q again quits without 2 notes of a take · enter writes the take") {
		t.Errorf("^Q over a take: quit %v\n%s", a.quit, screenOf(a))
	}
	press(a, terminal.KeyTab, 0)
	if a.keys.rec || tracks() != 3 {
		t.Errorf("tab left the take unwritten, %d tracks", tracks())
	}
	press(a, terminal.KeyTab, 0)
	take()
	line(a, "set p.steps 8")
	press(a, terminal.KeyEnter, 0)
	if d, _ := a.s.pats.get("p"); len(d.Track) != 4 || len(d.Track[3].Event) != 1 || !strings.Contains(logOf(a), "1 note past p's end left out") {
		t.Errorf("a take over a pattern cut short: %d tracks\n%s", tracks(), logOf(a))
	}
	for tracks() < audio.MaxPatternTracks {
		if err := Execute(a.s, "mix p.track.0 p"); err != nil {
			t.Fatal(err)
		}
	}
	press(a, terminal.KeyEnter, 0)
	if a.keys.rec || !strings.Contains(logOf(a), "p holds 32 tracks and a pattern at most 32") {
		t.Errorf("a take with no track to go to: recording %v", a.keys.rec)
	}
}

// TestATakesNotesAreOnesItsPatternHolds: a note outside the octaves a step holds in
// the key sounds and joins no take, and one that starts the transport joins it.
func TestATakesNotesAreOnesItsPatternHolds(t *testing.T) {
	a := newApp(t, 100, 30)
	for _, l := range []string{"new pattern p", "key 60 major"} {
		if err := Execute(a.s, l); err != nil {
			t.Fatal(err)
		}
	}
	a.openEditor("p", focusKeys)
	press(a, terminal.KeyEnter, 0)
	waitFor(t, a.s.eng.IsMusicPlaying, "the take never started the transport")
	a.exec("music stop")
	waitFor(t, func() bool { return !a.s.eng.IsMusicPlaying() }, "the transport never stopped")
	typeIn(a, "z")
	if len(a.keys.take) != 1 || strings.Contains(logOf(a), "nothing to record against") {
		t.Errorf("the note that starts the transport: %d in the take\n%s", len(a.keys.take), logOf(a))
	}
	a.keys.oct = 0
	typeIn(a, "z")
	if len(a.keys.take) != 1 || !strings.Contains(logOf(a), "C0 is not in the take: a step holds octaves -2 to 8 of C4 major") {
		t.Errorf("a note no step holds: %d in the take\n%s", len(a.keys.take), logOf(a))
	}
}

// TestTheMixGoesByWhatItIsAsked: a pattern put in while the transport runs is in the
// mix at once, and says it waits for its bar line; one key takes it out before it
// sounds, moves it to another slot with no gap or a second copy, and taking out the
// one that sounds stops nothing that waits; and one no slot takes leaves the mix be.
func TestTheMixGoesByWhatItIsAsked(t *testing.T) {
	a := newApp(t, 100, 30)
	for _, l := range []string{"builtin pattern", "bpm 40"} { // a bar of six seconds
		if err := Execute(a.s, l); err != nil {
			t.Fatal(err)
		}
	}
	on := func(n string) { a.cursorTo(n); a.render() }
	asked := func(want ...string) {
		t.Helper()
		var got []string
		for _, id := range a.s.slots {
			got = append(got, patName(id))
		}
		if !slices.Equal(got, want) {
			t.Fatalf("the slots are asked %v, want %v:\n%s", got, want, logOf(a))
		}
	}
	on("beat_basic")
	press(a, terminal.KeyEnter, 0)
	waitFor(t, func() bool {
		press(a, terminal.KeyNone, 0)
		return a.sig.running && patName(a.sig.slots[0]) == "beat_basic"
	}, "the beat never started")
	on("bass_rolling")
	press(a, terminal.KeyEnter, 0)
	asked("beat_basic", "-", "-", "bass_rolling")
	lacks(t, a, "a bass that waits", "enter takes bass_rolling out of the mix, where it waits for its slot's bar line", "then bass_rolling, from its bar line")
	on("beat_basic")
	press(a, terminal.KeyEnter, 0)
	asked("-", "-", "-", "bass_rolling")
	if !a.s.eng.IsMusicPlaying() || strings.Contains(logOf(a), "every slot clear") {
		t.Fatalf("taking the beat out stopped the bass that waits:\n%s", logOf(a))
	}
	on("bass_rolling")
	typeIn(a, "12")
	asked("-", "-", "bass_rolling", "-")
	press(a, terminal.KeyEnter, 0)
	asked("-", "-", "-", "-")
	if !strings.Contains(logOf(a), "every slot clear") {
		t.Errorf("the last pattern out left the transport running:\n%s", logOf(a))
	}
	for _, l := range []string{"new pattern broken", "set broken.track.0.event.0.vel 9"} {
		if err := Execute(a.s, l); err != nil {
			t.Fatal(err)
		}
	}
	on("broken")
	press(a, terminal.KeyEnter, 0)
	if asked("-", "-", "-", "-"); !strings.Contains(rowOf(a, saidRow), "error: ") {
		t.Errorf("a pattern no slot takes:\n%s", screenOf(a))
	}
}

// TestWhatIsGoneFromTheListIsGoneFromTheMix: a pattern deleted, and one an undo
// takes back, go out of the slot they play in.
func TestWhatIsGoneFromTheListIsGoneFromTheMix(t *testing.T) {
	a := newApp(t, 100, 30)
	if err := Execute(a.s, "builtin pattern"); err != nil {
		t.Fatal(err)
	}
	typeIn(a, "n")
	press(a, terminal.KeyEnter, 0)
	if a.slotOf("new_1") < 0 {
		t.Fatalf("n put new_1 in no slot:\n%s", logOf(a))
	}
	press(a, terminal.KeyCtrlZ, 0)
	if a.s.pats.has("new_1") || a.slotOf("new_1") >= 0 {
		t.Errorf("^Z took new_1 from the list %v and left it in slot %d", !a.s.pats.has("new_1"), a.slotOf("new_1"))
	}
	a.cursorTo("beat_basic")
	press(a, terminal.KeyEnter, 0)
	press(a, terminal.KeyDelete, 0)
	press(a, terminal.KeyDelete, 0)
	if a.s.pats.has("beat_basic") || a.slotOf("beat_basic") >= 0 {
		t.Errorf("del del took beat_basic from the list %v and left it in slot %d", !a.s.pats.has("beat_basic"), a.slotOf("beat_basic"))
	}
}

// TestUndoMarksWhatTheRegistryHoldsOtherwise: an edit that applied what it wrote,
// once undone, leaves its entries marked unapplied, so that the next play or export
// takes the document's and not the one taken back.
func TestUndoMarksWhatTheRegistryHoldsOtherwise(t *testing.T) {
	a := newApp(t, 100, 30)
	if err := Execute(a.s, "builtin pattern"); err != nil {
		t.Fatal(err)
	}
	slab := filepath.Join(t.TempDir(), "edit.slab")
	writeFile(t, slab, "set beat_basic.track.0.event.0.vel 0.1\napply beat_basic\n")
	a.exec("run " + slab)
	settle(t, a)
	press(a, terminal.KeyCtrlZ, 0)
	if d, _ := a.s.pats.get("beat_basic"); d.Track[0].Event[0].Vel == 0.1 || !a.s.pats.isDirty("beat_basic") {
		t.Errorf("undone, beat_basic at %v is marked unapplied %v", d.Track[0].Event[0].Vel, a.s.pats.isDirty("beat_basic"))
	}
}

// TestNoExportWritesOverARecording: x refuses the recording a rip or a song was
// ripped from, the line open again, and offers a score's export another name than
// the score's own.
func TestNoExportWritesOverARecording(t *testing.T) {
	dir := t.TempDir()
	wav, mid := filepath.Join(dir, "take.wav"), filepath.Join(dir, "tune.mid")
	writeWAV(t, wav, thumpLoop())
	scoreFile(t, mid)
	a := newApp(t, 100, 30)
	was := fileText(t, wav)
	a.s.songs.put(&audio.SongDef{Name: "take", BPM: 120, Root: audio.DefaultRootNote, Scale: "phrygian", Bars: [][]string{{"beat_basic", "", "", ""}}}, true)
	a.s.rips["take"] = &ripped{rip: synthRip(2, []string{"melody"}), x: make([]float64, 500), rate: 100, channels: 1, file: wav, compress: true}
	a.openRip("take")
	typeIn(a, "x")
	retype(a, wav)
	press(a, terminal.KeyEnter, 0)
	press(a, terminal.KeyEnter, 0)
	if a.mode != modePrompt || fileText(t, wav) != was || !strings.Contains(rowOf(a, saidRow), "error: take.wav is what take was ripped from") {
		t.Errorf("x over the recording, mode %d:\n%s", a.mode, screenOf(a))
	}
	press(a, terminal.KeyEscape, 0)
	a.s.rips["tune"] = &ripped{rip: synthRip(2, []string{"melody"}), file: mid}
	a.openRip("tune")
	typeIn(a, "x")
	if got := a.editField.Value(); got != filepath.Join(dir, "tune_notes.mid") {
		t.Errorf("a score's export is offered %q", got)
	}
}

// TestADocumentIsUnsavedWhileItsFileHoldsAnother: the voices a rip registers, an entry
// reverted after a save, voices seeded into a document of a file and a score loaded
// in the patterns' place count as unsaved, though no edit marked them, and ^S writes
// them; an edit undone leaves nothing to save.
func TestADocumentIsUnsavedWhileItsFileHoldsAnother(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	a.seed()
	mid := filepath.Join(dir, "tune.mid")
	scoreFile(t, mid)
	unsaved := func(when, want string) {
		t.Helper()
		if got := strings.Join(a.unsaved(), " and "); got != want {
			t.Errorf("%s: unsaved %q, want %q", when, got, want)
		}
	}
	unsaved("seeded", "")
	ripIn(t, a, mid, "tune")
	unsaved("a rip that registers voices", "patterns and sounds")
	press(a, terminal.KeyCtrlS, 0)
	press(a, terminal.KeyEnter, 0)
	press(a, terminal.KeyEnter, 0)
	if text := fileText(t, a.s.files.soundsTarget); !strings.Contains(text, `name = "tune_melody_voice"`) {
		t.Errorf("^S wrote no voice of the rip's:\n%s", logOf(a))
	}
	unsaved("^S", "")
	a.exec("set beat_basic.steps 32")
	unsaved("an edit", "patterns")
	a.exec("undo")
	unsaved("the edit undone", "")
	a.exec("set beat_basic.steps 32")
	a.exec("save pattern")
	a.exec("revert beat_basic")
	unsaved("an entry reverted after a save", "patterns")
	a.exec("save pattern")
	a.exec("del tune_melody_voice")
	a.exec("save sound")
	unsaved("a voice deleted and saved", "")
	a.exec("builtin voice")
	unsaved("voices seeded into a file's document", "sounds")
	a.exec("save sound")
	a.exec("load " + mid)
	unsaved("a score in the patterns' place", "patterns")
}

// TestASaveOfWhatWillNotLoadIsASave: an entry that does not validate is saved as any
// other, and what differs from the file since is unsaved, though it is as seeded.
func TestASaveOfWhatWillNotLoadIsASave(t *testing.T) {
	a := newApp(t, 100, 30)
	inFolder(t, a)
	a.seed()
	a.exec("add kick.bus")
	a.exec("save sound")
	if got := a.unsaved(); len(got) != 0 {
		t.Errorf("saved, and %v unsaved:\n%s", got, logOf(a))
	}
	a.exec("undo")
	if got := strings.Join(a.unsaved(), " "); got != "sounds" {
		t.Errorf("the edit undone, %q unsaved of a file that holds it", got)
	}
}

// TestTheVoiceInHandIsMarkedAndInView: the keyboard's row of voices marks the one in
// hand by more than its color and shows it, and the velocity, however many there are.
func TestTheVoiceInHandIsMarkedAndInView(t *testing.T) {
	a := newApp(t, 60, 16)
	if err := Execute(a.s, "new pattern p"); err != nil {
		t.Fatal(err)
	}
	for i := range 8 {
		n := fmt.Sprintf("evening_song_%d_voice", i)
		for _, l := range []string{"new voice " + n, "apply " + n} {
			if err := Execute(a.s, l); err != nil {
				t.Fatal(err)
			}
		}
	}
	a.openEditor("p", focusKeys)
	a.render()
	for range len(audio.TonalInstruments()) {
		if row, want := rowOf(a, 2), "›"+audio.InstrumentName(a.keys.instr); !strings.Contains(row, want) || !strings.Contains(row, "0.80") {
			t.Errorf("the voices' row lacks %q or the velocity: %q", want, row)
		}
		press(a, terminal.KeyDown, 0)
	}
}

// TestAnEditUndoneInRipLeavesThePatternInHandWhole: undo in Rip of an edit made in the
// grid, whose cursor was on what the edit added, leaves a grid Tab goes back to.
func TestAnEditUndoneInRipLeavesThePatternInHandWhole(t *testing.T) {
	a := newApp(t, 100, 30)
	a.s.rips["take"] = &ripped{rip: synthRip(2, []string{"melody"}), file: "take.wav"}
	press(a, terminal.KeyRune, 'n')
	press(a, terminal.KeyEnter, 0)
	press(a, terminal.KeyEnter, 0)
	press(a, terminal.KeyRune, 'a')
	if a.ed == nil || a.ed.trk != 1 {
		t.Fatalf("a pattern of two tracks in hand: %+v", a.ed)
	}
	press(a, terminal.KeyTab, 0)
	press(a, terminal.KeyCtrlZ, 0)
	press(a, terminal.KeyTab, 0)
	if scr := screenOf(a); a.view != viewEdit || a.ed.trk != 0 || !strings.Contains(scr, "› 0 kick") {
		t.Errorf("back in the grid on track %d:\n%s", a.ed.trk, scr)
	}
}

// TestALineOnAPipeOpensNothing: a line that would read a pipe or write one is refused in
// words where opening it would hold the screen for good.
func TestALineOnAPipeOpensNothing(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern mine")
	pipe := filepath.Join(t.TempDir(), "pipe.toml")
	if err := syscall.Mkfifo(pipe, 0o644); err != nil {
		t.Skip(err)
	}
	for _, l := range []string{"load pattern " + pipe, "merge " + pipe, "rip " + pipe + " take", "run " + pipe, "save pattern " + pipe, "write mine " + pipe} {
		if err := a.exec(l); err == nil || !strings.Contains(err.Error(), "is no regular file: a pipe or a device") || a.busy != "" {
			t.Errorf("%s: %v, busy %q", l, err, a.busy)
		}
	}
}

// TestATooSmallScreenOffersWhatWorksThere: over unsaved work the notice asks for ^Q alone.
func TestATooSmallScreenOffersWhatWorksThere(t *testing.T) {
	a := newApp(t, minW-1, minH)
	a.exec("new pattern mine")
	press(a, terminal.KeyCtrlQ, 0)
	if scr := strings.Join(strings.Fields(screenOf(a)), " "); !strings.Contains(scr, "unsaved patterns: ^Q again quits without them") || strings.Contains(scr, "^S") {
		t.Errorf("^Q on a screen too small:\n%s", screenOf(a))
	}
}

// TestAQuestionWithdrawnLeavesTheScreen: what ^Q and del ask a second press of is off the
// row with the first other key, though the log keeps it.
func TestAQuestionWithdrawnLeavesTheScreen(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern mine")
	for _, k := range []terminal.Key{terminal.KeyCtrlQ, terminal.KeyDelete} {
		press(a, k, 0)
		if !strings.Contains(rowOf(a, saidRow), "again") {
			t.Errorf("asked: %q", rowOf(a, saidRow))
		}
		press(a, terminal.KeyRune, 'k')
		if got := rowOf(a, saidRow); strings.Contains(got, "again") || strings.Contains(got, "unsaved") {
			t.Errorf("withdrawn, the row still says %q", got)
		}
	}
	if !strings.Contains(logOf(a), "quit again to discard") {
		t.Error("the log lost it")
	}
}

// TestAQuitOffersOnlyWhatWorks: over a line being typed ^Q's question names no ^S, which
// the line keeps from it, and a document whose file went from the disk is asked about.
func TestAQuitOffersOnlyWhatWorks(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	runs(t, a, "new pattern mine")
	press(a, terminal.KeyRune, '/')
	if press(a, terminal.KeyCtrlQ, 0); strings.Contains(rowOf(a, saidRow), "^S") {
		t.Errorf("over a line: %q", rowOf(a, saidRow))
	}
	press(a, terminal.KeyEscape, 0)
	file := filepath.Join(dir, "gone.toml")
	runs(t, a, "save pattern "+file)
	if err := os.Remove(file); err != nil {
		t.Fatal(err)
	}
	press(a, terminal.KeyRune, '/')
	if press(a, terminal.KeyCtrlQ, 0); strings.Contains(rowOf(a, saidRow), "^S") || !strings.Contains(rowOf(a, saidRow), "gone.toml, on no disk now") {
		t.Errorf("over a line, its file gone: %q", rowOf(a, saidRow))
	}
	press(a, terminal.KeyEscape, 0)
	if press(a, terminal.KeyCtrlQ, 0); a.quit || !strings.Contains(rowOf(a, saidRow), "^Q again quits without gone.toml, on no disk now") {
		t.Errorf("quit %v, said %q", a.quit, rowOf(a, saidRow))
	}
	press(a, terminal.KeyCtrlS, 0)
	if press(a, terminal.KeyCtrlQ, 0); !a.quit || !fileThere(file) {
		t.Errorf("after ^S quit %v, the file there %v", a.quit, fileThere(file))
	}
}

// TestAQuestionsKeysSayWhatTheyDo: the row of keys under a question has what Enter and
// Esc would do, which a narrow row cuts off the question.
func TestAQuestionsKeysSayWhatTheyDo(t *testing.T) {
	a := newApp(t, 60, 16)
	a.ask("take_melody_a was edited since it was made · enter makes the song anew over the edits · esc keeps them, ^S saves", func() {}, nil)
	press(a, terminal.KeyNone, 0)
	if bar := rowOf(a, -2) + rowOf(a, -1); !strings.Contains(bar, "enter makes the song anew over the edits") || !strings.Contains(bar, "esc keeps them ") {
		t.Errorf("the keys: %q", bar)
	}
}

// TestAFolderTypedIsNoFilesName: a path that ends in a slash is refused on its line, and
// no file without a name is written in it.
func TestAFolderTypedIsNoFilesName(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	runs(t, a, "new pattern mine")
	press(a, terminal.KeyCtrlS, 0)
	answer(a, dir+"/")
	if a.mode != modePrompt || !strings.Contains(rowOf(a, saidRow), "is a folder") {
		t.Errorf("with its slash: mode %d, said %q", a.mode, rowOf(a, saidRow))
	}
	answer(a, dir+"/.toml")
	if a.mode != modePrompt || !strings.Contains(rowOf(a, saidRow), "names no file") {
		t.Errorf("an ending alone: mode %d, said %q", a.mode, rowOf(a, saidRow))
	}
	answer(a, dir)
	if files, _ := os.ReadDir(dir); a.mode != modePrompt || !strings.Contains(rowOf(a, saidRow), "is a folder: type the file's name after it") || slices.ContainsFunc(files, func(f os.DirEntry) bool { return f.Name() == ".toml" }) {
		t.Errorf("mode %d, said %q, %v", a.mode, rowOf(a, saidRow), files)
	}
}

// TestWOverTheDocumentsOwnFileIsRefused: w writes one entry, which would be all the
// document's own file held, and a rip's score is written over by no key.
func TestWOverTheDocumentsOwnFileIsRefused(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	own, score := filepath.Join(dir, musicFile), filepath.Join(dir, "tune.mid")
	runs(t, a, "builtin pattern", "save pattern "+own, "write bass_rolling "+score, "rip "+score+" tune")
	a.cursorTo("bass_rolling")
	for file, says := range map[string]string{own: "is a document's own file, which ^S saves whole", filepath.Dir(own) + "/./" + musicFile: "is a document's own file", score: "tune.mid is what tune was ripped from"} {
		was := fileText(t, file)
		press(a, terminal.KeyRune, 'w')
		answer(a, file)
		if a.mode != modePrompt || !strings.Contains(rowOf(a, saidRow), says) || fileText(t, file) != was {
			t.Errorf("w to %s: mode %d, said %q", filepath.Base(file), a.mode, rowOf(a, saidRow))
		}
		press(a, terminal.KeyEscape, 0)
	}
}

// TestASaveLeftOutForOneDocumentGoesOnToTheOther: Esc over a file changed on disk leaves
// that file alone, and the sounds are saved all the same.
func TestASaveLeftOutForOneDocumentGoesOnToTheOther(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	music, sounds := filepath.Join(dir, musicFile), filepath.Join(dir, soundsFile)
	runs(t, a, "builtin pattern", "new sound blip", "save pattern "+music, "save sound "+sounds)
	a.noteDisk([]string{"save"})
	os.WriteFile(music, []byte(fileText(t, music)+"# another's\n"), 0o644)
	runs(t, a, "set beat_basic.steps 32", "set blip.duration 0.3")
	press(a, terminal.KeyCtrlS, 0)
	shows(t, a, "a file changed on disk", lineRow, "music.toml changed on disk since it was read")
	press(a, terminal.KeyEscape, 0)
	if !strings.Contains(fileText(t, sounds), "duration = 0.3") || !strings.HasSuffix(fileText(t, music), "# another's\n") {
		t.Errorf("after esc: the sounds saved %v; said %q", strings.Contains(fileText(t, sounds), "duration = 0.3"), rowOf(a, saidRow))
	}
}

// TestALoadOverEditsSaysTheyComeBack: a load typed over what was not saved says that ^Z
// brings it back, and ^Z does.
func TestALoadOverEditsSaysTheyComeBack(t *testing.T) {
	a := newApp(t, 100, 30)
	file := filepath.Join(inFolder(t, a), "one.toml")
	runs(t, a, "builtin pattern", "write bass_rolling "+file, "new pattern mine")
	a.exec("load pattern " + file)
	a.render()
	shows(t, a, "a load over an edit", saidRow, "1 pattern(s) loaded", "^Z brings back what was not saved")
	press(a, terminal.KeyCtrlZ, 0)
	if !a.s.pats.has("mine") {
		t.Errorf("mine is not back: %q", rowOf(a, saidRow))
	}
	a.exec("save pattern " + file)
	a.exec("load pattern " + file)
	if said, _, _ := a.log.newest(); strings.Contains(said, "brings back") {
		t.Errorf("a load over nothing unsaved: %q", said)
	}
}

// TestAnEntryNamedAllTakesNoKey: an entry a file brings in as "all" or "-" is one no
// command names, and its row says so in place of offering keys that work on every entry.
func TestAnEntryNamedAllTakesNoKey(t *testing.T) {
	a := newApp(t, 100, 30)
	file := filepath.Join(inFolder(t, a), "odd.toml")
	track := "\nsteps = 16\n[[pattern.track]]\ninstr = \"kick\"\nevent = [{pos = 0, vel = 0.9}]\n"
	os.WriteFile(file, []byte("[[pattern]]\nname = \"all\""+track+"[[pattern]]\nname = \"-\""+track), 0o644)
	runs(t, a, "builtin pattern", "merge "+file, "set beat_basic.steps 32")
	for _, name := range []string{"all", "-"} {
		a.cursorTo(name)
		for _, k := range "r0 a" {
			press(a, terminal.KeyRune, k)
		}
		shows(t, a, name, lineRow, fmt.Sprintf("%q takes no key: to a command it is every entry, or none", name))
	}
	if d, _ := a.s.pats.get("beat_basic"); d.Steps != 32 || !a.unapplied("beat_basic") || a.s.eng.IsMusicPlaying() {
		t.Errorf("the keys reached beat_basic: %d steps, unapplied %v, playing %v", d.Steps, a.unapplied("beat_basic"), a.s.eng.IsMusicPlaying())
	}
}

// TestALineRefusedUnderAPrefixLeavesItsEntryAsItWas: a set opened with - or ! that a field
// refuses makes no table on its way, as one without.
func TestALineRefusedUnderAPrefixLeavesItsEntryAsItWas(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "builtin sound")
	was := a.s.entrySum("kick")
	for _, pre := range []string{"-", "!"} {
		a.exec(pre + "set kick.layer.0.source.burst.count 3x")
		if a.s.entrySum("kick") != was || a.exec("play kick") != nil {
			t.Errorf("%sset: the sound changed, or plays no more: %s", pre, rowOf(a, saidRow))
		}
	}
}

// TestASongTheRipSetsATempoOverGoesOnAtIt: a rip made while a song plays sets the tempo
// of the session, and the song's end does not put its own back.
func TestASongTheRipSetsATempoOverGoesOnAtIt(t *testing.T) {
	a := newApp(t, 100, 30)
	a.s.song = playingSong("tune")
	a.setAside([]string{"rip", "x", "y"})
	a.s.bpm, a.aside.s.bpm = 60, 121
	a.takeAside()
	if a.s.bpm != 60 {
		t.Errorf("the rip set 60 bpm, the session is at %d", a.s.bpm)
	}
	a.setAside([]string{"fit", "x"})
	a.aside.s.bpm = 121
	if a.takeAside(); a.s.bpm != 121 {
		t.Errorf("the song went on to 121 bpm under a fit, the session is at %d", a.s.bpm)
	}
}

// TestTheBuiltInsOverUnsavedWorkLeaveItMarked: builtin typed over what no file holds says
// that ^Z brings it back, and a quit still warns; over entries saved in a file it says so
// of what it took the place of.
func TestTheBuiltInsOverUnsavedWorkLeaveItMarked(t *testing.T) {
	a := newApp(t, 120, 30)
	dir := inFolder(t, a)
	runs(t, a, "new pattern mine", "new voice my_organ")
	a.exec("builtin pattern")
	a.render()
	shows(t, a, "over an unsaved pattern", saidRow, "^Z brings back what was not saved")
	press(a, terminal.KeyCtrlQ, 0)
	if a.quit || !strings.Contains(rowOf(a, saidRow), "unsaved patterns") {
		t.Errorf("^Q quits %v, said %q", a.quit, rowOf(a, saidRow))
	}
	press(a, terminal.KeyCtrlZ, 0)
	if !a.s.pats.has("mine") {
		t.Error("^Z brings mine back not")
	}
	a.exec("save sound " + filepath.Join(dir, soundsFile))
	a.exec("save pattern " + filepath.Join(dir, musicFile))
	a.exec("builtin sound")
	a.render()
	shows(t, a, "over a saved voice", saidRow, "^Z brings back what they took the place of")
}

// TestATakeIsWrittenAsTheScreenCloses: a signal or a hung-up terminal in the middle of a
// take leaves its notes in their pattern, which is then what is said to be unwritten.
func TestATakeIsWrittenAsTheScreenCloses(t *testing.T) {
	for _, ev := range []terminal.EventType{terminal.EventClosed, terminal.EventError} {
		a := inGrid(t, 100, 30, "new pattern p", "apply p")
		file := filepath.Join(t.TempDir(), "p.toml")
		a.exec("save pattern " + file)
		press(a, terminal.KeyRune, 'i')
		press(a, terminal.KeyEnter, 0)
		press(a, terminal.KeyRune, 'z')
		a.handle(terminal.Event{Type: ev})
		if d, _ := a.s.pats.get("p"); !a.quit || len(d.Track) != 2 || !strings.Contains(a.unkept(), "the pattern document's changes") {
			t.Errorf("event %v: quit %v, %d tracks, unkept %q", ev, a.quit, len(d.Track), a.unkept())
		}
	}
}

// TestAScriptLeavesTheKeysOnWhatItMade: a script run from the files comes back on the list
// of what it made, the cursor on the first of it.
func TestAScriptLeavesTheKeysOnWhatItMade(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	for file, want := range map[string]struct {
		line, name string
		kind       int
	}{"zap.slab": {"new sound zap", "zap", kindSound}, "both.slab": {"new voice reed\nnew pattern tap", "tap", kindPattern}} {
		os.WriteFile(filepath.Join(dir, file), []byte(want.line+"\n"), 0o644)
		a.exec("run " + filepath.Join(dir, file))
		settle(t, a)
		if a.kind != want.kind || a.selName() != want.name || a.files.open {
			t.Errorf("after %s: list %d on %q, files %v", file, a.kind, a.selName(), a.files.open)
		}
	}
}

// TestNoTypedLineWritesADocumentOverARecording: a save or a write typed with a recording's
// name, or a score's, is refused where that is there, and a pattern's notes still go into
// a .mid of their own.
func TestNoTypedLineWritesADocumentOverARecording(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	runs(t, a, "builtin pattern")
	at := func(n string) string { return filepath.Join(dir, n) }
	writeWAV(t, at("demo.wav"), make([]float64, 44100))
	was := fileText(t, at("demo.wav"))
	for line, ok := range map[string]bool{"save pattern " + at("demo.wav"): false, "write beat_basic " + at("demo.wav"): false, "write bass_rolling " + at("bass.mid"): true, "save pattern " + at("mine.toml"): true} {
		if err := a.exec(line); (err == nil) != ok {
			t.Errorf("%s: %v", line, err)
		}
	}
	if err := a.exec("write bass_rolling " + at("bass.mid")); err != nil {
		t.Errorf("its own .mid again: %v", err)
	}
	if a.exec("save pattern "+at("bass.mid")) == nil || fileText(t, at("demo.wav")) != was {
		t.Error("a document is written over a score, or the recording")
	}
}

// TestALoadSaysWhatItLeftOut: a sound file that holds one sound no load takes loads the
// rest, and says which it left out, in the files as at the start.
func TestALoadSaysWhatItLeftOut(t *testing.T) {
	a := newApp(t, 120, 30)
	file := filepath.Join(inFolder(t, a), "s.toml")
	runs(t, a, "new sound zap", "write zap "+file)
	os.WriteFile(file, []byte(fileText(t, file)+strings.Replace(strings.Replace(fileText(t, file), `"zap"`, `"gong"`, 1), `kind = "osc"`, `kind = "osk"`, 1)), 0o644)
	a.exec("load sound " + file)
	a.render()
	shows(t, a, "a load of a file with a sound that does not validate", saidRow, `error: s.toml holds what did not load: sound "gong"`)
	if !a.s.sounds.has("zap") || a.s.sounds.has("gong") {
		t.Errorf("sounds %v", a.s.sounds.order)
	}
	b := newApp(t, 120, 30)
	runs(t, b, "load sound "+file, "apply all")
	b.seed()
	b.render()
	shows(t, b, "the start over it", saidRow, `error: s.toml holds what did not load: sound "gong"`)
}

// TestAQuitOverATakeNamesTheUnsavedToo: ^Q while a take is recorded names what else the
// second one loses.
func TestAQuitOverATakeNamesTheUnsavedToo(t *testing.T) {
	a := inGrid(t, 100, 30, "new pattern p", "apply p")
	press(a, terminal.KeyRune, 'i')
	press(a, terminal.KeyEnter, 0)
	press(a, terminal.KeyRune, 'z')
	press(a, terminal.KeyCtrlQ, 0)
	shows(t, a, "^Q over a take and a new pattern", saidRow, "^Q again quits without 1 note of a take, unsaved patterns · enter writes the take")
}

// TestAScriptThatSeedsOrRunsALoadAsksFirst: Enter on a script that seeds the built-ins, or
// runs another that loads, asks over unsaved work as one that loads does; one that loads,
// typed, says afterwards that ^Z brings the work back.
func TestAScriptThatSeedsOrRunsALoadAsksFirst(t *testing.T) {
	for name, text := range map[string]string{"seed.slab": "builtin pattern\n", "outer.slab": "bpm 100\nrun inner.slab\n"} {
		a := newApp(t, 100, 30)
		dir := inFolder(t, a)
		runs(t, a, "new pattern other", "save pattern "+filepath.Join(dir, "other.toml"), "del other", "new pattern mine")
		os.WriteFile(filepath.Join(dir, "inner.slab"), []byte("load pattern "+filepath.Join(dir, "other.toml")+"\n"), 0o644)
		os.WriteFile(filepath.Join(dir, name), []byte(text), 0o644)
		press(a, terminal.KeyCtrlO, 0)
		a.files.cur = slices.IndexFunc(a.files.rows, func(r fileRow) bool { return r.name == name })
		press(a, terminal.KeyEnter, 0)
		if !a.s.pats.has("mine") || a.busy != "" || !strings.Contains(rowOf(a, lineRow), "unsaved patterns may give way to what "+name+" loads") {
			t.Errorf("enter on %s: %q", name, rowOf(a, lineRow))
		}
		if scr := screenOf(a); strings.Contains(scr, "^S saves") {
			t.Errorf("^S is offered at the question:\n%s", scr)
		}
		press(a, terminal.KeyEscape, 0)
		a.exec("run " + filepath.Join(dir, "inner.slab"))
		settle(t, a)
		a.render()
		shows(t, a, "a script that loads, typed", saidRow, "^Z brings back what was not saved")
	}
}

// TestALoadOfOneDocumentSaysNothingOfTheOther: a load of patterns over unsaved sounds took
// nothing unsaved, and does not say so; one over both kinds that also clears a slot does.
func TestALoadOfOneDocumentSaysNothingOfTheOther(t *testing.T) {
	a := newApp(t, 120, 30)
	dir := inFolder(t, a)
	file := filepath.Join(dir, "one.toml")
	runs(t, a, "new pattern one", "apply one", "save pattern "+file, "new pattern two", "save pattern "+filepath.Join(dir, "two.toml"), "new sound zap")
	a.exec("load pattern " + file)
	if said, _, _ := a.log.newest(); a.s.pats.has("two") || strings.Contains(said, "brings back") {
		t.Errorf("over unsaved sounds: %q", said)
	}
	a.exec("save sound " + filepath.Join(dir, soundsFile))
	runs(t, a, "new pattern mine", "apply mine", "slot 0 mine")
	a.exec("load pattern " + file)
	a.render()
	shows(t, a, "over an unsaved pattern in the mix", saidRow, "mine out of the mix", "^Z brings back what was not saved")
}

// TestAFileChangedMeanwhileIsAskedAboutHoweverItCameBack: a document another program wrote
// is asked about before ^S goes over it, after a load over it was undone and after a script
// that touched neither.
func TestAFileChangedMeanwhileIsAskedAboutHoweverItCameBack(t *testing.T) {
	for _, undone := range []bool{true, false} {
		a := newApp(t, 100, 30)
		dir := inFolder(t, a)
		one, two, script := filepath.Join(dir, "one.toml"), filepath.Join(dir, "two.toml"), filepath.Join(dir, "t.slab")
		a.exec("new pattern mine")
		a.exec("save pattern " + two)
		a.exec("save pattern " + one)
		line(a, "set mine.desc edited")
		os.WriteFile(script, []byte("bpm 100\n"), 0o644)
		if undone {
			line(a, "load pattern "+two)
		}
		os.WriteFile(one, []byte(fileText(t, one)+"# another's\n"), 0o644)
		if undone {
			press(a, terminal.KeyCtrlZ, 0)
		} else {
			line(a, "run "+script)
			settle(t, a)
		}
		press(a, terminal.KeyCtrlS, 0)
		if !strings.Contains(rowOf(a, lineRow), "one.toml changed on disk since it was read") || !strings.HasSuffix(fileText(t, one), "# another's\n") {
			t.Errorf("undone %v: %q", undone, rowOf(a, lineRow))
		}
	}
}

// TestNoTypedLineWritesOverADocumentOrARecording: one entry, or the other document, typed
// onto a document's own file is refused, and so is an export onto what a rip was read from.
func TestNoTypedLineWritesOverADocumentOrARecording(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	at := func(n string) string { return filepath.Join(dir, n) }
	runs(t, a, "builtin pattern", "new sound zap", "save pattern "+at(musicFile), "save sound "+at(soundsFile), "write bass_rolling "+at("tune.mid"), "rip "+at("tune.mid")+" tune")
	was := map[string]string{}
	for _, f := range []string{musicFile, soundsFile, "tune.mid"} {
		was[f] = fileText(t, at(f))
	}
	for _, l := range []string{"write beat_basic " + at(musicFile), "write zap " + at(soundsFile), "save pattern " + at(soundsFile), "save sound " + at(musicFile), "notes tune " + at("tune.mid")} {
		if a.exec(l) == nil {
			t.Errorf("%s ran", l)
		}
		settle(t, a)
	}
	for f, text := range was {
		if fileText(t, at(f)) != text {
			t.Errorf("%s is written over", f)
		}
	}
	if err := a.exec("save pattern " + at(musicFile)); err != nil {
		t.Errorf("its own document's save: %v", err)
	}
}

// TestADeletionIsNotAskedOnAScreenTooSmall: a question asked before the terminal shrank is
// withdrawn by any key there, and the notice names no key that does nothing.
func TestADeletionIsNotAskedOnAScreenTooSmall(t *testing.T) {
	a := newApp(t, minW, minH)
	runs(t, a, "new pattern mine")
	press(a, terminal.KeyDelete, 0)
	a.handle(terminal.Event{Type: terminal.EventResize, Width: minW - 1, Height: minH})
	press(a, terminal.KeyDown, 0)
	if scr := screenOf(a); strings.Contains(scr, "del again") || a.delArmed != "" {
		t.Errorf("on a screen too small, armed %q:\n%s", a.delArmed, scr)
	}
}

// TestASaveWritesWhatHasAFileBeforeItAsks: ^S over unsaved patterns of no file and sounds
// of one writes the sounds first, so that esc at the patterns' line leaves them written.
func TestASaveWritesWhatHasAFileBeforeItAsks(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	a.exec("new sound zap")
	a.exec("save sound " + filepath.Join(dir, soundsFile))
	a.exec("set zap.duration 0.3")
	a.exec("new pattern mine")
	press(a, terminal.KeyCtrlS, 0)
	if a.mode != modePrompt {
		t.Fatalf("no line asks for the patterns' file: %q", rowOf(a, saidRow))
	}
	press(a, terminal.KeyEscape, 0)
	if a.s.soundsModified() || !a.s.patsModified() {
		t.Errorf("sounds unsaved %v, patterns unsaved %v", a.s.soundsModified(), a.s.patsModified())
	}
}

// TestAnEarlierSessionsScoreIsNotWrittenOver: the score a rip was read from on another day
// is refused to w and to a typed write, by the record that names it, with no song.
func TestAnEarlierSessionsScoreIsNotWrittenOver(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	score, doc := filepath.Join(dir, "tune.mid"), filepath.Join(dir, musicFile)
	a := rooted(t, 100, 30, root)
	runs(t, a, "builtin pattern", "write bass_rolling "+score, "rip "+score+" tune", "save pattern "+doc)
	was := fileText(t, score)
	b := rooted(t, 100, 30, root)
	runs(t, b, "load pattern "+doc)
	b.cursorTo("bass_rolling")
	press(b, terminal.KeyRune, 'w')
	answer(b, score)
	if b.mode != modePrompt || !strings.Contains(rowOf(b, saidRow), "tune.mid is what tune was ripped from") {
		t.Errorf("w: mode %d, said %q", b.mode, rowOf(b, saidRow))
	}
	if b.exec("write beat_basic "+score) == nil || fileText(t, score) != was {
		t.Errorf("a typed write: the score changed %v", fileText(t, score) != was)
	}
}

// TestAMeterWrittenOutIsNoEdit: a pattern whose document writes its 4/4 is not marked, at
// a start or after an undo, for the registry leaves it out.
func TestAMeterWrittenOutIsNoEdit(t *testing.T) {
	a := newApp(t, 100, 30)
	file := filepath.Join(t.TempDir(), "m.toml")
	writeFile(t, file, "[[pattern]]\nname = \"signed\"\nsteps = 16\nmeter = \"4/4\"\n[[pattern.track]]\ninstr = \"kick\"\n")
	runs(t, a, "load pattern "+file, "apply all", "new pattern other")
	a.s.closeEdit(true)
	press(a, terminal.KeyCtrlZ, 0)
	if a.s.pats.isDirty("signed") {
		t.Errorf("signed is marked:\n%s", screenOf(a))
	}
	runs(t, a, "set signed.meter 3/4", "set signed.steps 12")
	a.s.pats.dirty["signed"] = false
	if a.markUnapplied(false); !a.s.pats.isDirty("signed") {
		t.Error("signed in 3/4 is not marked")
	}
}

// TestALoadTakenBackLeavesTheSeedingSaved: ^Z over a file loaded onto the built-ins brings
// them back as they were seeded, with nothing to save.
func TestALoadTakenBackLeavesTheSeedingSaved(t *testing.T) {
	a := newApp(t, 100, 30)
	file := filepath.Join(t.TempDir(), "one.toml")
	b := newApp(t, 100, 30)
	runs(t, b, "new pattern one", "save pattern "+file)
	a.exec("builtin pattern")
	a.s.closeEdit(true)
	a.seed()
	a.exec("load pattern " + file)
	a.s.closeEdit(true)
	press(a, terminal.KeyCtrlZ, 0)
	if !a.s.pats.has("beat_basic") || a.s.patsModified() {
		t.Errorf("the built-ins there %v, said unsaved %v", a.s.pats.has("beat_basic"), a.s.patsModified())
	}
}

// TestAScriptsOwnSaveIsNoOtherProgramsChange: a script that saves the document and goes on
// leaves nothing for ^S to ask about.
func TestAScriptsOwnSaveIsNoOtherProgramsChange(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	doc, script := filepath.Join(dir, "one.toml"), filepath.Join(dir, "t.slab")
	a.exec("new pattern mine")
	a.exec("save pattern " + doc)
	writeFile(t, script, "set mine.desc one\nsave pattern "+doc+"\nset mine.desc two\nbpm 100\n")
	line(a, "run "+script)
	settle(t, a)
	press(a, terminal.KeyCtrlS, 0)
	if a.mode == modeAsk || a.s.patsModified() || !strings.Contains(fileText(t, doc), "two") {
		t.Errorf("^S after it: mode %d, the line %q", a.mode, rowOf(a, lineRow))
	}
}

// TestAnUndoMarksWhatSoundsOtherwiseAndNoOther: ^Z of an edit never applied leaves no star
// on its entry, whose registry holds what came back; one applied since is starred.
func TestAnUndoMarksWhatSoundsOtherwiseAndNoOther(t *testing.T) {
	for _, applied := range []bool{false, true} {
		a := newApp(t, 100, 30)
		runs(t, a, "new pattern one", "new sound zap", "apply all")
		a.s.closeEdit(true)
		runs(t, a, "set one.steps 32")
		if applied {
			runs(t, a, "apply one")
		}
		a.s.closeEdit(true)
		press(a, terminal.KeyCtrlZ, 0)
		if a.s.pats.isDirty("one") != applied || a.s.sounds.isDirty("zap") {
			t.Errorf("applied %v: one is marked %v, zap %v", applied, a.s.pats.isDirty("one"), a.s.sounds.isDirty("zap"))
		}
	}
}

// TestADocumentEmptiedIsUnsaved: every entry deleted from a document of no file is work to
// save, as its seeding held them.
func TestADocumentEmptiedIsUnsaved(t *testing.T) {
	a := newApp(t, 100, 30)
	a.exec("new sound zap")
	a.keptNow()
	a.s.sounds.modified = false
	a.exec("del zap")
	a.exec("redo") // whose error is no save
	if !a.s.soundsModified() {
		t.Error("the sounds, emptied, are said to be saved")
	}
}

// TestALoadMarksWhatSoundsOtherwiseAlone: a document loaded again as it sounds has no star,
// and in one loaded over it the entry that differs has.
func TestALoadMarksWhatSoundsOtherwiseAlone(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	one, two := filepath.Join(dir, "one.toml"), filepath.Join(dir, "two.toml")
	runs(t, a, "new pattern beat", "new pattern tune", "apply all", "save pattern "+one)
	a.exec("load pattern " + one)
	if a.s.pats.isDirty("beat") || a.s.pats.isDirty("tune") {
		t.Errorf("loaded as it sounds:\n%s", screenOf(a))
	}
	runs(t, a, "set tune.steps 32", "save pattern "+two)
	a.exec("load pattern " + two)
	if a.s.pats.isDirty("beat") || !a.s.pats.isDirty("tune") {
		t.Errorf("beat is marked %v, tune %v", a.s.pats.isDirty("beat"), a.s.pats.isDirty("tune"))
	}
}

// TestAVerbAloneEndsNothing: each verb typed with fewer words than it takes, plain or
// opened with a - or a !, is answered in words by a session that goes on.
func TestAVerbAloneEndsNothing(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "builtin pattern", "slot 0 beat_basic")
	for _, verb := range slices.Sorted(maps.Keys(commands)) {
		for n := range commands[verb].min {
			for _, open := range []string{"", "-", "!"} {
				l := open + verb + strings.Repeat(" x", n)
				line(a, l)
				settle(t, a)
				if a.busy != "" || a.quit || !a.s.pats.has("beat_basic") {
					t.Fatalf("after %s: busy %q, quit %v", l, a.busy, a.quit)
				}
			}
		}
	}
}

// TestARefusedAnswerKeepsItsLineOpen: a field's value and a file's path that are refused
// stay on the line, whose keys then edit no note.
func TestARefusedAnswerKeepsItsLineOpen(t *testing.T) {
	a := newApp(t, 100, 30)
	inFolder(t, a)
	runs(t, a, "new pattern mine")
	press(a, terminal.KeyRune, 'f')
	for range 40 {
		if m, full := a.curMeta(); m != nil && full == "mine.steps" {
			break
		}
		press(a, terminal.KeyDown, 0)
	}
	for _, bad := range []string{"abc", ""} {
		press(a, terminal.KeyEnter, 0)
		answer(a, bad)
		if a.mode != modeEdit || a.editField.Value() != bad {
			t.Errorf("%q: mode %d, the line %q, said %q", bad, a.mode, a.editField.Value(), rowOf(a, saidRow))
		}
		press(a, terminal.KeyEscape, 0)
	}
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyRune, 'w')
	answer(a, "/nowhere/mine.toml")
	if a.mode != modePrompt || a.editField.Value() != "/nowhere/mine.toml" || !strings.Contains(rowOf(a, saidRow), "error: ") {
		t.Errorf("w: mode %d, the line %q, said %q", a.mode, a.editField.Value(), rowOf(a, saidRow))
	}
}

// TestAPatternOnAnotherDocumentsVoiceIsStarred: a load of the same pattern under a voice of
// the same name and another sound stars both, for the one applied still plays.
func TestAPatternOnAnotherDocumentsVoiceIsStarred(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	at := func(n string) string { return filepath.Join(dir, n) }
	runs(t, a, "new voice reed", "set reed.wave saw", "new pattern tune", "set tune.track.0.instr reed", "save sound "+at("one.toml"), "save pattern "+at("tune.toml"),
		"set reed.wave square", "save sound "+at("two.toml"), "set reed.wave saw", "apply all")
	a.exec("load sound " + at("two.toml"))
	a.exec("load pattern " + at("tune.toml"))
	if !a.s.voices.isDirty("reed") || !a.s.pats.isDirty("tune") {
		t.Errorf("reed is marked %v, tune %v", a.s.voices.isDirty("reed"), a.s.pats.isDirty("tune"))
	}
	runs(t, a, "new pattern other")
	a.s.closeEdit(true)
	if press(a, terminal.KeyCtrlZ, 0); !a.s.pats.isDirty("tune") {
		t.Error("^Z of another edit takes tune's mark off")
	}
	if a.exec("apply reed"); a.s.pats.isDirty("tune") {
		t.Error("the voice applied, tune is marked still")
	}
	line(a, "load sound "+at("one.toml"))
	a.exec("apply all")
	if press(a, terminal.KeyCtrlZ, 0); !a.s.pats.isDirty("tune") {
		t.Error("^Z of the load brings back a voice that is not the one applied: tune is not marked")
	}
	script := at("more.slab")
	writeFile(t, script, "new pattern more\n")
	line(a, "run "+script)
	settle(t, a)
	a.s.closeEdit(true)
	if press(a, terminal.KeyCtrlZ, 0); a.s.pats.has("more") || !a.s.pats.isDirty("tune") {
		t.Error("^Z of a script takes tune's mark off")
	}
}

// TestALoadUndoneOverAFileWrittenSinceIsUnsaved: ^Z of a load whose document's file was
// written over meanwhile brings back work no file holds.
func TestALoadUndoneOverAFileWrittenSinceIsUnsaved(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	one, two := filepath.Join(dir, "one.toml"), filepath.Join(dir, "two.toml")
	runs(t, a, "new pattern cc", "save pattern "+two, "del cc", "new pattern aa", "new pattern bb", "save pattern "+one)
	a.exec("load pattern " + one)
	a.exec("load pattern " + two)
	a.exec("write cc " + one)
	press(a, terminal.KeyCtrlZ, 0)
	for a.s.pats.src != one {
		press(a, terminal.KeyCtrlZ, 0)
	}
	if !a.s.patsModified() {
		t.Errorf("%v in hand are said to be saved, and %s holds:\n%s", a.s.pats.order, one, fileText(t, one))
	}
}

// TestALoadSaysWhatItLostHoweverItRan: unsaved work a load takes the place of is said to
// come back with ^Z where an entry of the file did not load too, where a script loads,
// over the document in hand or before edits of its own, and where a .slab is loaded.
func TestALoadSaysWhatItLostHoweverItRan(t *testing.T) {
	for _, c := range []struct{ script, l string }{
		{"load sound $D/bad.toml", ""},
		{"load pattern $D/one.toml", "run $D/t.slab"},
		{"load pattern $D/two.toml\nset two.steps 32", "run $D/t.slab"},
		{"load pattern $D/two.toml\nset zap.duration 0.7", "load $D/t.slab"},
	} {
		a := newApp(t, 140, 30)
		dir := inFolder(t, a)
		c.script, c.l = strings.ReplaceAll(c.script, "$D", dir), strings.ReplaceAll(c.l, "$D", dir)
		at := func(n string) string { return filepath.Join(dir, n) }
		runs(t, a, "new pattern two", "save pattern "+at("two.toml"), "del two", "new pattern one", "save pattern "+at("one.toml"), "new sound zap", "save sound "+at("one_sound.toml"))
		writeFile(t, at("bad.toml"), fileText(t, at("one_sound.toml"))+"\n[[sound]]\nname = \"bad\"\n")
		writeFile(t, at("t.slab"), c.script+"\n")
		runs(t, a, "set one.steps 32", "set zap.duration 0.4")
		if c.l == "" {
			line(a, c.script)
		} else {
			line(a, c.l)
		}
		settle(t, a)
		a.render()
		if row := rowOf(a, saidRow); !strings.Contains(row, "^Z brings back what was not saved") {
			t.Errorf("%q by %q: %q", c.script, c.l, row)
		}
	}
}

// TestARenderOntoItsRecordingIsRefused: render, whose line has a file alone, writes over no
// recording a rip was read from.
func TestARenderOntoItsRecordingIsRefused(t *testing.T) {
	a := newApp(t, 100, 30)
	wav := filepath.Join(t.TempDir(), "take.wav")
	madeUp(t, a, "take", wav, playedRip(3, 1))
	was := fileText(t, wav)
	if err := a.exec("render " + wav); err == nil || a.busy != "" || fileText(t, wav) != was {
		t.Errorf("render onto it: %v, busy %q", err, a.busy)
	}
}

// TestNoExportGoesOverADocument: a song, a pattern's notes and a sound are written over
// neither document's own file.
func TestNoExportGoesOverADocument(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	music, sounds := filepath.Join(dir, musicFile), filepath.Join(dir, soundsFile)
	runs(t, a, "builtin pattern", "new sound zap", "save pattern "+music, "save sound "+sounds)
	was := fileText(t, music) + fileText(t, sounds)
	for _, l := range []string{"export zap " + music, "render " + sounds, "song tune " + music, "notes tune " + sounds} {
		if err := a.exec(l); err == nil || !strings.Contains(err.Error(), "is a document's own file") {
			t.Errorf("%s: %v", l, err)
		}
		settle(t, a)
	}
	if fileText(t, music)+fileText(t, sounds) != was {
		t.Error("a document is written over")
	}
}

// TestNoLineWritesIntoTheBank: vif's bank takes no save, whichever way its path is
// written, nor by a bare save of its own document opened from there.
func TestNoLineWritesIntoTheBank(t *testing.T) {
	a := newApp(t, 100, 30)
	bank := filepath.Join(inFolder(t, a), "bank")
	os.Mkdir(bank, 0o755)
	music := filepath.Join(bank, musicFile)
	runs(t, a, "builtin pattern", "save pattern "+music, "load pattern "+music, "set beat_basic.steps 32")
	was := fileText(t, music)
	a.s.files.bankDirs = []string{bank}
	cwd, _ := os.Getwd()
	near, err := filepath.Rel(cwd, music)
	if err != nil {
		t.Skip(err)
	}
	for _, l := range []string{"write beat_basic " + near, "save pattern " + near, "save pattern"} {
		if err := a.exec(l); err == nil || !strings.Contains(err.Error(), "is vif's bank, which no save lands in") {
			t.Errorf("%s: %v", l, err)
		}
	}
	if fileText(t, music) != was {
		t.Error("the bank is written over")
	}
}

// TestADocumentsFileGoneTakesNoEntry: one entry written where a document's file was would
// pass for the document, so it is refused though the file is gone.
func TestADocumentsFileGoneTakesNoEntry(t *testing.T) {
	a := newApp(t, 100, 30)
	music := filepath.Join(inFolder(t, a), musicFile)
	runs(t, a, "builtin pattern", "save pattern "+music)
	os.Remove(music)
	if err := a.exec("write beat_basic " + music); err == nil {
		t.Error("written")
	}
	if a.requestQuit(); a.quit {
		t.Error("^Q leaves with the document on no disk")
	}
}

// TestAMergeNamesWhatItTookThePlaceOf: entries of one's own that a merged file has the
// names of are named as it comes in, with the way back.
func TestAMergeNamesWhatItTookThePlaceOf(t *testing.T) {
	a := newApp(t, 140, 30)
	file := filepath.Join(inFolder(t, a), "friend.toml")
	writeFile(t, file, "[[pattern]]\nname = \"cc\"\nsteps = 16\n\n[[pattern]]\nname = \"beat\"\nsteps = 32\n")
	runs(t, a, "new pattern beat", "new pattern mine")
	line(a, "merge pattern "+file)
	shows(t, a, "the row", saidRow, "^Z brings back your beat · 2 pattern(s) loaded")
	line(a, "merge pattern "+file)
	if row := rowOf(a, saidRow); strings.Contains(row, "^Z") {
		t.Errorf("the same again: %q", row)
	}
}

// TestAFieldsNameIsWholeAtTheLeastSize: on the fields of an entry whose edit is not
// applied, the line over the keys drops what a does before it cuts the field's name.
func TestAFieldsNameIsWholeAtTheLeastSize(t *testing.T) {
	a := newApp(t, minW, minH)
	runs(t, a, "new pattern a_pattern", "apply all", "set a_pattern.steps 32")
	a.cursorTo("a_pattern")
	press(a, terminal.KeyRune, 'f')
	shows(t, a, "the line", lineRow, "enter edits a_pattern.desc")
	if row := rowOf(a, lineRow); strings.Contains(row, "…") {
		t.Errorf("cut: %q", row)
	}
}

// TestAPatternIsStarredForAVoiceOfAnotherDocumentAlone: two projects of one voice's name,
// one heard after the other: undo of both loads leaves the first's pattern marked, whose
// voice is not the one applied; a hand's edit to a voice marks no pattern, a load of
// patterns and its undo no more.
func TestAPatternIsStarredForAVoiceOfAnotherDocumentAlone(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	at := func(n string) string { return filepath.Join(dir, n) }
	runs(t, a, "new voice reed", "new pattern tune", "set tune.track.0.instr reed", "save pattern "+at("tune.toml"),
		"new pattern riff", "set riff.track.0.instr reed", "save pattern "+at("riff.toml"),
		"set reed.wave square", "save sound "+at("two.toml"), "set reed.wave saw", "save sound "+at("one.toml"))
	for _, l := range []string{"load sound one.toml", "load pattern tune.toml", "apply all", "load pattern riff.toml", "load sound two.toml", "apply all", "undo", "undo"} {
		f := strings.Fields(l)
		if f[0] == "load" {
			f[2] = at(f[2])
		}
		line(a, strings.Join(f, " "))
	}
	if a.s.pats.has("riff") || !a.s.voices.isDirty("reed") || !a.s.pats.isDirty("tune") {
		t.Errorf("riff there %v, reed marked %v, tune marked %v:\n%s", a.s.pats.has("riff"), a.s.voices.isDirty("reed"), a.s.pats.isDirty("tune"), logOf(a))
	}
	line(a, "revert reed")
	if line(a, "undo"); !a.s.pats.isDirty("tune") {
		t.Errorf("the other's voice back again: tune is not marked:\n%s", logOf(a))
	}
	line(a, "apply all")
	line(a, "set reed.level 0.3")
	for _, l := range []string{"load pattern " + at("riff.toml"), "undo"} {
		line(a, l)
		for _, n := range a.s.pats.order {
			if n != "riff" && a.s.pats.isDirty(n) {
				t.Errorf("%s: %s is marked for a hand's edit to its voice", l, n)
			}
		}
	}
}

// TestADocumentIsSavedWhereItsFileHoldsIt: a file written over under another spelling of its
// name, and that taken back: what is in hand is not saved, whatever a merge leaves as it was.
func TestADocumentIsSavedWhereItsFileHoldsIt(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	whole, copied := filepath.Join(dir, "music.toml"), filepath.Join(dir, "copy.toml")
	cwd, _ := os.Getwd()
	short, err := filepath.Rel(cwd, whole)
	if err != nil {
		t.Skip("no short name for it")
	}
	for _, l := range []string{"new pattern mine", "save pattern " + copied, "save pattern " + whole, "builtin pattern", "save pattern " + short, "undo", "merge pattern " + copied} {
		a.exec(l)
	}
	if !a.s.pats.has("mine") || !a.s.patsModified() || strings.Contains(fileText(t, whole), `"mine"`) {
		t.Errorf("mine there %v, unsaved %v:\n%s", a.s.pats.has("mine"), a.s.patsModified(), logOf(a))
	}
}
