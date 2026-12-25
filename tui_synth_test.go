package stapes

import (
	"errors"
	"fmt"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/terminal"
)

// runs executes lines outside the screen, a failure the test's
func runs(t *testing.T, a *tuiApp, lines ...string) {
	t.Helper()
	for _, l := range lines {
		if err := Execute(a.s, l); err != nil {
			t.Fatalf("%s: %v", l, err)
		}
	}
	a.dirty = true
	press(a, terminal.KeyNone, 0)
}

// shows fails for each text a row of the screen lacks, y as rowOf takes it
func shows(t *testing.T, a *tuiApp, what string, y int, want ...string) {
	t.Helper()
	a.dirty = true
	press(a, terminal.KeyNone, 0)
	for _, w := range want {
		if !strings.Contains(rowOf(a, y), w) {
			t.Errorf("%s: row %d lacks %q: %q", what, y, w, strings.TrimSpace(rowOf(a, y)))
		}
	}
}

// playingSong is a song that plays on and changes no slot, tempo or meter
func playingSong(name string) *songPlay {
	const bars = 1 << 20
	return &songPlay{name: name, bars: make([][audio.MusicSlots]audio.PatternID, bars), heads: make([]audio.BarHead, bars), next: bars, tempo: bars, begun: true, until: time.Now().Add(time.Hour)}
}

// answer types a line anew and enters it
func answer(a *tuiApp, text string) {
	retype(a, text)
	press(a, terminal.KeyEnter, 0)
}

// inGrid is a session with a pattern made of lines open as its grid
func inGrid(t *testing.T, w, h int, lines ...string) *tuiApp {
	t.Helper()
	a := newApp(t, w, h)
	runs(t, a, lines...)
	a.openEditor("p", focusGrid)
	a.render()
	return a
}

// TestEveryVoiceOfTheSessionPlaysAndRecords: a voice the document adds plays at the
// keyboard, is recorded and is walked to in the grid under its own name, and a take's
// line is in the log for a script to run.
func TestEveryVoiceOfTheSessionPlaysAndRecords(t *testing.T) {
	a := inGrid(t, 100, 30, "builtin voice", "new voice my_organ", "apply my_organ", "new pattern p", "set p.track.0.instr pluck")
	typeIn(a, "t")
	if d, _ := a.s.pats.get("p"); d.Track[0].Instr != "my_organ" {
		t.Errorf("t after pluck: %q", d.Track[0].Instr)
	}
	typeIn(a, "i")
	for a.keys.instr != audio.TonalInstruments()[len(audio.TonalInstruments())-1] {
		press(a, terminal.KeyDown, 0)
	}
	press(a, terminal.KeyEnter, 0)
	waitFor(t, a.s.eng.IsMusicPlaying, "the take's transport must run")
	typeIn(a, "z")
	press(a, terminal.KeyEnter, 0)
	if d, _ := a.s.pats.get("p"); len(d.Track) != 2 || d.Track[1].Instr != "my_organ" || strings.Contains(logOf(a), "unknown") || !strings.Contains(logOf(a), "> take p my_organ ") {
		t.Errorf("a take on a voice of one's own: %+v\n%s", d.Track, logOf(a))
	}
}

// TestNoTakeStartsOverAPatternThatDoesNotPlay: a pattern apply refuses is said to be,
// last, and records nothing.
func TestNoTakeStartsOverAPatternThatDoesNotPlay(t *testing.T) {
	a := inGrid(t, 100, 30, "new pattern p", "set p.role Rhythm")
	typeIn(a, "i")
	press(a, terminal.KeyEnter, 0)
	if a.keys.rec {
		t.Error("a take started")
	}
	shows(t, a, "enter over a pattern refused", saidRow, `error: pattern "p": unknown role "Rhythm"`)
}

// TestARenamedPatternStaysInHand: mv of the pattern in hand, while it plays and a take
// is recorded, leaves it open, in its slot and recording under its new name.
func TestARenamedPatternStaysInHand(t *testing.T) {
	a := inGrid(t, 100, 30, "new pattern p")
	typeIn(a, "i")
	press(a, terminal.KeyEnter, 0)
	waitFor(t, a.s.eng.IsMusicPlaying, "the take's transport must run")
	typeIn(a, "z")
	line(a, "mv p intro")
	if a.ed == nil || a.ed.name != "intro" || !a.keys.rec || a.slotOf("intro") != 0 {
		t.Fatalf("after mv: in hand %+v, recording %v\n%s", a.ed, a.keys.rec, logOf(a))
	}
	press(a, terminal.KeyEnter, 0)
	if d, _ := a.s.pats.get("intro"); len(d.Track) != 2 {
		t.Errorf("the take did not go into it: %d tracks\n%s", len(d.Track), logOf(a))
	}
}

// TestTheKeyboardIsWholeOnEveryScreen: every keycap, the Cs' names and the take stand
// on rows of their own from the smallest screen to a wide and flat one, whatever the
// pattern's length.
func TestTheKeyboardIsWholeOnEveryScreen(t *testing.T) {
	for _, size := range [][2]int{{60, 16}, {72, 16}, {100, 16}, {130, 17}, {200, 50}} {
		for _, steps := range []int{16, 64} {
			a := inGrid(t, size[0], size[1], "new pattern p", fmt.Sprintf("set p.steps %d", steps))
			typeIn(a, "i")
			scr := screenOf(a)
			caps, names, take := "", "", 0
			for _, row := range strings.Split(scr, "\n") {
				switch {
				case strings.Contains(row, "take │"):
					take++
				case strings.Contains(row, " C3 ") && strings.Contains(row, " C5 "):
					names = row
				case strings.Contains(strings.ReplaceAll(row, " ", ""), "│z│x│"):
					caps = row
				}
			}
			for _, c := range "zxcvbnmqwertyuiop" {
				if !strings.ContainsRune(caps, c) {
					t.Errorf("%v, %d steps: no keycap %c in %q", size, steps, c, caps)
				}
			}
			if !strings.Contains(names, "C4") || take != 1 {
				t.Errorf("%v, %d steps: the names %q, %d take rows\n%s", size, steps, names, take, scr)
			}
		}
	}
}

// TestTheFieldsMoveFoldAndSayWhatTheyHold: PgDn moves in them, del on what is no
// list's entry says so, H folds what a fold hides, an edit not applied and a value left
// unset are said to be, and a value entered as it stood is no edit.
func TestTheFieldsMoveFoldAndSayWhatTheyHold(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "builtin voice", "new pattern p", "set p.desc one", "apply p", "undo", "redo", "apply p")
	press(a, terminal.KeyRune, 'f')
	press(a, terminal.KeyPageDown, 0)
	if a.tree.Cursor < 3 {
		t.Errorf("PgDn: the cursor on %d", a.tree.Cursor)
	}
	press(a, terminal.KeyHome, 0)
	press(a, terminal.KeyDelete, 0)
	shows(t, a, "del on a value", saidRow, ":unset p.desc clears it · del deletes an entry of a list")
	for range 40 {
		if m, full := a.curMeta(); m != nil && full == "p.name" {
			break
		}
		press(a, terminal.KeyDown, 0)
	}
	press(a, terminal.KeyDelete, 0)
	shows(t, a, "del on the name", saidRow, ":mv p <name> renames it")
	press(a, terminal.KeyHome, 0)
	press(a, terminal.KeyEnter, 0)
	press(a, terminal.KeyEnter, 0)
	if a.s.pats.isDirty("p") {
		t.Error("a value entered as it stood marked the pattern edited")
	}
	press(a, terminal.KeyRune, 'L')
	for m, _ := a.curMeta(); m == nil || m.segs[0] != "track"; m, _ = a.curMeta() {
		press(a, terminal.KeyDown, 0)
	}
	press(a, terminal.KeyLeft, 0)
	press(a, terminal.KeyRune, 'H')
	for key, open := range a.exp.State {
		if open {
			t.Errorf("H left %s unfolded", key)
		}
	}
	retypeField(a, "p.desc", "two")
	if scr := screenOf(a); !strings.Contains(scr, "fields · pattern p · edited, not applied") || !strings.Contains(scr, `motif = "" (unset)`) {
		t.Errorf("the fields say of neither the edit nor what is unset:\n%s", scr)
	}
}

// retypeField puts the cursor on a leaf of the fields and types it anew
func retypeField(a *tuiApp, path, val string) {
	press(a, terminal.KeyHome, 0)
	for range 200 {
		if _, full := a.curMeta(); full == path {
			break
		}
		press(a, terminal.KeyDown, 0)
	}
	press(a, terminal.KeyEnter, 0)
	answer(a, val)
}

// TestTheKeysStayWithTheEntryTheyWereOn: a line typed over an entry's fields that moves
// the list keeps them on that entry, one that takes it away gives the list back, and a
// rip that ends brings up its own patterns' list.
func TestTheKeysStayWithTheEntryTheyWereOn(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern one", "new pattern two", "new pattern p")
	a.cursorTo("p")
	press(a, terminal.KeyRune, 'f')
	line(a, "del one")
	if a.selName() != "p" || a.focus != focusFields {
		t.Errorf("a line over the fields left them on %q", a.selName())
	}
	line(a, "del p")
	if a.focus != focusMain {
		t.Errorf("the fields of an entry gone are %q's now", a.selName())
	}
	press(a, terminal.KeyRune, 'f')
	mid := t.TempDir() + "/tune.mid"
	scoreFile(t, mid)
	line(a, "rip "+mid+" tune")
	settle(t, a)
	press(a, terminal.KeyTab, 0)
	if a.focus != focusMain || !strings.HasPrefix(a.selName(), "tune_") {
		t.Errorf("tab after a rip: focus %d on %q", a.focus, a.selName())
	}
}

// TestANoteStaysWhereAPatternHoldsIt: the pitch keys and the roll's cursor stop where
// a step's octaves or MIDI's notes do, in words, so that the pattern always applies.
func TestANoteStaysWhereAPatternHoldsIt(t *testing.T) {
	for _, follow := range []string{"false", "true"} {
		a := inGrid(t, 100, 30, "new pattern p", "set p.track.0.instr piano", "set p.track.0.follow_chord "+follow)
		for _, r := range "{}" {
			typeIn(a, strings.Repeat(string(r), 14))
			shows(t, a, "past the end", saidRow, "stays: a note goes from ")
			runs(t, a, "apply p")
		}
		typeIn(a, "r")
		for range 200 {
			press(a, terminal.KeyDown, 0)
		}
		press(a, terminal.KeyRight, 0)
		press(a, terminal.KeyEnter, 0)
		runs(t, a, "apply p")
	}
}

// TestAKeyThatChangesNothingEditsNothing: a velocity, a length or a number of steps
// that stands already, and a note's key on a step with none, mark no edit and say why.
func TestAKeyThatChangesNothingEditsNothing(t *testing.T) {
	a := inGrid(t, 100, 30, "new pattern p", "set p.track.0.instr piano", "set p.track.0.event.0.vel 1", "apply p")
	for _, c := range []struct{ keys, says string }{{"=", "vel is 1 already"}, {"0", "vel is 1 already"}, {"[", "dur is 1 already"},
		{"l,", "no note starts at step 2 of track 0: enter places one"}, {"c", "no note starts at step 2 of track 0"}} {
		typeIn(a, c.keys)
		shows(t, a, c.keys, saidRow, c.says)
	}
	typeIn(a, "s")
	press(a, terminal.KeyEnter, 0)
	if a.s.pats.isDirty("p") {
		t.Errorf("a key that changed nothing marked an edit:\n%s", logOf(a))
	}
}

// TestANoteHeldUnderTheCursorIsNoEmptyStep: on a step a note of an earlier one sounds
// through, the line under the grid names it and del removes it; in the roll del a pitch
// off a note asks for no track.
func TestANoteHeldUnderTheCursorIsNoEmptyStep(t *testing.T) {
	a := inGrid(t, 100, 30, "new pattern p", "set p.track.0.instr piano", "set p.track.0.event.0.dur 4", "set p.track.0.event.0.oct 2")
	typeIn(a, "ll")
	if scr := screenOf(a); !strings.Contains(scr, "E4 held from step 1 · del removes it") {
		t.Errorf("on a held note:\n%s", scr)
	}
	typeIn(a, "hhrk")
	press(a, terminal.KeyDelete, 0)
	if a.delArmed != "" || !strings.Contains(rowOf(a, saidRow), "no note here: E4 is on this step") {
		t.Errorf("del a pitch off the note asks for %q: %s", a.delArmed, rowOf(a, saidRow))
	}
	typeIn(a, "rll")
	press(a, terminal.KeyDelete, 0)
	if d, _ := a.s.pats.get("p"); len(d.Track[0].Event) != 0 {
		t.Errorf("del on a held note left it:\n%s", logOf(a))
	}
}

// TestTheGridsLineAndKeysAreOfWhatTheCursorIsOn: a chord is removed as one and said to
// be, the keys' row names what Enter does and leaves out what a drum has not, a note's
// keys on a track's name edit no step, and a pattern with no track says so.
func TestTheGridsLineAndKeysAreOfWhatTheCursorIsOn(t *testing.T) {
	a := inGrid(t, 120, 30, "new pattern p", "add p.track.0.event", "set p.track.0.instr piano", "set p.track.0.event.1.deg 2")
	shows(t, a, "a chord", lineRow, "enter removes the chord, its 2 notes")
	shows(t, a, "a chord", -2, "enter remove")
	press(a, terminal.KeyLeft, 0)
	typeIn(a, "3")
	shows(t, a, "a note's key on the name", saidRow, "the cursor is on track 0's name")
	if d, _ := a.s.pats.get("p"); d.Track[0].Event[0].Vel == 0.3 {
		t.Error("a note's key on a track's name edited step 1")
	}
	runs(t, a, "set p.track.0.instr kick")
	press(a, terminal.KeyRight, 0)
	if bar := rowOf(a, -2) + rowOf(a, -1); strings.Contains(bar, ", . pitch") || strings.Contains(bar, "r roll") {
		t.Errorf("a drum's keys: %s", bar)
	}
	typeIn(a, "f")
	shows(t, a, "f on a drum", saidRow, "a drum has no pitch for the chord to move — T moves the track to a voice")
	runs(t, a, "del p.track.0")
	for _, r := range "tTmfyJc[,r" {
		typeIn(a, string(r))
		shows(t, a, string(r)+" with no track", saidRow, "p has no track yet: enter adds the first")
	}
}

// TestATrackOfAVoiceTheSessionLacksIsOfNotes: a track whose voice is in no document
// draws and edits its notes, says the voice is lacking, and t gives it one that is not.
func TestATrackOfAVoiceTheSessionLacksIsOfNotes(t *testing.T) {
	a := inGrid(t, 120, 30, "new pattern p", "set p.track.0.instr gone_voice", "set p.track.0.event.0.oct 2")
	if scr := screenOf(a); !strings.Contains(scr, "silent: this session lacks its voice") || !strings.Contains(scr, "enter removes E4") {
		t.Errorf("a track of a voice the session lacks:\n%s", scr)
	}
	runs(t, a, "new voice reed", "set p.track.0.instr reed")
	a.render()
	if scr := screenOf(a); strings.Contains(scr, "silent: this session lacks its voice") {
		t.Errorf("a voice not applied yet, which space applies:\n%s", scr)
	}
	typeIn(a, "t")
	if d, _ := a.s.pats.get("p"); !tonal(d.Track[0].Instr) {
		t.Errorf("t gave it %q", d.Track[0].Instr)
	}
}

func tonal(instr string) bool {
	i, ok := audio.InstrumentByName(instr)
	return ok && !i.IsDrum()
}

// TestAnAccidentalIsDrawnSaidAndGoneOnFrom: the roll marks a note off the key's pitch,
// the lines name it on a track that follows the chord too, and the next note goes on
// from it.
func TestAnAccidentalIsDrawnSaidAndGoneOnFrom(t *testing.T) {
	a := inGrid(t, 120, 30, "key 48 major", "new pattern p", "set p.track.0.instr piano", "set p.track.0.event.0.oct 1", "set p.track.0.event.0.acc 1")
	press(a, terminal.KeyRight, 0)
	shows(t, a, "after a C#4", lineRow, "enter places C#4")
	press(a, terminal.KeyEnter, 0)
	if d, _ := a.s.pats.get("p"); d.Track[0].Event[1].Acc != 1 {
		t.Errorf("the next note: %+v", d.Track[0].Event)
	}
	typeIn(a, "r")
	if scr := screenOf(a); !strings.Contains(scr, "›  C4") && !strings.Contains(scr, "› C4") || strings.Count(scr, "#█") < 2 {
		t.Errorf("the roll marks no sharp:\n%s", scr)
	}
	typeIn(a, "rf")
	shows(t, a, "following the chord", lineRow, "degree 0#, octave 1")
}

// TestTheGridShowsAsMuchAsTheScreenTakes: tracks' names stand whole where the steps
// lose nothing by it, a rip's voices without its name; tracks out of the window are
// counted, a bar wider than it is windowed by beats, and its last window starts on one.
func TestTheGridShowsAsMuchAsTheScreenTakes(t *testing.T) {
	var many []string
	for range 11 {
		many = append(many, "mix p.track.0 p")
	}
	a := inGrid(t, 200, 50, append([]string{"new pattern p", "set p.track.0.instr hihat"}, many...)...)
	if scr := screenOf(a); !strings.Contains(scr, " 11 hihat ") {
		t.Errorf("200 wide, a name is cut:\n%s", scr)
	}
	b := inGrid(t, 60, 16, append([]string{"new pattern p"}, many...)...)
	if scr := screenOf(b); !strings.Contains(scr, "↑0 ↓4") {
		t.Errorf("60x16, twelve tracks:\n%s", scr)
	}
	press(b, terminal.KeyEnd, 0)
	for range 11 {
		press(b, terminal.KeyDown, 0)
	}
	if scr := screenOf(b); !strings.Contains(scr, "↑4 ↓0") {
		t.Errorf("60x16, on the last of twelve:\n%s", scr)
	}
	for _, m := range []audio.Meter{{}, {Num: 10, Den: 4}, {Num: 6, Den: 8}} {
		_, beat := m.Felt()
		for _, steps := range []int{61, 64} {
			for at := range steps {
				g := fitGrid(steps, 50, at, 0, m)
				if x := g.x(at); x < 0 || x >= 50 || g.first%beat != 0 {
					t.Fatalf("%v, %d steps: step %d at column %d of the window from %d", m, steps, at, x, g.first)
				}
			}
		}
	}
}

// TestThePlayheadIsWhereTheMixIs: under a length typed and not applied the grid's
// playhead stands on the step the mix sounds, of the length it plays.
func TestThePlayheadIsWhereTheMixIs(t *testing.T) {
	a := inGrid(t, 100, 30, "bpm 200", "new pattern p", "slot 0 p", "music start", "set p.steps 32")
	waitFor(t, func() bool {
		a.render()
		return a.sig.step >= 18 && a.sig.running && a.s.eng.SlotPattern(0) != audio.PatternSilence
	}, "the transport must reach its second bar")
	ruler := rowOf(a, 2)
	if at := slices.Index([]rune(ruler), '▾'); at < 0 || at > slices.Index([]rune(ruler), '2') {
		t.Errorf("at step %d of the transport the ruler reads %q", a.sig.step, ruler)
	}
}

// TestUndoGoesBackToWhereItWorked: the cursor is on the note undo gave back in the
// roll, and on the track a move put elsewhere.
func TestUndoGoesBackToWhereItWorked(t *testing.T) {
	a := inGrid(t, 100, 30, "new pattern p", "set p.track.0.instr piano", "set p.track.0.event.0.oct 2", "mix p.track.0 p", "set p.track.1.instr bass")
	typeIn(a, "r..")
	press(a, terminal.KeyCtrlZ, 0)
	if d, _ := a.s.pats.get("p"); a.ed.pitch != a.pitchOf(d.Track[0].Event[0]) {
		t.Errorf("^Z left the roll's cursor off the note:\n%s", screenOf(a))
	}
	typeIn(a, "rJ")
	press(a, terminal.KeyCtrlZ, 0)
	if d, _ := a.s.pats.get("p"); a.ed.trk != 0 || d.Track[0].Instr != "piano" {
		t.Errorf("^Z over J: the cursor on track %d", a.ed.trk)
	}
}

// TestWhatIsMadeIsNamedAsALineCanSay: a new entry, a copy or a paste under a name with
// a blank or a #, or one a command reads otherwise, or that is taken, is refused in
// words on its line, which stays open, and changes nothing.
func TestWhatIsMadeIsNamedAsALineCanSay(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern one", "new pattern two")
	a.cursorTo("one")
	for _, open := range []struct {
		k terminal.Key
		r rune
	}{{terminal.KeyRune, 'n'}, {terminal.KeyCtrlD, 0}} {
		for name, says := range map[string]string{"my beat": "reserved by the command grammar", "a#b": "reserved by the command grammar", "all": "names no entry", "-": "names no entry",
			"two": "already exists", `"quo`: `reads the " in it`} {
			press(a, open.k, open.r)
			answer(a, name)
			if a.mode != modePrompt || a.editField.Value() != name || !strings.Contains(rowOf(a, saidRow), says) || len(a.s.pats.order) != 2 || a.s.eng.IsMusicPlaying() {
				t.Errorf("%q: mode %d on %q, %d patterns: %s", name, a.mode, a.editField.Value(), len(a.s.pats.order), rowOf(a, saidRow))
			}
			press(a, terminal.KeyEscape, 0)
		}
	}
}

// TestAMixOfPatternsPlays: + of a longer pattern into a shorter one fits the two to a
// length each loops in, as a paste does, and one that would hold too many tracks is
// refused before it changes.
func TestAMixOfPatternsPlays(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern long", "set long.steps 64", "set long.track.0.event.0.pos 40", "new pattern short")
	a.cursorTo("long")
	press(a, terminal.KeyRune, '+')
	answer(a, "short")
	runs(t, a, "apply short")
	if d, _ := a.s.pats.get("short"); len(d.Track) != 2 || d.Steps != 64 {
		t.Errorf("mixed: %d tracks of %d steps", len(d.Track), d.Steps)
	}
}

// TestTheListSaysAndOffersWhatItsRowTakes: a song's row, an empty list and an entry no
// line can name show the keys that work on them and say so, a row that sounds that
// space stops it, one in a full slot what it goes in place of, and one edited that
// space applies it.
func TestTheListSaysAndOffersWhatItsRowTakes(t *testing.T) {
	a := newApp(t, 100, 30)
	bars := func() string { return rowOf(a, -2) + rowOf(a, -1) }
	shows(t, a, "an empty list", lineRow, "nothing here yet · n makes one")
	if b := bars(); strings.Contains(b, "enter mix") || strings.Contains(b, "del del") {
		t.Errorf("an empty list offers %s", b)
	}
	runs(t, a, "new pattern one", "set one.role rhythm", "apply one", "new pattern two", "set two.role rhythm", "apply two", "slot 0 one")
	a.cursorTo("two")
	shows(t, a, "a full slot", lineRow, "enter puts two in slot 0, in place of one")
	runs(t, a, "set two.desc later")
	shows(t, a, "an edit", lineRow, "space applies its edit and hears it")
	press(a, terminal.KeyRune, ' ')
	shows(t, a, "a pattern alone", lineRow, "space stops it")
	press(a, terminal.KeyRune, ' ')
	a.s.songs.put(&audio.SongDef{Name: "tune", BPM: 100, Root: 40, Scale: "major", Bars: [][]string{{"one", "", "", ""}}}, true)
	a.listCursor[kindPattern] = 1
	shows(t, a, "a song", lineRow, "enter shows its patterns", "space plays it, and takes the slots, tempo and key")
	if b := bars(); !strings.Contains(b, "enter patterns") || strings.Contains(b, "0-3") || strings.Contains(b, "e write") {
		t.Errorf("a song's row offers %s", b)
	}
	press(a, terminal.KeyRune, ' ')
	settle(t, a)
	shows(t, a, "a song playing", lineRow, "space stops it")
	a.exec("hear stop")
	a.s.pats.put(&audio.PatternDef{Name: "my beat", Steps: 16}, true)
	a.s.voices.put(&audio.VoiceDef{Name: "three"}, true)
	a.s.pats.put(&audio.PatternDef{Name: "three", Steps: 16}, true)
	for _, n := range []string{"my beat", "three"} {
		a.cursorTo(n)
		shows(t, a, n, lineRow, "takes no key")
		press(a, terminal.KeyDelete, 0)
		press(a, terminal.KeyDelete, 0)
	}
	if !a.s.voices.has("three") || !a.s.pats.has("three") {
		t.Error("del on a pattern's row took the voice of its name")
	}
}

// TestDeleteSaysWhoPlaysIt: del of what a song or a pattern plays names it, and del of
// a song that shares its name with a pattern takes neither.
func TestDeleteSaysWhoPlaysIt(t *testing.T) {
	a := newApp(t, 120, 30)
	runs(t, a, "builtin voice", "new pattern one", "set one.track.0.instr piano", "apply one", "new pattern tune")
	a.s.songs.put(&audio.SongDef{Name: "tune", BPM: 100, Root: 40, Scale: "major", Bars: [][]string{{"one", "", "", ""}}}, true)
	a.cursorTo("one")
	press(a, terminal.KeyDelete, 0)
	shows(t, a, "del on a song's pattern", saidRow, "del again deletes one, which tune plays · it lacks it from the next start")
	a.listCursor[kindPattern] = 1
	press(a, terminal.KeyDelete, 0)
	press(a, terminal.KeyDelete, 0)
	if !a.s.pats.has("tune") || !a.s.songs.has("tune") {
		t.Errorf("del on the song's row: the pattern %v, the song %v", a.s.pats.has("tune"), a.s.songs.has("tune"))
	}
	a.kind = kindVoice
	a.cursorTo("piano")
	press(a, terminal.KeyDelete, 0)
	shows(t, a, "del on a pattern's voice", saidRow, "piano, which one plays")
}

// TestAKeyPressedBackLeavesItAsItWas: s twice gives a slot muted by hand back muted,
// and r on an entry with no edit is no edit: what was undone can still be made again.
func TestAKeyPressedBackLeavesItAsItWas(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern one", "slot 0 one", "new pattern two", "slot 3 two", "mute slot 3 on")
	a.cursorTo("one")
	muted := func() (m [audio.MusicSlots]bool) {
		time.Sleep(60 * time.Millisecond) // the engine takes a mute a buffer later
		for i := range m {
			m[i] = a.s.eng.IsSlotMuted(i)
		}
		return m
	}
	was := muted()
	typeIn(a, "s")
	alone := muted()
	typeIn(a, "s")
	if now := muted(); now != was || alone == was {
		t.Errorf("s, s: %v, %v, %v", was, alone, now)
	}
	a.exec("set two.desc later")
	a.s.hist.press++
	press(a, terminal.KeyCtrlZ, 0)
	typeIn(a, "r")
	press(a, terminal.KeyCtrlY, 0)
	if d, _ := a.s.pats.get("two"); d.Desc != "later" {
		t.Errorf("r on a clean entry took redo away:\n%s", logOf(a))
	}
}

// TestFindReachesEveryNameOfTheList: / goes on to a name under a song folded away as to
// any other, and opens the song.
func TestFindReachesEveryNameOfTheList(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern melody_x", "apply melody_x", "new pattern tune_melody_a", "apply tune_melody_a")
	a.s.songs.put(&audio.SongDef{Name: "tune", BPM: 100, Root: 40, Scale: "major", Bars: [][]string{{"tune_melody_a", "", "", ""}}}, true)
	for _, want := range []string{"tune_melody_a", "melody_x", "tune_melody_a"} {
		press(a, terminal.KeyRune, '/')
		answer(a, "melody")
		if a.selName() != want {
			t.Errorf("/ melody: on %q, want %q", a.selName(), want)
		}
	}
}

// TestAKeyThatCannotSoundStopsNothing: space on a song that cannot play leaves the mix
// playing, and at the tempo's end the line names the tempo there is.
func TestAKeyThatCannotSoundStopsNothing(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern one", "slot 0 one", "music start")
	waitFor(t, a.s.eng.IsMusicPlaying, "the mix must play")
	a.s.songs.put(&audio.SongDef{Name: "gone", BPM: 100, Root: 40, Scale: "major", Bars: [][]string{{"nothere", "", "", ""}}}, true)
	a.listCursor[kindPattern] = 1
	press(a, terminal.KeyRune, ' ')
	settle(t, a)
	time.Sleep(60 * time.Millisecond)
	if !a.s.eng.IsMusicPlaying() || !strings.Contains(logOf(a), "error: ") {
		t.Errorf("space on a song that cannot play: playing %v\n%s", a.s.eng.IsMusicPlaying(), logOf(a))
	}
	runs(t, a, fmt.Sprintf("bpm %d", audio.MaxBPM))
	press(a, terminal.KeyRune, '>')
	shows(t, a, "> at the end", saidRow, fmt.Sprintf("%d bpm is as far as the transport goes", audio.MaxBPM))
}

// TestASongPlaysOnUnderALongVerb: a song playing as a long verb starts changes its
// patterns on their bars while the verb has the session, and the session knows where it
// stands once that ends.
func TestASongPlaysOnUnderALongVerb(t *testing.T) {
	release := holdVerb(t)
	a := newApp(t, 100, 30)
	runs(t, a, "bpm 200", "new pattern one", "apply one", "new pattern two", "apply two")
	a.s.songs.put(&audio.SongDef{Name: "tune", BPM: 200, Root: 40, Scale: "major", Bars: [][]string{{"one", "", "", ""}, {"two", "", "", ""}, {"two", "", "", ""}, {"two", "", "", ""}}}, true)
	a.exec("song tune play")
	settle(t, a)
	a.exec("hold")
	two := audio.PatternIDByName("two")
	waitFor(t, func() bool { press(a, terminal.KeyNone, 0); return a.s.eng.SlotPattern(0) == two }, "the song's second bar must play under the verb")
	release <- struct{}{}
	settle(t, a)
	if a.s.slots[0] != two {
		t.Errorf("the session holds slot 0 on %q", patName(a.s.slots[0]))
	}
}

// TestTheKeyboardStandsUnderTheGrid: the keyboard under the grid where both fit, whole
// at any height, with no cursor in the grid while the letters are notes, and alone
// where the ruler and two tracks have no room over it.
func TestTheKeyboardStandsUnderTheGrid(t *testing.T) {
	a := inGrid(t, minW, minH, "new pattern p", "set p.steps 32", "add p.track", "set p.track.1.instr snare", "add p.track", "set p.track.2.instr bass")
	press(a, terminal.KeyRune, 'i')
	for h := minH; h <= 50; h++ {
		for _, w := range []int{minW, 80, 200} {
			a.w, a.h = w, h
			a.render()
			scr := screenOf(a)
			lines := strings.Split(scr, "\n")
			at := func(text string) int {
				return slices.IndexFunc(lines, func(l string) bool { return strings.Contains(l, text) })
			}
			first, second, voices, take := at("0 kick"), at("1 snare"), at("›piano"), at("take │")
			caps := slices.IndexFunc(lines, regexp.MustCompile(`│ *z *│ *x *│`).MatchString)
			if voices < 0 || caps < voices+5 || take < caps+2 || take >= h-footH {
				t.Fatalf("%dx%d: the keyboard is cut: its voices on row %d, keys on %d, take on %d:\n%s", w, h, voices, caps, take, scr)
			}
			if over := h > minH; first >= 0 != over || over && (second <= first || second >= voices) {
				t.Fatalf("%dx%d: the grid's tracks on rows %d and %d, the keyboard from %d:\n%s", w, h, first, second, voices, scr)
			}
			if n := strings.Count(scr, "›"); n != 1 {
				t.Fatalf("%dx%d: %d marks for the one mode:\n%s", w, h, n, scr)
			}
		}
	}
}

// TestATakeGivesTheSlotBack: a take recorded into a pattern the mix does not play has
// its slot lent for as long as it is recorded, and what the slot held comes back, the
// mix stopped where the take started it: no key of a pattern puts it in the mix.
func TestATakeGivesTheSlotBack(t *testing.T) {
	for _, playing := range []bool{true, false} {
		a := inGrid(t, 100, 30, "new pattern was", "set was.role rhythm", "add was.track", "set was.track.1.instr hihat", "apply was", "slot 0 was", "mute track 0 1 on",
			"new pattern p", "set p.role rhythm", "apply p")
		e := a.s.eng
		if playing {
			runs(t, a, "music start")
		}
		waitFor(t, func() bool { return e.IsMusicPlaying() == playing }, "the mix")
		press(a, terminal.KeyRune, 'i')
		shows(t, a, "at the keyboard", lineRow, "enter records a take into p · it plays in slot 0 meanwhile, in place of was")
		press(a, terminal.KeyEnter, 0)
		if a.slotOf("p") != 0 || !a.keys.rec {
			t.Fatalf("a take over p, slot %d:\n%s", a.slotOf("p"), logOf(a))
		}
		waitFor(t, e.IsMusicPlaying, "a take is recorded against the mix")
		press(a, terminal.KeyRune, 'z')
		press(a, terminal.KeyEscape, 0)
		if d, _ := a.s.pats.get("p"); len(d.Track) != 2 || a.keys.rec {
			t.Fatalf("esc wrote %d tracks:\n%s", len(d.Track), logOf(a))
		}
		if a.slotOf("was") != 0 || a.slotOf("p") >= 0 || a.focus != focusGrid || !strings.Contains(rowOf(a, saidRow), "p is out of the mix again") {
			t.Errorf("after the take slot 0 holds %s, the last word %q", patName(a.s.slots[0]), rowOf(a, saidRow))
		}
		if a.s.tracks[0].muted != 1<<1 {
			t.Errorf("slot 0 came back with %b of its tracks muted", a.s.tracks[0].muted)
		}
		waitFor(t, func() bool { return e.IsMusicPlaying() == playing }, fmt.Sprintf("the mix played %v before the take, and has to after it", playing))
		if press(a, terminal.KeyCtrlZ, 0); !strings.Contains(rowOf(a, saidRow), "undid take, apply: p back to 1 track") {
			t.Errorf("^Z said %q", rowOf(a, saidRow))
		}
	}
}

// TestALitKeyGoesOut: the tick that puts the last lit key out is drawn, with nothing
// else on the screen to draw.
func TestALitKeyGoesOut(t *testing.T) {
	k := newKeysState()
	k.lit[60] = 2
	for i, want := range []bool{true, true, false} {
		if got := k.decay(); got != want {
			t.Errorf("tick %d draws the keyboard: %v, %d keys lit after it", i+1, got, len(k.lit))
		}
	}
}

// TestARefusedValueLeavesTheEntryAsItWas: a value a field refuses, and a line that is
// refused, change nothing of the entry, whose sound still validates, plays and is saved.
func TestARefusedValueLeavesTheEntryAsItWas(t *testing.T) {
	a := newApp(t, 100, 40)
	runs(t, a, "new sound zap", "apply zap")
	was := a.s.docText(kindSound)
	a.kind = kindSound
	a.cursorTo("zap")
	press(a, terminal.KeyRune, 'f')
	press(a, terminal.KeyRune, 'L') // every field unfolded
	retypeField(a, "zap.layer.0.source.burst.count", "3x")
	a.exec("set zap.layer.0.source.vibrato.rate fast")
	a.exec("add zap.layer.0.source.burst.count")
	if got := a.s.docText(kindSound); got != was {
		t.Errorf("three lines refused changed the sound to:\n%s\nof:\n%s\n%s", got, was, logOf(a))
	}
	if n := strings.Count(logOf(a), "error: "); n != 3 || a.exec("apply zap") != nil {
		t.Errorf("%d lines refused, or the sound no longer applies:\n%s", n, logOf(a))
	}
}

// TestABuiltInTheSessionPlaysOtherwiseIsMarked: built-ins brought in under names the
// registry holds edited are marked as what does not sound yet.
func TestABuiltInTheSessionPlaysOtherwiseIsMarked(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "builtin voice", "set pluck.release 0.9", "apply pluck", "del pluck")
	a.exec("builtin voice")
	if !a.s.voices.isDirty("pluck") || a.s.voices.isDirty("lead") {
		t.Errorf("pluck marked %v, lead %v", a.s.voices.isDirty("pluck"), a.s.voices.isDirty("lead"))
	}
}

// TestARowACommandCannotNameTakesNoKey: Enter, f and m on a pattern a voice has the name
// of too, and on a sound of a name with a blank, open and mute nothing and say why, and
// the rows of keys offer none of them.
func TestARowACommandCannotNameTakesNoKey(t *testing.T) {
	a := newApp(t, 100, 30)
	file := filepath.Join(t.TempDir(), "odd.toml")
	writeFile(t, file, "[[pattern]]\nname = \"bass\"\nsteps = 16\n[[pattern.track]]\ninstr = \"kick\"\n[[pattern.track.event]]\npos = 0\nvel = 0.9\n")
	runs(t, a, "builtin voice", "load pattern "+file, "new sound zap")
	d, _ := a.s.sounds.get("zap")
	d = d.Clone()
	d.Name = "deep kick"
	a.s.sounds.put(d, true)
	for kind, name := range []string{kindPattern: "bass", kindSound: "deep kick"} {
		a.kind = kind
		a.cursorTo(name)
		for _, r := range "fms" {
			fmt.Fprintln(a.log, "before")
			press(a, terminal.KeyRune, r)
			if a.focus != focusMain || kind == kindPattern && !strings.Contains(rowOf(a, saidRow), "takes no key") {
				t.Errorf("%c on %s: the keys at %d, said %q", r, name, a.focus, rowOf(a, saidRow))
			}
			a.focus = focusMain
		}
		press(a, terminal.KeyEnter, 0)
		if bar := rowOf(a, -2) + rowOf(a, -1); a.focus != focusMain || !strings.Contains(rowOf(a, lineRow), "takes no key") || strings.Contains(bar, "enter") || strings.Contains(bar, "space") {
			t.Errorf("enter on %s: the keys at %d, offered %q", name, a.focus, bar)
		}
	}
}

// TestATakeUnderASongIsPlayedAgainstIt: a take over a pattern while a song plays puts it
// in no slot, which the song fills bar by bar, and leaves the slots to the song.
func TestATakeUnderASongIsPlayedAgainstIt(t *testing.T) {
	a := inGrid(t, 100, 30, "new pattern one", "apply one", "new pattern p", "slot 1 one", "music start")
	ticks(t, a, "one must sound", func() bool { return a.sig.running && a.s.eng.SlotPattern(1) == audio.PatternIDByName("one") })
	a.s.song = playingSong("tune")
	slots := a.s.slots
	press(a, terminal.KeyRune, 'i')
	shows(t, a, "the keyboard under a song", lineRow, "enter records a take into p, played against tune")
	press(a, terminal.KeyEnter, 0)
	press(a, terminal.KeyRune, 'z')
	if !a.keys.rec || len(a.keys.take) != 1 || a.s.slots != slots {
		t.Fatalf("recording %v, %d notes, slots %v of %v:\n%s", a.keys.rec, len(a.keys.take), a.s.slots, slots, logOf(a))
	}
	press(a, terminal.KeyEnter, 0)
	if d, _ := a.s.pats.get("p"); len(d.Track) != 2 || a.s.slots != slots || a.s.song == nil {
		t.Errorf("after the take %d tracks, slots %v of %v, the song %v", len(d.Track), a.s.slots, slots, a.s.song)
	}
}

// TestTracksOfARipsVoicesAreToldApart: in a pattern of another name the tracks of a
// rip's voices show the word that parts them, not the one they all end on.
func TestTracksOfARipsVoicesAreToldApart(t *testing.T) {
	a := newApp(t, 80, 24)
	lines := []string{"new pattern mine"}
	for i, line := range []string{"melody", "under", "bass"} {
		n := "evening_song_" + line + "_voice"
		lines = append(lines, "new voice "+n, "apply "+n, "add mine.track", fmt.Sprintf("set mine.track.%d.instr %s", i+1, n))
	}
	runs(t, a, lines...)
	a.openEditor("mine", focusGrid)
	a.render()
	scr := screenOf(a)
	for _, w := range []string{"lody", "nder", "bass"} {
		if !strings.Contains(scr, w+" ") {
			t.Errorf("no track ends on %q:\n%s", w, scr)
		}
	}
}

// TestALinePastedWithItsColonIsTheLine: a : at the head of the open command line is no
// key of its own, so a line pasted as the screen words it runs, and none of its letters
// is a key on the document.
func TestALinePastedWithItsColonIsTheLine(t *testing.T) {
	a := inGrid(t, 100, 30, "new pattern p", "apply p")
	was := a.s.docText(kindPattern)
	press(a, terminal.KeyRune, ':')
	for _, l := range []string{":mute none", ":bpm 96"} {
		typeIn(a, l)
		press(a, terminal.KeyEnter, 0)
	}
	if a.mode != modeCommand || a.s.bpm != 96 || a.s.docText(kindPattern) != was || !strings.Contains(logOf(a), "> mute none") {
		t.Errorf("mode %d at %d bpm:\n%s", a.mode, a.s.bpm, logOf(a))
	}
}

// TestAQuitTypedTwiceQuits: quit entered twice over unsaved work quits, the line put
// away between the two or not, and a key between them has it ask again.
func TestAQuitTypedTwiceQuits(t *testing.T) {
	for _, between := range []string{"", "esc", "esc j"} {
		a := newApp(t, 100, 30)
		a.exec("new pattern mine")
		for range 2 {
			press(a, terminal.KeyRune, ':')
			typeIn(a, "quit")
			press(a, terminal.KeyEnter, 0)
			if between != "" {
				press(a, terminal.KeyEscape, 0)
			}
			if between == "esc j" {
				press(a, terminal.KeyRune, 'j')
			}
		}
		if want := between != "esc j"; a.quit != want {
			t.Errorf("with %q between: quit %v, want %v", between, a.quit, want)
		}
	}
}

// TestAMovedMelodyNeverPlaysInTwoSlots: a pattern of four bars moved out of the melody's
// slot, which changes only as its pattern comes round, leaves it before it enters another.
func TestAMovedMelodyNeverPlaysInTwoSlots(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "bpm 240", "new pattern long", "set long.steps 64", "apply long", "new pattern beat", "apply beat", "slot 0 beat", "slot 1 long", "music start")
	id := audio.PatternIDByName("long")
	ticks(t, a, "long must sound", func() bool { return a.s.eng.SlotPattern(1) == id && a.s.eng.IsMusicPlaying() })
	a.cursorTo("long")
	press(a, terminal.KeyRune, '2')
	ticks(t, a, "long must come up in slot 2", func() bool {
		if a.s.eng.SlotPattern(1) == id && a.s.eng.SlotPattern(2) == id {
			t.Fatal("long plays in slots 1 and 2")
		}
		return a.s.eng.SlotPattern(2) == id
	})
}

// TestAPatternLoadedAwayLeavesTheMix: a document loaded by a line typed takes the slots
// of the one it replaces along, as one loaded from the files does, and says what it did.
func TestAPatternLoadedAwayLeavesTheMix(t *testing.T) {
	a := newApp(t, 100, 30)
	file := filepath.Join(t.TempDir(), "other.toml")
	runs(t, a, "new pattern guest", "save pattern "+file, "del guest", "new pattern mine", "apply mine", "slot 0 mine")
	a.exec("load pattern " + file)
	press(a, terminal.KeyNone, 0)
	if a.s.slots[0] != audio.PatternSilence || !strings.Contains(rowOf(a, saidRow), "mine out of the mix, in no document now · 1 pattern(s) loaded") {
		t.Errorf("slot 0 holds %s, said %q", patName(a.s.slots[0]), rowOf(a, saidRow))
	}
}

// TestTheKeyboardOffersATakeWhereOneFits: over a pattern of as many tracks as one holds,
// and with the music muted, the line says why Enter records none.
func TestTheKeyboardOffersATakeWhereOneFits(t *testing.T) {
	lines := []string{"new pattern p"}
	for i := 1; i < audio.MaxPatternTracks; i++ {
		lines = append(lines, "add p.track", fmt.Sprintf("set p.track.%d.instr kick", i))
	}
	a := inGrid(t, 100, 30, lines...)
	press(a, terminal.KeyRune, 'i')
	shows(t, a, "a full pattern", lineRow, fmt.Sprintf("p holds %d tracks, as many as a pattern can: no take fits", audio.MaxPatternTracks))
	b := inGrid(t, 100, 30, "new pattern p", "mute music")
	press(b, terminal.KeyRune, 'i')
	ticks(t, b, "the music must be muted", func() bool { return b.sig.musicMuted })
	shows(t, b, "muted", lineRow, "the music is muted, and the notes with it: :mute none")
}

// TestTheRollHasNoRowPastItsNotes: opened on the highest note a step takes and on the
// lowest, the roll's rows are of the notes there are, each named once.
func TestTheRollHasNoRowPastItsNotes(t *testing.T) {
	for _, end := range []struct{ octave, degree string }{{"}", "."}, {"{", ","}} {
		a := inGrid(t, 100, 30, "new pattern p", "set p.track.0.instr piano")
		for _, k := range strings.Repeat(end.octave, 20) + strings.Repeat(end.degree, 8) + "r" {
			press(a, terminal.KeyRune, k)
		}
		seen, lo, hi := map[string]bool{}, false, false
		for _, l := range strings.Split(screenOf(a), "\n")[3:] {
			m := regexp.MustCompile(`^.{1,3}([A-G]#?-?\d) {3,}`).FindStringSubmatch(l)
			if m == nil {
				continue
			}
			if seen[m[1]] {
				t.Errorf("two rows named %s:\n%s", m[1], screenOf(a))
			}
			seen[m[1]] = true
			lo, hi = lo || m[1] == a.pitchName(false), hi || m[1] == a.pitchName(true)
		}
		if len(seen) < 8 || end.octave == "}" && !hi || end.octave == "{" && !lo {
			t.Errorf("rows %v, the lowest %v, the highest %v:\n%s", seen, lo, hi, screenOf(a))
		}
	}
}

// pitchName names the highest, or the lowest, pitch of the roll in hand
func (a *tuiApp) pitchName(high bool) string {
	p, hi := a.pitchEnds(false)
	if high {
		p = hi
	}
	oct, deg := a.splitPitch(p)
	return noteName(a.s.pitch(deg, oct))
}

// TestARenameUndoneKeepsItsSlot: a pattern renamed while it plays plays on in its slot
// under either name, through ^Z and ^Y, the pattern in hand still in hand.
func TestARenameUndoneKeepsItsSlot(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "builtin pattern", "slot 0 beat_basic", "music start")
	a.cursorTo("beat_basic")
	press(a, terminal.KeyRune, 'e')
	a.exec("mv beat_basic groove")
	for _, step := range []struct {
		key  terminal.Key
		name string
	}{{terminal.KeyNone, "groove"}, {terminal.KeyCtrlZ, "beat_basic"}, {terminal.KeyCtrlY, "groove"}} {
		press(a, step.key, 0)
		if a.slotOf(step.name) != 0 || a.ed == nil || a.ed.name != step.name {
			t.Errorf("%s: slot 0 holds %s, in hand %v", step.name, patName(a.s.slots[0]), a.ed)
		}
		ticks(t, a, step.name+" must play on", func() bool { return a.sig.running })
	}
}

// TestARenameSaysWhatNamesTheOldName: a pattern a song plays and a voice a pattern plays
// are named by them still, and will not sound: the rename says so.
func TestARenameSaysWhatNamesTheOldName(t *testing.T) {
	a := newApp(t, 120, 30)
	a.s.songs.put(&audio.SongDef{Name: "tune", BPM: 120, Root: 40, Bars: [][]string{{"beat_basic", "", "", ""}}}, true)
	runs(t, a, "builtin pattern", "builtin voice")
	a.exec("mv beat_basic groove")
	a.render()
	shows(t, a, "a song's pattern renamed", saidRow, "tune still names beat_basic, which a rename does not reach · ^Z takes it back")
	a.exec("mv pad air")
	a.render()
	shows(t, a, "a pattern's voice renamed", saidRow, "melody_gen still names pad")
	a.exec("mv groove beat")
	if said, _, _ := a.log.newest(); strings.Contains(said, "still name") {
		t.Errorf("one nothing names: %q", said)
	}
}

// TestSpaceSaysHowItHearsAnEdit: a sound and a voice are heard as edited and stay
// unapplied, where a pattern's edit is applied, and each row says which.
func TestSpaceSaysHowItHearsAnEdit(t *testing.T) {
	a := newApp(t, 120, 30)
	runs(t, a, "builtin pattern", "builtin sound", "set kick.duration 0.3", "set beat_basic.steps 32")
	a.cursorTo("beat_basic")
	shows(t, a, "a pattern", lineRow, "space applies its edit and hears it")
	a.kind = kindSound
	a.cursorTo("kick")
	shows(t, a, "a sound", lineRow, "space hears it as edited · a applies it")
	press(a, terminal.KeyRune, ' ')
	if !a.unapplied("kick") {
		t.Error("space applied the sound's edit")
	}
}

// TestAMutedSlotIsMarkedWithAnEditToo: a pattern whose slot is muted is marked so on its
// row whether or not it has an edit to apply.
func TestAMutedSlotIsMarkedWithAnEditToo(t *testing.T) {
	a := newApp(t, 60, 16)
	runs(t, a, "builtin pattern", "slot 0 beat_basic", "mute slot 0 on", "set beat_basic.steps 32")
	a.render()
	if scr := screenOf(a); !strings.Contains(scr, "×*beat_basic") {
		t.Errorf("no mark of the mute beside the edit's:\n%s", scr)
	}
}

// TestNoTakeStartsWithNoDevice: where the mix cannot run, Enter at the keyboard records
// nothing, and the refusal stands on its row.
func TestNoTakeStartsWithNoDevice(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern mine")
	a.cursorTo("mine")
	press(a, terminal.KeyRune, 'e')
	press(a, terminal.KeyRune, 'i')
	a.s.startErr = errors.New("no backend")
	press(a, terminal.KeyEnter, 0)
	if a.keys.rec || !strings.Contains(rowOf(a, saidRow), "no audio device to play the mix on") {
		t.Errorf("recording %v, said %q", a.keys.rec, rowOf(a, saidRow))
	}
}

// TestATakeIsSeenWhereItIsPlayed: over the keyboard a pattern wider than the grid shows
// the bar the playhead is in, and then the take's last note.
func TestATakeIsSeenWhereItIsPlayed(t *testing.T) {
	a := newApp(t, 80, 24)
	runs(t, a, "builtin pattern")
	a.cursorTo("melody_pulse_bells")
	press(a, terminal.KeyRune, 'e')
	press(a, terminal.KeyRune, 'i')
	press(a, terminal.KeyEnter, 0)
	a.keys.take = append(a.keys.take, takeNote{pos: 60, midi: 60, dur: 2, vel: 0.8, instr: a.keys.instr})
	press(a, terminal.KeyEnter, 0)
	a.s.eng.StopMusic()
	press(a, terminal.KeyNone, 0)
	if d := a.edPat(); a.ed.step != 60 || a.ed.trk != len(d.Track)-1 || a.ed.left+48 <= 60 {
		t.Errorf("the grid shows from step %d, its cursor on %d of track %d", a.ed.left, a.ed.step, a.ed.trk)
	}
}

// TestAPatternOfUnknownVoicesIsNotHeardInSilence: Space on a pattern whose every voice
// the session lacks says which it lacks, and sounds nothing.
func TestAPatternOfUnknownVoicesIsNotHeardInSilence(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern mine", "set mine.track.0.instr theremin")
	a.cursorTo("mine")
	press(a, terminal.KeyRune, ' ')
	shows(t, a, "space on it", saidRow, "mine is silent: this session lacks its voices, theremin")
	if a.s.alone != nil {
		t.Error("it is said to play")
	}
}

// TestAWaitingVoiceIsNamedWhereItsPatternFails: v on a pattern whose voice is in the list
// and not applied says that a applies both.
func TestAWaitingVoiceIsNamedWhereItsPatternFails(t *testing.T) {
	a := newApp(t, 140, 30)
	runs(t, a, "builtin pattern", "new voice reed", "set melody_gen.track.0.instr reed")
	a.kind = kindPattern
	a.cursorTo("melody_gen")
	press(a, terminal.KeyRune, 'v')
	shows(t, a, "v", saidRow, "reed is among the voices, not applied: a applies both")
	press(a, terminal.KeyRune, 'a')
	if a.unapplied("melody_gen") || a.unapplied("reed") {
		t.Errorf("a applied not both: %q", rowOf(a, saidRow))
	}
}

// TestALongBarsTakeIsShownWhole: a bar of more steps than a row holds breaks its take's
// row at a beat, and a note played on any step is on the screen.
func TestALongBarsTakeIsShownWhole(t *testing.T) {
	a := inGrid(t, 60, 16, "new pattern p", "set p.steps 64", "set p.meter 16/4")
	press(a, terminal.KeyRune, 'i')
	for _, pos := range []int{0, 31, 40, 63} {
		a.keys.rec, a.keys.take = true, []takeNote{{pos: pos, midi: 60, dur: 2, vel: 0.8, instr: a.keys.instr}}
		a.render()
		n := 0
		for y := range 16 {
			if row := rowOf(a, y); strings.Contains(row, "│") && strings.Contains(row, "··") {
				n += strings.Count(row, "C")
			}
		}
		if n != 1 {
			t.Errorf("a note on step %d is drawn %d times:\n%s", pos+1, n, screenOf(a))
		}
	}
	a.keys.rec = false
	for w := 40; w <= 120; w++ {
		for _, m := range []audio.Meter{{}, {Num: 16, Den: 4}, {Num: 15, Den: 4}, {Num: 7, Den: 8}} {
			_, beat := m.Felt()
			if unit := takeUnit(w, m); unit%beat != 0 && unit != m.Steps() || columns(takeLabel)+1+unit > w {
				t.Errorf("%d columns of %v: a row of %d steps", w, m, unit)
			}
		}
	}
}

// TestAnEntryThatDidNotRegisterIsMarkedAtTheStart: a pattern of one's own the start could
// not register is marked as one that does not sound, and said, as an edited built-in is.
func TestAnEntryThatDidNotRegisterIsMarkedAtTheStart(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern mine", "apply mine", "new pattern bad")
	d, _ := a.s.pats.get("bad")
	d.Track[0].Event[0].Pos = 40
	clear(a.s.pats.dirty)
	a.markUnapplied(false)
	if a.unapplied("mine") || !a.unapplied("bad") {
		t.Errorf("mine marked %v, bad marked %v", a.unapplied("mine"), a.unapplied("bad"))
	}
}

// TestASlotALineEmptiedInATakeStaysEmpty: a slot lent for a take that a line empties
// meanwhile is left as the line put it when the take ends.
func TestASlotALineEmptiedInATakeStaysEmpty(t *testing.T) {
	a := inGrid(t, 100, 30, "new pattern was", "set was.role rhythm", "apply was", "slot 0 was", "music start", "new pattern p", "set p.role rhythm", "apply p")
	press(a, terminal.KeyRune, 'i')
	press(a, terminal.KeyEnter, 0)
	press(a, terminal.KeyRune, 'z')
	runs(t, a, "slot 0 -")
	press(a, terminal.KeyEnter, 0)
	if a.s.slots[0] != audio.PatternSilence {
		t.Errorf("slot 0 holds %s after the take", patName(a.s.slots[0]))
	}
}

// TestRenamesUndoneOneByOne: two renames of a pattern that plays are taken back each to
// the name before it, in its slot; a pattern made under a name renamed away goes by ^Z
// alone; and a mix that stands stopped stays so through a rename and its undo.
func TestRenamesUndoneOneByOne(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern a1", "apply a1", "slot 0 a1", "music start")
	name := func(want string, playing bool) {
		t.Helper()
		if patName(a.s.slots[0]) != want {
			t.Errorf("slot 0 holds %s, want %s", patName(a.s.slots[0]), want)
		}
		if a.s.eng.IsMusicPlaying() != playing {
			t.Errorf("under %s the mix plays %v", want, a.s.eng.IsMusicPlaying())
		}
	}
	waitFor(t, a.s.eng.IsMusicPlaying, "the mix must run")
	line(a, "mv a1 a2")
	line(a, "mv a2 a3")
	name("a3", true)
	press(a, terminal.KeyCtrlZ, 0)
	name("a2", true)
	shows(t, a, "a rename taken back", saidRow, "undid mv: a2 back to 1 track, a3 removed")
	press(a, terminal.KeyCtrlZ, 0)
	name("a1", true)
	line(a, "mv a1 a2")
	line(a, "new pattern a1")
	press(a, terminal.KeyCtrlZ, 0)
	name("a2", true)
	runs(t, a, "music stop")
	waitFor(t, func() bool { return !a.s.eng.IsMusicPlaying() }, "the mix must stop")
	line(a, "mv a2 a4")
	name("a4", false)
	press(a, terminal.KeyCtrlZ, 0)
	name("a2", false)
	a = newApp(t, 100, 30)
	runs(t, a, "new pattern one", "apply one", "slot 0 one", "music start")
	waitFor(t, a.s.eng.IsMusicPlaying, "the mix must play")
	line(a, "mv one two")
	line(a, "mv two three")
	line(a, "undo 2")
	if n := patName(a.s.slots[0]); n != "one" || !a.s.eng.IsMusicPlaying() {
		t.Errorf("both at once: slot 0 is asked for %s", n)
	}
}

// TestStepsRefusedAreAskedForAgain: a length no pattern takes is refused over its line,
// which stays open on it, so that what is typed next is no key of the grid.
func TestStepsRefusedAreAskedForAgain(t *testing.T) {
	a := inGrid(t, 100, 30, "new pattern p")
	press(a, terminal.KeyRune, 's')
	answer(a, "100")
	if a.mode != modePrompt || a.editField.Value() != "100" || !strings.Contains(rowOf(a, saidRow), `steps "100": want 1 to 64`) {
		t.Errorf("mode %d on %q, said %q", a.mode, a.editField.Value(), rowOf(a, saidRow))
	}
	answer(a, "32")
	if d, _ := a.s.pats.get("p"); d.Steps != 32 || a.mode != modeNormal {
		t.Errorf("%d steps, mode %d", d.Steps, a.mode)
	}
}

// TestThePatternTheSequencerWritesIsNotMarked: the generated melody, whose last track the
// sequencer writes as it plays, is unapplied after an undo only where a hand edited it.
func TestThePatternTheSequencerWritesIsNotMarked(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "builtin pattern", "slot 1 melody_gen", "bpm 200", "music start")
	bar := func() int64 { b, _, _ := a.s.eng.Transport(); return b }
	waitFor(t, func() bool { return bar() > 1 }, "the generated melody must go round")
	line(a, "new pattern other")
	press(a, terminal.KeyCtrlZ, 0)
	if a.unapplied("melody_gen") {
		t.Error("melody_gen is marked, and nobody edited it")
	}
	line(a, "set melody_gen.desc mine")
	line(a, "apply melody_gen")
	press(a, terminal.KeyCtrlZ, 0)
	if !a.unapplied("melody_gen") {
		t.Error("an edit of it taken back over its applied copy leaves no mark")
	}
}

// TestASlotLentComesBackToAMixStoppedMeanwhile: Space that stops the mix in the middle of
// a take does not leave the take's pattern in the slot, for want of a bar line to come.
func TestASlotLentComesBackToAMixStoppedMeanwhile(t *testing.T) {
	a := inGrid(t, 100, 30, "new pattern was", "set was.role rhythm", "apply was", "slot 0 was", "music start", "new pattern p", "set p.role rhythm", "apply p")
	was, p := audio.PatternIDByName("was"), audio.PatternIDByName("p")
	ticks(t, a, "was must sound", func() bool { return a.s.eng.SlotPattern(0) == was })
	press(a, terminal.KeyRune, 'i')
	press(a, terminal.KeyEnter, 0)
	ticks(t, a, "p must sound for the take", func() bool { return a.s.eng.SlotPattern(0) == p })
	press(a, terminal.KeyRune, 'z')
	press(a, terminal.KeyRune, ' ')
	waitFor(t, func() bool { return !a.s.eng.IsMusicPlaying() }, "space must stop the mix")
	press(a, terminal.KeyEnter, 0)
	if a.s.slots[0] != was {
		t.Errorf("slot 0 is asked for %s", patName(a.s.slots[0]))
	}
	waitFor(t, func() bool { return a.s.eng.SlotPattern(0) == was }, "slot 0 must hold what it held, with no bar line to come")
}

// TestAnUndoInRipLeavesNoOtherEntrysFields: ^Z in Rip of the entry whose fields have the
// keys in Synth takes them back to the list, not into the next entry's.
func TestAnUndoInRipLeavesNoOtherEntrysFields(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern one", "new pattern two")
	a.cursorTo("one")
	press(a, terminal.KeyCtrlD, 0)
	answer(a, "copy")
	if a.focus != focusFields || a.selName() != "copy" {
		t.Fatalf("the keys are in %d on %s", a.focus, a.selName())
	}
	press(a, terminal.KeyTab, 0)
	press(a, terminal.KeyCtrlZ, 0)
	press(a, terminal.KeyTab, 0)
	if a.s.pats.has("copy") || a.focus != focusMain {
		t.Errorf("copy there %v, the keys in %d on %s", a.s.pats.has("copy"), a.focus, a.selName())
	}
}

// TestAPatternWithNoNoteSaysSo: Space on a pattern that holds none plays nothing and says
// why, of the generated melody that the sequencer writes it.
func TestAPatternWithNoNoteSaysSo(t *testing.T) {
	a := newApp(t, 120, 30)
	runs(t, a, "builtin pattern", "new pattern mine", "del mine.track.0.event.0")
	for name, says := range map[string]string{"mine": "mine holds no note yet: nothing to hear", "melody_gen": "the sequencer writes them as it plays in slot 1"} {
		d, _ := a.s.pats.get(name)
		for i := range d.Track {
			d.Track[i].Event = nil
		}
		a.cursorTo(name)
		a.render()
		if line := rowOf(a, lineRow); strings.Contains(line, "space hears") {
			t.Errorf("%s: the line promises %q", name, line)
		}
		press(a, terminal.KeyRune, ' ')
		shows(t, a, name, saidRow, says)
		if a.s.alone != nil {
			t.Errorf("%s is said to play", name)
		}
	}
}

// TestATakeInTheRollIsInSight: a take written with the roll open turns the roll to the
// notes just played.
func TestATakeInTheRollIsInSight(t *testing.T) {
	a := inGrid(t, 100, 30, "new pattern p", "set p.track.0.instr piano", "set p.track.0.event.0.oct 3", "apply p")
	press(a, terminal.KeyRune, 'r')
	press(a, terminal.KeyRune, 'i')
	press(a, terminal.KeyEnter, 0)
	waitFor(t, a.s.eng.IsMusicPlaying, "the take must play")
	press(a, terminal.KeyRune, 'z')
	press(a, terminal.KeyEnter, 0)
	press(a, terminal.KeyEscape, 0)
	a.render()
	d, _ := a.s.pats.get("p")
	if a.ed.trk != 1 || len(d.Track[1].Event) == 0 {
		t.Fatalf("on track %d:\n%s", a.ed.trk, screenOf(a))
	}
	if at := a.pitchOf(d.Track[1].Event[0]); a.ed.pitch != at || at > a.ed.top || at <= a.ed.top-a.gridRows(d) {
		t.Errorf("the note is at %d, the cursor on %d, the page from %d down:\n%s", at, a.ed.pitch, a.ed.top, screenOf(a))
	}
}

// TestTheKeyboardSaysWhereATakeIsLost: over the generated melody, which the sequencer
// writes, and with no audio device the line does not promise a take.
func TestTheKeyboardSaysWhereATakeIsLost(t *testing.T) {
	a := newApp(t, 140, 30)
	runs(t, a, "builtin pattern")
	a.cursorTo("melody_gen")
	press(a, terminal.KeyRune, 'e')
	press(a, terminal.KeyRune, 'i')
	shows(t, a, "the generated melody", lineRow, "enter records a take, which the sequencer writes over here")
	a.s.startErr = errors.New("none here")
	defer func() { a.s.startErr = nil }()
	a.render()
	shows(t, a, "no device", lineRow, "no audio device: a take has no mix to play to")
}

// TestANewPatternUndoesAsItself: ^Z after n names what it takes back, and no slot.
func TestANewPatternUndoesAsItself(t *testing.T) {
	a := newApp(t, 100, 30)
	press(a, terminal.KeyRune, 'n')
	press(a, terminal.KeyEnter, 0)
	press(a, terminal.KeyCtrlZ, 0)
	if said := rowOf(a, saidRow); a.s.pats.has("new_1") || !strings.Contains(said, "undid new, del: new_1 removed") {
		t.Errorf("new_1 there %v, said %q", a.s.pats.has("new_1"), said)
	}
}

// TestAQuotedNameTakesNoKey: an entry of a file whose name opens with a quote, which a
// line reads as another's, takes no key and says so.
func TestAQuotedNameTakesNoKey(t *testing.T) {
	a := newApp(t, 100, 30)
	file := filepath.Join(t.TempDir(), "q.toml")
	writeFile(t, file, "[[pattern]]\nname = \"\\\"ab\\\"\"\nsteps = 16\n[[pattern]]\nname = \"ab\"\nsteps = 16\n")
	runs(t, a, "load pattern "+file)
	a.cursorTo(`"ab"`)
	press(a, terminal.KeyDelete, 0)
	press(a, terminal.KeyDelete, 0)
	if !a.s.pats.has("ab") || !strings.Contains(rowOf(a, lineRow), `"ab" takes no key: a command's line reads the " in it as its own`) {
		t.Errorf("ab there %v, the line %q", a.s.pats.has("ab"), rowOf(a, lineRow))
	}
}

// TestTheKeyboardOffersNoTakeThatCannotBe: the keys leave enter out where the pattern can
// hold no track more or the music is muted.
func TestTheKeyboardOffersNoTakeThatCannotBe(t *testing.T) {
	a := inGrid(t, 100, 30, "new pattern p", "apply p")
	press(a, terminal.KeyRune, 'i')
	bar := func() string { return rowOf(a, -2) + rowOf(a, -1) }
	if !strings.Contains(bar(), "enter record") {
		t.Fatalf("no take offered: %q", bar())
	}
	runs(t, a, "mute music")
	press(a, terminal.KeyNone, 0)
	a.render()
	if strings.Contains(bar(), "enter record") {
		t.Errorf("with the music muted: %q", bar())
	}
	runs(t, a, "mute none")
	for range audio.MaxPatternTracks - 1 {
		runs(t, a, "add p.track")
	}
	press(a, terminal.KeyNone, 0)
	a.render()
	if strings.Contains(bar(), "enter record") {
		t.Errorf("with every track there is: %q", bar())
	}
}

// TestTheRollSaysWhereTheNoteIs: a key that edits a note, pressed off its pitch in the
// roll, says on which pitch of the step it is.
func TestTheRollSaysWhereTheNoteIs(t *testing.T) {
	a := inGrid(t, 100, 30, "new pattern p", "set p.track.0.instr piano", "set p.track.0.event.0.oct 3", "apply p")
	press(a, terminal.KeyRune, 'r')
	press(a, terminal.KeyUp, 0)
	for _, r := range "=[5" {
		press(a, terminal.KeyRune, r)
		if said := rowOf(a, saidRow); strings.Contains(said, "enter places one") || !strings.Contains(said, "on this step, ↑ ↓ go to it") {
			t.Errorf("%c: %q", r, said)
		}
	}
}

// TestARenameInTheFieldsStaysInThem: a line that renames the entry whose fields have the
// keys, and its undo, leave the keys in its fields.
func TestARenameInTheFieldsStaysInThem(t *testing.T) {
	for _, kind := range []string{"pattern", "sound", "voice"} {
		a := newApp(t, 100, 30)
		runs(t, a, "builtin "+kind, "new "+kind+" one")
		a.kind = map[string]int{"pattern": kindPattern, "sound": kindSound, "voice": kindVoice}[kind]
		a.s.closeEdit(true)
		a.cursorTo("one")
		press(a, terminal.KeyRune, 'f')
		press(a, terminal.KeyRune, ':')
		typeIn(a, "mv one uno")
		press(a, terminal.KeyEnter, 0)
		press(a, terminal.KeyEscape, 0)
		if a.focus != focusFields || a.selName() != "uno" {
			t.Errorf("a %s renamed: the keys in %d on %s", kind, a.focus, a.selName())
		}
		press(a, terminal.KeyCtrlZ, 0)
		if a.focus != focusFields || a.selName() != "one" {
			t.Errorf("its undo: the keys in %d on %s", a.focus, a.selName())
		}
		press(a, terminal.KeyCtrlY, 0)
		press(a, terminal.KeyEscape, 0)
		a.s.closeEdit(true)
		a.exec("new " + kind + " one") // under the name another had
		a.cursorTo("one")
		press(a, terminal.KeyRune, 'f')
		press(a, terminal.KeyCtrlZ, 0)
		if a.focus != focusMain {
			t.Errorf("^Z of a new %s: the keys in %d on %s", kind, a.focus, a.selName())
		}
	}
}

// TestATitleOfANameNeverAppliedNamesNoSlot: a pattern the registry has not is out of the
// mix in its title, whatever slots are empty while the mix plays.
func TestATitleOfANameNeverAppliedNamesNoSlot(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern one", "apply one", "slot 0 one", "music start", "new pattern raw_never_applied")
	waitFor(t, a.s.eng.IsMusicPlaying, "the mix must play")
	a.cursorTo("raw_never_applied")
	press(a, terminal.KeyRune, 'e')
	press(a, terminal.KeyNone, 0)
	a.render()
	shows(t, a, "the title", 1, "not in the mix")
}
