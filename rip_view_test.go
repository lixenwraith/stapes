package stapes

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"testing"
	"testing/quick"
	"time"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/terminal"
)

// newApp is a TUI at w×h on a test session that writes to its log, ticked as
// RunTUI ticks it, so a song plays from a key without holding the key
func newApp(t *testing.T, w, h int) *tuiApp {
	t.Helper()
	var out bytes.Buffer
	s := newTestSession(t, &out)
	t.Cleanup(func() { teardown(t, s) })
	lb := NewLogBuffer(400)
	s.SetOut(lb)
	s.ticked = true
	a := newTUIApp(s, lb)
	a.term, a.w, a.h = frameTerm{}, w, h
	a.render()
	return a
}

// starts presses a key that starts what takes a while, and Enter on what it asks
func starts(a *tuiApp, r rune) {
	if press(a, terminal.KeyRune, r); a.mode == modeAsk {
		press(a, terminal.KeyEnter, 0)
	}
}

// press presses a key and lays the frame out, as RunTUI's loop does
func press(a *tuiApp, k terminal.Key, r rune) {
	a.handle(terminal.Event{Type: terminal.EventKey, Key: k, Rune: r})
	a.render()
}

func typeIn(a *tuiApp, s string) {
	for _, r := range s {
		press(a, terminal.KeyRune, r)
	}
}

// settle ticks until the long verb running behind the screen has ended
func settle(t *testing.T, a *tuiApp) {
	t.Helper()
	waitFor(t, func() bool { press(a, terminal.KeyNone, 0); return a.busy == "" }, "the long verb never ended")
}

func logOf(a *tuiApp) string { return strings.Join(a.log.Lines(), "\n") }

// screenOf is the last frame's text, a row a line
func screenOf(a *tuiApp) string {
	var b strings.Builder
	for y := range a.h {
		for x := range a.w {
			b.WriteRune(cmpRune(a.cells[y*a.w+x].Rune))
		}
		b.WriteByte('\n')
	}
	return b.String()
}

func cmpRune(r rune) rune {
	if r == 0 {
		return ' '
	}
	return r
}

// ripIn rips a recording under name through the line a rip is asked for on and
// waits for the view
func ripIn(t *testing.T, a *tuiApp, file, name string) {
	t.Helper()
	a.promptRip(file, name, "")
	press(a, terminal.KeyEnter, 0)
	if a.busy == "" {
		t.Fatalf("the line ripped nothing:\n%s", logOf(a))
	}
	settle(t, a)
	if a.s.rips[name] == nil || a.view != viewRip || a.rv.name != name {
		t.Fatalf("%s ripped to no view (view %d on %q):\n%s", name, a.view, a.rv.name, logOf(a))
	}
}

// testVerb adds a long verb of the test's own to the table while the test runs
func testVerb(t *testing.T, name string, fn func(*Session, []string) error) {
	commands[name] = &command{name, "a test's long verb", 0, 0, fn}
	longVerbs[name] = true
	t.Cleanup(func() { delete(commands, name); delete(longVerbs, name) })
}

// holdVerb is a long verb, hold, that runs until the test sends on the channel
func holdVerb(t *testing.T) chan struct{} {
	release := make(chan struct{})
	testVerb(t, "hold", func(*Session, []string) error { <-release; return nil })
	return release
}

// wavHeader is a WAV's header of a format, its data chunk dataBytes long
func wavHeader(format, channels, rate, bits int, dataBytes uint32) []byte {
	var b bytes.Buffer
	le := func(v any) { binary.Write(&b, binary.LittleEndian, v) }
	b.WriteString("RIFF")
	le(uint32(36) + dataBytes)
	b.WriteString("WAVEfmt ")
	le(uint32(16))
	le(uint16(format))
	le(uint16(channels))
	le(uint32(rate))
	le(uint32(rate * channels * bits / 8))
	le(uint16(channels * bits / 8))
	le(uint16(bits))
	b.WriteString("data")
	le(dataBytes)
	return b.Bytes()
}

// sparseWAV is a header claiming seconds of 16-bit samples, the file sized to
// them with nothing written: what a header says is all a rip's line reads
func sparseWAV(t *testing.T, file string, rate, channels int, seconds float64) {
	t.Helper()
	data := uint32(seconds * float64(rate*channels*2))
	writeFile(t, file, string(wavHeader(1, channels, rate, 16, data)))
	if err := os.Truncate(file, int64(44+data)); err != nil {
		t.Fatal(err)
	}
}

// scoreFile writes a score of two bars at 100 bpm: a line, a bass and a kick
func scoreFile(t *testing.T, file string) { t.Helper(); scoreUp(t, file, 0) }

// scoreUp is scoreFile's score with its melody up semitones higher
func scoreUp(t *testing.T, file string, up int) {
	t.Helper()
	step := 60.0 / 100 / audio.StepsPerBeat
	var notes []audio.RipNote
	var hits []audio.RipHit
	for i := range 2 * audio.StepsPerBar / 4 {
		at := float64(4*i) * step
		hits = append(hits, audio.RipHit{Start: at, Drum: audio.InstrKick, Vel: 1})
		notes = append(notes, audio.RipNote{Start: at, End: at + 2*step, MIDI: 64 + up + 2*(i%4), Vel: 0.8})
		notes = append(notes, audio.RipNote{Start: at, End: at + 3*step, MIDI: 40, Vel: 0.9, Bass: true})
	}
	var b bytes.Buffer
	if err := audio.WriteMIDI(&b, notes, nil, hits, 100, audio.Meter{}); err != nil {
		t.Fatal(err)
	}
	writeFile(t, file, b.String())
}

// synthRip is a heard rip of bars bars at 120 bpm in 4/4 from half a second in:
// a lane a name of lines, a note a beat on each, and a kick a beat
func synthRip(bars int, lines []string) *audio.Rip {
	r := &audio.Rip{BPM: 120, Meter: audio.Meter{Num: 4, Den: 4}, Root: 45, Downbeat: 0.5, Bars: make([]audio.RipBar, bars)}
	for b := 0; b <= 4*bars; b++ {
		r.Beats = append(r.Beats, 0.5+0.5*float64(b))
	}
	for b := range r.Bars {
		for k := range 4 {
			r.Bars[b].Drums[audio.InstrKick] = append(r.Bars[b].Drums[audio.InstrKick], audio.Step{Pos: 4 * k, Vel: 0.8})
		}
	}
	for i, n := range lines {
		r.Lines = append(r.Lines, audio.RipLine{Name: n})
		for b := range 4 * bars {
			r.Notes = append(r.Notes, audio.RipNote{Start: r.Beats[b], End: r.Beats[b+1], MIDI: 60 + i, Vel: 0.7, Line: i, Program: -1})
		}
	}
	return r
}

// TestARipThatCannotRunIsSaidBeforeAFileIsPicked: with no model, or a bundle
// that refuses, the files say a recording cannot be ripped before one
// is picked, enter on one says why and opens no form, and rip refuses before
// it reads the file.
func TestARipThatCannotRunIsSaidBeforeAFileIsPicked(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	root := t.TempDir()
	bundle := filepath.Join(root, bundleFile)
	writeFile(t, bundle, "[[model\n")
	files, err := ResolveFiles(root, "", "")
	if err != nil {
		t.Fatal(err)
	}
	bundled, err := NewSession(Options{Backend: "null", Out: io.Discard, Files: files})
	if err != nil {
		t.Fatal(err)
	}
	defer teardown(t, bundled)
	bare := newTestSession(t, &bytes.Buffer{})
	defer teardown(t, bare)
	bare.harness = nil
	dir := t.TempDir()
	writeWAV(t, filepath.Join(dir, "loop.wav"), thumpLoop())
	for _, c := range []struct {
		s   *Session
		why string
	}{
		{bare, "(no root: -config-dir names one)"},
		{bundled, "(bundle " + bundle + ": "},
	} {
		lb := NewLogBuffer(100)
		c.s.SetOut(lb)
		a := newTUIApp(c.s, lb)
		a.term, a.w, a.h = frameTerm{}, 100, 30
		a.files.dir = dir
		press(a, terminal.KeyCtrlO, 0)
		if !strings.Contains(screenOf(a), "a recording cannot be ripped: no models loaded") {
			t.Errorf("the files say nothing of the rip that cannot run:\n%s", screenOf(a))
		}
		a.files.cur = slices.IndexFunc(a.files.rows, func(r fileRow) bool { return r.name == "loop.wav" })
		press(a, terminal.KeyEnter, 0)
		if a.mode == modePrompt || !strings.Contains(logOf(a), c.why) {
			t.Errorf("enter on a recording: asked for its rip %v, said:\n%s\nwant %q", a.mode == modePrompt, logOf(a), c.why)
		}
		if err := Execute(c.s, "rip "+filepath.Join(dir, "nowhere.wav")+" x"); err == nil || !strings.Contains(err.Error(), c.why) {
			t.Errorf("rip read the file before it refused: %v", err)
		}
	}
}

// TestAFileRipWouldRefuseIsRefusedBeforeItsLineOpens: a rip's line reads a
// file's header before it opens and again at enter, and says over the keys what
// rip would refuse, with no line and nothing ripped: not a recording, a WAV the
// reader refuses, under four seconds, a folder, gone since the line opened.
func TestAFileRipWouldRefuseIsRefusedBeforeItsLineOpens(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := t.TempDir()
	at := func(n string) string { return filepath.Join(dir, n) }
	writeFile(t, at("notes.txt"), "la")
	writeFile(t, at("text.wav"), "not a recording at all")
	writeFile(t, at("adpcm.wav"), string(wavHeader(2, 1, 44100, 4, 4))+"\x00\x00\x00\x00")
	writeWAV(t, at("short.wav"), make([]float64, 2*audio.AudioSampleRate))
	writeWAV(t, at("gone.wav"), thumpLoop())
	if err := os.Mkdir(at("folder.wav"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		file, why string
	}{
		{"notes.txt", "notes.txt: a rip reads " + soundWords + " or a .mid score"},
		{"text.wav", "text.wav: wav: not a RIFF WAVE stream (a rip reads a WAV of PCM or float samples)"},
		{"adpcm.wav", "adpcm.wav: wav: format 2 at 4 bits is not PCM or float (a rip reads a WAV of PCM or float samples)"},
		{"short.wav", "short.wav is 2.00s long: a rip needs four seconds or more"},
		{"folder.wav", "folder.wav is a directory, not a file"},
		{"gone.wav", "gone.wav is gone: nothing is at that path now"},
	} {
		a.promptRip(at(c.file), "", "")
		if c.file == "gone.wav" {
			if a.mode != modePrompt || a.editField.Value() != "gone" {
				t.Fatalf("a recording there was asked no rip:\n%s", logOf(a))
			}
			os.Remove(at(c.file))
			press(a, terminal.KeyEnter, 0)
		}
		if a.busy != "" || a.mode != modeNormal || !strings.HasSuffix(logOf(a), "error: "+c.why) {
			t.Errorf("%s: busy %q, mode %d, said:\n%s\nwant %q", c.file, a.busy, a.mode, logOf(a), c.why)
		}
		if a.render(); !strings.Contains(screenOf(a), "error: "+c.why[:30]) {
			t.Errorf("%s: the refusal is not over the keys:\n%s", c.file, screenOf(a))
		}
	}
}

// TestAnyPathRipsQuoted: quotePath's quoting reads back as one argument
// whatever a path holds, and the command line a rip's line makes carries a
// recording's path of blanks, quotes, a '#' and letters past ASCII whole, under
// a name offered from its own.
func TestAnyPathRipsQuoted(t *testing.T) {
	alphabet := []rune(" \t\"#'a/.é東_-")
	path := func(v []reflect.Value, r *rand.Rand) {
		p := make([]rune, r.Intn(12))
		for i := range p {
			p[i] = alphabet[r.Intn(len(alphabet))]
		}
		v[0] = reflect.ValueOf(string(p))
	}
	round := func(p string) bool { return slices.Equal(splitArgs("rip "+quotePath(p)+" x"), []string{"rip", p, "x"}) }
	if err := quick.Check(round, &quick.Config{MaxCount: 5000, Values: path}); err != nil {
		t.Error(err)
	}
	dir := filepath.Join(t.TempDir(), `my "takes" #1`)
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	wav := filepath.Join(dir, `tëst take "b".wav`)
	sparseWAV(t, wav, 44100, 1, 5)
	a := newApp(t, 100, 30)
	a.promptRip(wav, "", "")
	if line, _, err := a.s.ripLineOf(wav, a.editField.Value(), ""); err != nil || !slices.Equal(splitArgs(line), []string{"rip", wav, "tëst_take__b"}) {
		t.Errorf("the line for %s, asked as %q: %q (%v)", wav, a.editField.Value(), line, err)
	}
}

// TestAScoreIsOfferedOnlyWhatAScoreCanDo: a MIDI file's line says its tempo,
// meter and lead are the score's own and refuses them typed; its view refuses in
// words what needs a recording, hearing it, a correction of its words, a fit and
// a refine, and offers the drums and the line again, as its keys say.
func TestAScoreIsOfferedOnlyWhatAScoreCanDo(t *testing.T) {
	mid := filepath.Join(t.TempDir(), "score.mid")
	scoreFile(t, mid)
	a := newApp(t, 100, 30)
	a.promptRip(mid, "", "")
	a.render()
	if scr := screenOf(a); a.promptLabel != "rip score.mid as: " || !strings.Contains(scr, "a score's tempo, meter and lead are its own · name [bars] [nodrums]") {
		t.Fatalf("a score's line %q:\n%s", a.promptLabel, scr)
	}
	for _, w := range []string{"bpm 90", "meter 3/4", "lead high", "frames kept"} {
		a.editField.SetValue("score " + w)
		press(a, terminal.KeyEnter, 0)
		if a.busy != "" || a.mode != modePrompt || !strings.Contains(logOf(a), "a MIDI file's lines, tempo and meter are its own; "+strings.Fields(w)[0]+" is for a recording") {
			t.Fatalf("%s typed for a score: busy %q, said:\n%s", w, a.busy, logOf(a))
		}
	}
	press(a, terminal.KeyEscape, 0)
	ripIn(t, a, mid, "score")
	for _, c := range []struct {
		r    rune
		says string
	}{
		{'r', "score is a score: no recording to hear; s plays the song, n the notes"},
		{'2', "score is a score: its tempo, meter and lead are its own; 6 takes its drums off or on, 0 rips it again under other words"},
		{'f', "score is a score: its voices are its own, with no recording to fit them to"},
		{'F', "score is a score: its voices are its own, with no recording to refine them to"},
	} {
		press(a, terminal.KeyRune, c.r)
		if a.busy != "" || !strings.HasSuffix(logOf(a), c.says) {
			t.Errorf("%c on a score: busy %q, said:\n%s", c.r, a.busy, logOf(a))
		}
	}
	if err := Execute(a.s, "hear score recording"); err == nil || !strings.HasSuffix(err.Error(), "is a score, with no recording to hear or fit to; song or notes play it") {
		t.Errorf("hear a score's recording: %v", err)
	}
	if h := fmt.Sprint(a.ripBar()); strings.Contains(h, "r s n") || strings.Contains(h, "1-6") || !strings.Contains(h, "6 drums") {
		t.Errorf("a score's keys offer what it cannot do: %s", h)
	}
	press(a, terminal.KeyRune, '6')
	if a.busy != "rip "+mid+" score nodrums again" {
		t.Errorf("6 on a score ran %q", a.busy)
	}
	settle(t, a)
}

// TestARipNameIsRefusedOnItsLineWithTheNextFreeOffered: a rip's line offers the
// first free name after a recording's own, and refuses a name taken, one the
// command line would split and one too long for its voices' names, the line
// open again on what was typed; rip refuses them the same before it reads the
// file, and enter on an empty line rips nothing.
func TestARipNameIsRefusedOnItsLineWithTheNextFreeOffered(t *testing.T) {
	wav := filepath.Join(t.TempDir(), "loop.wav")
	sparseWAV(t, wav, 44100, 1, 5)
	a := newApp(t, 100, 30)
	was := &ripped{rip: synthRip(2, []string{"melody"}), x: make([]float64, 500), rate: 100, channels: 1, file: wav}
	a.s.rips["loop"] = was
	a.promptRip(wav, "", "")
	if got := a.editField.Value(); a.promptLabel != "rip loop.wav (5.0s) as: " || got != "loop_2" {
		t.Errorf("the line %q offers %q beside loop", a.promptLabel, got)
	}
	long := strings.Repeat("n", maxRipName+1)
	for _, c := range []struct{ name, why string }{
		{"loop", `"loop" is taken: loop_2 is free, or add again to rip in its place`},
		{"a.b", `"a.b": dots, spaces and '#' are reserved by the command grammar`},
		{"lo#op 2", `"lo#op": dots, spaces and '#' are reserved by the command grammar`},
		{long, fmt.Sprintf("%q: at most %d characters, so the names of its voices fit", long, maxRipName)},
	} {
		a.editField.SetValue(c.name)
		press(a, terminal.KeyEnter, 0)
		if a.busy != "" || a.mode != modePrompt || a.editField.Value() != c.name || !strings.HasSuffix(logOf(a), "error: "+c.why) {
			t.Errorf("%q: busy %q, mode %d, the line on %q, said:\n%s", c.name, a.busy, a.mode, a.editField.Value(), logOf(a))
		}
	}
	a.editField.SetValue("  ")
	press(a, terminal.KeyEnter, 0)
	if a.busy != "" || a.mode != modePrompt || !strings.HasSuffix(logOf(a), "error: a rip needs a name: its patterns are <name>_beat_1 and on") {
		t.Errorf("enter on an empty line: busy %q, mode %d:\n%s", a.busy, a.mode, logOf(a))
	}
	for _, c := range []struct{ line, says string }{
		{"rip " + wav + " loop", `"loop": already exists, ripped this session (again rips in its place)`},
		{"rip " + wav + " " + long, fmt.Sprintf("%q: at most %d characters, so the names of its voices fit", long, maxRipName)},
	} {
		if err := Execute(a.s, c.line); err == nil || err.Error() != c.says {
			t.Errorf("%s: %v", c.line, err)
		}
	}
	if a.s.rips["loop"] != was {
		t.Error("a refused rip took loop's place")
	}
}

// TestNothingIsWrittenOverUnasked: x asks before it writes the song over a file,
// and esc keeps the file and goes back to the line its name was typed on; a rip
// again over a pattern edited since the rip asks enter once more, and a
// correction says so and waits for the same key again, before either rips over
// the edit.
func TestNothingIsWrittenOverUnasked(t *testing.T) {
	dir := t.TempDir()
	a := newApp(t, 100, 30)
	if err := Execute(a.s, "new pattern loop_beat_1"); err != nil {
		t.Fatal(err)
	}
	beat, _ := a.s.pats.get("loop_beat_1")
	a.s.songs.put(&audio.SongDef{Name: "loop", BPM: 120, Root: audio.DefaultRootNote, Scale: "phrygian", Bars: [][]string{{"loop_beat_1", "", "", ""}}}, true)
	wav := filepath.Join(dir, "loop.wav")
	a.s.rips["loop"] = &ripped{rip: synthRip(2, []string{"melody"}), x: make([]float64, 500), rate: 100, channels: 1, file: wav,
		compress: true, wrote: map[string]*audio.PatternDef{"loop_beat_1": clonePatternDef(beat)}}
	a.openRip("loop")
	mid := filepath.Join(dir, "loop.mid")
	writeFile(t, mid, "mine")
	press(a, terminal.KeyRune, 'x')
	if a.mode != modePrompt || a.editField.Value() != mid {
		t.Fatalf("x asked nothing, or offered %q", a.editField.Value())
	}
	press(a, terminal.KeyEnter, 0)
	lacks(t, a, "x over a file", "loop.mid is there · enter writes over it · esc keeps it")
	press(a, terminal.KeyRune, 'z') // no key but enter answers yes, and nothing is typed on it
	press(a, terminal.KeyEscape, 0)
	if data, _ := os.ReadFile(mid); string(data) != "mine" || a.busy != "" || a.mode != modePrompt || a.editField.Value() != mid {
		t.Fatalf("esc wrote over the file, or left no line to change its name on: %q, %q", data, a.editField.Value())
	}
	press(a, terminal.KeyEnter, 0)
	press(a, terminal.KeyEnter, 0)
	settle(t, a)
	if data, _ := os.ReadFile(mid); !bytes.HasPrefix(data, []byte("MThd")) {
		t.Fatalf("enter twice wrote no song over the file:\n%s", logOf(a))
	}
	if err := Execute(a.s, "mv loop_beat_1 mine"); err != nil {
		t.Fatal(err)
	}
	sparseWAV(t, wav, 44100, 1, 5)
	press(a, terminal.KeyRune, '0')
	press(a, terminal.KeyEnter, 0)
	if lacks(t, a, "0 and enter over an edit", "loop_beat_1 was edited since the rip · enter rips over the edits · esc keeps them"); a.busy != "" {
		t.Fatalf("0 and enter over an edit ran %q", a.busy)
	}
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyEscape, 0)
	os.Remove(wav)
	press(a, terminal.KeyRune, '6')
	if lacks(t, a, "6 over an edit", "loop_beat_1 was edited since the rip · enter rips it with no drums over them · esc keeps them"); a.busy != "" {
		t.Fatalf("6 over an edit ran %q", a.busy)
	}
	press(a, terminal.KeyEnter, 0)
	if a.busy != "rip "+wav+" loop nodrums again" {
		t.Fatalf("enter over 6 ran %q", a.busy)
	}
	settle(t, a)
}

// TestARipsLineSaysWhatItTakesAndRefusesAWordInRipsWords: the row over a rip's
// line says the words it takes, and a word out of its range is refused there in
// rip's words for it, the line open again on what was typed and nothing ripped;
// the words that stand make rip's line, a number of bars first.
func TestARipsLineSaysWhatItTakesAndRefusesAWordInRipsWords(t *testing.T) {
	wav := filepath.Join(t.TempDir(), "loop.wav")
	sparseWAV(t, wav, 44100, 2, 12)
	a := newApp(t, 100, 30)
	a.promptRip(wav, "", "")
	a.render()
	if scr := screenOf(a); !strings.Contains(scr, " "+ripSpec) || !strings.Contains(scr, "rip loop.wav (12.0s) as: loop") {
		t.Errorf("a rip's line:\n%s", scr)
	}
	words := func(err error) string { return err.Error() }
	_, bars := ripBars("0", nil)
	_, bpm := ripBPM("12")
	_, meter := audio.ParseMeter("5/3")
	_, lead := ripLead("loudest")
	for _, c := range []struct{ typed, why string }{
		{"loop 0", words(bars)},
		{"loop bpm 12", words(bpm)},
		{"loop 2 meter 5/3", words(meter)},
		{"loop nodrums lead loudest", words(lead)},
	} {
		a.editField.SetValue(c.typed)
		press(a, terminal.KeyEnter, 0)
		if scr := screenOf(a); a.busy != "" || a.mode != modePrompt || a.editField.Value() != c.typed || !strings.Contains(scr, "error: "+c.why) || strings.Contains(scr, ripSpec) {
			t.Errorf("%q: busy %q, mode %d, the line on %q; want %q over it:\n%s", c.typed, a.busy, a.mode, a.editField.Value(), c.why, scr)
		}
	}
	line, over, err := a.s.ripLineOf(wav, ` take  2 lead high frames "my frames" bpm 90 nodrums meter 3/4`, "")
	if want := "rip " + wav + ` take 2 nodrums bpm 90 meter 3/4 lead high frames "my frames"`; err != nil || line != want || over != "" {
		t.Errorf("the words that stand made %q over %q (%v), want %q", line, over, err, want)
	}
}

// TestRipRefusesAWordLeftOver: rip names a word that is none of its own in
// place of ripping without it, on a rip's line and on the command line alike; on
// the line a '#' no quote holds is such a word, where the command line's is a comment.
func TestRipRefusesAWordLeftOver(t *testing.T) {
	a := newApp(t, 100, 30)
	wav := filepath.Join(t.TempDir(), "loop.wav")
	sparseWAV(t, wav, 44100, 1, 5)
	const why = `rip: "nodrum" is none of its words: bars first, then nodrums, bpm <n>, meter <n/d>, lead <rule>, frames <dir>, again`
	if _, _, err := a.s.ripLineOf(wav, "loop 2 nodrum", ""); err == nil || err.Error() != why {
		t.Errorf("a rip's line with a word left over: %v", err)
	}
	if _, _, err := a.s.ripLineOf(wav, "loop 2 #90", ""); err == nil || err.Error() != strings.Replace(why, "nodrum", "#90", 1) {
		t.Errorf("a rip's line with a '#' left over: %v", err)
	}
	if err := Execute(a.s, "rip "+wav+" loop 2 nodrum bpm 90"); err == nil || err.Error() != why || a.s.rips["loop"] != nil {
		t.Errorf("rip with a word left over: %v", err)
	}
}

// TestAnEmptyRipShowsAsEmpty: a recording rip hears nothing in is ripped and
// shown as heard, nothing, with no pattern written and ripping it again first
// on its keys; the view's keys move over it harmlessly, and a correction that
// hears nothing again keeps the rip.
func TestAnEmptyRipShowsAsEmpty(t *testing.T) {
	wav := filepath.Join(t.TempDir(), "quiet.wav")
	writeWAV(t, wav, make([]float64, 5*audio.AudioSampleRate))
	a := newApp(t, 100, 30)
	ripIn(t, a, wav, "quiet")
	if !strings.Contains(logOf(a), "ripped "+wav+": nothing heard, no note and no drum hit in") || len(a.s.ripWrote("quiet")) != 0 {
		t.Fatalf("an empty rip wrote %v, said:\n%s", a.s.ripWrote("quiet"), logOf(a))
	}
	if scr := screenOf(a); !strings.Contains(scr, " › bars        nothing heard: no note and no drum hit") || !strings.Contains(scr, "space play  r hear  0 again") ||
		!strings.Contains(scr, "nothing heard, as a quiet recording rips · 0 rips it again under other words") {
		t.Errorf("an empty rip's view:\n%s", scr)
	}
	typeIn(a, "lhj][gG-=-")
	was := a.s.rips["quiet"]
	starts(a, '6')
	settle(t, a)
	if a.s.rips["quiet"] != was || !strings.HasSuffix(logOf(a), "nothing heard under these words; quiet's earlier rip stands") {
		t.Errorf("a correction that heard nothing:\n%s", logOf(a))
	}
}

// TestACorrectionKeepsTheRipUntilTheNewOneStands: 1 rips the recording again at
// half its tempo in the rip's place, a command line through Execute; one that
// fails, the recording gone since, leaves the rip and its patterns as they were.
func TestACorrectionKeepsTheRipUntilTheNewOneStands(t *testing.T) {
	wav := filepath.Join(t.TempDir(), "loop.wav")
	writeWAV(t, wav, thumpLoop())
	a := newApp(t, 100, 30)
	ripIn(t, a, wav, "loop")
	was, lead := a.s.rips["loop"], a.s.lead.String() // the session is the verb's once it runs
	press(a, terminal.KeyRune, '1')
	if lacks(t, a, "1", "rip loop again at 60 bpm, a while for 8.0s of sound · enter starts it · esc keeps the rip"); a.busy != "" {
		t.Fatalf("1 ran %q unasked", a.busy)
	}
	press(a, terminal.KeyEscape, 0)
	starts(a, '1')
	if a.busy != "rip "+wav+" loop bpm 60 lead "+lead+" again" {
		t.Fatalf("1 ran %q", a.busy)
	}
	settle(t, a)
	now := a.s.rips["loop"]
	if now == was || now.rip.BPM != 60 || a.view != viewRip {
		t.Fatalf("half the tempo: %d bpm, view %d:\n%s", now.rip.BPM, a.view, logOf(a))
	}
	beat, _ := a.s.pats.get("loop_beat_1")
	os.Remove(wav)
	starts(a, '2')
	settle(t, a)
	if a.s.rips["loop"] != now || !strings.HasSuffix(logOf(a), "no such file or directory; loop's earlier rip stands") {
		t.Errorf("a correction that failed:\n%s", logOf(a))
	}
	if b, _ := a.s.pats.get("loop_beat_1"); b != beat {
		t.Error("a correction that failed changed the rip's patterns")
	}
}

// TestACorrectionOutOfRangeIsRefusedAndTheRipStands: half or double a tempo past
// rip's range, or a tempo, meter or lead rule asked for that rip would refuse,
// is refused in rip's words before anything runs, the rip as it was and the line
// open again on what was typed.
func TestACorrectionOutOfRangeIsRefusedAndTheRipStands(t *testing.T) {
	a := newApp(t, 100, 30)
	was := &ripped{rip: synthRip(2, []string{"melody"}), x: make([]float64, 500), rate: 100, channels: 1, file: "loop.wav"}
	a.s.rips["loop"] = was
	a.openRip("loop")
	_, bpm := ripBPM("12")
	_, meter := audio.ParseMeter("5/3")
	_, lead := ripLead("loudest")
	for _, c := range []struct {
		bpm     int
		key     rune
		v, said string
	}{
		{60, '1', "", fmt.Sprintf("half of 60 bpm is 30, under %d: the rip stands", audio.MinBPM)},
		{120, '2', "", fmt.Sprintf("double 120 bpm is 240, over %d: the rip stands", audio.MaxBPM)},
		{120, '3', "12", "error: " + bpm.Error() + "; the rip stands"},
		{120, '4', "5/3", "error: " + meter.Error() + "; the rip stands"},
		{120, '5', "loudest", "error: " + lead.Error() + "; the rip stands"},
	} {
		was.rip.BPM = c.bpm
		press(a, terminal.KeyRune, c.key)
		if c.v != "" {
			if a.mode != modePrompt {
				t.Fatalf("%c asked nothing", c.key)
			}
			a.editField.SetValue(c.v)
			press(a, terminal.KeyEnter, 0)
		}
		if a.busy != "" || a.s.rips["loop"] != was || !strings.HasSuffix(logOf(a), c.said) {
			t.Errorf("%c %q: busy %q, said:\n%s", c.key, c.v, a.busy, logOf(a))
		}
		if c.v != "" {
			if a.mode != modePrompt || a.editField.Value() != c.v {
				t.Errorf("%c %q refused left no line to mend it on", c.key, c.v)
			}
			press(a, terminal.KeyEscape, 0)
		}
	}
}

// TestASecondLongVerbWaitsForTheFirst: while a long verb runs the frame it found
// stays, the line under it counts its time, a key waits with a word and quits
// alone, and a second long verb is refused in words, never run beside it; it
// runs once the first ends.
func TestASecondLongVerbWaitsForTheFirst(t *testing.T) {
	release := holdVerb(t)
	a := newApp(t, 100, 30)
	a.exec("hold")
	if a.busy != "hold" {
		t.Fatalf("hold ran in front: busy %q", a.busy)
	}
	press(a, terminal.KeyNone, 0)
	if scr := screenOf(a); !strings.Contains(scr, "the mix · stopped") || !strings.Contains(scr, "0.0s  > hold") || !strings.Contains(scr, ": the log") {
		t.Errorf("the frame while it runs:\n%s", scr)
	}
	press(a, terminal.KeyRune, 'c')
	if !strings.HasSuffix(logOf(a), "hold is running: only the keys below work until it ends") {
		t.Errorf("a key while it runs:\n%s", logOf(a))
	}
	if err := a.execQ("hold"); err == nil || err.Error() != "hold waits: hold is running, and one runs at a time" {
		t.Errorf("a second long verb: %v", err)
	}
	release <- struct{}{}
	settle(t, a)
	a.exec("hold")
	if a.busy != "hold" {
		t.Errorf("hold did not run after the first: busy %q", a.busy)
	}
	release <- struct{}{}
	settle(t, a)
}

// stopVerb is a long verb, hold, that Esc can stop: it says a line and runs
// until the channel ends it or a stop does, which keeps nothing of it
func stopVerb(t *testing.T) chan struct{} {
	release := make(chan struct{})
	testVerb(t, "hold", func(s *Session, _ []string) error {
		fmt.Fprintln(s.out, "hold: generation 1")
		select {
		case <-release:
			return nil
		case <-s.stopCtx().Done():
			return stoppedAs("hold", s.stopped(), "nothing of it kept")
		}
	})
	stopVerbs["hold"] = true
	t.Cleanup(func() { delete(stopVerbs, "hold") })
	return release
}

// TestEscAsksToStopARunningVerbAndEnterStopsIt: Esc over a verb that can stop
// asks on the line, Esc again lets it run on, and Enter stops it at its next
// step; its words on the stop reach the log as they are, not as an error, and
// the session's stop goes with it.
func TestEscAsksToStopARunningVerbAndEnterStopsIt(t *testing.T) {
	stopVerb(t)
	a := newApp(t, 100, 30)
	a.exec("hold")
	press(a, terminal.KeyEscape, 0)
	if scr := screenOf(a); !a.stopAsk || !strings.Contains(scr, "stop hold? · enter stops it at its next step · esc lets it run on") || !strings.Contains(scr, "enter stop hold") {
		t.Errorf("esc over hold:\n%s", scr)
	}
	press(a, terminal.KeyEscape, 0)
	if scr := screenOf(a); a.stopAsk || a.busy != "hold" || !strings.Contains(scr, "> hold") || !strings.Contains(scr, "esc stop hold") {
		t.Errorf("esc again:\n%s", scr)
	}
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyEnter, 0)
	if scr := screenOf(a); !strings.Contains(scr, "stopping hold at its next step") || strings.Contains(scr, "esc stop") {
		t.Errorf("enter on the question:\n%s", scr)
	}
	settle(t, a)
	if log := logOf(a); !strings.HasSuffix(log, "hold stopped: nothing of it kept") || strings.Contains(log, "error:") || a.s.halt.ctx != nil {
		t.Errorf("hold stopped, its stop left armed %v:\n%s", a.s.halt.ctx != nil, log)
	}
}

// TestEscOverAVerbThatCantStopSaysItRunsToItsEnd: Esc over a long verb that
// can't stop part way asks nothing and says so, and its keys name no Esc.
func TestEscOverAVerbThatCantStopSaysItRunsToItsEnd(t *testing.T) {
	release := holdVerb(t)
	a := newApp(t, 100, 30)
	a.exec("hold")
	press(a, terminal.KeyEscape, 0)
	if scr := screenOf(a); a.stopAsk || strings.Contains(scr, "esc stop") || !strings.HasSuffix(logOf(a), "hold can't stop part way: it runs to its end (^Q quits)") {
		t.Errorf("esc over hold, which can't stop:\n%s\n%s", scr, logOf(a))
	}
	release <- struct{}{}
	settle(t, a)
}

// TestAStopThatCameTooLateSaysWhatItMadeStands: a verb that ends on its own
// after Enter asked it to stop says that what it made stands.
func TestAStopThatCameTooLateSaysWhatItMadeStands(t *testing.T) {
	release := holdVerb(t)
	stopVerbs["hold"] = true
	t.Cleanup(func() { delete(stopVerbs, "hold") })
	a := newApp(t, 100, 30)
	a.exec("hold")
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyEnter, 0)
	release <- struct{}{}
	settle(t, a)
	if log := logOf(a); !strings.HasSuffix(log, "hold ended before the stop reached it: what it made stands") {
		t.Errorf("hold ended past its stop:\n%s", log)
	}
}

// TestColonShowsTheLogWhileAVerbRuns: : over a running verb shows the log over
// the body, its lines as they come, and : again or Esc, which stops nothing then,
// takes it away, the frame the verb found back under it.
func TestColonShowsTheLogWhileAVerbRuns(t *testing.T) {
	release := holdVerb(t)
	a := newApp(t, 100, 30)
	a.exec("hold")
	for _, away := range []terminal.Event{{Key: terminal.KeyRune, Rune: ':'}, {Key: terminal.KeyEscape}} {
		press(a, terminal.KeyRune, ':')
		fmt.Fprintln(a.log, "hold: a line as it goes")
		press(a, terminal.KeyNone, 0)
		if scr := screenOf(a); a.mode != modeCommand || strings.Contains(scr, "the mix · stopped") || !strings.Contains(scr, "hold: a line as it goes") || !strings.Contains(scr, "esc the screen") {
			t.Errorf(": while hold runs:\n%s", scr)
		}
		press(a, away.Key, away.Rune)
		if scr := screenOf(a); a.mode != modeNormal || a.stopAsk || !strings.Contains(scr, "the mix · stopped") || !strings.Contains(scr, ": the log") {
			t.Errorf("%v over it:\n%s", away, scr)
		}
	}
	release <- struct{}{}
	settle(t, a)
}

// TestARipBeingMadeShowsOnTheRowOfRips: a rip takes the keys to Rip as it
// starts, its name on the row of rips, open until it stands, and under the row
// where it is ripped from and that Esc stops it; once it stands it is filled.
func TestARipBeingMadeShowsOnTheRowOfRips(t *testing.T) {
	wav := filepath.Join(t.TempDir(), "loop.wav")
	writeWAV(t, wav, thumpLoop())
	a := newApp(t, 100, 30)
	a.exec("rip " + quotePath(wav) + " loop")
	if scr := screenOf(a); a.view != viewRip || !strings.Contains(scr, "rips  › loop ○") || !strings.Contains(scr, "loop · being ripped from loop.wav") || !strings.Contains(scr, "esc stops it, and nothing of it is kept") {
		t.Errorf("a rip as it starts, in view %d:\n%s", a.view, scr)
	}
	settle(t, a)
	if scr := screenOf(a); a.s.rips["loop"] == nil || !strings.Contains(scr, "loop ●") {
		t.Errorf("the rip once it stands:\n%s", scr)
	}
}

// TestAStoppedRipKeepsNothing: Enter on Esc's question over a rip ends it at
// once, its hearing left to run out unseen: no rip, no pattern, the lead as it
// was, and the keys back where they were as it started.
func TestAStoppedRipKeepsNothing(t *testing.T) {
	wav := filepath.Join(t.TempDir(), "loop.wav")
	writeWAV(t, wav, thumpLoop())
	a := newApp(t, 100, 30)
	lead := a.s.lead
	a.exec("rip " + quotePath(wav) + " loop lead high")
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyEnter, 0)
	settle(t, a)
	if log := logOf(a); !strings.HasSuffix(log, "rip stopped: nothing of it kept, and its hearing runs out unseen") {
		t.Errorf("the rip stopped:\n%s", log)
	}
	if a.s.rips["loop"] != nil || a.s.pats.has("loop_beat_1") || a.s.lead != lead || a.view != viewList {
		t.Errorf("a stopped rip kept: rip %v, a pattern %v, lead %v for %v, view %d", a.s.rips["loop"] != nil, a.s.pats.has("loop_beat_1"), a.s.lead, lead, a.view)
	}
}

// TestAStoppedScriptRunsNoLineAfterTheOneRunning: Enter on Esc's question over
// run lets the line running end and runs none after it, those before standing.
func TestAStoppedScriptRunsNoLineAfterTheOneRunning(t *testing.T) {
	slab := filepath.Join(t.TempDir(), "three.slab")
	writeFile(t, slab, "new pattern before\nwait 300\nnew pattern after\n")
	a := newApp(t, 100, 30)
	a.exec("run " + quotePath(slab))
	waitFor(t, func() bool { return strings.Contains(logOf(a), `created pattern "before"`) }, "the script's first line never ran")
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyEnter, 0)
	settle(t, a)
	if log := logOf(a); !strings.Contains(log, "run stopped: line 3 and after not run, the lines before it stand") || !a.s.pats.has("before") || a.s.pats.has("after") {
		t.Errorf("run stopped: before %v, after %v\n%s", a.s.pats.has("before"), a.s.pats.has("after"), log)
	}
}

// TestAStoppedFitLeavesTheVoicesAsTheyWere: Enter on Esc's question over fit
// ends its search within a generation and puts every line's voice back.
func TestAStoppedFitLeavesTheVoicesAsTheyWere(t *testing.T) {
	wav := filepath.Join(t.TempDir(), "loop.wav")
	writeWAV(t, wav, thumpLoop())
	a := newApp(t, 100, 30)
	ripIn(t, a, wav, "loop")
	rp := a.s.rips["loop"]
	var was []*audio.VoiceDef
	for _, line := range ripLines(rp.rip) {
		was = append(was, *line.voice)
	}
	a.exec("fit loop")
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyEnter, 0)
	settle(t, a)
	if log := logOf(a); !strings.HasSuffix(log, "fit stopped: the voices stay as they were") || rp.voices == "fitted" {
		t.Errorf("fit stopped, its voices %q:\n%s", rp.voices, log)
	}
	for reg, line := range ripLines(rp.rip) {
		if *line.voice != was[reg] {
			t.Errorf("line %d's voice changed under a stopped fit", reg)
		}
	}
}

// stallEar hears as its front end does once let: each hearing says it began and
// waits, as a long recording's would, until let is closed
type stallEar struct {
	audio.RipLiveFrontEnd
	began chan struct{}
	let   chan struct{}
}

func (e stallEar) Hear(x []float64, rate int, p audio.RipParams) (*audio.RipFrames, error) {
	e.began <- struct{}{}
	<-e.let
	return e.RipLiveFrontEnd.Hear(x, rate, p)
}

// stall puts a stallEar in the session's ear, the hearings begun on the channel
func stall(t *testing.T, s *Session) <-chan struct{} {
	e := stallEar{s.harness, make(chan struct{}, 8), make(chan struct{})}
	s.harness = e
	t.Cleanup(func() { close(e.let) })
	return e.began
}

// stopAt runs line behind the screen and stops it, by Esc and Enter, once its
// hearing of number n has begun
func stopAt(t *testing.T, a *tuiApp, began <-chan struct{}, n int, line string) {
	t.Helper()
	a.exec(line)
	for range n {
		<-began
	}
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyEnter, 0)
	settle(t, a)
}

// shortTake writes a recording of two bars, near the shortest a rip takes
func shortTake(t *testing.T, s *Session, file string) {
	t.Helper()
	loops, err := s.corpus(tuneOptions{loops: 1, bars: 2, seed: 1, tempos: []int{110}, steady: true})
	if err != nil {
		t.Fatal(err)
	}
	writeWAV(t, file, loops[0].audio)
}

// TestAStoppedCompressKeepsTheSongOrNothing: a compress stopped before it wrote
// its song leaves the documents as they were, and one stopped as the song is
// scored leaves the song standing, the rip's own, and says it is not scored.
func TestAStoppedCompressKeepsTheSongOrNothing(t *testing.T) {
	wav := filepath.Join(t.TempDir(), "take.wav")
	a := newApp(t, 100, 30)
	shortTake(t, a.s, wav)
	ripIn(t, a, wav, "take")
	was := slices.Clone(a.s.pats.order)
	a.s.armStop()
	a.s.askStop()
	err := Execute(a.s, "compress take")
	a.s.dropStop()
	if !errors.Is(err, errStopped) || err.Error() != "compress stopped: the patterns and the song stay as they were" || !slices.Equal(a.s.pats.order, was) || a.s.songs.has("take") {
		t.Errorf("a compress stopped before its song: %v, a song %v, patterns %v for %v", err, a.s.songs.has("take"), a.s.pats.order, was)
	}
	stopAt(t, a, stall(t, a.s), 1, "compress take")
	if log := logOf(a); !strings.HasSuffix(log, "compress stopped: the song take stands, not scored against the recording") || !a.s.songs.has("take") || !a.s.rips["take"].compress || a.s.ripFrom("take") != wav {
		t.Errorf("a compress stopped as it is scored: a song %v of %q, the rip's own %v:\n%s", a.s.songs.has("take"), a.s.ripFrom("take"), a.s.rips["take"].compress, log)
	}
}

// TestAStoppedRenderWritesNothing: a verb that renders or lists, stopped, writes
// no file and lists nothing, and says so.
func TestAStoppedRenderWritesNothing(t *testing.T) {
	dir := t.TempDir()
	wav, mid, notes := filepath.Join(dir, "take.wav"), filepath.Join(dir, "tune.mid"), filepath.Join(dir, "nsynth")
	a := newApp(t, 100, 30)
	shortTake(t, a.s, wav)
	ripIn(t, a, wav, "take")
	scoreFile(t, mid)
	if err := os.Mkdir(notes, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range sampledPlayers {
		if err := writeNSynth(notes, name, 0.5, 24, 108, 12); err != nil {
			t.Fatal(err)
		}
	}
	for _, line := range []string{"merge " + mid + " tune", "slot 0 beat_basic"} {
		if err := Execute(a.s, line); err != nil {
			t.Fatal(err)
		}
	}
	out := filepath.Join(dir, "out.wav")
	for _, c := range []struct{ line, says string }{
		{"render " + out, "render stopped: nothing written"},
		{"song tune " + out, "song stopped: nothing written"},
		{"notes take " + out + " sampled " + notes, "notes stopped: nothing written"},
		{"notes take", "notes stopped: none listed"},
		{"hear take notes sampled " + notes, "hear stopped: none of the notes played, and what sounds plays on"},
	} {
		n := len(a.log.Lines())
		a.s.armStop()
		a.s.askStop()
		err := Execute(a.s, c.line)
		a.s.dropStop()
		if err == nil || !errors.Is(err, errStopped) || err.Error() != c.says {
			t.Errorf("%s stopped: %v, want %q", c.line, err, c.says)
		}
		if _, err := os.Stat(out); err == nil || len(a.log.Lines()) != n {
			t.Errorf("%s stopped left a file %v and said:\n%s", c.line, err == nil, strings.Join(a.log.Lines()[n:], "\n"))
			os.Remove(out)
		}
		if verb := strings.Fields(c.line)[0]; !stopVerbs[verb] {
			t.Errorf("esc over %s asks nothing", verb)
		}
	}
}

// TestStoppedFitsKeepTheLoopsDone: fits stopped in a loop writes no row of it,
// says how many loops' rows stand, and the same line goes on after them.
func TestStoppedFitsKeepTheLoopsDone(t *testing.T) {
	dir := t.TempDir()
	corpus, rows := filepath.Join(dir, "corpus"), filepath.Join(dir, "rows")
	a := newApp(t, 100, 30)
	if err := Execute(a.s, "corpus "+corpus+" 2 2"); err != nil {
		t.Fatal(err)
	}
	sum, err := fileSum(filepath.Join(corpus, "loop_000.wav"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(rows, 0o755); err != nil {
		t.Fatal(err)
	}
	writeFile(t, filepath.Join(rows, sum[:16]+".json"), "[]") // the first loop done
	stopAt(t, a, stall(t, a.s), 1, "fits "+rows+" from "+corpus)
	files, _ := filepath.Glob(filepath.Join(rows, "*"))
	if log := logOf(a); !strings.HasSuffix(log, "fits stopped: the rows of 1 loop stand in "+rows+", and the same line goes on after them") || len(files) != 2 {
		t.Errorf("fits stopped in its second loop left %d files:\n%s", len(files), log)
	}
}

// TestAVerbUnderAStopNobodyAsksWritesTheSameBytes: a screen arms a stop over
// every long verb; asked by nobody, the verb says and writes what it does in a
// script, byte for byte.
func TestAVerbUnderAStopNobodyAsksWritesTheSameBytes(t *testing.T) {
	dir := t.TempDir()
	notes := filepath.Join(dir, "nsynth")
	if err := os.Mkdir(notes, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range sampledPlayers {
		if err := writeNSynth(notes, name, 0.5, 24, 108, 12); err != nil {
			t.Fatal(err)
		}
	}
	run := func(at string, armed bool) map[string]string {
		var out bytes.Buffer
		s := newTestSession(t, &out)
		defer teardown(t, s)
		here := filepath.Join(dir, at)
		if err := os.Mkdir(here, 0o755); err != nil {
			t.Fatal(err)
		}
		shortTake(t, s, filepath.Join(here, "take.wav"))
		slab := filepath.Join(here, "all.slab")
		writeFile(t, slab, `rip take.wav take
notes take
notes take heard.wav sampled ../nsynth
compress take
song take song.wav
song take bass.wav bass
song take score
slot 0 take_beat_1
render slots.wav 1
save pattern take.toml
save sound sounds.toml
`)
		if armed {
			s.armStop()
			defer s.dropStop()
		}
		if err := RunScriptFile(s, slab); err != nil {
			t.Fatalf("%v\n%s", err, out.String())
		}
		got := map[string]string{"said": strings.ReplaceAll(out.String(), here, "")}
		files, _ := filepath.Glob(filepath.Join(here, "*"))
		for _, f := range files {
			data, err := os.ReadFile(f)
			if err != nil {
				t.Fatal(err)
			}
			got[filepath.Base(f)] = strings.ReplaceAll(string(data), here, "")
		}
		return got
	}
	plain, armed := run("plain", false), run("armed", true)
	if len(plain) != 9 || len(armed) != len(plain) {
		t.Fatalf("the script wrote %d and %d files", len(plain), len(armed))
	}
	for name, want := range plain {
		if armed[name] != want {
			t.Errorf("%s differs under a stop nobody asks: %d bytes for %d", name, len(armed[name]), len(want))
		}
	}
}

// TestQuitAsksOnceOverARunningVerbOrUnsavedWork: ^Q over a long verb running,
// over a rip's patterns unsaved, or both, says what it would cut short or lose,
// and a second ^Q quits; a verb that ends between them has ^Q ask again.
func TestQuitAsksOnceOverARunningVerbOrUnsavedWork(t *testing.T) {
	release := holdVerb(t)
	a := newApp(t, 100, 30)
	a.exec("hold")
	press(a, terminal.KeyCtrlQ, 0)
	if a.quit || !strings.HasSuffix(logOf(a), "hold is still running: quit again cuts it short where it is") {
		t.Errorf("^Q over a running verb: quit %v\n%s", a.quit, logOf(a))
	}
	press(a, terminal.KeyCtrlQ, 0)
	if !a.quit {
		t.Error("a second ^Q did not quit")
	}
	release <- struct{}{}
	waitFor(t, func() bool { return len(a.busyDone) == 1 }, "hold never ended")

	b := newApp(t, 100, 30)
	b.s.rips["loop"] = &ripped{rip: synthRip(2, nil), file: "loop.wav"}
	if err := Execute(b.s, "new pattern loop_beat_1"); err != nil {
		t.Fatal(err)
	}
	press(b, terminal.KeyCtrlQ, 0)
	if b.quit || !strings.Contains(logOf(b), "the pattern document (loop's patterns among them) — ^S saves") {
		t.Errorf("^Q over a rip unsaved: quit %v\n%s", b.quit, logOf(b))
	}
	press(b, terminal.KeyCtrlQ, 0)
	if !b.quit {
		t.Error("a second ^Q did not quit")
	}

	c := newApp(t, 100, 30)
	if err := Execute(c.s, "new pattern mine"); err != nil {
		t.Fatal(err)
	}
	c.exec("hold")
	press(c, terminal.KeyCtrlQ, 0)
	if c.quit || !strings.HasSuffix(logOf(c), "hold is still running: quit again cuts it short where it is, and leaves unwritten the pattern document's changes, songs included") {
		t.Errorf("^Q over a running verb and unsaved work: quit %v\n%s", c.quit, logOf(c))
	}
	release <- struct{}{}
	settle(t, c)
	press(c, terminal.KeyCtrlQ, 0)
	if c.quit || !strings.Contains(c.log.Lines()[len(c.log.Lines())-1], "unsaved changes in the pattern document") {
		t.Errorf("^Q after the verb ended: quit %v\n%s", c.quit, logOf(c))
	}
	press(c, terminal.KeyCtrlQ, 0)
	if !c.quit {
		t.Error("a second ^Q did not quit")
	}
}

// hostTerm is the terminal an in-process host hands RunTUI: the host's events
// in, the frames nowhere
type hostTerm struct {
	frameTerm
	ev chan terminal.Event
}

func (hostTerm) Init() error                   { return nil }
func (hostTerm) Fini()                         {}
func (hostTerm) Size() (int, int)              { return 100, 30 }
func (hostTerm) ColorMode() terminal.ColorMode { return terminal.ColorModeTrueColor }
func (h hostTerm) PollEvent() terminal.Event   { return <-h.ev }
func (h hostTerm) PostEvent(e terminal.Event) {
	select {
	case h.ev <- e:
	default:
	}
}

// TestAClosedScreenLeavesARunningVerbToTheHost: a host's EventClosed, or input
// that ends as a hung-up terminal's does, closes the screen at once though a
// long verb runs; the session names the verb, Wait waits for its end, the log
// says what the screen left, and what is unwritten is said as the verb started
// until it ends, what it wrote only then: the session is the verb's meanwhile.
func TestAClosedScreenLeavesARunningVerbToTheHost(t *testing.T) {
	release := make(chan struct{})
	testVerb(t, "hold", func(s *Session, _ []string) error {
		s.rips["late"] = &ripped{rip: synthRip(1, nil), file: "late.wav"}
		<-release
		return nil
	})
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	for _, c := range []struct {
		end  terminal.Event
		says string
	}{
		{terminal.Event{Type: terminal.EventClosed}, "hold was running as the screen closed: a process that exits now cuts it short"},
		{terminal.Event{Type: terminal.EventError, Err: io.EOF}, "input ended (EOF): the screen closes"},
	} {
		lb := NewLogBuffer(100)
		h := hostTerm{ev: make(chan terminal.Event, 64)}
		ran := make(chan error, 1)
		go func() { ran <- RunTUI(s, lb, h) }()
		h.ev <- terminal.Event{Type: terminal.EventKey, Key: terminal.KeyRune, Rune: ':'}
		for _, r := range "hold" {
			h.ev <- terminal.Event{Type: terminal.EventKey, Key: terminal.KeyRune, Rune: r}
		}
		h.ev <- terminal.Event{Type: terminal.EventKey, Key: terminal.KeyEnter}
		h.ev <- c.end
		select {
		case err := <-ran:
			if err != nil {
				t.Fatal(err)
			}
		case <-time.After(10 * time.Second):
			t.Fatalf("RunTUI did not return on %v", c.end.Type)
		}
		said := strings.Join(lb.Lines(), "\n")
		if s.Running() != "hold" || !strings.Contains(said, c.says) || strings.Contains(said+s.Unkept(), "late") {
			t.Errorf("closed on %v: running %q, unkept %q, said:\n%s", c.end.Type, s.Running(), s.Unkept(), said)
		}
		release <- struct{}{}
		s.Wait()
		if s.Running() != "" || !strings.Contains(s.Unkept(), "what rip heard of late") {
			t.Errorf("Wait returned with %q running, %q unkept", s.Running(), s.Unkept())
		}
		delete(s.rips, "late")
	}
}

// TestAnEarlierSessionsRipIsShownAndRippedAgainInItsPlace: after a restart, tab
// on a rip's pattern shows what is kept of the rip and the recording its song was
// ripped from, the keys that need it ripped again say so, and 0 then enter
// twice rips the recording again in its patterns' place; a recording gone since
// is said gone.
func TestAnEarlierSessionsRipIsShownAndRippedAgainInItsPlace(t *testing.T) {
	dir := t.TempDir()
	wav, doc := filepath.Join(dir, "loop.wav"), filepath.Join(dir, "music.toml")
	writeWAV(t, wav, thumpLoop())
	a := newApp(t, 100, 30)
	if err := Execute(a.s, "new pattern loop_beat_1"); err != nil {
		t.Fatal(err)
	}
	a.s.songs.put(&audio.SongDef{Name: "loop", Desc: ripDesc + wav, BPM: 120, Root: audio.DefaultRootNote, Scale: "phrygian", Bars: [][]string{{"loop_beat_1", "", "", ""}}}, true)
	if err := Execute(a.s, "save pattern "+doc); err != nil {
		t.Fatal(err)
	}
	reopen := func() *tuiApp {
		b := newApp(t, 240, 30)
		if err := Execute(b.s, "load pattern "+doc); err != nil {
			t.Fatal(err)
		}
		b.kind = kindPattern
		if !b.cursorTo("loop_beat_1") {
			t.Fatal("no loop_beat_1 in the saved document")
		}
		press(b, terminal.KeyTab, 0)
		return b
	}
	b := reopen()
	if scr := screenOf(b); b.view != viewRip || !strings.Contains(scr, "loop · ripped in an earlier session") || !strings.Contains(scr, "0 rips it again in its place, and then its rows and the other keys are back") ||
		!strings.Contains(scr, "it was ripped from "+wav) {
		t.Fatalf("tab after a restart: view %d\n%s", b.view, scr)
	}
	press(b, terminal.KeyRune, 'r')
	if !strings.HasSuffix(logOf(b), "loop was ripped in an earlier session: 0 rips it again, and then the keys work") {
		t.Errorf("r on an earlier session's rip:\n%s", logOf(b))
	}
	press(b, terminal.KeyRune, '0')
	if b.mode != modePrompt || !strings.HasPrefix(b.promptLabel, "rip loop.wav (") || !strings.HasSuffix(b.promptLabel, ") again as: ") || b.editField.Value() != "loop" {
		t.Fatalf("0 after a restart asked %q on %q", b.promptLabel, b.editField.Value())
	}
	press(b, terminal.KeyEnter, 0)
	if b.busy != "" || !strings.Contains(rowOf(b, lineRow), "loop's patterns are of no rip of this session · enter rips in their place · esc keeps them") {
		t.Fatalf("enter over an earlier session's patterns: busy %q, asked %q", b.busy, b.promptLabel)
	}
	press(b, terminal.KeyEnter, 0)
	if b.busy != "rip "+wav+" loop again" {
		t.Fatalf("enter again ran %q", b.busy)
	}
	settle(t, b)
	if b.s.rips["loop"] == nil || b.view != viewRip || !b.s.pats.has("loop_beat_1") {
		t.Fatalf("ripped again in place: view %d\n%s", b.view, logOf(b))
	}
	os.Remove(wav)
	if scr := screenOf(reopen()); !strings.Contains(scr, "it was ripped from "+wav+", which is gone: ^O picks the recording, and enter there rips it") {
		t.Errorf("a recording gone since:\n%s", scr)
	}
}

// TestHearingSaysWhyItCannot: hear says once how a recording of another rate or
// more channels plays, and in words why it cannot hear: from past the end, no
// song made, the sound muted, no recorded notes in the root, no audio device.
func TestHearingSaysWhyItCannot(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	s.rips["wide"] = &ripped{rip: synthRip(4, []string{"melody"}), x: make([]float64, 8*22050), rate: 22050, channels: 2, file: "wide.wav"}
	runOrFatal(t, s, &out, "hear wide recording from 1\nhear wide recording from 2\nhear stop\n")
	if n := strings.Count(out.String(), "wide.wav is 2 channel(s) at 22050 Hz: it plays as one channel at 44100 Hz, the channels mixed as rip hears them"); n != 1 {
		t.Errorf("said %d times how it plays:\n%s", n, out.String())
	}
	sampled := t.TempDir()
	cases := []struct{ line, says string }{
		{"hear wide recording from 8", "from 8.0s: past wide's end at 8.0s"},
		{"hear wide song", `"wide": no song made of this rip (compress wide makes one)`},
		{"hear wide notes", "no folder of recorded notes: no root holds a sampled folder (hear wide notes sampled <dir> names one)"},
		{"mute sfx", ""},
		{"hear wide recording", "hear wide: dropped (silent mode, muted, paused, or queue full)"},
		{"mute none", ""},
	}
	for _, c := range cases {
		if err := Execute(s, c.line); c.says == "" && err != nil || c.says != "" && (err == nil || err.Error() != c.says) {
			t.Errorf("%s: %v, want %q", c.line, err, c.says)
		}
	}
	s.files.ripTarget = filepath.Join(t.TempDir(), ripFile)
	if err := Execute(s, "hear wide notes"); err == nil || !strings.HasPrefix(err.Error(), "no folder of recorded notes: "+filepath.Join(filepath.Dir(s.files.ripTarget), "sampled")+" is not there") {
		t.Errorf("a root with no sampled folder: %v", err)
	}
	s.songs.put(&audio.SongDef{Name: "wide", BPM: 120, Root: audio.DefaultRootNote, Scale: "phrygian", Bars: [][]string{{"", "", "", ""}}}, true)
	s.rips["wide"].compress = true
	runOrFatal(t, s, &out, "mute music\n")
	if err := Execute(s, "hear wide song"); err == nil || err.Error() != "music is muted: mute none first" {
		t.Errorf("hear wide song, the music muted: %v", err)
	}
	runOrFatal(t, s, &out, "mute none\n")
	s.startErr = errors.New("no backend took the stream")
	defer func() { s.startErr = nil }()
	for _, c := range []struct{ line, says string }{
		{"hear wide recording", "no audio device to hear wide.wav on: no backend took the stream"},
		{"hear wide song", "no audio device: song wide <file.wav> renders it instead"},
		{"hear wide notes sampled " + sampled, "no audio device: notes wide <file.wav> sampled " + sampled + " writes them instead"},
	} {
		if err := Execute(s, c.line); err == nil || err.Error() != c.says {
			t.Errorf("%s with no device: %v, want %q", c.line, err, c.says)
		}
	}
}

// TestSpacePlaysARipFromTheCursorAndStopsIt: Space on a rip plays it from the
// cursor, its recording until r s n hear something else, which Space plays
// after, and Space while it sounds stops it; the rip's line and the keys say
// which. On the row of rips Space plays the cursor's from its start.
func TestSpacePlaysARipFromTheCursorAndStopsIt(t *testing.T) {
	a := newApp(t, 100, 30)
	s := a.s
	s.rips["wide"] = &ripped{rip: synthRip(4, []string{"melody"}), x: make([]float64, 8*22050), rate: 22050, channels: 2, file: "wide.wav"}
	s.songs.put(&audio.SongDef{Name: "wide", BPM: 120, Root: audio.DefaultRootNote, Scale: "phrygian", Bars: [][]string{{"", "", "", ""}, {"", "", "", ""}}}, true)
	s.rips["wide"].compress = true
	press(a, terminal.KeyTab, 0) // on the rip's song the list opens on, so into the rip
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyRune, ' ')
	if scr := screenOf(a); a.ripOpen || !s.sounding() || !strings.Contains(logOf(a), "hearing wide's recording from 0.0s") || !strings.Contains(scr, "space stop") {
		t.Fatalf("space on the row: sounding %v\n%s", s.sounding(), scr)
	}
	press(a, terminal.KeyRune, ' ')
	if scr := screenOf(a); s.sounding() || !strings.HasSuffix(logOf(a), "hear: stopped") || !strings.Contains(scr, "space play") {
		t.Fatalf("space while it sounds: sounding %v\n%s", s.sounding(), scr)
	}
	press(a, terminal.KeyEnter, 0)
	typeIn(a, "]")
	if scr := screenOf(a); !strings.Contains(scr, " space recording · step ") {
		t.Fatalf("the rip's border must say what space plays:\n%s", scr)
	}
	from := fmt.Sprintf("from %.1fs", axisOf(s.rips["wide"].rip).at(float64(a.rv.at)))
	press(a, terminal.KeyRune, ' ')
	if !s.sounding() || !strings.Contains(logOf(a), "hearing wide's recording "+from) {
		t.Fatalf("space in the rip: want the recording %s, sounding %v:\n%s", from, s.sounding(), logOf(a))
	}
	press(a, terminal.KeyRune, ' ')
	if s.sounding() || !strings.HasSuffix(logOf(a), "hear: stopped") {
		t.Fatalf("space while the recording sounds: sounding %v:\n%s", s.sounding(), logOf(a))
	}
	press(a, terminal.KeyRune, 's')
	if scr := screenOf(a); s.song == nil || !strings.Contains(scr, " space song · step ") || !strings.Contains(scr, "space stop") {
		t.Fatalf("s: want the song playing and space named for it:\n%s", scr)
	}
	press(a, terminal.KeyRune, ' ')
	if s.song != nil || s.sounding() {
		t.Fatalf("space while the song plays: sounding %v:\n%s", s.sounding(), logOf(a))
	}
	press(a, terminal.KeyRune, ' ')
	if s.song == nil || !strings.Contains(logOf(a), "playing wide from bar 2: ") {
		t.Fatalf("space after s: want the song from the cursor's bar:\n%s", logOf(a))
	}
	press(a, terminal.KeyRune, ' ')
	press(a, terminal.KeyRune, 'r')
	heard := strings.Count(logOf(a), "hearing wide's recording ")
	s.heardTo = time.Now().Add(-time.Second) // the span has run out
	press(a, terminal.KeyRune, ' ')
	if !s.sounding() || strings.Count(logOf(a), "hearing wide's recording ") != heard+1 {
		t.Fatalf("space once the span has run out must play it again:\n%s", logOf(a))
	}
}

// TestTheRipViewWalksWhatRipHeard: a rip opens on its bars, a lane a line and a
// drum under a bar ruler; the cursor moves by cells, bars and the ends at each
// zoom, which - widens and = narrows as far as each goes, and r s n hear by
// turns from its time through hear; esc goes to its rows, then the row of rips,
// and enter in again, tab to the rip's patterns and back, and ? gives the keys.
func TestTheRipViewWalksWhatRipHeard(t *testing.T) {
	wav := filepath.Join(t.TempDir(), "loop.wav")
	writeWAV(t, wav, thumpLoop())
	a := newApp(t, 100, 30)
	press(a, terminal.KeyTab, 0)
	if scr := screenOf(a); a.view != viewRip || a.ripOpen || !strings.Contains(scr, "rips  › "+ripPlus) || !strings.Contains(scr, "enter picks a recording or a score to rip, in the files") {
		t.Errorf("tab with no rip: view %d\n%s", a.view, scr)
	}
	press(a, terminal.KeyTab, 0)
	if a.view != viewList {
		t.Errorf("tab again: view %d", a.view)
	}
	ripIn(t, a, wav, "loop")
	if scr := screenOf(a); !strings.Contains(scr, "loop.wav · 120 bpm 4/4") || !strings.Contains(scr, " › bars ") || !strings.Contains(scr, "     melody ") || !strings.Contains(scr, "▲ 1.1.1 · ") || !strings.Contains(scr, " space recording · step ") {
		t.Errorf("the rip's view:\n%s", scr)
	}
	lo, hi := a.rv.lo, a.rv.hi
	for _, c := range []struct {
		keys string
		zoom string
		at   int
	}{
		{"l", "step", 1}, {"]", "step", 16}, {"h", "step", 15}, {"[", "step", 0}, {"=", "step", 0}, {"-", "beat", 0}, {"l", "beat", 4},
		{"-", "bar", 0}, {"l", "bar", 16}, {"-", "bar", 16}, {"G", "bar", (hi - 1) / 16 * 16}, {"g", "bar", lo}, {"=", "beat", lo}, {"+", "step", lo},
	} {
		typeIn(a, c.keys)
		if a.rv.at != c.at || ripZooms[a.rv.zoom] != c.zoom {
			t.Errorf("%s: the cursor at %d by the %s, want %d by the %s", c.keys, a.rv.at, ripZooms[a.rv.zoom], c.at, c.zoom)
		}
	}
	press(a, terminal.KeyRight, 0)
	press(a, terminal.KeyEnd, 0)
	press(a, terminal.KeyLeft, 0)
	if want := hi - 2; a.rv.at != want {
		t.Errorf("→ End ←: the cursor at %d, want %d", a.rv.at, want)
	}
	press(a, terminal.KeyHome, 0)
	typeIn(a, "]l")
	from := fmt.Sprintf("from %.1fs", axisOf(a.s.rips["loop"].rip).at(float64(a.rv.at)))
	press(a, terminal.KeyRune, 'r')
	if !strings.Contains(logOf(a), "hearing loop's recording "+from) {
		t.Errorf("r from the cursor %s:\n%s", from, logOf(a))
	}
	press(a, terminal.KeyRune, 's')
	if !strings.HasSuffix(logOf(a), "loop has no song of its own yet: c compresses the rip into one, and then s plays it") || a.ripSource("loop", a.rv.src) != "recording" {
		t.Errorf("s with no song:\n%s", logOf(a))
	}
	starts(a, 'c')
	settle(t, a)
	if d, _ := a.s.songs.get("loop"); d == nil || d.Desc != ripDesc+wav {
		t.Fatalf("compress made no song saying what it was ripped from:\n%s", logOf(a))
	}
	press(a, terminal.KeyRune, 's')
	if a.s.song == nil || !strings.Contains(logOf(a), "playing loop from bar 2: ") {
		t.Errorf("s played no song from the cursor's bar:\n%s", logOf(a))
	}
	press(a, terminal.KeyRune, ' ')
	if a.s.song != nil || !strings.HasSuffix(logOf(a), "hear: stopped") {
		t.Errorf("space left the song running:\n%s", logOf(a))
	}
	press(a, terminal.KeyRune, '?')
	if !strings.Contains(screenOf(a), "rip it again at half, at double the tempo") {
		t.Errorf("? in the rip view:\n%s", screenOf(a))
	}
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyEscape, 0)
	if !a.ripOpen || a.rv.open {
		t.Fatalf("esc in the bars' lanes: a rip open %v, a row open %v", a.ripOpen, a.rv.open)
	}
	press(a, terminal.KeyEscape, 0)
	if scr := screenOf(a); a.view != viewRip || a.ripOpen || !strings.Contains(scr, "rips  › loop ●   "+ripPlus) || !strings.Contains(scr, "loop.wav · 120 bpm 4/4") {
		t.Fatalf("esc: view %d, a rip open %v\n%s", a.view, a.ripOpen, scr)
	}
	press(a, terminal.KeyEnter, 0)
	if !a.ripOpen || a.rv.name != "loop" {
		t.Fatalf("enter on loop in the row: a rip open %v on %q", a.ripOpen, a.rv.name)
	}
	press(a, terminal.KeyTab, 0)
	if a.view != viewList || !strings.HasPrefix(a.selName(), "loop_") {
		t.Fatalf("tab: view %d on %q", a.view, a.selName())
	}
	press(a, terminal.KeyTab, 0)
	if a.view != viewRip || !a.ripOpen || a.rv.name != "loop" {
		t.Errorf("tab on loop's pattern: view %d on %q", a.view, a.rv.name)
	}
}

// earlierRip leaves what an earlier session's rip leaves in the documents, a pattern in
// the group of its name
func earlierRip(t *testing.T, a *tuiApp, name string) {
	t.Helper()
	if err := Execute(a.s, "new pattern "+name+"_beat_1"); err != nil {
		t.Fatal(err)
	}
	d, _ := a.s.pats.get(name + "_beat_1")
	d.Groups = []string{name}
}

// TestTheRipsAreARowOverTheRipItsCursorIsOn: Rip's rips are one row over the
// rip its cursor is on, a rip of this session marked, an earlier session's not
// and offered no Space, and a plus last, where enter goes to the files; ← → and
// Home End move the cursor, Enter goes into the rip and Esc, out of its lanes,
// back to the row, and a row longer than the screen keeps the cursor's place.
func TestTheRipsAreARowOverTheRipItsCursorIsOn(t *testing.T) {
	a := newApp(t, 60, 16)
	a.s.rips["alpha"] = &ripped{rip: synthRip(2, []string{"melody"}), x: make([]float64, 500), rate: 100, channels: 1, file: "alpha.wav"}
	a.s.rips["bravo"] = &ripped{rip: synthRip(1, nil), file: "bravo.mid"}
	earlierRip(t, a, "early")
	row := func() string { return strings.TrimRight(strings.Split(screenOf(a), "\n")[1], " ") }
	press(a, terminal.KeyTab, 0)
	press(a, terminal.KeyEscape, 0)
	if scr := screenOf(a); a.ripOpen || a.rv.name != "early" || row() != " rips    alpha ●   bravo ● › early   + a recording or a sc…" ||
		!strings.Contains(scr, "enter goes into early, ripped in an earlier session") || strings.Contains(scr, "space play") {
		t.Fatalf("esc from early: in a rip %v, on %q\n%s", a.ripOpen, a.rv.name, scr)
	}
	press(a, terminal.KeyHome, 0)
	if scr := screenOf(a); a.rv.name != "alpha" || !strings.HasPrefix(row(), " rips  › alpha ●   bravo ●   early") ||
		!strings.Contains(scr, "alpha.wav · 120 bpm 4/4") || !strings.Contains(scr, "enter goes into alpha, to hear it and correct it") || !strings.Contains(scr, "space play") {
		t.Errorf("home: on %q\n%s", a.rv.name, scr)
	}
	press(a, terminal.KeyEnter, 0)
	press(a, terminal.KeyRight, 0)
	if !a.ripOpen || a.rv.name != "alpha" || a.rv.at != 1 {
		t.Errorf("enter and → on alpha: in a rip %v, on %q at step %d", a.ripOpen, a.rv.name, a.rv.at)
	}
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyRight, 0)
	if a.ripOpen || a.rv.name != "bravo" || !strings.Contains(row(), "› bravo ●") {
		t.Errorf("esc and →: in a rip %v, on %q: %s", a.ripOpen, a.rv.name, row())
	}
	press(a, terminal.KeyEnd, 0)
	if scr := screenOf(a); !a.ripNew || row() != " rips …  bravo ●   early › "+ripPlus || !strings.Contains(scr, "enter opens the files, in Synth.") ||
		!strings.Contains(scr, "enter picks a recording or a score to rip, in the files") {
		t.Errorf("end: on the plus %v\n%s", a.ripNew, scr)
	}
	press(a, terminal.KeyLeft, 0)
	if a.ripNew || a.rv.name != "early" {
		t.Errorf("← from the plus: on the plus %v, on %q", a.ripNew, a.rv.name)
	}
	press(a, terminal.KeyEnd, 0)
	press(a, terminal.KeyEnter, 0)
	if !a.files.open {
		t.Errorf("enter on the plus did not open the files:\n%s", screenOf(a))
	}
}

// TestTheRipViewFitsTheScreenItIsGiven: the view lays out on the smallest
// screen, gives way to the notice below it and comes back on a resize, scrolls
// more lanes than rows under the cursor, reaches a ten-minute rip's last bar
// on 80 columns, and cuts a long path's name in its middle, short of what
// Space plays at the line's end.
func TestTheRipViewFitsTheScreenItIsGiven(t *testing.T) {
	a := newApp(t, minW, minH)
	lines := []string{"melody", "under", "piano", "guitar", "strings", "brass", "reed", "pipe", "synth", "organ", "voice", "bell"}
	file := filepath.Join(t.TempDir(), strings.Repeat("a long name of a recording ", 5)+"end.wav")
	a.s.rips["many"] = &ripped{rip: synthRip(300, lines), x: make([]float64, 60050), rate: 100, channels: 1, file: file}
	a.openRip("many")
	a.render()
	scr := screenOf(a)
	if !strings.Contains(scr, "▲ 1.1.1 · 0.50s") || !strings.Contains(scr, "↓") || !strings.Contains(scr, "? keys") {
		t.Errorf("the view at %d×%d:\n%s", minW, minH, scr)
	}
	a.handle(terminal.Event{Type: terminal.EventResize, Width: minW - 1, Height: minH})
	a.render()
	if !strings.Contains(screenOf(a), fmt.Sprintf("stapes needs a terminal of at least %d×%d", minW, minH)) {
		t.Errorf("a screen too small:\n%s", screenOf(a))
	}
	a.handle(terminal.Event{Type: terminal.EventResize, Width: 80, Height: minH})
	a.render()
	for range len(lines) {
		press(a, terminal.KeyRune, 'j')
	}
	if scr := screenOf(a); a.rv.lane != len(lines) || !strings.Contains(scr, "kick") || !strings.Contains(scr, "↑") || !strings.Contains(scr, "kick, vel 0.80") {
		t.Errorf("the last lane under the cursor (lane %d):\n%s", a.rv.lane, scr)
	}
	press(a, terminal.KeyRune, 'G')
	if scr := screenOf(a); !strings.Contains(scr, "300") || !strings.Contains(scr, "300.4.4 · 10:00.38") {
		t.Errorf("the last step of 300 bars at 80 columns:\n%s", scr)
	}
	for _, row := range strings.Split(screenOf(a), "\n") {
		if strings.Contains(row, " bpm 4/4") && !(strings.HasPrefix(row, " a long name") && strings.Contains(row, "…") && strings.HasSuffix(strings.TrimRight(row, " "), "end.wav · 120 bpm 4/4  space recording · step")) {
			t.Errorf("a long path's line overruns the screen:\n%s", row)
		}
	}
}

// stagedRip is synthRip with what two of the decoders' stages did kept: the
// strikes started no note at a strike of A4 a beat in, and the path made A2
func stagedRip(bars int, lines []string) *audio.Rip {
	r := synthRip(bars, lines)
	r.Stages = []audio.RipChange{
		{Stage: audio.StageStrikes, Kind: audio.RipRefused, Why: audio.WhyAgain, Start: 1, End: 1, MIDI: 69},
		{Stage: audio.StagePath, Kind: audio.RipMade, Start: 0.5, End: 1, MIDI: 45},
	}
	return r
}

// takeIn opens in a new app of w by h a recording's rip, take, of two bars
func takeIn(t *testing.T, w, h int, lines ...string) *tuiApp {
	a := newApp(t, w, h)
	a.s.rips["take"] = &ripped{rip: stagedRip(2, lines), x: make([]float64, 500), rate: 100, channels: 1, file: "take.wav"}
	a.openRip("take")
	a.render()
	return a
}

// lacks reports each of want the screen does not hold
func lacks(t *testing.T, a *tuiApp, what string, want ...string) {
	t.Helper()
	scr := screenOf(a)
	for _, w := range want {
		if !strings.Contains(scr, w) {
			t.Errorf("%s: the screen lacks %q:\n%s", what, w, scr)
		}
	}
}

// TestARipIsAStackOfRowsFromItsSoundToItsSong: a rip is rows in the order a rip
// runs: its sound, its grid, each stage of the decoders that did something and
// none that did nothing, the lines, the bars, the patterns and the song, each
// saying what it holds of the whole rip; a score has no sound and no stage.
func TestARipIsAStackOfRowsFromItsSoundToItsSong(t *testing.T) {
	a := takeIn(t, 100, 30, "melody", "bass")
	rows := func() string {
		var names []string
		for _, r := range a.rv.rows {
			names = append(names, r.name)
		}
		return strings.Join(names, " ")
	}
	if got, want := rows(), "sound grid strikes path lines bars patterns song"; got != want {
		t.Errorf("a recording's rows %q, want %q", got, want)
	}
	lacks(t, a, "a recording's stack",
		"   sound       5.0s · 0.1 kHz · one channel",
		"   grid        8 beats, 0.50s apart",
		"   strikes     refused 1 strike, within strike_gap",
		"   path        made 1 note",
		"   lines       16 notes · melody 8, bass 8",
		" › bars        2 bars · 16 notes · 8 hits",
		"   patterns    no pattern written",
		"   song        none yet: c compresses the rip into one")
	a.s.rips["tune"] = &ripped{rip: synthRip(1, []string{"melody"}), file: "tune.mid"}
	a.openRip("tune")
	a.render()
	if got, want := rows(), "grid lines bars patterns song"; got != want {
		t.Errorf("a score's rows %q, want %q", got, want)
	}
}

// TestTTurnsEveryRowToWhatItHoldsAtTheCursor: t turns every row of a rip from
// what it holds of the whole rip to what it holds at the cursor's cell, a dash
// where that is nothing, the rip's line and the keys saying which; t again
// turns them back.
func TestTTurnsEveryRowToWhatItHoldsAtTheCursor(t *testing.T) {
	a := takeIn(t, 100, 30, "melody", "bass")
	press(a, terminal.KeyRune, 't')
	lacks(t, a, "t",
		" space recording · here · step ", "t whole",
		"   sound       silent",
		"   grid        beat 1 of 8, 0.50s long",
		"   strikes     —",
		"   path        made A2",
		"   lines       melody C4 · bass C#4",
		" › bars        bar 1 of 2 · 8 notes · 4 hits",
		"   patterns    —")
	typeIn(a, "]")
	lacks(t, a, "t, a bar on", "   path        —", " › bars        bar 2 of 2 · 8 notes · 4 hits")
	press(a, terminal.KeyRune, 't')
	lacks(t, a, "t again", " space recording · step ", "t here", " › bars        2 bars · 16 notes · 8 hits")
}

// TestEnterOpensARowIntoItsLanes: a rip comes up with its bars opened, the keys
// in their lanes; Esc closes them, ↑ ↓ move by rows and Enter opens the
// cursor's into its lanes, a stage's what it did and the sound's its level,
// the cursor's line saying what a lane holds there. The grid opens into
// nothing, and Esc closes a row before it goes back to the rips.
func TestEnterOpensARowIntoItsLanes(t *testing.T) {
	a := takeIn(t, 100, 30, "melody", "bass")
	if !a.rv.open || a.rv.row != rowBars {
		t.Fatalf("a rip came up on %q, opened %v", a.rv.row, a.rv.open)
	}
	lacks(t, a, "a rip come up", "     melody ", "     kick ", "↑↓ lanes", "esc rows")
	press(a, terminal.KeyEscape, 0)
	if scr := screenOf(a); a.rv.open || !a.ripOpen || strings.Contains(scr, "     melody ") {
		t.Fatalf("esc in the bars' lanes: a row open %v, in the rip %v\n%s", a.rv.open, a.ripOpen, scr)
	}
	lacks(t, a, "esc in the bars' lanes", "enter draws bars: each line's notes and each drum's hits on their steps", "↑↓ rows  enter open", "esc rips")
	for range 3 {
		press(a, terminal.KeyUp, 0)
	}
	press(a, terminal.KeyEnter, 0)
	typeIn(a, "llll")
	if !a.rv.open || a.rv.row != "strikes" {
		t.Fatalf("enter three rows up: on %q, opened %v", a.rv.row, a.rv.open)
	}
	lacks(t, a, "a stage opened", "     refused ", "▲ 1.2.1 · 1.00s · refused A4: within strike_gap", "strikes: a note a strike starts, to its end · esc closes it")
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyUp, 0)
	press(a, terminal.KeyEnter, 0)
	if a.rv.open || a.rv.row != rowGrid {
		t.Errorf("enter on the grid: on %q, opened %v", a.rv.row, a.rv.open)
	}
	lacks(t, a, "the grid", "grid: the beats and bars the notes are laid on, drawn as the ruler")
	press(a, terminal.KeyUp, 0)
	press(a, terminal.KeyEnter, 0)
	if !a.rv.open || a.rv.row != rowSound {
		t.Errorf("enter on the sound: on %q, opened %v", a.rv.row, a.rv.open)
	}
	lacks(t, a, "the sound opened", "     level ", "▲ 1.2.1 · 1.00s · level, silent")
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyEscape, 0)
	if a.ripOpen || a.view != viewRip {
		t.Errorf("esc twice from a row's lanes: in the rip %v, view %d", a.ripOpen, a.view)
	}
}

// TestEnterOnARipsPatternsAndSongGoesToSynth: Enter on a rip's patterns opens
// in Synth the pattern its cursor's bar is in, which the line over the keys
// names; on its song Enter says there is none before c compresses one, and
// after goes to the song in Synth's list. Tab comes back to the rip's row.
func TestEnterOnARipsPatternsAndSongGoesToSynth(t *testing.T) {
	wav := filepath.Join(t.TempDir(), "loop.wav")
	writeWAV(t, wav, thumpLoop())
	a := newApp(t, 100, 30)
	ripIn(t, a, wav, "loop")
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyDown, 0)
	lacks(t, a, "on the patterns", " › patterns    3 patterns of up to 4 bars · beat 1, melody 1, bass 1", "enter opens loop_melody_1 in Synth · the pattern bar 1 is in")
	press(a, terminal.KeyEnter, 0)
	if a.view != viewEdit || a.ed == nil || a.ed.name != "loop_melody_1" {
		t.Fatalf("enter on the patterns: view %d\n%s", a.view, screenOf(a))
	}
	press(a, terminal.KeyTab, 0)
	if a.view != viewRip || !a.ripOpen || a.rv.row != rowPatterns {
		t.Fatalf("tab from the pattern: view %d, in the rip %v, on %q", a.view, a.ripOpen, a.rv.row)
	}
	press(a, terminal.KeyDown, 0)
	lacks(t, a, "on the song", " › song        none yet: c compresses the rip into one", "no song yet: c compresses the rip into one")
	press(a, terminal.KeyEnter, 0)
	if a.view != viewRip || !strings.HasSuffix(logOf(a), "loop has no song yet: c compresses the rip into one") {
		t.Errorf("enter on no song: view %d\n%s", a.view, logOf(a))
	}
	starts(a, 'c')
	settle(t, a)
	lacks(t, a, "on the song made", " › song        4 bars in ", "enter goes to the song loop in Synth's list")
	press(a, terminal.KeyEnter, 0)
	if row, ok := a.selRow(); a.view != viewList || !ok || !row.song || row.name != "loop" {
		t.Errorf("enter on the song: view %d on %+v\n%s", a.view, row, screenOf(a))
	}
}

// TestAnOpenedRowsLanesStayOnTheSmallestScreen: on the smallest screen a stack
// longer than its rows scrolls under the cursor, an opened row's lanes whole
// under its name where the rows hold them, and the line over the keys says a
// row's gloss before Enter, which the keys still name.
func TestAnOpenedRowsLanesStayOnTheSmallestScreen(t *testing.T) {
	a := takeIn(t, minW, minH, "melody", "bass", "pad")
	lacks(t, a, "the bars opened", "  ↑path ", " › bars ", "     melody ", "     bass ", "     pad ", "  ↓  kick ")
	if scr := screenOf(a); strings.Contains(scr, "sound  ") {
		t.Errorf("the sound's row stayed over the bars' lanes:\n%s", scr)
	}
	press(a, terminal.KeyEscape, 0)
	lacks(t, a, "the bars closed", "enter draws bars: each line's notes and each drum's hits …", "enter open", "   song ")
	for range 5 {
		press(a, terminal.KeyUp, 0)
	}
	lacks(t, a, "the first row", " › sound       5.0s · 0.1 kHz · one channel", "  ↓")
	if scr := screenOf(a); strings.Contains(scr, "   song ") {
		t.Errorf("the last row stayed under the first:\n%s", scr)
	}
}

// TestALongRecordingSaysMinutesAndMemoryInWords: a rip's line says from the
// header alone how long a recording is, how much of one too long a rip hears
// and that a long one's rip takes minutes; rip refuses before it reads the file
// a recording whose rip would hold more memory than the system has free; and a
// verb that fails inside, as an allocation too large does, says so and goes on.
func TestALongRecordingSaysMinutesAndMemoryInWords(t *testing.T) {
	dir := t.TempDir()
	ten, long := filepath.Join(dir, "ten.wav"), filepath.Join(dir, "long.wav")
	sparseWAV(t, ten, 8000, 1, 600)
	sparseWAV(t, long, 8000, 2, 25*60)
	a := newApp(t, 100, 30)
	for _, c := range []struct{ file, label, hint string }{
		{ten, "rip ten.wav (10:00) as: ", "its rip takes minutes · " + ripSpec},
		{long, "rip long.wav (first 20:00 of 25:00) as: ", "its rip takes minutes · " + ripSpec},
	} {
		a.promptRip(c.file, "", "")
		if a.promptLabel != c.label || a.promptHint != c.hint {
			t.Errorf("%s: %q under %q, want %q under %q", filepath.Base(c.file), a.promptLabel, a.promptHint, c.label, c.hint)
		}
		press(a, terminal.KeyEscape, 0)
	}
	was := freeMemory
	freeMemory = func() (uint64, bool) { return 64 << 20, true }
	defer func() { freeMemory = was }()
	err := Execute(a.s, "rip "+ten+" ten")
	if err == nil || !strings.HasPrefix(err.Error(), ten+": a rip of its 10:00 holds about ") || !strings.HasSuffix(err.Error(), "and the system has 64M free: free memory, or rip a shorter piece of it") {
		t.Errorf("a rip past the memory free: %v", err)
	}
	testVerb(t, "greedy", func(*Session, []string) error {
		n := math.MaxInt / 4
		_ = make([]float64, n)
		return nil
	})
	press(a, terminal.KeyEscape, 0)
	a.exec("greedy")
	settle(t, a)
	if !strings.HasSuffix(logOf(a), "greedy stopped inside: runtime error: makeslice: len out of range; the session goes on, what it was making perhaps half made") {
		t.Errorf("a verb that failed inside:\n%s", logOf(a))
	}
}

// liveLoop is a recording whose bars the live verb freezes before it ends, the
// loop TestLiveKeepsTheRipRipMakes hears
func liveLoop(t *testing.T, s *Session) string {
	t.Helper()
	loops, err := s.corpus(tuneOptions{loops: 1, bars: 8, seed: 1, tempos: []int{160}, steady: true})
	if err != nil {
		t.Fatal(err)
	}
	wav := filepath.Join(t.TempDir(), "loop.wav")
	writeWAV(t, wav, loops[0].audio)
	return wav
}

// liveUntil ticks the screen while live runs until the rip it hands over is one
// cond takes, the screen drawn from it or a later one
func liveUntil(t *testing.T, a *tuiApp, cond func(*liveShow) bool) *liveShow {
	t.Helper()
	var got *liveShow
	waitFor(t, func() bool {
		got = a.s.live.Load()
		press(a, terminal.KeyNone, 0)
		return got != nil && cond(got)
	}, "live never handed the screen such a rip")
	return got
}

// TestALiveRipsRowsFillAsItsBarsFreeze: a live rip says its rows fill as it is
// heard, that none has before its first bar freezes, and then draws them, with
// how far it is heard over them and what waits for the whole recording.
func TestALiveRipsRowsFillAsItsBarsFreeze(t *testing.T) {
	a := newApp(t, 100, 30)
	a.exec("live " + quotePath(liveLoop(t, a.s)) + " loop")
	if scr := screenOf(a); !strings.Contains(scr, "loop · live from loop.wav") || !strings.Contains(scr, "its rows fill here as it is heard, a bar at a time") {
		t.Errorf("a live rip as it starts:\n%s", scr)
	}
	liveUntil(t, a, func(ls *liveShow) bool { return ls.rp == nil })
	if scr := screenOf(a); !strings.Contains(scr, "no bar is frozen yet") {
		t.Errorf("a live rip before its first bar freezes:\n%s", scr)
	}
	liveUntil(t, a, func(ls *liveShow) bool { return ls.rp != nil && !ls.closing })
	scr := screenOf(a)
	for _, want := range []string{`loop · \d+\.\ds of \d+\.\ds · live from loop\.wav`, `bars +\d+ bars frozen`, `patterns +written once the whole recording is heard`} {
		if !regexp.MustCompile(want).MatchString(scr) {
			t.Errorf("a live rip's rows as its bars freeze lack %q:\n%s", want, scr)
		}
	}
	settle(t, a)
	if scr := screenOf(a); a.s.rips["loop"] == nil || !strings.Contains(scr, "loop ●") {
		t.Errorf("the live rip once it stands:\n%s", scr)
	}
}

// TestALiveRipsCursorFollowsWhatItsRowShowsUntilMoved: a live rip's cursor is
// on its newest frozen bar's end in a row of notes and on the sound heard last
// in the sound's row; a move leaves it where it is put, and G follows again.
func TestALiveRipsCursorFollowsWhatItsRowShowsUntilMoved(t *testing.T) {
	a := newApp(t, 100, 30)
	a.exec("live " + quotePath(liveLoop(t, a.s)) + " loop")
	ls := liveUntil(t, a, func(ls *liveShow) bool { return ls.rp != nil && !ls.closing })
	rv := &a.rv
	newest := func() int { return min(rv.hi, len(rv.lanesOf.Bars)*rv.lanesOf.Meter.Steps()) - 1 }
	if !rv.follow || rv.row != rowBars || rv.at != newest() || !strings.Contains(screenOf(a), "· follows") {
		t.Errorf("a live rip's cursor at step %d of the newest frozen bar's end %d, following %v, in row %s:\n%s", rv.at, newest(), rv.follow, rv.row, screenOf(a))
	}
	press(a, terminal.KeyLeft, 0)
	at := rv.at
	liveUntil(t, a, func(l *liveShow) bool { return l.rp != ls.rp })
	if rv.follow || rv.at != at {
		t.Errorf("a moved cursor at step %d once a later bar froze, not %d, following %v", rv.at, at, rv.follow)
	}
	press(a, terminal.KeyRune, 'G')
	if !rv.follow || rv.at != newest() {
		t.Errorf("G put the cursor at step %d, not the newest frozen bar's end %d, following %v", rv.at, newest(), rv.follow)
	}
	press(a, terminal.KeyEscape, 0)
	for range 8 {
		press(a, terminal.KeyUp, 0)
	}
	press(a, terminal.KeyRune, 'G')
	if rv.row != rowSound || rv.at != rv.hi-1 {
		t.Errorf("G in row %s put the cursor at step %d, not the sound heard last %d", rv.row, rv.at, rv.hi-1)
	}
	settle(t, a)
}

// TestEscClosesALiveRowBeforeItAsksToStopTheRip: Esc over a live rip's opened
// row closes it, as it does over a rip that stands, and only then asks to stop.
func TestEscClosesALiveRowBeforeItAsksToStopTheRip(t *testing.T) {
	a := newApp(t, 100, 30)
	a.exec("live " + quotePath(liveLoop(t, a.s)) + " loop")
	liveUntil(t, a, func(ls *liveShow) bool { return ls.rp != nil && !ls.closing })
	if !a.rv.open {
		t.Fatalf("a live rip's bars are not opened as they first freeze:\n%s", screenOf(a))
	}
	press(a, terminal.KeyEscape, 0)
	if a.rv.open || a.stopAsk {
		t.Errorf("Esc over the opened bars left them open %v, or asked to stop %v", a.rv.open, a.stopAsk)
	}
	press(a, terminal.KeyEscape, 0)
	if !a.stopAsk {
		t.Errorf("Esc over the closed rows did not ask to stop the rip:\n%s", screenOf(a))
	}
	press(a, terminal.KeyEscape, 0)
	settle(t, a)
	if a.s.rips["loop"] == nil {
		t.Errorf("a live rip let run on kept nothing:\n%s", logOf(a))
	}
}

// TestALiveRipsLevelLaidAsItIsHeardIsTheLevelLaidWhole: the level the live verb
// lays out a piece at a time, each piece from the frozen bars' end on, is the
// level of the whole recording laid out at once.
func TestALiveRipsLevelLaidAsItIsHeardIsTheLevelLaidWhole(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	s.liveWanted = true
	runOrFatal(t, s, &out, "live "+quotePath(liveLoop(t, s))+" loop")
	ls := s.live.Load()
	if ls == nil || ls.rp == nil || !ls.closing || !strings.Contains(out.String(), "froze at") {
		t.Fatalf("live handed over no rip all heard, or froze no bar as it was heard:\n%s", out.String())
	}
	if whole := levelLane(ls.rp, axisOf(ls.rp.rip), ls.lo, ls.hi); !reflect.DeepEqual(ls.level.marks, whole.marks) {
		t.Errorf("the level laid as it was heard has %d marks, the level laid whole %d, and they differ", len(ls.level.marks), len(whole.marks))
	}
}

// playedRip is a rip of bars bars whose lines are players, piano and strings,
// each note told its player and laid on its bar's line; the notes of bars
// unsure... are told no player surely
func playedRip(bars int, unsure ...int) *audio.Rip {
	r := stagedRip(bars, []string{"piano", "strings"})
	steps := r.Meter.Steps()
	for i := range r.Notes {
		n := &r.Notes[i]
		k := int(math.Round((n.Start - r.Downbeat) / 0.5)) // its beat
		b := k / 4
		n.Voice = &audio.RipVoice{Family: r.Lines[n.Line].Name}
		if slices.Contains(unsure, b) {
			n.Voice.Family = ""
		}
		bar := &r.Bars[b]
		for len(bar.Lines) <= n.Line {
			bar.Lines = append(bar.Lines, nil)
		}
		deg, oct, acc := audio.PitchStep(r.Root, r.Scale, n.MIDI)
		bar.Lines[n.Line] = append(bar.Lines[n.Line], audio.Step{Pos: (k * 4) % steps, Vel: n.Vel, Deg: deg, Oct: oct, Acc: acc, Dur: 4})
	}
	return r
}

// TestARipMarksWhatItIsUnsureOf: where a bar's notes over the bass are told no
// player surely the lines row ends in a ? and its bars, and on that row the
// line over the keys says what the rip is unsure of; a rip of players told
// surely, one of a line, and a score, mark nothing. Notes of two bars that
// start off the rest's phase on the steps mark the grid's row the same way.
func TestARipMarksWhatItIsUnsureOf(t *testing.T) {
	a := newApp(t, 100, 30)
	a.s.rips["take"] = &ripped{rip: playedRip(3, 1, 2), x: make([]float64, 700), rate: 100, channels: 1, file: "take.wav"}
	a.openRip("take")
	a.render()
	lacks(t, a, "bars 2 and 3 of no sure player", "? player, bars 2 to 3")
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyUp, 0)
	if a.rv.row != rowLines {
		t.Fatalf("the cursor's row %q, want lines", a.rv.row)
	}
	lacks(t, a, "on the lines row", "lines is unsure who plays some notes in bars 2 to 3 · y: hear it and name the player", "y help it")
	if scr := screenOf(a); strings.Contains(scr, "? beat") {
		t.Errorf("notes on their beats marked the grid:\n%s", scr)
	}
	for _, r := range []*audio.Rip{playedRip(3), stagedRip(3, []string{"melody", "under"})} {
		a.s.rips["sure"] = &ripped{rip: r, x: make([]float64, 700), rate: 100, channels: 1, file: "sure.wav"}
		a.openRip("sure")
		a.render()
		if scr := screenOf(a); strings.Contains(scr, "? player") {
			t.Errorf("a rip told its players, or told none, marked one:\n%s", scr)
		}
	}
	a.s.rips["tune"] = &ripped{rip: playedRip(3, 1), file: "tune.mid"}
	a.openRip("tune")
	a.render()
	if scr := screenOf(a); strings.Contains(scr, "? player") {
		t.Errorf("a score marked a player in doubt:\n%s", scr)
	}

	a.s.rips["off"] = &ripped{rip: offBeatRip(8, 2, 4), x: make([]float64, 1800), rate: 100, channels: 1, file: "off.wav"}
	a.openRip("off")
	a.render()
	lacks(t, a, "bars 3 and 4 off the rip's phase", "? beat, bars 3 to 4")
}

// TestDoubtsSaysASpanALine: doubts prints the spans the screen marks with a ?, a
// line a span with its bars, its seconds and how sure the rip is there, and with
// all every span measured, those in doubt marked; a bar a pass settled is out, and
// a score, no rip and another word are refused.
func TestDoubtsSaysASpanALine(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	s.rips["take"] = &ripped{rip: playedRip(4, 1, 2), x: make([]float64, 900), rate: 100, channels: 1, file: "take.wav"}
	s.rips["off"] = &ripped{rip: offBeatRip(8, 2, 4), x: make([]float64, 1800), rate: 100, channels: 1, file: "off.wav"}
	s.rips["tune"] = &ripped{rip: playedRip(3, 1), file: "tune.mid"}
	runOrFatal(t, s, &out, "doubts take\ndoubts off\n")
	want := `take: 1 span in doubt over 4 bars; 32 notes over the bass on 2 lines, 16 of no sure player; 32 onsets hold at 1.00 to one phase
player bars 2 to 3, 2.500s to 6.500s, sure 0.00: 16 of 16 notes of no sure player
off: 1 span in doubt over 8 bars; 32 notes over the bass on 1 line, 0 of no sure player; 32 onsets hold at 0.57 to one phase
beat   bars 3 to 4, 4.500s to 8.500s, sure 0.00: 8 onsets hold at 1.00 to a phase 0.36 of a step off the rip's
`
	if out.String() != want {
		t.Errorf("doubts said:\n%swant:\n%s", out.String(), want)
	}
	s.rips["take"].passes = []ripPass{{what: doubtPlayer, from: 1, to: 2}}
	out.Reset()
	runOrFatal(t, s, &out, "doubts take all\n! doubts tune\n! doubts none\n! doubts take some\n")
	for _, l := range []string{
		"player bars 2 to 2, 2.500s to 4.500s, sure 0.00: 8 of 8 notes of no sure player\n",
		"player bars 3 to 3, 4.500s to 6.500s, sure 0.00: 8 of 8 notes of no sure player ?\n",
		"player bars 4 to 4, 6.500s to 8.500s, sure 1.00: 0 of 8 notes of no sure player\n",
		"beat   bars 1 to 2, 0.500s to 4.500s, sure 1.00: 16 onsets hold at 1.00 to a phase 0.00 of a step off the rip's\n",
		"tune is a score, given and not heard: it doubts nothing", `no rip of this session is named "none"`, `"some": want all`,
	} {
		if !strings.Contains(out.String(), l) {
			t.Errorf("doubts take all lacks %q:\n%s", l, out.String())
		}
	}
}

// offBeatRip is a stagedRip of bars bars of one line, a note a beat, whose notes
// of bars from to to, counted from 0, start 0.05 s late, two fifths of a step at
// its 120 bpm, as onsets do where a rip misplaced the beat
func offBeatRip(bars, from, to int) *audio.Rip {
	r := stagedRip(bars, []string{"melody"})
	bpb := r.Meter.Steps() / r.Meter.Beat()
	for i := range r.Notes {
		if n := &r.Notes[i]; n.Start >= r.Beats[from*bpb]-1e-9 && n.Start < r.Beats[to*bpb]-1e-9 {
			n.Start += 0.05
		}
	}
	return r
}

// TestDoubtIsMeasuredOverRunsOfBars: a bar's player is in doubt where two of
// its notes over the bass or more, and a quarter of them, are told no player
// surely; a beat over two bars at a time whose strong onsets hold to a phase
// on the steps of their own, off the rip's, or to none.
func TestDoubtIsMeasuredOverRunsOfBars(t *testing.T) {
	r := playedRip(4, 1, 2)
	if got, want := playerDoubts(r), []ripDoubt{{doubtPlayer, 1, 3}}; !reflect.DeepEqual(got, want) {
		t.Errorf("player doubts %v, want %v", got, want)
	}
	r = playedRip(4)
	r.Notes[0].Voice.Family = "" // one note of bar 1's eight: too few
	r.Notes[1].Voice.Family = "" // two: a quarter of them
	r.Notes[4].Voice = nil       // told nothing: no doubt of what it was never told
	if got, want := playerDoubts(r), []ripDoubt{{doubtPlayer, 0, 1}}; !reflect.DeepEqual(got, want) {
		t.Errorf("player doubts %v, want %v", got, want)
	}
	r.Notes[1].Voice.Family = "piano"
	if got := playerDoubts(r); got != nil {
		t.Errorf("one note of no sure player doubted: %v", got)
	}
	if got := beatDoubts(synthRip(8, []string{"melody"})); got != nil {
		t.Errorf("onsets on their steps doubted: %v", got)
	}
	if got, want := beatDoubts(offBeatRip(8, 2, 4)), []ripDoubt{{doubtBeat, 2, 4}}; !reflect.DeepEqual(got, want) {
		t.Errorf("bars 3 and 4 a misplaced beat: %v, want %v", got, want)
	}
	b := offBeatRip(8, 0, 8) // all of them late alike: the front end's own phase
	if got := beatDoubts(b); got != nil {
		t.Errorf("every onset late alike doubted: %v", got)
	}
	for i := range b.Notes { // soft or gliding onsets off their steps are not weighed
		if i/4 == 5 {
			b.Notes[i].Start += 0.05
			b.Notes[i].Vel = 0.2
		}
	}
	if got := beatDoubts(b); got != nil {
		t.Errorf("soft onsets off the phase doubted: %v", got)
	}
}
