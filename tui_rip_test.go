package stapes

import (
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/terminal"
)

// rooted is an app whose root keeps rips' records in dir
func rooted(t *testing.T, w, h int, dir string) *tuiApp {
	t.Helper()
	a := newApp(t, w, h)
	a.s.files.ripTarget = filepath.Join(dir, ripFile)
	return a
}

// madeUp puts a made-up rip in the session as takeRip does, from a file that is there,
// its patterns in the document
func madeUp(t *testing.T, a *tuiApp, name, file string, r *audio.Rip) *ripped {
	t.Helper()
	if _, err := os.Stat(file); err != nil {
		writeWAV(t, file, make([]float64, 44100*6))
	}
	rec, err := a.s.readRecording(file)
	if err != nil {
		t.Fatal(err)
	}
	rp := &ripped{x: rec.x, rate: rec.rate, channels: rec.channels, sum: rec.sum, by: rec.by, file: file, rip: r}
	if err := a.s.takeRip(file, name, rp, rp.opts.patternBars(), false); err != nil {
		t.Fatal(err)
	}
	a.noteMade([]string{"rip", file, name}, false)
	return rp
}

// ripAgain is a correction of the rip in hand under name: r heard in its place
func ripAgain(t *testing.T, a *tuiApp, name string, r *audio.Rip) *ripped {
	t.Helper()
	was := a.s.rips[name]
	rp := &ripped{x: was.x, rate: was.rate, channels: was.channels, sum: was.sum, file: was.file, rip: r}
	rp.opts.again = true
	if err := a.s.takeRip(was.file, name, rp, rp.opts.patternBars(), false); err != nil {
		t.Fatal(err)
	}
	a.noteMade([]string{"rip", was.file, name}, false)
	return rp
}

// beatless is r with its beat turned off
func beatless(r *audio.Rip) *audio.Rip {
	for b := range r.Bars {
		r.Bars[b].Drums = [audio.DrumCount][]audio.Step{}
	}
	return r
}

// otherRip is a rip none of whose patterns is near one of playedRip's: no beat, and its
// notes a step later
func otherRip(bars int) *audio.Rip {
	r := beatless(playedRip(bars))
	for b := range r.Bars {
		for _, steps := range r.Bars[b].Lines {
			for i := range steps {
				steps[i].Pos++
			}
		}
	}
	return r
}

// TestAnEntryIsOfTheRipThatMadeIt: an entry is of the rip whose name it bears before a
// part and a number, however names begin alike or hold a part's word; a name a hand
// gave, the bank's and a MIDI file's song are of none.
func TestAnEntryIsOfTheRipThatMadeIt(t *testing.T) {
	a := rooted(t, 100, 30, t.TempDir())
	s := a.s
	runs(t, a, "new pattern bass_rolling", "new pattern take_2_melody_1", "new pattern my_beat_loop", "new pattern verse_beat_1", "new pattern verse_bass_1")
	earlierRip(t, a, "drum_beat_120")
	s.rips["take"], s.rips["bass"] = &ripped{rip: synthRip(1, nil)}, &ripped{rip: synthRip(1, nil)}
	mid := filepath.Join(t.TempDir(), "tune.mid")
	scoreFile(t, mid)
	runs(t, a, "merge "+mid+" tune")
	for n, want := range map[string]string{"bass_rolling": "", "take_2_melody_1": "", "take_melody_1": "take", "take_kick": "take", "take_piano_voice": "take", "bass": "bass",
		"drum_beat_120_beat_1": "drum_beat_120", "my_beat_loop": "", "verse_beat_1": "", "tune_melody_a": "", "tune": ""} {
		if got := s.ripOf(n); got != want {
			t.Errorf("%s is of %q, want %q", n, got, want)
		}
	}
	s.rips["take_2"] = &ripped{rip: synthRip(1, nil)}
	if got := s.ripOf("take_2_melody_1"); got != "take_2" {
		t.Errorf("take_2_melody_1 is of %q beside take", got)
	}
	if got := strings.Join(a.ripNames(), " "); got != "bass drum_beat_120 take take_2" {
		t.Errorf("the row of rips: %s", got)
	}
}

// TestARipTakesNoNameThatIsAnothers: a rip is refused, and never offered, the name of a
// pattern or a sound of the documents, which its song would share.
func TestARipTakesNoNameThatIsAnothers(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern verse")
	wav := filepath.Join(t.TempDir(), "Verse.wav")
	writeWAV(t, wav, thumpLoop())
	a.promptRip(wav, "", "")
	if got := a.editField.Value(); got != "verse_2" {
		t.Errorf("offered %q beside a pattern verse", got)
	}
	answer(a, "verse")
	shows(t, a, "a pattern's name", saidRow, `"verse" is the name of another entry of the documents: verse_2 is free`)
	for file, want := range map[string]string{"Песня 2.wav": "песня_2", "Cafe\u0301 été.wav": "cafe_été", "!!.wav": "rip"} {
		if got := ripWordOf(file); got != want {
			t.Errorf("%s offers %q, want %q", file, got, want)
		}
	}
}

// TestARecordIsOfOneRipAndCostsNoOther: two recordings ripped under one name in two
// documents each come back with their own, a name with a slash is kept, one that cannot
// be kept is said and fails neither the save nor the others, and a live rip's, heard as
// a stream, comes back as any.
func TestARecordIsOfOneRipAndCostsNoOther(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	wavs, docs := [2]string{filepath.Join(dir, "a", "song.wav"), filepath.Join(dir, "b", "song.wav")}, [2]string{filepath.Join(dir, "a.toml"), filepath.Join(dir, "b.toml")}
	for i, wav := range wavs {
		if err := os.MkdirAll(filepath.Dir(wav), 0o755); err != nil {
			t.Fatal(err)
		}
		writeWAV(t, wav, make([]float64, 44100*(5+i)))
		a := rooted(t, 100, 30, root)
		madeUp(t, a, "song", wav, stagedRip(2+i, []string{"melody"}))
		live := madeUp(t, a, "day/two", wav, stagedRip(2, []string{"melody"}))
		live.sum, live.channels = [32]byte{}, 0
		a.exec("save pattern " + docs[i])
	}
	for i, doc := range docs {
		b := rooted(t, 100, 30, root)
		runs(t, b, "load pattern "+doc, "reopen song", "reopen day/two")
		if got := b.s.rips["song"]; got.file != wavs[i] || len(got.rip.Bars) != 2+i || b.s.rips["day/two"].channels == 0 {
			t.Errorf("%s brought back %s of %d bars", filepath.Base(doc), got.file, len(got.rip.Bars))
		}
	}
	a := rooted(t, 100, 30, root)
	madeUp(t, a, "song", wavs[0], stagedRip(2, []string{"melody"}))
	madeUp(t, a, "gone", filepath.Join(dir, "gone.wav"), stagedRip(2, []string{"melody"})).sum = [32]byte{}
	os.Remove(filepath.Join(dir, "gone.wav"))
	if err := a.exec("save pattern " + docs[0]); err != nil {
		t.Errorf("a record that cannot be kept failed the save: %v", err)
	}
	if log := logOf(a); !strings.Contains(log, "the record of gone is not kept") || !strings.Contains(log, "kept the record of song in ") {
		t.Errorf("one record that cannot be kept beside one that can:\n%s", log)
	}
	shows(t, a, "a record that cannot be kept", saidRow, "error: the record of gone is not kept")
}

// TestWhatAHandEditedIsAskedAboutTheNextDay: a pattern of the rip edited, one copied
// under a name of the rip's, a pattern of its song and a voice of it edited are asked
// about before a correction, a compress and a fit write over them, in the session that
// edited them and in the next.
func TestWhatAHandEditedIsAskedAboutTheNextDay(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	wav, doc := filepath.Join(dir, "take.wav"), filepath.Join(dir, "music.toml")
	writeWAV(t, wav, thumpLoop())
	a := rooted(t, 100, 30, root)
	a.s.files.musicTarget, a.s.files.soundsTarget = doc, filepath.Join(dir, "sounds.toml")
	ripIn(t, a, wav, "take")
	starts(a, 'c')
	settle(t, a)
	runs(t, a, "new voice take_melody_voice", "save sound "+a.s.files.soundsTarget)
	a.noteMade([]string{"fit", "take"}, false) // as a fit leaves it
	song := a.songPatterns("take")[0]
	asks := func(b *tuiApp, day string) {
		for _, c := range []struct {
			key  rune
			says string
		}{{'6', " since the rip · enter rips it with no drums over them"}, {'c', song + " was edited since it was made · enter makes the song anew over the edits"},
			{'f', "take_melody_voice was edited since it was made · enter fits the voices over the edits"}} {
			press(b, terminal.KeyRune, c.key)
			if scr := screenOf(b); b.busy != "" || !strings.Contains(scr, c.says) {
				t.Errorf("%s, %c: busy %q\n%s", day, c.key, b.busy, scr)
				settle(t, b)
			}
			press(b, terminal.KeyEscape, 0)
			b.openRip("take")
		}
	}
	runs(t, a, "set "+song+".desc mine", "set take_melody_voice.level 0.5", "cp take_beat_1 take_beat_9")
	a.openRip("take")
	asks(a, "the same day")
	press(a, terminal.KeyCtrlS, 0)
	press(a, terminal.KeyEnter, 0)
	b := rooted(t, 100, 30, root)
	runs(t, b, "load sound "+a.s.files.soundsTarget, "load pattern "+doc)
	b.openRip("take")
	if b.s.rips["take"] == nil {
		t.Fatalf("take is not back:\n%s", logOf(b))
	}
	asks(b, "the next day")
	runs(t, b, "del take_beat_9")
	press(b, terminal.KeyRune, '6')
	if scr := screenOf(b); b.busy == "" && !strings.Contains(scr, "take_melody_voice was edited since the rip") {
		t.Errorf("the copy gone, 6 asks of another:\n%s", scr)
	}
	settle(t, b)
}

// TestARipBroughtBackSoundsAsItWasMade: a rip brought back in a session as it started
// puts the transport at its meter, tempo and key, a line each, leaves one set otherwise
// alone and says so, and says that undo starts from there, offering none for its passes.
func TestARipBroughtBackSoundsAsItWasMade(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	doc := filepath.Join(dir, "music.toml")
	a := rooted(t, 100, 30, root)
	rp := madeUp(t, a, "take", filepath.Join(dir, "take.wav"), stagedRip(2, []string{"melody"}))
	rp.passes = []ripPass{{what: doubtBeat, from: 0, to: 1, line: "pass take beat 1 1 1 2", says: "the beat as tapped", at: []float64{1, 2}}}
	a.openRip("take")
	a.exec("save pattern " + doc)
	for _, set := range []bool{false, true} {
		b := rooted(t, 100, 30, root)
		runs(t, b, "load pattern "+doc)
		if set {
			runs(t, b, "bpm 90")
		}
		b.cursorTo("take_melody_1")
		press(b, terminal.KeyTab, 0)
		shows(t, b, "brought back", saidRow, map[bool]string{false: "take is back as it was left · its earlier passes and corrections are past undo", true: "take is back · the tempo and key stay the session's"}[set])
		if at := b.s.bpm == rp.rip.BPM && b.s.root == rp.rip.Root && b.s.scale == rp.rip.Scale; at == set {
			t.Errorf("a tempo set %v: at %d bpm, %s\n%s", set, b.s.bpm, b.s.keyName(), logOf(b))
		}
		b.rv.open, b.rv.row = false, rowYou
		if shows(t, b, "its passes", lineRow, "you: the passes you gave the rip"); strings.Contains(rowOf(b, lineRow)+rowOf(b, -2)+rowOf(b, -1), "^Z") {
			t.Errorf("^Z is offered for a pass of an earlier session:\n%s", screenOf(b))
		}
	}
}

// TestUndoTellsHowTheSongAndTheVoicesStand: undo over a compress and over a fit leaves
// the rip's rows saying what the documents hold again, and redo what it makes again.
func TestUndoTellsHowTheSongAndTheVoicesStand(t *testing.T) {
	wav := filepath.Join(t.TempDir(), "take.wav")
	writeWAV(t, wav, thumpLoop())
	a := newApp(t, 100, 30)
	ripIn(t, a, wav, "take")
	rp := a.s.rips["take"]
	starts(a, 'c')
	settle(t, a)
	press(a, terminal.KeyCtrlZ, 0)
	if rp.compress || !strings.Contains(screenOf(a), "none yet: c compresses the rip into one") {
		t.Errorf("^Z over c:\n%s", screenOf(a))
	}
	press(a, terminal.KeyCtrlY, 0)
	if !rp.compress {
		t.Error("^Y made no song of the rip's again")
	}
	fit := commands["fit"]
	defer func() { commands["fit"] = fit }()
	commands["fit"] = &command{"fit <name>", "", 1, 1, func(s *Session, f []string) error {
		s.voices.put(&audio.VoiceDef{Name: "take_melody_voice", Wave: "saw"}, false)
		s.rips["take"].voices = "fitted"
		return nil
	}}
	starts(a, 'f')
	settle(t, a)
	shows(t, a, "f over a song made before", lineRow, "voices fitted: c puts them in the song")
	press(a, terminal.KeyCtrlZ, 0)
	shows(t, a, "^Z over f", lineRow, "voices as heard (f fits them to the recording)")
	if rp.voices != "" {
		t.Errorf("^Z over f left the voices %q", rp.voices)
	}
}

// TestSpaceGoesOnWithWhatWasHeard: s with no song of the rip's own leaves Space on the
// recording, and with one plays it from the bar the cursor's first step is in, whatever
// a second's digits do to that bar's line.
func TestSpaceGoesOnWithWhatWasHeard(t *testing.T) {
	a := takeIn(t, 100, 30, "melody")
	rp := a.s.rips["take"]
	rp.x = make([]float64, 44100*30)
	rp.rate = 44100
	rp.rip.Bars = make([]audio.RipBar, 9)
	rp.rip.Beats = nil
	for i := range 37 {
		rp.rip.Beats = append(rp.rip.Beats, 0.0004+float64(i)*0.498123)
	}
	a.rv.lanesOf = nil
	a.render()
	press(a, terminal.KeyRune, 's')
	if a.rv.src != "" || !strings.Contains(screenOf(a), "space recording") {
		t.Errorf("s with no song: space plays %q\n%s", a.rv.src, screenOf(a))
	}
	rp.compress = true
	runs(t, a, "new pattern one", "apply one")
	a.s.songs.put(&audio.SongDef{Name: "take", BPM: 120, Root: 40, Scale: "major", Bars: slices.Repeat([][]string{{"one", "", "", ""}}, 9)}, true)
	for bar := range 9 {
		a.rv.at = float64(bar * 16)
		a.s.heard.of = nil // nothing heard yet, so from the cursor
		press(a, terminal.KeyRune, 's')
		settle(t, a)
		a.exec("hear stop")
		if at, from := a.s.heardAt(), rp.rip.Beats[4*bar]; at < from-0.001 || at > from+1 || a.s.heard.what != hearsSong {
			t.Errorf("s on bar %d's first step plays %s from %.3f, not %.3f", bar+1, a.s.heard.what, at, from)
		}
	}
}

// TestACellIsReadWholeAndSpelledRight: zoomed out, the cursor's line and a row at the
// cursor name the note a cell draws though it starts past the cell's first step, a
// sharp cut to one cell is its letter small, and on 60 columns the line keeps the note.
func TestACellIsReadWholeAndSpelledRight(t *testing.T) {
	a := takeIn(t, 60, 16, "melody")
	rp := a.s.rips["take"]
	for i := range rp.rip.Notes {
		n := &rp.rip.Notes[i]
		n.MIDI, n.Start, n.End = 61, n.Start+0.125, n.Start+0.25
	}
	a.rv.lanesOf = nil
	typeIn(a, "--")
	shows(t, a, "a cell a bar", -5, "melody C#4")
	typeIn(a, "t")
	press(a, terminal.KeyEscape, 0)
	if scr := screenOf(a); !strings.Contains(scr, "melody C#4") {
		t.Errorf("t on the lines row:\n%s", scr)
	}
	a.rv.open = true
	typeIn(a, "t==")
	if scr := screenOf(a); strings.Contains(scr, "melody        C ") || !strings.Contains(scr, " c   c ") {
		t.Errorf("a sharp a cell wide:\n%s", scr)
	}
	for at := range 32 {
		a.rv.at = float64(at)
		if at%4 == 1 {
			shows(t, a, fmt.Sprintf("at step %d", at), -5, "melody C#4")
		}
	}
}

// TestABeatIsCountedAsTheBarIsFelt: in 6/8 the zoom's beat, the grid's row and the taps
// a pass takes are the dotted quarter the cursor's line counts, the eighths a rip keeps
// filled in evenly; beats of a pickup before the recording are led in and none asked.
func TestABeatIsCountedAsTheBarIsFelt(t *testing.T) {
	six := audio.Meter{Num: 6, Den: 8}
	rv := ripView{zoom: 1}
	if got := rv.cellSteps(six); got != 6 {
		t.Errorf("a beat of 6/8 is %g steps wide", got)
	}
	r := synthRip(4, []string{"melody"})
	r.Meter, r.Beats, r.Downbeat = six, nil, 0
	for i := range 4*6 + 1 {
		r.Beats = append(r.Beats, float64(i)*0.25)
	}
	if got := tapsWanted(r, 1, 3); got != 4 {
		t.Errorf("two bars of 6/8 want %d taps", got)
	}
	span, _, err := tappedBeats(r.Beats, 6, feltBeats(six), 1, 3, []float64{1.5, 2.25, 3, 3.75})
	if err != nil || len(span) != 12 || span[1] < 1.74 || span[1] > 1.76 {
		t.Errorf("two bars of 6/8 as felt: %v (%v)", span, err)
	}
	r = synthRip(4, []string{"melody"})
	for i := range r.Beats {
		r.Beats[i] -= 1.25 // bar 1 starts two beats and a half before the recording
	}
	if got := tapsWanted(r, 0, 1); got != 2 {
		t.Errorf("a pickup of two beats wants %d taps", got)
	}
	span, _, err = tappedBeats(r.Beats, 4, 1, 0, 1, []float64{0.25, 0.75})
	if err != nil || len(span) != 4 || span[0] > -0.7 {
		t.Errorf("a pickup as tapped: %v (%v)", span, err)
	}
}

// TestTheRowOfRipsSaysThatMoreFollows: a row of rips that runs past the screen ends in a
// mark, a long name leaves the others their room, and ^Z that takes the rip under it
// away leaves ^Y on the row to bring it back.
func TestTheRowOfRipsSaysThatMoreFollows(t *testing.T) {
	a := newApp(t, 60, 16)
	for _, n := range []string{"alpha", "bravo", "charlie", "delta_with_a_name_that_takes_the_whole_of_the_row", "echo"} {
		a.s.rips[n] = &ripped{rip: synthRip(1, nil), x: make([]float64, 500), rate: 100, channels: 1, file: n + ".wav"}
	}
	a.view, a.ripOpen = viewRip, false
	a.showRip("alpha")
	a.render()
	if row := strings.TrimRight(rowOf(a, 1), " "); !strings.HasSuffix(row, "…") {
		t.Errorf("the row: %q", row)
	}
	press(a, terminal.KeyRight, 0)
	press(a, terminal.KeyRight, 0)
	press(a, terminal.KeyRight, 0)
	if row := rowOf(a, 1); !strings.Contains(row, "› delta_with_a…_of_the_row ●") || !strings.Contains(row, "charlie") {
		t.Errorf("a long name leaves the others no room: %q", row)
	}
	wav := filepath.Join(t.TempDir(), "take.wav")
	writeWAV(t, wav, thumpLoop())
	b := newApp(t, 100, 30)
	ripIn(t, b, wav, "take")
	press(b, terminal.KeyCtrlZ, 0)
	if b.s.rips["take"] != nil {
		t.Fatalf("^Z left the rip:\n%s", logOf(b))
	}
	press(b, terminal.KeyCtrlY, 0)
	if b.s.rips["take"] == nil {
		t.Errorf("^Y on the row brought nothing back:\n%s", logOf(b))
	}
}

// TestARipThatKeepsNothingGivesTheFilesBack: a rip asked for in the files and stopped
// leaves the keys in the files, on the recording, and one that ends the list on its
// patterns behind it.
func TestARipThatKeepsNothingGivesTheFilesBack(t *testing.T) {
	a := newApp(t, 100, 30)
	wav := filepath.Join(t.TempDir(), "take.wav")
	writeWAV(t, wav, thumpLoop())
	a.files.dir = filepath.Dir(wav)
	press(a, terminal.KeyCtrlO, 0)
	press(a, terminal.KeyEnd, 0)
	press(a, terminal.KeyRune, 'r')
	press(a, terminal.KeyEnter, 0)
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyEnter, 0)
	settle(t, a)
	if row, _ := a.files.selected(); a.s.rips["take"] == nil && (!a.inFiles() || row.name != "take.wav") {
		t.Errorf("a stopped rip left the keys in files %v, on %q", a.inFiles(), row.name)
	}
	line(a, "rip "+wav+" typed")
	settle(t, a)
	press(a, terminal.KeyTab, 0)
	if a.files.open || !strings.HasPrefix(a.selName(), "typed_") {
		t.Errorf("tab after a rip typed over the files: files %v, on %q", a.files.open, a.selName())
	}
}

// TestWhatIsSaidAsARipEndsIsSoOfIt: the line a rip ends on offers a score its notes, a
// silent recording the way out and any other what goes on from it, whole parts at 60
// columns, and a pass the new rip could not take stands first on it.
func TestWhatIsSaidAsARipEndsIsSoOfIt(t *testing.T) {
	a := newApp(t, 60, 16)
	dir := t.TempDir()
	quiet, mid, wav := filepath.Join(dir, "quiet.wav"), filepath.Join(dir, "tune.mid"), filepath.Join(dir, "take.wav")
	writeWAV(t, quiet, make([]float64, 44100*5))
	writeWAV(t, wav, thumpLoop())
	scoreFile(t, mid)
	for _, c := range []struct{ file, name, says string }{{quiet, "quiet", "quiet heard nothing · 0 rips it again under other words"},
		{mid, "tune", "tune: space plays its notes · c compresses it into a song"}, {wav, "take", "take: space plays it from the cursor"}} {
		ripIn(t, a, c.file, c.name)
		shows(t, a, c.name, saidRow, c.says)
	}
	a.openRip("tune")
	a.render()
	if bar := rowOf(a, -2); !strings.Contains(bar, "space play  n s hear") {
		t.Errorf("a score with no song offers %s", bar)
	}
	a.openRip("take")
	rp := a.s.rips["take"]
	rp.passes = []ripPass{{what: doubtBeat, from: 0, to: 2, line: "pass take beat 1 2 1 2", says: "the beat as tapped", at: []float64{0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4}}}
	press(a, terminal.KeyRune, '2')
	starts(a, '1')
	settle(t, a)
	if len(a.s.rips["take"].passes) == 0 {
		shows(t, a, "a pass dropped", saidRow, "take's pass over bars 1 to 2 is not kept: ")
	}
}

// TestAPassIsOfTheRecordingItWasGiven: a rip of another recording under the name is
// given no pass of the first's, and says so.
func TestAPassIsOfTheRecordingItWasGiven(t *testing.T) {
	a := newApp(t, 100, 30)
	rp := madeUp(t, a, "take", filepath.Join(t.TempDir(), "two.wav"), playedRip(3, 1))
	a.s.passAgain("take", []ripPass{{what: doubtPlayer, from: 1, to: 2, line: "pass take player 2 2 strings", at: []float64{2.6}, of: [32]byte{1}}})
	if len(rp.passes) != 0 || len(a.s.rips["take"].passes) != 0 || !strings.Contains(logOf(a), "take's pass over bar 2 is not kept: it was given another recording") {
		t.Errorf("another recording's pass: %v\n%s", a.s.rips["take"].passes, logOf(a))
	}
}

// TestAnEarlierRipsWordsAreWhatItsKeysDo: an earlier session's rip says one way back,
// its record's where one is kept, and offers no key that would refuse.
func TestAnEarlierRipsWordsAreWhatItsKeysDo(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	doc, wav := filepath.Join(dir, "music.toml"), filepath.Join(dir, "take.wav")
	a := rooted(t, 100, 30, root)
	madeUp(t, a, "take", wav, stagedRip(2, []string{"melody"}))
	a.exec("save pattern " + doc)
	b := rooted(t, 60, 16, root)
	runs(t, b, "load pattern "+doc)
	b.view = viewRip
	b.render()
	if scr := screenOf(b); !strings.Contains(scr, "enter brings it back whole from its record") || strings.Contains(scr, "0 rips it again") {
		t.Errorf("with a record:\n%s", scr)
	}
	press(b, terminal.KeyRune, ' ')
	shows(t, b, "space with a record", saidRow, "enter brings take back from its record")
	writeWAV(t, wav, make([]float64, 44100*7))
	press(b, terminal.KeyEnter, 0)
	shows(t, b, "a recording changed", saidRow, "error: …/take.wav changed since take was ripped: rip it")
	if bar := rowOf(b, -2) + rowOf(b, -1); strings.Contains(bar, "play the song") || strings.Contains(bar, "export") || !strings.Contains(bar, "0 rip it again") {
		t.Errorf("a rip with no song offers %s", bar)
	}
}

// TestRecordsAreListedAndRemovedByName: records lists each record with what it is of
// and whether the documents in hand hold what it made, del removes those named and no
// other, all or none, and a save replaces a rip's own and leaves the rest.
func TestRecordsAreListedAndRemovedByName(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 100, 30, root)
	for i, n := range []string{"one", "two", "three"} {
		madeUp(t, a, n, filepath.Join(dir, n+".wav"), stagedRip(2+i, []string{"melody"}))
	}
	a.exec("save pattern " + filepath.Join(dir, "all.toml"))
	b := rooted(t, 100, 30, root)
	madeUp(t, b, "one", filepath.Join(dir, "one.wav"), stagedRip(2, []string{"melody"}))
	os.Remove(filepath.Join(dir, "two.wav"))
	b.exec("save pattern " + filepath.Join(dir, "one.toml"))
	b.log.lines = nil
	b.exec("records")
	log := logOf(b)
	for _, want := range []string{"one  2 bars of " + filepath.Join(dir, "one.wav") + " · kept ", "· its patterns are in hand", "two  3 bars of " + filepath.Join(dir, "two.wav") + ", which is gone",
		"· its patterns are not in the documents in hand", " with all.toml · ", " with one.toml · its patterns are in hand", "4 records in ", ", 2 of patterns the documents in hand do not hold"} {
		if !strings.Contains(log, want) {
			t.Errorf("records lacks %q:\n%s", want, log)
		}
	}
	names := func() string {
		var out []string
		files, _ := os.ReadDir(filepath.Join(root, ripRecordDir))
		for _, f := range files {
			out = append(out, f.Name())
		}
		return strings.Join(out, " ")
	}
	all := names()
	if err := b.exec("records del two four"); err == nil || names() != all {
		t.Errorf("a name of no record: %v, left %s", err, names())
	}
	if err := b.exec("records del two three"); err != nil || names()+" three.json two.json" != all {
		t.Errorf("two named: %v, left %s of %s", err, names(), all)
	}
}

// TestAKeptRipIsNotSaidLost: a quit over a verb and a close name as unwritten no rip
// whose record is kept, and one whose record is not.
func TestAKeptRipIsNotSaidLost(t *testing.T) {
	dir := t.TempDir()
	a := rooted(t, 100, 30, dir)
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), stagedRip(2, []string{"melody"}))
	if got := a.unkept(); !strings.Contains(got, "what rip heard of take") {
		t.Errorf("before a save: %q", got)
	}
	a.exec("save pattern " + filepath.Join(dir, "music.toml"))
	if got := a.unkept(); got != "" {
		t.Errorf("its record kept: %q", got)
	}
}

// TestTheGridSaysTheTempoItsBeatsFallAt: a rip under a tempo typed that its beats do not
// fall at says so in its grid's row, and one that they do says nothing of it.
func TestTheGridSaysTheTempoItsBeatsFallAt(t *testing.T) {
	r := synthRip(4, []string{"melody"})
	if got := gridLine(r, true); strings.Contains(got, "bpm") {
		t.Errorf("beats at the rip's tempo: %s", got)
	}
	r.BPM = 100
	if got := gridLine(r, true); !strings.Contains(got, "which is 120 bpm, not 100") {
		t.Errorf("beats at another: %s", got)
	}
}

// TestARipAgainIsGivenItsRecordsPasses: a rip again typed over the rip of an earlier
// session, not brought back first, is given the passes its record holds, and a save
// then keeps them.
func TestARipAgainIsGivenItsRecordsPasses(t *testing.T) {
	dir := t.TempDir()
	a := rooted(t, 100, 30, t.TempDir())
	wav, pats := filepath.Join(dir, "take.wav"), filepath.Join(dir, "take.toml")
	shortTake(t, a.s, wav)
	ripIn(t, a, wav, "take")
	rp := a.s.rips["take"]
	bpb := rp.rip.Meter.Steps() / rp.rip.Meter.Beat()
	taps := slices.Clone(rp.rip.Beats[bpb : 2*bpb])
	rp.passes = []ripPass{{what: doubtBeat, from: 1, to: 2, line: "pass take beat 2 2", at: taps, of: rp.sum}}
	runs(t, a, "save pattern "+pats)
	delete(a.s.rips, "take") // as the next day finds it
	a.exec("rip " + wav + " take again")
	settle(t, a)
	if got := a.s.rips["take"]; got == nil || got == rp || len(got.passes) != 1 || got.passes[0].what != doubtBeat || got.passes[0].from != 1 {
		t.Fatalf("the rip again's passes: %+v\n%s", got, logOf(a))
	}
	press(a, terminal.KeyCtrlZ, 0)
	if a.s.rips["take"] != nil || strings.Contains(logOf(a), "nothing to undo") {
		t.Errorf("^Z took back no more than a part of the rip again:\n%s", logOf(a))
	}
	press(a, terminal.KeyCtrlY, 0)
	runs(t, a, "save pattern "+pats)
	if rec, _, err := a.s.ripRecordOf("take"); err != nil || len(rec.Passes) != 1 {
		t.Errorf("the record kept after it: %v, %+v", err, rec)
	}
}

// TestAScriptsRipIsReadAgain: a rip a script made of a file named from the script's own
// folder is corrected from Rip as any other.
func TestAScriptsRipIsReadAgain(t *testing.T) {
	dir := t.TempDir()
	scoreFile(t, filepath.Join(dir, "tune.mid"))
	writeFile(t, filepath.Join(dir, "go.slab"), "rip tune.mid tune\n")
	a := rooted(t, 100, 30, t.TempDir())
	a.exec("run " + filepath.Join(dir, "go.slab"))
	settle(t, a)
	press(a, terminal.KeyTab, 0)
	starts(a, '6')
	settle(t, a)
	if rp := a.s.rips["tune"]; rp == nil || !rp.opts.nodrums || strings.Contains(logOf(a), "error:") {
		t.Errorf("6 on a script's rip:\n%s", logOf(a))
	}
}

// TestASongStandsThoughItsScoreFails: a song compress wrote before it could not score
// it, a score of under four seconds, is its rip's own, and Rip plays it.
func TestASongStandsThoughItsScoreFails(t *testing.T) {
	mid := filepath.Join(t.TempDir(), "riff.mid")
	a := newApp(t, 100, 30)
	runs(t, a, "bpm 200", "new pattern p", "set p.steps 32", "add p.track.0.event", "set p.track.0.event.1.pos 16", "write p "+mid)
	ripIn(t, a, mid, "riff")
	starts(a, 'c')
	settle(t, a)
	log := logOf(a)
	if !strings.Contains(log, "error: rip: the recording is shorter than four seconds") || !a.s.songs.has("riff") {
		t.Fatalf("c on a short score:\n%s", log)
	}
	if !a.s.rips["riff"].compress || strings.Contains(screenOf(a), "an earlier rip's") || !strings.HasSuffix(log, "the song riff stands all the same, with no score") {
		t.Errorf("the song it made is not its own:\n%s\n%s", log, screenOf(a))
	}
}

// TestASoundsLineSaysWhatIsKnown: a stream's recording, whose channels came mixed, is
// said to have no number of them.
func TestASoundsLineSaysWhatIsKnown(t *testing.T) {
	for channels, want := range map[int]string{0: "1.0s · 44.1 kHz", 1: "1.0s · 44.1 kHz · one channel", 2: "1.0s · 44.1 kHz · two channels, ripped as one", 6: "1.0s · 44.1 kHz · 6 channels, ripped as one"} {
		if got := soundLine(&ripped{x: make([]float64, 44100), rate: 44100, channels: channels}); got != want {
			t.Errorf("%d channels: %q, want %q", channels, got, want)
		}
	}
}

// TestARefusedRecordIsNotOfferedAgain: a rip whose record brings nothing back, its
// recording gone, says from there on which it was and what is left to do, on the row
// too, and one not gone into yet offers no key that waits for that.
func TestARefusedRecordIsNotOfferedAgain(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	doc, wav := filepath.Join(dir, "music.toml"), filepath.Join(dir, "take.wav")
	a := rooted(t, 100, 30, root)
	madeUp(t, a, "take", wav, stagedRip(2, []string{"melody"}))
	a.exec("save pattern " + doc)
	b := rooted(t, 100, 30, root)
	runs(t, b, "load pattern "+doc)
	b.view = viewRip
	press(b, terminal.KeyNone, 0)
	if scr := screenOf(b); !strings.Contains(scr, "enter brings it back whole from its record") || strings.Contains(scr, "p plays the song") {
		t.Errorf("before it is gone into:\n%s", scr)
	}
	if err := os.Remove(wav); err != nil {
		t.Fatal(err)
	}
	press(b, terminal.KeyEnter, 0)
	if scr := strings.Join(strings.Fields(screenOf(b)), ""); !strings.Contains(scr, "take.wav,whichisgone:^Opickstherecording") || strings.Contains(scr, "nothingheresays") { // wrapped anywhere
		t.Errorf("refused:\n%s", scr)
	}
	press(b, terminal.KeyRune, 'p')
	shows(t, b, "p with no song", saidRow, "no song of take is in the documents · ^O picks what it was ripped from")
	press(b, terminal.KeyEscape, 0)
	if line := rowOf(b, lineRow); strings.Contains(line, "from its record") || !strings.Contains(line, "enter goes into take, ripped in an earlier session") {
		t.Errorf("back on the row the line says %q", line)
	}
}

// TestAScoreWithNoSongIsHeardByItsNotes: on the row of rips and in its title a score
// whose song is not made is offered its notes, and its song once there is one.
func TestAScoreWithNoSongIsHeardByItsNotes(t *testing.T) {
	a := newApp(t, 100, 30)
	a.s.rips["tune"] = &ripped{rip: synthRip(2, []string{"melody"}), file: "tune.mid"}
	a.showRip("tune")
	a.view = viewRip
	press(a, terminal.KeyNone, 0)
	if scr := screenOf(a); !strings.Contains(scr, "space play") || !strings.Contains(scr, "space notes") {
		t.Errorf("with no song made:\n%s", scr)
	}
	press(a, terminal.KeyRune, ' ')
	if settle(t, a); a.s.heard.what != hearsNotes || !a.s.sounding() {
		t.Errorf("space hears %q:\n%s", a.s.heard.what, logOf(a))
	}
	a.exec("hear stop")
	a.rv.src = ""
	a.s.rips["tune"].compress = true
	a.s.songs.put(&audio.SongDef{Name: "tune", BPM: 120, Root: 40, Scale: "major", Bars: [][]string{{"", "", "", ""}}}, true)
	press(a, terminal.KeyNone, 0)
	if scr := screenOf(a); !strings.Contains(scr, "space play") || !strings.Contains(scr, "space song") {
		t.Errorf("with one:\n%s", scr)
	}
}

// TestARecordKnowsAFitFromAnEdit: the patterns a fit put on the rip's own voices are kept
// in its record as made, and one a hand edited is not.
func TestARecordKnowsAFitFromAnEdit(t *testing.T) {
	dir := t.TempDir()
	a := rooted(t, 100, 30, t.TempDir())
	rp := madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	n := slices.Sorted(maps.Keys(rp.wrote))[0]
	runs(t, a, "new voice take_melody_voice", "apply take_melody_voice", "set "+n+".track.0.instr take_melody_voice", "save pattern "+filepath.Join(dir, "music.toml"))
	made := func() bool {
		rec, _, err := a.s.ripRecordOf("take")
		if err != nil {
			t.Fatal(err)
		}
		return rec.Made[n] == a.s.entrySum(n)
	}
	if !made() {
		t.Error("a pattern on a fitted voice counts as edited")
	}
	runs(t, a, "set "+n+".track.0.event.0.vel 0.11", "save pattern")
	if made() {
		t.Error("a note edited counts as made")
	}
}

// TestAMovedRecordingsRecordIsKeptAnew: a rip made again of its recording where that was
// moved to, its patterns the same, is what ^S has to write, and its record names the file.
func TestAMovedRecordingsRecordIsKeptAnew(t *testing.T) {
	dir := t.TempDir()
	a := rooted(t, 100, 30, t.TempDir())
	rp := madeUp(t, a, "take", filepath.Join(dir, "take.wav"), stagedRip(2, []string{"melody"}))
	a.exec("save pattern " + filepath.Join(dir, "music.toml"))
	moved := filepath.Join(t.TempDir(), "take.wav")
	if err := os.Rename(rp.file, moved); err != nil {
		t.Fatal(err)
	}
	rp.file = moved
	press(a, terminal.KeyCtrlS, 0)
	if rec, _, err := a.s.ripRecordOf("take"); err != nil || rec.File != moved || len(a.s.recordsOwed()) != 0 {
		t.Errorf("^S after the move: the record of %v, %v\n%s", rec, err, logOf(a))
	}
}

// TestTwoPatternsNamedByHandAreNoRip: patterns a hand named as a rip names its own are
// no earlier session's rip, which leaves them in the group of its name.
func TestTwoPatternsNamedByHandAreNoRip(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern verse_melody_1", "new pattern verse_bass_1")
	if got := a.ripNames(); len(got) != 0 {
		t.Errorf("a rip for them: %v", got)
	}
	earlierRip(t, a, "chorus")
	if got := a.ripNames(); !slices.Equal(got, []string{"chorus"}) {
		t.Errorf("an earlier session's: %v", got)
	}
}

// TestARipThatHeardNothingOffersNothingOfIt: c, p, s, n, x, f and F on a rip of silence
// run nothing and say why, and the rows of keys name none of them.
func TestARipThatHeardNothingOffersNothingOfIt(t *testing.T) {
	a := newApp(t, 100, 30)
	r := synthRip(2, nil)
	r.Notes, r.Drums = nil, nil
	for i := range r.Bars {
		r.Bars[i] = audio.RipBar{}
	}
	a.s.rips["quiet"] = &ripped{rip: r, x: make([]float64, 500), rate: 100, channels: 1, file: "quiet.wav"}
	a.openRip("quiet")
	press(a, terminal.KeyNone, 0)
	n := len(a.log.Lines())
	for _, r := range "cpsnxfF" {
		press(a, terminal.KeyRune, r)
		if a.mode != modeNormal || a.busy != "" || !strings.Contains(rowOf(a, saidRow), "quiet heard nothing") {
			t.Errorf("%c: mode %d, busy %q, said %q", r, a.mode, a.busy, rowOf(a, saidRow))
		}
	}
	if log := strings.Join(a.log.Lines()[n:], "\n"); strings.Contains(log, "> ") {
		t.Errorf("they ran:\n%s", log)
	}
	if bar := rowOf(a, -2) + rowOf(a, -1); strings.Contains(bar, "compress") || strings.Contains(bar, "fit") || strings.Contains(bar, "export") {
		t.Errorf("offered: %q", bar)
	}
}

// TestTwoDocumentsOfOneRecordingKeepTheirOwnRips: a rip saved with one document and made
// again under other words for another has a record of each, and each document brings back
// the rip it was saved with; records lists both, by a name del takes.
func TestTwoDocumentsOfOneRecordingKeepTheirOwnRips(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 100, 30, root)
	wav, one, two := filepath.Join(dir, "take.wav"), filepath.Join(dir, "one.toml"), filepath.Join(dir, "two.toml")
	madeUp(t, a, "band/take", wav, playedRip(3, 1))
	a.exec("save pattern " + one)
	delete(a.s.rips, "band/take")
	for _, n := range a.s.ripEntries("band/take") {
		runs(t, a, "del "+n)
	}
	madeUp(t, a, "band/take", wav, playedRip(4))
	a.exec("save pattern " + two)
	for doc, bars := range map[string]int{one: 3, two: 4} {
		b := rooted(t, 100, 30, root)
		runs(t, b, "load pattern "+doc)
		b.openRip("band/take")
		if rp := b.s.rips["band/take"]; rp == nil || len(rp.rip.Bars) != bars {
			t.Errorf("%s brought back %v:\n%s", filepath.Base(doc), rp, logOf(b))
		}
	}
	a.exec("records")
	names := regexp.MustCompile(`(?m)^(band/take\S*)  `).FindAllStringSubmatch(logOf(a), -1)
	if len(names) != 2 {
		t.Fatalf("records lists %v:\n%s", names, logOf(a))
	}
	for _, n := range names {
		if err := a.exec("records del " + n[1]); err != nil {
			t.Error(err)
		}
	}
}

// TestARipBroughtBackNamesItsFileAsTyped: a recording typed by a path from the working
// folder is so named again by a rip brought back there, and by its whole path elsewhere.
func TestARipBroughtBackNamesItsFileAsTyped(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	t.Chdir(dir)
	a := rooted(t, 100, 30, root)
	madeUp(t, a, "take", "take.wav", playedRip(3, 1))
	a.exec("save pattern music.toml")
	for where, want := range map[string]string{dir: "take.wav", root: filepath.Join(dir, "take.wav")} {
		t.Chdir(where)
		b := rooted(t, 100, 30, root)
		runs(t, b, "load pattern "+filepath.Join(dir, "music.toml"), "reopen take")
		if got := b.s.rips["take"].file; got != want {
			t.Errorf("from %s the file is %q, want %q", where, got, want)
		}
	}
}

// TestAnAgreeingPassSettlesItsDoubtAtOnce: a player's answer that is the rip's own leaves
// the rip as it was, and the lines row shows its doubt settled without leaving the rip.
func TestAnAgreeingPassSettlesItsDoubtAtOnce(t *testing.T) {
	a := newApp(t, 100, 30)
	r := playedRip(3, 1)
	for i := range r.Notes { // the first line's alone are unsure
		if n := &r.Notes[i]; n.Line > 0 {
			n.Voice.Family = r.Lines[n.Line].Name
		}
	}
	madeUp(t, a, "take", filepath.Join(t.TempDir(), "take.wav"), r)
	a.openRip("take")
	a.rv.open = false
	a.render()
	if !strings.Contains(screenOf(a), "? player, bar 2") {
		t.Fatalf("no doubt to settle:\n%s", screenOf(a))
	}
	a.exec("pass take player 2 2 " + a.s.rips["take"].rip.Lines[0].Name)
	settle(t, a)
	if scr := screenOf(a); !strings.Contains(logOf(a), " left with ") || strings.Contains(scr, "? player, bar 2") || !strings.Contains(scr, "you ") {
		t.Errorf("after the answer:\n%s\n%s", scr, logOf(a))
	}
}

// TestAPatternOfOnesOwnIsAskedAboutBeforeTheSongTakesIt: c asks over a pattern a hand
// named as the song's are, which compress would remove, and Esc keeps it.
func TestAPatternOfOnesOwnIsAskedAboutBeforeTheSongTakesIt(t *testing.T) {
	a := newApp(t, 100, 30)
	madeUp(t, a, "take", filepath.Join(t.TempDir(), "take.wav"), playedRip(3, 1))
	runs(t, a, "new pattern take_melody_z")
	a.openRip("take")
	press(a, terminal.KeyRune, 'c')
	shows(t, a, "c over a pattern of one's own", lineRow, "take_melody_z is a pattern of your own, and the song's take its place")
	press(a, terminal.KeyEscape, 0)
	if !a.s.pats.has("take_melody_z") || a.busy != "" {
		t.Errorf("esc kept it %v, busy %q", a.s.pats.has("take_melody_z"), a.busy)
	}
}

// TestARecordIsReopenedByItsRipsName: a record that stands beside another of the name is
// no rip's name, and the name of two brings back neither while the documents hold none.
func TestARecordIsReopenedByItsRipsName(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	for i, n := range []string{"one", "two"} {
		a := rooted(t, 100, 30, root)
		wav := filepath.Join(dir, n+".wav")
		writeWAV(t, wav, slices.Repeat([]float64{0.1 * float64(i+1)}, 44100*6))
		madeUp(t, a, "tune", wav, playedRip(3+i, 1))
		a.exec("save pattern " + filepath.Join(dir, n+".toml"))
	}
	b := rooted(t, 100, 30, root)
	files := b.s.ripRecordFiles("tune")
	if len(files) != 2 {
		t.Fatalf("records: %v", files)
	}
	beside := recordTitle(filepath.Base(slices.MaxFunc(files, func(x, y string) int { return len(x) - len(y) })))
	if err := b.exec("reopen " + beside); err == nil || b.s.rips[beside] != nil {
		t.Errorf("reopen %s: %v", beside, err)
	}
	if err := b.exec("reopen tune"); err == nil || !strings.Contains(err.Error(), "tune names 2 rips") {
		t.Errorf("reopen of a name of two: %v", err)
	}
	if err := b.exec("records del " + beside + " " + beside); err != nil || len(b.s.ripRecordFiles("tune")) != 1 {
		t.Errorf("del of one named twice: %v, left %v", err, b.s.ripRecordFiles("tune"))
	}
}

// TestARipComesBackThoughEachPatternWasEdited: a rip whose every pattern a hand edited is
// that rip still: its record is kept so, and brings it back the next day; patterns of
// other notes under the names in another document are another's.
func TestARipComesBackThoughEachPatternWasEdited(t *testing.T) {
	for _, whole := range []bool{false, true} {
		root, dir := t.TempDir(), t.TempDir()
		music, wav := filepath.Join(dir, "music.toml"), filepath.Join(dir, "take.wav")
		writeWAV(t, wav, slices.Repeat([]float64{0.1}, 44100*6))
		edit := func(a *tuiApp) {
			for _, n := range a.s.ripWrote("take") {
				d, _ := a.s.pats.get(n)
				for i := range d.Track {
					if whole {
						d.Track[i].Event = []audio.StepDef{{Pos: 1, Deg: 6, Oct: 5, Dur: 1, Vel: 0.5}}
					} else if len(d.Track[i].Event) > 4 {
						d.Track[i].Event = d.Track[i].Event[1:]
					}
				}
				a.s.pats.markDirty(n)
			}
		}
		a := rooted(t, 100, 30, root)
		madeUp(t, a, "take", wav, playedRip(3, 1))
		if !whole {
			edit(a)
		}
		a.exec("save pattern " + music)
		if owed := a.s.recordsOwed(); len(owed) > 0 {
			t.Errorf("other notes %v: the record is not kept: %v\n%s", whole, owed, logOf(a))
		}
		b := rooted(t, 100, 30, root)
		b.exec("load pattern " + music)
		edit(b)
		if whole {
			b.s.pats.src = filepath.Join(dir, "other.toml")
		}
		if err := b.exec("reopen take"); (err != nil) != whole {
			t.Errorf("other notes %v: reopen says %v", whole, err)
		}
		if !whole && len(b.lost("take")) == 0 {
			t.Error("the edits are not known to be a hand's")
		}
	}
}

// TestACopyNamedAsTheSongsAreIsAskedAbout: a copy of a song's pattern under the song's
// next letter is a hand's own, and c asks before the song takes its place.
func TestACopyNamedAsTheSongsAreIsAskedAbout(t *testing.T) {
	a := newApp(t, 100, 30)
	madeUp(t, a, "take", filepath.Join(t.TempDir(), "take.wav"), playedRip(3, 1))
	a.openRip("take")
	starts(a, 'c')
	settle(t, a)
	runs(t, a, "cp take_melody_a take_melody_z")
	press(a, terminal.KeyRune, 'c')
	shows(t, a, "c over a copy", lineRow, "take_melody_z is a pattern of your own, and the song's take its place")
}

// TestARefinementThatKeepsNoVoicePromisesNone: where a refinement keeps no voice the
// rip's line promises none for c to put in.
func TestARefinementThatKeepsNoVoicePromisesNone(t *testing.T) {
	a := newApp(t, 100, 30)
	rp := madeUp(t, a, "take", filepath.Join(t.TempDir(), "take.wav"), playedRip(3, 1))
	a.openRip("take")
	rp.voices = "refined"
	if got := a.voicesSay(rp); got != "voices as heard (f fits them to the recording)" {
		t.Errorf("with no voice of its own: %q", got)
	}
}

// TestARipsKeyOnTheRowSaysWhereItWorks: a key of the rip pressed on the row of rips does
// nothing, and says where it works; a rip nothing names the recording of offers no 0.
func TestARipsKeyOnTheRowSaysWhereItWorks(t *testing.T) {
	a := newApp(t, 100, 30)
	earlierRip(t, a, "old")
	runs(t, a, "new pattern old_melody_1", "new pattern mine")
	a.cursorTo("mine")
	press(a, terminal.KeyTab, 0)
	shows(t, a, "a rip of its patterns alone", lineRow, "enter goes into old, ripped in an earlier session: its patterns alone are kept")
	press(a, terminal.KeyRune, 'c')
	shows(t, a, "c on a rip of its patterns alone", saidRow, "c is no key of old, ripped in an earlier session: its patterns alone are kept")
	madeUp(t, a, "take", filepath.Join(t.TempDir(), "take.wav"), playedRip(3, 1))
	a.showRip("take")
	press(a, terminal.KeyRune, 'c')
	shows(t, a, "c on one of this session", saidRow, "c is a key of the rip: enter goes into take, and it works there")
}

// TestARecordOfAFileGoneIsNotOffered: the row offers to bring back no rip whose recording
// is gone from its path.
func TestARecordOfAFileGoneIsNotOffered(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	music, wav := filepath.Join(dir, "music.toml"), filepath.Join(dir, "take.wav")
	writeWAV(t, wav, slices.Repeat([]float64{0.1}, 44100*6))
	a := rooted(t, 100, 30, root)
	madeUp(t, a, "take", wav, playedRip(3, 1))
	a.exec("save pattern " + music)
	for _, gone := range []bool{false, true} {
		if gone {
			os.Remove(wav)
		}
		b := rooted(t, 100, 30, root)
		b.exec("load pattern " + music)
		runs(t, b, "new pattern mine")
		b.cursorTo("mine")
		press(b, terminal.KeyTab, 0)
		if got := strings.Contains(rowOf(b, lineRow), "enter brings back take"); got == gone {
			t.Errorf("gone %v: %q", gone, rowOf(b, lineRow))
		}
	}
}

// TestAQuoteLeftOpenIsRefusedOnItsLine: a rip asked for under a lone quote is refused in
// words, the line open again, and nothing is run.
func TestAQuoteLeftOpenIsRefusedOnItsLine(t *testing.T) {
	a := newApp(t, 100, 30)
	wav := filepath.Join(t.TempDir(), "take.wav")
	writeWAV(t, wav, slices.Repeat([]float64{0.1}, 44100*6))
	a.promptRip(wav, "", "")
	answer(a, `"`)
	if a.mode != modePrompt || a.busy != "" || !strings.Contains(rowOf(a, saidRow), "a quote opens and none closes it") {
		t.Errorf("mode %d, busy %q, said %q", a.mode, a.busy, rowOf(a, saidRow))
	}
	if line, _, err := a.s.ripLineOf(wav, `mix12"`, ""); err != nil || !strings.HasSuffix(line, ` mix12"`) {
		t.Errorf("a quote in a word is the word's: %q, %v", line, err)
	}
}

// TestTabAfterARipIsTheListWhereverTheKeysWere: a rip asked for with the keys in the mix
// leaves Synth's keys on the list, on the rip's patterns.
func TestTabAfterARipIsTheListWhereverTheKeysWere(t *testing.T) {
	a := newApp(t, 100, 30)
	press(a, terminal.KeyRune, 'x')
	a.busy, a.busyRip, a.busyArgs, a.busyDone = "rip x take", "take", []string{"rip", "x", "take"}, make(chan error, 1)
	madeUp(t, a, "take", filepath.Join(t.TempDir(), "take.wav"), playedRip(3, 1))
	a.finishBusy(nil)
	press(a, terminal.KeyTab, 0)
	if a.focus != focusMain || a.selName() != "take_melody_1" {
		t.Errorf("focus %d on %s", a.focus, a.selName())
	}
}

// TestARefinementAsksOverNoNote: F writes the rip's voices alone, so it asks over an
// edited voice and not over a note edited in the song's patterns.
func TestARefinementAsksOverNoNote(t *testing.T) {
	for _, n := range []string{"take_melody_a", "take_melody_1", "take"} {
		if writes("refine", "take", n) {
			t.Errorf("a refinement is held to write %s", n)
		}
	}
	if !writes("refine", "take", "take_melody_voice") {
		t.Error("a refinement is held to write no voice")
	}
}

// TestARipTakenBackPlaysAtItsTempoAgain: ^Z over a rip again gives the session the tempo
// and key of the rip it brings back, and ^Y the other's, where nobody set another since.
func TestARipTakenBackPlaysAtItsTempoAgain(t *testing.T) {
	wav := filepath.Join(t.TempDir(), "take.wav")
	writeWAV(t, wav, thumpLoop())
	a := newApp(t, 120, 30)
	ripIn(t, a, wav, "take")
	at := []int{a.s.bpm, 0}
	typeIn(a, ":rip "+wav+" take bpm 77 again")
	press(a, terminal.KeyEnter, 0)
	settle(t, a)
	press(a, terminal.KeyEscape, 0)
	if at[1] = a.s.bpm; at[0] == at[1] {
		t.Fatalf("both rips are at %d bpm", at[0])
	}
	for i, k := range []terminal.Key{terminal.KeyCtrlZ, terminal.KeyCtrlY, terminal.KeyCtrlZ} {
		press(a, k, 0)
		if want := a.s.rips["take"].rip; a.s.bpm != at[i%2] || a.s.root != want.Root || a.s.scale != want.Scale {
			t.Errorf("step %d: the session is at %d bpm in %s, the rip at %d", i, a.s.bpm, a.s.keyName(), want.BPM)
		}
		shows(t, a, "taken back or made again", saidRow, []string{"undid rip", "redid rip"}[i%2])
	}
	a.exec("bpm 99")
	if press(a, terminal.KeyCtrlY, 0); a.s.bpm != 99 {
		t.Errorf("^Y went over a tempo set by hand: %d", a.s.bpm)
	}
}

// TestAHandsEditStaysAHandsThroughOtherVerbs: a pattern, a song's pattern and a voice of a
// rip edited by hand are asked about still after another rip's verb, a script and a verb
// of its own that failed, none of which wrote them.
func TestAHandsEditStaysAHandsThroughOtherVerbs(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := t.TempDir()
	madeUp(t, a, "one", filepath.Join(dir, "one.wav"), playedRip(3, 1))
	a.exec("compress one")
	settle(t, a)
	runs(t, a, "new voice one_melody_voice")
	a.sums = nil
	a.noteMade([]string{"fit", "one"}, false)
	runs(t, a, "set one_melody_1.desc mine", "set one_melody_a.desc mine", "set one_melody_voice.level 0.3")
	edited := func() string { return strings.Join(slices.Sorted(slices.Values(a.byHand(a.s.ripEntries("one")))), " ") }
	want := "one_melody_1 one_melody_a one_melody_voice"
	if got := edited(); got != want {
		t.Fatalf("edited by hand: %q, want %q", got, want)
	}
	a.sums = a.s.ripSums()
	madeUp(t, a, "two", filepath.Join(dir, "two.wav"), playedRip(3))
	script := filepath.Join(dir, "t.slab")
	os.WriteFile(script, []byte("bpm 100\n"), 0o644)
	for _, line := range []string{"compress two", "run " + script, "rip " + filepath.Join(dir, "none.wav") + " one again"} {
		a.exec(line)
		settle(t, a)
		if got := edited(); got != want {
			t.Errorf("after %s: %q, want %q", line, got, want)
		}
	}
	a.exec("compress one")
	settle(t, a)
	if got := edited(); got != "one_melody_1 one_melody_voice" {
		t.Errorf("after its own compress: %q", got)
	}
}

// TestASaveGoesOverItsOwnRecordAlone: the record of a rip in a document is written over by
// that document's next save, wherever it stands, and a moved document's by no other's.
func TestASaveGoesOverItsOwnRecordAlone(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	wav := filepath.Join(dir, "take.wav")
	writeWAV(t, wav, slices.Repeat([]float64{0.1}, 44100*6))
	day := func(doc string, r *audio.Rip) *tuiApp {
		a := rooted(t, 100, 30, root)
		madeUp(t, a, "take", wav, r)
		a.exec("save pattern " + filepath.Join(dir, doc))
		return a
	}
	day("one.toml", playedRip(3, 1))
	b := day("two.toml", playedRip(4, 1))
	os.Rename(filepath.Join(dir, "one.toml"), filepath.Join(dir, "moved.toml"))
	b.exec("pass take player 2 2 " + b.s.rips["take"].rip.Lines[0].Name)
	settle(t, b)
	b.exec("save pattern")
	if n, owed := len(b.s.ripRecordFiles("take")), b.s.recordsOwed(); n != 2 || len(owed) > 0 {
		t.Fatalf("%d records, owed %v:\n%s", n, owed, logOf(b))
	}
	for doc, bars := range map[string]int{"moved.toml": 3, "two.toml": 4} {
		c := rooted(t, 100, 30, root)
		c.exec("load pattern " + filepath.Join(dir, doc))
		if err := c.exec("reopen take"); err != nil || len(c.s.rips["take"].rip.Bars) != bars || len(c.s.rips["take"].passes) != bars-3 {
			t.Errorf("%s: %v, the rip %v", doc, err, c.s.rips["take"])
		}
	}
}

// TestARefusedRecordIsOfferedOnceItsFileIsAnother: a rip its record did not bring back, its
// recording changed, is offered again when the recording is, and said so by one screen.
func TestARefusedRecordIsOfferedOnceItsFileIsAnother(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	music, wav := filepath.Join(dir, "music.toml"), filepath.Join(dir, "take.wav")
	writeWAV(t, wav, slices.Repeat([]float64{0.1}, 44100*6))
	was := fileText(t, wav)
	a := rooted(t, 100, 30, root)
	madeUp(t, a, "take", wav, playedRip(3, 1))
	a.exec("save pattern " + music)
	writeWAV(t, wav, slices.Repeat([]float64{0.2}, 44100*6))
	b := rooted(t, 100, 30, root)
	b.exec("load pattern " + music)
	b.openRip("take")
	if b.s.rips["take"] != nil || b.bringsBack("take") {
		t.Fatalf("a changed recording's rip is offered: %s", logOf(b))
	}
	os.WriteFile(wav, []byte(was), 0o644)
	os.Chtimes(wav, time.Now(), time.Now().Add(time.Second))
	if !b.bringsBack("take") {
		t.Error("the recording is back, and the rip not offered")
	}
}

// TestTheYouRowTakesBackItsOwnPassAlone: the row of passes offers ^Z while a pass is the
// last edit, from the pass on, and not once another edit is.
func TestTheYouRowTakesBackItsOwnPassAlone(t *testing.T) {
	a := newApp(t, 160, 30)
	madeUp(t, a, "take", filepath.Join(t.TempDir(), "take.wav"), playedRip(3, 1))
	a.openRip("take")
	a.rv.open = false
	a.exec("pass take player 2 2 " + a.s.rips["take"].rip.Lines[0].Name)
	settle(t, a)
	a.rv.row = rowYou
	press(a, terminal.KeyNone, 0)
	shows(t, a, "a pass just given", lineRow, "^Z takes the last back")
	press(a, terminal.KeyRune, ' ') // which only sounds
	shows(t, a, "a pass heard", lineRow, "^Z takes the last back")
	press(a, terminal.KeyNone, 0)
	other := madeUp(t, a, "other", filepath.Join(t.TempDir(), "other.wav"), playedRip(3, 1))
	a.exec("pass other player 2 2 " + other.rip.Lines[0].Name)
	settle(t, a)
	a.openRip("take")
	a.rv.open, a.rv.row = false, rowYou
	a.render()
	if row := rowOf(a, lineRow); a.rv.name != "take" || strings.Contains(row, "^Z") {
		t.Errorf("after another rip's pass: %q", row)
	}
	line(a, "new pattern other")
	a.rv.row = rowYou
	a.render()
	if row := rowOf(a, lineRow); strings.Contains(row, "^Z") {
		t.Errorf("after another edit: %q", row)
	}
}

// TestARipComesBackAtNoTempoUnderWhatSounds: a rip brought back while a pattern is heard
// alone leaves the tempo and key, at which the mix waits for it.
func TestARipComesBackAtNoTempoUnderWhatSounds(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern one", "apply one", "play one")
	if a.setTransport(playedRip(3)) || a.s.bpm != audio.DefaultBPM {
		t.Errorf("the tempo is %d under a pattern heard alone", a.s.bpm)
	}
}

// TestAFittedRipSavedAgainWasEditedByNobody: a rip whose lines were heard in no voice of
// their own, fitted and saved, asks over no edit on the next day nor, saved again, on the
// one after; and voices fitted once more are saved with the record that speaks for them.
func TestAFittedRipSavedAgainWasEditedByNobody(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	music, sounds, wav := filepath.Join(dir, "music.toml"), filepath.Join(dir, "sounds.toml"), filepath.Join(dir, "take.wav")
	writeWAV(t, wav, slices.Repeat([]float64{0.1}, 44100*6))
	start := func() *tuiApp {
		a := rooted(t, 100, 30, root)
		a.s.files.musicTarget, a.s.files.soundsTarget = music, sounds
		return a
	}
	fit := func(a *tuiApp, level float64) {
		rp := a.s.rips["take"]
		a.sums = a.s.ripSums()
		for _, l := range ripLines(rp.rip) {
			v := &audio.VoiceDef{Name: "take_" + l.word + "_voice", Wave: "saw", Level: level}
			*l.voice = v
			a.s.voices.put(v, true)
		}
		rp.voices = "fitted"
		a.noteMade([]string{"fit", "take"}, false)
	}
	a := start()
	r := synthRip(3, []string{"melody"})
	rp := madeUp(t, a, "take", wav, r)
	rp.heard = make([]*audio.VoiceDef, len(ripLines(r)))
	fit(a, 0.5)
	a.exec("save pattern " + music)
	a.exec("save sound " + sounds)
	for day := range 3 {
		b := start()
		b.exec("load pattern " + music)
		b.exec("load sound " + sounds)
		if err := b.exec("reopen take"); err != nil {
			t.Fatal(err)
		}
		if got := b.lost("take"); len(got) > 0 {
			t.Errorf("day %d: %v were edited by hand", day, got)
		}
		if day == 1 {
			fit(b, 0.7)
		}
		b.exec(fmt.Sprintf("new pattern day%d", day))
		press(b, terminal.KeyCtrlS, 0)
		if owed := b.recordsOwed(); len(owed) > 0 {
			t.Errorf("day %d: the record is owed after ^S:\n%s", day, logOf(b))
		}
	}
}

// TestALoadLetsGoOfAnotherSongsRipOfTheName: with two documents each holding a rip of one
// name, the second loaded shows its own on the row, brings it back, and saves in peace.
func TestALoadLetsGoOfAnotherSongsRipOfTheName(t *testing.T) {
	root := t.TempDir()
	doc := map[string]string{}
	for i, song := range []string{"one", "two"} {
		dir := t.TempDir()
		wav := filepath.Join(dir, "take.wav")
		writeWAV(t, wav, slices.Repeat([]float64{0.1 * float64(i+1)}, 44100*6))
		a := rooted(t, 100, 30, root)
		madeUp(t, a, "take", wav, playedRip(3+i, 1))
		doc[song] = filepath.Join(dir, "song.toml")
		a.exec("save pattern " + doc[song])
	}
	a := rooted(t, 100, 30, root)
	a.exec("load pattern " + doc["one"])
	a.openRip("take")
	a.exec("slot 1 take_melody_1") // which the load takes out of the mix
	a.exec("load pattern " + doc["two"])
	if a.s.rips["take"] != nil || !a.bringsBack("take") {
		t.Fatalf("the first song's rip stands over the second's patterns:\n%s", logOf(a))
	}
	a.openRip("take")
	if rp := a.s.rips["take"]; rp == nil || len(rp.rip.Bars) != 4 || len(a.lost("take")) > 0 {
		t.Errorf("the second's: %v, edited %v", rp, a.lost("take"))
	}
	a.exec("new pattern other")
	a.exec("save pattern")
	if owed := a.recordsOwed(); len(owed) > 0 || strings.Contains(logOf(a), "is not kept") {
		t.Errorf("owed %v:\n%s", owed, logOf(a))
	}
	a.exec("save pattern")
	a.exec("load pattern " + doc["two"])
	if a.s.rips["take"] == nil {
		t.Error("its own document loaded again lets the rip go")
	}
}

// TestTheRipsSongLeavesTheMixAsItIs: s hears the song on the recording's clock, and a
// mix of one's own keeps its slots; F is a key once there is a song to refine.
func TestTheRipsSongLeavesTheMixAsItIs(t *testing.T) {
	a := newApp(t, 140, 30)
	madeUp(t, a, "take", filepath.Join(t.TempDir(), "take.wav"), playedRip(3, 1))
	a.openRip("take")
	offers := func(song bool) {
		t.Helper()
		if keys, _ := a.barKeys(); slices.ContainsFunc(keys, func(k keyHelp) bool { return k.keys == "F" }) != song {
			t.Errorf("a song there %v, the keys %v", song, keys)
		}
	}
	offers(false)
	starts(a, 'c')
	settle(t, a)
	offers(true)
	runs(t, a, "new pattern mine", "apply mine", "slot 0 mine")
	press(a, terminal.KeyRune, 's')
	settle(t, a)
	if a.s.heard.what != hearsSong || !a.s.sounding() || patName(a.s.slots[0]) != "mine" {
		t.Errorf("s hears %q with %s in slot 0", a.s.heard.what, patName(a.s.slots[0]))
	}
}

// TestAFitTakenBackLeavesTheRipsVoicesToo: a song made after ^Z took a fit back is on the
// voices the documents hold, and after ^Y on the fitted.
func TestAFitTakenBackLeavesTheRipsVoicesToo(t *testing.T) {
	a := newApp(t, 100, 30)
	r := synthRip(3, []string{"melody"})
	rp := madeUp(t, a, "take", filepath.Join(t.TempDir(), "take.wav"), r)
	rp.heard = make([]*audio.VoiceDef, len(ripLines(r)))
	a.openRip("take")
	fit := commands["fit"]
	defer func() { commands["fit"] = fit }()
	commands["fit"] = &command{"fit <name>", "", 1, 1, func(s *Session, f []string) error {
		for _, l := range ripLines(s.rips["take"].rip) {
			v := &audio.VoiceDef{Name: "take_" + l.word + "_voice", Wave: "saw"}
			*l.voice = v
			s.voices.put(v, true)
		}
		s.rips["take"].voices = "fitted"
		return nil
	}}
	starts(a, 'f')
	settle(t, a)
	for _, step := range []struct {
		key  terminal.Key
		held bool
	}{{terminal.KeyCtrlZ, false}, {terminal.KeyCtrlY, true}} {
		press(a, step.key, 0)
		for _, l := range ripLines(a.s.rips["take"].rip) {
			if (*l.voice != nil) != step.held || a.s.voices.has("take_"+l.word+"_voice") != step.held {
				t.Errorf("after %v line %s plays in %v, its voice there %v", step.key, l.word, *l.voice, a.s.voices.has("take_"+l.word+"_voice"))
			}
		}
	}
}

// TestAQuitWarnsOverARecordNotKept: a pass that moved no note leaves the documents as they
// were, and ^Q says that its record is not kept; ^S keeps it, and the quit is quiet.
func TestAQuitWarnsOverARecordNotKept(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 120, 30, root)
	r := playedRip(3, 1)
	for i := range r.Notes { // the first line's alone are unsure
		if n := &r.Notes[i]; n.Line > 0 {
			n.Voice.Family = r.Lines[n.Line].Name
		}
	}
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), r)
	a.exec("save pattern " + filepath.Join(dir, "music.toml"))
	a.exec("save sound " + filepath.Join(dir, "sounds.toml"))
	line(a, "pass take player 2 2 "+r.Lines[0].Name)
	settle(t, a)
	press(a, terminal.KeyCtrlQ, 0)
	if a.quit || !strings.Contains(rowOf(a, saidRow), "^Q again quits without the record of take · ^S keeps it") {
		t.Errorf("quit %v, said %q", a.quit, rowOf(a, saidRow))
	}
	press(a, terminal.KeyCtrlS, 0)
	if press(a, terminal.KeyCtrlQ, 0); !a.quit {
		t.Errorf("after ^S: %q\n%s", rowOf(a, saidRow), logOf(a))
	}
}

// TestAnotherDocumentInHandEditedNothing: with another document loaded over a rip's, its
// patterns are gone and not edited, and records says the patterns in hand are not its,
// whatever drums and voices the sounds' document holds of it.
func TestAnotherDocumentInHandEditedNothing(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	other := filepath.Join(dir, "other.toml")
	runs(t, a, "new pattern mine", "save pattern "+other)
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	runs(t, a, "new voice take_melody_voice")
	a.sums = map[string]string{}
	a.noteMade([]string{"fit", "take"}, false) // as fit leaves it
	a.exec("save pattern " + filepath.Join(dir, "music.toml"))
	a.exec("load pattern " + other)
	if got := a.lost("take"); len(got) > 0 {
		t.Errorf("edited by hand: %v", got)
	}
	a.exec("records")
	if l := logOf(a); !a.s.voices.has("take_melody_voice") || !strings.Contains(l, "· its patterns are not in the documents in hand") {
		t.Errorf("records, its voice there %v:\n%s", a.s.voices.has("take_melody_voice"), l)
	}
}

// TestCAsksOverASoundOfOnesOwn: a sound a hand named as the song's drums are is asked
// about before compress takes its name, and one the song made is not.
func TestCAsksOverASoundOfOnesOwn(t *testing.T) {
	a := newApp(t, 100, 30)
	madeUp(t, a, "take", filepath.Join(t.TempDir(), "take.wav"), playedRip(3, 1))
	runs(t, a, "new sound take_kick")
	a.openRip("take")
	press(a, terminal.KeyRune, 'c')
	shows(t, a, "c over a sound of one's own", lineRow, "take_kick is a sound of your own, and the song's drum takes its place")
	press(a, terminal.KeyEnter, 0)
	settle(t, a)
	press(a, terminal.KeyRune, 'c')
	shows(t, a, "c over what the song made", lineRow, "make a song of take")
	press(a, terminal.KeyEnter, 0)
	settle(t, a)
	a.exec("compress take nonsense")
	settle(t, a)
	if said, _, _ := a.log.newest(); strings.Contains(said, "stands all the same") {
		t.Errorf("a compress refused at its words: %q", said)
	}
}

// TestAHearStoppedLeavesSpaceWhatItHad: n stopped before it sounds leaves space on what
// the rip was heard by last.
func TestAHearStoppedLeavesSpaceWhatItHad(t *testing.T) {
	a := newApp(t, 100, 30)
	madeUp(t, a, "take", filepath.Join(t.TempDir(), "take.wav"), playedRip(3, 1))
	a.openRip("take")
	a.rv.src = "recording"
	hear := commands["hear"]
	defer func() { commands["hear"] = hear }()
	commands["hear"] = &command{hear.usage, "", hear.min, hear.max, func(*Session, []string) error { return errStopped }}
	press(a, terminal.KeyRune, 'n')
	settle(t, a)
	if a.rv.src != "recording" {
		t.Errorf("space plays %q", a.rv.src)
	}
}

// TestASongDeletedLeavesSpaceTheRecording: once the song heard last is deleted, space in
// Rip plays the recording, and the title says so.
func TestASongDeletedLeavesSpaceTheRecording(t *testing.T) {
	a := newApp(t, 120, 30)
	rp := madeUp(t, a, "take", filepath.Join(t.TempDir(), "take.wav"), playedRip(3, 1))
	a.s.songs.put(&audio.SongDef{Name: "take", BPM: 120, Root: 40, Scale: "major", Bars: [][]string{{"", "", "", ""}}}, true)
	rp.compress = true
	a.openRip("take")
	a.rv.src = "song"
	a.render()
	shows(t, a, "with its song", 2, "space song")
	a.exec("del take")
	for a.s.songs.has("take") {
		a.exec("del take")
	}
	a.render()
	shows(t, a, "without it", 2, "space recording")
	if bar := rowOf(a, -2) + rowOf(a, -1); strings.Contains(bar, "F refine") {
		t.Errorf("the song's keys: %q", bar)
	}
}

// TestRecordsGoesByWhatBringsARipBack: a rip whose every note was worked over in the
// document it was saved with is said to be in hand, as reopen brings it back.
func TestRecordsGoesByWhatBringsARipBack(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	music := filepath.Join(dir, "music.toml")
	a := rooted(t, 140, 30, root)
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("save pattern " + music)
	b := rooted(t, 140, 30, root)
	b.exec("load pattern " + music)
	for _, n := range b.s.ripWrote("take") {
		d, _ := b.s.pats.get(n)
		for i := range d.Track {
			d.Track[i].Event = []audio.StepDef{{Pos: 1, Deg: 6, Oct: 5, Dur: 1, Vel: 0.5}}
		}
	}
	b.exec("records")
	if l := logOf(b); !strings.Contains(l, "· its patterns are in hand") {
		t.Errorf("records says:\n%s", l)
	}
	if err := b.exec("reopen take"); err != nil {
		t.Error(err)
	}
}

// TestTheSoundsSaveSaysNothingOfRecords: ^S over a rip never saved, with sounds to save too
// whose file is known, says of its record that it is kept, and not before that it is not.
func TestTheSoundsSaveSaysNothingOfRecords(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	was := rooted(t, 140, 30, root) // another recording's record under the name
	madeUp(t, was, "take", filepath.Join(dir, "other.wav"), otherRip(4))
	was.exec("save pattern " + filepath.Join(dir, "other.toml"))
	a := rooted(t, 140, 30, root)
	runs(t, a, "new sound zap")
	a.exec("save sound " + filepath.Join(dir, "sounds.toml"))
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("set zap.duration 0.3")
	press(a, terminal.KeyCtrlS, 0)
	if a.mode != modePrompt || a.s.soundsModified() || strings.Contains(logOf(a), "is not kept") || strings.Contains(logOf(a), "does not say what was edited") {
		t.Errorf("after the sounds: mode %d, unsaved %v\n%s", a.mode, a.s.soundsModified(), logOf(a))
	}
	answer(a, filepath.Join(dir, "music.toml"))
	if l := logOf(a); !strings.Contains(l, "kept the record of take") {
		t.Errorf("after the patterns:\n%s", l)
	}
}

// TestARipWaitsByItsDocument: two documents each with their own state of one rip, the
// second with a pass: the first's in hand as the second is loaded waits by the first, a
// save of the second leaves its record its pass, and an undone load brings back the rip
// with its document.
func TestARipWaitsByItsDocument(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	one, two := filepath.Join(dir, "one.toml"), filepath.Join(dir, "two.toml")
	a := rooted(t, 140, 30, root)
	runs(t, a, "new pattern mine")
	r := playedRip(4, 1, 2)
	for i := range r.Notes { // of bar 3 the first line's alone are unsure
		if n := &r.Notes[i]; n.Line > 0 && int(math.Round((n.Start-r.Downbeat)/0.5))/4 == 2 {
			n.Voice.Family = r.Lines[n.Line].Name
		}
	}
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), r)
	a.exec("save pattern " + one)
	a.exec("pass take player 2 2 " + r.Lines[1].Name)
	settle(t, a)
	a.exec("save pattern " + two)
	b := rooted(t, 140, 30, root)
	passes := func() int {
		if rp := b.s.rips["take"]; rp != nil {
			return len(rp.passes)
		}
		return -1
	}
	b.exec("load pattern " + one)
	b.openRip("take")
	if passes() != 0 {
		t.Fatalf("the first's rip came back with %d passes:\n%s", passes(), logOf(b))
	}
	b.exec("load pattern " + two)
	if passes() != -1 {
		t.Errorf("the first's rip stands over the second's patterns")
	}
	b.exec("set mine.desc saved")
	b.exec("save pattern")
	b.openRip("take")
	if passes() != 1 {
		t.Fatalf("the second's rip came back with %d passes:\n%s", passes(), logOf(b))
	}
	line(b, "pass take player 3 3 "+r.Lines[0].Name) // agreed with: the record alone is owed
	settle(t, b)
	if n := passes(); n != 2 || b.s.patsModified() {
		t.Fatalf("%d passes, the patterns unsaved %v:\n%s", n, b.s.patsModified(), logOf(b))
	}
	b.s.closeEdit(true) // as the next key does
	b.exec("load pattern " + one)
	if said, _, _ := b.log.newest(); passes() != -1 || !strings.Contains(said, "^Z brings back what was not saved") {
		t.Errorf("a load over a pass no record holds: %d passes, said %q", passes(), said)
	}
	press(b, terminal.KeyCtrlZ, 0)
	if b.s.pats.src != two || passes() != 2 {
		t.Errorf("the load undone: %s in hand with %d passes", b.s.pats.src, passes())
	}
}

// TestAQuitNamesEachLoss: unsaved sounds do not hide a record that is not kept, nor does a
// take the two.
func TestAQuitNamesEachLoss(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 160, 30, root)
	r := playedRip(3, 1)
	for i := range r.Notes { // the first line's alone are unsure
		if n := &r.Notes[i]; n.Line > 0 {
			n.Voice.Family = r.Lines[n.Line].Name
		}
	}
	runs(t, a, "new sound zap", "new pattern p", "apply p")
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), r)
	a.exec("save pattern " + filepath.Join(dir, "music.toml"))
	line(a, "pass take player 2 2 "+r.Lines[0].Name)
	settle(t, a)
	press(a, terminal.KeyCtrlQ, 0)
	if a.quit || !strings.Contains(rowOf(a, saidRow), "^Q again quits without unsaved sounds, the record of take · ^S saves them") {
		t.Errorf("quit %v, said %q", a.quit, rowOf(a, saidRow))
	}
	a.quitArmed = false
	a.view = viewList
	a.cursorTo("p")
	press(a, terminal.KeyRune, 'e')
	press(a, terminal.KeyRune, 'i')
	press(a, terminal.KeyEnter, 0)
	waitFor(t, a.s.eng.IsMusicPlaying, "the take must play")
	press(a, terminal.KeyRune, 'z')
	press(a, terminal.KeyCtrlQ, 0)
	if a.quit || !strings.Contains(rowOf(a, saidRow), "^Q again quits without 1 note of a take, unsaved sounds, the record of take · enter writes the take") {
		t.Errorf("in a take: quit %v, said %q", a.quit, rowOf(a, saidRow))
	}
}

// TestADeletionAfterALoadBackIsAHands: a rip's pattern that went with its document, came
// back with it and was then deleted is an edit, which a correction asks about.
func TestADeletionAfterALoadBackIsAHands(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	one, other := filepath.Join(dir, "one.toml"), filepath.Join(dir, "other.toml")
	runs(t, a, "new pattern mine", "save pattern "+other)
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("save pattern " + one)
	a.exec("load pattern " + other)
	a.exec("load pattern " + one)
	gone := a.s.ripWrote("take")[:2]
	a.exec("del " + gone[0])
	script := filepath.Join(dir, "del.slab")
	writeFile(t, script, "del "+gone[1]+"\n")
	a.exec("run " + script)
	settle(t, a)
	if got := a.lost("take"); !slices.Contains(got, gone[0]) || !slices.Contains(got, gone[1]) {
		t.Errorf("%v deleted: said to be edited by hand: %v", gone, got)
	}
}

// TestRecordsKnowsWhichRecordingsPatternsStand: where a second recording was ripped in the
// place of a first, in one document, the first's record is not said to be in hand.
func TestRecordsKnowsWhichRecordingsPatternsStand(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 160, 30, root)
	madeUp(t, a, "take", filepath.Join(dir, "one.wav"), playedRip(3, 1))
	a.exec("save pattern " + filepath.Join(dir, "music.toml"))
	delete(a.s.rips, "take")
	for _, n := range a.s.ripWrote("take") {
		a.exec("del " + n)
	}
	writeWAV(t, filepath.Join(dir, "two.wav"), slices.Repeat([]float64{0.2}, 44100*6))
	r := playedRip(3, 1)
	for i := range r.Bars { // of other notes, and no drums
		r.Bars[i].Drums = [audio.DrumCount][]audio.Step{}
		for _, steps := range r.Bars[i].Lines {
			for k := range steps {
				steps[k].Oct++
			}
		}
	}
	madeUp(t, a, "take", filepath.Join(dir, "two.wav"), r)
	a.exec("save pattern")
	a.exec("records")
	for _, l := range a.log.Lines() {
		if strings.Contains(l, "one.wav · ") && strings.Contains(l, "in hand") && !strings.Contains(l, "not in the documents") {
			t.Errorf("of the first: %q", l)
		}
	}
	if !strings.Contains(logOf(a), ", 1 of patterns the documents in hand do not hold") {
		t.Errorf("records says:\n%s", logOf(a))
	}
	for _, f := range a.s.ripRecordFiles("take") { // the second's, whose file has a mark
		if f != a.s.ripRecordPath("take") {
			os.Remove(f)
		}
	}
	b := rooted(t, 160, 30, root)
	b.exec("load pattern " + filepath.Join(dir, "music.toml"))
	if b.bringsBack("take") {
		t.Error("the first's rip is offered over the second's patterns")
	}
	if err := b.exec("reopen take"); err == nil {
		t.Error("the first's rip comes back over the second's patterns")
	}
}

// TestEachDocumentKeepsItsRipsSongAndVoices: one rip saved in two documents, in the second
// with its song: the first's in hand as the second is loaded leaves the second its own.
func TestEachDocumentKeepsItsRipsSongAndVoices(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	one, two := filepath.Join(dir, "one.toml"), filepath.Join(dir, "two.toml")
	a := rooted(t, 140, 30, root)
	rp := madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("save pattern " + one)
	a.s.songs.put(&audio.SongDef{Name: "take", BPM: 120, Root: 40, Scale: "major", Bars: [][]string{{"", "", "", ""}}}, true)
	rp.compress = true
	a.exec("save pattern " + two)
	b := rooted(t, 140, 30, root)
	b.exec("load pattern " + one)
	b.openRip("take")
	b.exec("load pattern " + two)
	b.exec("save pattern")
	b.openRip("take")
	if rp := b.s.rips["take"]; rp == nil || !rp.compress || !b.s.songMade("take") {
		t.Errorf("the second's rip has not its song: %+v\n%s", rp != nil && rp.compress, logOf(b))
	}
}

// TestAScriptsEditLeavesNoRecordOwed: a rip's pattern a script edited is kept in its
// record as the rip made it, and once saved nothing is owed.
func TestAScriptsEditLeavesNoRecordOwed(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	script := filepath.Join(dir, "edit.slab")
	writeFile(t, script, "set take_melody_1.track.0.event.0.vel 0.31\n")
	line(a, "run "+script)
	settle(t, a)
	a.exec("save pattern " + filepath.Join(dir, "music.toml"))
	if owed := a.recordsOwed(); len(owed) > 0 || strings.Contains(logOf(a), "is not kept") {
		t.Errorf("owed %v:\n%s", owed, logOf(a))
	}
}

// TestASongIsMadeOnVoicesThereAre: compress after another sound document took the place of
// the one that held a rip's fitted voices names none of them.
func TestASongIsMadeOnVoicesThereAre(t *testing.T) {
	a := newApp(t, 100, 30)
	dir := inFolder(t, a)
	own, other := filepath.Join(dir, "own.toml"), filepath.Join(dir, "other.toml")
	runs(t, a, "new sound zap", "save sound "+other)
	rp := madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	rp.voices = "fitted"
	for _, l := range ripLines(rp.rip) {
		name := "take_" + l.word + "_voice"
		*l.voice = &audio.VoiceDef{Name: name, Wave: "square"}
		a.s.voices.put(&audio.VoiceDef{Name: name, Wave: "square"}, true)
	}
	runs(t, a, "apply all", "save sound "+own)
	for file, on := range map[string]bool{other: false, own: true} {
		a.exec("load sound " + other)
		a.exec("compress take")
		settle(t, a)
		a.exec("load sound " + file)
		a.exec("compress take")
		settle(t, a)
		if got := a.songOnVoices("take"); got != on {
			t.Errorf("with %s the song is on the fit's voices: %v\n%s", filepath.Base(file), got, logOf(a))
		}
	}
}

// TestARecordNamingItsFileAsTypedIsNotOwed: a record of version 1, which names its
// recording as it was typed, is whole: a quit asks nothing over it.
func TestARecordNamingItsFileAsTypedIsNotOwed(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	wav := filepath.Join(dir, "take.wav")
	madeUp(t, a, "take", wav, playedRip(3, 1))
	a.exec("save pattern " + filepath.Join(dir, "music.toml"))
	path := a.s.ripRecordPath("take")
	rec, err := readRipRecord(path)
	if err != nil {
		t.Fatal(err)
	}
	cwd, _ := os.Getwd()
	if rec.File, err = filepath.Rel(cwd, wav); err != nil {
		t.Skip(err)
	}
	if err := writeRipRecord(path, rec); err != nil {
		t.Fatal(err)
	}
	if owed := a.recordsOwed(); len(owed) > 0 {
		t.Errorf("owed: %v", owed)
	}
}

// TestASaveElsewhereLeavesTheFirstsPass: the same rip saved from another session with
// another document, its entries the same to the byte, leaves the first's record its pass.
func TestASaveElsewhereLeavesTheFirstsPass(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	wav, one, two := filepath.Join(dir, "take.wav"), filepath.Join(dir, "one.toml"), filepath.Join(dir, "two.toml")
	rip := func() *audio.Rip {
		r := playedRip(3, 1)
		for i := range r.Notes { // the first line's alone are unsure
			if n := &r.Notes[i]; n.Line > 0 {
				n.Voice.Family = r.Lines[n.Line].Name
			}
		}
		return r
	}
	a := rooted(t, 100, 30, root)
	r := rip()
	madeUp(t, a, "take", wav, r)
	a.exec("pass take player 2 2 " + r.Lines[0].Name) // which moves no note
	settle(t, a)
	a.exec("save pattern " + one)
	b := rooted(t, 100, 30, root)
	madeUp(t, b, "take", wav, rip())
	b.exec("save pattern " + two)
	c := rooted(t, 100, 30, root)
	c.exec("load pattern " + one)
	c.openRip("take")
	if rp := c.s.rips["take"]; rp == nil || len(rp.passes) != 1 {
		t.Errorf("the first's rip came back without its pass:\n%s", logOf(c))
	}
}

// TestASavedRipOwesNothingUnderAnotherDocument: a rip saved with its song, whose drums stay
// in the sounds as another document of patterns is loaded, is neither owed nor kept again
// with that one.
func TestASavedRipOwesNothingUnderAnotherDocument(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	other := filepath.Join(dir, "other.toml")
	runs(t, a, "new pattern mine", "save pattern "+other, "new sound take_kick")
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("save sound " + filepath.Join(dir, "sounds.toml"))
	a.exec("save pattern " + filepath.Join(dir, "music.toml"))
	a.exec("load pattern " + other)
	press(a, terminal.KeyCtrlS, 0)
	if said, _, _ := a.log.newest(); !strings.Contains(said, "nothing to save") || len(a.s.ripRecordFiles("take")) != 1 {
		t.Errorf("^S: %q, %d records", said, len(a.s.ripRecordFiles("take")))
	}
	if press(a, terminal.KeyCtrlQ, 0); !a.quit {
		t.Errorf("^Q asks %q", rowOf(a, saidRow))
	}
}

// TestAVoiceSetBackIsNoEdit: a rip's voice edited by hand, saved, taken back and saved
// again is as it was made, the next day too.
func TestAVoiceSetBackIsNoEdit(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	music, sounds := filepath.Join(dir, "music.toml"), filepath.Join(dir, "sounds.toml")
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	runs(t, a, "new voice take_melody_voice")
	a.sums = map[string]string{}
	a.noteMade([]string{"fit", "take"}, false) // as fit leaves it
	a.exec("save pattern " + music)
	a.exec("save sound " + sounds)
	line(a, "set take_melody_voice.wave square")
	a.exec("save sound")
	if len(a.lost("take")) != 1 {
		t.Fatalf("the edit is not known: %v", a.lost("take"))
	}
	press(a, terminal.KeyCtrlZ, 0)
	a.exec("save sound")
	b := rooted(t, 140, 30, root)
	b.exec("load sound " + sounds)
	b.exec("load pattern " + music)
	b.openRip("take")
	if got := b.lost("take"); b.s.rips["take"] == nil || len(got) > 0 {
		t.Errorf("the next day: said to be edited: %v\n%s", got, logOf(b))
	}
}

// TestAReloadGivesTheSavedRip: the saved document loaded again over a correction tried
// puts the corrected rip out of hand, its record as it was, and ^Z brings both back.
func TestAReloadGivesTheSavedRip(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	music, wav := filepath.Join(dir, "music.toml"), filepath.Join(dir, "take.wav")
	a := rooted(t, 140, 30, root)
	madeUp(t, a, "take", wav, playedRip(3, 1))
	a.exec("save pattern " + music)
	a.s.closeEdit(true)
	ripAgain(t, a, "take", playedRip(4, 1))
	a.s.closeEdit(true)
	a.exec("load pattern " + music)
	a.openRip("take")
	if got := a.s.rips["take"]; got == nil || len(got.rip.Bars) != 3 {
		t.Fatalf("after the reload: %+v\n%s", got, logOf(a))
	}
	press(a, terminal.KeyCtrlZ, 0)
	if got := a.s.rips["take"]; got == nil || len(got.rip.Bars) != 4 {
		t.Errorf("^Z gives back a rip of %d bars", len(got.rip.Bars))
	}
}

// TestAVoiceOfOnesOwnIsAskedAbout: a voice made by hand under the name a fit gives one is
// asked about before f writes over it and before a rip again deletes it, and one a fit
// wrote is not.
func TestAVoiceOfOnesOwnIsAskedAbout(t *testing.T) {
	a := newApp(t, 140, 30)
	r := playedRip(3, 1)
	own := "take_" + r.Lines[0].Name + "_voice"
	madeUp(t, a, "take", filepath.Join(t.TempDir(), "take.wav"), r)
	runs(t, a, "new voice "+own)
	a.openRip("take")
	press(a, terminal.KeyRune, 'f')
	if a.busy != "" || !strings.Contains(rowOf(a, lineRow), own+" is a voice of your own, and the fit's takes its place · enter fits") {
		t.Fatalf("f: busy %q, the line %q", a.busy, rowOf(a, lineRow))
	}
	press(a, terminal.KeyEscape, 0)
	if got := a.lost("take"); !slices.Equal(got, []string{own}) {
		t.Errorf("a rip again would write over %v", got)
	}
	a.sums = map[string]string{}
	a.noteMade([]string{"fit", "take"}, false) // as fit leaves it
	if got := a.lost("take"); len(got) > 0 {
		t.Errorf("the fit's own is said to be a hand's: %v", got)
	}
}

// versionOne writes the record of a rip as version 1 was, which names no document and
// holds no entry
func versionOne(t *testing.T, a *tuiApp, name string) {
	t.Helper()
	path := a.s.ripRecordPath(name)
	rec, err := readRipRecord(path)
	if err != nil {
		t.Fatal(err)
	}
	rec.Version, rec.Doc, rec.Made = 1, "", nil
	if err := writeRipRecord(path, rec); err != nil {
		t.Fatal(err)
	}
}

// TestARecordOfVersionOneIsEditedByNobody: a rip brought back from a record of version 1,
// its voices in the document since, asks about no edit, and a save of the sounds alone
// leaves the record as it is.
func TestARecordOfVersionOneIsEditedByNobody(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	music, sounds := filepath.Join(dir, "music.toml"), filepath.Join(dir, "sounds.toml")
	a := rooted(t, 140, 30, root)
	r := playedRip(3, 1)
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), r)
	runs(t, a, "new voice take_"+r.Lines[0].Name+"_voice")
	a.exec("save sound " + sounds)
	a.exec("save pattern " + music)
	versionOne(t, a, "take")
	b := rooted(t, 140, 30, root)
	b.exec("load sound " + sounds)
	b.exec("load pattern " + music)
	b.openRip("take")
	if got := b.lost("take"); b.s.rips["take"] == nil || len(got) > 0 {
		t.Fatalf("said to be a hand's: %v\n%s", got, logOf(b))
	}
	b.exec("compress take")
	settle(t, b)
	if got := b.ownVoices("take"); len(got) > 0 {
		t.Errorf("after its song said to be a hand's: %v", got)
	}
	b.sums = map[string]string{}
	runs(t, b, "set take_"+r.Lines[0].Name+"_voice.wave square")
	b.noteMade([]string{"fit", "take"}, false) // as fit leaves it
	if err := b.exec("save sound"); err != nil {
		t.Error(err)
	}
}

// TestAFitOutlivesALookAtAnotherSong: a rip ahead of its record, by a fit no save has
// kept, stands when another document is loaded and its own again.
func TestAFitOutlivesALookAtAnotherSong(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	music, other := filepath.Join(dir, "music.toml"), filepath.Join(dir, "other.toml")
	runs(t, a, "new pattern mine", "save pattern "+other)
	rp := madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	cwd, _ := os.Getwd()
	near, err := filepath.Rel(cwd, music) // as a hand types it
	if err != nil {
		near = music
	}
	a.exec("save pattern " + near)
	rp.voices = "fitted"
	a.exec("load pattern " + other)
	a.exec("load pattern " + music)
	if a.s.rips["take"] != rp {
		t.Errorf("the fitted rip is gone:\n%s", logOf(a))
	}
}

// TestARipBroughtBackGoesWithItsLoad: a rip brought back for the patterns a load put in
// hand goes as undo takes the load back, and comes again with redo.
func TestARipBroughtBackGoesWithItsLoad(t *testing.T) {
	root := t.TempDir()
	docs := map[string]string{}
	for doc, bars := range map[string]int{"one.toml": 3, "two.toml": 4} {
		dir := t.TempDir()
		a := rooted(t, 140, 30, root)
		madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(bars))
		docs[doc] = filepath.Join(dir, doc)
		a.exec("save pattern " + docs[doc])
	}
	a := rooted(t, 140, 30, root)
	line(a, "load pattern "+docs["one.toml"])
	line(a, "load pattern "+docs["two.toml"])
	a.openRip("take")
	two := a.s.rips["take"]
	if two == nil || len(two.rip.Bars) != 4 {
		t.Fatalf("two's rip is not back:\n%s", logOf(a))
	}
	press(a, terminal.KeyCtrlZ, 0)
	if rp := a.s.rips["take"]; rp != nil || a.ripOpen {
		t.Errorf("over one's patterns: a rip of %d bars, open %v", len(rp.rip.Bars), a.ripOpen)
	}
	if a.openRip("take"); a.s.rips["take"] == nil || len(a.s.rips["take"].rip.Bars) != 3 {
		t.Errorf("one's rip does not come:\n%s", logOf(a))
	}
	press(a, terminal.KeyCtrlY, 0)
	if a.s.rips["take"] != two {
		t.Error("redo of the load does not give two's rip back")
	}
	c := rooted(t, 140, 30, root)
	line(c, "load pattern "+docs["one.toml"])
	line(c, "load pattern "+docs["two.toml"])
	press(c, terminal.KeyCtrlZ, 0)
	c.openRip("take")
	if press(c, terminal.KeyCtrlY, 0); c.s.rips["take"] != nil {
		t.Errorf("redo of two's load leaves one's rip in hand:\n%s", logOf(c))
	}
	if press(c, terminal.KeyCtrlZ, 0); c.s.rips["take"] == nil || len(c.s.rips["take"].rip.Bars) != 3 {
		t.Errorf("and undo of that does not give it back:\n%s", logOf(c))
	}
	bells := filepath.Join(root, "bells.toml")
	writeFile(t, bells, "[[pattern]]\nname = \"bells\"\nsteps = 16\n")
	b := rooted(t, 140, 30, root)
	line(b, "load pattern "+docs["one.toml"])
	line(b, "merge pattern "+bells)
	b.openRip("take")
	b.s.closeEdit(true)
	if press(b, terminal.KeyCtrlZ, 0); b.s.pats.has("bells") || b.s.rips["take"] == nil {
		t.Errorf("^Z of a merge that brought nothing of it: the rip in hand %v:\n%s", b.s.rips["take"] != nil, logOf(b))
	}
}

// TestAScriptsRipIsTheOneInHand: a script that loads a document and rips a file of it
// again leaves the rip it made in hand.
func TestAScriptsRipIsTheOneInHand(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	mid, music := filepath.Join(dir, "tune.mid"), filepath.Join(dir, "music.toml")
	scoreFile(t, mid)
	a := rooted(t, 140, 30, root)
	runs(t, a, "rip "+mid+" tune", "save pattern "+music)
	b := rooted(t, 140, 30, root)
	script := filepath.Join(dir, "again.slab")
	writeFile(t, script, "load pattern music.toml\nrip tune.mid tune 1 again\n")
	b.exec("run " + script)
	settle(t, b)
	if rp := b.s.rips["tune"]; rp == nil || rp.opts.patternBars() != 1 {
		t.Errorf("the rip in hand: %+v\n%s", rp, logOf(b))
	}
}

// TestAScriptsSaveLeavesTheRecordOfAnotherRip: a script that opens another document
// holding a rip of the name in hand, and saves it, leaves that one's record its own.
func TestAScriptsSaveLeavesTheRecordOfAnotherRip(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	wav, one, two := filepath.Join(dir, "take.wav"), filepath.Join(dir, "one.toml"), filepath.Join(dir, "two.toml")
	for doc, bars := range map[string]int{one: 3, two: 4} {
		a := rooted(t, 140, 30, root)
		madeUp(t, a, "take", wav, playedRip(bars))
		a.exec("save pattern " + doc)
	}
	a := rooted(t, 140, 30, root)
	a.exec("load pattern " + one)
	a.openRip("take")
	script := filepath.Join(dir, "fix.slab")
	writeFile(t, script, "load pattern two.toml\nsave pattern\n")
	line(a, "run "+script)
	settle(t, a)
	b := rooted(t, 140, 30, root)
	b.exec("load pattern " + two)
	if b.openRip("take"); b.s.rips["take"] == nil || len(b.s.rips["take"].rip.Bars) != 4 {
		t.Errorf("two's rip does not come:\n%s", logOf(b))
	}
}

// TestACopyHoldsWhatItsRipMade: of a rip saved with a document and again with a copy of
// it, records says that the patterns of both are in hand.
func TestACopyHoldsWhatItsRipMade(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("save pattern " + filepath.Join(dir, "music.toml"))
	a.exec("save pattern " + filepath.Join(dir, "copy.toml"))
	a.exec("records")
	if l := logOf(a); !strings.Contains(l, "2 records in ") || !strings.Contains(l, ", 0 of patterns the documents in hand do not hold") {
		t.Errorf("records:\n%s", l)
	}
}

// TestARipOfNoRecordHereTakesNoneInHand: a document whose rip of a name no record here is
// of, opened with one's own rip of that name in hand, is not taken for that one's.
func TestARipOfNoRecordHereTakesNoneInHand(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	theirs := filepath.Join(dir, "theirs.toml")
	a := rooted(t, 140, 30, t.TempDir())
	madeUp(t, a, "take", filepath.Join(dir, "theirs.wav"), otherRip(4))
	a.exec("save pattern " + theirs)
	b := rooted(t, 140, 30, root)
	madeUp(t, b, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	b.exec("save pattern " + filepath.Join(dir, "own.toml"))
	b.exec("load pattern " + theirs)
	if owed := b.recordsOwed(); b.s.rips["take"] != nil || len(owed) > 0 {
		t.Errorf("one's own rip in hand %v, owed %v:\n%s", b.s.rips["take"] != nil, owed, logOf(b))
	}
	if press(b, terminal.KeyCtrlQ, 0); !b.quit {
		t.Errorf("^Q asks %q", rowOf(b, saidRow))
	}
}

// TestADeletedRipIsNotInHand: records does not count a rip whose patterns were deleted
// and saved so among those in hand, though a voice of its stands in the sounds.
func TestADeletedRipIsNotInHand(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	runs(t, a, "new pattern mine")
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	runs(t, a, "new voice take_melody_voice")
	a.exec("save pattern " + filepath.Join(dir, "music.toml"))
	for _, n := range a.s.ripEntries("take") {
		if a.s.pats.has(n) {
			runs(t, a, "del "+n)
		}
	}
	a.exec("save pattern")
	a.exec("records")
	if l := logOf(a); a.s.ripHere("take") || !strings.Contains(l, ", 1 of patterns the documents in hand do not hold") {
		t.Errorf("in hand %v:\n%s", a.s.ripHere("take"), l)
	}
}

// TestAPassGivenAnewIsOwed: a pass taken back and given otherwise, moving no note either
// time, is not the one the record holds: a quit asks, and another document loaded says it.
func TestAPassGivenAnewIsOwed(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	other := filepath.Join(dir, "other.toml")
	runs(t, a, "new pattern mine", "save pattern "+other)
	rp := madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	rp.passes = []ripPass{{what: doubtBeat, from: 1, to: 2, line: "pass take beat 2 2 2.0 2.5", at: []float64{2, 2.5}, of: rp.sum}}
	a.exec("save pattern " + filepath.Join(dir, "music.toml"))
	if owed := a.recordsOwed(); len(owed) > 0 {
		t.Fatalf("owed at once: %v", owed)
	}
	rp.passes = []ripPass{{what: doubtBeat, from: 1, to: 2, line: "pass take beat 2 2 2.1 2.6", at: []float64{2.1, 2.6}, of: rp.sum}}
	press(a, terminal.KeyCtrlQ, 0)
	if a.quit || !strings.Contains(rowOf(a, saidRow), "^Q again quits without the record of take") {
		t.Errorf("^Q: quit %v, %q", a.quit, rowOf(a, saidRow))
	}
	line(a, "load pattern "+other)
	if !strings.Contains(rowOf(a, saidRow), "^Z brings back what was not saved") {
		t.Errorf("another document: %q", rowOf(a, saidRow))
	}
}

// TestAMergedRipIsKnownByItsPatterns: a document's rip, corrected in a copy, is the
// copy's once that is merged onto it, in hand and from its record, and undo of the merge
// gives the first back.
func TestAMergedRipIsKnownByItsPatterns(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	wav, one, two := filepath.Join(dir, "take.wav"), filepath.Join(dir, "one.toml"), filepath.Join(dir, "two.toml")
	for doc, r := range map[string]*audio.Rip{one: otherRip(3), two: playedRip(3, 1)} {
		a := rooted(t, 140, 30, root)
		rp := madeUp(t, a, "take", wav, r)
		if doc == two {
			rp.passes = []ripPass{{what: doubtBeat, from: 1, to: 2, line: "pass take beat 2 2 2.0 2.5", at: []float64{2, 2.5}, of: rp.sum}}
		}
		a.exec("save pattern " + doc)
	}
	a := rooted(t, 140, 30, root)
	line(a, "load pattern "+one)
	a.openRip("take")
	first := a.s.rips["take"]
	if first == nil || len(first.passes) != 0 {
		t.Fatalf("one's rip is not back:\n%s", logOf(a))
	}
	line(a, "merge pattern "+two)
	if a.s.rips["take"] == first {
		t.Error("one's rip is in hand over two's patterns")
	}
	if a.openRip("take"); a.s.rips["take"] == nil || len(a.s.rips["take"].passes) != 1 {
		t.Errorf("two's rip does not come:\n%s", logOf(a))
	}
	a.s.closeEdit(true)
	if press(a, terminal.KeyCtrlZ, 0); a.s.rips["take"] != first {
		t.Errorf("^Z of the merge does not give one's rip back:\n%s", logOf(a))
	}
}

// TestAnEditedPatternDeletedTheNextDayIsAskedAbout: a rip's pattern edited by hand and
// saved, then deleted by a later session, is asked about before a correction brings it back.
func TestAnEditedPatternDeletedTheNextDayIsAskedAbout(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	music := filepath.Join(dir, "music.toml")
	a := rooted(t, 140, 30, root)
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("set take_melody_1.track.0.event.0.vel 0.3")
	a.exec("save pattern " + music)
	b := rooted(t, 140, 30, root)
	b.exec("load pattern " + music)
	b.openRip("take")
	b.exec("del take_melody_1")
	if got := b.lost("take"); !slices.Contains(got, "take_melody_1") {
		t.Errorf("a hand's: %v\n%s", got, logOf(b))
	}
}

// TestAMergeOfNothingOfARipLeavesItInHand: a rip whose correction no save has kept stands
// as a document that holds nothing of it is merged onto its own.
func TestAMergeOfNothingOfARipLeavesItInHand(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	music, wav := filepath.Join(dir, "music.toml"), filepath.Join(dir, "take.wav")
	friend, sounds := filepath.Join(dir, "friend.toml"), filepath.Join(dir, "sounds.toml")
	runs(t, a, "new pattern beat", "save pattern "+friend, "new sound zap", "save sound "+sounds)
	madeUp(t, a, "take", wav, playedRip(3, 1))
	a.exec("save pattern " + music)
	rp := ripAgain(t, a, "take", playedRip(4, 1))
	runs(t, a, "set beat.steps 32", "set zap.duration 0.3")
	for _, l := range []string{"merge pattern " + friend, "merge sound " + sounds} {
		if line(a, l); a.s.rips["take"] != rp {
			t.Fatalf("%s: the corrected rip is out of hand:\n%s", l, logOf(a))
		}
	}
}

// TestAFitPutAwayOwesNoRecord: a fit is owed to the rip's record while its voices are in
// the sounds, and no more once the sounds saved before it are loaded over them.
func TestAFitPutAwayOwesNoRecord(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	sounds := filepath.Join(dir, "sounds.toml")
	runs(t, a, "new sound zap", "save sound "+sounds)
	r := playedRip(3, 1)
	rp := madeUp(t, a, "take", filepath.Join(dir, "take.wav"), r)
	a.exec("save pattern " + filepath.Join(dir, "music.toml"))
	runs(t, a, "new voice take_"+r.Lines[0].Name+"_voice")
	if rp.voices = "fitted"; !slices.Equal(a.recordsOwed(), []string{"take"}) {
		t.Errorf("the fit in hand: owed %v", a.recordsOwed())
	}
	a.exec("load sound " + sounds)
	if press(a, terminal.KeyCtrlQ, 0); !a.quit {
		t.Errorf("the fit put away: ^Q asks %q", rowOf(a, saidRow))
	}
}

// TestAnUndoInAnotherDocumentLeavesARipItsSong: an edit taken back while another document
// is in hand changes nothing of a rip whose patterns and song that one does not hold.
func TestAnUndoInAnotherDocumentLeavesARipItsSong(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	music, other := filepath.Join(dir, "music.toml"), filepath.Join(dir, "other.toml")
	runs(t, a, "new pattern mine", "save pattern "+other)
	rp := madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("compress take")
	settle(t, a)
	rp.voices = "fitted"
	a.exec("save pattern " + music)
	line(a, "load pattern "+other)
	line(a, "set mine.steps 32")
	press(a, terminal.KeyCtrlZ, 0)
	line(a, "load pattern "+music)
	if got := a.s.rips["take"]; got != rp || !rp.compress || rp.voices != "fitted" || len(a.recordsOwed()) > 0 {
		t.Errorf("in hand %v, its song its own %v, its voices %q, owed %v:\n%s", got == rp, rp.compress, rp.voices, a.recordsOwed(), logOf(a))
	}
	line(a, "new pattern mine") // under sounds that hold no voice of the fit
	if press(a, terminal.KeyCtrlZ, 0); rp.voices != "fitted" {
		t.Errorf("the fit is gone from the rip: %q", rp.voices)
	}
}

// TestACorrectionWithAHandsEditIsKept: a rip corrected, one of its patterns edited by hand
// since, is what its document's record holds after a save, though the document holds all
// that the record before it made.
func TestACorrectionWithAHandsEditIsKept(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	music, wav := filepath.Join(dir, "music.toml"), filepath.Join(dir, "take.wav")
	a := rooted(t, 140, 30, root)
	madeUp(t, a, "take", wav, beatless(playedRip(3, 1)))
	a.exec("save pattern " + music)
	ripAgain(t, a, "take", playedRip(3, 1))
	a.exec("set take_beat_1.track.0.event.0.vel 0.3")
	a.exec("save pattern")
	b := rooted(t, 140, 30, root)
	b.exec("load pattern " + music)
	if b.openRip("take"); b.s.rips["take"] == nil || b.s.rips["take"].wrote["take_beat_1"] == nil {
		t.Errorf("the rip came back without its beat:\n%s", logOf(b))
	}
}

// TestADocumentsOwnRecordHoldsItsSong: of a rip saved in one document and with its song in
// another, the second's record is the one gone by there, one of the song's notes edited.
func TestADocumentsOwnRecordHoldsItsSong(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("save pattern " + filepath.Join(dir, "one.toml"))
	a.exec("compress take")
	settle(t, a)
	two := filepath.Join(dir, "two.toml")
	a.exec("save pattern " + two)
	a.exec("set take_melody_a.track.0.event.0.vel 0.3")
	a.exec("save pattern")
	if rec, _, err := a.s.ripRecordOf("take"); err != nil || rec.Doc != two || !rec.Compress || len(a.recordsOwed()) > 0 {
		t.Errorf("the record gone by: %+v, %v, owed %v", rec, err, a.recordsOwed())
	}
}

// TestALoadReadsWhetherTheSongIsThere: a rip's song that no save kept goes as its document
// is loaded again, the rip knows it and owes nothing, and undo gives both back.
func TestALoadReadsWhetherTheSongIsThere(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	music := filepath.Join(dir, "music.toml")
	rp := madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("save pattern " + music)
	a.exec("compress take")
	settle(t, a)
	line(a, "load pattern "+music)
	if owed := a.recordsOwed(); a.s.rips["take"] != rp || rp.compress || len(owed) > 0 {
		t.Errorf("in hand %v, its song its own %v, owed %v:\n%s", a.s.rips["take"] == rp, rp.compress, owed, logOf(a))
	}
	if press(a, terminal.KeyCtrlZ, 0); !rp.compress || !a.s.songs.has("take") {
		t.Errorf("^Z: the song there %v, the rip's own %v", a.s.songs.has("take"), rp.compress)
	}
}

// TestARipIsNotSaidToBeAsLeftOverAnotherState: a rip brought back over a document from
// before a correction names the patterns there that the rip its record holds never made.
func TestARipIsNotSaidToBeAsLeftOverAnotherState(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	music, before, wav := filepath.Join(dir, "music.toml"), filepath.Join(dir, "before.toml"), filepath.Join(dir, "take.wav")
	a := rooted(t, 140, 30, root)
	madeUp(t, a, "take", wav, playedRip(3, 1))
	a.exec("save pattern " + music)
	writeFile(t, before, fileText(t, music))
	ripAgain(t, a, "take", beatless(playedRip(3, 1)))
	a.exec("save pattern")
	for doc, want := range map[string]string{music: "take is back as it was left", before: "take is back as it was last kept, which made no take_beat_1"} {
		b := rooted(t, 140, 30, root)
		b.exec("load pattern " + doc)
		b.openRip("take")
		b.render()
		shows(t, b, filepath.Base(doc), saidRow, want)
	}
}

// TestARipBroughtBackTakesNoFitFromAnother: a corrected rip fitted, its saved song opened
// and the rip there brought back: undo of the load gives the first back with its fit.
func TestARipBroughtBackTakesNoFitFromAnother(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	music, wav := filepath.Join(dir, "music.toml"), filepath.Join(dir, "take.wav")
	a := rooted(t, 140, 30, root)
	madeUp(t, a, "take", wav, otherRip(3))
	a.exec("save pattern " + music)
	rp := ripAgain(t, a, "take", playedRip(3, 1))
	name := "take_" + rp.rip.Lines[0].Name + "_voice"
	runs(t, a, "new voice "+name)
	rp.voices, rp.rip.Lines[0].Voice = "fitted", &audio.VoiceDef{Name: name, Wave: "square"}
	a.sums = map[string]string{}
	a.noteMade([]string{"fit", "take"}, false)
	line(a, "load pattern "+music)
	if a.openRip("take"); a.s.rips["take"] == nil || a.s.rips["take"] == rp {
		t.Fatalf("the saved rip is not back:\n%s", logOf(a))
	}
	if press(a, terminal.KeyCtrlZ, 0); a.s.rips["take"] != rp || rp.voices != "fitted" || rp.rip.Lines[0].Voice == nil {
		t.Errorf("^Z: the first in hand %v, its voices %q", a.s.rips["take"] == rp, rp.voices)
	}
}

// TestARecordJustKeptIsTheOneGoneBy: a rip with a pattern edited by hand, saved in one
// document with its song and in another without it, owes neither a record.
func TestARecordJustKeptIsTheOneGoneBy(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	line(a, "set take_beat_1.track.0.event.0.vel 0.3")
	a.exec("compress take")
	settle(t, a)
	a.exec("save pattern " + filepath.Join(dir, "one.toml"))
	a.exec("save pattern")
	a.s.closeEdit(true)
	press(a, terminal.KeyCtrlZ, 0)
	if a.s.songs.has("take") {
		t.Fatal("the song is there still")
	}
	two := filepath.Join(dir, "two.toml")
	a.exec("save pattern " + two)
	if rec, _, err := a.s.ripRecordOf("take"); err != nil || rec.Doc != two || rec.Made["take_beat_1"] != "" || len(a.recordsOwed()) > 0 {
		t.Errorf("gone by the record of %+v, %v, owed %v:\n%s", rec, err, a.recordsOwed(), logOf(a))
	}
}

// TestACorrectionThatMovesNothingIsOwed: a rip corrected so that its patterns come out the
// same, its tempo by a beat a minute, is not what its record holds till it is saved again.
func TestACorrectionThatMovesNothingIsOwed(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	music, wav := filepath.Join(dir, "music.toml"), filepath.Join(dir, "take.wav")
	a := rooted(t, 140, 30, root)
	madeUp(t, a, "take", wav, playedRip(3, 1))
	a.exec("save pattern " + music)
	next := playedRip(3, 1)
	next.BPM++
	ripAgain(t, a, "take", next).opts.bpm = next.BPM
	if owed := a.recordsOwed(); !slices.Equal(owed, []string{"take"}) {
		t.Fatalf("owed %v", owed)
	}
	press(a, terminal.KeyCtrlS, 0)
	b := rooted(t, 140, 30, root)
	b.exec("load pattern " + music)
	if b.openRip("take"); b.s.rips["take"] == nil || b.s.rips["take"].rip.BPM != next.BPM {
		t.Errorf("the next day at another tempo:\n%s", logOf(b))
	}
	b.s.rips["take"].opts.again = false // as it was first ripped
	if owed := b.recordsOwed(); len(owed) > 0 {
		t.Errorf("the same words but again's: owed %v", owed)
	}
}

// TestTwoScoresOfOneNameAreToldApart: of two scores of one file's name in two songs'
// folders, the rip in hand goes as the other song is loaded.
func TestTwoScoresOfOneNameAreToldApart(t *testing.T) {
	root := t.TempDir()
	docs := []string{}
	for i := range 2 {
		dir := t.TempDir()
		mid, music := filepath.Join(dir, "tune.mid"), filepath.Join(dir, "music.toml")
		scoreUp(t, mid, 5*i) // of the same tempo and length
		a := rooted(t, 140, 30, root)
		runs(t, a, "rip "+mid+" tune", "save pattern "+music)
		docs = append(docs, music)
	}
	a := rooted(t, 140, 30, root)
	a.exec("load pattern " + docs[0])
	a.openRip("tune")
	first := a.s.rips["tune"]
	a.exec("load pattern " + docs[1])
	if first == nil || a.s.rips["tune"] == first {
		t.Errorf("the first's rip %v stands over the second's patterns:\n%s", first, logOf(a))
	}
}

// TestTheFilesAskOverAnUnsavedRecord: a document opened from the files asks first where a
// rip in hand is ahead of its record and the load takes it out of hand, and not where the
// document is its own and only its voices are unsaved.
func TestTheFilesAskOverAnUnsavedRecord(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	music, other := filepath.Join(dir, "music.toml"), filepath.Join(dir, "other.toml")
	runs(t, a, "new pattern mine", "save pattern "+other)
	rp := madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("save pattern " + music)
	asked := func(file string) bool {
		t.Helper()
		press(a, terminal.KeyCtrlO, 0)
		a.files.dir = dir
		a.files.reload()
		a.files.cur = slices.IndexFunc(a.files.rows, func(r fileRow) bool { return r.name == file })
		press(a, terminal.KeyEnter, 0)
		asks := strings.Contains(rowOf(a, lineRow), "the unsaved record of take gives way to "+file+" · enter loads it · esc keeps it")
		if asks != (a.mode == modeAsk) {
			t.Fatalf("over %s:\n%s", file, screenOf(a))
		}
		if asks {
			press(a, terminal.KeyEscape, 0)
			press(a, terminal.KeyEscape, 0)
		}
		return asks
	}
	runs(t, a, "new voice take_melody_voice")
	rp.voices = "fitted"
	if !asked("other.toml") || asked("music.toml") {
		t.Error("the fit: another document asks, its own does not")
	}
	if a.s.rips["take"] != rp {
		t.Errorf("its own document over itself takes the fitted rip away:\n%s", logOf(a))
	}
	for what, ahead := range map[string]func(*ripped){ // which moved no note
		"a correction": func(rp *ripped) { rp.rip.BPM++ },
		"a pass": func(rp *ripped) {
			rp.passes = append(rp.passes, ripPass{what: doubtBeat, from: 1, to: 1, at: []float64{0.5, 1}})
		},
	} {
		if a.openRip("take"); a.s.rips["take"] == nil {
			t.Fatalf("no rip in hand:\n%s", logOf(a))
		}
		ahead(a.s.rips["take"])
		if !asked("music.toml") {
			t.Errorf("its own document over %s asks nothing", what)
		}
		if a.exec("load pattern " + music); a.s.rips["take"] != nil {
			t.Errorf("the document loaded over itself keeps %s that was not saved", what)
		}
	}
}

// TestOfTwoRecordsTheOneLackedLeastOfIsGoneBy: of two versions of a rip, one with no beat,
// a document moved since it was saved has back the one it holds whole, however new the
// other's record is.
func TestOfTwoRecordsTheOneLackedLeastOfIsGoneBy(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	wav, still, moved := filepath.Join(dir, "take.wav"), filepath.Join(dir, "still.toml"), filepath.Join(dir, "moved.toml")
	a := rooted(t, 140, 30, root)
	madeUp(t, a, "take", wav, beatless(playedRip(3, 1)))
	a.exec("save pattern " + still)
	hour := time.Now().Add(-time.Hour)
	for _, f := range a.s.ripRecordFiles("take") {
		if err := os.Chtimes(f, hour, hour); err != nil {
			t.Fatal(err)
		}
	}
	ripAgain(t, a, "take", playedRip(3, 1))
	a.exec("save pattern " + filepath.Join(dir, "whole.toml"))
	if err := os.Rename(still, moved); err != nil {
		t.Fatal(err)
	}
	b := rooted(t, 140, 30, root)
	b.exec("load pattern " + moved)
	b.openRip("take")
	if rp := b.s.rips["take"]; rp == nil || len(b.s.ripRecordFiles("take")) != 2 || len(rp.wrote) != len(a.s.pats.byName)-1 {
		t.Errorf("the rip brought back: %+v\n%s", rp, logOf(b))
	}
}

// TestASongIsOfEachRipThatMadeIt: a song that stands to the byte is that of each rip it
// was made of, one brought back twice from its record among them.
func TestASongIsOfEachRipThatMadeIt(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	wav, music := filepath.Join(dir, "take.wav"), filepath.Join(dir, "music.toml")
	a := rooted(t, 140, 30, root)
	madeUp(t, a, "take", wav, playedRip(3, 1))
	a.exec("compress take")
	settle(t, a)
	a.exec("save pattern " + music)
	a = rooted(t, 140, 30, root)
	a.exec("load pattern " + music)
	a.openRip("take")
	first := a.s.rips["take"]
	a.s.closeEdit(true)
	ripAgain(t, a, "take", otherRip(3))
	a.s.closeEdit(true)
	a.exec("load pattern " + music)
	a.openRip("take")
	press(a, terminal.KeyCtrlZ, 0)
	press(a, terminal.KeyCtrlZ, 0)
	if first == nil || a.s.rips["take"] != first || !first.compress {
		t.Errorf("the first rip in hand %v, its song its own %v:\n%s", a.s.rips["take"] == first, first != nil && first.compress, logOf(a))
	}
}

// TestAPassIsTheSameHoweverItsTapsAreWritten: a tap read back from a line, to the
// millisecond, is the one a record holds; one further off is another.
func TestAPassIsTheSameHoweverItsTapsAreWritten(t *testing.T) {
	rec := &ripRecord{Passes: []ripPassRecord{{What: doubtBeat, From: 1, To: 2, At: []float64{1.23449, 2}}}}
	for _, c := range []struct {
		at   float64
		same bool
	}{{1.234, true}, {1.23449, true}, {1.244, false}} {
		if rp := (&ripped{passes: []ripPass{{what: doubtBeat, from: 1, to: 2, at: []float64{c.at, 2}}}}); rec.passed(rp) != c.same {
			t.Errorf("a tap at %g is the one at 1.23449: %v", c.at, !c.same)
		}
	}
}

// TestAScriptsMergeIsAMergeTyped: a script that merges another version of a rip leaves no
// star on what it brought as it was, and takes the first out of hand; one that edits a rip
// ahead of its record, a merge of nothing of it beside, leaves it there.
func TestAScriptsMergeIsAMergeTyped(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	wav, one, two := filepath.Join(dir, "take.wav"), filepath.Join(dir, "one.toml"), filepath.Join(dir, "two.toml")
	beats, merge, edit := filepath.Join(dir, "beats.toml"), filepath.Join(dir, "merge.slab"), filepath.Join(dir, "edit.slab")
	a := rooted(t, 140, 30, root)
	runs(t, a, "new pattern mine", "save pattern "+beats)
	madeUp(t, a, "take", wav, playedRip(3, 1))
	a.exec("save pattern " + one)
	first := a.s.rips["take"]
	ripAgain(t, a, "take", playedRip(4, 1))
	a.exec("save pattern " + two)
	writeFile(t, merge, "merge pattern "+two+"\n")
	writeFile(t, edit, "merge pattern "+beats+"\nset take_melody_1.track.0.event.0.vel 0.3\n")
	a.exec("load pattern " + one)
	a.exec("apply all")
	a.s.rips["take"] = first
	line(a, "run "+merge)
	settle(t, a)
	if a.s.rips["take"] != nil || a.s.pats.isDirty("mine") || !a.s.pats.isDirty("take_melody_1") {
		t.Errorf("the first in hand %v, mine starred %v:\n%s", a.s.rips["take"] != nil, a.s.pats.isDirty("mine"), logOf(a))
	}
	a.exec("load pattern " + one)
	a.openRip("take")
	ahead := ripAgain(t, a, "take", otherRip(3))
	line(a, "run "+edit)
	settle(t, a)
	if a.s.rips["take"] != ahead {
		t.Errorf("an edit takes the corrected rip out of hand:\n%s", logOf(a))
	}
}

// TestADeletionOutlivesALookAtAnotherVersion: a pattern of a rip deleted by hand is known
// as an edit still once a document that has it was opened and its own is opened again.
func TestADeletionOutlivesALookAtAnotherVersion(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	one, two := filepath.Join(dir, "one.toml"), filepath.Join(dir, "two.toml")
	a := rooted(t, 140, 30, root)
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	for _, l := range []string{"save pattern " + two, "del take_beat_1", "save pattern " + one, "load pattern " + two, "load pattern " + one} {
		a.exec(l)
	}
	if a.openRip("take"); !slices.Equal(a.lost("take"), []string{"take_beat_1"}) {
		t.Errorf("edited: %v\n%s", a.lost("take"), logOf(a))
	}
	a.exec("load pattern " + two)
	if a.openRip("take"); len(a.lost("take")) > 0 {
		t.Errorf("edited in the document that has it: %v", a.lost("take"))
	}
	for _, l := range []string{"builtin pattern", "load pattern " + one} { // by way of one with neither
		a.exec(l)
	}
	if a.openRip("take"); !slices.Equal(a.lost("take"), []string{"take_beat_1"}) {
		t.Errorf("edited, by way of the built-ins: %v\n%s", a.lost("take"), logOf(a))
	}
}

// TestARecordingIsHeldOnce: the rips undo can give back of one recording, corrected and
// brought back from its record, hold its samples once.
func TestARecordingIsHeldOnce(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	music := filepath.Join(dir, "music.toml")
	a := rooted(t, 140, 30, root)
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("save pattern " + music)
	for i := range 3 {
		rec, err := a.s.readRecording(a.s.rips["take"].file)
		if err != nil {
			t.Fatal(err)
		}
		was := a.s.rips["take"]
		ripAgain(t, a, "take", playedRip(4+i, 1)).x = rec.x // read anew, as rip ... again does
		if a.noteDocs(); a.made.docs[was] != music {
			t.Fatalf("the rip a correction replaced is forgotten as its edit is made: of %q", a.made.docs[was])
		}
		a.s.closeEdit(true)
	}
	a.exec("load pattern " + music)
	a.openRip("take")
	held, rips := map[*float64]bool{&a.s.rips["take"].x[0]: true}, 1
	for _, e := range a.s.hist.edits {
		for _, u := range e.docs {
			if r, ok := u.(*ripsEdit); ok {
				for _, rp := range r.was {
					if rp != nil {
						held[&rp.x[0]], rips = true, rips+1
					}
				}
			}
		}
	}
	if len(held) != 1 || rips < 5 {
		t.Errorf("%d rips hold the samples %d times", rips, len(held))
	}
}

// ripAhead is a rip under take, saved with music, and a correction of it no save has kept
func ripAhead(t *testing.T, a *tuiApp, dir string) (ahead *ripped, music string) {
	t.Helper()
	music = filepath.Join(dir, "music.toml")
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("save pattern " + music)
	ahead = ripAgain(t, a, "take", playedRip(4, 1))
	a.s.closeEdit(true)
	return ahead, music
}

// TestAScriptThatLoadsNoPatternsLeavesTheRipInHand: a script whose load fails, one that
// loads a sounds' file by its name alone, and one beside a recording of the same file's
// name each leave a corrected rip as it was, asked about over no pattern.
func TestAScriptThatLoadsNoPatternsLeavesTheRipInHand(t *testing.T) {
	root, dir, far := t.TempDir(), t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	kit := filepath.Join(dir, "kit.toml")
	runs(t, a, "new sound zap", "save sound "+kit)
	ahead, _ := ripAhead(t, a, dir)
	writeWAV(t, filepath.Join(far, "take.wav"), make([]float64, 44100*5))
	ahead.file = "take.wav" // as typed from its own folder
	for i, lines := range []string{"load pattern missing.toml\n", "load kit.toml\nnew pattern x\n", "new pattern hat\n"} {
		script := filepath.Join([]string{dir, dir, far}[i], "do.slab")
		writeFile(t, script, lines)
		line(a, "run "+script)
		settle(t, a)
		if a.s.rips["take"] != ahead || ahead.file != "take.wav" || strings.Contains(logOf(a), "brings back what was not saved") {
			t.Fatalf("%q: in hand %v, of %s:\n%s", lines, a.s.rips["take"] == ahead, ahead.file, logOf(a))
		}
		if over := loadsOver(script); over[kindPattern] != (i == 0) {
			t.Errorf("%q: over the patterns %v", lines, over[kindPattern])
		}
	}
}

// TestAMergeOfOnePatternLeavesACorrectedRipInHand: a pattern of the rip as it was, merged
// back, is one pattern of its many.
func TestAMergeOfOnePatternLeavesACorrectedRipInHand(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	one := filepath.Join(dir, "one.toml")
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	runs(t, a, "save pattern "+filepath.Join(dir, "music.toml"), "write take_beat_1 "+one)
	ahead := ripAgain(t, a, "take", playedRip(4, 1))
	if len(ahead.wrote) < 2 {
		t.Fatalf("the rip has %d patterns", len(ahead.wrote))
	}
	if line(a, "merge pattern "+one); a.s.rips["take"] != ahead {
		t.Errorf("the corrected rip is out of hand:\n%s", logOf(a))
	}
}

// TestAFitStandsWhicheverSoundsAreInHand: another sounds' document opened, taken back and
// opened again leaves a rip fitted, and owed no record; undo of the fit itself does not.
func TestAFitStandsWhicheverSoundsAreInHand(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	own, other := filepath.Join(dir, "own.toml"), filepath.Join(dir, "other.toml")
	runs(t, a, "new sound zap", "save sound "+other)
	rp := madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.s.closeEdit(true)
	runs(t, a, "new voice take_melody_voice")
	rp.voices = "fitted"
	a.noteMade([]string{"fit", "take"}, false) // as fit leaves it
	a.s.closeEdit(true)
	a.exec("save sound " + own)
	a.exec("save pattern " + filepath.Join(dir, "music.toml"))
	a.exec("load sound " + other)
	for _, k := range []terminal.Key{terminal.KeyCtrlZ, terminal.KeyCtrlY, terminal.KeyCtrlZ} {
		if press(a, k, 0); rp.voices != "fitted" || len(a.recordsOwed()) > 0 {
			t.Fatalf("voices %q, owed %v:\n%s", rp.voices, a.recordsOwed(), logOf(a))
		}
	}
	a.exec("load sound " + other)
	a.s.beginLine("rip") // a correction, which writes voices as heard
	ripAgain(t, a, "take", playedRip(4, 1))
	runs(t, a, "new voice take_melody_voice")
	a.s.endLine()
	a.s.closeEdit(true)
	for range 2 {
		if a.exec("undo"); a.s.rips["take"] != rp || rp.voices != "fitted" {
			t.Errorf("the correction taken back: voices %q", rp.voices)
		}
	}
	a.exec("redo 2")
	if a.exec("undo 3"); a.s.rips["take"] != rp || rp.voices != "" {
		t.Errorf("the fit taken back: voices %q:\n%s", rp.voices, logOf(a))
	}
}

// TestASongDeletedAndSavedIsOwedNothing: a rip whose song a hand deleted is kept as one
// with no song, and another document looked at leaves nothing to ask.
func TestASongDeletedAndSavedIsOwedNothing(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	music, other := filepath.Join(dir, "music.toml"), filepath.Join(dir, "other.toml")
	runs(t, a, "new pattern mine", "save pattern "+other)
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("compress take")
	settle(t, a)
	for _, l := range []string{"save pattern " + music, "del take", "save pattern " + music, "load pattern " + other, "load pattern " + music} {
		if a.exec(l); len(a.recordsOwed()) > 0 && !strings.HasPrefix(l, "del") {
			t.Errorf("%s: owed %v", l, a.recordsOwed())
		}
	}
}

// TestARipAScriptBringsBackIsAsOneTyped: a script that opens a song and reopens its rip
// leaves a hand's edit known, and undo of it gives back the rip in hand before.
func TestARipAScriptBringsBackIsAsOneTyped(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	music, two, script := filepath.Join(dir, "music.toml"), filepath.Join(dir, "two.toml"), filepath.Join(dir, "open.slab")
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("save pattern " + music)
	ripAgain(t, a, "take", playedRip(4, 1))
	a.exec("set take_melody_1.track.0.event.0.vel 0.3")
	a.exec("save pattern " + two)
	writeFile(t, script, "load pattern "+two+"\nreopen take\n")
	b := rooted(t, 140, 30, root)
	b.exec("load pattern " + music)
	b.s.closeEdit(true)
	line(b, "run "+script)
	settle(t, b)
	if rp := b.s.rips["take"]; rp == nil || len(rp.rip.Bars) != 4 || !slices.Equal(b.lost("take"), []string{"take_melody_1"}) {
		t.Fatalf("after the script: %v, edited %v:\n%s", rp != nil, b.lost("take"), logOf(b))
	}
	if press(b, terminal.KeyCtrlZ, 0); b.s.rips["take"] != nil {
		t.Errorf("undo leaves the second's rip over the first's patterns:\n%s", logOf(b))
	}
}

// TestAFitTakenBackLeavesHeardVoicesAsHeard: over voices a rip's models named, one nudged
// by hand, undo of a fit gives a rip played as heard; so does another version's sounds
// looked at under it say nothing of its own.
func TestAFitTakenBackLeavesHeardVoicesAsHeard(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	other := filepath.Join(dir, "other.toml")
	rp := madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	runs(t, a, "new voice take_melody_voice", "set take_melody_voice.wave square", "save sound "+other, "set take_melody_voice.wave saw")
	a.s.closeEdit(true)
	line(a, "set take_melody_voice.level 0.4")
	a.noteVoices() // as the start of a long verb does
	runs(t, a, "set take_melody_voice.wave triangle")
	rp.voices = "fitted"
	a.noteMade([]string{"fit", "take"}, false) // as fit leaves it
	a.s.closeEdit(true)
	line(a, "load sound "+other)
	if press(a, terminal.KeyCtrlZ, 0); rp.voices != "fitted" {
		t.Errorf("its own sounds again: %q", rp.voices)
	}
	if press(a, terminal.KeyCtrlZ, 0); rp.voices != "" {
		t.Errorf("the fit taken back: %q:\n%s", rp.voices, logOf(a))
	}
}

// TestTheSoundsSaveMarksNoPattern: the sounds saved alone leave the record of a rip with
// its patterns as they were saved, not as a hand has them.
func TestTheSoundsSaveMarksNoPattern(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("save pattern " + filepath.Join(dir, "music.toml"))
	line(a, "set take_melody_1.track.0.event.0.vel 0.3")
	a.exec("save sound " + filepath.Join(dir, "sounds.toml"))
	if rec, _, err := a.s.ripRecordOf("take"); err != nil || rec.Made["take_melody_1"] == "" {
		t.Errorf("the record has the edit no save kept: %+v, %v", rec.Made, err)
	}
	a.exec("save pattern")
	if rec, _, err := a.s.ripRecordOf("take"); err != nil || rec.Made["take_melody_1"] != "" {
		t.Errorf("the record lacks the edit saved: %+v, %v", rec.Made, err)
	}
}

// TestARipInNoDocumentInHandIsOwedNothing: one fitted again whose patterns another song's
// took the place of can be kept by no save, and none asks for it.
func TestARipInNoDocumentInHandIsOwedNothing(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	other := filepath.Join(dir, "other.toml")
	runs(t, a, "new pattern mine", "save pattern "+other)
	rp := madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	voice := "take_" + rp.rip.Lines[0].Name + "_voice"
	runs(t, a, "new voice "+voice)
	rp.voices = "fitted"
	a.noteMade([]string{"rip", "take.wav", "take"}, false) // the voice a verb's
	a.exec("save pattern " + filepath.Join(dir, "music.toml"))
	a.sums = a.s.ripSums()
	runs(t, a, "set "+voice+".wave square")
	d, _ := a.s.voices.get(voice)
	d = d.Clone()
	d.Name = "" // as a fit leaves it in the rip
	*ripLines(rp.rip)[0].voice = d
	a.noteMade([]string{"fit", "take"}, false) // as a second fit leaves it
	a.s.closeEdit(true)
	if owed := a.recordsOwed(); len(owed) != 1 {
		t.Fatalf("the second fit is owed %v", owed)
	}
	a.exec("load pattern " + other)
	if owed := a.recordsOwed(); len(owed) > 0 {
		t.Errorf("owed %v", owed)
	}
}

// TestAScriptsSaveKeepsTheRipOfWhatItOpened: a rip corrected and not saved, and a script
// that opens the document as it was, whose patterns are a part of the correction's, and
// saves it: its record is of the rip that made it.
func TestAScriptsSaveKeepsTheRipOfWhatItOpened(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	music, script := filepath.Join(dir, "music.toml"), filepath.Join(dir, "fix.slab")
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), beatless(playedRip(3, 1))).opts.nodrums = true
	a.exec("save pattern " + music)
	ripAgain(t, a, "take", playedRip(3, 1))
	a.s.closeEdit(true)
	writeFile(t, script, "load pattern "+music+"\nnew pattern more\nsave pattern\n")
	line(a, "run "+script)
	settle(t, a)
	rec, _, err := a.s.ripRecordOf("take")
	if err != nil || a.s.rips["take"] != nil || slices.ContainsFunc(rec.Rip.Bars[0].Drums[:], func(hits []audio.Step) bool { return len(hits) > 0 }) {
		t.Errorf("the record %v, the corrected rip in hand %v:\n%s", err, a.s.rips["take"] != nil, logOf(a))
	}
}

// TestTheRipsOwnPatternsSayWhoseTheyAre: of two versions of a rip, the first with a song
// that stands in both documents, the second's is gone by over the second's patterns.
func TestTheRipsOwnPatternsSayWhoseTheyAre(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	two, moved := filepath.Join(dir, "two.toml"), filepath.Join(dir, "moved.toml")
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("compress take")
	settle(t, a)
	a.exec("save pattern " + filepath.Join(dir, "one.toml"))
	ripAgain(t, a, "take", playedRip(4, 1))
	a.exec("save pattern " + two)
	for _, f := range a.s.ripRecordFiles("take") { // the song's marked as edited by hand there, and put back since
		rec, err := parseRipRecord(f)
		if err != nil || rec.Doc != two {
			continue
		}
		for n := range rec.Made {
			if _, _, own := ripNamed(n); !own {
				rec.Made[n] = ""
			}
		}
		if err := writeRipRecord(f, rec); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Rename(two, moved); err != nil {
		t.Fatal(err)
	}
	b := rooted(t, 140, 30, root)
	b.exec("load pattern " + moved)
	if rec, _, err := b.s.ripRecordOf("take"); err != nil || len(rec.Rip.Bars) != 4 {
		t.Errorf("gone by a record of %d bars, %v", len(rec.Rip.Bars), err)
	}
}

// TestARecordOfVersionOneStaysItsDocuments: a rip an older stapes kept, brought back and
// saved with a document of a new name, corrected there and saved: the first's stands.
func TestARecordOfVersionOneStaysItsDocuments(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	music := filepath.Join(dir, "music.toml")
	a := rooted(t, 140, 30, root)
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("save pattern " + music)
	versionOne(t, a, "take")
	b := rooted(t, 140, 30, root)
	b.exec("load pattern " + music)
	b.openRip("take")
	b.exec("save pattern " + filepath.Join(dir, "try.toml"))
	ripAgain(t, b, "take", playedRip(4, 1))
	b.exec("save pattern")
	c := rooted(t, 140, 30, root)
	c.exec("load pattern " + music)
	if c.openRip("take"); c.s.rips["take"] == nil || len(c.s.rips["take"].rip.Bars) != 3 {
		t.Errorf("the first's rip is gone:\n%s", logOf(c))
	}
}

// TestAnotherVersionsFitIsNoHandsEdit: over one sounds file two versions of a rip share,
// the voices the second's fit wrote are nobody's edit to the first.
func TestAnotherVersionsFitIsNoHandsEdit(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	one, sounds := filepath.Join(dir, "one.toml"), filepath.Join(dir, "sounds.toml")
	a := rooted(t, 140, 30, root)
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	runs(t, a, "new voice take_melody_voice")
	a.exec("save pattern " + one)
	a.sums = a.s.ripSums()
	runs(t, a, "set take_melody_voice.wave square")
	a.s.rips["take"].voices = "fitted"
	a.noteMade([]string{"fit", "take"}, false) // as fit leaves it
	a.exec("save pattern " + filepath.Join(dir, "two.toml"))
	a.exec("save sound " + sounds)
	b := rooted(t, 140, 30, root)
	b.exec("load sound " + sounds)
	b.exec("load pattern " + one)
	if b.openRip("take"); b.s.rips["take"] == nil || len(b.lost("take")) > 0 {
		t.Errorf("said to be a hand's: %v\n%s", b.lost("take"), logOf(b))
	}
}

// TestUndoOfAScriptLeavesTheCorrectionBeforeItItsOwn: a correction by a key and at once a
// script over it: undo gives back the correction, and the next the rip before that.
func TestUndoOfAScriptLeavesTheCorrectionBeforeItItsOwn(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	music, script := filepath.Join(dir, "music.toml"), filepath.Join(dir, "fix.slab")
	first := madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("save pattern " + music)
	writeFile(t, script, "load pattern "+music+"\nnew pattern more\n")
	a.s.closeEdit(true)
	a.s.hist.press++ // as a key does, whose edit the next key's line ends
	a.s.beginLine("rip")
	second := ripAgain(t, a, "take", playedRip(4, 1))
	a.s.endLine()
	line(a, "run "+script)
	settle(t, a)
	if press(a, terminal.KeyCtrlZ, 0); a.s.rips["take"] != second {
		t.Errorf("the script taken back: the correction in hand %v", a.s.rips["take"] == second)
	}
	if press(a, terminal.KeyCtrlZ, 0); a.s.rips["take"] != first {
		t.Errorf("the correction taken back: the first in hand %v:\n%s", a.s.rips["take"] == first, logOf(a))
	}
}

// TestAMergeOfAWholeRipOverPartOfAnotherIsItsOwn: a rip's document merged over another
// recording's patterns of the name, of which it leaves as many as it brings.
func TestAMergeOfAWholeRipOverPartOfAnotherIsItsOwn(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	music := filepath.Join(dir, "music.toml")
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), otherRip(3))
	a.exec("save pattern " + music)
	b := rooted(t, 140, 30, root)
	far := filepath.Join(t.TempDir(), "take.wav")
	writeWAV(t, far, slices.Repeat([]float64{0.1}, 44100*6))
	other := madeUp(t, b, "take", far, playedRip(3, 1)) // of a beat and a melody, where the first is a melody
	if line(b, "merge pattern "+music); b.s.rips["take"] == other {
		t.Errorf("the other recording's rip stays in hand:\n%s", logOf(b))
	}
}

// TestAScriptsSongIsItsRips: a script that opens a song and makes it again of the rip in
// hand leaves it that rip's, kept and owed nothing; and a document that holds the rip's
// patterns and no song, opened with no record of its own, owes none.
func TestAScriptsSongIsItsRips(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	music, bare, script := filepath.Join(dir, "music.toml"), filepath.Join(dir, "bare.toml"), filepath.Join(dir, "song.slab")
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("save pattern " + music)
	writeFile(t, bare, fileText(t, music)) // a copy of it
	a.exec("compress take")
	settle(t, a)
	a.exec("save pattern")
	ripAgain(t, a, "take", playedRip(3, 1))
	a.s.closeEdit(true)
	writeFile(t, script, "load pattern "+music+"\ncompress take\nsave pattern\n")
	line(a, "run "+script)
	settle(t, a)
	if owed := a.recordsOwed(); len(owed) > 0 || a.s.rips["take"] == nil || !a.s.songMade("take") {
		t.Errorf("owed %v, the song its rip's %v:\n%s", owed, a.s.songMade("take"), logOf(a))
	}
	a.exec("load pattern " + bare)
	if owed := a.recordsOwed(); len(owed) > 0 {
		t.Errorf("a copy with no song is owed %v", owed)
	}
}

// TestSoundsOpenedAfterAFitSayHowTheyWereKept: the next day a rip kept as heard is fitted
// before its own sounds are opened: with them it is played as heard again.
func TestSoundsOpenedAfterAFitSayHowTheyWereKept(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	music, sounds := filepath.Join(dir, "music.toml"), filepath.Join(dir, "sounds.toml")
	a := rooted(t, 140, 30, root)
	r := playedRip(3, 1)
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), r)
	voice := "take_" + r.Lines[0].Name + "_voice"
	runs(t, a, "new voice "+voice, "save sound "+sounds)
	a.noteMade([]string{"rip", "take.wav", "take"}, false) // as the models heard it
	a.exec("save pattern " + music)
	b := rooted(t, 140, 30, root)
	b.exec("load pattern " + music)
	b.openRip("take")
	b.s.closeEdit(true)
	runs(t, b, "new voice "+voice, "set "+voice+".wave square")
	b.s.rips["take"].voices = "fitted"
	b.noteMade([]string{"fit", "take"}, false) // as fit leaves it
	b.s.closeEdit(true)
	if b.exec("load sound " + sounds); b.s.rips["take"].voices != "" {
		t.Errorf("with the voices as heard: %q", b.s.rips["take"].voices)
	}
}

// TestAPatternAHandMadeUnderARipsNameIsAHands: a beat copied under the next name of the
// rip's, saved, is asked about by a correction that day and the next, and one copied under
// a name of its song's by the song made again.
func TestAPatternAHandMadeUnderARipsNameIsAHands(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	music := filepath.Join(dir, "music.toml")
	a := rooted(t, 140, 30, root)
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("compress take")
	settle(t, a)
	a.exec("cp take_beat_1 take_beat_2")
	a.exec("cp take_beat_1 take_beat_z")
	a.exec("save pattern " + music)
	b := rooted(t, 140, 30, root)
	b.exec("load pattern " + music)
	b.openRip("take")
	for day, app := range map[string]*tuiApp{"that day": a, "the next": b} {
		if got := app.lost("take"); !slices.Equal(got, []string{"take_beat_2"}) {
			t.Errorf("%s a correction asks over %v", day, got)
		}
	}
	if rec, _, err := b.s.ripRecordOf("take"); err != nil || rec.Made["take_beat_z"] != "" || rec.Made["take_beat_a"] == "" {
		t.Errorf("the song's in the record: %v, %v", rec.Made, err)
	}
}

// TestAScriptsWorkOnTheRipInHandStands: a script that opens a copy of the document in hand
// and fits its rip there leaves that rip in hand, as it left it.
func TestAScriptsWorkOnTheRipInHandStands(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	music, script := filepath.Join(dir, "music.toml"), filepath.Join(dir, "song.slab")
	rp := madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("save pattern " + music)
	a.exec("save pattern " + filepath.Join(dir, "copy.toml"))
	writeFile(t, script, "load pattern "+music+"\ncompress take\n")
	line(a, "run "+script)
	settle(t, a)
	if a.s.rips["take"] != rp || !a.s.songMade("take") {
		t.Errorf("in hand %v, with its song %v:\n%s", a.s.rips["take"] == rp, a.s.songMade("take"), logOf(a))
	}
	ripAgain(t, a, "take", beatless(playedRip(3, 1))) // a correction, whose patterns are a part of those the script opens
	a.s.closeEdit(true)
	writeFile(t, script, "load pattern "+music+"\ncompress take\nsave pattern\n")
	line(a, "run "+script)
	settle(t, a)
	if owed := a.recordsOwed(); a.s.rips["take"] != nil || len(owed) > 0 {
		t.Errorf("the correction in hand over the first's patterns %v, owed %v:\n%s", a.s.rips["take"] != nil, owed, logOf(a))
	}
}

// TestACorrectionsPatternDeletedIsKeptSo: a rip corrected, what the correction added
// deleted by hand and saved over the document it was before: its record is kept.
func TestACorrectionsPatternDeletedIsKeptSo(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	a.s.hist.press = 1 // as at the keyboard
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), beatless(playedRip(3, 1))).opts.nodrums = true
	a.exec("save pattern " + filepath.Join(dir, "music.toml"))
	ripAgain(t, a, "take", playedRip(3, 1))
	a.exec("del take_beat_1")
	a.exec("save pattern")
	if owed := a.recordsOwed(); len(owed) > 0 || strings.Contains(logOf(a), "is not kept") {
		t.Errorf("owed %v:\n%s", owed, logOf(a))
	}
}

// TestAScriptsSaveNotesWhatAHandEdited: a pattern of a rip's song edited by hand and saved
// by a script of one's own is known for a hand's the next day.
func TestAScriptsSaveNotesWhatAHandEdited(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	music, script := filepath.Join(dir, "music.toml"), filepath.Join(dir, "keep.slab")
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("compress take")
	settle(t, a)
	a.exec("save pattern " + music)
	line(a, "set take_melody_a.track.0.event.0.vel 0.3")
	writeFile(t, script, "save pattern\n")
	line(a, "run "+script)
	settle(t, a)
	if rec, _, err := a.s.ripRecordOf("take"); err != nil || rec.Made["take_melody_a"] != "" || rec.Made["take_beat_a"] == "" {
		t.Errorf("the record: %v, %v", rec.Made, err)
	}
}

// TestADocumentAScriptOpenedKeepsItsRecord: a rip of another recording under the name, not
// saved, and a script that opens the first's document, edits its patterns and saves it.
func TestADocumentAScriptOpenedKeepsItsRecord(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	music, script := filepath.Join(dir, "music.toml"), filepath.Join(dir, "fix.slab")
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), otherRip(3)) // of one pattern
	a.exec("save pattern " + music)
	b := rooted(t, 140, 30, root)
	far := filepath.Join(t.TempDir(), "take.wav")
	writeWAV(t, far, slices.Repeat([]float64{0.1}, 44100*6))
	madeUp(t, b, "take", far, beatless(playedRip(4, 1)))
	b.s.closeEdit(true)
	writeFile(t, script, "load pattern "+music+"\nset take_melody_1.track.0.event.0.vel 0.3\nsave pattern\n")
	line(b, "run "+script)
	settle(t, b)
	if rec, _, err := b.s.ripRecordOf("take"); err != nil || len(rec.Rip.Bars) != 3 || rec.Doc != music || b.s.rips["take"] != nil {
		t.Errorf("the record of %d bars, of %q, the other's in hand %v, %v:\n%s", len(rec.Rip.Bars), rec.Doc, b.s.rips["take"] != nil, err, logOf(b))
	}
}

// TestAMergedRipWithAHandsEditIsKnown: over a correction with no beat, not saved, the
// first's document merged, its beat edited by hand: the rip in hand is not that of a beat.
func TestAMergedRipWithAHandsEditIsKnown(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	music := filepath.Join(dir, "music.toml")
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("set take_beat_1.track.0.event.0.vel 0.3")
	a.exec("save pattern " + music)
	bare := ripAgain(t, a, "take", beatless(playedRip(3, 1)))
	bare.opts.nodrums = true
	if line(a, "merge pattern "+music); a.s.rips["take"] == bare {
		t.Errorf("the rip with no beat stays in hand over one:\n%s", logOf(a))
	}
	if a.openRip("take"); a.s.rips["take"] == nil || !slices.Equal(a.lost("take"), []string{"take_beat_1"}) {
		t.Errorf("the first's rip back, edited %v:\n%s", a.lost("take"), logOf(a))
	}
}

// TestACopySavedBeforeRipIsEnteredKeepsItsRip: a song opened and saved under another name,
// the first corrected since: the copy's rip, its pass with it, is brought back; and one
// saved over another's document takes that one's record's place.
func TestACopySavedBeforeRipIsEnteredKeepsItsRip(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	music, copied := filepath.Join(dir, "music.toml"), filepath.Join(dir, "copy.toml")
	a := rooted(t, 140, 30, root)
	madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1)).passes = []ripPass{{what: doubtBeat, from: 1, to: 1, at: []float64{0.5}}}
	a.exec("save pattern " + music)
	b := rooted(t, 140, 30, root)
	b.exec("load pattern " + music)
	b.exec("save pattern " + copied)
	b.exec("load pattern " + music)
	b.openRip("take")
	ripAgain(t, b, "take", playedRip(4, 1))
	b.exec("save pattern")
	for doc, bars := range map[string]int{copied: 3, music: 4} {
		c := rooted(t, 140, 30, root)
		c.exec("load pattern " + doc)
		if c.openRip("take"); c.s.rips["take"] == nil || len(c.s.rips["take"].rip.Bars) != bars || len(c.s.rips["take"].passes) != 4-bars {
			t.Errorf("%s: its rip is not back:\n%s", filepath.Base(doc), logOf(c))
		}
	}
	d := rooted(t, 140, 30, root)
	d.exec("load pattern " + music)
	d.exec("save pattern " + copied) // over the copy
	if rec, _, err := d.s.ripRecordOf("take"); err != nil || len(rec.Rip.Bars) != 4 || len(d.s.ripRecordFiles("take")) != 2 {
		t.Errorf("over the copy: %d records, one of %d bars, %v", len(d.s.ripRecordFiles("take")), len(rec.Rip.Bars), err)
	}
}

// TestARefusedReopenLeavesUndoAsItWas: reopen typed for a rip in hand is refused, and undo
// of the load before it takes no rip along.
func TestARefusedReopenLeavesUndoAsItWas(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	a := rooted(t, 140, 30, root)
	other := filepath.Join(dir, "other.toml")
	runs(t, a, "new pattern mine", "save pattern "+other)
	rp := madeUp(t, a, "take", filepath.Join(dir, "take.wav"), playedRip(3, 1))
	a.exec("save pattern " + filepath.Join(dir, "music.toml"))
	a.exec("load pattern " + other)
	if err := a.exec("reopen take"); err == nil {
		t.Fatal("reopen of a rip in hand runs")
	}
	if a.exec("undo"); a.s.rips["take"] != rp {
		t.Errorf("the rip is gone with the load:\n%s", logOf(a))
	}
}

// TestARipMadeAgainByRedoIsAsHeard: a rip and its fit taken back in one, and the rip made
// again: it is played as heard till the fit is made again too.
func TestARipMadeAgainByRedoIsAsHeard(t *testing.T) {
	a := rooted(t, 140, 30, t.TempDir())
	a.s.beginLine("rip")
	rp := madeUp(t, a, "take", filepath.Join(t.TempDir(), "take.wav"), playedRip(3, 1))
	a.s.endLine()
	runs(t, a, "new voice take_melody_voice")
	rp.voices = "fitted"
	a.noteMade([]string{"fit", "take"}, false) // as fit leaves it
	a.exec("undo 2")
	if a.exec("redo"); a.s.rips["take"] != rp || rp.voices != "" {
		t.Errorf("the rip made again: %v, voices %q", a.s.rips["take"] == rp, rp.voices)
	}
	if a.exec("redo"); rp.voices != "fitted" {
		t.Errorf("the fit made again: voices %q", rp.voices)
	}
}
