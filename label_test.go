package stapes

import (
	"bytes"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/terminal"
)

// TestEveryFormOfNotesIsLaidOnARecording: a MIDI file, a JAMS file in either form of its
// data, a corpus label, a cut of a set and text of the notes verb's own form are each laid
// on a recording in its seconds, and heard and shown under their path.
func TestEveryFormOfNotesIsLaidOnARecording(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	dir := t.TempDir()
	wav := filepath.Join(dir, "take.wav")
	writeWAV(t, wav, make([]float64, 3*audio.AudioSampleRate))
	file := func(name, text string) string {
		at := filepath.Join(dir, name)
		if err := os.WriteFile(at, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
		return at
	}
	var mid bytes.Buffer
	notes := []audio.RipNote{{Start: 0.5, End: 1, MIDI: 69, Vel: 0.8, Program: -1}, {Start: 1, End: 1.5, MIDI: 40, Vel: 0.8, Bass: true, Program: -1}}
	if err := audio.WriteMIDI(&mid, notes, []audio.RipLine{{Name: "guitar"}}, []audio.RipHit{{Start: 0.5, Drum: audio.InstrKick, Vel: 0.8}}, 120, audio.Meter{Num: 4, Den: 4}); err != nil {
		t.Fatal(err)
	}
	const set = `{"v": 1, "clips": [{"key": "other", "sounds": [{"name": "rec", "src": {"1": "none.wav"}}]},
		{"key": "one", "wave": "x.png", "sounds": [{"name": "synth", "src": {"1": "no.wav"}}, {"name": "rec", "src": {"1": "take.wav", "0.5": "slow.wav"}}],
		"lanes": [{"name": "guitar", "c": 0, "notes": [[0.5, 1, 69, 80, "A4"]]}, {"name": "bass", "c": 1, "notes": [[1, 1.5, 40, 100]]}],
		"hits": [{"name": "cowbell", "c": 7, "marks": [[0.5, 80, "cowbell"]]}]}]}`
	for _, c := range []struct {
		file string
		cut  string
		line string // the note's over the bass
		bass bool
		drum string
	}{
		{file: file("take.mid", mid.String()), line: "guitar", bass: true, drum: "kick"},
		{file: file("rows.jams", `{"annotations": [{"namespace": "beat"}, {"namespace": "note_midi", "annotation_metadata": {"data_source": "0"}, "data": [{"time": 0.5, "duration": 0.5, "value": 69.02, "confidence": null}]}]}`), line: "part-0"},
		{file: file("columns.jams", `{"annotations": [{"namespace": "note_midi", "annotation_metadata": {"data_source": "lead guitar"}, "data": {"time": [0.5], "duration": [0.5], "value": [68.9]}}]}`), line: "lead-guitar"},
		{file: file("label.json", `{"bpm": 120, "tuning": 12, "events": [{"frame": 43, "end": 86, "drum": -1, "midi": 69, "vel": -1, "family": 1}, {"frame": 43, "end": 43, "drum": 0, "midi": 0, "vel": 0.8, "family": -1}]}`), line: "guitar", drum: "kick"},
		{file: file("review.json", set), cut: "one", line: "guitar", bass: true, drum: "cowbell"},
		{file: file("take.txt", "melody 0.5s A4 0.5s\nbass 1s E2 0.5s\n"), line: "melody", bass: true},
	} {
		name := filepath.Join(c.file, c.cut)
		runOrFatal(t, s, &out, "label "+c.file+" of "+wav+"\nhear "+name+" notes\n")
		rp := s.opened[name]
		if rp == nil || s.heard.of != rp || !s.sounding() {
			t.Errorf("%s: not heard: %s", filepath.Base(c.file), out.String())
			continue
		}
		n := rp.rip.Notes[0]
		if lineOf(rp.rip, n) != c.line || n.MIDI != 69 || math.Abs(n.Start-0.5) > 0.002 || math.Abs(n.End-1) > 0.002 || n.Vel < 0.7 {
			t.Errorf("%s: its first note is %+v on %s", filepath.Base(c.file), n, lineOf(rp.rip, n))
		}
		if got := slices.ContainsFunc(rp.rip.Notes, func(n audio.RipNote) bool { return n.Bass && n.MIDI == 40 }); got != c.bass {
			t.Errorf("%s: a bass note, %v", filepath.Base(c.file), got)
		}
		want := []string{c.line}
		if c.bass {
			want = append(want, "bass")
		}
		if c.drum != "" {
			want = append(want, c.drum)
			if hits, ok := rp.drum(c.drum); !ok || math.Abs(hits[0].Start-0.5) > 0.002 {
				t.Errorf("%s: its %s is %v", filepath.Base(c.file), c.drum, hits)
			}
		}
		if got := rp.made[hearsNotes].tracks; !slices.Equal(got, want) {
			t.Errorf("%s: it is heard as %v, not %v", filepath.Base(c.file), got, want)
		}
		runOrFatal(t, s, &out, "close "+name+"\n")
	}
	if tuned := `label.json`; true {
		runOrFatal(t, s, &out, "label "+filepath.Join(dir, tuned)+" of "+wav+"\n")
		if got := s.opened[s.laid].rip.Tuning; got != 12 {
			t.Errorf("a label at 12 cents plays at %g", got)
		}
	}
	for line, want := range map[string]string{
		"label " + file("tap.txt", "unit 250ms\nmelody x.x.\n") + " of " + wav:                               "a rhythm with no pitches",
		"label " + file("none.jams", `{"annotations": []}`) + " of " + wav:                                   "no note_midi annotation",
		"label " + file("odd.json", `{"a": 1}`) + " of " + wav:                                               "neither a corpus loop's label",
		"label " + filepath.Join(dir, "review.json") + " of " + wav + " cut third":                           `no cut "third": it has other, one`,
		"label " + filepath.Join(dir, "take.mid") + " of nothing":                                            "no recording",
		"label " + filepath.Join(dir, "take.mid") + " on " + wav:                                             "usage: label",
		"label " + file("bad.json", `{"clips": [{"key": "a", "lanes": [{"notes": [[1]]}]}]}`) + " of " + wav: "a note is [start, end, key, strength, words]",
	} {
		if err := Execute(s, line); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v, not %q", line, err, want)
		}
	}
}

// besideRip is a made-up rip of a melody and a kick as twoLines has it, and the text of the
// same notes but for one it lacks, one it adds, one late, one short and one of the bass's
func besideRip(t *testing.T, a *tuiApp) (*ripped, string) {
	t.Helper()
	rp := &ripped{rip: synthRip(4, []string{"melody"}), x: make([]float64, 9*audio.AudioSampleRate), rate: audio.AudioSampleRate, channels: 1, file: "two.wav"}
	a.s.rips["two"] = rp
	rp.rip.Notes = append(rp.rip.Notes, audio.RipNote{Start: 0.5, End: 1, MIDI: 40, Vel: 0.7, Bass: true, Program: -1})
	var b strings.Builder
	b.WriteString("bass 0.500s E2 0.5s\n")
	for i, n := range rp.rip.Notes[:16] {
		line, start, long := "melody", n.Start, 0.5
		switch i {
		case 2: // the rip's alone
			continue
		case 4:
			start += 0.06
		case 6:
			long = 0.2
		case 8:
			line = "bass"
		case 10:
			b.WriteString("melody 5.500s G4 0.5s\n") // the file's alone
		}
		b.WriteString(line + " " + secs(start) + "s C4 " + secs(long) + "s\n")
	}
	file := filepath.Join(t.TempDir(), "two.txt")
	if err := os.WriteFile(file, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	return rp, file
}

// TestWhatOneRipHasAndTheOtherLacksIsInTheLanes: N lays a file's notes on the recording of
// the rip shown, which is then drawn against them: a row counts what is missing, extra,
// moved, of another length and another player, ( and ) go through each, the lanes mark
// them and the cursor's line says how; d draws it alone.
func TestWhatOneRipHasAndTheOtherLacksIsInTheLanes(t *testing.T) {
	a := newApp(t, 150, 34)
	rp, file := besideRip(t, a)
	a.openRip("two")
	a.render()
	typeIn(a, "N")
	if a.mode != modePrompt || !strings.HasPrefix(a.promptLabel, "notes on two from") {
		t.Fatalf("N asks %q", a.promptLabel)
	}
	answer(a, filepath.Join(filepath.Dir(file), "gone.txt"))
	if a.mode != modePrompt || a.editField.Value() == "" {
		t.Error("a file that is not there closes the line")
	}
	answer(a, file)
	const counts = "two.txt: 13 alike · missing 1 · extra 1 · moved 1 · length 1 · player 1 · no hits to compare"
	lacks(t, a, "drawn against the file's notes", "beside", counts, "drawn against two.txt")
	for _, want := range []struct{ line, says string }{
		{"melody", "C4, 0.50s, vel 0.70 · not in two.txt"},
		{"melody", "C4, 0.50s, vel 0.70 · 60 ms early"},
		{"melody", "C4, 0.50s, vel 0.70 · 0.30s longer"},
		{"melody", "C4, 0.50s, vel 0.70 · bass there"},
		{"melody", "C4, 0.50s, vel 0.70 · two.txt has G4, 0.50s"},
	} {
		found := false
		for i := range 16 {
			a.rv.row, a.rv.open, a.rv.lane = rowBars, true, 0
			a.rv.at = float64(4 * i)
			a.render()
			found = found || strings.Contains(screenOf(a), want.line+" "+want.says)
		}
		if !found {
			t.Errorf("no note of the %s is said as %q", want.line, want.says)
		}
	}
	a.rv.at = axisOf(rp.rip).step(5.5)
	a.render()
	a.rv.row, a.rv.open = rowBeside, true
	a.rv.lane, a.rv.at = 0, 0
	a.render()
	typeIn(a, ")")
	if got := axisOf(rp.rip).at(a.rv.at); math.Abs(got-5.5) > 0.01 {
		t.Errorf(") goes to the missing at %.2f, not 5.50", got)
	}
	a.rv.row = rowBars
	a.render()
	drawn := func(ch rune) (n int) {
		for _, c := range a.cells {
			if c.Rune == ch {
				n++
			}
		}
		return n
	}
	if drawn('═') < 2 || drawn('○') != 0 {
		t.Errorf("the extra note has %d cells of its line:\n%s", drawn('═'), screenOf(a))
	}
	typeIn(a, "d")
	if a.rv.against != "" || drawn('═') > 0 {
		t.Errorf("d leaves it against %q", a.rv.against)
	}
	lacks(t, a, "drawn alone", "two.txt · d draws what differs, e goes there")
	press(a, terminal.KeyEscape, 0)
	a.rv.row = rowBeside
	press(a, terminal.KeyEnter, 0)
	lacks(t, a, "enter on the row", counts)
}

// TestEGoesToTheOtherAtTheMoment: e shows and hears the other rip of the recording where
// this one had come to, on whatever bars it has, and back, and the zoom and the cells
// shown stay on the same seconds.
func TestEGoesToTheOtherAtTheMoment(t *testing.T) {
	a := newApp(t, 130, 34)
	rp, file := besideRip(t, a)
	fast := synthRip(8, []string{"piano"}) // the same recording heard at twice the tempo
	for i := range fast.Beats {
		fast.Beats[i] = 0.25 * float64(i)
	}
	other := &ripped{rip: fast, x: rp.x, rate: rp.rate, channels: 1, file: rp.file}
	a.s.rips["fast"] = other
	runs(t, a, "label "+file+" of two")
	settle(t, a)
	a.openRip("two")
	a.render()
	typeIn(a, "n")
	settle(t, a)
	runs(t, a, "hear at 4")
	press(a, terminal.KeyNone, 0)
	was, held := a.s.heardAt(), a.rv.zoomWord(rp)
	seen := map[string]bool{}
	for range 3 {
		typeIn(a, "e")
		settle(t, a)
		seen[a.rv.name] = true
		now := a.shown()
		if !a.playing(now) || a.s.heard.of != now || a.s.heard.what != hearsNotes {
			t.Fatalf("e hears %q of %s:\n%s", a.s.heard.what, a.s.heard.name, logOf(a))
		}
		if at := a.s.heardAt(); at < was || at > was+2 {
			t.Errorf("on %s it sounds at %.2f, from %.2f", a.rv.name, at, was)
		}
		if at := axisOf(now.rip).at(a.rv.at); math.Abs(at-a.s.heardAt()) > 0.3 {
			t.Errorf("on %s the cursor is at %.2f and the sound at %.2f", a.rv.name, at, a.s.heardAt())
		}
		x := axisOf(now.rip)
		if got := x.at(a.rv.at+a.rv.cellSteps(now.rip.Meter)) - x.at(a.rv.at); got < 0.06 || got > 0.13 {
			t.Errorf("on %s a cell holds %.3f s, and on two %s", a.rv.name, got, held)
		}
	}
	if got := a.rv.zoomWord(rp); got != held {
		t.Errorf("back on two a cell holds a %s, and held a %s", got, held)
	}
	if len(seen) != 3 || a.rv.name != "two" {
		t.Errorf("e goes through %v", seen)
	}
	typeIn(a, "d")
	first := a.rv.against
	typeIn(a, "e")
	if a.rv.name != first || a.rv.against != "two" {
		t.Errorf("against %s, e shows %s against %q", first, a.rv.name, a.rv.against)
	}
}

// TestHitsAreComparedDrumByDrum: of two rips of one recording a hit one alone has, one
// that lies apart and a drum the other has none of are told, a ring where one lacks it,
// and under a step a cell a hit lies where it was heard.
func TestHitsAreComparedDrumByDrum(t *testing.T) {
	a := newApp(t, 150, 34)
	rp, _ := besideRip(t, a)
	other := &ripped{rip: synthRip(4, []string{"melody"}), x: rp.x, rate: rp.rate, channels: 1, file: rp.file}
	a.s.rips["other"] = other
	r := other.rip
	r.Bars[1].Drums[audio.InstrKick] = r.Bars[1].Drums[audio.InstrKick][1:]
	r.Bars[2].Drums[audio.InstrSnare] = []audio.Step{{Pos: 4, Vel: 0.5}}
	r.Drums = r.Hits()
	r.Drums[1].Start += 0.05
	a.openRip("other")
	a.render()
	typeIn(a, "d")
	lacks(t, a, "against the other", "missing 2 · extra 1 · moved 1", "other")
	ring := func() int {
		return strings.Count(screenOf(a), "○")
	}
	if ring() != 1 {
		t.Errorf("%d rings for the kick the other lacks:\n%s", ring(), screenOf(a))
	}
	a.rv.row, a.rv.open, a.rv.lane = rowBeside, true, 1
	a.rv.at = 0
	typeIn(a, ")")
	lacks(t, a, "the extra hit", "extra snare")
	a.rv.row, a.rv.lane = rowBars, 2 // under the melody and the bass the other has
	a.rv.zoom, a.rv.at = -4, axisOf(r).step(1.05)
	a.render()
	lacks(t, a, "under a step", "kick, vel 0.80 · 50 ms late")
	typeIn(a, "e")
	if a.rv.name != "two" || a.rv.against != "other" {
		t.Fatalf("e shows %s against %q", a.rv.name, a.rv.against)
	}
	lacks(t, a, "the other's side", "missing 1", "extra 2", "moved 1")
}
