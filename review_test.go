package stapes

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/terminal"
)

// cutSet is a set of three cuts in a folder: each of two sounds, a tone apiece, the
// recording also as a file made ahead at half speed; the second's notes are its sound's
// own. extra is what else the set says.
func cutSet(t *testing.T, extra string) string {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "example-set")
	if err := os.MkdirAll(filepath.Join(dir, "snd"), 0o755); err != nil {
		t.Fatal(err)
	}
	tone := func(file string, hz, sec float64) {
		x := make([]float64, int(sec*audio.AudioSampleRate))
		for i := range x {
			x[i] = 0.2 * math.Sin(2*math.Pi*hz*float64(i)/audio.AudioSampleRate)
		}
		writeWAV(t, filepath.Join(dir, "snd", file), x)
	}
	tone("rec.wav", 440, 3)
	tone("slow.wav", 660, 6)
	tone("synth.wav", 220, 3)
	const notes = `"lanes": [{"name": "guitar", "c": 0, "notes": [[0.486, 0.857, 69, 100, "A4, 0.49 to 0.86 s"], [0.9, 1.4, 64, 80, "E4, 0.90 to 1.40 s"]]}],
		"hits": [{"name": "kick", "c": 7, "marks": [[0.44, 100, "kick, 0.44 s"], [1.10, 100, "kick, 1.10 s"]]}],
		"by": {"1": {"lanes": {"guitar": [[0.486, 0.857, 69, 100, "A4, 0.49 to 0.86 s"]]}, "hits": {"kick": []}}}`
	const sounds = `"facts": "made for the test", "secs": 3.0, "at": 12.5, "group": "Guitars", "wave": "none.png", "sounds": [
		{"name": "rec", "what": "the recording", "src": {"1": "snd/rec.wav", "0.5": "snd/slow.wav"}}, {"name": "synth", "what": "the notes played", "src": {"1": "snd/synth.wav"}}], ` + notes
	set := `{"v": 1, "name": "example-set", "title": "Two short cuts", "question": "Are the notes where you hear them?", ` + extra + `"clips": [
		{"key": "cut-1", "title": "A guitar over a kit", ` + sounds + `}, {"key": "cut-2", "title": "The same", ` + sounds + `}, {"key": "cut-3", "title": "Again", ` + sounds + `}]}`
	writeFile(t, filepath.Join(dir, reviewFile), set)
	return dir
}

const setChoices = `"choices": [{"key": "better", "name": "Better", "mood": "ok"}, {"key": "same", "name": "The same", "mood": "same"}, {"key": "worse", "name": "Worse", "mood": "no", "tell": true}],
	"faults": [["missing", "missing", "missing (a note played and not written)", "Notes"], ["timing", "late or early", "late or early", "Notes"], ["xhit", "extra hit", "extra hit", "Drums"], ["gone", "gone", "gone", "old"]],
	"asks": [{"key": "q1", "text": "May this set be used?", "of": ["cut-1"]}], `

// inSet opens a set in Rip and waits until its cut is heard
func inSet(t *testing.T, a *tuiApp, dir string) {
	t.Helper()
	a.exec("review " + quotePath(dir))
	settle(t, a)
	if a.cutShown() < 0 || !a.ripOpen || !a.playing(a.shown()) {
		t.Fatalf("the set opens on %q:\n%s", a.rv.name, logOf(a))
	}
}

// readNotes is what is written beside a set
func readNotes(t *testing.T, dir string) map[string]any {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(dir, saidFile))
	if err != nil {
		t.Fatal(err)
	}
	var out map[string]any
	if err := json.Unmarshal(data, &out); err != nil {
		t.Fatal(err)
	}
	return out
}

// TestASetIsJudgedByOneKeyACutAndOpensWhereItWasLeft: a set opens on its first cut and
// sounds it, an answer's key judges it and goes on to the next, one that wants words asks
// for them, the next day it opens after the last judged, and neither the set nor another
// program's notes are touched.
func TestASetIsJudgedByOneKeyACutAndOpensWhereItWasLeft(t *testing.T) {
	dir := cutSet(t, setChoices)
	other := filepath.Join(dir, "notes.json")
	writeFile(t, other, "another's")
	was, _ := os.ReadFile(filepath.Join(dir, reviewFile))
	a := newApp(t, 130, 30)
	inSet(t, a, dir)
	lacks(t, a, "the first cut", "cut-1, 1 of 3 · A guitar over a kit · made for the test · Guitars", "▶ rec", "guitar 2, kick 2", "Are the notes where you hear them? · y Better · s The same · x Worse")
	press(a, terminal.KeyRune, 'y')
	if v := readNotes(t, dir)["clips"].(map[string]any)["cut-1"].(map[string]any)["verdict"]; v != "better" {
		t.Errorf("y writes %v", v)
	}
	settle(t, a)
	if r := a.s.review; r.at != 1 || !a.playing(a.shown()) {
		t.Fatalf("judged, cut %d is in hand:\n%s", r.at+1, logOf(a))
	}
	lacks(t, a, "the row", "cut-1 +", "› cut-2")
	press(a, terminal.KeyRune, 'x')
	if a.mode != modePrompt {
		t.Fatal("an answer that wants words asks for none")
	}
	answer(a, "the second note is late")
	settle(t, a)
	if a.s.review.at != 2 {
		t.Errorf("after the words cut %d is in hand", a.s.review.at+1)
	}
	typeIn(a, "H")
	settle(t, a)
	lacks(t, a, "back on the cut before", "Worse: the second note is late · L goes on")
	press(a, terminal.KeyRune, 'x')
	if c := readNotes(t, dir)["clips"].(map[string]any)["cut-2"].(map[string]any); c["verdict"] != "" || c["note"] != "the second note is late" || a.s.review.at != 1 {
		t.Errorf("the answer it has, given again, leaves %v", c)
	}
	press(a, terminal.KeyRune, 's')
	settle(t, a)
	runs(t, a, "review close")
	if len(a.s.opened) != 0 || a.s.review != nil || a.s.sounding() {
		t.Error("closed, the set is held or sounds yet")
	}

	b := newApp(t, 130, 30)
	inSet(t, b, dir)
	if b.s.review.at != 2 {
		t.Errorf("another day it opens at cut %d", b.s.review.at+1)
	}
	typeIn(b, "y")
	if !strings.Contains(logOf(b), "every cut has its verdict · A answers: May this set be used? · D says the set is done") {
		t.Errorf("judged, it says:\n%s", logOf(b))
	}
	typeIn(b, "Ay")
	answer(b, "")
	typeIn(b, "A")
	answer(b, "a word on the whole")
	typeIn(b, "D")
	page := readNotes(t, dir)["page"].(map[string]any)
	if q := page["answers"].([]any)[0].(map[string]any); q["said"] != "Yes" || q["ask"] != "May this set be used?" || page["note"] != "a word on the whole" || page["done"] == nil {
		t.Errorf("of the set it says %v", page)
	}
	if now, _ := os.ReadFile(filepath.Join(dir, reviewFile)); !bytes.Equal(now, was) {
		t.Error("the set is written over")
	}
	if now, _ := os.ReadFile(other); string(now) != "another's" {
		t.Error("another program's notes are written over")
	}
}

// TestAMarkIsWrittenAsItIsMade: a mark on a note, on a hit, on a stretch drawn, on one
// with a note joined and on what was just heard are each written at once, with its kind,
// its words and the notes it is about as the set has them.
func TestAMarkIsWrittenAsItIsMade(t *testing.T) {
	dir := cutSet(t, setChoices)
	a := newApp(t, 130, 30)
	inSet(t, a, dir)
	marks := func() []any {
		return readNotes(t, dir)["clips"].(map[string]any)["cut-1"].(map[string]any)["marks"].([]any)
	}
	last := func(want string) {
		t.Helper()
		all := marks()
		m := all[len(all)-1].(map[string]any)
		if made, _ := m["made"].(string); !strings.HasSuffix(made, "Z") {
			t.Errorf("made %v", m["made"])
		}
		delete(m, "made")
		got, _ := json.Marshal(m)
		var w any
		if err := json.Unmarshal([]byte(want), &w); err != nil {
			t.Fatal(err)
		}
		if wanted, _ := json.Marshal(w); !bytes.Equal(got, wanted) {
			t.Errorf("written %s\nnot     %s", got, wanted)
		}
	}
	typeIn(a, "   ") // stopped, and going, and stopped
	press(a, terminal.KeyHome, 0)
	typeIn(a, "))v!")
	if a.mode != modePick || len(marks()) != 1 {
		t.Fatalf("! asks nothing, or keeps %d marks", len(marks()))
	}
	lacks(t, a, "the kinds", "m missing", "t late or early", "x extra hit", "s the sound", "enter none")
	if strings.Contains(screenOf(a), "gone") {
		t.Error("a kind offered no more is offered")
	}
	typeIn(a, "t")
	answer(a, "late")
	last(`{"t0": 0.9, "t1": 1.4, "by": "note", "id": "m1", "n": 1, "fault": "timing", "text": "late",
		"notes": [{"part": "guitar", "key": 64, "pitch": "E4", "start": 0.9, "length": 0.5, "title": "E4, 0.90 to 1.40 s"}]}`)

	press(a, terminal.KeyDown, 0)
	press(a, terminal.KeyHome, 0)
	typeIn(a, "))!x")
	press(a, terminal.KeyEnter, 0)
	last(`{"t0": 1.1, "t1": 1.1, "by": "note", "id": "m2", "n": 2, "fault": "xhit", "text": "",
		"notes": [{"part": "kick", "key": null, "pitch": "", "start": 1.1, "length": 0, "title": "kick, 1.10 s"}]}`)

	runs(t, a, "hear at 0.88")
	press(a, terminal.KeyNone, 0)
	typeIn(a, "i")
	runs(t, a, "hear at 1.05")
	press(a, terminal.KeyNone, 0)
	typeIn(a, "o!m@")
	answer(a, "@g a short one between the two")
	last(`{"t0": 0.88, "t1": 1.05, "by": "drag", "id": "m3", "n": 3, "fault": "missing", "text": "a short one between the two", "about": "guitar"}`)

	a.rv.stretch, a.rv.stretchBy = [2]float64{0.88, 1.05}, "drag"
	press(a, terminal.KeyUp, 0)
	press(a, terminal.KeyHome, 0)
	typeIn(a, ")v!")
	press(a, terminal.KeyEscape, 0)
	last(`{"t0": 0.88, "t1": 1.05, "by": "drag", "id": "m4", "n": 4, "fault": "", "text": "",
		"notes": [{"part": "guitar", "key": 69, "pitch": "A4", "start": 0.486, "length": 0.371, "title": "A4, 0.49 to 0.86 s"}]}`)

	typeIn(a, " ")
	waitFor(t, func() bool { press(a, terminal.KeyNone, 0); return a.s.heardAt() > 1 }, "it does not sound")
	typeIn(a, "!")
	press(a, terminal.KeyEscape, 0)
	if m := marks()[4].(map[string]any); m["by"] != "key" || math.Abs(m["t1"].(float64)-m["t0"].(float64)-behindEar) > 0.002 {
		t.Errorf("as it plays, the mark is %v", m)
	}

	lacks(t, a, "the marks' row", "5 marks · late or early, extra hit, missing, mark ×2")
	typeIn(a, " ")
	a.rv.row, a.rv.open = rowMarks, true
	press(a, terminal.KeyHome, 0)
	for range 3 { // past those it lies under
		press(a, terminal.KeyDown, 0)
	}
	typeIn(a, ")")
	lacks(t, a, "a mark under the cursor", "0.90s to 1.40s · late or early · guitar E4 · late · enter changes it, del takes it away, u loops it")
	typeIn(a, "u")
	if l := a.s.heard.loop; math.Abs(l[0]-0.6) > 0.01 || math.Abs(l[1]-1.7) > 0.01 {
		t.Errorf("u on a mark loops %v", l)
	}
	typeIn(a, "u ")
	press(a, terminal.KeyHome, 0)
	typeIn(a, ")")
	press(a, terminal.KeyDelete, 0)
	if n := len(marks()); n != 4 {
		t.Errorf("del leaves %d marks:\n%s", n, logOf(a))
	}
}

// TestThePictureFollowsTheSound: a sound of a cut with notes of its own shows them on the
// same rows, one without shows the cut's, and d draws the one against the other.
func TestThePictureFollowsTheSound(t *testing.T) {
	a := newApp(t, 130, 30)
	inSet(t, a, cutSet(t, ""))
	lacks(t, a, "the recording's notes", "guitar 2, kick 2")
	typeIn(a, "2")
	lacks(t, a, "the second sound's", "▶ synth", "guitar 1")
	if lanes := a.rv.curLanes(); len(lanes) != 2 || lanes[1].name != "kick" || len(lanes[1].marks) != 0 {
		t.Errorf("its rows are %+v", lanes)
	}
	at := a.s.heardAt()
	typeIn(a, "d")
	lacks(t, a, "against the first's", "rec: 1 alike · missing 3")
	typeIn(a, "e")
	lacks(t, a, "the first's again", "▶ rec", "synth: 1 alike · extra 3")
	if now := a.s.heardAt(); now < at || now > at+2 {
		t.Errorf("from %.2f the other goes on at %.2f", at, now)
	}
}

// TestASoundMadeAheadIsHeardAtItsSpeed: a cut's file made at half speed is played there,
// and what has none is slowed itself.
func TestASoundMadeAheadIsHeardAtItsSpeed(t *testing.T) {
	a := newApp(t, 130, 30)
	inSet(t, a, cutSet(t, ""))
	typeIn(a, "<")
	made := a.shown().made
	if ready := made["rec"].sound.Slowed; len(ready) != 1 || ready[0].Speed != 0.5 || len(ready[0].Clip.Left) != 6*audio.AudioSampleRate {
		t.Errorf("at half speed the recording has %d files", len(ready))
	}
	if n := len(made["synth"].sound.Slowed); n != 0 {
		t.Errorf("the other sound has %d", n)
	}
	if err := os.Remove(filepath.Join(a.s.review.dir, "snd", "slow.wav")); err != nil {
		t.Fatal(err)
	}
	typeIn(a, "<>>")
	if n := len(a.shown().made["rec"].sound.Slowed); n != 1 || !a.playing(a.shown()) {
		t.Errorf("up and down again it has %d files, playing %v", n, a.playing(a.shown()))
	}
	typeIn(a, "<L")
	settle(t, a)
	if n := len(a.shown().made["rec"].sound.Slowed); n != 0 || !strings.Contains(logOf(a), "rec at 1/2 speed does not read, and is slowed here") || !a.playing(a.shown()) {
		t.Errorf("the next cut, whose file is gone, has %d:\n%s", n, logOf(a))
	}
}

// TestAMarkOnARipAndARecordingIsKept: with no set, a mark and words on a rip and on a
// recording opened are kept under the recording's checksum, and are there another day.
func TestAMarkOnARipAndARecordingIsKept(t *testing.T) {
	root, wav := t.TempDir(), filepath.Join(t.TempDir(), "take.wav")
	x := burstAt(6, 2)
	writeWAV(t, wav, x)
	open := func() *tuiApp {
		a := newApp(t, 130, 30)
		a.s.files.ripTarget = filepath.Join(root, ripFile)
		sum, err := sumOf(wav)
		if err != nil {
			t.Fatal(err)
		}
		a.s.rips["take"] = &ripped{rip: synthRip(2, []string{"melody"}), x: x, rate: audio.AudioSampleRate, channels: 1, file: wav, sum: sum}
		a.exec("hear " + wav + " recording")
		settle(t, a)
		a.exec("hear stop")
		a.render()
		return a
	}
	a := open()
	typeIn(a, "!p")
	answer(a, "a click")
	typeIn(a, "W")
	answer(a, "too quiet")
	a.openRip("take")
	a.render()
	press(a, terminal.KeyHome, 0)
	typeIn(a, ")!l")
	press(a, terminal.KeyEnter, 0)
	lacks(t, a, "the rip", "1 mark · too long")
	if l := logOf(a); strings.Contains(l, "not kept") {
		t.Fatal(l)
	}

	b := open()
	b.render()
	lacks(t, b, "the recording another day", "1 mark · wrong pitch")
	if n := b.s.toldAt(b.rv.name).Note; n != "too quiet" {
		t.Errorf("its words are %q", n)
	}
	b.openRip("take")
	b.render()
	lacks(t, b, "the rip another day", "1 mark · too long")
	if m := b.s.toldAt("take").Marks[0]; m.By != "note" || m.Notes[0].Part != "melody" || m.Notes[0].Pitch != "C4" {
		t.Errorf("its mark is %+v", m)
	}
}

// TestASetsAnswersAndKindsHaveKeysOfTheirOwn: an answer's key follows what it means, a
// second of one meaning takes a digit, and every kind of fault a letter no other has.
func TestASetsAnswersAndKindsHaveKeysOfTheirOwn(t *testing.T) {
	all := []choice{{Mood: "ok"}, {Mood: "no"}, {Mood: "ok"}, {Mood: "strange"}, {Mood: "unsure"}, {Mood: "same"}, {Mood: "other"}, {Mood: "no"}, {Mood: "no"}}
	if got := string(choiceKeys(all)); got != "yx78csf9\x00" {
		t.Errorf("the answers' keys are %q", got)
	}
	none := &review{}
	if got := string(choiceKeys(none.choices())); got != "yxc" {
		t.Errorf("without its own a set's are %q", got)
	}
	s := newTestSession(t, &bytes.Buffer{})
	defer teardown(t, s)
	kinds := s.faultsOf("take")
	keys := faultKeys(kinds)
	if slices.Contains(keys, 0) || len(slices.Compact(slices.Sorted(slices.Values(keys)))) != len(kinds) || len(kinds) != 13 {
		t.Errorf("%d kinds have the keys %q", len(kinds), string(keys))
	}
}

// TestASetThatDoesNotReadIsRefusedInWords: a sound outside the set's folder, one that is
// not there, two cuts of one key and what was said that does not read are refused, the
// last left as it is.
func TestASetThatDoesNotReadIsRefusedInWords(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	const cut = `{"key": "a", "sounds": [{"name": "rec", "src": {"1": "%"}}]}`
	for set, want := range map[string]string{
		`{"clips": []}`: "no cut in it",
		`{"clips": [` + strings.Replace(cut, "%", "../out.wav", 1) + `]}`:  "no sound beside the set",
		`{"clips": [` + strings.Replace(cut, "%", "gone.wav", 1) + `]}`:    "gone.wav",
		`{"clips": [` + cut + `, ` + cut + `]}`:                            "no key of its own",
		`{"clips": [{"key": "a", "sounds": [{"src": {"0.5": "x.wav"}}]}]}`: `no file at speed "1"`,
		`{"clips": [{"key": "a"}]}`:                                        "has no sound",
	} {
		dir := t.TempDir()
		writeFile(t, filepath.Join(dir, reviewFile), set)
		if err := Execute(s, "review "+dir); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v, not %q", set, err, want)
		}
	}
	dir := cutSet(t, "")
	kept := filepath.Join(dir, saidFile)
	writeFile(t, kept, `{"clips": `)
	if err := Execute(s, "review "+dir); err == nil || !strings.Contains(err.Error(), "it holds what was said") {
		t.Errorf("what was said does not read: %v", err)
	}
	if now, _ := os.ReadFile(kept); string(now) != `{"clips": ` {
		t.Error("and is written over")
	}
	for _, line := range []string{"verdict ok", "review next", "mark nothing 0 1", "say nothing much"} {
		if err := Execute(s, line); err == nil {
			t.Errorf("%s is taken with no set and no rip", line)
		}
	}
}
