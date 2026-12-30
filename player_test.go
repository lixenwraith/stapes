package stapes

import (
	"bytes"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/terminal"
)

// sampledRoot gives a session a root whose recorded notes are the test's own
func sampledRoot(t *testing.T, s *Session) {
	t.Helper()
	root := t.TempDir()
	s.files.ripTarget = filepath.Join(root, ripFile)
	notes := filepath.Join(root, "sampled")
	if err := os.Mkdir(notes, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range sampledPlayers {
		if err := writeNSynth(notes, name, 0.5, 24, 108, 12); err != nil {
			t.Fatal(err)
		}
	}
}

// TestAnotherSoundOfARipGoesOnAtTheMoment: the notes, the song and both heard after
// the recording go on where it had reached, playing or stopped; from starts it there,
// and the loudness of each is the balance's.
func TestAnotherSoundOfARipGoesOnAtTheMoment(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	sampledRoot(t, s)
	wav := filepath.Join(t.TempDir(), "take.wav")
	writeWAV(t, wav, thumpLoop())
	runOrFatal(t, s, &out, "rip "+wav+" take\ncompress take\nhear take recording from 3\n")
	d := s.eng.Deck()
	waitFor(t, func() bool { return s.heardAt() > 3.2 }, "the recording does not move")
	for _, what := range []string{"notes", "song", "both"} {
		was := s.heardAt()
		runOrFatal(t, s, &out, "hear take "+what+"\n")
		if at := s.heardAt(); !d.State().Playing || at < was || at > was+3 {
			t.Errorf("%s goes on at %.2f where %.2f had sounded", what, at, was)
		}
	}
	if got := s.soundLevels(); fmt.Sprint(s.heard.holds, got) != "[notes recording song] [0 1 1]" {
		t.Errorf("of both, %v sound at %v", s.heard.holds, got)
	}
	runOrFatal(t, s, &out, "hear balance 0.75\nhear stop\n")
	if got := s.soundLevels(); got[1] != 0.25 || got[2] != 1 {
		t.Errorf("the balance at 0.75 plays them at %v", got)
	}
	at := s.heardAt()
	if runOrFatal(t, s, &out, "hear take notes\n"); math.Abs(s.heardAt()-at) > 0.3 {
		t.Errorf("stopped at %.2f, the notes begin at %.2f", at, s.heardAt())
	}
	if runOrFatal(t, s, &out, "hear stop\nhear at 1.5\nhear on\n"); s.heardAt() < 1.5 || s.heardAt() > 2 {
		t.Errorf("moved to 1.5, it goes on at %.2f", s.heardAt())
	}
	// a song's bars lie where the rip's do, or a switch would lose the moment
	r, song := s.rips["take"].rip, s.rips["take"].made[hearsSong].sound.Tracks[0].Clips[0]
	sd, _ := s.songs.get("take")
	starts := audio.BeatStarts(sd.Heads())
	for b := range r.Bars {
		k := b * r.Meter.Beats()
		if off := float64(song.At+starts[k])/audio.AudioSampleRate - r.Beats[k]; math.Abs(off) > 0.03 {
			t.Errorf("the song's bar %d is %.0f ms off the rip's", b+1, 1000*off)
		}
	}
}

// TestARecordingOfTwoChannelsIsHeardInTwo: a file's channels reach the deck apart, a
// file of another rate at the engine's, its pitch and length as they are.
func TestARecordingOfTwoChannelsIsHeardInTwo(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	wav := filepath.Join(t.TempDir(), "two.wav")
	const n = 2 * audio.AudioSampleRate
	left, right := make([]float64, n), make([]float64, n)
	for i := range left {
		left[i] = 0.5 * math.Sin(2*math.Pi*440*float64(i)/audio.AudioSampleRate)
		right[i] = 0.25 * math.Sin(2*math.Pi*660*float64(i)/audio.AudioSampleRate)
	}
	writeStereo(t, wav, left, right)
	data, err := os.ReadFile(wav)
	if err != nil {
		t.Fatal(err)
	}
	slow := filepath.Join(filepath.Dir(wav), "slow.wav") // the same samples said to be at 48 kHz
	copy(data[24:], []byte{0x80, 0xbb, 0, 0})
	writeFile(t, slow, string(data))
	for i, file := range []string{wav, slow} {
		rate := []int{audio.AudioSampleRate, 48000}[i]
		runOrFatal(t, s, &out, "hear "+file+"\n")
		c := s.heard.of.made[hearsRecording].sound.Tracks[0].Clips[0]
		if want := n * audio.AudioSampleRate / rate; len(c.Left) != want || len(c.Right) != want {
			t.Fatalf("%s plays %d and %d samples, not %d", file, len(c.Left), len(c.Right), want)
		}
		for _, ear := range []struct {
			x         []float32
			hz, level float64
		}{{c.Left, 440, 0.5}, {c.Right, 660, 0.25}} {
			hz := ear.hz * float64(rate) / audio.AudioSampleRate
			x := make([]float64, audio.AudioSampleRate)
			for k := range x {
				x[k] = float64(ear.x[k+1000])
			}
			if v := toneIn(x, hz, audio.AudioSampleRate); math.Abs(v-ear.level) > 0.01 {
				t.Errorf("%s holds %.3f at %.0f Hz in its ear, not %.3f", file, v, hz, ear.level)
			}
		}
	}
	if len(s.rips) != 0 || len(s.opened) != 2 {
		t.Errorf("heard, there are %d rips and %d recordings open", len(s.rips), len(s.opened))
	}
	runOrFatal(t, s, &out, "close "+slow+"\n")
	if s.opened[slow] != nil || s.sounding() {
		t.Error("closed, it is held or sounds yet")
	}
}

// TestARipIsHeardUnderTheCursor: in Rip the cursor is the sound's place: it moves as
// the sound does, what sounds is lit, a key that moves it moves the sound, Space stops
// it there and goes on from there, and another sound goes on at the moment.
func TestARipIsHeardUnderTheCursor(t *testing.T) {
	a := newApp(t, 110, 30)
	s := a.s
	sampledRoot(t, s)
	rp := &ripped{rip: synthRip(4, []string{"melody"}), x: make([]float64, 8*audio.AudioSampleRate), rate: audio.AudioSampleRate, channels: 1, file: "wide.wav"}
	s.rips["wide"] = rp
	a.openRip("wide")
	a.render()
	hint := func(want string) {
		t.Helper()
		if row := rowOf(a, 2); !strings.Contains(row, want) {
			t.Errorf("the title says %q, not %q", row, want)
		}
	}
	hint("space recording · step")
	press(a, terminal.KeyRune, ']')
	from := axisOf(rp.rip).at(float64(a.rv.at))
	press(a, terminal.KeyRune, ' ')
	if at := s.heardAt(); !a.playing(rp) || math.Abs(at-from) > 0.3 {
		t.Fatalf("space from the cursor at %.2f plays from %.2f:\n%s", from, at, logOf(a))
	}
	hint("▶ recording")
	was := a.rv.at
	waitFor(t, func() bool { press(a, terminal.KeyNone, 0); return a.rv.at > was+1 }, "the line does not move with the sound")
	lit := func() (n int) {
		for _, c := range a.cells {
			if c.Fg == a.theme.Selected && c.Rune == '─' {
				n++
			}
		}
		return n
	}
	waitFor(t, func() bool { press(a, terminal.KeyNone, 0); return lit() > 0 }, "no note lights as it sounds")
	press(a, terminal.KeyRune, '[')
	press(a, terminal.KeyRune, '[')
	if at := s.heardAt(); at > from+0.3 || !a.playing(rp) {
		t.Errorf("moved back, the sound is at %.2f, playing %v", at, a.playing(rp))
	}
	press(a, terminal.KeyRune, 'n')
	settle(t, a)
	if h := &s.heard; h.what != hearsNotes || !a.playing(rp) || a.rv.src != hearsNotes {
		t.Fatalf("n hears %q, playing %v:\n%s", h.what, a.playing(rp), logOf(a))
	}
	press(a, terminal.KeyRune, ' ')
	at := s.heardAt()
	hint("space notes · step")
	if a.playing(rp) || lit() > 0 {
		t.Error("stopped, it sounds or is lit yet")
	}
	press(a, terminal.KeyNone, 0)
	if s.heardAt() != at {
		t.Error("stopped, the line moves")
	}
	press(a, terminal.KeyRune, ' ')
	if !strings.HasSuffix(logOf(a), "hearing goes on at "+stamp(at)) || math.Abs(s.heardAt()-at) > 0.3 {
		t.Errorf("space goes on at %.2f, not %.2f:\n%s", s.heardAt(), at, logOf(a))
	}
	typeIn(a, "b}}")
	hint("▶ recording 50 + notes 100")
	press(a, terminal.KeyEnd, 0)
	waitFor(t, func() bool { press(a, terminal.KeyNone, 0); return !s.sounding() }, "it does not end")
	press(a, terminal.KeyRune, ' ')
	if !a.playing(rp) || s.heardAt() > from+3 {
		t.Errorf("space at the end plays from %.2f", s.heardAt())
	}
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyRune, ' ')
	if press(a, terminal.KeyRune, ' '); !a.playing(rp) || s.heardAt() > 0.5 {
		t.Errorf("on the row, space plays from %.2f and not from its start", s.heardAt())
	}
}

// TestASlowedLoopIsSetByKeys: < and > step through the speeds, i and o choose a
// stretch, u loops it, or what is in view with none, and lets it go, and what is heard
// stays in it.
func TestASlowedLoopIsSetByKeys(t *testing.T) {
	a := newApp(t, 130, 30)
	s := a.s
	rp := &ripped{rip: synthRip(4, []string{"melody"}), x: make([]float64, 8*audio.AudioSampleRate), rate: audio.AudioSampleRate, channels: 1, file: "wide.wav"}
	s.rips["wide"] = rp
	a.openRip("wide")
	typeIn(a, "<<<<>")
	if s.heard.speed != 0.25 || s.eng.Deck().State().Speed != 0.25 {
		t.Fatalf("four slower and one faster make %g", s.heard.speed)
	}
	x := axisOf(rp.rip)
	typeIn(a, "]i")
	from := x.at(float64(a.rv.at))
	typeIn(a, "lllo")
	to := x.at(float64(a.rv.at))
	typeIn(a, "u")
	l := s.eng.Deck().State().Loop
	if !a.playing(rp) || math.Abs(float64(l[0])/audio.AudioSampleRate-from) > 0.01 || math.Abs(float64(l[1])/audio.AudioSampleRate-to) > 0.01 {
		t.Fatalf("u loops %v, playing %v, not %.2f to %.2f:\n%s", l, a.playing(rp), from, to, logOf(a))
	}
	if row := rowOf(a, 2); !strings.Contains(row, "1/4 speed · loop "+stamp(from)+" to "+stamp(to)) || !strings.Contains(rowOf(a, 3), "═") {
		t.Errorf("the title says %q and the ruler %q", row, rowOf(a, 3))
	}
	turns, last := 0, 0.0
	waitFor(t, func() bool {
		at := s.heardAt()
		if at < from-0.01 || at > to+0.01 {
			t.Fatalf("the loop of %.2f to %.2f sounds at %.2f", from, to, at)
		}
		if at < last {
			turns++
		}
		last = at
		return turns == 2
	}, "the loop does not turn")
	typeIn(a, "u")
	if s.heard.loop != ([2]float64{}) || s.eng.Deck().State().Loop != ([2]int{}) {
		t.Error("u again loops on")
	}
	press(a, terminal.KeyEscape, 0)
	if a.rv.chosen() || !a.rv.open {
		t.Error("esc does not drop the stretch alone")
	}
	typeIn(a, "u")
	if h := s.heard.loop; h[0] != 0 || h[1] < 7 {
		t.Errorf("with no stretch u loops %v and not what is in view", h)
	}
}

// TestARecordingOpensInRipUnripped: Enter in the files opens a recording in Rip, where
// the hearing keys work on it, 0 asks for its rip and del closes it.
func TestARecordingOpensInRipUnripped(t *testing.T) {
	dir := t.TempDir()
	wav := filepath.Join(dir, "take.wav")
	writeWAV(t, wav, thumpLoop())
	a := newApp(t, 110, 30)
	a.files.dir = dir
	press(a, terminal.KeyCtrlO, 0)
	a.files.goTo("take.wav")
	press(a, terminal.KeyEnter, 0)
	rp := a.shown()
	if a.view != viewRip || !a.ripOpen || rp == nil || !rp.plain || !a.playing(rp) || len(a.s.rips) != 0 {
		t.Fatalf("enter on a recording: view %d\n%s", a.view, screenOf(a))
	}
	lacks(t, a, "a recording opened", " rips  › take.wav", " take.wav · 8.0s · 44.1 kHz · 2 channels · not ripped", "▶ recording · 0.25 s", " second      0")
	press(a, terminal.KeyRune, ' ')
	if a.playing(rp) || a.rv.row != rowSound || !a.rv.open {
		t.Errorf("space on it: playing %v, on %q, opened %v", a.playing(rp), a.rv.row, a.rv.open)
	}
	press(a, terminal.KeyHome, 0)
	typeIn(a, "llll")
	if at := a.s.heardAt(); at != 1 {
		t.Errorf("four cells are %.3f s", at)
	}
	typeIn(a, "c")
	if !strings.HasSuffix(logOf(a), "take.wav is not ripped: 0 asks for its rip on the line, and then the keys of one work") {
		t.Errorf("c on it says:\n%s", logOf(a))
	}
	typeIn(a, "0")
	if a.mode != modePrompt || a.editField.Value() != "take" {
		t.Fatalf("0 asks for no rip:\n%s", screenOf(a))
	}
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyDelete, 0)
	if len(a.s.opened) != 0 || a.ripOpen {
		t.Errorf("del keeps %d open", len(a.s.opened))
	}
}
