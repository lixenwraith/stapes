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

// twoLines puts a made-up rip of a melody, a synth and a kick in a session, its
// recording silent
func twoLines(s *Session, file string) *ripped {
	rp := &ripped{rip: synthRip(4, []string{"melody", "synth"}), x: make([]float64, 9*audio.AudioSampleRate), rate: audio.AudioSampleRate, channels: 1, file: file}
	s.rips["two"] = rp
	return rp
}

// clipSum is a track as its clips add up
func clipSum(t audio.DeckTrack, n int) []float64 {
	out := make([]float64, n)
	for _, c := range t.Clips {
		for i, v := range c.Left {
			if i += c.At; i >= 0 && i < n {
				out[i] += float64(v * c.Gain)
			}
		}
	}
	return out
}

// TestTheNotesTracksAddUpToTheTranscriptAsWritten: heard a track a line, the notes on
// recorded instruments are what notes ... sampled writes of the lines together.
func TestTheNotesTracksAddUpToTheTranscriptAsWritten(t *testing.T) {
	s := newTestSession(t, &bytes.Buffer{})
	defer teardown(t, s)
	sampledRoot(t, s)
	rp := twoLines(s, "two.wav")
	for b := range rp.rip.Bars { // the hits heard are alike to a sixteenth of their velocity, not the same
		rp.rip.Bars[b].Drums = [audio.DrumCount][]audio.Step{}
	}
	for i := range rp.rip.Notes { // one cut short, one held past its recording's end
		n := &rp.rip.Notes[i]
		n.Vel = []float64{0.3, 0.9}[i%2] / 4
		if i%7 == 3 {
			n.End = n.Start + 3.5
		}
	}
	set, err := loadSampleSet(s.notesFolder(""))
	if err != nil {
		t.Fatal(err)
	}
	want, _, err := set.sampledRip(rp.rip, rp.seconds())
	if err != nil {
		t.Fatal(err)
	}
	sound, names, plays, err := s.noteTracks("two", rp, set)
	if err != nil || !slices.Equal(names, []string{"melody", "synth"}) || plays["synth"] != "bass_synthetic_022" {
		t.Fatalf("tracks %v on %v: %v", names, plays, err)
	}
	got := make([]float64, len(want))
	for _, tr := range sound.Tracks {
		for i, v := range clipSum(tr, len(want)) {
			got[i] += v
		}
	}
	for i := range want {
		if math.Abs(got[i]-want[i]) > 1e-4 {
			t.Fatalf("sample %d is %.5f and not %.5f", i, got[i], want[i])
		}
	}
}

// TestTheSongsTracksAddUpToTheSong: a song heard a track a line and a drum is the song
// as it renders.
func TestTheSongsTracksAddUpToTheSong(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	wav := filepath.Join(t.TempDir(), "take.wav")
	writeWAV(t, wav, thumpLoop())
	runOrFatal(t, s, &out, "rip "+wav+" take\ncompress take\n")
	d, _ := s.songs.get("take")
	want, err := s.renderSong(d, nil)
	if err != nil {
		t.Fatal(err)
	}
	sound, names, err := s.songTracks("take", s.rips["take"], d, 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range names {
		if !slices.Contains(channelsOf(s.rips["take"]), n) {
			t.Errorf("the song has a track %q that is no line or drum of the rip", n)
		}
	}
	got := make([]float64, len(want))
	for _, tr := range sound.Tracks {
		for i, v := range clipSum(tr, len(want)) {
			got[i] += v
		}
	}
	for i := range want {
		if math.Abs(got[i]-want[i]) > 1e-4 {
			t.Fatalf("sample %d of %v is %.5f and not %.5f", i, names, got[i], want[i])
		}
	}
}

// TestNotesSoundOnStapesOwnVoicesWithNoRecordedOnes: with no root, with a root that has
// no sampled folder and with a set that lacks a line's instrument, the notes play on
// stapes' own voices and hear says so, a line each in its register.
func TestNotesSoundOnStapesOwnVoicesWithNoRecordedOnes(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	rp := twoLines(s, "two.wav")
	runOrFatal(t, s, &out, "hear two notes\n")
	if !strings.Contains(out.String(), "two's notes play on stapes' own voices: no root holds recorded notes") || !s.sounding() {
		t.Fatalf("with no root:\n%s", out.String())
	}
	m := rp.made[hearsNotes]
	for i, name := range m.tracks {
		x := clipSum(m.sound.Tracks[i], 9*audio.AudioSampleRate)
		if level := loudest(x, sampledWindow); level < 0.02 || level > 1 {
			t.Errorf("%s sounds at %.4f", name, level)
		}
	}
	if m.plays["melody"] != "piano" || m.plays["synth"] != "lead" || !s.ownVoices(s.rips["two"]) {
		t.Errorf("they play on %v", m.plays)
	}
	sampledRoot(t, s)
	for _, name := range append(slices.Clone(sampledPlayers["synth"]), "bass_electronic_030") {
		for p := 24; p <= 108; p += 12 {
			files, _ := filepath.Glob(filepath.Join(s.notesFolder(""), name+"-*"))
			for _, f := range files {
				os.Remove(f)
			}
		}
	}
	runOrFatal(t, s, &out, "hear two notes\n")
	if m = rp.made[hearsNotes]; m.plays["melody"] != "keyboard_acoustic_007" || m.plays["synth"] != "lead" {
		t.Errorf("a set without a synth's plays them on %v", m.plays)
	}
}

// TestAChannelHoldsInTheNotesAndTheSongAndIsKept: a solo, a mute and a level are the
// deck's for as long as they are set, whatever is heard, a line plays on what it is
// given, and all of it is there again for the rip in another session.
func TestAChannelHoldsInTheNotesAndTheSongAndIsKept(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	root, wav := t.TempDir(), filepath.Join(t.TempDir(), "take.wav")
	s.files.ripTarget = filepath.Join(root, ripFile)
	writeWAV(t, wav, thumpLoop())
	runOrFatal(t, s, &out, "rip "+wav+" take\ncompress take\nchannel take melody solo on level -6\nhear take notes\n")
	rp := s.rips["take"]
	levels := func(kind string) map[string]float64 {
		got := map[string]float64{}
		m := rp.made[kind]
		for i, n := range m.tracks {
			got[n] = m.sound.Tracks[i].Level
		}
		return got
	}
	half := math.Pow(10, -6.0/20)
	if got := levels(hearsNotes); got["melody"] != half || got["bass"] != 0 || got["kick"] != 0 {
		t.Errorf("the melody alone, the notes' tracks are at %v", got)
	}
	runOrFatal(t, s, &out, "hear take song\n")
	if got := levels(hearsSong); got["melody"] != half || got["bass"] != 0 || got["kick"] != 0 {
		t.Errorf("the melody alone, the song's tracks are at %v", got)
	}
	runOrFatal(t, s, &out, "channel take kick mute on\nchannel take melody solo off\n")
	if rp.gain("kick") != 0 || rp.gain("bass") != 1 {
		t.Errorf("the kick muted, it is at %g and the bass at %g", rp.gain("kick"), rp.gain("bass"))
	}
	was := rp.made[hearsNotes].plays["bass"]
	runOrFatal(t, s, &out, "channel take bass plays pad\n")
	if got := rp.made[hearsNotes].plays["bass"]; got != "pad" || was == "pad" {
		t.Errorf("the bass plays on %q, and %q before", got, was)
	}
	for _, bad := range []string{"channel take oboe mute on", "channel take bass plays kazoo", "channel take bass level 99", "channel take bass mute perhaps"} {
		if err := Execute(s, bad); err == nil {
			t.Errorf("%q is taken", bad)
		}
	}
	want := rp.mix
	teardown(t, s)

	s = newTestSession(t, &out)
	defer teardown(t, s)
	s.files.ripTarget = filepath.Join(root, ripFile)
	runOrFatal(t, s, &out, "rip "+wav+" take\n")
	out.Reset()
	runOrFatal(t, s, &out, "channel take\n")
	if rp = s.rips["take"]; len(rp.mix) != 3 || rp.mix["melody"] != want["melody"] || rp.mix["bass"].Plays != "pad" || !rp.mix["kick"].Mute {
		t.Errorf("another day it is heard as %v, not %v", rp.mix, want)
	}
	if !strings.Contains(out.String(), "kick       plays on its own · muted") {
		t.Errorf("the channels are said as:\n%s", out.String())
	}
}

// TestTheLanesAreChannels: in the opened lanes m mutes a line, S hears it alone, J and K
// move its level and T asks what its notes play on, and the lanes show it.
func TestTheLanesAreChannels(t *testing.T) {
	a := newApp(t, 130, 30)
	rp := twoLines(a.s, "two.wav")
	a.openRip("two")
	a.render()
	typeIn(a, "mJ")
	if c := rp.mix["melody"]; !c.Mute || c.Level != -3 {
		t.Fatalf("m and J on the melody make %+v", c)
	}
	lacks(t, a, "the melody muted", "×melody", "melody plays on its own · -3 dB · muted")
	press(a, terminal.KeyDown, 0)
	typeIn(a, "S")
	lacks(t, a, "the synth alone", "●synth")
	if rp.gain("kick") != 0 || rp.gain("synth") != 1 {
		t.Errorf("S leaves the kick at %g and the synth at %g", rp.gain("kick"), rp.gain("synth"))
	}
	typeIn(a, "T")
	if a.mode != modePrompt || !strings.Contains(a.promptHint, "piano") {
		t.Fatalf("T asks %q with %q", a.promptLabel, a.promptHint)
	}
	answer(a, "pa")
	if rp.mix["synth"].Plays != "pad" {
		t.Errorf("pa names %q", rp.mix["synth"].Plays)
	}
	press(a, terminal.KeyEscape, 0)
	typeIn(a, "m")
	if !strings.HasSuffix(logOf(a), "m is a key of a line or a drum: enter on the lines or the bars opens their lanes") {
		t.Errorf("m on a row says:\n%s", logOf(a))
	}
}
