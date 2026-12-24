package stapes

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/lixenwraith/audio"
)

// kindFrames is frames of n frames whose pitch head is sure of one pitch on
// the first sounding of them and whose family head gives share of every frame
// to the family named, the rest to the piano
func kindFrames(n, sounding int, family string, share float32) *audio.RipFrames {
	k, pitches := len(audio.RipFamilies), audio.RipPitches
	f := &audio.RipFrames{Hop: audio.RipFrameSec, Salience: make([]float32, n*pitches), Family: make([]float32, n*k)}
	at := slices.Index(audio.RipFamilies[:], family)
	for t := range n {
		if t < sounding {
			f.Salience[t*pitches+40] = 0.9
		}
		f.Family[t*k+at], f.Family[t*k] = share, f.Family[t*k]+1-share
	}
	return f
}

// TestAKindIsReadFromWhatTheModelsSay: singing or a guitar where the family
// head gives it half or more of the frames something sounds in, no kind where
// it gives less, nothing sounds or no head says; a rip that holds hits is of
// drums, but under such a family only at kindDrums a minute, its hits else to go
func TestAKindIsReadFromWhatTheModelsSay(t *testing.T) {
	quiet := &audio.Rip{}
	struck := &audio.Rip{Meter: audio.Meter{Num: 4, Den: 4}, Beats: []float64{0, 0.5, 1, 1.5, 2}, Bars: []audio.RipBar{{}}}
	struck.Bars[0].Drums[audio.InstrKick] = []audio.Step{{Pos: 0, Vel: 1}}
	if len(struck.Hits()) != 1 {
		t.Fatalf("the struck rip holds %d hit(s), want 1", len(struck.Hits()))
	}
	for _, c := range []struct {
		name    string
		r       *audio.Rip
		f       *audio.RipFrames
		want    string
		nodrums bool
	}{
		{"singing", quiet, kindFrames(100, 60, "voice", 0.8), soundVoice, false},
		{"a guitar", quiet, kindFrames(100, 60, "guitar", 0.5), soundGuitar, false},
		{"a guitar under half", quiet, kindFrames(100, 60, "guitar", 0.4), "", false},
		{"strings", quiet, kindFrames(100, 60, "strings", 1), "", false},
		{"nothing sounding", quiet, kindFrames(100, 0, "voice", 1), "", false},
		{"no frames", quiet, nil, "", false},
		{"no family head", quiet, &audio.RipFrames{Salience: make([]float32, audio.RipPitches)}, "", false},
		{"drums under singing", struck, kindFrames(60, 40, "voice", 1), soundDrums, false},
		{"a guitar's few false hits", struck, kindFrames(2000, 1500, "guitar", 0.9), soundGuitar, true},
		{"a few hits under no family", struck, kindFrames(2000, 1500, "strings", 1), soundDrums, false},
		{"no rip", nil, kindFrames(100, 60, "voice", 1), "", false},
	} {
		if got, nodrums := readKind(c.r, c.f); got != c.want || nodrums != c.nodrums {
			t.Errorf("%s: read as %q, its hits to go %v; want %q, %v", c.name, got, nodrums, c.want, c.nodrums)
		}
	}
}

// TestARipWithNoDrumsHasNoHit: a rip whose drums are dropped gives no hit, neither
// its bars' nor those it heard in time
func TestARipWithNoDrumsHasNoHit(t *testing.T) {
	r := &audio.Rip{Meter: audio.Meter{Num: 4, Den: 4}, Beats: []float64{0, 0.5, 1, 1.5, 2}, Bars: make([]audio.RipBar, 1),
		Drums: []audio.RipHit{{Start: 0.01, Drum: audio.InstrKick, Vel: 1}}}
	r.Bars[0].Drums[audio.InstrKick] = []audio.Step{{Vel: 1}}
	if n := len(r.Hits()); n != 1 {
		t.Fatalf("%d hits before, want one", n)
	}
	if dropDrums(r); len(r.Hits()) != 0 {
		t.Errorf("hits %v left of a rip with no drums", r.Hits())
	}
}

// TestARootsKindsAreTheSetsItHolds: a root's rip.<kind>.toml is the set a
// recording read as that kind is ripped under; one that does not load is named
// and left out, and a root with none holds none
func TestARootsKindsAreTheSetsItHolds(t *testing.T) {
	root := t.TempDir()
	var said []string
	say := func(l string) { said = append(said, l) }
	if kinds := loadKinds(root, say); kinds != nil || said != nil {
		t.Errorf("an empty root: %v, %q", kinds, said)
	}
	writeFile(t, filepath.Join(root, "rip.voice.toml"), "[rip]\nrelease = 0.575\n")
	writeFile(t, filepath.Join(root, "rip.guitar.toml"), "[rip]\nstart = 0.5\n")
	kinds := loadKinds(root, say)
	want := audio.DefaultRipParams()
	want.Release = 0.575
	if len(kinds) != 1 || kinds[soundVoice] != want {
		t.Errorf("the root's kinds %+v, want singing's alone, the built-in thresholds with its release", kinds)
	}
	if len(said) != 2 || !strings.Contains(said[0], "rip.voice.toml, for a recording read as voice") || !strings.Contains(said[1], "rip.guitar.toml") || !strings.Contains(said[1], "the root's own used for guitar") {
		t.Errorf("said %q", said)
	}
	if _, err := os.Stat(kindFile(root, soundVoice)); err != nil {
		t.Errorf("singing's file is %s: %v", kindFile(root, soundVoice), err)
	}
}
