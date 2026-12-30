package stapes

import (
	"bytes"
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/lixenwraith/audio"
)

// given is what a file says is played in a recording: the notes of each line and the
// hits of each drum by its name, in the order the file has them, in the recording's
// seconds
type given struct {
	lines  []givenLine
	drums  []givenDrum
	tuning *float64          // cents off A440, nil where the file says none
	cut    string            // of a set, which cut's they are
	words  map[string]string // what the file says of a note or a hit, by wordsKey
	barred bool              // laid on the bars of a rip of the recording
}

type givenLine struct {
	name  string
	notes []audio.RipNote
}

type givenDrum struct {
	name string
	hits []audio.RipHit
}

// givenLoud is the velocity of a note or a hit whose file gives it none, as
// ParseTranscript has a note's
const givenLoud = 0.8

// line and drum are the places of a line and a drum of a name, one there from now on
func (g *given) line(name string) int {
	i := slices.IndexFunc(g.lines, func(l givenLine) bool { return l.name == name })
	if i < 0 {
		i, g.lines = len(g.lines), append(g.lines, givenLine{name: name})
	}
	return i
}

func (g *given) drum(name string) int {
	i := slices.IndexFunc(g.drums, func(d givenDrum) bool { return d.name == name })
	if i < 0 {
		i, g.drums = len(g.drums), append(g.drums, givenDrum{name: name})
	}
	return i
}

func (g *given) say(line string, key int, start float64, words string) {
	if g.words == nil {
		g.words = map[string]string{}
	}
	if words != "" {
		g.words[wordsKey(line, key, start)] = words
	}
}

func (g *given) note(line string, start, end float64, midi int, vel float64) {
	i := g.line(line)
	if vel <= 0 {
		vel = givenLoud
	}
	g.lines[i].notes = append(g.lines[i].notes, audio.RipNote{Start: start, End: max(end, start), MIDI: midi, Vel: vel, Bright: audio.RipUnmeasured, Program: -1})
}

func (g *given) hit(drum string, h audio.RipHit) {
	i := g.drum(drum)
	if h.Vel <= 0 {
		h.Vel = givenLoud
	}
	h.Drum = -1
	if d, ok := audio.InstrumentByName(drum); ok && d.IsDrum() {
		h.Drum = d
	}
	g.drums[i].hits = append(g.drums[i].hits, h)
}

// noteForm is a kind of file that gives notes, by its name's end
type noteForm struct {
	ends []string
	read func(data []byte, of *ripped, dir, cut string) (*given, error)
}

// noteForms are the files that give notes, in the order one beside a recording is looked
// for. A file of another end is read as text.
var noteForms = []noteForm{
	{[]string{".jams"}, jamsNotes},
	{[]string{".mid", ".midi"}, midiNotes},
	{[]string{".json"}, jsonNotes},
	{[]string{".txt"}, textNotes},
}

// givesNotes is whether a file is of a kind that gives notes, by its name
func givesNotes(file string) bool {
	ext := strings.ToLower(filepath.Ext(file))
	return slices.ContainsFunc(noteForms, func(f noteForm) bool { return slices.Contains(f.ends, ext) })
}

// notesBeside is the file of notes that stands beside a recording under its name, "" for
// none
func notesBeside(recording string) string {
	stem := strings.TrimSuffix(recording, filepath.Ext(recording))
	for _, f := range noteForms {
		for _, end := range f.ends {
			if fileThere(stem + end) {
				return stem + end
			}
		}
	}
	return ""
}

// textNotes reads the notes verb's own form
func textNotes(data []byte, of *ripped, _, _ string) (*given, error) {
	notes, err := transcript(string(data), of.rip)
	if err != nil {
		return nil, err
	}
	g := &given{}
	for _, n := range notes {
		line := "melody"
		switch {
		case n.MIDI < 0:
			return nil, errors.New("a rhythm with no pitches is no note to draw or to play (truth reads one)")
		case n.Bass:
			line = "bass"
		case n.Second:
			line = "under"
		}
		g.note(line, n.Start, n.End, n.MIDI, n.Vel)
	}
	return g, nil
}

// midiNotes reads a score's notes, a line a family its programs name, else its line by
// register as a rip of the file has it
func midiNotes(data []byte, _ *ripped, _, _ string) (*given, error) {
	score, err := audio.ReadMIDI(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	g := &given{}
	for _, n := range score.Notes {
		line := "melody"
		switch f := programFamily(n.Program); {
		case f >= 0 && ownPlayers[audio.RipFamilies[f]] != "":
			line = audio.RipFamilies[f]
		case n.Bass:
			line = "bass"
		case n.Second:
			line = "under"
		}
		g.note(line, n.Start, n.End, n.MIDI, n.Vel)
	}
	for _, h := range score.Hits {
		g.hit(audio.InstrumentName(h.Drum), h)
	}
	return g, nil
}

// jamsNotes reads the note_midi annotations of a JAMS file, a line each by the source it
// names, a part by its number where that is one
func jamsNotes(data []byte, _ *ripped, _, _ string) (*given, error) {
	var jam jamsFile
	if err := json.Unmarshal(data, &jam); err != nil {
		return nil, err
	}
	g, n := &given{}, 0
	for _, a := range jam.Annotations {
		if a.Namespace != "note_midi" {
			continue
		}
		n++
		line := strings.Join(strings.Fields(a.Meta.Source), "-")
		if _, err := strconv.Atoi(cmp.Or(line, "0")); err == nil {
			line = "part-" + cmp.Or(line, strconv.Itoa(n))
		}
		obs, err := jamsData(a.Data)
		if err != nil {
			return nil, fmt.Errorf("note_midi: %w", err)
		}
		for _, o := range obs {
			var key float64
			if err := json.Unmarshal(o.Value, &key); err != nil || !(key >= 0 && key < 128) {
				return nil, fmt.Errorf("note_midi: %s at %g s is no pitch", o.Value, o.Time)
			}
			g.note(line, o.Time, o.Time+o.Duration, int(math.Round(key)), 0)
		}
	}
	if n == 0 {
		return nil, errors.New("no note_midi annotation")
	}
	return g, nil
}

// jsonNotes reads a cut of a set, or a corpus loop's label
func jsonNotes(data []byte, of *ripped, dir, cut string) (*given, error) {
	var kind struct{ Clips, Events json.RawMessage }
	if err := json.Unmarshal(data, &kind); err != nil {
		return nil, err
	}
	switch {
	case kind.Clips != nil:
		return cutNotes(data, of, dir, cut)
	case kind.Events == nil:
		return nil, errors.New("neither a corpus loop's label, with events, nor a set of cuts, with clips")
	}
	var lab corpusLoop
	if err := json.Unmarshal(data, &lab); err != nil {
		return nil, err
	}
	g := &given{tuning: &lab.Tuning}
	for _, e := range lab.Events {
		at := float64(e.Frame) * audio.RipFrameSec
		switch {
		case e.Drum >= 0 && e.Drum < int(audio.DrumCount):
			g.hit(audio.InstrumentName(audio.InstrumentType(e.Drum)), audio.RipHit{Start: at, Vel: e.Vel, Key: e.Key})
		case e.MIDI > 0:
			line := strings.Join(strings.Fields(e.Part), "-")
			if e.Family >= 0 && e.Family < len(audio.RipFamilies) && ownPlayers[audio.RipFamilies[e.Family]] != "" {
				line = audio.RipFamilies[e.Family]
			}
			g.note(cmp.Or(line, "melody"), at, float64(e.End)*audio.RipFrameSec, e.MIDI, e.Vel)
		}
	}
	return g, nil
}

// cutNotes reads the notes of a cut of a set: the one named, else the one that holds the
// recording among its sounds, else the only one
func cutNotes(data []byte, of *ripped, dir, cut string) (*given, error) {
	var set reviewSet
	if err := json.Unmarshal(data, &set); err != nil {
		return nil, err
	}
	at := slices.IndexFunc(set.Clips, func(c reviewClip) bool {
		if cut != "" {
			return c.Key == cut
		}
		return slices.ContainsFunc(c.Sounds, func(s reviewSound) bool { return sameFile(filepath.Join(dir, s.Src["1"]), of.file) })
	})
	var keys []string
	for _, c := range set.Clips {
		keys = append(keys, c.Key)
	}
	switch {
	case at < 0 && cut != "":
		return nil, fmt.Errorf("no cut %q: it has %s", cut, listOf(keys, 8))
	case at < 0 && len(set.Clips) != 1:
		return nil, fmt.Errorf("none of its cuts sounds %s: name one, of %s", filepath.Base(of.file), listOf(keys, 8))
	}
	c := &set.Clips[max(at, 0)]
	g := c.given()
	g.cut = c.Key
	return g, nil
}

// sameFile is whether two paths are of one file
func sameFile(a, b string) bool {
	x, err := os.Stat(a)
	if err != nil {
		return false
	}
	y, err := os.Stat(b)
	return err == nil && os.SameFile(x, y)
}

// givenRip is a recording with the notes a file gives, on the bars of a rip of it, or on
// a beat a second where the recording was only opened
func givenRip(of *ripped, g *given) *ripped {
	r := *of.rip
	out := &audio.Rip{BPM: r.BPM, Meter: r.Meter, Beats: r.Beats, Downbeat: r.Downbeat, Root: r.Root, Scale: r.Scale, Tuning: r.Tuning}
	g.barred = of.barred()
	if g.tuning != nil {
		out.Tuning = *g.tuning
	}
	for _, l := range g.lines {
		if l.name != "bass" {
			out.Lines = append(out.Lines, audio.RipLine{Name: l.name})
		}
		for _, n := range l.notes {
			n.Bass, n.Line = l.name == "bass", max(len(out.Lines)-1, 0)
			out.Notes = append(out.Notes, n)
		}
	}
	slices.SortStableFunc(out.Notes, func(a, b audio.RipNote) int { return cmp.Compare(a.Start, b.Start) })
	return &ripped{rip: out, x: of.x, rate: of.rate, channels: of.channels, sum: of.sum, by: of.by, file: of.file, given: g}
}

// barred is whether a rip has bars to count by, its own or those of the rip its notes
// are laid beside
func (rp *ripped) barred() bool { return !rp.plain && (rp.given == nil || rp.given.barred) }

// drums are the names of the drums struck, as the lanes and the channels have them
func (rp *ripped) drums() (names []string) {
	if rp.given != nil {
		for _, d := range rp.given.drums {
			names = append(names, d.name)
		}
		return names
	}
	for _, h := range rp.rip.Hits() {
		if n := audio.InstrumentName(h.Drum); h.Drum >= 0 && !slices.Contains(names, n) {
			names = append(names, n)
		}
	}
	return names
}

// drum is a drum's hits in seconds, and whether it is one of the rip's
func (rp *ripped) drum(name string) (hits []audio.RipHit, ok bool) {
	if rp.given != nil {
		for _, d := range rp.given.drums {
			if d.name == name {
				return d.hits, true
			}
		}
		return nil, false
	}
	for _, h := range rp.rip.Hits() {
		if h.Drum >= 0 && audio.InstrumentName(h.Drum) == name {
			hits = append(hits, h)
		}
	}
	return hits, len(hits) > 0
}

// cmdLabel lays the notes a file gives on a recording, to be heard and drawn as a rip's
func cmdLabel(s *Session, a []string) error {
	if a[1] != "of" || len(a) == 4 || len(a) == 5 && a[3] != "cut" {
		return fmt.Errorf("usage: %s", commands["label"].usage)
	}
	cut := ""
	if len(a) == 5 {
		cut = a[4]
	}
	file, err := filepath.Abs(s.path(a[0]))
	if err != nil {
		return err
	}
	data, err := os.ReadFile(file)
	if err != nil {
		return err
	}
	on := s.heardName(a[2])
	of := s.heardAs(on)
	switch {
	case of == nil && !isSound(a[2]):
		return fmt.Errorf("%q: nothing ripped under that name this session, and no recording", a[2])
	case of == nil:
		if on, of, err = s.openSound(a[2]); err != nil {
			return err
		}
	case of.x == nil:
		return fmt.Errorf("%s is a score: no recording to lay notes on", a[2])
	}
	read := textNotes
	for _, f := range noteForms {
		if slices.Contains(f.ends, strings.ToLower(filepath.Ext(file))) {
			read = f.read
		}
	}
	g, err := read(data, of, filepath.Dir(file), cut)
	if err != nil {
		return fmt.Errorf("%s: %w", a[0], err)
	}
	rp := givenRip(of, g)
	notes, hits := len(rp.rip.Notes), 0
	for _, d := range g.drums {
		hits += len(d.hits)
	}
	if notes+hits == 0 {
		return fmt.Errorf("%s: no note and no hit", a[0])
	}
	name := file
	if g.cut != "" {
		name = filepath.Join(file, g.cut)
	}
	if s.heard.name == name {
		s.closeSound(name)
	}
	if s.opened == nil {
		s.opened = map[string]*ripped{}
	}
	s.opened[name], s.laid = rp, name
	fmt.Fprintf(s.out, "%s on %s: %s on %s, %s\n", recordingWord(name), recordingWord(on), plural(notes, "note"), plural(len(g.lines), "line"), plural(hits, "hit"))
	return nil
}
