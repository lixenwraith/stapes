package stapes

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/genetic"
)

// channel is how a line or a drum of a rip is heard, in its notes and in its song: the
// sound its notes play on, its own where that says none, and its loudness
type channel struct {
	Plays string  `json:",omitempty"` // a recorded instrument, a voice, or for a drum a sound
	Level float64 `json:",omitempty"` // dB
	Mute  bool    `json:",omitempty"`
	Solo  bool    `json:",omitempty"`
}

// playsHeard is what a line plays on to be heard on the voice the rip has for it
const playsHeard = "heard"

// ownPlayers is the voice of stapes' own a line's notes play on where no recorded
// instrument does, by the line's name as sampledPlayers has it
var ownPlayers = map[string]string{
	"melody": "piano", "under": "pluck", "piano": "piano", "guitar": "pluck", "bass": "bass",
	"voice": "lead", "strings": "pad", "winds": "lead", "synth": "lead",
}

// channelsOf are the lines and the drums of a rip in the order its lanes stand
func channelsOf(rp *ripped) []string {
	lanes, _, _ := ripLanes(rp, 0)
	names := make([]string, len(lanes))
	for i, l := range lanes {
		names[i] = l.name
	}
	return names
}

// gain is how loud a channel is heard, by itself and the solos beside it
func (rp *ripped) gain(name string) float64 {
	c := rp.mix[name]
	solo := slices.ContainsFunc(slices.Collect(maps.Values(rp.mix)), func(c channel) bool { return c.Solo })
	if c.Mute || solo && !c.Solo {
		return 0
	}
	return math.Pow(10, c.Level/20)
}

// setChannels gives the deck the loudness of each channel of the rip it holds
func (s *Session) setChannels() {
	rp := s.heard.of
	if rp == nil {
		return
	}
	for i, k := range s.heard.holds {
		for j, name := range rp.made[k].tracks {
			if name != "" {
				s.eng.Deck().SetTrackLevel(i, j, rp.gain(name))
			}
		}
	}
}

// --- what the notes play on ---

// noteTracks is a rip's transcript as the deck plays it, a track a line and a drum: each
// line on the sound its channel names, else on its player's recorded instrument, and on
// a voice of stapes' own where the set, nil for none, holds neither. It says which.
func (s *Session) noteTracks(name string, rp *ripped, set *sampleSet) (audio.DeckSound, []string, map[string]string, error) {
	r := rp.rip
	names := channelsOf(rp)
	parts := make([]notePart, len(names))
	plays := map[string]string{}
	for i, n := range names {
		p := &parts[i]
		p.name = n
		if hits, ok := rp.drum(n); ok {
			p.hits = hits
			if p.sound, plays[n] = s.drumSound(name, rp, n); p.sound == nil {
				return audio.DeckSound{}, nil, nil, fmt.Errorf("no sound %q to play its hits on", n)
			}
			continue
		}
		who := n
		for _, e := range r.Notes {
			if lineOf(r, e) != n || e.Further {
				continue
			}
			if len(p.notes) == 0 {
				who = playerOf(r, e)
			}
			at := frameAt(e.Start)
			p.notes = append(p.notes, audio.RipEvent{At: at, For: max(frameAt(e.End)-at, 1), MIDI: e.MIDI, Vel: e.Vel})
		}
		p.set, p.instr, p.voice, plays[n] = s.linePlayer(name, rp, n, who, set)
	}
	tracks := make([]audio.DeckTrack, len(parts))
	_, err := apart(s, func() (struct{}, error) {
		for i := range parts {
			if err := s.stopped(); err != nil {
				return struct{}{}, err
			}
			clips, err := parts[i].clips(r.Tuning)
			if err != nil && parts[i].instr != nil { // a recorded note that does not read: the line still sounds
				n := parts[i].name
				parts[i].instr, parts[i].voice = nil, s.ownVoice(playerWord(n))
				plays[n] = parts[i].voice.Name + ", as " + err.Error()
				clips, err = parts[i].clips(r.Tuning)
			}
			if err != nil {
				return struct{}{}, err
			}
			tracks[i] = audio.DeckTrack{Level: rp.gain(parts[i].name), Clips: clips}
		}
		return struct{}{}, nil
	})
	return audio.DeckSound{Tracks: tracks}, names, plays, err
}

// lineOf is the name of the line a note is on, as the lanes name it
func lineOf(r *audio.Rip, n audio.RipNote) string {
	switch {
	case n.Bass:
		return "bass"
	case n.Line >= 0 && n.Line < len(r.Lines):
		return r.Lines[n.Line].Name
	}
	return ""
}

// playerWord is a line's name where a table of players has it, else the melody's
func playerWord(line string) string {
	if ownPlayers[line] == "" {
		return "melody"
	}
	return line
}

// ownVoice is the voice of stapes' own a line plays on, as the documents hold it
func (s *Session) ownVoice(player string) *audio.VoiceDef {
	name := ownPlayers[playerWord(player)]
	if v, ok := s.voices.get(name); ok && audio.ValidateVoice(v) == nil {
		return v
	}
	if v := audio.VoiceDefByName(name); v != nil {
		return v
	}
	return &audio.VoiceDef{Name: name}
}

// linePlayer is what plays a line's notes: the instrument or the voice its channel
// names where it is there, else its player's own, and the name of it
func (s *Session) linePlayer(name string, rp *ripped, line, who string, set *sampleSet) (*sampleSet, *sampleInstr, *audio.VoiceDef, string) {
	want := rp.mix[line].Plays
	switch {
	case want == "":
	case want == playsHeard:
		for _, l := range ripLines(rp.rip) {
			if l.word == line && *l.voice != nil {
				return nil, nil, *l.voice, "the voice heard"
			}
		}
	default:
		if set != nil {
			if in := set.instrument(want); in != nil {
				return set, in, nil, want
			}
		}
		if v, ok := s.voices.get(want); ok && audio.ValidateVoice(v) == nil {
			return nil, nil, v, want
		}
		if v := audio.VoiceDefByName(want); v != nil {
			return nil, nil, v, want
		}
	}
	if set != nil {
		if in := set.player(playerWord(who)); in != nil {
			return set, in, nil, in.name
		}
	}
	v := s.ownVoice(who)
	return nil, nil, v, v.Name
}

// ownVoices is whether every line of a rip's transcript as it was made plays on a voice
// of stapes' own, as where the root holds no recorded notes
func (s *Session) ownVoices(rp *ripped) bool {
	for line, on := range rp.made[hearsNotes].plays {
		if _, drum := rp.drum(line); !drum && audio.VoiceDefByName(on) == nil && !s.voices.has(on) {
			return false
		}
	}
	return true
}

// drumsLike are the sounds the hits of a drum play on that no sound is named for, by a
// word of its name, the last any other's
var drumsLike = [...]struct{ word, sound string }{
	{"kick", "kick"}, {"snare", "snare"}, {"hat", "hihat"}, {"tom", "tom"}, {"bell", "ridebell"}, {"ride", "ride"},
	{"crash", "crash"}, {"cymbal", "crash"}, {"clap", "clap"}, {"", "snare"},
}

// drumSound is the sound a drum's hits play on, its channel's or its own
func (s *Session) drumSound(name string, rp *ripped, drum string) (*audio.SoundDef, string) {
	like := drumsLike[slices.IndexFunc(drumsLike[:], func(d struct{ word, sound string }) bool { return strings.Contains(strings.ToLower(drum), d.word) })].sound
	for _, n := range []string{rp.mix[drum].Plays, drum, like} {
		if n == "" {
			continue
		}
		if d, ok := s.sounds.get(n); ok && audio.ValidateSound(d) == nil {
			return d, n
		}
		if d := audio.SoundDefByName(n); d != nil {
			return d, n
		}
	}
	return nil, ""
}

// channelSounds are the sounds a line's or a drum's notes can play on, its own first
func (s *Session) channelSounds(name string, rp *ripped, line string) []string {
	var out []string
	add := func(n string) {
		if n != "" && !slices.Contains(out, n) {
			out = append(out, n)
		}
	}
	if _, drum := rp.drum(line); drum {
		add(line)
		if n := name + "_" + line; s.sounds.has(n) { // the song's own, matched to the recording
			add(n)
		}
		for _, n := range s.sounds.order {
			add(n)
		}
		return out
	}
	for _, l := range ripLines(rp.rip) {
		if l.word == line && *l.voice != nil {
			add(playsHeard)
		}
	}
	add(ownPlayers[playerWord(line)])
	for _, v := range []string{"piano", "pluck", "pad", "lead", "bass"} {
		add(v)
	}
	for _, v := range s.voices.order {
		add(v)
	}
	if set, err := loadSampleSet(s.notesFolder("")); err == nil {
		var names []string
		for _, in := range slices.Concat(set.other, set.bass) {
			names = append(names, in.name)
		}
		slices.Sort(names)
		if in := set.player(playerWord(line)); in != nil {
			add(in.name)
		}
		for _, n := range names {
			add(n)
		}
	}
	return out
}

// notePart is a line's notes, or a drum's hits, and what plays them
type notePart struct {
	name  string
	notes []audio.RipEvent
	hits  []audio.RipHit
	set   *sampleSet
	instr *sampleInstr
	voice *audio.VoiceDef
	sound *audio.SoundDef
}

func (p *notePart) clips(cents float64) ([]audio.Clip, error) {
	var clips []audio.Clip
	var err error
	switch {
	case p.sound != nil:
		clips, err = p.hitClips()
	case p.instr != nil:
		clips, err = p.sampledClips(cents)
	default:
		clips = p.voiceClips(cents)
	}
	slices.SortStableFunc(clips, func(a, b audio.Clip) int { return a.At - b.At })
	return clips, err
}

func floats(x []float64) []float32 {
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = float32(v)
	}
	return out
}

// sampledClips lays a line on recorded notes as play does, each recording once and a
// note pieces of it
func (p *notePart) sampledClips(cents float64) ([]audio.Clip, error) {
	type shifted struct {
		x []float64
		f []float32
	}
	of := map[sampleKey]shifted{}
	var clips []audio.Clip
	for _, e := range p.notes {
		l, err := p.set.lay(p.instr, e, cents)
		if err != nil {
			return nil, err
		}
		s, ok := of[l.key]
		if !ok {
			if s.x, err = l.sound(); err != nil {
				return nil, err
			}
			s.f = floats(s.x)
			of[l.key] = s
		}
		cut, cross, rest := l.pieces(s.x, e.For)
		at, gain := e.At, float32(sampledLevel*e.Vel)
		for _, x := range [][]float32{s.f[:cut], floats(cross), s.f[rest:]} {
			if len(x) > 0 {
				clips = append(clips, audio.Clip{At: at, Left: x, Gain: gain})
				at += len(x)
			}
		}
	}
	return clips, nil
}

// alike makes each different thing asked for once, over the cores
func alike[K comparable](keys []K, make func(K) []float32) map[K][]float32 {
	var once []K
	seen := map[K]bool{}
	for _, k := range keys {
		if !seen[k] {
			seen[k], once = true, append(once, k)
		}
	}
	out := map[K][]float32{}
	var mu sync.Mutex
	genetic.Parallel(genetic.WithWorkers(context.Background(), 0), len(once), func(_ context.Context, i int) {
		x := make(once[i])
		mu.Lock()
		out[once[i]] = x
		mu.Unlock()
	})
	return out
}

// voiceTail is how long a voice's note is let ring once let go, in seconds
const voiceTail = 1.0

// voiceClips lays a line on a voice, as loud as the recorded notes: notes of one key,
// a length and a velocity alike to a hundredth and a sixteenth are one render
func (p *notePart) voiceClips(cents float64) []audio.Clip {
	type note struct{ midi, long, vel int }
	keyed := func(e audio.RipEvent) note {
		return note{e.MIDI, max(int(math.Round(float64(e.For)*100/audio.AudioSampleRate)), 2), max(int(math.Round(e.Vel*16)), 1)}
	}
	keys := make([]note, len(p.notes))
	pitches := make([]int, len(p.notes))
	for i, e := range p.notes {
		keys[i], pitches[i] = keyed(e), e.MIDI
	}
	if len(keys) == 0 {
		return nil
	}
	slices.Sort(pitches)
	gain := float32(sampledLevel / max(loudness(p.voice, pitches[len(pitches)/2]), 0.05))
	made := alike(keys, func(k note) []float32 {
		return floats(audio.RenderNoteAt(p.voice, k.midi, cents, float64(k.vel)/16, float64(k.long)/100, voiceTail))
	})
	clips := make([]audio.Clip, len(p.notes))
	for i, e := range p.notes {
		clips[i] = audio.Clip{At: e.At, Left: made[keys[i]], Gain: gain}
	}
	return clips
}

// hitClips lays a drum's hits on its sound, each as long as the rip says it sounds, four
// takes of it by turns
func (p *notePart) hitClips() ([]audio.Clip, error) {
	type hit struct{ vel, long, take int }
	keys := make([]hit, len(p.hits))
	for i, h := range p.hits {
		keys[i] = hit{max(int(math.Round(h.Vel*16)), 1), int(math.Round(h.Length * 100)), i % 4}
	}
	var mu sync.Mutex
	var failed error
	made := alike(keys, func(k hit) []float32 {
		x, err := audio.RenderHit(p.sound, audio.SoundShape{}, float64(k.vel)/16, float64(k.long)/100, k.take)
		if err != nil {
			mu.Lock()
			failed = err
			mu.Unlock()
		}
		return floats(x)
	})
	clips := make([]audio.Clip, len(p.hits))
	for i, h := range p.hits {
		clips[i] = audio.Clip{At: frameAt(h.Start), Left: made[keys[i]], Gain: 1}
	}
	return clips, failed
}

// --- the song by its channels ---

// songTracks renders a song a channel at a time, the instruments its patterns name by
// the line or the drum of the rip each plays, laid from a second on
func (s *Session) songTracks(name string, rp *ripped, d *audio.SongDef, at float64) (audio.DeckSound, []string, error) {
	tl, err := s.songTimeline(d)
	if err != nil {
		return audio.DeckSound{}, nil, err
	}
	names := channelsOf(rp)
	first := ""
	if len(rp.rip.Lines) > 0 {
		first = rp.rip.Lines[0].Name
	}
	by := map[string][]audio.InstrumentType{}
	for i := range d.Bars {
		for _, n := range d.Patterns(i) {
			pd := s.patternDef(n)
			if pd == nil {
				continue
			}
			for _, t := range pd.Track {
				instr, ok := audio.InstrumentByName(t.Instr)
				if !ok {
					continue
				}
				line, own := strings.CutPrefix(t.Instr, name+"_")
				if line, own = strings.CutSuffix(line, "_voice"); !own {
					if line = t.Instr; !slices.Contains(names, line) { // the shipped lead
						line = first
					}
				}
				if !slices.Contains(by[line], instr) {
					by[line] = append(by[line], instr)
				}
			}
		}
	}
	lines := slices.Sorted(maps.Keys(by))
	tracks := make([]audio.DeckTrack, len(lines))
	for i, l := range lines {
		buf, err := s.renderBars(d, tl, by[l])
		if err != nil {
			return audio.DeckSound{}, nil, err
		}
		tracks[i] = audio.DeckTrack{Level: rp.gain(l), Clips: []audio.Clip{{At: frameAt(at), Left: floats(buf), Gain: 1}}}
	}
	return audio.DeckSound{Tracks: tracks}, lines, nil
}

// --- the verb ---

// cmdChannel sets how a line or a drum of a rip is heard, or lists them
func cmdChannel(s *Session, a []string) error {
	name := s.heardName(a[0])
	rp := s.heardAs(name)
	if rp == nil || rp.plain {
		return fmt.Errorf("%q: nothing ripped under that name this session (rip first)", name)
	}
	if !rp.recalled {
		s.recall(name, rp)
	}
	names := channelsOf(rp)
	if len(a) == 1 {
		for _, n := range names {
			fmt.Fprintf(s.out, "%-10s %s\n", n, s.channelWords(name, rp, n))
		}
		return nil
	}
	line := a[1]
	if !slices.Contains(names, line) {
		return fmt.Errorf("%q: %s has %s", line, name, strings.Join(names, ", "))
	}
	c := rp.mix[line]
	was := c
	onOff := map[string]bool{"on": true, "off": false}
	for w := a[2:]; len(w) > 0; w = w[2:] {
		if len(w) == 1 {
			if w[0] == "plays" {
				fmt.Fprintf(s.out, "%s plays on any of: %s\n", line, strings.Join(s.channelSounds(name, rp, line), " "))
				return nil
			}
			return fmt.Errorf("usage: %s", commands["channel"].usage)
		}
		on, ok := onOff[w[1]]
		switch w[0] {
		case "mute", "solo":
			if !ok {
				return fmt.Errorf("%s %q: want on or off", w[0], w[1])
			}
			if w[0] == "mute" {
				c.Mute = on
			} else {
				c.Solo = on
			}
		case "level":
			db, err := strconv.ParseFloat(w[1], 64)
			if err != nil || !(db >= -60 && db <= 24) {
				return fmt.Errorf("level %q: want -60 to 24 dB", w[1])
			}
			c.Level = db
		case "plays":
			if c.Plays = w[1]; w[1] == "own" {
				c.Plays = ""
			} else if !slices.Contains(s.channelSounds(name, rp, line), w[1]) {
				return fmt.Errorf("%q: %s cannot play on that (channel %s %s plays lists what it can)", w[1], line, name, line)
			}
		default:
			return fmt.Errorf("usage: %s", commands["channel"].usage)
		}
	}
	if rp.mix == nil {
		rp.mix = map[string]channel{}
	}
	if rp.mix[line] = c; c == (channel{}) {
		delete(rp.mix, line)
	}
	if c.Plays != was.Plays && rp.made[hearsNotes].sound.Tracks != nil {
		if err := s.makeSound(name, rp, hearsNotes, s.heard.dir); err != nil {
			rp.mix[line] = was
			return stoppedAs("channel", err, line+" plays on what it did")
		}
		if s.heard.of == rp {
			s.loadDeck()
		}
	}
	if s.heard.of == rp {
		s.setChannels()
	}
	kept := ""
	if err := s.keepListened(rp, func(l *listened) { l.setMix(recordingWord(name), rp.mix) }); err != nil {
		kept = " · not kept past this session: " + err.Error()
	}
	fmt.Fprintf(s.out, "%s %s%s\n", line, s.channelWords(name, rp, line), kept)
	return nil
}

// channelWords says how a line or a drum is heard
func (s *Session) channelWords(name string, rp *ripped, line string) string {
	c := rp.mix[line]
	var parts []string
	on := rp.made[hearsNotes].plays[line]
	switch {
	case on != "":
	case c.Plays != "":
		on = c.Plays
	default:
		on = "its own"
	}
	parts = append(parts, "plays on "+on)
	if c.Level != 0 {
		parts = append(parts, fmt.Sprintf("%+.0f dB", c.Level))
	}
	switch {
	case c.Mute:
		parts = append(parts, "muted")
	case c.Solo:
		parts = append(parts, "solo")
	case rp.gain(line) == 0:
		parts = append(parts, "silent, another is solo")
	}
	return strings.Join(parts, " · ")
}

// --- what the listener set, kept ---

// listened is what a listener set and said of a recording, kept in the root's folder
// heard under the recording's checksum, whatever it was opened as: each rip's channels
// and marks by its name
type listened struct {
	File string
	Mix  map[string]map[string]channel `json:",omitempty"`
	Said map[string]*told              `json:",omitempty"` // what was said of each, "" the recording itself
	At   string                        `json:",omitempty"` // of a set, the cut looked at last
}

func (l *listened) setMix(rip string, mix map[string]channel) {
	if l.Mix == nil {
		l.Mix = map[string]map[string]channel{}
	}
	if l.Mix[rip] = maps.Clone(mix); len(mix) == 0 {
		delete(l.Mix, rip)
	}
}

// listenedDir is the root's folder of what a listener set
const listenedDir = "heard"

// listenedPath is the file what was set of a recording is kept in, by the checksum of
// the recording, or of a score's file
func (s *Session) listenedPath(rp *ripped) (string, error) {
	if s.files.ripTarget == "" {
		return "", errors.New("no root to keep it in")
	}
	sum := rp.sum
	if sum == ([32]byte{}) {
		var err error
		if sum, err = sumOf(s.path(rp.file)); err != nil {
			return "", err
		}
	}
	return filepath.Join(filepath.Dir(s.files.ripTarget), listenedDir, hex.EncodeToString(sum[:16])+".json"), nil
}

// readListened is what was set of a recording, nothing where nothing was
func (s *Session) readListened(rp *ripped) (listened, error) {
	var l listened
	path, err := s.listenedPath(rp)
	if err != nil {
		return l, err
	}
	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return l, nil
	}
	if err == nil {
		err = json.Unmarshal(data, &l)
	}
	if err != nil {
		return l, fmt.Errorf("%s: %w", path, err)
	}
	return l, nil
}

// recall gives a rip the channels and the marks kept of it, once, before it is heard or
// shown
func (s *Session) recall(name string, rp *ripped) {
	rp.recalled = true
	if s.files.ripTarget == "" {
		return
	}
	l, err := s.readListened(rp)
	if err != nil {
		if !errors.Is(err, fs.ErrNotExist) { // of a score whose file is gone
			fmt.Fprintf(s.out, "how %s's lines were heard and what was marked is not known: %v\n", name, err)
		}
		return
	}
	if len(rp.mix) == 0 {
		rp.mix = maps.Clone(l.Mix[recordingWord(name)])
	}
	if rp.told == nil {
		rp.told = l.Said[rp.keptAs(name)]
	}
}

// keepListened changes what is kept of a recording, written whole beside it and put in
// its place, so what was there stands until it is
func (s *Session) keepListened(rp *ripped, change func(*listened)) error {
	l, err := s.readListened(rp)
	if err != nil {
		return err
	}
	path, err := s.listenedPath(rp)
	if err != nil {
		return err
	}
	if l.File, err = filepath.Abs(s.path(rp.file)); err != nil {
		return err
	}
	change(&l)
	data, err := json.MarshalIndent(&l, "", " ")
	if err != nil {
		return err
	}
	return writeWhole(path, data)
}

// writeWhole writes a file beside its place and renames it there, its folder made
func writeWhole(path string, data []byte) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(path), "."+filepath.Base(path)+".*")
	if err != nil {
		return err
	}
	_, err = f.Write(append(data, '\n'))
	if serr := f.Sync(); err == nil {
		err = serr
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err == nil {
		err = os.Chmod(f.Name(), 0o644)
	}
	if err == nil {
		err = os.Rename(f.Name(), path)
	}
	if err != nil {
		os.Remove(f.Name())
	}
	return err
}
