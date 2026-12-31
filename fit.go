package stapes

import (
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/genetic"
	"github.com/lixenwraith/toml"
)

// fitOptions sizes a voice fit: the notes of a register it listens to, the
// generations run over a pool of candidate voices, the seed every draw follows
// and the candidates scored at once, the threads the process is given at 0; a
// song whose registered voices seed none of its lines, for a fit that starts
// again; and a wave every line is held to, its genes alone searched, none at ""
type fitOptions struct {
	notes, generations, pool int
	seed                     uint64
	cores                    int
	own, wave                string
}

var defaultFit = fitOptions{notes: 6, generations: 8, pool: 16, seed: 1}

// fitWords are the words that shape a fit on a verb's line, each before its
// number, with the numbers it takes, or before one of its names, a number each
var fitWords = [...]struct {
	word   string
	lo, hi int
	names  []string
	set    func(*fitOptions, int)
}{
	{"notes", 1, 64, nil, func(o *fitOptions, n int) { o.notes = n }},
	{"pool", 4, 1024, nil, func(o *fitOptions, n int) { o.pool = n }},
	{"generations", 1, 500, nil, func(o *fitOptions, n int) { o.generations = n }},
	{"seed", 0, math.MaxInt32, nil, func(o *fitOptions, n int) { o.seed = uint64(n) }},
	{"wave", 0, 0, audio.VoiceWaves[:], func(o *fitOptions, n int) { o.wave = audio.VoiceWaves[n] }},
}

// size sets what a word of fitWords names to its number or name
func (o *fitOptions) size(word, number string) error {
	for _, f := range fitWords {
		if f.word != word {
			continue
		}
		if f.names != nil {
			n := slices.Index(f.names, number)
			if n < 0 {
				return fmt.Errorf("%s %q: want %s", word, number, strings.Join(f.names, ", "))
			}
			f.set(o, n)
			return nil
		}
		n, err := strconv.Atoi(number)
		if err != nil || n < f.lo || n > f.hi {
			return fmt.Errorf("%s %q: want %d to %d", word, number, f.lo, f.hi)
		}
		f.set(o, n)
		return nil
	}
	return fmt.Errorf("%q: want notes, pool, generations, seed or wave, each before its number or name", word)
}

// fitTail is how long past a note's end its window runs, for the release
const fitTail = 0.25

// ripped is a recording ripped this session: what was heard, and the samples it
// was heard in, so fit and compress work on it without the file; a score read
// from a MIDI file has no samples
type ripped struct {
	rip      *audio.Rip
	x        []float64
	rate     int
	channels int // the file's, which hear plays as one
	file     string
	kind     string            // the kind of sound it is read as (kindOf), "" where none is read
	sound    *audio.RipSound   // the recording as Fidelity hears it, heard on first use
	heard    []*audio.VoiceDef // each line's voice as the models heard it, before the fit, in ripLines' order
	opts     ripOpts           // the words it was ripped with, the lead it was ripped under named
	voices   string            // how its lines' voices stand: "" as heard, fitted or refined
	compress bool              // the song of its name is its own, compress made it of this rip
	plain    bool              // a recording opened to be heard, with no rip of it
	given    *given            // the notes are a file's, not heard: nil for a rip
	takes    []take            // a cut's own sounds, whole files each, and the notes of each
	pictures []picture
	picture  int                  // whose notes are shown
	told     *told                // what the listener said of it, nil for nothing; a cut's is its set's
	recalled bool                 // what was kept of how it is heard has been read
	mix      map[string]channel   // how each line and drum is heard, by its lane, none as it is
	waves    map[string][]float32 // the peaks of what is drawn of it
	made     map[string]madeSound // its sounds as the deck plays them, by hear's words
	// wrote is each pattern the rip wrote as it wrote it, which a correction
	// asks before it rips over a hand edit to
	wrote map[string]*audio.PatternDef
	// passes are the listener's passes this rip was given, in the order given;
	// a rip again under other words is given those it can take (passAgain)
	passes []ripPass
	// sum is the recording's checksum as it was read, which a record of the rip
	// keeps to know the file again, zero for a score, and by what decoded it
	sum [32]byte
	by  string
}

// seconds is how long the rip runs: its recording's length, or a score's last
// beat or note's end
func (rp *ripped) seconds() float64 {
	if rp.x != nil {
		return float64(len(rp.x)) / float64(max(rp.rate, 1))
	}
	end := 0.0
	if n := len(rp.rip.Beats); n > 0 {
		end = rp.rip.Beats[n-1]
	}
	for _, n := range rp.rip.Notes {
		end = max(end, n.End)
	}
	return end
}

// barAt is the bar of the rip that holds second t: the last that starts at or
// before it, the first for a time before its downbeat
func (rp *ripped) barAt(t float64) int {
	r := rp.rip
	per := r.Meter.Beats()
	b := sort.Search(len(r.Bars), func(b int) bool { return b*per >= len(r.Beats) || r.Beats[b*per] > t })
	return max(b-1, 0)
}

// errScore refuses a verb that hears the recording a score lacks
func errScore(rp *ripped) error {
	return fmt.Errorf("%s is a score, with no recording to hear or fit to", rp.file)
}

func cmdFit(s *Session, a []string) error {
	rp, ok := s.rips[a[0]]
	if !ok {
		return fmt.Errorf("%q: nothing ripped under that name this session (rip first)", a[0])
	}
	o, w := s.fit, a[1:]
	if len(w)%2 == 1 { // a number alone is the generations
		if err := o.size("generations", w[0]); err != nil {
			return err
		}
		w = w[1:]
	}
	for ; len(w) > 0; w = w[2:] {
		if err := o.size(w[0], w[1]); err != nil {
			return err
		}
	}
	if rp.x == nil {
		return errScore(rp)
	}
	if err := s.fitVoices(rp, o); err != nil {
		return stoppedAs("fit", err, "the voices stay as they were")
	}
	for _, v := range rp.rip.Voices(a[0]) {
		if _, err := s.eng.DefineVoice(v.Clone()); err != nil {
			return fmt.Errorf("voice %q: %w", v.Name, err)
		}
		s.voices.put(v, false)
		fmt.Fprintf(s.out, "voice %s: %s, registered; the patterns naming it play it\n", v.Name, cmp.Or(v.Wave, "sine"))
	}
	rp.voices = "fitted"
	return nil
}

// cmdNotes lists a rip's transcript as heard before the grid, so a listener checks
// it by eye: each note's bar, step, degree, length, loudness and support, a
// melody-register note's brightness where measured, and the wave and family of a
// note told its voice; or writes it to a MIDI file at the rip's tempo, or to a
// WAV played on recorded notes (sampledRip).
func cmdNotes(s *Session, a []string) error {
	rp, ok := s.rips[a[0]]
	if !ok {
		return fmt.Errorf("%q: nothing ripped under that name this session (rip first)", a[0])
	}
	r := rp.rip
	if wav := len(a) > 1 && strings.EqualFold(filepath.Ext(a[1]), ".wav"); wav != (len(a) == 4 && a[2] == "sampled") || len(a) == 3 {
		return fmt.Errorf("usage: %s", commands["notes"].usage)
	}
	if len(a) == 4 {
		set, err := loadSampleSet(s.path(a[3]))
		if err != nil {
			return err
		}
		type played struct {
			x  []float64
			on string
		}
		p, err := apart(s, func() (played, error) {
			x, on, err := set.sampledRip(r, float64(len(rp.x))/float64(max(rp.rate, 1)))
			return played{x, on}, err
		})
		if err != nil {
			return stoppedAs("notes", err, "nothing written")
		}
		x, on := p.x, p.on
		f, err := os.Create(s.path(a[1]))
		if err != nil {
			return err
		}
		werr := audio.WriteWAV(f, x)
		if cerr := f.Close(); werr == nil {
			werr = cerr
		}
		if werr != nil {
			return werr
		}
		fmt.Fprintf(s.out, "%s: %d note(s) and %d hit(s) written to %s (%.1fs), %s\n", a[0], len(r.Notes), len(r.Hits()), a[1], float64(len(x))/audio.AudioSampleRate, on)
		return nil
	}
	if len(a) > 1 {
		if !isMIDI(a[1]) {
			return fmt.Errorf("%s: want a .mid file, or a .wav and sampled <dir>", a[1])
		}
		var b bytes.Buffer
		hits := r.Hits()
		if err := audio.WriteMIDI(&b, r.Notes, r.Lines, hits, r.BPM, r.Meter); err != nil {
			return err
		}
		if err := os.WriteFile(s.path(a[1]), b.Bytes(), 0o644); err != nil {
			return err
		}
		fmt.Fprintf(s.out, "%s: %d note(s) and %d hit(s) at %d bpm in %s written to %s, a track each for melody, under, bass and drums\n", a[0], len(r.Notes), len(hits), r.BPM, r.Meter, a[1])
		return nil
	}
	// support is how much of the recording's salience over a note's frames is
	// its pitch's: one for a note alone in its frames, little for one heard
	// beside a louder, a note to doubt; a score's notes are given, not heard
	var snd *audio.RipSound
	if rp.x != nil {
		var err error
		if snd, err = s.soundOf(rp); err != nil {
			return stoppedAs("notes", err, "none listed")
		}
	}
	support := func(n audio.RipNote) string {
		if snd == nil {
			return ""
		}
		f, pitches := snd.Frames, snd.Frames.Pitches()
		var own, all float64
		for t := int(n.Start / f.Hop); t < int(n.End/f.Hop) && (t+1)*pitches.Len() <= len(f.Salience); t++ {
			row := f.Salience[t*pitches.Len() : (t+1)*pitches.Len()]
			if i := n.MIDI - pitches.Min; i >= 0 && i < len(row) {
				own += float64(row[i])
			}
			var peak float32
			for _, v := range row {
				peak = max(peak, v)
			}
			all += float64(peak)
		}
		if all > 0 {
			own /= all
		}
		return fmt.Sprintf(", support %.2f", own)
	}
	var upper, unmeasured int
	for _, n := range r.Notes {
		if !n.Bass {
			upper++
			if n.Bright == audio.RipUnmeasured {
				unmeasured++
			}
		}
	}
	fmt.Fprintf(s.out, "%s: %d note(s) at %d bpm in %s, %s %s, tuned %+.0f cents, the first bar from %.2fs, brightness unmeasured on %d of %d melody-register note(s)\n", a[0], len(r.Notes), r.BPM, r.Meter, noteName(r.Root), scaleName(r.Scale), r.Tuning, r.Downbeat, unmeasured, upper)
	marks := [...]string{"bb", "b", "", "#", "x"}
	beat, per := r.Meter.Beat(), r.Meter.Beats()
	for _, n := range r.Notes {
		line := "bass"
		if !n.Bass && n.Line < len(r.Lines) {
			line = r.Lines[n.Line].Name
		}
		where, span := "before the first bar", 60/float64(max(r.BPM, 1))/audio.StepsPerBeat
		if i := sort.SearchFloat64s(r.Beats, n.Start+1e-9) - 1; i >= 0 && i+1 < len(r.Beats) {
			span = (r.Beats[i+1] - r.Beats[i]) / float64(beat)
			where = fmt.Sprintf("bar %d step %2d", i/per+1, beat*(i%per)+int(math.Round((n.Start-r.Beats[i])/span)))
		}
		deg, oct, acc := audio.PitchStep(r.Root, r.Scale, n.MIDI)
		bright := ""
		if n.Bright != audio.RipUnmeasured {
			bright = fmt.Sprintf(", bright %.2f", n.Bright)
		}
		bend := ""
		if n.Bend != 0 {
			bend = fmt.Sprintf(", bend %+.2f from %.2f", n.Bend, n.BendAt)
		}
		voice := ""
		if v := n.Voice; v != nil {
			voice = ", wave " + v.Wave
			if v.Family != "" {
				voice += ", family " + v.Family
			}
		}
		fmt.Fprintf(s.out, "%-6s %7.3fs %-20s %-4s degree %d%s octave %d, %.1f step(s) at %.2f%s%s%s%s\n", line, n.Start, where, noteName(n.MIDI), deg, marks[acc+2], oct, (n.End-n.Start)/span, n.Vel, support(n), bright, bend, voice)
	}
	return nil
}

// ripLine is one of a rip's lines as its voice is fitted: its word, the notes
// that are its and where its voice is kept
type ripLine struct {
	word  string
	of    func(audio.RipNote) bool
	voice **audio.VoiceDef
}

// ripLines are a rip's lines in the order their voices are fitted: each over the
// bass in the rip's order, the melody's first, then the bass
func ripLines(r *audio.Rip) []ripLine {
	out := make([]ripLine, 0, len(r.Lines)+1)
	for l := range r.Lines {
		out = append(out, ripLine{word: r.Lines[l].Name, of: func(n audio.RipNote) bool { return !n.Bass && n.Line == l }, voice: &r.Lines[l].Voice})
	}
	return append(out, ripLine{word: "bass", of: func(n audio.RipNote) bool { return n.Bass }, voice: &r.BassVoice})
}

// heldTo is the voice heard that a fit and a round hold each line to, in
// ripLines' order: none on a recording of a free kind (voice), since the bars
// were fitted where a label states one of the engine's voices, and a singer's is
// none of them.
func (rp *ripped) heldTo() []*audio.VoiceDef {
	if kindNamed(rp.kind).free {
		return make([]*audio.VoiceDef, len(rp.heard))
	}
	return rp.heard
}

// heldWave is the wave a fit and a round hold every line to: the one named,
// else the kind's (a guitar's string), "" for none
func (rp *ripped) heldWave(named string) string {
	return cmp.Or(named, kindNamed(rp.kind).wave)
}

// fitVoices fits a voice to each line of a rip from its voice in hand, held to
// the voice the front end heard for it (heldTo) by the session's bars and on
// the wave its kind holds it to (heldWave), and says the bars and how far the
// fit came.
func (s *Session) fitVoices(rp *ripped, o fitOptions) error {
	o.wave = rp.heldWave(o.wave)
	sc := s.ripScene(rp.x, rp.rate, rp.rip, o)
	heard := rp.heldTo()
	if slices.ContainsFunc(heard, func(v *audio.VoiceDef) bool { return v != nil }) {
		fmt.Fprintf(s.out, "the lines held to the voices the models heard by %s\n", s.bars)
	}
	lines := ripLines(rp.rip)
	was := make([]*audio.VoiceDef, len(lines))
	for reg, line := range lines {
		was[reg] = *line.voice
	}
	for reg := 0; ; reg++ {
		if err := s.stopped(); err != nil { // stopped: each line's voice as it was
			for reg, line := range lines {
				*line.voice = was[reg]
			}
			return err
		}
		if reg == len(lines) {
			return nil
		}
		line := lines[reg]
		notes := sc.lines[reg].notes
		if len(notes) == 0 {
			continue
		}
		word := line.word
		fmt.Fprintf(s.out, "fitting the %s voice over %d note(s), %d generation(s) of %d...\n", word, min(len(notes), o.notes), o.generations, o.pool)
		f := s.fitVoice(sc, reg, *line.voice, heldAt(heard, reg), o)
		if f == nil {
			continue
		}
		*line.voice, sc.lines[reg].voice = f.voice, f.voice
		fmt.Fprintf(s.out, "%s voice: %s, distance %.3f from the best seed's %.3f\n", word, cmp.Or(f.voice.Wave, "sine"), f.to, f.from)
	}
}

// fitSamples picks the notes a line is fitted on, each at least 80 ms: the
// longest and loudest first, no pitch twice until every pitch has a note
func fitSamples(notes []audio.RipNote, n int) []audio.RipNote {
	var cands []audio.RipNote
	for _, note := range notes {
		if note.End-note.Start >= 0.08 {
			cands = append(cands, note)
		}
	}
	sort.SliceStable(cands, func(i, j int) bool {
		return (cands[i].End-cands[i].Start)*cands[i].Vel > (cands[j].End-cands[j].Start)*cands[j].Vel
	})
	var out []audio.RipNote
	seen := map[int]bool{}
	for pass := range 2 {
		for _, c := range cands {
			if len(out) >= n {
				return out
			}
			if (pass == 0 && !seen[c.MIDI]) || (pass == 1 && !slices.Contains(out, c)) {
				out = append(out, c)
				seen[c.MIDI] = true
			}
		}
	}
	return out
}

// voiceGenome is a voice as a search sees it: its genes and, last, its wave as a
// fraction of the wave table; voiceFromGenome reads one back
func voiceGenome(v *audio.VoiceDef) []float64 {
	w := max(slices.Index(audio.VoiceWaves[:], cmp.Or(v.Wave, "sine")), 0)
	return append(v.Genes(), (float64(w)+0.5)/float64(len(audio.VoiceWaves)))
}

func voiceFromGenome(g []float64) *audio.VoiceDef {
	v := audio.VoiceFromGenes(audio.VoiceWaves[waveOf(g)], g[:audio.VoiceGeneCount])
	v.Name = "fitted"
	return v
}

// waveName is a voice's wave by its name, "" for no voice
func waveName(v *audio.VoiceDef) string {
	if v == nil {
		return ""
	}
	return cmp.Or(v.Wave, "sine")
}

// genomeKey names a genome to three decimals, for a cache of its score
func genomeKey(g []float64) string {
	var b strings.Builder
	for _, v := range g {
		fmt.Fprintf(&b, "%.3f,", v)
	}
	return b.String()
}

// lineNotes are a rip's notes of one of its lines (ripLines)
func lineNotes(r *audio.Rip, line ripLine) []audio.RipNote {
	var notes []audio.RipNote
	for _, n := range r.Notes {
		if line.of(n) {
			notes = append(notes, n)
		}
	}
	return notes
}

// heldAt is the voice heard line reg is held to, nil past those heard
func heldAt(heard []*audio.VoiceDef, reg int) *audio.VoiceDef {
	if reg < len(heard) {
		return heard[reg]
	}
	return nil
}

// fitPart is a line as the fit hears it: its notes and the voice it plays
// them with
type fitPart struct {
	notes []audio.RipNote
	voice *audio.VoiceDef
}

// fitScene is a recording as the fit hears it: its samples and tuning, the
// lines played in it, each with its voice, and the drums' hits with the sound
// each drum is heard on
type fitScene struct {
	x     []float64
	rate  int
	cents float64
	lines []fitPart
	hits  []audio.RipHit
	drums map[audio.InstrumentType][]float64 // each drum's take struck at full velocity
}

// ripScene is a rip's recording, its lines and its hits, each line's voice the
// one the front end heard or, where it heard none, the one presentVoices gives it
func (s *Session) ripScene(x []float64, rate int, r *audio.Rip, o fitOptions) *fitScene {
	sc := s.scene(x, rate, r.Tuning, r.Hits())
	for _, line := range ripLines(r) {
		sc.lines = append(sc.lines, fitPart{notes: lineNotes(r, line), voice: *line.voice})
	}
	sc.presentVoices(o.notes)
	return sc
}

// scene is a recording at its tuning with its hits, each drum heard on the
// sound the transport's kit plays it with
func (s *Session) scene(x []float64, rate int, cents float64, hits []audio.RipHit) *fitScene {
	sc := &fitScene{x: x, rate: rate, cents: cents, hits: hits, drums: map[audio.InstrumentType][]float64{}}
	for _, d := range fitDrums {
		name := audio.InstrumentName(d)
		if sd := audio.SoundDefByName(cmp.Or(s.kit[name], name)); sd != nil {
			if take, err := audio.RenderHit(sd, audio.SoundShape{}, 1, 0, 0); err == nil {
				sc.drums[d] = take
			}
		}
	}
	return sc
}

// fitDrums are the drums a rip hears hits of
var fitDrums = [...]audio.InstrumentType{audio.InstrKick, audio.InstrSnare, audio.InstrHihat}

// presentVoices gives each line that has no voice the registered voice nearest
// its own notes with the drums alone beside them, so each window hears every
// line that plays in it
func (sc *fitScene) presentVoices(n int) {
	alone := &fitScene{x: sc.x, rate: sc.rate, cents: sc.cents, hits: sc.hits, drums: sc.drums}
	for i, p := range sc.lines {
		if p.voice != nil || len(p.notes) == 0 {
			continue
		}
		alone.lines = []fitPart{{notes: p.notes}}
		targets := alone.targets(0, n)
		best := math.Inf(1)
		for _, v := range audio.RegisteredVoices() {
			if d := fitDistance(v, p.notes, targets, sc.cents); d < best {
				best, sc.lines[i].voice = d, v
			}
		}
	}
}

// fitTarget is one of a line's notes the fit listens to: the note, the window
// from its start to its end and fitTail, the recording there as mel frames and
// the mel energy of what else is heard playing there, each other line's notes
// with its voice and each drum's hits, all frames by RipMelBands
type fitTarget struct {
	start, end, to float64
	midi           int
	vel, dur       float64
	mel            []float64
	beside         [][]float64
}

// targets picks n of line's notes and hears each one's window
func (sc *fitScene) targets(line, n int) []fitTarget {
	return sc.hear(line, fitSamples(sc.lines[line].notes, max(n, 1)))
}

// hear hears the recording in each of samples' windows, beside what every
// other line and drum plays there
func (sc *fitScene) hear(line int, samples []audio.RipNote) []fitTarget {
	targets := make([]fitTarget, len(samples))
	for i, note := range samples {
		lo := min(int(note.Start*float64(sc.rate)), len(sc.x))
		hi := min(int((note.End+fitTail)*float64(sc.rate)), len(sc.x))
		mel := audio.MelFrames(sc.x[lo:hi], sc.rate)
		t := fitTarget{start: note.Start, end: note.End, to: note.Start + float64(hi-lo)/float64(sc.rate), midi: note.MIDI, vel: note.Vel, dur: note.End - note.Start, mel: make([]float64, len(mel)*audio.RipMelBands)}
		for f, bands := range mel {
			for b, v := range bands {
				t.mel[f*audio.RipMelBands+b] = float64(v)
			}
		}
		heard := func(x []float64) {
			if slices.ContainsFunc(x, func(v float64) bool { return v != 0 }) {
				t.beside = append(t.beside, melEnergy(x, len(t.mel)))
			}
		}
		for j, p := range sc.lines {
			if j != line && p.voice != nil {
				heard(sounding(p.voice, p.notes, sc.cents, t.start, t.to))
			}
		}
		for _, d := range fitDrums {
			heard(sc.struck(d, t.start, t.to))
		}
		targets[i] = t
	}
	return targets
}

// struck is what drum d's hits sound from from to to seconds, each its take at
// its velocity
func (sc *fitScene) struck(d audio.InstrumentType, from, to float64) []float64 {
	const sr = audio.AudioSampleRate
	lo, take := int(from*sr), sc.drums[d]
	out := make([]float64, max(int(to*sr)-lo, 0))
	for _, h := range sc.hits {
		if h.Drum != d || h.Start >= to {
			continue
		}
		k := int(h.Start*sr) - lo
		for i := max(-k, 0); i < len(take) && k+i < len(out); i++ {
			out[k+i] += take[i] * h.Vel
		}
	}
	return out
}

// sounding is what notes sound with v at cents from from to to seconds, each
// rendered from its start; a note let go before from by more than v's release
// is silent there, and where a note ends past to is no part of it
func sounding(v *audio.VoiceDef, notes []audio.RipNote, cents, from, to float64) []float64 {
	const sr = audio.AudioSampleRate
	lo := int(from * sr)
	out := make([]float64, max(int(to*sr)-lo, 0))
	for _, n := range notes {
		if n.Start >= to || n.End+v.Release < from {
			continue
		}
		x := audio.RenderNoteAt(v, n.MIDI, cents, n.Vel, min(n.End, to)-n.Start, max(to-n.End, 0))
		k := int(n.Start*sr) - lo
		for i := max(-k, 0); i < len(x) && k+i < len(out); i++ {
			out[k+i] += x[i]
		}
	}
	return out
}

// melEnergy is the engine's render x as mel frames before MelFrames' logarithm,
// at x's own scale, laid out as cells values a frame's bands after another's:
// MelFrames(x) is log1p(100 e / p²) of these, p the loudest sample
func melEnergy(x []float64, cells int) []float64 {
	m := audio.NewMelStream()
	y := audio.Resample(x, audio.AudioSampleRate, audio.RipRate)
	out := make([]float64, cells)
	for f, bands := range append(m.Write(y), m.Close()...) {
		copy(out[min(f*audio.RipMelBands, cells):], bands)
	}
	return out
}

// fitDistance is how far the recording in the targets' windows is from v
// playing the line's notes there beside what else is heard: each window's
// mixDistance, the line and every other part at a gain of its own, the mean
// over the windows; the fit's measure, which a refinement holds a voice to
func fitDistance(v *audio.VoiceDef, notes []audio.RipNote, targets []fitTarget, cents float64) float64 {
	// a note sounds alike up to any window's end it is rendered to, so each is
	// rendered once, to the last window it sounds in
	until := make([]float64, len(notes))
	for _, t := range targets {
		for k, n := range notes {
			if n.Start < t.to && n.End+v.Release >= t.start {
				until[k] = max(until[k], t.to)
			}
		}
	}
	played := make([][]float64, len(notes))
	for k, n := range notes {
		if to := until[k]; to > 0 {
			played[k] = audio.RenderNoteAt(v, n.MIDI, cents, n.Vel, min(n.End, to)-n.Start, max(to-n.End, 0))
		}
	}
	const sr = audio.AudioSampleRate
	var sum float64
	for _, t := range targets {
		lo := int(t.start * sr)
		x := make([]float64, max(int(t.to*sr)-lo, 0))
		for k, n := range notes {
			if n.Start >= t.to || n.End+v.Release < t.start {
				continue
			}
			at := int(n.Start*sr) - lo
			for i := max(-at, 0); i < len(played[k]) && at+i < len(x); i++ {
				x[at+i] += played[k][i]
			}
		}
		sum += mixDistance(append([][]float64{melEnergy(x, len(t.mel))}, t.beside...), t.mel)
	}
	return sum / float64(max(len(targets), 1))
}

// mixDistance is how far y, a window's mel frames, stands from the nearest mix
// of the parts, each part's mel energy at a gain of its own: the mean square of
// log1p(100 Σ g c) less y over the window's frames and bands, as MelDistance
// counts, the gains found by Levenberg-Marquardt over their logs
func mixDistance(parts [][]float64, y []float64) float64 {
	k, n := len(parts), len(y)
	g := make([]float64, k)
	// each cell's mix and its log1p at theta, as the cost that moved theta there
	// wrote them: the next step's Jacobian reads them rather than taking them again
	kept := make([]float64, 4*n)
	mix, logs, tryMix, tryLogs := kept[:n], kept[n:2*n], kept[2*n:3*n], kept[3*n:]
	cost := func(theta, ms, ls []float64) float64 {
		for i := range k {
			g[i] = math.Exp(theta[i])
		}
		var sum float64
		for j, want := range y {
			var m float64
			for i, c := range parts {
				m += g[i] * c[j]
			}
			ms[j], ls[j] = m, math.Log1p(100*m)
			r := ls[j] - want
			sum += r * r
		}
		return sum / float64(max(len(y), 1))
	}
	var heard, have float64
	for j, want := range y {
		heard += math.Expm1(want)
		for _, c := range parts {
			have += c[j]
		}
	}
	theta := make([]float64, k)
	if heard <= 0 || have <= 0 {
		return cost(theta, mix, logs) // silence on either side: no gain brings them nearer
	}
	for i := range theta {
		theta[i] = math.Log(heard / 100 / have) // every part at the gain that matches the energy heard
	}
	now, lambda := cost(theta, mix, logs), 1e-3
	jtj, jtr, step, next := make([]float64, k*k), make([]float64, k), make([]float64, k), make([]float64, k)
	for range mixSteps {
		clear(jtj)
		clear(jtr)
		for i := range k {
			g[i] = math.Exp(theta[i])
		}
		for j, want := range y {
			r, d := logs[j]-want, 100/(1+100*mix[j])
			for i, c := range parts {
				ji := d * g[i] * c[j]
				jtr[i] += ji * r
				jd, row := ji*d, jtj[i*k:i*k+k]
				for l := i; l < k; l++ {
					row[l] += jd * g[l] * parts[l][j]
				}
			}
		}
		moved := false
		for range mixSteps {
			if dampedSolve(jtj, jtr, lambda, step) {
				for i := range k {
					next[i] = theta[i] - step[i]
				}
				if d := cost(next, tryMix, tryLogs); d < now {
					moved = d < now*(1-1e-6)
					copy(theta, next)
					mix, tryMix, logs, tryLogs = tryMix, mix, tryLogs, logs
					now, lambda = d, lambda/4
					break
				}
			}
			lambda *= 8
		}
		if !moved {
			break
		}
	}
	return now
}

// mixSteps bounds a gain fit's steps and each step's tries at its damping
const mixSteps = 30

// dampedSolve sets x to the solution of (A + lambda diag(A)) x = b by Cholesky,
// A symmetric and given by its upper triangle; false where that is not
// positive definite
func dampedSolve(a, b []float64, lambda float64, x []float64) bool {
	k := len(b)
	l := make([]float64, k*k)
	for i := range k {
		for j := 0; j <= i; j++ {
			sum := a[j*k+i]
			if i == j {
				sum += lambda*a[i*k+i] + 1e-12
			}
			for m := range j {
				sum -= l[i*k+m] * l[j*k+m]
			}
			switch {
			case i != j:
				l[i*k+j] = sum / l[j*k+j]
			case sum <= 0:
				return false
			default:
				l[i*k+i] = math.Sqrt(sum)
			}
		}
	}
	for i := range k {
		sum := b[i]
		for m := range i {
			sum -= l[i*k+m] * x[m]
		}
		x[i] = sum / l[i*k+i]
	}
	for i := k - 1; i >= 0; i-- {
		sum := x[i]
		for m := i + 1; m < k; m++ {
			sum -= l[m*k+i] * x[m]
		}
		x[i] = sum / l[i*k+i]
	}
	return true
}

// fitted is a fit's outcome: the voice, its level set, the seed the measure put
// nearest, the distance of each on the notes listened to, and the search with
// each wave's best as it ended, before the hold scored more
type fitted struct {
	voice, seed *audio.VoiceDef
	to, from    float64
	search      *voiceSearch
	ended       [len(audio.VoiceWaves)]waveBest
}

// fitVoice searches for the voice whose engine-rendered notes sound most like
// a line's notes in the recording (searchVoice), holds what it found to the
// voice the models heard where the measure gains too little by leaving it
// (keepHeard), and sets its level; nil when the line has no note long enough.
func (s *Session) fitVoice(sc *fitScene, line int, prior, heard *audio.VoiceDef, o fitOptions) *fitted {
	fs := s.searchVoice(sc, line, prior, o)
	if fs == nil {
		return nil
	}
	ended := fs.waves
	g := fs.keepHeard(heard, o.wave != "", s.bars.wave, s.bars.genes)
	// the measure fits each part's gain, so the level is the search's blind
	// spot: set it so the voice's notes carry the loudness the recording has
	// around them
	v := voiceFromGenome(g)
	var want, have float64
	for _, t := range fs.targets {
		lo, hi := min(int(t.start*float64(sc.rate)), len(sc.x)), min(int(t.end*float64(sc.rate)), len(sc.x))
		want += rms(sc.x[lo:hi])
		have += rms(audio.RenderNoteAt(v, t.midi, sc.cents, t.vel, t.dur, 0))
	}
	if have > 0 && want > 0 {
		v.Level = min(max(v.Level*want/have, 0.1), 4) // the level ValidateVoice allows
	}
	return &fitted{voice: v, seed: fs.seed, to: -fs.eval(context.Background(), g), from: fs.from, search: fs, ended: ended}
}

// holdBars hold a fit to the voice the models heard (keepHeard): how much
// nearer the recording the measure must put another wave than theirs for the
// fit to leave it, and the rise in the measure under which each gene goes back
// to theirs, in VoiceDef.Genes' order, the level aside, both shares of the
// distance; the root's ripbars.toml they came from and its sha256, "" built in
type holdBars struct {
	wave      float64
	genes     []float64
	file, sum string
}

// builtInBars were fitted on generated loops whose labels state each voice,
// through the notes model whose file's sha256 is builtInBarsNotes
var builtInBars = holdBars{wave: 1.11, genes: []float64{
	// unison, detune, sub, fm_ratio, fm_index, fm_decay, bright, ring
	0.007143506, 0.1468149, 0.1574225, 0.6238788, 0.4026654, 0.3372779, 0.2906644, 0.05226258,
	// partials, strike_pos, tilt, inharm, inharm_track, decay_time, decay_track, damp_hz
	0.007826084, 0.7427736, 0.140903, 3.582798e-06, 0.06859592, 0.000100884, 0.06033662, 0.2548896,
	// pair, pair_level, pair_slow, hammer_hz, knock, cutoff, key_track, env_amount
	0.03151833, 0.136551, 0.03458913, 1.080298, 0.001915667, 0.01220139, 3.943127, 0.2477811,
	// env_decay, q, attack, decay, sustain, release, drive
	0.3778756, 0.1358458, 0.2925122, 0.002153558, 0.0001293399, 0.1991623, 2.245184,
}}

const builtInBarsNotes = "937c16dc7ff40f4da8a8e050508d4cebd823b1d2aa0ab40e0da95ce4957291b7"

func (b holdBars) String() string {
	if b.file == "" {
		return "the built-in bars"
	}
	return "the bars of " + b.file
}

// barsDoc is a ripbars.toml: the sha256 of the notes model's file the bars were
// fitted through, the wave's bar, and each gene's under its key in a voice
type barsDoc struct {
	Notes string             `toml:"notes"`
	Wave  float64            `toml:"wave"`
	Genes map[string]float64 `toml:"genes"`
}

// readBars reads a ripbars.toml, its bars and the notes model they were fitted
// through, refusing a key it does not know, a gene it gives no bar or no voice
// has, and a bar that is no share
func readBars(file string) (holdBars, string, error) {
	data, err := os.ReadFile(file)
	if err != nil {
		return holdBars{}, "", err
	}
	doc, err := toml.ParseDocument(data)
	if err != nil {
		return holdBars{}, "", err
	}
	var d barsDoc
	if keys := doc.Unmapped(&d); len(keys) > 0 {
		return holdBars{}, "", toml.UnknownKeys(keys)
	}
	if err := doc.Decode(&d); err != nil {
		return holdBars{}, "", err
	}
	share := func(bar float64) bool { return bar >= 0 && !math.IsInf(bar, 1) }
	if !share(d.Wave) {
		return holdBars{}, "", fmt.Errorf("the wave's bar %v is no share", d.Wave)
	}
	sum := sha256.Sum256(data)
	b := holdBars{wave: d.Wave, genes: make([]float64, len(redraws)), file: file, sum: hex.EncodeToString(sum[:])}
	for i, r := range redraws {
		bar, ok := d.Genes[r.key]
		if !ok {
			return holdBars{}, "", fmt.Errorf("it gives no bar for %s", r.key)
		}
		if !share(bar) {
			return holdBars{}, "", fmt.Errorf("%s's bar %v is no share", r.key, bar)
		}
		b.genes[i] = bar
		delete(d.Genes, r.key)
	}
	if extra := slices.Sorted(maps.Keys(d.Genes)); len(extra) > 0 {
		return holdBars{}, "", fmt.Errorf("%s is no gene of a voice's", extra[0])
	}
	return b, d.Notes, nil
}

// voiceSearch is a fit's search done: its memoized score of a genome, the
// measure's negative, the windows it listened to, the best genome, the best of
// each wave with its score, the seed the measure put nearest and its distance
type voiceSearch struct {
	eval    genetic.EvaluatorFunc[[]float64, float64]
	targets []fitTarget
	best    []float64
	waves   [len(audio.VoiceWaves)]waveBest
	seed    *audio.VoiceDef
	from    float64
	cores   int
}

// waveBest is the best genome a search scored on a wave, and its score
type waveBest struct {
	g     []float64
	score float64
}

// searchVoice searches a genome of genes and wave, or of genes alone on the
// wave o holds, seeded with every registered voice and the one given, scored
// by fitDistance around each sample note, the other lines playing beside it
// with their voices; nil when the line has no note long enough
func (s *Session) searchVoice(sc *fitScene, line int, prior *audio.VoiceDef, o fitOptions) *voiceSearch {
	targets := sc.targets(line, o.notes)
	if len(targets) == 0 {
		return nil
	}
	cents, notes := sc.cents, sc.lines[line].notes
	genes := audio.VoiceGeneCount
	fs := &voiceSearch{targets: targets, cores: cmp.Or(o.cores, runtime.GOMAXPROCS(0))}
	var mu sync.Mutex
	fs.eval = genetic.Memoize(genomeKey, func(_ context.Context, g []float64) float64 {
		v := voiceFromGenome(g)
		if audio.ValidateVoice(v) != nil || s.stopped() != nil {
			return math.Inf(-1)
		}
		d := -fitDistance(v, notes, targets, cents)
		mu.Lock()
		if w := &fs.waves[waveOf(g)]; w.g == nil || d > w.score {
			w.g, w.score = slices.Clone(g), d
		}
		mu.Unlock()
		return d
	})
	bounds, held := voiceBounds(o.wave)
	var seeds [][]float64
	if prior != nil {
		seeds = append(seeds, held(voiceGenome(prior)))
	}
	for _, v := range audio.RegisteredVoices() {
		if o.own == "" || !strings.HasPrefix(v.Name, o.own+"_") {
			seeds = append(seeds, held(voiceGenome(v)))
		}
	}
	best := math.Inf(-1)
	for _, g := range seeds {
		d := fs.eval(context.Background(), g)
		if fs.seed == nil || d > best {
			fs.seed = voiceFromGenome(g) // decoded here, before the engine owns the seeds
		}
		best = max(best, d)
	}
	fs.from = -best
	cfg := genetic.DefaultConfig()
	cfg.PoolSize, cfg.EliteCount, cfg.MaxIterations = max(o.pool, 4), max(o.pool/8, 1), o.generations
	cfg.Parallelism, cfg.Seed = fs.cores, o.seed
	cfg.PerturbationRate, cfg.PerturbationStrength = 0.15, 0.1
	e := genetic.NewEngine[[]float64, float64](fs.eval, func(rng *rand.Rand) []float64 {
		g := make([]float64, genes+1)
		for i := range g {
			g[i] = rng.Float64()
		}
		return held(g)
	}, &genetic.TournamentSelector[[]float64, float64]{TournamentSize: 3},
		&genetic.UniformCombiner[[]float64, float64, float64]{MixProbability: 0.5},
		&genetic.BoundedPerturbator{Bounds: bounds, Boundary: genetic.BoundaryReflect}, cfg)
	e.SetSeeds(seeds)
	e.SetSchedule(genetic.AdaptiveStrength[float64](0.15, 0.1, 0.01, 0.4, 1.5))
	e.SetTerminator(func(p *genetic.Pool[[]float64, float64], gen int) bool {
		fmt.Fprintf(s.out, "generation %d: distance %.3f\n", gen, -p.Stats.BestScore)
		return false
	})
	pool, err := e.Run(s.stopCtx())
	if err != nil || len(pool.Members) == 0 {
		return nil
	}
	fs.best = slices.Clone(pool.Members[0].Data)
	return fs
}

// voiceBounds are a voice genome's bounds for a search, wave held where it names
// one: a gene of no range, so no draw, cross or move leaves it; held puts a
// genome's wave inside them, as a seed's must be
func voiceBounds(wave string) ([]genetic.ParameterBounds, func([]float64) []float64) {
	n := audio.VoiceGeneCount
	bounds := make([]genetic.ParameterBounds, n+1)
	for i := range bounds {
		bounds[i] = genetic.ParameterBounds{Min: 0, Max: 1}
	}
	if w := slices.Index(audio.VoiceWaves[:], wave); w >= 0 {
		x := (float64(w) + 0.5) / float64(len(audio.VoiceWaves))
		bounds[n] = genetic.ParameterBounds{Min: x, Max: x}
	}
	return bounds, func(g []float64) []float64 {
		g[n] = min(max(g[n], bounds[n].Min), bounds[n].Max)
		return g
	}
}

// keepHeard is the search's best held to the voice the models heard: on their
// wave where the best the search scored there is within waveBar of its best and
// no wave is held, then each gene walked back to theirs where the measure gains
// under its bar by leaving it (holdHeard); the best as found where none was heard
func (fs *voiceSearch) keepHeard(heard *audio.VoiceDef, held bool, waveBar float64, bars []float64) []float64 {
	g := slices.Clone(fs.best)
	if heard == nil {
		return g
	}
	h := voiceGenome(heard)
	if w := fs.waves[waveOf(h)]; !held && waveOf(g) != waveOf(h) && w.g != nil && -w.score <= -fs.eval(context.Background(), g)*(1+waveBar) {
		g = slices.Clone(w.g)
	}
	dist := func(ctx context.Context, x []float64) float64 { return -fs.eval(ctx, x) }
	return holdHeard(genetic.WithWorkers(context.Background(), fs.cores), g, h, dist, bars, math.Inf(1))
}

// holdHeard walks genome g back to the genes h the models heard where dist
// gains too little by leaving them: each gene put back alone, side by side on
// ctx's workers, every one whose rise is under its bar, a share of dist, goes
// back at once, the cheapest first while dist stays within most, in rounds
// until none goes back. The wave and the level (the last gene) stay g's.
func holdHeard(ctx context.Context, g, h []float64, dist genetic.EvaluatorFunc[[]float64, float64], bars []float64, most float64) []float64 {
	g = slices.Clone(g)
	for d := dist(ctx, g); ; {
		var back []int
		for i := range audio.VoiceGeneCount - 1 {
			if g[i] != h[i] {
				back = append(back, i)
			}
		}
		alone := make([]float64, len(back))
		genetic.Parallel(ctx, len(back), func(ctx context.Context, k int) {
			c := slices.Clone(g)
			c[back[k]] = h[back[k]]
			alone[k] = dist(ctx, c)
		})
		var order []int
		for k, i := range back {
			if alone[k] <= d*(1+bars[i]) {
				order = append(order, k)
			}
		}
		slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(alone[a], alone[b]) })
		prefix := func(n int) []float64 {
			c := slices.Clone(g)
			for _, k := range order[:n] {
				c[back[k]] = h[back[k]]
			}
			return c
		}
		// all of them at once where that stays within most, else the most of
		// the cheapest that do
		at := make([]float64, len(order)+1)
		if len(order) > 0 {
			at[len(order)] = dist(ctx, prefix(len(order)))
		}
		n := len(order)
		if n > 0 && at[n] > most {
			genetic.Parallel(ctx, n-1, func(ctx context.Context, k int) { at[k+1] = dist(ctx, prefix(k+1)) })
			for n > 0 && at[n] > most {
				n--
			}
		}
		if n == 0 {
			return g
		}
		g, d = prefix(n), at[n]
	}
}

// waveOf is the index in audio.VoiceWaves of a genome's wave
func waveOf(g []float64) int {
	return min(max(int(g[audio.VoiceGeneCount]*float64(len(audio.VoiceWaves))), 0), len(audio.VoiceWaves)-1)
}

func rms(x []float64) float64 {
	var e float64
	for _, v := range x {
		e += v * v
	}
	return math.Sqrt(e / float64(max(len(x), 1)))
}

// cmdGenes says each voice named as a label states one, a line of JSON a voice:
// its wave and its genes in VoiceDef.Genes' order
func cmdGenes(s *Session, a []string) error {
	for _, name := range a {
		v, ok := s.voices.get(name)
		if !ok {
			return fmt.Errorf("unknown voice %q (ls voice lists them)", name)
		}
		line, err := json.Marshal(struct {
			Voice string    `json:"voice"`
			Wave  string    `json:"wave"`
			Genes []float64 `json:"genes"`
		}{name, cmp.Or(v.Wave, "sine"), v.Genes()})
		if err != nil {
			return err
		}
		fmt.Fprintf(s.out, "%s\n", line)
	}
	return nil
}

// fitsManifest is a fits directory's fits.json: the sizes its fits ran at, the
// wave they were held to and the bars they were held to the voice heard by,
// the checksum of the weight files its rips heard through, or that it fitted
// the labels' own notes and ripped nothing; a directory holds one kind
type fitsManifest struct {
	Version     int    `json:"version"`
	Notes       int    `json:"notes"`
	Pool        int    `json:"pool"`
	Generations int    `json:"generations"`
	Seed        uint64 `json:"seed"`
	Wave        string `json:"wave,omitempty"`
	Bars        string `json:"bars"`
	Weights     string `json:"weights"`
	Given       bool   `json:"given,omitempty"`
}

const (
	fitsFile    = "fits.json"
	fitsVersion = 5
)

// fitRow is one line's fit read against its loop's label. A distance is the
// fit's measure of a voice on the notes the fit listened to, or held on the
// line's other notes; a voice's genes are its own less the label's, far their
// RMS; a rise is the measure's over the search's best, less 1. Null where the
// label, the front end or the line gives none.
type fitRow struct {
	Loop       string    `json:"loop"`
	Line       string    `json:"line"`
	Notes      int       `json:"notes"`
	Listened   int       `json:"listened"`
	Held       int       `json:"held"`
	Matched    int       `json:"matched"` // the line's notes a labeled note answers
	Voice      string    `json:"voice"`   // the label's voice that plays most of them
	Share      float64   `json:"share"`   // its share of the labeled notes they match
	Windows    float64   `json:"windows"` // its share of the notes the fit listened to
	Family     string    `json:"family"`
	Wave       string    `json:"wave"`
	HeardWave  string    `json:"heard_wave"` // the wave the front end heard
	Fitted     string    `json:"fitted"`
	Heard      *float64  `json:"heard"` // the voice the front end heard
	Seed       *float64  `json:"seed"`  // the best seed
	Fit        *float64  `json:"fit"`
	Own        *float64  `json:"own"` // the label's own voice
	HeardHeld  *float64  `json:"heard_held"`
	SeedHeld   *float64  `json:"seed_held"`
	FitHeld    *float64  `json:"fit_held"`
	OwnHeld    *float64  `json:"own_held"`
	HeardGenes []float64 `json:"heard_genes"`
	SeedGenes  []float64 `json:"seed_genes"`
	FitGenes   []float64 `json:"fit_genes"`
	HeardFar   *float64  `json:"heard_far"`
	SeedFar    *float64  `json:"seed_far"`
	FitFar     *float64  `json:"fit_far"`
	// the search's end, before the hold: its best's wave and genes, each gene
	// put back alone to the heard voice's and the heard wave's best
	BestWave  string     `json:"best_wave"`
	BestGenes []float64  `json:"best_genes"`
	Rises     []*float64 `json:"rises"`
	WaveRise  *float64   `json:"wave_rise"`
}

func cmdFits(s *Session, a []string) error {
	usage := errors.New("want fits <dir> from <corpus dir> [given] [part k/n] [notes <n>] [pool <n>] [generations <n>] [seed <n>]")
	if a[1] != "from" {
		return usage
	}
	o, part, parts, given := s.fit, 0, 0, false
	for w := a[3:]; len(w) > 0; w = w[2:] {
		if w[0] == "given" {
			given, w = true, w[1:]
			if len(w) == 0 {
				break
			}
		}
		if len(w) < 2 {
			return usage
		}
		var err error
		switch w[0] {
		case "part":
			part, parts, err = parsePart(w[1])
		default:
			err = o.size(w[0], w[1])
		}
		if err != nil {
			return err
		}
	}
	return s.fits(s.path(a[0]), s.path(a[2]), o, part, parts, given)
}

// fits reads the voice fit over a corpus directory's loops that kept their
// audio: each is ripped and its lines fitted as rip does it, at o's sizes, or
// given, each voice its label states fitted on its own notes; a row a line
// fitted (fitRows) goes to <dir>/<the loop's checksum>.json. A loop on disk is
// kept; parts take the loops i%parts == part.
func (s *Session) fits(dir, from string, o fitOptions, part, parts int, given bool) error {
	if _, none := s.ripper().FrontEnd.(noModels); none && !given {
		return errNoModels // every loop would fail its rip, and the rows would hold none
	}
	if info, err := os.Stat(from); err != nil {
		return err
	} else if !info.IsDir() {
		return fmt.Errorf("%s: fits reads a corpus directory, whose labels state each note's voice", from)
	}
	var corpus corpusManifest
	if data, err := os.ReadFile(filepath.Join(from, "corpus.json")); err != nil {
		return err
	} else if err := json.Unmarshal(data, &corpus); err != nil {
		return fmt.Errorf("%s: %w", filepath.Join(from, "corpus.json"), err)
	}
	if corpus.VoiceGenes != audio.VoiceGeneCount {
		return fmt.Errorf("%s: its labels state %d genes a voice, and a voice has %d", from, corpus.VoiceGenes, audio.VoiceGeneCount)
	}
	loops, silent, err := truthSources(from)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	// written whole or not there, as parts started together each write a file
	whole := func(file string, v any) error {
		tmp := fmt.Sprintf("%s.%d.part", file, os.Getpid())
		if err := writeJSON(tmp, v); err != nil {
			return err
		}
		return os.Rename(tmp, file)
	}
	m := fitsManifest{Version: fitsVersion, Notes: o.notes, Pool: o.pool, Generations: o.generations, Seed: o.seed, Wave: o.wave, Bars: cmp.Or(s.bars.sum, "built-in"), Weights: s.earSum, Given: given}
	if given {
		m.Weights, m.Bars = "", "" // nothing is ripped, so nothing heard holds a fit
	}
	manifest := filepath.Join(dir, fitsFile)
	if data, err := os.ReadFile(manifest); err == nil {
		var was fitsManifest
		if json.Unmarshal(data, &was) != nil || was != m {
			return fmt.Errorf("%s holds %s, and these are %s: a directory holds one kind", dir, was, m)
		}
	} else if err := whole(manifest, m); err != nil {
		return err
	}
	said := s.out
	s.out = io.Discard // a search's generations are rip's and fit's to say
	defer func() { s.out = said }()
	var rows []fitRow
	var taken, kept int
	var failed []string
	stood := func(n int) error {
		return stoppedAs("fits", errStopped, fmt.Sprintf("the rows of %s stand in %s, and the same line goes on after them", plural(n, "loop"), dir))
	}
	for i, l := range loops {
		if parts > 0 && i%parts != part {
			continue
		}
		if s.stopped() != nil {
			return stood(taken)
		}
		recording, err := os.ReadFile(l.at(l.wav))
		if err != nil {
			return err
		}
		sum := sha256.Sum256(recording)
		file := filepath.Join(dir, fmt.Sprintf("%x.json", sum[:8]))
		var loop []fitRow
		if data, err := os.ReadFile(file); err == nil {
			if err := json.Unmarshal(data, &loop); err != nil {
				return fmt.Errorf("%s: %w", file, err)
			}
			kept++
		} else {
			var lab corpusLoop
			if data, err := os.ReadFile(l.at(l.truth)); err != nil {
				return err
			} else if err := json.Unmarshal(data, &lab); err != nil {
				return fmt.Errorf("%s: %w", l.truth, err)
			}
			x, rate, err := audio.ReadWAV(bytes.NewReader(recording))
			if err != nil {
				return fmt.Errorf("%s: %w", l.wav, err)
			}
			var lines []fitLine
			var sc *fitScene
			if given {
				sc = s.scene(x, rate, lab.Tuning, lab.hits())
				for _, v := range labelVoices(lab, corpus) {
					lines, sc.lines = append(lines, fitLine{word: v.name, voice: v}), append(sc.lines, fitPart{notes: v.notes})
				}
				sc.presentVoices(o.notes)
			} else {
				ripper := s.ripper()
				r, err := apart(s, func() (*audio.Rip, error) { return ripper.Samples(x, rate) })
				if errors.Is(err, errStopped) {
					return stood(taken)
				}
				if err != nil {
					failed = append(failed, fmt.Sprintf("%s: %v", l.wav, err))
					continue
				}
				for _, line := range ripLines(r) {
					lines = append(lines, fitLine{word: line.word, heard: *line.voice})
				}
				sc = s.ripScene(x, rate, r, o)
			}
			loop = s.fitRows(strings.TrimSuffix(l.wav, ".wav"), sc, lines, lab, corpus, o)
			if s.stopped() != nil { // the loop in hand is fitted in part: its rows are not written
				return stood(taken)
			}
			if err := whole(file, loop); err != nil {
				return err
			}
			fmt.Fprintf(said, "%s: %d line(s) fitted\n", l.wav, len(loop))
		}
		taken, rows = taken+1, append(rows, loop...)
	}
	what := fmt.Sprintf("fits of %d loop(s) of %s in %s at %d note(s), %d generation(s) of %d, seed %d: %d line(s)", taken, from, dir, o.notes, o.generations, o.pool, o.seed, len(rows))
	if o.wave != "" {
		what += ", held to the " + o.wave + " wave"
	}
	if given {
		what += ", each a voice its label states, on its notes"
	}
	if kept > 0 {
		what += fmt.Sprintf("; %d loop(s) were there", kept)
	}
	if silent > 0 {
		what += fmt.Sprintf("; %d loop(s) kept no audio", silent)
	}
	if parts > 0 {
		what += fmt.Sprintf("; part %d of %d", part, parts)
	}
	fmt.Fprintln(said, what)
	if len(failed) > 0 {
		fmt.Fprintf(said, "no rip of %d, as %s\n", len(failed), failed[0])
	}
	fitCounts(said, rows, corpus.Waves)
	return nil
}

// String names the kind of fits m holds
func (m fitsManifest) String() string {
	of := fmt.Sprintf("held by the bars %q through the weights %q", m.Bars, m.Weights)
	if m.Given {
		of = "on the labels' notes"
	}
	held := ""
	if m.Wave != "" {
		held = ", held to the " + m.Wave + " wave"
	}
	return fmt.Sprintf("fits of version %d, %d note(s), %d generation(s) of %d, seed %d%s, %s", m.Version, m.Notes, m.Generations, m.Pool, m.Seed, held, of)
}

// labelVoice is a voice a label's notes state: its instrument's name, its wave
// and family by the manifest's names, its genes where stated, and its notes
type labelVoice struct {
	name, wave, family string
	genes              []float64
	notes              []audio.RipNote
}

// labelVoices are the voices a label's notes were played with, in the order
// the label first states each
func labelVoices(lab corpusLoop, m corpusManifest) []*labelVoice {
	named := func(names []string, i int) string {
		if i < 0 || i >= len(names) {
			return ""
		}
		return names[i]
	}
	var out []*labelVoice
	for _, e := range lab.Events {
		if e.Drum >= 0 || e.MIDI <= 0 {
			continue
		}
		wave, family := named(m.Waves, e.Wave), named(m.Families, e.Family)
		i := slices.IndexFunc(out, func(v *labelVoice) bool {
			return v.name == e.Instr && v.wave == wave && v.family == family && slices.Equal(v.genes, e.Voice)
		})
		if i < 0 {
			i, out = len(out), append(out, &labelVoice{name: e.Instr, wave: wave, family: family, genes: e.Voice})
		}
		out[i].notes = append(out[i].notes, audio.RipNote{Start: float64(e.Frame) * audio.RipFrameSec, End: float64(e.End) * audio.RipFrameSec, MIDI: e.MIDI, Vel: e.Vel})
	}
	return out
}

// lineOwner is whose line a rip's line is: the label's voice that plays most
// of its notes that match a labeled note on the loop's clock, that voice's
// share of the labeled notes they match, a note two voices double counted for
// each, and how many of the line's notes match any; nil where none does
func lineOwner(notes []audio.RipNote, voices []*labelVoice, given []audio.RipNote) (owner *labelVoice, share float64, matched int) {
	var most, all int
	for _, v := range voices {
		n := audio.MatchNotes(notes, v.notes, true).All.Matched
		if all += n; n > most {
			owner, most = v, n
		}
	}
	if owner == nil {
		return nil, 0, 0
	}
	return owner, float64(most) / float64(all), audio.MatchNotes(notes, given, true).All.Matched
}

// fitLine is a line of a scene fits fits: a rip's, with the voice its front
// end heard, or a voice its label states
type fitLine struct {
	word  string
	heard *audio.VoiceDef
	voice *labelVoice
}

// fitRows fits each of the scene's lines in turn as rip does, at o's sizes,
// and reads it against the loop's label: a row a line fitted
func (s *Session) fitRows(loop string, sc *fitScene, lines []fitLine, lab corpusLoop, m corpusManifest, o fitOptions) []fitRow {
	finite := func(d float64) *float64 {
		if math.IsNaN(d) || math.IsInf(d, 0) {
			return nil
		}
		return &d
	}
	// a voice's distance as the search scores a seed, through its genome
	near := func(v *audio.VoiceDef, notes []audio.RipNote, targets []fitTarget) *float64 {
		if v == nil || len(targets) == 0 {
			return nil
		}
		if v = voiceFromGenome(voiceGenome(v)); audio.ValidateVoice(v) != nil {
			return nil
		}
		return finite(fitDistance(v, notes, targets, sc.cents))
	}
	apart := func(v *audio.VoiceDef, label []float64) ([]float64, *float64) {
		if v == nil || label == nil {
			return nil, nil
		}
		genes, sum := v.Genes(), 0.0
		for i, g := range label {
			genes[i] -= g
			sum += genes[i] * genes[i]
		}
		return genes, finite(math.Sqrt(sum / float64(len(genes))))
	}
	voices, given := labelVoices(lab, m), lab.notes()
	rows := []fitRow{}
	for i, l := range lines {
		notes := sc.lines[i].notes
		f := s.fitVoice(sc, i, l.heard, l.heard, o)
		if f == nil {
			continue
		}
		// the notes the fit heard, and the rest held out of it
		picked := fitSamples(notes, max(o.notes, 1))
		rest := slices.DeleteFunc(fitSamples(notes, len(notes)), func(m audio.RipNote) bool { return slices.Contains(picked, m) })
		listened, held := sc.hear(i, picked), sc.hear(i, rest)
		sc.lines[i].voice = f.voice // the lines after hear this one as fitted
		fs, best := f.search, voiceFromGenome(f.search.best)
		row := fitRow{Loop: loop, Line: l.word, Notes: len(notes), Listened: len(listened), Held: len(held), Fitted: cmp.Or(f.voice.Wave, "sine"), HeardWave: waveName(l.heard),
			Heard: near(l.heard, notes, listened), Seed: finite(f.from), Fit: finite(f.to),
			HeardHeld: near(l.heard, notes, held), SeedHeld: near(f.seed, notes, held), FitHeld: near(f.voice, notes, held), BestWave: waveName(best)}
		if l.heard != nil {
			h, d := voiceGenome(l.heard), -fs.eval(context.Background(), fs.best)
			row.Rises = make([]*float64, len(s.bars.genes))
			genetic.Parallel(genetic.WithWorkers(context.Background(), fs.cores), len(row.Rises), func(ctx context.Context, k int) {
				if c := slices.Clone(fs.best); c[k] != h[k] {
					c[k] = h[k]
					row.Rises[k] = finite(-fs.eval(ctx, c)/d - 1)
				}
			})
			if w := f.ended[waveOf(h)]; waveOf(fs.best) != waveOf(h) && w.g != nil {
				row.WaveRise = finite(-w.score/d - 1)
			}
		}
		if owner, share, matched := lineOwner(notes, voices, given); owner != nil {
			if l.voice != nil { // a voice's own notes are its line, whatever doubles them
				owner = l.voice
			}
			row.Matched, row.Voice, row.Share, row.Family, row.Wave = matched, owner.name, share, owner.family, owner.wave
			row.Windows = float64(audio.MatchNotes(picked, owner.notes, true).All.Matched) / float64(len(picked))
			if owner.genes != nil {
				own := audio.VoiceFromGenes(owner.wave, owner.genes)
				row.Own, row.OwnHeld = near(own, notes, listened), near(own, notes, held)
				row.HeardGenes, row.HeardFar = apart(l.heard, owner.genes)
				row.SeedGenes, row.SeedFar = apart(f.seed, owner.genes)
				row.FitGenes, row.FitFar = apart(f.voice, owner.genes)
				row.BestGenes, _ = apart(best, owner.genes)
			}
		}
		rows = append(rows, row)
	}
	return rows
}

// cmdBars writes the hold's bars to a file beside the sha256 of the notes
// model they were fitted through: fitted on the rows of fits directories ripped
// through the loaded models (fitBars), or with none the built-in ones
func cmdBars(s *Session, a []string) error {
	file, b, notes := s.path(a[0]), builtInBars, builtInBarsNotes
	if len(a) > 1 {
		if a[1] != "from" || len(a) < 3 {
			return errors.New("want bars <file> [from <fits dir>...]")
		}
		if notes = s.notesModel(); notes == "" {
			return errors.New("bars are fitted through the notes model that heard the voices, and none is loaded")
		}
		var rows []fitRow
		for _, dir := range a[2:] {
			r, err := s.fitsRows(s.path(dir))
			if err != nil {
				return err
			}
			rows = append(rows, r...)
		}
		b = fitBars(s.out, rows)
	}
	d := barsDoc{Notes: notes, Wave: b.wave, Genes: map[string]float64{}}
	for i, r := range redraws {
		d.Genes[r.key] = b.genes[i]
	}
	data, err := toml.Marshal(d)
	if err != nil {
		return err
	}
	if err := os.WriteFile(file+".part", data, 0o644); err != nil {
		return err
	}
	if err := os.Rename(file+".part", file); err != nil {
		return err
	}
	fmt.Fprintf(s.out, "wrote %s: the wave's bar %.4g and %d genes', fitted through the notes model %.16s\n", file, b.wave, len(b.genes), notes)
	return nil
}

// fitsRows are the rows of a fits directory ripped through the loaded models
// with no wave held, the fits the hold's bars are fitted on
func (s *Session) fitsRows(dir string) ([]fitRow, error) {
	var m fitsManifest
	if data, err := os.ReadFile(filepath.Join(dir, fitsFile)); err != nil {
		return nil, err
	} else if err := json.Unmarshal(data, &m); err != nil {
		return nil, fmt.Errorf("%s: %w", dir, err)
	}
	if m.Version != fitsVersion || m.Given || m.Wave != "" || m.Weights != s.earSum {
		return nil, fmt.Errorf("%s holds %s: bars are fitted on fits of version %d ripped through the weights loaded, %q, no wave held", dir, m, fitsVersion, s.earSum)
	}
	files, err := filepath.Glob(filepath.Join(dir, "*.json"))
	if err != nil {
		return nil, err
	}
	var rows []fitRow
	for _, f := range files {
		if filepath.Base(f) == fitsFile {
			continue
		}
		var loop []fitRow
		if data, err := os.ReadFile(f); err != nil {
			return nil, err
		} else if err := json.Unmarshal(data, &loop); err != nil {
			return nil, fmt.Errorf("%s: %w", f, err)
		}
		rows = append(rows, loop...)
	}
	return rows, nil
}

// fitBars fits the hold's bars on fits' rows and prints them by gene beside
// the built-in: a gene's where a hold's first round, from the search's best,
// brings it nearest the labels, its squared distance summed over the lines
// whose label's wave reads it; the wave's where the labels' waves are named
// right on the most of the lines whose search ended off the heard wave
func fitBars(w io.Writer, rows []fitRow) holdBars {
	b := holdBars{genes: make([]float64, len(redraws))}
	fmt.Fprintf(w, "%-12s %6s %6s %11s %11s\n", "gene", "lines", "moved", "bar", "built-in")
	for k, r := range redraws {
		var cases []barCase
		lines := 0
		for _, row := range rows {
			if row.Rises == nil || row.BestGenes == nil || row.HeardGenes == nil || r.kinds&waveKind(row.Wave) == 0 {
				continue
			}
			lines++
			if x := row.Rises[k]; x != nil {
				cases = append(cases, barCase{*x, row.HeardGenes[k] * row.HeardGenes[k], row.BestGenes[k] * row.BestGenes[k]})
			}
		}
		b.genes[k] = builtInBars.genes[k]
		if len(cases) > 0 {
			b.genes[k] = barOf(cases)
		}
		fmt.Fprintf(w, "%-12s %6d %6d %11.4g %11.4g\n", r.key, lines, len(cases), b.genes[k], builtInBars.genes[k])
	}
	var cases []barCase
	wrong := func(named bool) float64 {
		if named {
			return 0
		}
		return 1
	}
	for _, row := range rows {
		if row.Rises != nil && row.WaveRise != nil && row.HeardGenes != nil {
			cases = append(cases, barCase{*row.WaveRise, wrong(row.Wave == row.HeardWave), wrong(row.Wave == row.BestWave)})
		}
	}
	b.wave = builtInBars.wave
	if len(cases) > 0 {
		b.wave = barOf(cases)
	}
	fmt.Fprintf(w, "%-12s %6d %6d %11.4g %11.4g\n", "wave", len(cases), len(cases), b.wave, builtInBars.wave)
	return b
}

// barCase is a line a bar rules: what it costs back, its rise at or under the
// bar, and what it costs kept, past it
type barCase struct{ rise, back, kept float64 }

// barOf is the middle of the bars that cost the cases least, or the least of
// them where they run past the last rise: every bar between two rises costs
// the same, so the rises alone are tried, from no bar up
func barOf(cases []barCase) float64 {
	bars := []float64{0}
	for _, c := range cases {
		bars = append(bars, max(c.rise, 0))
	}
	slices.Sort(bars)
	bars = slices.Compact(bars)
	cost := make([]float64, len(bars))
	for i, bar := range bars {
		for _, c := range cases {
			if c.rise <= bar {
				cost[i] += c.back
			} else {
				cost[i] += c.kept
			}
		}
	}
	least := slices.Min(cost)
	near := func(c float64) bool { return c <= least+1e-12 }
	first, last := slices.IndexFunc(cost, near), 0
	for i, c := range cost {
		if near(c) {
			last = i
		}
	}
	if last == len(bars)-1 {
		return bars[first]
	}
	return (bars[first] + bars[last+1]) / 2
}

// fitCounts prints the rows counted, the lines of one voice alone and the rest
// apart, each whole and by its label's wave: how often the fitted wave is the
// label's, how often the label's own voice and how often the fit is the nearer
// on the notes listened to and held out, each distance's median, and how often
// the fit ends nearer the label's genes than the voice heard and the best seed
func fitCounts(w io.Writer, rows []fitRow, waves []string) {
	of := func(k, n int) string {
		if n == 0 {
			return "-"
		}
		return fmt.Sprintf("%d/%d", k, n)
	}
	median := func(v []float64) string {
		if len(v) == 0 {
			return "-"
		}
		slices.Sort(v)
		return fmt.Sprintf("%.3f", (v[(len(v)-1)/2]+v[len(v)/2])/2)
	}
	unowned := 0
	for _, r := range rows {
		if r.Matched == 0 {
			unowned++
		}
	}
	fmt.Fprintf(w, "%d line(s) match no labeled note and are left out. right: the fitted wave is the label's; notes, windows: the owner's mean share of the line's notes that match a labeled note and of the notes the fit listened to; short: the label's own voice is nearer the recording than the fit, the search stopped short; prefers: the fit is nearer than the label's own voice, the measure prefers another; heard, seed, fit, own: the median distance of the voice the front end heard, the best seed, the fit and the label's own voice; genes nearer than heard, seed: the fit ends nearer the label's genes than the voice heard or the best seed began\n", unowned)
	fmt.Fprintf(w, "%-46s | %-47s | %-47s | %-19s\n", "", "on the notes the fit listened to", "on the line's notes held out", "genes nearer than")
	fmt.Fprintf(w, "%-9s %-6s %5s %9s %5s %7s | %9s %9s %6s %6s %6s %6s | %9s %9s %6s %6s %6s %6s | %9s %9s\n", "lines", "wave", "rows", "right", "notes", "windows", "short", "prefers", "heard", "seed", "fit", "own", "short", "prefers", "heard", "seed", "fit", "own", "heard", "seed")
	for _, alone := range [...]bool{true, false} {
		for _, wave := range append([]string{"all"}, append(slices.Clone(waves), "")...) {
			var n, right, waved int
			var notes, windows float64
			var short, prefers, owned, nearer, both [2]int
			var dist [2][4][]float64
			for _, r := range rows {
				if r.Matched == 0 || (r.Share == 1) != alone || (wave != "all" && r.Wave != wave) {
					continue
				}
				n, notes, windows = n+1, notes+r.Share, windows+r.Windows
				if r.Wave != "" {
					waved++
					if r.Fitted == r.Wave {
						right++
					}
				}
				for h, d := range [2][4]*float64{{r.Heard, r.Seed, r.Fit, r.Own}, {r.HeardHeld, r.SeedHeld, r.FitHeld, r.OwnHeld}} {
					for k, v := range d {
						if v != nil {
							dist[h][k] = append(dist[h][k], *v)
						}
					}
					if fit, own := d[2], d[3]; fit != nil && own != nil {
						owned[h]++
						switch {
						case *own < *fit:
							short[h]++
						case *fit < *own:
							prefers[h]++
						}
					}
				}
				for k, began := range [2]*float64{r.HeardFar, r.SeedFar} {
					if began != nil && r.FitFar != nil {
						if both[k]++; *r.FitFar < *began {
							nearer[k]++
						}
					}
				}
			}
			if n == 0 {
				continue
			}
			lines := "mixed"
			if alone {
				lines = "one voice"
			}
			fmt.Fprintf(w, "%-9s %-6s %5d %9s %5.2f %7.2f", lines, cmp.Or(wave, "none"), n, of(right, waved), notes/float64(n), windows/float64(n))
			for h := range dist {
				fmt.Fprintf(w, " | %9s %9s", of(short[h], owned[h]), of(prefers[h], owned[h]))
				for k := range dist[h] {
					fmt.Fprintf(w, " %6s", median(dist[h][k]))
				}
			}
			fmt.Fprintf(w, " | %9s %9s\n", of(nearer[0], both[0]), of(nearer[1], both[1]))
		}
	}
}
