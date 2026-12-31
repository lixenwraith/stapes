package stapes

import (
	"cmp"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/lixenwraith/audio"
)

// The sampler plays a corpus loop's tonal parts on NSynth's recorded notes: 4 s
// of 16 kHz mono each, held for 3 s and released over the last.
const (
	nsynthRate    = 16000
	nsynthHold    = 3.0   // seconds a recorded note is held before its release
	sampledReach  = 3     // semitones a recorded pitch is shifted at most
	sampledFade   = 0.060 // seconds a cut note crossfades into its sample's release, near a damper's fall
	sampledFloor  = -50   // dBFS a note's loudest held window must pass, or its noise would play as the note
	sampledTop    = 7500  // Hz, the shift's low-pass, under the recordings' 8 kHz
	sampledHalf   = 29    // the low-pass's half width in source samples: 60 dB by 8 kHz
	sampledPhases = 512   // the low-pass's table steps a source sample
	sampledWindow = 0.050 // seconds a note's level is measured over, its loudest held window
	sampledSpeak  = 6     // dB under its loudest window a note has spoken by
)

// sampledPlayers is the recorded instrument of NSynth's training split a line plays
// on in notes ... sampled, the first of its choices a set holds, by the line's name:
// who plays it (a score's note, its program's family), or melody and under where
// nothing says. NSynth hears no reverb and no distortion in them and every note of
// each sounds; the piano and the guitar fade as recorded ones do.
var sampledPlayers = map[string][]string{
	"melody": {"keyboard_acoustic_007"}, "under": {"guitar_acoustic_018"},
	"piano": {"keyboard_acoustic_007"}, "guitar": {"guitar_acoustic_018"}, "bass": {"bass_electronic_030"}, "voice": {"vocal_synthetic_015"},
	"strings": {"string_acoustic_067"}, "winds": {"reed_acoustic_000"}, "synth": {"bass_synthetic_022", "keyboard_synthetic_003"},
}

// player is the instrument of a set that plays a line, nil where it holds none of the
// line's choices
func (set *sampleSet) player(line string) *sampleInstr {
	for _, name := range sampledPlayers[line] {
		if in := set.instrument(name); in != nil {
			return in
		}
	}
	return nil
}

// instrument is one of a set's by its name, nil for none
func (set *sampleSet) instrument(name string) *sampleInstr {
	for _, of := range [][]*sampleInstr{set.other, set.bass} {
		if i := slices.IndexFunc(of, func(in *sampleInstr) bool { return in.name == name }); i >= 0 {
			return of[i]
		}
	}
	return nil
}

// sampledLine is a line's notes under its name, and what plays them once it is found
type sampledLine struct {
	name  string
	notes []audio.RipEvent
	on    string
}

// sampledLines are lines in the order they first sound
type sampledLines []sampledLine

// add gives line name a note; one sampledPlayers does not hold plays the melody
func (ls *sampledLines) add(name string, e audio.RipEvent) {
	if sampledPlayers[name] == nil {
		name = "melody"
	}
	i := slices.IndexFunc(*ls, func(l sampledLine) bool { return l.name == name })
	if i < 0 {
		i, *ls = len(*ls), append(*ls, sampledLine{name: name})
	}
	(*ls)[i].notes = append((*ls)[i].notes, e)
}

// said names each line's instrument, then what the hits play on
func (ls sampledLines) said() string {
	var out []string
	for _, l := range ls {
		out = append(out, fmt.Sprintf("the %s on %s", l.name, l.on))
	}
	return strings.Join(append(out, "the hits on the kit"), ", ")
}

// sampledRip is a rip's transcript on recorded notes: each line on its player's
// instrument (sampledPlayers), each note at its own time, pitch, length and
// velocity at the rip's tuning (playLines); each hit its drum's sound in the
// registry at its velocity, as long as the rip says it sounds; no room. It runs to the later of seconds and a second
// past its last note's end and its last hit. It says what each line plays on.
func (set *sampleSet) sampledRip(r *audio.Rip, seconds float64) ([]float64, string, error) {
	return set.sampledSpan(r, 0, math.Inf(1), seconds)
}

// sampledSpan is sampledRip of the notes and hits that start from second from
// up to to, laid from its start, each note cut at to: what hear plays of the
// transcript from a time. Its seconds and a second past its last note's end and
// its last hit count from from.
func (set *sampleSet) sampledSpan(r *audio.Rip, from, to, seconds float64) ([]float64, string, error) {
	const sr = audio.AudioSampleRate
	span := func(sec float64) int { return max(int(math.Round(sec*sr)), 0) }
	at := func(sec float64) int { return span(sec - from) }
	in := func(sec float64) bool { return sec < to && (from <= 0 || sec >= from) }
	hits, end := slices.DeleteFunc(r.Hits(), func(h audio.RipHit) bool { return !in(h.Start) }), seconds
	notes := slices.DeleteFunc(slices.Clone(r.Notes), func(n audio.RipNote) bool { return !in(n.Start) })
	for i := range notes {
		notes[i].End = min(notes[i].End, to)
		end = max(end, notes[i].End+1-from)
	}
	for _, h := range hits {
		end = max(end, h.Start+1-from)
	}
	out := make([]float64, span(end))
	var lines sampledLines
	for _, n := range notes {
		lines.add(playerOf(r, n), audio.RipEvent{At: at(n.Start), For: max(at(n.End)-at(n.Start), 1), MIDI: n.MIDI, Vel: n.Vel})
	}
	if err := set.playLines(out, lines, r.Tuning); err != nil {
		return nil, "", err
	}
	takes := map[audio.InstrumentType]int{}
	for _, h := range hits {
		sd := audio.SoundDefByName(audio.InstrumentName(h.Drum))
		if sd == nil {
			return nil, "", fmt.Errorf("no sound %q to play its hits on", audio.InstrumentName(h.Drum))
		}
		take, err := audio.RenderHit(sd, audio.SoundShape{}, h.Vel, h.Length, takes[h.Drum])
		if err != nil {
			return nil, "", err
		}
		takes[h.Drum]++
		for j, k := 0, at(h.Start); j < len(take) && k+j < len(out); j++ {
			out[k+j] += take[j]
		}
	}
	underFullScale(out)
	return out, lines.said(), nil
}

// playerOf is who plays a note of a rip, by a line's name: whom a score's program says,
// or else the line it is on
func playerOf(r *audio.Rip, n audio.RipNote) string {
	switch f := programFamily(n.Program); {
	case f >= 0 && sampledPlayers[audio.RipFamilies[f]] != nil:
		return audio.RipFamilies[f]
	case n.Bass:
		return "bass"
	case n.Line < len(r.Lines):
		return r.Lines[n.Line].Name
	}
	return "melody"
}

// playLines lays each line's notes into out on its player's instrument, shifted
// and cut as play does, at the level a corpus lays a recorded part at, cents from
// A440 and with no bend; a set without one it needs is an error, so no line goes
// silently missing
func (set *sampleSet) playLines(out []float64, lines sampledLines, cents float64) error {
	for i := range lines {
		l := &lines[i]
		in := set.player(l.name)
		if in == nil {
			return fmt.Errorf("sampled %s: no %s, which plays the %s line", set.dir, strings.Join(sampledPlayers[l.name], " and no "), l.name)
		}
		l.on = in.name
		_, x, err := set.play(in, l.notes, len(out), cents, map[sampleKey][]float64{}, true)
		if err != nil {
			return err
		}
		for j, v := range x {
			out[j] += sampledLevel * v
		}
	}
	return nil
}

// underFullScale brings x under full scale where WriteWAV would clip it
func underFullScale(x []float64) {
	var peak float64
	for _, v := range x {
		peak = max(peak, math.Abs(v))
	}
	for j := range x {
		x[j] /= max(peak, 1)
	}
}

// sampleNote is one recorded note on disk, its velocity layer
type sampleNote struct {
	file string
	vel  int
}

// sampleInstr is one recorded instrument, its notes by pitch, the layers in
// order; synthetic where NSynth's source says a synthesizer made it
type sampleInstr struct {
	name      string
	family    int // its index in audio.RipFamilies, by nsynthFamilies
	synthetic bool
	pitches   []int
	notes     map[int][]sampleNote
}

// nsynthFamilies is the family each of NSynth's instrument families plays as: a
// mallet and an organ are of none of the others
var nsynthFamilies = map[string]string{
	"bass": "bass", "brass": "winds", "flute": "winds", "guitar": "guitar", "keyboard": "piano", "mallet": "unknown",
	"organ": "unknown", "reed": "winds", "string": "strings", "synth_lead": "synth", "vocal": "voice",
}

// sampleSet indexes a directory of NSynth notes, named
// family_source_NNN-pitch-velocity.wav, by instrument, the bass family's apart;
// share is the chance a loop's tonal part plays on them. What it has read of a
// note is kept for the corpus, a label's draws reading each file once.
type sampleSet struct {
	dir         string
	bass, other []*sampleInstr
	share       float64
	mu          sync.Mutex
	read        map[string]heard
}

// heard is what a set has read of a recorded note: its samples, its loudest
// held window's RMS, 0 for one that does not sound or does not decode as
// NSynth's, and the samples it takes to speak
type heard struct {
	n, speak int
	level    float64
}

func loadSampleSet(dir string) (*sampleSet, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	set := &sampleSet{dir: dir, share: 0.5, read: map[string]heard{}}
	byName := map[string]*sampleInstr{}
	for _, e := range entries {
		base, ok := strings.CutSuffix(e.Name(), ".wav")
		if !ok || e.IsDir() {
			continue
		}
		// from the right: a family's name can hold an underscore (synth_lead)
		rest, v, ok1 := cutLast(base, "-")
		name, p, ok2 := cutLast(rest, "-")
		family, _, ok3 := cutLast(name, "_")
		family, source, ok4 := cutLast(family, "_")
		pitch, err1 := strconv.Atoi(p)
		vel, err2 := strconv.Atoi(v)
		if !ok1 || !ok2 || !ok3 || !ok4 || err1 != nil || err2 != nil {
			continue
		}
		in := byName[name]
		if in == nil {
			in = &sampleInstr{name: name, family: familyIndex(nsynthFamilies[family]), synthetic: source == "synthetic", notes: map[int][]sampleNote{}}
			byName[name] = in
			if family == "bass" {
				set.bass = append(set.bass, in)
			} else {
				set.other = append(set.other, in)
			}
		}
		if in.notes[pitch] == nil {
			in.pitches = append(in.pitches, pitch)
		}
		in.notes[pitch] = append(in.notes[pitch], sampleNote{filepath.Join(dir, e.Name()), vel})
	}
	if len(byName) == 0 {
		return nil, fmt.Errorf("sampled %s: no family_source_NNN-pitch-velocity.wav notes", dir)
	}
	for _, in := range byName {
		slices.Sort(in.pitches)
		for _, layers := range in.notes {
			slices.SortFunc(layers, func(a, b sampleNote) int { return cmp.Compare(a.vel, b.vel) })
		}
	}
	return set, nil
}

func cutLast(s, sep string) (before, after string, ok bool) {
	i := strings.LastIndex(s, sep)
	if i <= 0 || i == len(s)-len(sep) {
		return s, "", false
	}
	return s[:i], s[i+len(sep):], true
}

// nearest is the recorded pitch closest to midi, the higher of two so a note is
// shifted down, which keeps it under the band's top
func (in *sampleInstr) nearest(midi int) int {
	i, _ := slices.BinarySearch(in.pitches, midi)
	if i == len(in.pitches) || i > 0 && midi-in.pitches[i-1] < in.pitches[i]-midi {
		i--
	}
	return in.pitches[i]
}

// layer is the recorded note at pitch whose velocity is nearest vel's
func (in *sampleInstr) layer(pitch int, vel float64) sampleNote {
	layers := in.notes[pitch]
	return slices.MinFunc(layers, func(a, b sampleNote) int {
		return cmp.Compare(math.Abs(float64(a.vel)-vel*127), math.Abs(float64(b.vel)-vel*127))
	})
}

// fits says whether a recorded instrument plays every note: each in reach of
// a recorded pitch, a guitar's inside its family's range, its layer one that
// sounds and that speaks before the note is let go, shifted as play shifts it,
// the loop's tuning (under 3%) aside
func (set *sampleSet) fits(in *sampleInstr, notes []audio.RipEvent) (bool, error) {
	guitar := in.family == familyIndex("guitar")
	for _, e := range notes {
		if guitar && !inGuitar(e.MIDI) {
			return false, nil
		}
		if d := in.nearest(e.MIDI) - e.MIDI; d < -sampledReach || d > sampledReach {
			return false, nil
		}
		speak, ok, err := set.speaking(in, e.MIDI, e.Vel)
		if err != nil || !ok || e.For < speak {
			return false, err
		}
	}
	return true, nil
}

// speaking is the engine's samples a recorded note at midi and vel takes to
// speak, shifted as play shifts it; not ok where its layer does not sound
func (set *sampleSet) speaking(in *sampleInstr, midi int, vel float64) (int, bool, error) {
	pitch := in.nearest(midi)
	h, err := set.heard(in.layer(pitch, vel).file)
	if err != nil || h.level == 0 {
		return 0, false, err
	}
	return shiftedLen(h.speak, math.Exp2(float64(midi-pitch)/12)), true, nil
}

// heard reads a recorded note once for the set: its length, what listen hears
// of its held part, its level 0 under the floor or for a file that is not
// NSynth's
func (set *sampleSet) heard(file string) (heard, error) {
	set.mu.Lock()
	defer set.mu.Unlock()
	if h, ok := set.read[file]; ok {
		return h, nil
	}
	x, err := readNote(file)
	if err != nil {
		return heard{}, err
	}
	h := listen(x[:min(len(x), int(nsynthHold*nsynthRate))], nsynthRate)
	h.n = len(x)
	if h.level <= math.Pow(10, sampledFloor/20.0) {
		h.level = 0
	}
	set.read[file] = h
	return h, nil
}

// listen is a note's level at rate, and the samples it takes to speak: to the
// middle of its first window within sampledSpeak of the loudest
func listen(x []float64, rate int) heard {
	rms := windows(len(x), rate, sampledWindow, meanSquare(x))
	h := heard{level: slices.Max(rms)}
	first := slices.IndexFunc(rms, func(r float64) bool { return r >= h.level*math.Pow(10, -sampledSpeak/20.0) })
	h.speak = (first + 1) * (int(sampledWindow*float64(rate)) / 2)
	return h
}

// windows is a sound's level window by window: the RMS of each window of sec at
// rate over its n samples, the hop half a window, from power, a window's mean
// square by its first sample and length; a sound shorter than a window is one.
// A note's level is its loudest held window's, a sampled one's and a measured one's
func windows(n, rate int, sec float64, power func(at, w int) float64) []float64 {
	w := min(int(sec*float64(rate)), n)
	var rms []float64
	for at := 0; at+w <= n; at += max(w/2, 1) {
		rms = append(rms, math.Sqrt(power(at, w)))
	}
	return rms
}

// meanSquare is the power windows reads x's samples by
func meanSquare(x []float64) func(at, w int) float64 {
	return func(at, w int) float64 {
		var e float64
		for _, v := range x[at : at+w] {
			e += v * v
		}
		return e / float64(max(w, 1))
	}
}

// readNote is a recorded note's samples, none for one that does not decode
// as NSynth's
func readNote(file string) ([]float64, error) {
	f, err := os.Open(file)
	if err != nil {
		return nil, err
	}
	x, rate, err := audio.ReadWAV(f)
	f.Close()
	if err != nil || rate != nsynthRate {
		return nil, nil
	}
	return x, nil
}

// sampleKey is a recorded note shifted by semitones, as one loop plays it
type sampleKey struct {
	file  string
	shift int
}

// laidNote is a note as an instrument's recordings play it: the recording's own name
// with its shift, at ratio times its rate, its level, and the samples it holds before
// it is let go, those of a longer note's end
type laidNote struct {
	key   sampleKey
	ratio float64
	level float64
	hold  int
}

// lay finds the recorded note that plays e: at the layer nearest its velocity, shifted
// from the nearest recorded pitch, cents off
func (set *sampleSet) lay(in *sampleInstr, e audio.RipEvent, cents float64) (laidNote, error) {
	pitch := in.nearest(e.MIDI)
	l := laidNote{key: sampleKey{in.layer(pitch, e.Vel).file, e.MIDI - pitch}}
	l.ratio = math.Exp2(float64(l.key.shift)/12 + cents/1200)
	h, err := set.heard(l.key.file)
	if err != nil {
		return l, err
	}
	if h.level == 0 {
		return l, fmt.Errorf("%s: a note that does not sound", l.key.file)
	}
	l.level = h.level
	l.hold = min(int(nsynthHold/l.ratio*audio.AudioSampleRate), shiftedLen(h.n, l.ratio))
	return l, nil
}

// sound is a recorded note's samples, shifted, at a level of one
func (l laidNote) sound() ([]float64, error) {
	raw, err := readNote(l.key.file)
	if err != nil {
		return nil, err
	}
	x := shiftNote(raw, l.ratio)
	for i := range x {
		x[i] /= l.level
	}
	return x, nil
}

// pieces is a note cut short as it sounds, x its recording: x up to cut, the samples
// that cross from there into its release, and x from rest on, laid after them; one held
// to its recording's own end is x whole, cut its length
func (l laidNote) pieces(x []float64, long int) (cut int, cross []float64, rest int) {
	fade := int(sampledFade * audio.AudioSampleRate)
	if long+fade >= l.hold {
		return len(x), nil, len(x)
	}
	cross = make([]float64, max(min(fade, len(x)-l.hold), 0))
	for i := range cross {
		g := float64(i) / float64(fade)
		cross[i] = x[long+i]*(1-g) + x[l.hold+i]*g
	}
	return long, cross, l.hold + len(cross)
}

// play renders a part's notes on an instrument's recordings, each at the layer
// nearest its velocity, shifted from the nearest recorded pitch, its own level
// taken out and its velocity put in: a note held past its sample's hold ends
// there, a shorter one is cut at its note-off into the release. It returns each
// note's end sample.
func (set *sampleSet) play(in *sampleInstr, notes []audio.RipEvent, n int, cents float64, cache map[sampleKey][]float64, render bool) ([]int, []float64, error) {
	var out []float64
	if render {
		out = make([]float64, n)
	}
	ends := make([]int, len(notes))
	for k, e := range notes {
		l, err := set.lay(in, e, cents)
		if err != nil {
			return nil, nil, err
		}
		ends[k] = e.At + min(e.For, l.hold)
		if !render {
			continue
		}
		x, ok := cache[l.key]
		if !ok {
			if x, err = l.sound(); err != nil {
				return nil, nil, err
			}
			cache[l.key] = x
		}
		put := func(at int, x []float64) {
			for i, v := range x {
				if i += at; i < n {
					out[i] += v * e.Vel
				}
			}
		}
		cut, cross, rest := l.pieces(x, e.For)
		put(e.At, x[:cut])
		put(e.At+cut, cross)
		put(e.At+cut+len(cross), x[rest:])
	}
	return ends, out, nil
}

// shiftedLen is how many samples shiftNote makes of n read at ratio times their rate
func shiftedLen(n int, ratio float64) int {
	return int(float64(n) / (ratio * nsynthRate / audio.AudioSampleRate))
}

// shiftNote reads x at ratio times its rate into the engine's rate through a
// Kaiser-windowed sinc, its cutoff under sampledTop in the output and under
// the source's Nyquist, where audio.Resample's linear upsampling would image
func shiftNote(x []float64, ratio float64) []float64 {
	step := ratio * nsynthRate / audio.AudioSampleRate                   // source samples an output sample
	table := sincTable(float64(sampledTop) / nsynthRate / max(ratio, 1)) // cycles a source sample
	y := make([]float64, shiftedLen(len(x), ratio))
	for i := range y {
		y[i] = table.at(x, float64(i)*step)
	}
	return y
}

// sinc is a low-pass between samples, sampledPhases steps a sample
type sinc []float64

// sincTable is a Kaiser-windowed sinc that passes up to fc cycles a sample
func sincTable(fc float64) sinc {
	const beta = 5.65 // a Kaiser window of 60 dB
	table := make(sinc, 2*sampledHalf*sampledPhases+2)
	i0 := func(v float64) float64 { // the modified Bessel function of order zero
		sum, term := 1.0, 1.0
		for k := 1; k < 32; k++ {
			term *= v * v / (4 * float64(k*k))
			sum += term
		}
		return sum
	}
	for j := range table {
		u := float64(j)/sampledPhases - sampledHalf
		w := 0.0
		if r := u / sampledHalf; r*r <= 1 {
			w = i0(beta*math.Sqrt(1-r*r)) / i0(beta)
		}
		s := 2 * fc
		if u != 0 {
			s = math.Sin(2*math.Pi*fc*u) / (math.Pi * u)
		}
		table[j] = s * w
	}
	return table
}

// at is x at sample t, between two where it is not whole
func (table sinc) at(x []float64, t float64) float64 {
	c := int(t)
	var acc float64
	for j := max(c-sampledHalf+1, 0); j <= min(c+sampledHalf, len(x)-1); j++ {
		pos := (float64(j) - t + sampledHalf) * sampledPhases
		k := int(pos)
		acc += x[j] * (table[k] + (pos-float64(k))*(table[k+1]-table[k]))
	}
	return acc
}
