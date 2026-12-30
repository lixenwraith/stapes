package stapes

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"maps"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/toml"
)

// errVoiceFile is the answer to a file verb on voices, which live in the sound document
var errVoiceFile = fmt.Errorf("voices are part of the sound document: name sound")

func cmdLoad(s *Session, a []string) error  { return s.loadDoc(a, true) }
func cmdMerge(s *Session, a []string) error { return s.loadDoc(a, false) }

// loadDoc reads load and merge's words, [sound|pattern] <file> [name]: a document
// of the kind, or of what its tables or extension say it is, and a name only for
// a MIDI file's patterns and song
func (s *Session) loadDoc(a []string, replace bool) error {
	k, kerr := kindArg(a[0])
	if kerr == nil {
		a = a[1:]
	}
	switch {
	case len(a) == 0:
		return errors.New("name a file")
	case isMIDI(a[0]) && kerr == nil && k != kindPattern:
		return fmt.Errorf("%s: a score loads as patterns and a song", a[0])
	case isMIDI(a[0]) && len(a) > 2:
		return fmt.Errorf("%s: one name, for its patterns and its song", a[0])
	case isMIDI(a[0]):
		return s.loadMIDI(a[0], a[1:], replace)
	case len(a) > 1 && kerr != nil:
		return kerr
	case len(a) > 1:
		return fmt.Errorf("%s: a name is for a MIDI file's patterns and song", a[1])
	case kerr != nil:
		return s.loadAny(a[0], replace)
	case k == kindSound:
		return s.loadSoundFile(s.path(a[0]), replace)
	case k == kindPattern:
		return s.loadPatternFile(s.path(a[0]), replace)
	}
	return errVoiceFile
}

// loadMIDI reads a MIDI file as patterns, a bar of a part each as compress makes
// them, and the song under name, the file's own made one when none is given, that
// plays them: in place of the pattern document, or into it, an earlier load's
// patterns of the name gone. The transport takes the song's tempo and key.
func (s *Session) loadMIDI(file string, named []string, replace bool) error {
	name := wordOf(file)
	if len(named) > 0 {
		name = named[0]
	}
	if err := badName(name); err != nil {
		return err
	}
	data, err := os.ReadFile(s.path(file))
	if err != nil {
		return err
	}
	m, err := audio.ReadMIDI(bytes.NewReader(data))
	if err != nil {
		return fmt.Errorf("%s: %w", file, err)
	}
	pats, song, said := m.Song(name)
	if len(pats) == 0 {
		return fmt.Errorf("%s: no notes to load", file)
	}
	byName := map[string]*audio.PatternDef{}
	for _, p := range pats {
		byName[p.Name] = p
		if s.sounds.has(p.Name) || s.voices.has(p.Name) || !replace && s.songs.has(p.Name) {
			return fmt.Errorf("%q: another entry has the name; load <file.mid> <name> names them otherwise", p.Name)
		}
	}
	if s.sounds.has(name) || s.voices.has(name) || !replace && s.pats.has(name) {
		return fmt.Errorf("%q: another entry has the name; load <file.mid> <name> names the song otherwise", name)
	}
	if replace {
		s.pats.replaceAll(pats, "", true) // no TOML behind it: save asks where
		s.songs.replaceAll([]*audio.SongDef{song}, "", true)
	} else {
		fresh := map[string]bool{}
		for _, p := range pats {
			fresh[p.Name] = true
		}
		for _, n := range slices.Clone(s.pats.order) {
			if dictionaryName(name, n) && !fresh[n] {
				s.pats.del(n)
			}
		}
		s.pats.mergeAll(pats, true)
		s.songs.put(song, true)
	}
	if err := s.setMeter(song.Signature()); err != nil {
		return err
	}
	s.bpm, s.root, s.scale, s.tuning, s.kit = song.BPM, song.Root, song.ScaleID(), 0, nil
	s.eng.SetMusicBPM(s.bpm)
	s.eng.SetHarmony(s.root, s.scale, s.prog)
	s.eng.SetTuning(0)
	s.eng.SetKit(nil)
	notes, hits := 0, 0
	for _, bar := range song.Bars {
		for _, n := range bar {
			if p := byName[n]; p != nil {
				for _, tr := range p.Track {
					if i, _ := audio.InstrumentByName(tr.Instr); i.IsDrum() {
						hits += len(tr.Event)
					} else {
						notes += len(tr.Event)
					}
				}
			}
		}
	}
	fmt.Fprintf(s.out, "read %s: %d note(s) and %d hit(s) in %d pattern(s); song %s plays them in %d bar(s) of %s at %d bpm, %s; tempo, meter and key set\n",
		file, notes, hits, len(pats), name, len(song.Bars), song.Signature(), song.BPM, s.keyName())
	for _, l := range said {
		fmt.Fprintln(s.out, "  "+l)
	}
	return nil
}

// wordOf is a file's name as a name the command grammar addresses: lowercase
// letters, digits and underscores, rip when nothing of it is left
func wordOf(path string) string {
	base := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
	name := strings.Map(func(r rune) rune {
		switch {
		case r >= 'a' && r <= 'z', r >= '0' && r <= '9', r == '_':
			return r
		case r >= 'A' && r <= 'Z':
			return r + 'a' - 'A'
		}
		return '_'
	}, base)
	return cmp.Or(strings.Trim(name, "_"), "rip")
}

func cmdBuiltin(s *Session, a []string) error {
	switch k, err := kindArg(a[0]); {
	case err != nil:
		return err
	case k == kindSound:
		return s.seedBuiltinSounds()
	case k == kindVoice:
		return s.seedBuiltinVoices()
	}
	return s.seedBuiltinPatterns()
}

func cmdSave(s *Session, a []string) error {
	k, err := kindArg(a[0])
	if err != nil {
		return err
	}
	file := ""
	if len(a) > 1 {
		file = s.path(a[1])
	}
	if isMIDI(file) {
		return fmt.Errorf("%s: a document saves as TOML; write <pattern|song> <file.mid> writes one as MIDI", a[1])
	}
	switch k {
	case kindSound:
		return s.saveSounds(file)
	case kindPattern:
		return s.savePatterns(file)
	}
	return errVoiceFile
}

func cmdExport(s *Session, a []string) error {
	if isMIDI(a[1]) {
		return fmt.Errorf("%s: export renders a sound to a WAV; write <pattern|song> <file.mid> writes notes", a[1])
	}
	d, ok := s.resolveSoundDef(a[0])
	if !ok {
		return fmt.Errorf("%q: no such sound in document or registry", a[0])
	}
	var buf []float64
	if len(a) > 2 {
		// RenderVariants assumes a validated spec (renderSound is total);
		// the document copy may not be, so gate it here. RenderPreview
		// validates internally.
		if err := audio.ValidateSound(d); err != nil {
			return err
		}
		vi, err := strconv.Atoi(a[2])
		if err != nil {
			return fmt.Errorf("variant %q: not an index", a[2])
		}
		sets := audio.RenderVariants(d, audio.SoundShape{})
		if vi < 0 || vi >= len(sets) {
			return fmt.Errorf("variant %d out of range, have %d", vi, len(sets))
		}
		buf = sets[vi]
	} else {
		var err error
		if buf, err = audio.RenderPreview(d, audio.SoundShape{}); err != nil {
			return err
		}
	}
	f, err := os.Create(s.path(a[1]))
	if err != nil {
		return err
	}
	werr := audio.WriteWAV(f, buf)
	cerr := f.Close() // matters for a file just written; defer would swallow it
	if werr != nil {
		return werr
	}
	if cerr != nil {
		return cerr
	}
	fmt.Fprintf(s.out, "wrote %s: %d samples (%.2fs)\n",
		a[1], len(buf), float64(len(buf))/audio.AudioSampleRate)
	return nil
}

// cmdRip reads a recording into the pattern document as a beat, a melody and a
// bass pattern a window of bars, dirty, and sets the transport's tempo and key to
// what it heard, each line on the voice the front end heard, which fit fits. A
// MIDI file is a rip already, its lines on the shipped voices its programs play
// on. The rip is kept under its name for fit, compress and song.
func cmdRip(s *Session, a []string) error {
	file, name := a[0], a[1]
	if !isMIDI(file) { // no model hears: said before the file is read
		if err := s.ripRefusal(); err != nil {
			return err
		}
	}
	if err := badName(name); err != nil {
		return err
	}
	if len(name) > maxRipName {
		return fmt.Errorf("%q: at most %d characters, so the names of its voices fit", name, maxRipName)
	}
	o, err := readRipWords(file, a[2:])
	if err != nil {
		return err
	}
	lead := s.lead
	if o.lead != nil {
		s.lead = *o.lead
	}
	if !o.again { // a taken name is refused before the minutes a rip can take
		if err := s.ripNameFree(name); err != nil {
			return err
		}
	}
	earlier := o.again && (s.rips[name] != nil || len(s.ripWrote(name)) > 0)
	was := s.rips[name] // its passes go to the rip in its place
	var rp *ripped
	if isMIDI(file) {
		fmt.Fprintf(s.out, "rip %s: reading the score\n", file)
		rp, err = s.readScore(file)
	} else {
		rp, err = s.hear(file, o)
	}
	if err == nil {
		if !isMIDI(file) {
			lead := s.lead
			o.lead = &lead
		}
		rp.opts = o
		err = s.takeRip(file, name, rp, o.patternBars(), o.nodrums)
	}
	if errors.Is(err, errStopped) { // a stopped rip leaves the session as it found it
		s.lead = lead
		err = stoppedAs("rip", err, "nothing of it kept, and its hearing runs out unseen")
	}
	if err != nil && earlier {
		return fmt.Errorf("%w; %s's earlier rip stands", err, name)
	}
	if err == nil && o.again && was != nil && len(was.passes) > 0 {
		s.passAgain(name, was.passes)
	}
	return err
}

// ripOpts are a rip's words after its name, as rip reads them and the TUI's rip
// form and corrections write them
type ripOpts struct {
	bars    int // 0 for as many as a pattern holds
	nodrums bool
	bpm     int             // 0 for the tempo heard
	meter   *audio.Meter    // nil for the meter heard
	lead    *audio.LeadRule // nil for the session's
	frames  string          // the folder its frames are kept in, "" for none
	again   bool
}

// readRipWords reads a rip's words from its last back, then its bars; a word left
// over is refused, where a rip of minutes would else run without it
func readRipWords(file string, a []string) (ripOpts, error) {
	var o ripOpts
	for {
		n := len(a)
		switch {
		case n > 0 && a[n-1] == "again":
			o.again, a = true, a[:n-1]
			continue
		case n > 0 && a[n-1] == "nodrums":
			o.nodrums, a = true, a[:n-1]
			continue
		case n > 1 && (a[n-2] == "lead" || a[n-2] == "bpm" || a[n-2] == "meter" || a[n-2] == "frames") && isMIDI(file):
			return o, fmt.Errorf("%s: a MIDI file's lines, tempo and meter are its own; %s is for a recording", file, a[n-2])
		case n > 1 && a[n-2] == "meter":
			m, err := audio.ParseMeter(a[n-1])
			if err != nil {
				return o, err
			}
			o.meter, a = &m, a[:n-2]
			continue
		case n > 1 && a[n-2] == "lead":
			rule, err := ripLead(a[n-1])
			if err != nil {
				return o, err
			}
			o.lead, a = &rule, a[:n-2]
			continue
		case n > 1 && a[n-2] == "bpm":
			v, err := ripBPM(a[n-1])
			if err != nil {
				return o, err
			}
			o.bpm, a = v, a[:n-2]
			continue
		case n > 1 && a[n-2] == "frames":
			o.frames, a = a[n-1], a[:n-2]
			continue
		}
		break
	}
	if len(a) > 1 {
		return o, fmt.Errorf("rip: %q is none of its words: bars first, then nodrums, bpm <n>, meter <n/d>, lead <rule>, frames <dir>, again", a[len(a)-1])
	}
	if len(a) > 0 {
		n, err := ripBars(a[0], o.meter)
		if err != nil {
			return o, err
		}
		o.bars = n
	}
	return o, nil
}

// ripBPM, ripLead and ripBars read a rip's words as rip does, a correction's
// asked for refused by the same words
func ripBPM(w string) (int, error) {
	v, err := strconv.Atoi(w)
	if err != nil || v < audio.MinBPM || v > audio.MaxBPM {
		return 0, fmt.Errorf("bpm %q: want %d to %d", w, audio.MinBPM, audio.MaxBPM)
	}
	return v, nil
}

func ripLead(w string) (audio.LeadRule, error) {
	rule, ok := audio.ParseLeadRule(w)
	if !ok {
		return 0, fmt.Errorf("lead %q: want sung, busy, high, low, loud, soft, long or short", w)
	}
	return rule, nil
}

func ripBars(w string, m *audio.Meter) (int, error) {
	most := ripMostBars(m)
	n, err := strconv.Atoi(w)
	if err != nil || n < 1 || n > most {
		return 0, fmt.Errorf("bars %q: want 1 to %d", w, most)
	}
	return n, nil
}

// ripMostBars is as many bars of meter m as a pattern holds, 4/4's where nil
func ripMostBars(m *audio.Meter) int {
	if m != nil {
		return audio.MaxPatternLen / m.Steps()
	}
	return audio.MaxPatternLen / audio.StepsPerBar
}

// patternBars is the bars a pattern of the rip holds: those asked, else four, a
// longer bar's pattern cut to fewer
func (o ripOpts) patternBars() int {
	if o.bars > 0 {
		return o.bars
	}
	return min(audio.MaxPatternLen/audio.StepsPerBar, ripMostBars(o.meter))
}

// words writes o back as rip reads it, a word changed by the TUI's corrections
func (o ripOpts) words() []string {
	var w []string
	if o.bars > 0 {
		w = append(w, strconv.Itoa(o.bars))
	}
	if o.nodrums {
		w = append(w, "nodrums")
	}
	if o.bpm > 0 {
		w = append(w, "bpm", strconv.Itoa(o.bpm))
	}
	if o.meter != nil {
		w = append(w, "meter", o.meter.String())
	}
	if o.lead != nil {
		w = append(w, "lead", o.lead.String())
	}
	if o.frames != "" {
		w = append(w, "frames", quotePath(o.frames))
	}
	if o.again {
		w = append(w, "again")
	}
	return w
}

// ripWrote is what an earlier rip under name left in the documents: its
// patterns, <name>_<part>_<n>, and the voices it registered
func (s *Session) ripWrote(name string) []string {
	var out []string
	for _, n := range s.pats.order {
		for _, part := range audio.RipPartNames {
			if k, ok := strings.CutPrefix(n, name+"_"+part+"_"); ok && k != "" && strings.Trim(k, "0123456789") == "" {
				out = append(out, n)
			}
		}
	}
	for _, v := range ripVoices(name) {
		if s.voices.has(v) {
			out = append(out, v)
		}
	}
	return out
}

// ripNameFree refuses a name a rip of this session, or an earlier rip's
// patterns and voices, hold
func (s *Session) ripNameFree(name string) error {
	if _, ok := s.rips[name]; ok {
		return fmt.Errorf("%q: already exists, ripped this session (again rips in its place)", name)
	}
	if took := s.ripWrote(name); len(took) > 0 {
		return fmt.Errorf("%q: already exists (again rips in its place)", took[0])
	}
	return nil
}

// ripVoices are the voices a rip under name may register, a line's each: melody
// and under where the models say nothing of who plays, else the family's that
// plays it, and the bass
func ripVoices(name string) []string {
	out := []string{name + "_melody_voice", name + "_under_voice"}
	for _, f := range audio.RipFamilies[:len(audio.RipFamilies)-1] {
		out = append(out, name+"_"+f+"_voice")
	}
	return out
}

// lineCounts says each line's notes in bars by its name, those over the bass in
// the rip's order, then the bass
func lineCounts(r *audio.Rip, bars []audio.RipBar) string {
	n := make([]int, len(r.Lines)+1)
	for _, b := range bars {
		for l, steps := range b.Lines {
			n[l] += len(steps)
		}
		n[len(r.Lines)] += len(b.Bass)
	}
	var out []string
	for l, line := range r.Lines {
		out = append(out, fmt.Sprintf("%s %d", line.Name, n[l]))
	}
	return strings.Join(append(out, fmt.Sprintf("bass %d", n[len(r.Lines)])), ", ")
}

// takeRip puts a rip of file into the pattern document as patterns of up to
// bars bars under name, dirty, registers the voices the front end heard, kept
// for a fit to hold to where a recording is behind it, sets the transport to its
// tempo, meter and key, and keeps it under name for fit, compress and song
func (s *Session) takeRip(file, name string, rp *ripped, bars int, nodrums bool) error {
	r := rp.rip
	if nodrums {
		dropDrums(r)
	}
	if len(r.Patterns(name, bars)) == 0 && rp.opts.again {
		return fmt.Errorf("%s: nothing heard under these words", file)
	}
	// The names first, so a taken one changes nothing; again's earlier rip gives
	// up its own, and only once this one stands
	earlier := map[string]bool{}
	if rp.opts.again {
		for _, n := range s.ripWrote(name) {
			earlier[n] = true
		}
	}
	for _, d := range r.Patterns(name, bars) {
		if s.has(d.Name) && !earlier[d.Name] {
			return fmt.Errorf("%q: already exists", d.Name)
		}
	}
	for _, vn := range ripVoices(name) {
		if s.has(vn) && !earlier[vn] {
			return fmt.Errorf("%q: already exists", vn)
		}
	}
	// the new voices checked before the earlier rip gives anything up, so it
	// stands whole where they would be refused
	for _, v := range r.Voices(name) {
		if err := audio.ValidateVoice(v); err != nil {
			return err
		}
	}
	if len(earlier) > 0 {
		for _, n := range slices.Sorted(maps.Keys(earlier)) {
			if s.pats.has(n) {
				s.pats.del(n)
			} else {
				s.voices.del(n)
			}
		}
		fmt.Fprintf(s.out, "%s's earlier rip goes: %d pattern(s) and voice(s) in its place\n", name, len(earlier))
	}
	if rp.x != nil {
		lines := ripLines(r)
		rp.heard = make([]*audio.VoiceDef, len(lines))
		for reg, line := range lines {
			if *line.voice != nil {
				rp.heard[reg] = (*line.voice).Clone()
			}
		}
	}
	defs, voices := r.Patterns(name, bars), r.Voices(name)
	// The voices register at once, so the patterns naming them play; the patterns
	// stay dirty until a slot or an apply takes them
	for _, v := range voices {
		if _, err := s.eng.DefineVoice(v.Clone()); err != nil {
			return fmt.Errorf("voice %q: %w", v.Name, err)
		}
		s.voices.put(v, false)
	}
	rp.wrote = map[string]*audio.PatternDef{}
	for _, d := range defs {
		s.pats.put(d, true)
		rp.wrote[d.Name] = clonePatternDef(d)
	}
	if err := s.setMeter(r.Meter); err != nil {
		return err
	}
	s.noteRip(name)
	s.rips[name] = rp
	s.bpm = r.BPM
	s.eng.SetMusicBPM(r.BPM)
	s.eng.SetHarmony(r.Root, r.Scale, r.Progression)
	s.root, s.scale, s.prog = r.Root, r.Scale, r.Progression
	s.tuning = r.Tuning // the transport plays at the recording's pitch, as the song will
	s.eng.SetTuning(r.Tuning)
	var hits [audio.DrumCount]int
	for _, b := range r.Bars {
		for d := range b.Drums {
			hits[d] += len(b.Drums[d])
		}
	}
	from := fmt.Sprintf("from %.2fs", r.Downbeat)
	if r.Downbeat < 0 {
		from = fmt.Sprintf("the first a pickup bar from %.2fs before the recording", -r.Downbeat)
	}
	tuned := ""
	if r.Tuning <= -5 || r.Tuning >= 5 {
		tuned = fmt.Sprintf(" tuned %+.0f cents", r.Tuning)
	}
	pieces := "" // a kit's pieces, where a front end names them
	cymbals := 0
	for d := range cymbalKeys {
		cymbals += hits[d]
	}
	if hits[audio.InstrTom]+cymbals > 0 {
		pieces = fmt.Sprintf(" toms %d cymbals %d", hits[audio.InstrTom], cymbals)
	}
	if len(defs) == 0 { // shown as heard: empty, not a fault
		fmt.Fprintf(s.out, "ripped %s: nothing heard, no note and no drum hit in %d bar(s) at %d bpm %s, as a silent or quiet recording rips; no pattern written\n", file, len(r.Bars), r.BPM, r.Meter)
		return nil
	}
	fmt.Fprintf(s.out, "ripped %s: %d bpm %s%s, %s%s, %d bar(s) %s; kicks %d snares %d hats %d%s; notes by line: %s\n",
		file, r.BPM, r.Meter, feltWord(r.Meter, r.BPM), s.keyName(), tuned, len(r.Bars), from, hits[audio.InstrKick], hits[audio.InstrSnare], hits[audio.InstrHihat], pieces, lineCounts(r, r.Bars))
	names := make([]string, 0, len(defs))
	for _, d := range defs {
		names = append(names, d.Name)
	}
	fmt.Fprintf(s.out, "%d pattern(s) added: %s; tempo, meter and key set, slot them to hear the estimate\n", len(defs), strings.Join(names, " "))
	for _, v := range voices {
		fmt.Fprintf(s.out, "voice %s: %s, registered\n", v.Name, cmp.Or(v.Wave, "sine"))
	}
	if rp.x == nil {
		fmt.Fprintf(s.out, "compress %s matches its bars to a dictionary and makes the song %s\n", name, name)
		return nil
	}
	fmt.Fprintf(s.out, "compress %s matches its bars to a dictionary and makes the song %s; fit %s fits the voices to the recording\n", name, name, name)
	return nil
}

// hear rips a recording under a rip's words: at the tempo and in the meter they
// give, its frames read back from the folder they name, or heard and kept there
func (s *Session) hear(file string, o ripOpts) (*ripped, error) {
	if err := s.roomFor(file); err != nil {
		return nil, err
	}
	fmt.Fprintf(s.out, "rip %s: reading the recording\n", file)
	x, rate, channels, sum, err := s.readRecording(file)
	if err != nil {
		if strings.HasPrefix(err.Error(), "wav: ") {
			err = fmt.Errorf("%s: %w (a rip reads a WAV of PCM or float samples, or a MIDI file)", file, err)
		}
		return nil, err
	}
	long := ""
	if len(x) >= longRecording*rate {
		long = "; a recording this long takes minutes"
	}
	kept, back := "", ""
	if o.frames != "" {
		if kept, err = s.keptFile(s.path(o.frames), sum, float64(len(x))/float64(rate)); err != nil {
			return nil, err
		}
	}
	if kept != "" {
		back = ", or reading back its frames"
	}
	fmt.Fprintf(s.out, "rip %s: hearing %s at %d Hz%s%s\n", file, clock(float64(len(x))/float64(rate)), rate, back, long)
	var grid *audio.RipGrid
	if o.bpm > 0 { // the tempo the listener knows; the bar line is still decoded
		grid = &audio.RipGrid{BPM: o.bpm, Downbeat: -1}
	}
	rp, err := s.hearSamples(file, x, rate, channels, grid, o.meter, kept)
	if rp != nil {
		rp.sum = sum
	}
	return rp, err
}

// keptFile is the file dir keeps a recording's frames in through the loaded models,
// the folder made; "" for one of more seconds than a rip hears, which rip cuts
// before its rate is changed and a truth list after: heard, and its frames not kept
func (s *Session) keptFile(dir string, sum [sha256.Size]byte, sec float64) (string, error) {
	if sec > ripMostSeconds {
		return "", nil
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	return framesFile(dir, sum, s.earSum)
}

// hearSamples rips a recording's samples on the grid and in the meter given,
// nil for those heard: under the set of the kind it is read as where the root
// holds one, its hits gone where they are a kind no drum plays in; its frames
// read back from the file kept, or heard and kept there, "" for nowhere
func (s *Session) hearSamples(file string, x []float64, rate, channels int, grid *audio.RipGrid, meter *audio.Meter, kept string) (*ripped, error) {
	ripper := s.ripper()
	ripper.Grid, ripper.Meter = grid, meter
	var ear *heardOnce
	if (len(s.kinds) > 0 || kept != "") && ripper.FrontEnd != nil { // a model hears once what both rips read
		ear = &heardOnce{fe: ripper.FrontEnd, file: kept}
		if kept != "" {
			ear.by = s.keptBy(filepath.Dir(kept), ripper.FrontEnd)
		}
		ripper.FrontEnd = ear
	}
	r, err := apart(s, func() (*audio.Rip, error) { return ripper.Samples(x, rate) })
	if err != nil {
		return nil, err
	}
	if kept != "" {
		if err := ear.keep(); err != nil {
			return nil, err
		}
		how := "heard, its frames kept in"
		if ear.read {
			how = "not heard again, its frames read back from"
		}
		fmt.Fprintf(s.out, "%s is %s %s\n", file, how, filepath.Dir(kept))
	}
	// a recording of a kind the root holds a set for is ripped again under it,
	// with no drums where its hits are of a kind no drum plays in
	k, nodrums := "", false
	if len(s.kinds) > 0 && ear != nil {
		k, nodrums = readKind(r, ear.f)
		if p, ok := s.kinds[k]; ok && p != ripper.Params {
			ripper.Params = p
			if r, err = apart(s, func() (*audio.Rip, error) { return ripper.Samples(x, rate) }); err != nil {
				return nil, err
			}
			fmt.Fprintf(s.out, "%s is read as %s and ripped under %s\n", file, k, filepath.Base(kindFile("", k)))
		}
	}
	if nodrums {
		dropDrums(r)
		fmt.Fprintf(s.out, "%s: its hits are a %s's, not drums, and go\n", file, k)
	}
	return &ripped{rip: r, x: x, rate: rate, channels: channels, file: file, kind: k}, nil
}

// longRecording is the seconds over which a rip says it takes minutes
const longRecording = 600

// ripBytesPerSecond is the memory a rip holds as it hears a second of a
// recording, the file read whole and the analysis of what it hears: twice
// the heap's peak a rip of a minute measured, the room a collected heap grows to
const ripBytesPerSecond = 4 << 20

// freeMemory is what the system says a rip may take, systemFree but for a
// test's
var freeMemory = systemFree

// systemFree is the memory the system can give without swapping: MemAvailable on
// Linux and Android, the free, inactive and laundry pages on FreeBSD; false where
// the system does not say, and the rip then runs unchecked
func systemFree() (uint64, bool) {
	if runtime.GOOS == "freebsd" {
		out, _ := exec.Command("/sbin/sysctl", "-n", "hw.pagesize", "vm.stats.vm.v_free_count",
			"vm.stats.vm.v_inactive_count", "vm.stats.vm.v_laundry_count").Output()
		f := strings.Fields(string(out))
		var n [4]uint64
		for i := range min(len(f), len(n)) {
			n[i], _ = strconv.ParseUint(f[i], 10, 64)
		}
		return n[0] * (n[1] + n[2] + n[3]), n[0] > 0 && n[1] > 0
	}
	data, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0, false
	}
	for l := range strings.Lines(string(data)) {
		if rest, ok := strings.CutPrefix(l, "MemAvailable:"); ok {
			kb, err := strconv.ParseUint(strings.TrimSuffix(strings.TrimSpace(rest), " kB"), 10, 64)
			return kb << 10, err == nil
		}
	}
	return 0, false
}

// roomFor refuses in words a recording whose rip would hold more memory than the
// system says is free, before it reads the file, where the system says
func (s *Session) roomFor(file string) error {
	free, ok := freeMemory()
	if !ok {
		return nil
	}
	rate, sec, err := wavHead(s.path(file))
	info, serr := os.Stat(s.path(file))
	if err != nil || serr != nil {
		return nil // the reader says what it is
	}
	// the file's bytes and its samples as floats, then what the rip hears of it
	need := uint64(info.Size()) + uint64(sec*float64(8*rate)) + uint64(min(sec, ripMostSeconds)*ripBytesPerSecond)
	if need <= free {
		return nil
	}
	return fmt.Errorf("%s: a rip of its %s holds about %s as it hears, and the system has %s free: free memory, or rip a shorter piece of it",
		file, clock(sec), humanSize(int64(need)), humanSize(int64(free)))
}

// clock is seconds as a clock reads them past a minute, m:ss, and as seconds under
func clock(sec float64) string {
	if sec < 60 {
		return fmt.Sprintf("%.1fs", sec)
	}
	return fmt.Sprintf("%d:%02d", int(sec)/60, int(sec)%60)
}

// The block live feeds a stream when none is named, a device's period, and the
// longest it takes, in milliseconds
const (
	liveBlockMs    = 50
	liveBlockMaxMs = 60000
)

// cmdLive rips a recording as it would be heard playing: a stream is fed its
// blocks and each bar said as it freezes, with how far behind the sound; then
// the offline rip of it is registered under the name as rip registers one, and
// the stream measured against it
func cmdLive(s *Session, a []string) error {
	name := a[1]
	if err := badName(name); err != nil {
		return err
	}
	if isMIDI(a[0]) {
		return fmt.Errorf("%s: a score has no sound to hear as it plays; rip <file.mid> <name> reads it", a[0])
	}
	block, pace := liveBlockMs, false
	for rest := a[2:]; len(rest) > 0; {
		switch {
		case rest[0] == "pace":
			pace, rest = true, rest[1:]
		case rest[0] == "block" && len(rest) > 1:
			ms, err := strconv.Atoi(rest[1])
			if err != nil || ms < 1 || ms > liveBlockMaxMs {
				return fmt.Errorf("block %q: want 1 to %d ms", rest[1], liveBlockMaxMs)
			}
			block, rest = ms, rest[2:]
		default:
			return fmt.Errorf("usage: %s", commands["live"].usage)
		}
	}
	taken := ripVoices(name) // a taken name costs no stream: a rip's voices and first patterns
	for _, part := range audio.RipPartNames {
		taken = append(taken, fmt.Sprintf("%s_%s_1", name, part))
	}
	for _, vn := range taken {
		if s.has(vn) {
			return fmt.Errorf("%q: already exists", vn)
		}
	}
	x, rate, err := s.readWAV(a[0])
	if err != nil {
		return err
	}
	st, err := audio.NewRipStream(s.ripper())
	if err != nil {
		return err
	}
	sec := func(n int) float64 { return float64(n) / float64(rate) }
	began, cpu := time.Now(), cpuTime()
	// where the sound is once fed samples are in: paced, the clock's time, which
	// counts what the stream took to hear them
	now := func(fed int) float64 {
		if pace {
			return time.Since(began).Seconds()
		}
		return sec(fed)
	}
	told, first, firstAt, worst, worstBar := 0, 0, 0.0, 0.0, 0
	say := func(r *audio.Rip, at float64) {
		if r == nil || len(r.Bars) == told {
			return
		}
		per := r.Meter.Beats()
		for b := told; b < len(r.Bars); b++ {
			bar, behind := &r.Bars[b], at-r.Beats[(b+1)*per]
			if told > 0 && behind > worst {
				worst, worstBar = behind, b+1
			}
			fmt.Fprintf(s.out, "bar %d from %.2fs froze at %.2fs, %.2fs behind its end: kicks %d snares %d hats %d; notes by line: %s\n",
				b+1, r.Beats[b*per], at, behind, len(bar.Drums[audio.InstrKick]), len(bar.Drums[audio.InstrSnare]), len(bar.Drums[audio.InstrHihat]), lineCounts(r, r.Bars[b:b+1]))
		}
		if told == 0 {
			first, firstAt = len(r.Bars), at
		}
		told = len(r.Bars)
	}
	// a screen that asked is handed the rip as heard each block, laid out again
	// at each bar frozen, here on the verb's goroutine, where the stream is read
	var shown *liveShow
	show := func(r *audio.Rip, fed int, closing bool) {
		if !s.liveWanted {
			return
		}
		ls := &liveShow{name: name, file: a[0], pace: pace, total: sec(len(x))}
		if shown != nil {
			*ls = *shown
		}
		ls.heard, ls.closing = sec(fed), closing
		if r != nil && (ls.rp == nil || len(r.Bars) != len(ls.rp.rip.Bars) || closing) {
			ls.lay(r, x[:fed], rate, len(st.Open()))
		}
		shown = ls
		s.live.Store(ls)
	}
	show(nil, 0, false)
	for at, n := 0, max(rate*block/1000, 1); at < len(x); at += n {
		end := min(at+n, len(x))
		if pace { // a block is in once its last sample has sounded
			time.Sleep(time.Until(began.Add(time.Duration(sec(end) * float64(time.Second)))))
		}
		if err := s.stopped(); err != nil {
			return stoppedAs("live", err, "nothing of it kept")
		}
		if err := st.Write(x[at:end], rate); err != nil {
			return err
		}
		r := st.Bars()
		say(r, now(end))
		show(r, end, false)
	}
	heard, err := apart(s, st.Close)
	if err != nil {
		return stoppedAs("live", err, "nothing of it kept")
	}
	say(heard, now(len(x)))
	show(heard, len(x), true)
	streamCPU := cpuTime() - cpu
	cpu = cpuTime()
	final, err := apart(s, st.Final)
	if err != nil {
		return stoppedAs("live", err, "nothing of it kept")
	}
	offlineCPU := cpuTime() - cpu
	if err := s.takeRip(a[0], name, &ripped{rip: final, x: x, rate: rate, file: a[0]}, audio.MaxPatternLen/audio.StepsPerBar, false); err != nil {
		return err
	}
	paced := ""
	if pace {
		paced = " paced to real time"
	}
	fmt.Fprintf(s.out, "live %s: the stream, fed blocks of %d ms%s, against the offline rip\n", a[0], block, paced)
	ag := audio.MatchNotes(heard.Notes, final.Notes, false)
	c := agreed(ag)
	fmt.Fprintf(s.out, "notes  the stream has %d of the offline rip's %d, and %d the offline rip has not: melody %d of %d, under %d of %d, the two as one register %d of %d, bass %d of %d\n",
		c.hits, c.given, c.heard-c.hits, ag.Lines[0].Matched, ag.Lines[0].B, ag.Lines[1].Matched, ag.Lines[1].B, ag.Register.Matched, ag.Register.B, ag.Lines[2].Matched, ag.Lines[2].B)
	lines := make([]float64, len(final.Bars))
	for b := range lines {
		lines[b] = final.Beats[b*final.Meter.Beats()]
	}
	bars := audio.MatchBars(heard, final.Beats, lines)
	same := "the same length"
	if !bars.Same {
		same = "not the same length, so no downbeat counts"
	}
	fmt.Fprintf(s.out, "bars   the stream's bar %.2f of the offline rip's, %s: %.2f of its %d downbeat(s) on a stream bar line, phase %+.2f bar, %.2f of its %d beat(s) on a stream beat\n",
		bars.Ratio, same, bars.Downbeats, len(lines), bars.Phase, bars.Beats, len(final.Beats))
	fmt.Fprintf(s.out, "read   the stream %d bpm %s%s, the offline rip %d bpm %s%s\n",
		heard.BPM, heard.Meter, feltWord(heard.Meter, heard.BPM), final.BPM, final.Meter, feltWord(final.Meter, final.BPM))
	after := "no bar froze after them"
	if worstBar > 0 {
		after = fmt.Sprintf("after them the worst, bar %d, froze %.2fs behind its end", worstBar, worst)
	}
	fmt.Fprintf(s.out, "froze  the first %d bar(s) at %.2fs; %s\n", first, firstAt, after)
	dur := sec(len(x))
	fmt.Fprintf(s.out, "cpu    the stream took the process %.3fs a second of audio, the offline rip %.3fs\n", streamCPU.Seconds()/dur, offlineCPU.Seconds()/dur)
	return nil
}

// cpuTime is the processor time the process has spent, the kernel's with its own
func cpuTime() time.Duration {
	var ru syscall.Rusage
	if syscall.Getrusage(syscall.RUSAGE_SELF, &ru) != nil {
		return 0
	}
	return time.Duration(ru.Utime.Nano() + ru.Stime.Nano())
}

// readWAV reads a recording's samples, mono, and its rate
func (s *Session) readWAV(file string) ([]float64, int, error) {
	x, rate, _, _, err := s.readRecording(file)
	return x, rate, err
}

// readRecording is readWAV, the channels the file held, which hear says it
// plays as one, as the rip hears them, and the file's checksum
func (s *Session) readRecording(file string) (x []float64, rate, channels int, sum [sha256.Size]byte, err error) {
	data, err := os.ReadFile(s.path(file))
	if err != nil {
		return nil, 0, 0, sum, err
	}
	if x, rate, err = audio.ReadWAV(bytes.NewReader(data)); err != nil {
		return nil, 0, 0, sum, err
	}
	channels = 1
	for off := 12; off+24 <= len(data); {
		if string(data[off:off+4]) == "fmt " {
			channels = int(binary.LittleEndian.Uint16(data[off+10:]))
			break
		}
		size := int64(binary.LittleEndian.Uint32(data[off+4:]))
		off += int(min(8+size+size&1, int64(len(data))))
	}
	return x, rate, channels, sha256.Sum256(data), nil
}

// readScore reads a MIDI file as a rip with no recording behind it, each line
// played by a copy of the shipped voice its program plays on, and says what of
// the file the rip could not keep: meter and tempo changes, notes out of range, parts
func (s *Session) readScore(file string) (*ripped, error) {
	data, err := os.ReadFile(s.path(file))
	if err != nil {
		return nil, err
	}
	m, err := audio.ReadMIDI(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("%s: %w", file, err)
	}
	r, dropped := m.Rip()
	var played []string
	for reg, line := range ripLines(r) {
		if v := audio.VoiceDefByName(m.Voices[reg].String()); v != nil && len(lineNotes(r, line)) > 0 {
			*line.voice = v.Clone()
			played = append(played, line.word+" on the "+v.Name)
		}
	}
	lines := len(slices.DeleteFunc(slices.Clone(m.Notes), func(n audio.RipNote) bool { return n.Further }))
	said := []string{fmt.Sprintf("%d note(s) and %d hit(s) in %s", lines, len(m.Hits), m.Meter)}
	if len(played) > 0 {
		said[0] += ", " + strings.Join(played, ", ")
	}
	if r.Meter != m.Meter {
		said[0] += fmt.Sprintf(", read in bars of %s at its folded tempo", r.Meter)
	}
	if m.Meters > 0 {
		said = append(said, fmt.Sprintf("%d time signature change(s) after its first bar, read in %s throughout", m.Meters, r.Meter))
	}
	if beat := math.Round(math.Log2(m.BPM / float64(r.BPM))); beat != 0 {
		said = append(said, fmt.Sprintf("its %.0f bpm read at %d, a beat %s", m.BPM, r.BPM, [...]string{"its sixteenth", "its eighth", "its quarter", "its half note", "its whole note"}[min(max(int(beat)+2, 0), 4)]))
	}
	if m.Changes > 0 {
		said = append(said, fmt.Sprintf("%d tempo change(s) after the start, played at the first tempo throughout", m.Changes))
	}
	if dropped > 0 {
		said = append(said, fmt.Sprintf("%d note(s) outside %s to %s dropped", dropped, noteName(r.Range.Min), noteName(r.Range.Max-1)))
	}
	if m.Left > 0 {
		said = append(said, fmt.Sprintf("%d part(s) past the melody, under and bass left out", m.Left))
	}
	fmt.Fprintf(s.out, "read %s as a score: %s\n", file, strings.Join(said, "; "))
	return &ripped{rip: r, file: file}, nil
}

// cmdRender writes what the slots hold, played for bars bars at the transport's
// tempo, meter and key with the engine's offline render, to a WAV: the estimate
// a rip made, or any arrangement, heard without a device.
func cmdRender(s *Session, a []string) error {
	bars := 4
	if len(a) > 1 {
		n, err := strconv.Atoi(a[1])
		if err != nil || n < 1 || n > 256 {
			return fmt.Errorf("bars %q: want 1 to 256", a[1])
		}
		bars = n
	}
	if isMIDI(a[0]) {
		return fmt.Errorf("%s: render writes a WAV; write <pattern|song> <file.mid> writes MIDI", a[0])
	}
	if s.slots == [audio.MusicSlots]audio.PatternID{} {
		return fmt.Errorf("every slot is silent; slot a pattern first")
	}
	slots, bpm, meter, root, scale, prog := s.slots, s.bpm, s.meter, s.root, s.scale, s.prog
	buf, err := apart(s, func() ([]float64, error) { return s.eng.RenderMusic(slots, bpm, meter, bars, root, scale, prog, 1) })
	if err != nil {
		return stoppedAs("render", err, "nothing written")
	}
	f, err := os.Create(s.path(a[0]))
	if err != nil {
		return err
	}
	werr := audio.WriteWAV(f, buf)
	if cerr := f.Close(); werr == nil {
		werr = cerr
	}
	if werr != nil {
		return werr
	}
	fmt.Fprintf(s.out, "wrote %s: %d bar(s) of %s at %d bpm, %s (%.1fs)\n", a[0], bars, s.meter, s.bpm, s.keyName(), float64(len(buf))/audio.AudioSampleRate)
	return nil
}

// cmdWrite exports one document entry as a standalone TOML document, or a
// pattern or song as a MIDI file by a .mid name: an export, not a save, so dirty
// and modified stay as they are (save owns the baseline, see doc[T]). It reads the
// document alone, as show does, a sound shadowing a pattern of its name as in docRoot.
func cmdWrite(s *Session, a []string) error {
	name, file := a[0], s.path(a[1])
	if isMIDI(file) {
		return s.writeMIDI(name, file)
	}
	if d, ok := s.sounds.get(name); ok {
		data, err := audio.MarshalSounds([]*audio.SoundDef{d})
		if err != nil {
			return err
		}
		if err := os.WriteFile(file, data, 0o644); err != nil {
			return err
		}
		fmt.Fprintf(s.out, "wrote %s (sound %q)\n", file, name)
		return nil
	}
	if d, ok := s.voices.get(name); ok {
		data, err := audio.MarshalVoices([]*audio.VoiceDef{d})
		if err != nil {
			return err
		}
		if err := os.WriteFile(file, data, 0o644); err != nil {
			return err
		}
		fmt.Fprintf(s.out, "wrote %s (voice %q)\n", file, name)
		return nil
	}
	if d, ok := s.pats.get(name); ok {
		data, err := audio.MarshalPatternDefs([]*audio.PatternDef{d})
		if err != nil {
			return err
		}
		if err := os.WriteFile(file, data, 0o644); err != nil {
			return err
		}
		fmt.Fprintf(s.out, "wrote %s (pattern %q)\n", file, name)
		return nil
	}
	if d, ok := s.songs.get(name); ok {
		data, err := audio.MarshalSongs([]*audio.SongDef{d})
		if err != nil {
			return err
		}
		if err := os.WriteFile(file, data, 0o644); err != nil {
			return err
		}
		fmt.Fprintf(s.out, "wrote %s (song %q, its patterns not with it)\n", file, name)
		return nil
	}
	return fmt.Errorf("%q: not in any document", name)
}

// writeMIDI writes a pattern or a song of the document as a Standard MIDI File: a
// pattern once through at the transport's tempo, key and chords, a song at its
// own, the transport's chords where it has none, as play hears it; a song's bars
// play the document's patterns, else the registry's. Prob and humanize are not
// written: every event sounds, on its step.
func (s *Session) writeMIDI(name, file string) error {
	if d, ok := s.songs.get(name); ok && !s.pats.has(name) {
		return s.writeSongMIDI(d, file)
	}
	p, ok := s.pats.get(name)
	switch {
	case s.sounds.has(name) || s.voices.has(name):
		return fmt.Errorf("%q: a sound or voice holds no notes; export <sound> <file.wav> renders a sound", name)
	case !ok:
		return fmt.Errorf("%q: no pattern or song in the document", name)
	}
	var b bytes.Buffer
	if err := audio.WritePatternMIDI(&b, p, s.bpm, s.root, s.scale, s.prog); err != nil {
		return err
	}
	if err := os.WriteFile(file, b.Bytes(), 0o644); err != nil {
		return err
	}
	fmt.Fprintf(s.out, "wrote %s (pattern %q, %d step(s) at %d bpm, %s)\n", file, name, p.Steps, s.bpm, s.keyName())
	return nil
}

// writeSongMIDI writes a song as writeMIDI does, for write and song alike
func (s *Session) writeSongMIDI(d *audio.SongDef, file string) error {
	if len(d.Chords) == 0 {
		c := *d
		c.Chords, d = s.prog, &c
	}
	var b bytes.Buffer
	if err := audio.WriteSongMIDI(&b, d, s.patternDef); err != nil {
		return err
	}
	if err := os.WriteFile(file, b.Bytes(), 0o644); err != nil {
		return err
	}
	tuned := ""
	if d.Tuning != 0 {
		tuned = fmt.Sprintf("; its %+.0f cents not written, MIDI is at A440", d.Tuning)
	}
	fmt.Fprintf(s.out, "wrote %s (song %q, %d bar(s) at %d bpm, %s %s%s)\n", file, d.Name, len(d.Bars), d.BPM, noteName(d.Root), d.Scale, tuned)
	return nil
}

// patternDef is a pattern as a song plays it: the document's, else the registry's
func (s *Session) patternDef(n string) *audio.PatternDef {
	if d, ok := s.pats.get(n); ok {
		return d
	}
	if id := audio.PatternIDByName(n); id != audio.PatternSilence {
		return audio.GetPattern(id).Def()
	}
	return nil
}

// loadAny loads a file by what it is: a .slab runs as a script, a .wav is for
// rip, and a .toml document goes to the sounds or the patterns by its tables,
// replacing the document or merged into it.
func (s *Session) loadAny(file string, replace bool) error {
	switch strings.ToLower(filepath.Ext(file)) {
	case ".slab":
		return RunScriptFile(s, s.path(file))
	case ".wav":
		return fmt.Errorf("%s: a recording; rip <file.wav> <name> hears it", file)
	}
	kind, err := sniffDocument(s.path(file))
	if err != nil {
		return fmt.Errorf("%s: %w", file, err)
	}
	if kind == "sound" {
		return s.loadSoundFile(s.path(file), replace)
	}
	return s.loadPatternFile(s.path(file), replace)
}

// sniffDocument says which document a TOML file is by its tables: patterns and
// songs make a pattern document, sounds, voices and includes a sound document
func sniffDocument(path string) (string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	var head struct {
		Pattern []map[string]any `toml:"pattern"`
		Song    []map[string]any `toml:"song"`
		Sound   []map[string]any `toml:"sound"`
		Voice   []map[string]any `toml:"voice"`
		Include []string         `toml:"include"`
	}
	if err := toml.Unmarshal(data, &head); err != nil {
		return "", err
	}
	sounds, pats := len(head.Sound)+len(head.Voice)+len(head.Include), len(head.Pattern)+len(head.Song)
	switch {
	case sounds > 0 && pats > 0:
		return "", errors.New("holds sounds and patterns both")
	case sounds > 0:
		return "sound", nil
	case pats > 0:
		return "pattern", nil
	}
	return "", errors.New("no [[pattern]], [[song]], [[sound]] or [[voice]] table")
}
