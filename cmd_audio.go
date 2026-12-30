package stapes

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/lixenwraith/audio"
)

func cmdPlay(s *Session, a []string) error {
	vol := 1.0
	if len(a) > 1 {
		v, err := strconv.ParseFloat(a[1], 64)
		if err != nil {
			return fmt.Errorf("vol %q: not a float", a[1])
		}
		vol = v
	}
	if isSound(a[0]) { // a recording, played as it is
		return s.playSound(a[0], vol)
	}
	d, ok := s.resolveSoundDef(a[0])
	if !ok {
		return s.playTonal(a[0], vol)
	}
	// RenderPreview is the per-keystroke path: one canonical take, validated
	// first, so an in-editor mutation that would produce non-finite samples
	// is reported rather than played.
	buf, err := audio.RenderPreview(d, audio.SoundShape{})
	if err != nil {
		return err
	}
	if !s.eng.PlayBuffer(buf, vol) {
		return fmt.Errorf("play %q: dropped (silent mode, muted, paused, or queue full)", a[0])
	}
	fmt.Fprintf(s.out, "playing %q (%.0fms)\n", a[0], float64(len(buf))*1000/audio.AudioSampleRate)
	return nil
}

// playSound plays a recording as it is, in place of what sounds
func (s *Session) playSound(file string, vol float64) error {
	rec, err := s.readRecording(file)
	if err != nil {
		return stoppedAs("play", err, "what sounds plays on")
	}
	buf := audio.Resample(rec.x, rec.rate, audio.AudioSampleRate)
	s.stopHearing()
	if !s.eng.PlayBuffer(buf, vol) {
		return fmt.Errorf("play %s: dropped (silent mode, muted, paused, or queue full)", file)
	}
	s.hearingFor(len(buf))
	fmt.Fprintf(s.out, "playing %s (%.1fs); hear stop ends it\n", file, float64(len(buf))/audio.AudioSampleRate)
	return nil
}

// alonePlay is a pattern sounding by itself: a buffer the mixer plays while the
// transport waits, started again as the buffer ends when it ran as it began
type alonePlay struct {
	name   string
	until  time.Time
	resume bool
}

// playTonal is play of a name no sound has: middle C on a voice, over what
// sounds, or a pattern alone, the document's state before the registry's
func (s *Session) playTonal(name string, vol float64) error {
	v, ok := s.voices.get(name)
	if !ok {
		v = audio.VoiceDefByName(name)
	}
	switch {
	case v != nil:
		if err := audio.ValidateVoice(v); err != nil {
			return err
		}
		buf := audio.RenderNoteAt(v, audio.MIDINote(audio.NoteC, 4), s.tuning, 0.8, 0.5, 1.5)
		if !s.eng.PlayBuffer(buf, vol) {
			return fmt.Errorf("play %q: dropped (silent mode, muted, paused, or queue full)", name)
		}
		fmt.Fprintf(s.out, "playing middle C on %q (%.0fms)\n", name, float64(len(buf))*1000/audio.AudioSampleRate)
		return nil
	case s.pats.has(name) || audio.PatternIDByName(name) != audio.PatternSilence:
		return s.playAlone(name, vol)
	}
	return fmt.Errorf("%q: no such sound, voice or pattern in document or registry", name)
}

// playAlone plays a pattern by itself, once through in its own meter at the
// transport's tempo and key, in the slot its role plays in. It is rendered
// offline and played as a buffer while the transport waits, so the slots keep
// what they hold; a host that does not tick waits here for the transport.
func (s *Session) playAlone(name string, vol float64) error {
	id, err := s.registered(name)
	if err != nil {
		return err
	}
	p := audio.GetPattern(id)
	if p == nil || p.Steps <= 0 {
		return fmt.Errorf("%q: no steps to play", name)
	}
	if s.startErr != nil {
		return fmt.Errorf("no audio device to play %s on: %v", name, s.startErr)
	}
	var slots [audio.MusicSlots]audio.PatternID
	slots[max(int(p.Role)-1, 0)] = id
	buf, err := s.eng.RenderMusic(slots, s.bpm, p.Meter, barsOf(p.Steps, p.Meter.Steps()), s.root, s.scale, s.prog, 1)
	if err != nil {
		return err
	}
	resume := s.song == nil && (s.eng.IsMusicPlaying() || s.alone != nil && s.alone.resume)
	s.stopHearing()
	if !s.eng.PlayBuffer(buf, vol) {
		if resume {
			s.eng.StartMusic()
		}
		return fmt.Errorf("play %q: dropped (silent mode, muted, paused, or queue full)", name)
	}
	length := time.Duration(float64(len(buf)) / audio.AudioSampleRate * float64(time.Second))
	s.alone = &alonePlay{name: name, until: time.Now().Add(length), resume: resume}
	held := ""
	if resume {
		held = "; the transport waits for it"
	}
	fmt.Fprintf(s.out, "playing %q alone (%.1fs)%s; hear stop ends it\n", name, length.Seconds(), held)
	for !s.ticked && resume && s.alone != nil {
		time.Sleep(20 * time.Millisecond)
		s.conduct()
	}
	return nil
}

// registered is the id a pattern plays as, a dirty one applied first with its
// voices, and said so: a stale registration playing as it would go unseen
func (s *Session) registered(name string) (audio.PatternID, error) {
	if pd, ok := s.pats.get(name); ok && s.pats.isDirty(name) {
		err := s.applyVoicesOf(pd)
		if err == nil {
			err = s.applyName(name)
		}
		if err != nil {
			return audio.PatternSilence, fmt.Errorf("auto-apply %q: %w", name, err)
		}
		fmt.Fprintf(s.out, "auto-applied dirty pattern %q\n", name)
	}
	id := audio.PatternIDByName(name)
	if id == audio.PatternSilence {
		return id, fmt.Errorf("%q: not a registered pattern (apply it, or check spelling)", name)
	}
	return id, nil
}

func cmdHit(s *Session, a []string) error {
	switch a[0] {
	case "kick", "snare", "hihat", "clap":
		return cmdPlay(s, a) // drums are registry sounds; one audition path
	}
	return fmt.Errorf("want kick|snare|hihat|clap, got %q", a[0])
}

func cmdNote(s *Session, a []string) error {
	midi, err := strconv.Atoi(a[0])
	if err != nil {
		return fmt.Errorf("midi %q: not an int", a[0])
	}
	vel, steps := 0.8, 1
	instr := audio.InstrPiano
	if len(a) > 1 {
		if vel, err = strconv.ParseFloat(a[1], 64); err != nil {
			return fmt.Errorf("vel %q: not a float", a[1])
		}
	}
	if len(a) > 2 {
		if steps, err = strconv.Atoi(a[2]); err != nil {
			return fmt.Errorf("steps %q: not an int", a[2])
		}
	}
	if len(a) > 3 {
		// A voice edited but not applied would sound stale: apply it, visibly
		if s.voices.has(a[3]) && s.voices.isDirty(a[3]) {
			if err := s.applyName(a[3]); err != nil {
				return fmt.Errorf("auto-apply %q: %w", a[3], err)
			}
			fmt.Fprintf(s.out, "auto-applied dirty voice %q\n", a[3])
		}
		i, ok := audio.InstrumentByName(a[3])
		if !ok {
			return fmt.Errorf("unknown voice %q (apply it, or check spelling)", a[3])
		}
		if i.IsDrum() {
			return fmt.Errorf("%q is a drum; use hit", a[3])
		}
		instr = i
	}
	s.eng.TriggerMelodyNote(midi, vel, steps*audio.SamplesPerStep(s.bpm), instr)
	// Tonal voices live in the sequencer and only sound while Generate runs. A
	// start just asked for is on the audio thread ahead of the note, which sounds.
	switch {
	case s.eng.IsMusicPlaying(), time.Since(s.startAsked) < startTakes:
	case s.eng.IsMusicMuted():
		fmt.Fprintln(s.out, "the note is silent: music is muted — `mute none` to hear tonal voices")
	default:
		fmt.Fprintln(s.out, "the note is silent: the transport is stopped — `music start` to hear tonal voices")
	}
	return nil
}

// parseSlot reads a sequencer slot's number
func parseSlot(arg string) (int, error) {
	slot, err := strconv.Atoi(arg)
	if err != nil || slot < 0 || slot >= audio.MusicSlots {
		return 0, fmt.Errorf("slot %q: want 0 to %d", arg, audio.MusicSlots-1)
	}
	return slot, nil
}

func cmdSlot(s *Session, a []string) error {
	slot, err := parseSlot(a[0])
	if err != nil {
		return err
	}
	fadeMS, quantize := 250, false // editor default, deliberately not game policy
	if len(a) > 2 {
		if fadeMS, err = strconv.Atoi(a[2]); err != nil {
			return fmt.Errorf("fade_ms %q: not an int", a[2])
		}
	}
	if len(a) > 3 {
		quantize = a[3] == "q" || a[3] == "quantize"
	}

	id := audio.PatternSilence
	if a[1] != "-" {
		if id, err = s.registered(a[1]); err != nil {
			return err
		}
	}
	s.setSlot(slot, id, fadeMS*audio.AudioSampleRate/1000, quantize)
	fmt.Fprintf(s.out, "slot %d <- %s\n", slot, patName(id))
	return nil
}

// setSlot puts id in a slot. The tracks muted and soloed there go when another
// pattern comes, whose tracks their indices do not name.
func (s *Session) setSlot(slot int, id audio.PatternID, fade int, quantize bool) {
	if id != s.slots[slot] {
		s.dropTracks(slot, "the slot changes pattern")
	}
	s.eng.SetPattern(slot, id, fade, quantize)
	s.slots[slot] = id
}

// startTakes is how long the audio thread may take to set the transport running
// after music start: a note asked for meanwhile is not called silent
const startTakes = time.Second

func cmdMusic(s *Session, a []string) error {
	// The transport is the caller's from here: a pattern sounding alone ends, and
	// no longer starts it again
	if s.alone != nil {
		s.eng.StopBuffers()
		s.alone = nil
	}
	switch a[0] {
	case "start":
		if s.eng.IsMusicMuted() {
			fmt.Fprintln(s.out, "music is muted — `mute none` to hear it, then start it again")
			return nil
		}
		s.eng.StartMusic()
		s.startAsked = time.Now()
	case "stop":
		s.eng.StopMusic()
		s.song, s.startAsked = nil, time.Time{} // a song being conducted ends with the transport
	case "reset":
		s.eng.ResetMusic()
		s.song, s.startAsked = nil, time.Time{}
		// the reset empties the sequencer's slots: they take the session's again,
		// each pattern under the track mask the engine holds for it
		for slot, id := range s.slots {
			s.setSlot(slot, id, 0, false)
		}
	default:
		return fmt.Errorf("want start|stop|reset, got %q", a[0])
	}
	return nil
}

func cmdBPM(s *Session, a []string) error {
	n, err := strconv.Atoi(a[0])
	if err != nil {
		return fmt.Errorf("bpm %q: not an int", a[0])
	}
	// Mirror the sequencer clamp so `note` durations match what will sound.
	if n < audio.MinBPM {
		n = audio.MinBPM
	} else if n > audio.MaxBPM {
		n = audio.MaxBPM
	}
	s.bpm = n
	s.eng.SetMusicBPM(n)
	return nil
}

// cmdMeter shows or sets the bar the transport counts; render plays in it
func cmdMeter(s *Session, a []string) error {
	if len(a) > 0 {
		m, err := audio.ParseMeter(a[0])
		if err == nil {
			err = s.setMeter(m)
		}
		if err != nil {
			return err
		}
	}
	fmt.Fprintf(s.out, "meter %s, a bar of %d steps%s\n", s.meter, s.meter.Steps(), feltWord(s.meter, s.bpm))
	return nil
}

// setMeter sets the transport's bar and the session's mirror of it
func (s *Session) setMeter(m audio.Meter) error {
	if err := s.eng.SetMusicMeter(m); err != nil {
		return err
	}
	s.meter = m
	return nil
}

// cmdTuning shows or sets the cents the transport plays off A440: a rip sets it
// to the recording's, a song to its own; bare, it says where it is.
func cmdTuning(s *Session, a []string) error {
	if len(a) == 0 {
		fmt.Fprintf(s.out, "tuning %+.0f cents off A440\n", s.tuning)
		return nil
	}
	f, err := strconv.ParseFloat(a[0], 64)
	if err != nil || f < -audio.MaxTuningCents || f > audio.MaxTuningCents {
		return fmt.Errorf("tuning %q: want cents within %d of A440", a[0], audio.MaxTuningCents)
	}
	s.tuning = f
	s.eng.SetTuning(f)
	fmt.Fprintf(s.out, "tuning %+.0f cents off A440\n", f)
	return nil
}

// cmdBinaural shows the binaural bed, lays one under the music or takes it away
func cmdBinaural(s *Session, a []string) error {
	switch {
	case len(a) == 1 && a[0] == "off":
		s.bed = audio.Binaural{}
	case len(a) == 3:
		var f [3]float64
		for i, word := range a {
			var err error
			if f[i], err = strconv.ParseFloat(word, 64); err != nil {
				return fmt.Errorf("binaural %q: not a number", word)
			}
		}
		// written so a NaN fails each bound
		if !(f[0] >= audio.MinBinauralCarrier && f[0] <= audio.MaxBinauralCarrier && f[1] >= 0 && f[1] <= audio.MaxBinauralBeat && f[2] > 0 && f[2] <= 1) {
			return fmt.Errorf("binaural: want a carrier of %g to %g Hz, a beat of 0 to %g Hz and a level over 0, to 1",
				audio.MinBinauralCarrier, audio.MaxBinauralCarrier, audio.MaxBinauralBeat)
		}
		s.bed = audio.Binaural{Carrier: f[0], Beat: f[1], Level: f[2]}
	case len(a) != 0:
		return fmt.Errorf("usage: %s", commands["binaural"].usage)
	}
	if len(a) > 0 {
		s.eng.SetBinaural(s.bed)
	}
	b := s.bed
	if b.Level == 0 {
		fmt.Fprintln(s.out, "binaural bed off")
		return nil
	}
	fmt.Fprintf(s.out, "binaural bed: a beat of %g Hz on %g, the left ear at %g Hz and the right at %g, each at %g of full scale (%.1f dB)\n",
		b.Beat, b.Carrier, b.Carrier-b.Beat/2, b.Carrier+b.Beat/2, b.Level, 20*math.Log10(b.Level))
	if !s.eng.IsMusicPlaying() {
		fmt.Fprintln(s.out, "the bed sounds with the music: `music start` to hear it")
	}
	return nil
}

func cmdSwing(s *Session, a []string) error {
	f, err := strconv.ParseFloat(a[0], 64)
	if err != nil {
		return fmt.Errorf("swing %q: not a float", a[0])
	}
	s.eng.SetMusicSwing(f)
	return nil
}

func cmdFill(s *Session, a []string) error {
	switch a[0] {
	case "on":
		s.eng.SetAutoFill(true)
	case "off":
		s.eng.SetAutoFill(false)
	default:
		return fmt.Errorf("want on|off, got %q", a[0])
	}
	return nil
}

// scaleNames are the scales `key` takes, by ScaleID
var scaleNames = audio.ScaleNames

func scaleName(id audio.ScaleID) string { return audio.ScaleName(id) }

func cmdKey(s *Session, a []string) error {
	root, err := strconv.Atoi(a[0])
	if err != nil {
		return fmt.Errorf("root %q: not a MIDI note number", a[0])
	}
	i := slices.Index(scaleNames[:], a[1])
	if i < 0 {
		return fmt.Errorf("unknown scale %q (%s)", a[1], strings.Join(scaleNames[:], " "))
	}
	sc := audio.ScaleID(i)
	var prog []int
	for _, p := range a[2:] {
		n, err := strconv.Atoi(p)
		if err != nil {
			return fmt.Errorf("degree %q: not an int", p)
		}
		prog = append(prog, n)
	}
	s.eng.SetHarmony(root, sc, prog) // nil prog keeps the current progression
	if root > 0 && root < 128 {
		s.root = root // the engine keeps its root for any other
	}
	s.scale = sc
	if prog != nil {
		s.prog = prog
	}
	return nil
}

func cmdMute(s *Session, a []string) error {
	switch a[0] {
	case "slot":
		return muteSlot(s, a[1:])
	case "track":
		return muteTrack(s, a[1:], false)
	}
	if len(a) > 1 {
		return fmt.Errorf("usage: %s", commands["mute"].usage)
	}
	var music, sfx bool
	switch a[0] {
	case "music":
		music = true
	case "sfx":
		sfx = true
	case "all":
		music, sfx = true, true
	case "none":
	default:
		return fmt.Errorf("want music|sfx|all|none, got %q", a[0])
	}
	s.eng.SetMusicMuted(music)
	s.eng.SetSfxMuted(sfx)
	return nil
}

// muteSlot sets one slot's mute; its pattern plays on in time under it
func muteSlot(s *Session, a []string) error {
	if len(a) != 2 {
		return fmt.Errorf("usage: %s", commands["mute"].usage)
	}
	slot, err := parseSlot(a[0])
	if err != nil {
		return err
	}
	switch a[1] {
	case "on", "off":
		s.eng.SetSlotMuted(slot, a[1] == "on")
		return nil
	}
	return fmt.Errorf("want on|off, got %q", a[1])
}

func cmdSolo(s *Session, a []string) error {
	if a[0] != "track" {
		return fmt.Errorf("usage: %s", commands["solo"].usage)
	}
	return muteTrack(s, a[1:], true)
}

// muteTrack mutes or solos one track of the pattern a slot plays, which plays on in
// time
func muteTrack(s *Session, a []string, solo bool) error {
	verb := "mute"
	if solo {
		verb = "solo"
	}
	if len(a) != 3 {
		return fmt.Errorf("usage: %s", commands[verb].usage)
	}
	slot, err := parseSlot(a[0])
	if err != nil {
		return err
	}
	pat := audio.GetPattern(s.slots[slot])
	if pat == nil || len(pat.Tracks) == 0 {
		return fmt.Errorf("slot %d plays no tracks", slot)
	}
	n, err := strconv.Atoi(a[1])
	if err != nil || n < 0 || n >= len(pat.Tracks) {
		return fmt.Errorf("track %q: %s plays tracks 0 to %d", a[1], pat.Name, len(pat.Tracks)-1)
	}
	t := &s.tracks[slot]
	bits := &t.muted
	if solo {
		bits = &t.soloed
	}
	switch a[2] {
	case "on":
		*bits |= 1 << n
	case "off":
		*bits &^= 1 << n
	default:
		return fmt.Errorf("want on|off, got %q", a[2])
	}
	s.eng.SetTrackMask(slot, s.slots[slot], t.mask())
	return nil
}

// trackMutes are a slot's muted and soloed tracks, a bit a track: its soloed tracks
// sound alone, its muted ones never
type trackMutes struct{ muted, soloed uint32 }

func (t trackMutes) mask() uint32 {
	if t.soloed != 0 {
		return t.soloed &^ t.muted
	}
	return ^t.muted
}

func (t trackMutes) sounds(n int) bool { return t.mask()&(1<<n) != 0 }

// moved reports whether a track muted or soloed in old is another track in p
func (t trackMutes) moved(old, p *audio.Pattern) bool {
	for n := range old.Tracks {
		if (t.muted|t.soloed)&(1<<n) != 0 && (n >= len(p.Tracks) || p.Tracks[n].Instr != old.Tracks[n].Instr) {
			return true
		}
	}
	return false
}

// dropTracks lets every track of the slot's pattern sound again, saying why
func (s *Session) dropTracks(slot int, why string) {
	if s.tracks[slot] == (trackMutes{}) {
		return
	}
	s.tracks[slot] = trackMutes{}
	s.eng.SetTrackMask(slot, s.slots[slot], ^uint32(0))
	fmt.Fprintf(s.out, "slot %d: the tracks muted and soloed in %s sound again, as %s\n", slot, patName(s.slots[slot]), why)
}

// heldTracks are the slot's track mutes once it plays the pattern they are for,
// none while it waits for its bar line to change to it
func (s *Session) heldTracks(slot int) trackMutes {
	if s.eng.SlotPattern(slot) != s.slots[slot] {
		return trackMutes{}
	}
	return s.tracks[slot]
}

// silenced says what of a slot is silent: the slot, tracks muted, tracks soloed
func (s *Session) silenced(slot int) string {
	var m []string
	if s.eng.IsSlotMuted(slot) {
		m = append(m, "muted")
	}
	t := s.heldTracks(slot)
	if l := trackList(t.muted); l != "" {
		m = append(m, l+" muted")
	}
	if l := trackList(t.soloed); l != "" {
		m = append(m, l+" soloed")
	}
	return strings.Join(m, ", ")
}

// trackList names the tracks set in bits: "track 1", "tracks 0 2", or ""
func trackList(bits uint32) string {
	var ns []string
	for n := range audio.MaxPatternTracks {
		if bits&(1<<n) != 0 {
			ns = append(ns, strconv.Itoa(n))
		}
	}
	switch len(ns) {
	case 0:
		return ""
	case 1:
		return "track " + ns[0]
	}
	return "tracks " + strings.Join(ns, " ")
}

func cmdVol(s *Session, a []string) error {
	f, err := strconv.ParseFloat(a[0], 64)
	if err != nil {
		return fmt.Errorf("vol %q: not a float", a[0])
	}
	s.eng.SetSfxVolume(f)
	return nil
}

func cmdWhere(s *Session, a []string) error {
	bar, step, running := s.eng.Transport()
	state := "stopped"
	if running {
		state = "running"
	}
	meter := s.eng.MusicMeter()
	fmt.Fprintf(s.out, "bar %d step %d of %s (%s)", bar, step%meter.Steps(), meter, state)
	for i := range audio.MusicSlots {
		fmt.Fprintf(s.out, "  slot%d=%s", i, patName(s.eng.SlotPattern(i)))
		if m := s.silenced(i); m != "" {
			fmt.Fprintf(s.out, " (%s)", m)
		}
	}
	fmt.Fprintln(s.out)
	return nil
}

func cmdStat(s *Session, a []string) error {
	be := s.eng.BackendName()
	if be == "" {
		be = "(none)"
	}
	played, dropped := s.eng.Stats()
	fmt.Fprintf(s.out, "backend %s  silent=%v  played=%d dropped=%d  bpm=%d\n",
		be, s.eng.IsSilent(), played, dropped, s.bpm)
	if s.startErr != nil {
		fmt.Fprintf(s.out, "start error: %v\n", s.startErr)
	}
	for i := range audio.MusicSlots {
		if m := s.silenced(i); m != "" {
			fmt.Fprintf(s.out, "slot %d %s: %s\n", i, patName(s.eng.SlotPattern(i)), m)
		}
	}
	if err := s.eng.SpecError(); err != nil {
		fmt.Fprintf(s.out, "spec error: %v\n", err)
	}
	ear := "no model, so a rip refuses"
	if s.frontEnd != nil {
		ear = s.ear()
	}
	fmt.Fprintf(s.out, "rip hears with %s; params %s\n", ear, cmp.Or(s.ripSrc, "built-in"))
	fmt.Fprintf(s.out, "sounds %d (dirty %v)  voices %d (dirty %v)  patterns %d (dirty %v)\n",
		len(s.sounds.order), s.sounds.dirtyNames(),
		len(s.voices.order), s.voices.dirtyNames(),
		len(s.pats.order), s.pats.dirtyNames())
	fmt.Fprintf(s.out, "unsaved to disk: sounds=%v patterns=%v\n",
		s.soundsModified(), s.pats.modified)
	return nil
}

func cmdWait(s *Session, a []string) error {
	ms, err := strconv.Atoi(a[0])
	if err != nil {
		return fmt.Errorf("wait %q: not an int", a[0])
	}
	time.Sleep(time.Duration(ms) * time.Millisecond)
	return nil
}

// hearSpan is the most of a recording or a transcript hear plays at once, in
// seconds: a buffer the mixer holds whole, which hear stop or the next hear ends
const hearSpan = 30.0

// cmdHear plays a rip by turns from a time, never two at once: its recording,
// the song compress made of it from the bar that holds the time, or its
// transcript on recorded notes. Everything is checked before anything stops, so
// a refused hear leaves what sounds sounding.
func cmdHear(s *Session, a []string) error {
	if len(a) == 1 && a[0] == "stop" {
		s.stopHearing()
		fmt.Fprintln(s.out, "hear: stopped")
		return nil
	}
	usage := fmt.Errorf("usage: %s", commands["hear"].usage)
	if len(a) < 2 || len(a)%2 != 0 {
		return usage
	}
	name, what := a[0], a[1]
	if what != "recording" && what != "song" && what != "notes" {
		return fmt.Errorf("%q: want recording, song or notes", what)
	}
	rp, ok := s.rips[name]
	if !ok {
		return fmt.Errorf("%q: nothing ripped under that name this session (rip first)", name)
	}
	from, to, dir := 0.0, 0.0, ""
	for w := a[2:]; len(w) > 0; w = w[2:] {
		switch w[0] {
		case "from", "to":
			f, err := strconv.ParseFloat(w[1], 64)
			if err != nil || !(f >= 0) || math.IsInf(f, 1) {
				return fmt.Errorf("%s %q: want seconds, 0 or more", w[0], w[1])
			}
			if w[0] == "to" {
				if what != "recording" {
					return fmt.Errorf("to bounds a recording heard; hear %s %s plays %s", name, what, map[string]string{"song": "the song's bars", "notes": "30 s of notes"}[what])
				}
				to = f
				continue
			}
			from = f
		case "sampled":
			if what != "notes" {
				return fmt.Errorf("sampled names the recorded notes a transcript plays on; hear %s %s plays no notes", name, what)
			}
			dir = w[1]
		default:
			return usage
		}
	}
	if end := rp.seconds(); from >= end {
		return fmt.Errorf("from %s: past %s's end at %s", clock(from), name, clock(end))
	}
	if to != 0 && to <= from {
		return fmt.Errorf("to %s: not after from %s", clock(to), clock(from))
	}
	switch what {
	case "recording":
		return s.hearRecording(name, rp, from, to)
	case "song":
		return s.hearSong(name, rp, from)
	}
	return s.hearNotes(name, rp, from, dir)
}

// stopHearing ends whatever sounds: every buffer the mixer plays, a recording,
// a transcript or an audition, and the transport with the song it conducts
func (s *Session) stopHearing() {
	s.eng.StopBuffers()
	s.eng.StopMusic()
	s.song, s.alone, s.heardTo = nil, nil, time.Time{}
}

// hearingFor notes how long the span just handed to the engine sounds, which the
// engine does not tell
func (s *Session) hearingFor(samples int) {
	s.heardTo = time.Now().Add(time.Duration(float64(samples) / audio.AudioSampleRate * float64(time.Second)))
}

// sounding says whether something a key started still plays to its end: a span
// of a recording or of its notes, a song, or a pattern alone
func (s *Session) sounding() bool {
	return s.song != nil || s.alone != nil || time.Now().Before(s.heardTo)
}

// hearRecording plays the rip's recording from a second, to another where to
// is not 0, else for hearSpan
func (s *Session) hearRecording(name string, rp *ripped, from, to float64) error {
	if rp.x == nil {
		return fmt.Errorf("%w; song or notes play it", errScore(rp))
	}
	if s.startErr != nil {
		return fmt.Errorf("no audio device to hear %s on: %v", rp.file, s.startErr)
	}
	i := min(int(from*float64(rp.rate)), len(rp.x))
	j := min(i+int(hearSpan*float64(rp.rate)), len(rp.x))
	if to > 0 {
		j = min(int(to*float64(rp.rate)), len(rp.x))
	}
	buf := rp.x[i:j:j] // the rip's own samples, which nothing writes
	if rp.rate != audio.AudioSampleRate {
		buf = audio.Resample(buf, rp.rate, audio.AudioSampleRate)
	}
	s.stopHearing()
	if !s.eng.PlayBuffer(buf, 1) {
		return fmt.Errorf("hear %s: dropped (silent mode, muted, paused, or queue full)", name)
	}
	s.hearingFor(len(buf))
	if !rp.toldForm && (rp.rate != audio.AudioSampleRate || rp.channels > 1) {
		rp.toldForm = true
		fmt.Fprintf(s.out, "%s is %d channel(s) at %d Hz: it plays as one channel at %d Hz, the channels mixed as rip hears them\n", rp.file, max(rp.channels, 1), rp.rate, audio.AudioSampleRate)
	}
	fmt.Fprintf(s.out, "hearing %s's recording from %s, %s of it; hear stop ends it\n", name, clock(from), clock(float64(j-i)/float64(rp.rate)))
	return nil
}

func (s *Session) hearSong(name string, rp *ripped, from float64) error {
	d, ok := s.songs.get(name)
	switch {
	case !ok || !rp.compress:
		return fmt.Errorf("%q: no song made of this rip (compress %s makes one)", name, name)
	case s.startErr != nil:
		return fmt.Errorf("no audio device: song %s <file.wav> renders it instead", name)
	case s.eng.IsMusicMuted():
		return errors.New("music is muted: mute none first")
	}
	bar := min(rp.barAt(from), len(d.Bars)-1)
	s.eng.StopBuffers()
	return s.playSong(d, bar)
}

func (s *Session) hearNotes(name string, rp *ripped, from float64, dir string) error {
	if dir != "" {
		dir = s.path(dir)
	} else if t := s.files.ripTarget; t == "" {
		return fmt.Errorf("no folder of recorded notes: no root holds a sampled folder (hear %s notes sampled <dir> names one)", name)
	} else if dir = filepath.Join(filepath.Dir(t), "sampled"); !isDir(dir) {
		return fmt.Errorf("no folder of recorded notes: %s is not there (hear %s notes sampled <dir> names one)", dir, name)
	}
	if s.startErr != nil {
		return fmt.Errorf("no audio device: notes %s <file.wav> sampled %s writes them instead", name, dir)
	}
	set, err := loadSampleSet(dir)
	if err != nil {
		return err
	}
	to := min(from+hearSpan, rp.seconds())
	buf, err := apart(s, func() ([]float64, error) {
		x, _, err := set.sampledSpan(rp.rip, from, to, to-from)
		return x, err
	})
	if err != nil {
		return stoppedAs("hear", err, "none of the notes played, and what sounds plays on")
	}
	s.stopHearing()
	if !s.eng.PlayBuffer(buf, 1) {
		return fmt.Errorf("hear %s: dropped (silent mode, muted, paused, or queue full)", name)
	}
	s.hearingFor(len(buf))
	fmt.Fprintf(s.out, "hearing %s's notes from %s to %s on the recorded notes in %s; hear stop ends it\n", name, clock(from), clock(to), dir)
	return nil
}

func isDir(p string) bool {
	info, err := os.Stat(p)
	return err == nil && info.IsDir()
}
