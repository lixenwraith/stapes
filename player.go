package stapes

import (
	"bytes"
	"cmp"
	"errors"
	"fmt"
	"maps"
	"math"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/lixenwraith/audio"
)

// player is what hear plays, on the engine's deck: the sounds of a rip, or of a
// recording opened with none, on the recording's own clock. The deck keeps the
// time; what is set here holds from one sound to the next.
type player struct {
	name    string   // the rip's, or the path a recording was opened at; "" before any
	of      *ripped  // whose sounds the deck holds
	holds   []string // which, in the deck's order
	what    string   // which is heard
	beside  string   // what both sets beside the recording
	balance float64  // of both, from -1, the recording alone, to 1
	level   float64
	speed   float64
	loop    [2]float64 // the seconds it plays round, equal where it plays on
	band    [2]float64 // the hertz it is heard between, 0 and 0 for all of it
	end     float64    // the second it stops at, 0 for the sound's own end
	dir     string     // the folder of recorded notes asked for by name
}

// The sounds hear plays, by its words. Both is the recording with the one heard
// last beside it.
const (
	hearsRecording = "recording"
	hearsNotes     = "notes"
	hearsSong      = "song"
	hearsBoth      = "both"
)

// heardSound is a sound of a rip as hear makes it: what it is made of, so that it is
// made again once that is another, and the making
type heardSound struct {
	of   func(s *Session, name string, rp *ripped, dir string) string
	make func(s *Session, name string, rp *ripped, dir string) (madeSound, error)
}

var heardSounds map[string]heardSound

// soundOf is how a sound of a rip is made, by its word: a cut's own before the table's
func (rp *ripped) soundOf(kind string) (heardSound, bool) {
	if i := rp.takeAt(kind); i >= 0 {
		t := &rp.takes[i]
		return heardSound{func(s *Session, _ string, rp *ripped, _ string) string { return s.takeState(rp, t) },
			func(s *Session, _ string, rp *ripped, _ string) (madeSound, error) {
				return s.takeSound(rp, t, s.takeState(rp, t))
			}}, true
	}
	h, ok := heardSounds[kind]
	return h, ok && (kind != hearsRecording || len(rp.takes) == 0)
}

// init, not a literal: a sound's making reads the table of verbs, which reads this
func init() {
	heardSounds = map[string]heardSound{
		hearsRecording: {func(*Session, string, *ripped, string) string { return "" }, (*Session).recordingSound},
		hearsNotes:     {(*Session).notesState, (*Session).notesSound},
		hearsSong:      {(*Session).songState, (*Session).songSound},
	}
}

// madeSound is a sound made for the deck, and what it was made of
type madeSound struct {
	of     string
	sound  audio.DeckSound
	tracks []string          // the line or the drum each track is, "" for a whole sound
	plays  map[string]string // of the notes, what each plays on
	says   []string          // what is said of the making, once
}

func (s *Session) sayMade(m madeSound) {
	for _, l := range m.says {
		fmt.Fprintln(s.out, l)
	}
}

func frameAt(sec float64) int { return int(math.Round(sec * audio.AudioSampleRate)) }

// heardAs is the rip of a name, or the recording opened at that path; nil for neither
func (s *Session) heardAs(name string) *ripped {
	if rp := s.rips[name]; rp != nil {
		return rp
	}
	if rp := s.opened[name]; rp != nil {
		return rp
	}
	return s.pictureNamed(name)
}

// heardName is the name a rip, a recording opened or the notes laid on one are kept by: a
// path by the whole of it
func (s *Session) heardName(name string) string {
	if at, err := filepath.Abs(s.path(name)); s.rips[name] == nil && err == nil && s.opened[at] != nil {
		return at
	}
	return name
}

// openSound is a recording's file read to be heard, with no rip of it: a rip of no
// note on a beat a second, so that the view of one shows it, kept until it is closed
func (s *Session) openSound(file string) (string, *ripped, error) {
	at, err := filepath.Abs(s.path(file))
	if err != nil {
		return "", nil, err
	}
	if rp := s.opened[at]; rp != nil {
		return at, rp, nil
	}
	rec, err := s.readRecording(at)
	if err != nil {
		return "", nil, stoppedAs("hear", err, "what sounds plays on")
	}
	if s.opened == nil {
		s.opened = map[string]*ripped{}
	}
	s.opened[at] = rec.rip(at)
	return at, s.opened[at], nil
}

// rip is a recording as a rip of no note, on a beat a second
func (r *recording) rip(file string) *ripped {
	rp := &ripped{x: r.x, rate: r.rate, channels: r.channels, sum: r.sum, by: r.by, file: file, plain: true}
	rp.rip = &audio.Rip{BPM: 60, Meter: audio.Meter{Num: 4, Den: 4}}
	for t := range int(rp.seconds()) + 2 {
		rp.rip.Beats = append(rp.rip.Beats, float64(t))
	}
	return rp
}

// hearWaits is whether a hear makes something first that takes a while: a recording
// decoded or long, a rip's notes, or its song as it stands now
func (s *Session) hearWaits(a []string) bool {
	name, w, err := s.readHear(a)
	if err != nil || w.does != nil {
		return false
	}
	rp := s.heardAs(name)
	if rp == nil {
		_, _, sec, _, err := soundForm(s.stopCtx(), name)
		return isSound(name) && (decoded(name) || err == nil && sec > longSound)
	}
	for _, k := range s.heardOf(rp, w.what) {
		m, made := rp.made[k]
		h, _ := rp.soundOf(k)
		if made && m.of == h.of(s, name, rp, s.notesFolder(w.dir)) {
			continue
		}
		if k != hearsRecording || (decoded(rp.file) || rp.seconds() > longSound) && s.madeBeside(rp, k).tracks == nil {
			return true
		}
	}
	return false
}

// longSound is the seconds of a recording past which reading it is felt
const longSound = 60

// heardOf are the sounds what names of a rip, the recording before what is beside it
func (s *Session) heardOf(rp *ripped, what string) []string {
	if !rp.mixes(what) {
		return []string{what}
	}
	return []string{rp.base(), s.besideIn(rp)}
}

// besideIn is the sound that both sets beside a rip's recording: its notes, or its song
// where that was heard last and it can have one
func (s *Session) besideIn(rp *ripped) string {
	if rp.given != nil {
		return hearsNotes
	}
	return cmp.Or(s.heard.beside, hearsNotes)
}

// hearWords is a hear as read: what is heard and from when, or what else it does
type hearWords struct {
	what     string
	from, to float64 // from under 0 is where the clock stands
	dir      string
	does     func() error
}

// readHear reads what follows hear, the rip's name or the recording's whole path first
func (s *Session) readHear(a []string) (name string, w hearWords, err error) {
	usage := fmt.Errorf("usage: %s", commands["hear"].usage)
	if c, ok := hearDoes[a[0]]; ok && s.rips[a[0]] == nil {
		vals := make([]float64, len(a)-1)
		for i, v := range a[1:] {
			if vals[i], err = strconv.ParseFloat(v, 64); err != nil || math.IsNaN(vals[i]) || math.IsInf(vals[i], 0) {
				if !(c.off && v == "off" && len(a) == 2) {
					return "", w, fmt.Errorf("%s %q: want a number", a[0], v)
				}
				vals = nil
			}
		}
		if len(vals) != c.takes && !(c.off && vals == nil) {
			return "", w, usage
		}
		w.does = func() error { return c.do(s, vals) }
		return "", w, nil
	}
	name, w.from = s.heardName(a[0]), -1
	rest := a[1:]
	if isSound(name) && s.heardAs(name) == nil {
		if name, err = filepath.Abs(s.path(name)); err != nil {
			return "", w, err
		}
	}
	rp := s.heardAs(name)
	of := cmp.Or(rp, &ripped{})
	switch _, sound := of.soundOf(cmp.Or(slices.Concat(rest, []string{""})[0])); {
	case len(rest) > 0 && (sound || rest[0] == hearsBoth):
		w.what, rest = rest[0], rest[1:]
	case len(rest) > 0 && rest[0] == hearsRecording: // a cut's first
		w.what, rest = of.base(), rest[1:]
	case len(rest)%2 != 0 && len(of.takes) > 0:
		return "", w, fmt.Errorf("%q: want %s, notes or both", rest[0], strings.Join(of.takeNames(), ", "))
	case len(rest)%2 != 0:
		return "", w, fmt.Errorf("%q: want recording, song, notes or both", rest[0])
	}
	if w.what == "" {
		w.what = of.base()
		switch {
		case s.heard.name == name && s.heard.what != "":
			w.what = s.heard.what
		case rp != nil && rp.x == nil:
			w.what = hearsNotes
		}
	}
	if len(rest)%2 != 0 {
		return "", w, usage
	}
	for ; len(rest) > 0; rest = rest[2:] {
		switch rest[0] {
		case "from", "to":
			f, err := strconv.ParseFloat(rest[1], 64)
			if err != nil || !(f >= 0) || math.IsInf(f, 1) {
				return "", w, fmt.Errorf("%s %q: want seconds, 0 or more", rest[0], rest[1])
			}
			if rest[0] == "to" {
				w.to = f
			} else {
				w.from = f
			}
		case "sampled":
			if w.what != hearsNotes && w.what != hearsBoth {
				return "", w, fmt.Errorf("sampled names the recorded notes a transcript plays on; hear %s %s plays no notes", a[0], w.what)
			}
			w.dir = rest[1]
		default:
			return "", w, usage
		}
	}
	if rp == nil && !isSound(name) {
		return "", w, fmt.Errorf("%q: nothing ripped under that name this session (rip first)", name)
	}
	return name, w, nil
}

// hearDoes is what hear does to what sounds, by its word: the numbers it takes, whether
// off stands in their place, given as none, and the doing
var hearDoes = map[string]struct {
	takes int
	off   bool
	do    func(s *Session, v []float64) error
}{
	"stop": {0, false, func(s *Session, _ []float64) error {
		s.stopHearing()
		fmt.Fprintln(s.out, "hear: stopped")
		return nil
	}},
	"on": {0, false, func(s *Session, _ []float64) error {
		if s.heard.of == nil {
			return errors.New("nothing was heard to go on with: hear <name> plays a rip or a recording")
		}
		at := s.heardAt()
		s.stopHearing()
		s.eng.Deck().Play()
		fmt.Fprintf(s.out, "hearing goes on at %s\n", stamp(at))
		return nil
	}},
	"at": {1, false, func(s *Session, v []float64) error {
		if s.heard.of == nil || v[0] < 0 {
			return errors.New("hear at takes a second of what was heard last")
		}
		s.eng.Deck().Seek(frameAt(v[0]))
		return nil
	}},
	"speed": {1, false, func(s *Session, v []float64) error {
		if v[0] < audio.MinDeckSpeed || v[0] > 1 {
			return fmt.Errorf("speed %g: want %g to 1", v[0], audio.MinDeckSpeed)
		}
		s.heard.speed = v[0]
		s.eng.Deck().SetSpeed(v[0])
		s.readyTakes()
		fmt.Fprintf(s.out, "heard at %s, the pitch kept\n", speedWords(v[0]))
		return nil
	}},
	"loop": {2, true, func(s *Session, v []float64) error {
		if v == nil {
			s.heard.loop = [2]float64{}
			s.eng.Deck().SetLoop(0, 0)
			fmt.Fprintln(s.out, "plays on: no loop")
			return nil
		}
		if s.heard.of == nil {
			return errors.New("nothing was heard to loop: hear <name> plays a rip or a recording")
		}
		a, b := max(v[0], 0), min(v[1], s.heard.of.seconds())
		if b-a < minLoop {
			return fmt.Errorf("loop %g to %g: want %g s of it or more", v[0], v[1], minLoop)
		}
		s.heard.loop = [2]float64{a, b}
		s.eng.Deck().SetLoop(frameAt(a), frameAt(b))
		if at := s.heardAt(); at < a || at >= b { // what is not in it goes to it
			s.eng.Deck().Seek(frameAt(a))
		}
		fmt.Fprintf(s.out, "loops %s to %s\n", stamp(a), stamp(b))
		return nil
	}},
	"band": {2, true, func(s *Session, v []float64) error {
		if v == nil {
			s.heard.band = [2]float64{}
			s.eng.Deck().SetBand(0, 0)
			fmt.Fprintln(s.out, "heard whole: no band")
			return nil
		}
		if !(v[0] >= 0 && v[1] > v[0] && v[1] <= audio.AudioSampleRate/2) {
			return fmt.Errorf("band %g to %g: want hertz, from under to over, %d at the most", v[0], v[1], audio.AudioSampleRate/2)
		}
		s.heard.band = [2]float64{v[0], v[1]}
		s.eng.Deck().SetBand(v[0], v[1])
		fmt.Fprintf(s.out, "heard from %s to %s alone\n", hertz(v[0]), hertz(v[1]))
		return nil
	}},
	"level": {1, false, func(s *Session, v []float64) error {
		if v[0] < 0 || v[0] > mostLevel {
			return fmt.Errorf("level %g: want 0 to %g", v[0], mostLevel)
		}
		s.heard.level = v[0]
		s.eng.Deck().SetVolume(v[0])
		fmt.Fprintf(s.out, "heard at %s\n", levelWords(v[0]))
		return nil
	}},
	"balance": {1, false, func(s *Session, v []float64) error {
		if v[0] < -1 || v[0] > 1 {
			return fmt.Errorf("balance %g: want -1, the recording alone, to 1, what is beside it alone", v[0])
		}
		s.heard.balance = v[0]
		s.setLevels()
		fmt.Fprintf(s.out, "balance: %s\n", s.balanceWords())
		return nil
	}},
}

// minLoop is the least hear loops, in seconds, and mostLevel the loudest it plays
const (
	minLoop   = 0.02
	mostLevel = 4.0
)

func speedWords(v float64) string {
	switch v {
	case 1:
		return "its own speed"
	case 0.5:
		return "1/2 speed"
	case 0.25:
		return "1/4 speed"
	case 0.125:
		return "1/8 speed"
	}
	return fmt.Sprintf("%.3g of its speed", v)
}

func levelWords(v float64) string {
	if v == 0 {
		return "no level: silent"
	}
	return fmt.Sprintf("%+.0f dB", 20*math.Log10(v))
}

// balanceWords says how loud the two of both are
func (s *Session) balanceWords() string {
	a, b := s.bothLevels()
	return fmt.Sprintf("the recording %.0f%%, the %s %.0f%%", 100*a, cmp.Or(s.heard.beside, hearsNotes), 100*b)
}

func (s *Session) bothLevels() (recording, beside float64) {
	return min(1-s.heard.balance, 1), min(1+s.heard.balance, 1)
}

// cmdHear plays a rip or a recording, the sounds of it on one clock: another sound
// asked for goes on at the moment the last had reached. Everything is made and
// checked before anything stops, so a refused hear leaves what sounds sounding.
func cmdHear(s *Session, a []string) error {
	name, w, err := s.readHear(a)
	if err != nil {
		return err
	}
	if w.does != nil {
		return w.does()
	}
	rp := s.heardAs(name)
	if rp == nil {
		if name, rp, err = s.openSound(name); err != nil {
			return err
		}
	}
	return s.hearOn(name, rp, w)
}

// hearOn plays a sound of rp's in the place of what sounds, from a second or from
// where the clock of the same recording stands
func (s *Session) hearOn(name string, rp *ripped, w hearWords) error {
	p := &s.heard
	switch end := rp.seconds(); {
	case w.from >= end:
		return fmt.Errorf("from %s: past %s's end at %s", clock(w.from), recordingWord(name), clock(end))
	case w.to != 0 && w.to <= max(w.from, 0):
		return fmt.Errorf("to %s: not after from %s", clock(w.to), clock(max(w.from, 0)))
	case s.startErr != nil:
		return fmt.Errorf("no audio device to hear %s on: %v", recordingWord(name), s.startErr)
	case s.eng.IsSfxMuted():
		return fmt.Errorf("hear %s: sfx is muted, which a recording and its notes are heard under: mute none first", recordingWord(name))
	}
	if !rp.recalled {
		s.recall(name, rp)
	}
	kinds := s.heardOf(rp, w.what)
	for _, k := range kinds {
		if err := s.makeSound(name, rp, k, w.dir); err != nil {
			return stoppedAs("hear", err, "none of the "+k+" played, and what sounds plays on")
		}
	}
	same := p.of != nil && sameRecording(p.of, rp)
	at := s.heardAt()
	switch {
	case w.from >= 0:
		at = w.from
	case !same || at >= rp.seconds():
		at = 0
	}
	if !same {
		p.loop = [2]float64{}
	}
	if rp.mixes(w.what) || rp.takeAt(w.what) < 0 && w.what != hearsRecording {
		p.beside = kinds[len(kinds)-1]
	}
	rp.show(rp.takeAt(w.what))
	playing := s.eng.Deck().State().Playing
	if !playing || !same {
		s.stopHearing()
	}
	p.name, p.of, p.what, p.end, p.dir = name, rp, w.what, w.to, w.dir
	s.loadDeck()
	if w.from >= 0 || !same || !playing {
		s.eng.Deck().Seek(frameAt(at))
	}
	s.eng.Deck().Play()
	s.sayHearing(name, rp, w, at)
	return nil
}

// sameRecording is whether two rips are of one recording, whose clock they share
func sameRecording(a, b *ripped) bool {
	return a == b || a.x != nil && b.x != nil && a.rate == b.rate && len(a.x) == len(b.x) && (a.sum == b.sum || &a.x[0] == &b.x[0])
}

// recordingWord is a rip's name, or the file's of a recording opened with none
func recordingWord(name string) string { return filepath.Base(name) }

func (s *Session) sayHearing(name string, rp *ripped, w hearWords, at float64) {
	what := w.what
	if rp.mixes(what) {
		what = rp.base() + " and " + s.heard.beside
	}
	if s.eng.Deck().State().Speed != 1 {
		what += " at " + speedWords(s.heard.speed)
	}
	end := rp.seconds()
	if w.to != 0 {
		end = min(end, w.to)
	}
	fmt.Fprintf(s.out, "hearing %s's %s from %s, %s of it; hear stop ends it\n", recordingWord(name), what, clock(at), clock(end-at))
}

// loadDeck gives the deck every sound made of the rip in hand, so that a switch
// between them is a level's and the moment is kept
func (s *Session) loadDeck() {
	p := &s.heard
	var sounds []audio.DeckSound
	p.holds = p.holds[:0]
	for _, k := range slices.Sorted(maps.Keys(p.of.made)) {
		p.holds, sounds = append(p.holds, k), append(sounds, p.of.made[k].sound)
	}
	end := p.of.seconds()
	if p.end > 0 {
		end = min(end, p.end)
	}
	levels := s.soundLevels()
	for i := range sounds {
		sounds[i].Level = levels[i]
	}
	d := s.eng.Deck()
	if st := d.State(); st.Length == frameAt(end) && s.loaded == p.of && slices.Equal(s.loadedOf, s.madeOfs(p.of)) {
		s.setLevels()
	} else {
		d.Load(frameAt(end), sounds...)
		s.loaded, s.loadedOf = p.of, s.madeOfs(p.of)
	}
	s.setChannels()
	d.SetSpeed(p.speed)
	d.SetVolume(p.level)
	d.SetLoop(frameAt(p.loop[0]), frameAt(p.loop[1]))
}

// madeOfs is what each sound made of a rip was made of, which tells one deck from another
func (s *Session) madeOfs(rp *ripped) (of []string) {
	for _, k := range slices.Sorted(maps.Keys(rp.made)) {
		of = append(of, k+" "+rp.made[k].of)
	}
	return of
}

// soundLevels is how loud each sound the deck holds is, by what is heard
func (s *Session) soundLevels() []float64 {
	p := &s.heard
	out := make([]float64, len(p.holds))
	for i, k := range p.holds {
		switch {
		case p.of.mixes(p.what) && k == p.of.base():
			out[i], _ = s.bothLevels()
		case p.of.mixes(p.what) && k == p.beside:
			_, out[i] = s.bothLevels()
		case p.what == k:
			out[i] = 1
		}
	}
	return out
}

func (s *Session) setLevels() {
	for i, v := range s.soundLevels() {
		s.eng.Deck().SetLevel(i, v)
	}
}

// heardAt is the second that sounds, or that hear on goes on from
func (s *Session) heardAt() float64 {
	return float64(s.eng.Deck().State().Frame) / audio.AudioSampleRate
}

// hears is whether the deck plays, and of a rip or a recording by its name
func (s *Session) hears(name string) bool {
	return s.heard.of != nil && s.heard.name == name && s.eng.Deck().State().Playing
}

// closeSound lets go of a recording opened, and of the deck where it holds it
func (s *Session) closeSound(name string) {
	if s.heard.name == name {
		s.stopHearing()
		s.heard.name, s.heard.of, s.heard.what = "", nil, ""
		s.eng.Deck().Load(0)
		s.loaded = nil
	}
	delete(s.opened, name)
}

// makeSound makes one sound of a rip for the deck where it is not made, or was made
// of what is no more
func (s *Session) makeSound(name string, rp *ripped, kind, dir string) error {
	h, _ := rp.soundOf(kind)
	if kind == hearsNotes {
		dir = s.notesFolder(dir)
	}
	of := h.of(s, name, rp, dir)
	if m, ok := rp.made[kind]; ok && m.of == of {
		return nil
	}
	m := s.madeBeside(rp, kind)
	if m.sound.Tracks == nil {
		var err error
		if m, err = h.make(s, name, rp, dir); err != nil {
			return err
		}
	}
	if rp.made == nil {
		rp.made = map[string]madeSound{}
	}
	m.of = of
	rp.made[kind] = m
	s.sayMade(m)
	return nil
}

// madeBeside is the recording as it was made for another rip of it, none of its own
func (s *Session) madeBeside(rp *ripped, kind string) madeSound {
	if kind != hearsRecording || rp.x == nil {
		return madeSound{}
	}
	for _, of := range []map[string]*ripped{s.rips, s.opened} {
		for _, o := range of {
			if m, ok := o.made[kind]; ok && sameRecording(o, rp) {
				return m
			}
		}
	}
	return madeSound{}
}

// oneTrack is a sound of one track of one clip, from a second on
func oneTrack(at float64, left, right []float32) madeSound {
	return madeSound{tracks: []string{""}, sound: audio.DeckSound{Tracks: []audio.DeckTrack{{Level: 1, Clips: []audio.Clip{{At: frameAt(at), Left: left, Right: right, Gain: 1}}}}}}
}

// recordingSound is a recording in the channels its file holds, two at the most, at
// the engine's rate: the rip's own samples where it holds one, else the file read
// again while it is the one ripped
func (s *Session) recordingSound(name string, rp *ripped, _ string) (madeSound, error) {
	if rp.x == nil {
		return madeSound{}, fmt.Errorf("%w; song or notes play it", errScore(rp))
	}
	ears := [][]float64{rp.x}
	if rp.channels == 2 {
		if sum, err := sumOf(s.path(rp.file)); err != nil || sum != rp.sum {
			fmt.Fprintf(s.out, "%s is no longer the file that was read: it plays as the one channel in hand\n", rp.file)
		} else if data, _, err := soundWAV(s.stopCtx(), s.path(rp.file)); err != nil {
			return madeSound{}, err
		} else if two, _, err := splitWAV(data); err == nil && len(two) == 2 {
			ears = two
		}
	}
	out := make([][]float32, 2)
	for i, x := range ears {
		out[i] = atDeckRate(x, rp.rate)
	}
	return oneTrack(0, out[0], out[1]), nil
}

// atDeckRate is x at the engine's rate as a deck takes it, through a windowed sinc
// where its own is another: a listener judges it, where a rip hears audio.Resample's
func atDeckRate(x []float64, rate int) []float32 {
	const sr = audio.AudioSampleRate
	if rate == sr {
		out := make([]float32, len(x))
		for i, v := range x {
			out[i] = float32(v)
		}
		return out
	}
	step := float64(rate) / sr
	sinc := sincTable(0.45 / max(step, 1))
	out := make([]float32, int(float64(len(x))/step))
	const part = 1 << 16
	var wg sync.WaitGroup
	turn := make(chan struct{}, runtime.GOMAXPROCS(0))
	for from := 0; from < len(out); from += part {
		wg.Add(1)
		turn <- struct{}{}
		go func() {
			defer func() { <-turn; wg.Done() }()
			for i := from; i < min(from+part, len(out)); i++ {
				out[i] = float32(sinc.at(x, float64(i)*step))
			}
		}()
	}
	wg.Wait()
	return out
}

// splitWAV is a WAV's channels apart, at its rate: audio reads the samples as one
// channel's once the header says one, and they are dealt out by its count
func splitWAV(data []byte) ([][]float64, int, error) {
	n, at := wavChannels(data)
	if n < 1 {
		return nil, 0, errors.New("no channels")
	}
	one := slices.Clone(data)
	one[at], one[at+1] = 1, 0
	x, rate, err := audio.ReadWAV(bytes.NewReader(one))
	if err != nil {
		return nil, 0, err
	}
	out := make([][]float64, n)
	for c := range out {
		out[c] = make([]float64, len(x)/n)
		for i := range out[c] {
			out[c][i] = x[i*n+c]
		}
	}
	return out, rate, nil
}

// notesFolder is the folder of recorded notes a transcript is heard on: the one
// named, else the root's; "" with no root
func (s *Session) notesFolder(dir string) string {
	if dir != "" {
		return s.path(dir)
	}
	if t := s.files.ripTarget; t != "" {
		return filepath.Join(filepath.Dir(t), "sampled")
	}
	return ""
}

// notesState is what a rip's notes play on: the folder, and what its channels name, a
// voice or a sound by how the documents hold it
func (s *Session) notesState(_ string, rp *ripped, dir string) string {
	of := dir
	if rp.picture > 0 { // another sound's of the cut
		of += fmt.Sprintf(" %d", rp.picture)
	}
	for _, line := range slices.Sorted(maps.Keys(rp.mix)) {
		if on := rp.mix[line].Plays; on != "" {
			of += fmt.Sprintf(" %s=%s %s", line, on, s.entrySum(on))
		}
	}
	return of
}

// notesSound is a rip's transcript, a track a line and a drum, on the recorded notes in
// dir where it is there, else on stapes' own voices, which it says
func (s *Session) notesSound(name string, rp *ripped, dir string) (madeSound, error) {
	var set *sampleSet
	if s.notesFolder("") != dir && !isDir(dir) { // a folder asked for by name
		return madeSound{}, fmt.Errorf("no folder of recorded notes: %s is not there", dir)
	}
	if isDir(dir) {
		var err error
		if set, err = loadSampleSet(dir); err != nil {
			return madeSound{}, err
		}
	}
	sound, tracks, plays, err := s.noteTracks(name, rp, set)
	if err != nil {
		return madeSound{}, err
	}
	switch {
	case dir == "":
		fmt.Fprintf(s.out, "%s's notes play on stapes' own voices: no root holds recorded notes\n", name)
	case set == nil:
		fmt.Fprintf(s.out, "%s's notes play on stapes' own voices: no recorded notes in %s\n", name, dir)
	}
	return madeSound{sound: sound, tracks: tracks, plays: plays}, nil
}

// songState is a rip's song as the documents hold it, with what its patterns play on
func (s *Session) songState(name string, _ *ripped, _ string) string {
	var of strings.Builder
	d, ok := s.songs.get(name)
	if !ok {
		return ""
	}
	of.WriteString(s.entrySum(name))
	seen := map[string]bool{}
	add := func(n string) {
		if !seen[n] {
			seen[n] = true
			of.WriteString(" " + s.entrySum(n))
		}
	}
	for _, drum := range slices.Sorted(maps.Keys(d.Kit)) {
		add(d.Kit[drum])
	}
	for i := range d.Bars {
		for _, n := range d.Patterns(i) {
			if add(n); s.patternDef(n) != nil {
				for _, t := range s.patternDef(n).Track {
					add(t.Instr)
				}
			}
		}
	}
	return of.String()
}

// songSound is the song made of a rip as it renders, a track a line and a drum, its
// first bar on the rip's
func (s *Session) songSound(name string, rp *ripped, _ string) (madeSound, error) {
	d, ok := s.songs.get(name)
	if !ok || !rp.compress {
		return madeSound{}, fmt.Errorf("%q: no song made of this rip (compress %s makes one)", name, name)
	}
	at := 0.0
	if len(rp.rip.Beats) > 0 {
		at = rp.rip.Beats[0]
	}
	sound, tracks, err := s.songTracks(name, rp, d, at)
	return madeSound{sound: sound, tracks: tracks}, err
}
