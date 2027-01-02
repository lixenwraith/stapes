package stapes

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/csv"
	"encoding/gob"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/audio/ripmodels"
	"github.com/lixenwraith/genetic"
)

// tuneOptions sizes a search: the loops rendered and their bars, the generations
// run over a pool of candidates, the seed every draw follows, and whether the
// loops are augmented, a room, a mix and random voices behind each
type tuneOptions struct {
	loops, bars, generations, pool int
	seed                           uint64
	aug                            bool
	glide                          bool           // a share of the arranged notes bend into the next or scoop, and of the voices sway
	meters                         bool           // the loops in 2/4 to 12/8 by corpusMeters' shares, and three in ten starting part-way into a bar
	overlaps                       float64        // the share of the loops of single notes overlapping and no beat; none at 0
	kits                           bool           // an arranged loop's drums play a kit drawn from the struck genome (kit.go)
	pass                           int            // the pieces of a kit a render plays at once, kitPass where 0
	steady                         bool           // the arranged loops keep their tempo and start on a bar line, as a rip's score asks
	nowav                          bool           // an export keeps the frames and the labels only
	codec                          bool           // a third of the loops go through a lossy codec and back
	labels                         bool           // an export writes each loop's label over the one on disk and renders no loop
	unheard                        bool           // a loop of two sections keeps its sections as drawn, neither heard nor raised (drawLoop)
	tempos                         []int          // the tempos the loops cycle through; tuneTempos when nil, a corpus's corpusTempos
	part, parts                    int            // an export renders the loops i%parts == part; all when parts is 0
	skip                           func(int) bool // the loops drawn but not rendered
	samples                        *sampleSet     // recorded notes some tonal parts play on; none when nil
	guard                          float64        // the F1 a set tune truth tries may take from any condition's before it is refused
	frames                         string         // where tune truth keeps each recording's frames between runs; "" hears them every run
	half                           string         // frames kept through a pair that shares one of the models, whose half is taken from there; "" for none
	hold                           float64        // the GB of its recordings' samples and frames tune truth holds between rips
	weigh                          []string       // the readings tune truth weighs beside the F1s and the bars, by their words
	genes                          []string       // the genes tune truth may move, by their keys in rip.toml; all it knows where nil
}

// tuneLoop is one loop, rendered unless an export writes labels alone: what
// made it, its label, the rip a perfect listener makes of one that starts on a
// bar line, and the voices its tonal parts were played with
type tuneLoop struct {
	audio    []float64
	want     *audio.Rip
	label    corpusLoop
	texture  string // the parts an arranged loop plays, or overlap
	bpm      int
	meter    audio.Meter
	root     int
	scale    audio.ScaleID
	voices   map[string]*audio.VoiceDef
	families map[string]int // each voice's family, an index into audio.RipFamilies
	tuning   float64        // cents off A440 the loop was rendered at
	tonal    int            // its tonal parts
	sampled  int            // those played on recorded notes
	raised   float64        // the dB its softer section was raised by (drawLoop)
}

// tuneTempos are the tempos a bench's loops cycle through, and any loops drawn
// with no tempos named but a corpus's
var tuneTempos = []int{96, 112, 128, 140, 156, 176}

// corpusTempos are the tempos a corpus's loops cycle through where tempos names
// none: twelve from 60 to 200 bpm, each about 11.6% over the last, the slow and
// the fast music is played at
var corpusTempos = []int{60, 67, 75, 83, 93, 104, 116, 129, 144, 161, 179, 200}

// The level a loop is laid at: its loudest half second's RMS drawn evenly
// between loopQuiet and loopLoud dBFS, its peak held at loopPeak
const (
	loopQuiet  = -32.0
	loopLoud   = -14.0
	loopPeak   = -1.0
	loopWindow = 0.5 // seconds a loop's level is measured over, its loudest window
)

func cmdTune(s *Session, a []string) error {
	o := tuneOptions{loops: 12, bars: 4, generations: 8, pool: 16, seed: 1, guard: 0.01, hold: 2}
	generations := func(w string) error {
		n, err := strconv.Atoi(w)
		if err != nil || n < 0 || n > 200 {
			return fmt.Errorf("generations %q: want 0 to 200, 0 to read the current parameters and search nothing", w)
		}
		o.generations = n
		return nil
	}
	usage := errors.New("want tune [pool] [generations] truth <list> [guard <x>] [frames <dir> [half <dir>]] [hold <GB>] [weigh <reading,...>] [genes <gene,...>]")
	if i := slices.Index(a, "truth"); i >= 0 {
		if i > 2 || i+1 >= len(a) {
			return usage
		}
		for w := a[i+2:]; len(w) > 0; {
			switch {
			case len(w) > 1 && w[0] == "guard":
				g, err := strconv.ParseFloat(w[1], 64)
				if err != nil || !(g >= 0 && g <= 1) {
					return fmt.Errorf("guard %q: want 0 to 1, the F1 a set may take from a condition", w[1])
				}
				o.guard, w = g, w[2:]
			case len(w) > 1 && w[0] == "frames":
				o.frames, w = s.path(w[1]), w[2:]
			case len(w) > 1 && w[0] == "half" && o.frames != "":
				o.half, w = s.path(w[1]), w[2:]
			case len(w) > 1 && w[0] == "hold":
				g, err := strconv.ParseFloat(w[1], 64)
				if err != nil || !(g >= 0 && g <= 1024) {
					return fmt.Errorf("hold %q: want 0 to 1024, the GB a search holds of its recordings between rips", w[1])
				}
				o.hold, w = g, w[2:]
			case len(w) > 1 && w[0] == "weigh":
				for _, r := range strings.Split(w[1], ",") {
					if !slices.Contains(readingWords(), r) {
						return fmt.Errorf("weigh %q: want readings among %s, by commas", r, strings.Join(readingWords(), ", "))
					}
					o.weigh = append(o.weigh, r)
				}
				w = w[2:]
			case len(w) > 1 && w[0] == "genes":
				g, err := parseGenes(w[1])
				if err != nil {
					return err
				}
				o.genes, w = g, w[2:]
			default:
				return usage
			}
		}
		if i > 0 {
			n, err := strconv.Atoi(a[0])
			if err != nil || n < 2 || n > 256 {
				return fmt.Errorf("pool %q: want 2 to 256", a[0])
			}
			o.pool = n
		}
		if i > 1 {
			if err := generations(a[1]); err != nil {
				return err
			}
		}
		if s.frontEnd == nil {
			return fmt.Errorf("tune truth tunes the models' decoders, and no %s is loaded", frameFile)
		}
		return stoppedAs("tune", s.tuneTruth(o, s.path(a[i+1]), "", s.frontEnd), "the parameters stay as they were")
	}
	return fmt.Errorf("tune needs truth <list>: it tunes the models' decoders on recordings and their truths (%w)", usage)
}

// corpus renders the loops, each with its expected rip, all held at once: what
// a search over them wants
func (s *Session) corpus(o tuneOptions) ([]tuneLoop, error) {
	loops := make([]tuneLoop, 0, o.loops)
	err := s.eachLoop(o, func(_ int, l tuneLoop) error {
		loops = append(loops, l)
		return nil
	})
	return loops, err
}

// eachLoop makes the corpus's loops one at a time to visit, so an export of
// thousands holds one in memory: each arranged over the tempos, or single notes
// overlapping. A loop draws from streams of its own, a word's apart, so a loop
// a word leaves alone is the same with it and without, and so is one after a
// loop left out.
func (s *Session) eachLoop(o tuneOptions, visit func(int, tuneLoop) error) error {
	if o.kits {
		defer s.eng.SetKit(s.kit) // the transport's, which every kit's passes bound over
	}
	for i := range o.loops {
		if o.skip != nil && o.skip(i) {
			continue
		}
		m, srng, raised, err := s.drawLoop(o, i)
		if err != nil {
			return err
		}
		l, err := s.play(o, i, m, srng, nil)
		if err != nil {
			return err
		}
		l.raised = raised
		if err := visit(i, l); err != nil {
			return err
		}
	}
	return nil
}

// drawLoop draws loop i, arranged at its tempo or single notes overlapping, and
// the stream its recorded parts' levels come from. A loop of two sections is
// heard (heardUnder) and, where its softer section lies past sectionGap from
// the other, drawn again with it raised, every other draw as it was: raised dB
func (s *Session) drawLoop(o tuneOptions, i int) (*music, *rand.Rand, float64, error) {
	tempos := tuneTempos
	if len(o.tempos) > 0 {
		tempos = o.tempos
	}
	bpm := tempos[i%len(tempos)]
	stream := func(salt uint64) *rand.Rand { return rand.New(rand.NewPCG(o.seed^salt, uint64(i)+1)) }
	bars, sec := o.bars, sections{}
	if !o.steady {
		bars, sec = drawSections(stream(0x73656374), o.bars)
	}
	draw := func(sc sections) (*music, *rand.Rand, error) {
		var srng *rand.Rand
		if o.samples != nil {
			srng = stream(0x3c3c3c3c)
		}
		orng := stream(0x6f766572)
		a := newArranger(stream(0x5a5a5a5a), stream(0x3e7e3e7e), bars, bpm, o.meters, !o.steady)
		a.sections = sc
		if o.overlaps > 0 && orng.Float64() < o.overlaps {
			m, err := s.overlap(orng, o.samples)
			return m, srng, err
		}
		var glrng, krng *rand.Rand
		if o.glide {
			glrng = stream(0x676c6964)
		}
		if o.kits {
			krng = stream(kitSalt)
		}
		m, err := s.arrange(a, o.samples, srng, glrng, krng, o.steady)
		return m, srng, err
	}
	m, srng, err := draw(sec)
	if err != nil || m.split == 0 || o.unheard {
		return m, srng, 0, err
	}
	// the under heard nearest level, and the unders heard past level and short of it
	drawn, best, near := sec.under, sec.under, math.Inf(1)
	lo, hi := math.Inf(-1), math.Inf(1)
	for range 6 { // a hearing a raise, the drawn loop's and five more at the most: held notes slow a few
		gap, err := s.heardUnder(o, i, m, srng)
		if err != nil {
			return nil, nil, 0, err
		}
		if math.Abs(gap) < near {
			best, near = sec.under, math.Abs(gap)
		}
		if gap <= sectionGap && (gap >= -sectionGap || sec.under == drawn) {
			break
		}
		if gap > 0 {
			hi = sec.under
		} else {
			lo = sec.under
		}
		// a drum's louder layer can step past level either way: a step out of the bracket halves it
		next := sec.under - (gap - sectionAim)
		if next <= lo || next >= hi {
			next = (lo + hi) / 2
		}
		sec.under = min(next, drawn)
		if m, srng, err = draw(sec); err != nil {
			return nil, nil, 0, err
		}
	}
	sec.under = best
	m, srng, err = draw(sec) // a hearing draws from the loop's streams: they are drawn afresh
	return m, srng, drawn - sec.under, err
}

// heardUnder is how far the softer of a loop's two sections lies under the
// other by the sound of the parts that play in both, in dB: their render, dry,
// by its mean square over each section whole. A part that comes in or leaves
// is arrangement, not level; with no part in both it is 0.
func (s *Session) heardUnder(o tuneOptions, i int, m *music, srng *rand.Rand) (float64, error) {
	if !slices.ContainsFunc(slices.Concat(m.parts[:]...), m.both) {
		return 0, nil
	}
	l, err := s.play(o, i, m, srng, m.both)
	if err != nil {
		return 0, err
	}
	cut, power := m.split-m.from, meanSquare(l.audio)
	if cut <= 0 || cut >= len(l.audio) {
		return 0, nil
	}
	first, second := power(0, cut), power(cut, len(l.audio)-cut)
	if first == 0 || second == 0 {
		return 0, nil
	}
	if m.softer {
		return 10 * math.Log10(second/first), nil
	}
	return 10 * math.Log10(first/second), nil
}

// play is a loop of m as the label tells it and, unless o writes labels
// alone, as it sounds: its tonal parts on the engine's voices, under aug
// redrawn, or on the recorded notes that speak them, in ringShare of the
// arranged loops not steady their plucked and struck notes let ring (rings),
// mixed, cut to the loop, through a room, a mix and a codec where the words
// ask, at its level. With only, it sounds the parts only admits alone, dry.
func (s *Session) play(o tuneOptions, i int, m *music, srng *rand.Rand, only func(*part) bool) (tuneLoop, error) {
	stream := func(salt uint64) *rand.Rand { return rand.New(rand.NewPCG(o.seed^salt, uint64(i)+1)) }
	events, written := m.expected()
	own := map[*part][]int{}
	for k, e := range events {
		p := m.parts[e.Slot][e.Track]
		own[p] = append(own[p], k)
	}
	notes := func(p *part) []audio.RipEvent {
		var out []audio.RipEvent
		for _, k := range own[p] {
			out = append(out, events[k])
		}
		return out
	}
	l := tuneLoop{texture: m.kind, bpm: m.heads[0].BPM, meter: m.heads[0].Meter, root: m.root, scale: m.scale}
	var instrs []audio.InstrumentType
	spans := map[audio.InstrumentType]span{}
	var textures []string
	for _, ps := range m.parts {
		for _, p := range ps {
			if !slices.Contains(textures, p.kind.name) {
				textures = append(textures, p.kind.name)
			}
			if p.instr.IsDrum() || len(own[p]) == 0 {
				continue
			}
			l.tonal++
			if p.sample != nil {
				if ok, err := o.samples.fits(p.sample, notes(p)); err != nil {
					return l, err
				} else if !ok {
					p.sample = nil // the engine's instrument drawn beside it plays it
				}
			}
			if p.sample != nil {
				l.sampled++
				continue
			}
			instrs = append(instrs, p.instr)
			sp, ok := spans[p.instr]
			for _, e := range notes(p) {
				if !ok || e.MIDI < sp.lo {
					sp.lo = e.MIDI
				}
				if !ok || e.MIDI > sp.hi {
					sp.hi = e.MIDI
				}
				if !ok || e.For < sp.shortest {
					sp.shortest = e.For
				}
				ok = true
			}
			spans[p.instr] = sp
		}
	}
	if m.kind == "arranged" {
		l.texture = strings.Join(textures, "+")
	}
	arng, sway := stream(0xa5a5a5a5), (*rand.Rand)(nil)
	if o.glide {
		sway = stream(0x73776179)
	}
	render := !o.labels || only != nil
	voices, families, restore := s.loopVoices(instrs, spans, o.aug, arng, sway, render)
	defer restore()
	l.voices, l.families = voices, families
	if o.aug {
		l.tuning = arng.Float64()*100 - 50 // a recording's pitch standard, within a quarter tone of A440
	}
	var gates map[int]int
	if m.kind == "arranged" && !o.steady && stream(0x72696e67).Float64() < ringShare {
		gates = m.rings(events, own, voices)
	}
	starts := audio.BeatStarts(m.heads)
	n := starts[len(starts)-1]
	ends, rung, held := map[int]int{}, map[int]int{}, map[stepOf]int{}
	var lines [][]float64
	cache := map[sampleKey][]float64{}
	for _, ps := range m.parts {
		for _, p := range ps {
			if p.sample == nil {
				for _, k := range own[p] {
					if g, ok := gates[k]; ok {
						e := events[k]
						rung[k], held[written[k]] = e.At+g, g/(e.For/e.Dur)
					}
				}
				continue
			}
			evs := notes(p)
			for j, k := range own[p] {
				evs[j].For = cmp.Or(gates[k], evs[j].For)
			}
			at, x, err := o.samples.play(p.sample, evs, n, l.tuning, cache, render && (only == nil || only(p)))
			if err != nil {
				return l, err
			}
			for j, k := range own[p] {
				if ends[k] = min(at[j], events[k].At+events[k].For); at[j] > ends[k] {
					rung[k] = at[j]
				}
			}
			if render { // every part's level drawn, so a part heard alone keeps its own
				g := sampledLevel * math.Pow(10, (8*srng.Float64()-4)/20)
				for j := range x {
					x[j] *= g
				}
				if x != nil {
					lines = append(lines, x)
				}
			}
		}
	}
	l.label = m.label(events, ends, rung, voices, families, l.tuning)
	if o.codec {
		l.label.Codec = drawCodec(stream(0xc0dec))
	}
	if !render { // a label holds what was drawn, and nothing of how it sounds
		return l, nil
	}
	played := m.played(held, only)
	s.eng.SetTuning(l.tuning)
	buf, err := s.renderKit(m, played, int64(i+1), cmp.Or(o.pass, kitPass))
	s.eng.SetTuning(0)
	if err != nil {
		return l, err
	}
	engine := slices.ContainsFunc(buf, func(v float64) bool { return v != 0 })
	for _, x := range lines {
		for j := range buf {
			buf[j] += x[j]
		}
	}
	buf = slices.Clip(buf[m.from:m.to])
	if only != nil {
		l.audio = buf
		return l, nil
	}
	if !engine && len(lines) > 0 {
		air(buf, stream(0x61697221))
	}
	if o.aug {
		buf = degrade(buf, arng)
	}
	if l.label.Codec != nil {
		if buf, err = codecPass(buf, audio.AudioSampleRate, *l.label.Codec); err != nil {
			return l, err
		}
	}
	level(buf, stream(0x6c65766c))
	l.audio = buf
	if m.from == 0 && m.kind != "overlap" && m.kit == nil { // a kit's strikes are no drum's hits
		l.want = audio.ExpectedRipBars(m.timeline, m.heads, m.root, m.scale, m.prog)
	}
	return l, nil
}

// sampledLevel is the RMS a recorded note's loudest window is played at under
// full velocity, near the engine's voices' own, each part 4 dB either side
const sampledLevel = 0.25

// played is the timeline the engine renders: a pattern with a part the recorded
// notes play or only leaves out, or a note let ring, is cloned under
// corpus_played_<slot>_<n>, that part's notes taken out and that note's step
// held its steps in held
func (m *music) played(held map[stepOf]int, only func(*part) bool) [][audio.MusicSlots]audio.PatternID {
	silent := func(p *part) bool { return p.sample != nil || only != nil && !only(p) }
	out := slices.Clone(m.timeline)
	rung := map[[2]int]bool{}
	for at := range held {
		rung[[2]int{at.bar, at.slot}] = true
	}
	for slot, ps := range m.parts {
		quiet := slices.ContainsFunc(ps, silent)
		clones, n := map[audio.PatternID]audio.PatternID{}, 0
		for b := range out {
			id, ringing := out[b][slot], rung[[2]int{b, slot}]
			c, ok := clones[id]
			if src := audio.GetPattern(id); (!ok || ringing) && src != nil && (quiet || ringing) {
				cp := *src
				cp.ID, cp.Name, cp.Tracks = audio.PatternSilence, fmt.Sprintf("corpus_played_%d_%d", slot, n), slices.Clone(src.Tracks)
				n++
				for t := range cp.Tracks {
					if silent(ps[t]) {
						cp.Tracks[t].Events = nil
						continue
					}
					evs, j := slices.Clone(cp.Tracks[t].Events), 0
					for e, st := range evs { // counted as ExpectedEvents counts the steps that sound
						if st.Prob > 0 && st.Prob < 1 || st.Vel <= 0 {
							continue
						}
						if d, ok := held[stepOf{b, slot, t, j}]; ok {
							evs[e].Dur = d
						}
						j++
					}
					cp.Tracks[t].Events = evs
				}
				c = audio.RegisterPattern(&cp)
				if !ringing {
					clones[id] = c
				}
			} else if !ok {
				continue
			}
			out[b][slot] = c
		}
	}
	return out
}

// label is a loop's label: each event where it sounds in the loop's frames, by
// its part and its instrument, a note with the wave and the genes it was played
// with, or the recorded instrument's family and where the recording let it go,
// and where a note let ring past its end stops sounding (rung); its beats and
// bar lines where the render puts them, and an arranged loop's chords
func (m *music) label(events []audio.RipEvent, ends, rung map[int]int, voices map[string]*audio.VoiceDef, families map[string]int, tuning float64) corpusLoop {
	frame := func(at int) int { return int(float64(at-m.from)/audio.AudioSampleRate/audio.RipFrameSec + 0.5) }
	frames := loopFrames(m.to - m.from)
	lab := corpusLoop{BPM: m.heads[0].BPM, Root: m.root, Scale: int(m.scale), Bars: m.bars, Meter: m.heads[0].Meter.Doc(), Frames: frames, Tuning: tuning, Kind: m.kind}
	if m.kind == "overlap" { // no beat, no bar and no key: as a recording's label with no beat track
		lab.BPM, lab.Root, lab.Scale, lab.Bars = 0, 0, 0, 0
	}
	for k, e := range events {
		if e.At < m.from || e.At >= m.to {
			continue
		}
		p := m.parts[e.Slot][e.Track]
		ev := corpusEvent{Frame: frame(e.At), Drum: -1, Vel: e.Vel, Wave: -1, Family: -1, Part: p.kind.name, Instr: audio.InstrumentName(e.Instr)}
		switch {
		case p.piece != nil: // a kit's strike: its piece, and nothing of the drum it sounded on
			n := p.piece.n
			ev.End, ev.Family, ev.Instr, ev.Piece = ev.Frame, familyIndex("drums"), "", &n
		case e.Instr.IsDrum():
			if e.Instr >= audio.InstrClap {
				continue
			}
			ev.Drum, ev.End, ev.Family = int(e.Instr), ev.Frame, familyIndex("drums")
		default:
			ev.MIDI = e.MIDI
			ev.End = frame(e.At + e.For)
			if p.sample != nil {
				ev.End, ev.Family, ev.Instr = frame(ends[k]), p.sample.family, p.sample.name
			} else if v := voices[ev.Instr]; v != nil {
				ev.Wave = max(slices.Index(audio.VoiceWaves[:], cmp.Or(v.Wave, "sine")), 0)
				ev.Voice, ev.Family = v.Genes(), families[ev.Instr]
				start := float64(e.At-m.from) / audio.AudioSampleRate
				ev.Cents = noteCents(v, e, start, float64(e.For)/audio.AudioSampleRate, tuning, ev.Frame, ev.End)
			}
			if r, ok := rung[k]; ok && frame(r) > ev.End {
				ev.Rings = frame(r)
			}
		}
		if ev.Frame < frames {
			lab.Events = append(lab.Events, ev)
		}
	}
	if m.kit != nil {
		for _, pc := range m.kit.pieces {
			lab.Kit = append(lab.Kit, corpusPiece{Genes: pc.genes, Band: pc.band})
		}
	}
	if m.kind == "overlap" {
		return lab
	}
	starts, per := audio.BeatStarts(m.heads), m.heads[0].Meter.Beats()
	for k, at := range starts[:len(starts)-1] {
		if f := frame(at); at >= m.from && at < m.to && f < frames {
			if lab.Beats = append(lab.Beats, f); k%per == 0 {
				lab.Downbeats = append(lab.Downbeats, f)
			}
		}
	}
	for b, tones := range m.chords {
		at := starts[b*per]
		if at >= m.to {
			break
		}
		f := max(frame(at), 0)
		if c := len(lab.Chords); c > 0 && slices.Equal(lab.Chords[c-1].Tones, tones) {
			continue
		} else if c > 0 && lab.Chords[c-1].Frame == f {
			lab.Chords = lab.Chords[:c-1]
		}
		lab.Chords = append(lab.Chords, corpusChord{Frame: f, Tones: tones})
	}
	return lab
}

// loopFrames is the frames BandFrames makes of n samples at the engine's rate
func loopFrames(n int) int {
	return (n*audio.RipRate/audio.AudioSampleRate + audio.RipHop - 1) / audio.RipHop
}

// loudest is the RMS of x's loudest window of sec seconds (windows)
func loudest(x []float64, sec float64) float64 {
	return slices.Max(windows(len(x), audio.AudioSampleRate, sec, meanSquare(x)))
}

// level lays a loop at a level drawn whatever its parts: its loudest window's
// RMS between loopQuiet and loopLoud dBFS, lowered where its peak would pass
// loopPeak, and a peak that would hold it under loopQuiet bent down to it
func level(x []float64, rng *rand.Rand) {
	r := loudest(x, loopWindow)
	if r == 0 {
		return
	}
	var peak float64
	for _, v := range x {
		peak = max(peak, math.Abs(v))
	}
	top := math.Pow(10, loopPeak/20)
	g := min(math.Pow(10, (loopQuiet+(loopLoud-loopQuiet)*rng.Float64())/20)/r, top/peak)
	floor := math.Pow(10, loopQuiet/20) / r
	bend := g < floor
	g = max(g, floor)
	knee := 0.7 * top
	for i, v := range x {
		v *= g
		if a := math.Abs(v); bend && a > knee {
			v = math.Copysign(knee+(top-knee)*math.Tanh((a-knee)/(top-knee)), v)
		}
		x[i] = v
	}
}

// air lays a recording's noise floor over a loop of recorded notes alone,
// which hold nothing over their 8 kHz: white noise over 7.5 kHz, 45 to 65 dB
// under the loop's loudest window
func air(x []float64, rng *rand.Rand) {
	g := loudest(x, loopWindow) * math.Pow(10, -(45+20*rng.Float64())/20)
	a := math.Exp(-2 * math.Pi * sampledTop / audio.AudioSampleRate)
	var lp1, lp2 float64
	for i := range x {
		w := rng.NormFloat64()
		lp1 = a*lp1 + (1-a)*w
		lp2 = a*lp2 + (1-a)*lp1
		x[i] += g * (w - lp2) * 1.2
	}
}

// span is what an instrument plays in a loop: its lowest and highest keys, and
// its shortest note in samples
type span struct{ lo, hi, shortest int }

// loopVoices is the voice each tonal instrument plays with and the family it
// sounds as: the registered one, or under aug one redrawn from it for the keys
// it plays; either speaks within the shortest note it plays, sway gives three
// in ten a vibrato, and restore puts the registered ones back. A loop not
// rendered registers none: the mixer refuses one past its queue.
func (s *Session) loopVoices(instrs []audio.InstrumentType, spans map[audio.InstrumentType]span, aug bool, rng, sway *rand.Rand, render bool) (map[string]*audio.VoiceDef, map[string]int, func()) {
	voices, families, known := map[string]*audio.VoiceDef{}, map[string]int{}, familyVoices()
	registered := audio.RegisteredVoices() // read before a loop redraws any under its name
	var originals []*audio.VoiceDef
	for _, instr := range instrs {
		if instr.IsDrum() {
			continue
		}
		name := audio.InstrumentName(instr)
		v := audio.VoiceDefByName(name)
		if v == nil || voices[name] != nil {
			continue
		}
		voices[name], families[name] = v, voiceFamily(known, name, v)
		play, family := v, families[name]
		sp := spans[instr]
		if sp.hi == 0 { // none given: all the arranger gives its family
			keys := familyKeys(name)
			sp.lo, sp.hi = keys[0], keys[1]
		}
		if aug {
			r, _, driven := redraw(v, registered, sp, rng)
			heard := voiceFamily(known, name, r)
			if driven {
				heard = familyIndex("unknown")
			}
			if audio.ValidateVoice(r) == nil {
				play, family = r, heard
			}
		}
		if at := float64(sp.shortest) / audio.AudioSampleRate; sp.shortest > 0 && play.Attack > at {
			c := *play
			c.Attack = at
			play = &c
		}
		// a string and a modal bank hold their pitch, and a voice's own vibrato stays
		if w := cmp.Or(play.Wave, "sine"); sway != nil && sway.Float64() < 0.3 && w != "string" && w != "modal" && play.VibratoHz == 0 {
			c := *play
			c.VibratoHz, c.VibratoCents, c.VibratoDelay = 4.5+2.5*sway.Float64(), 10+70*sway.Float64(), 0.4*sway.Float64()
			play = &c
		}
		if play == v {
			continue
		}
		if !render {
			if audio.ValidateVoice(play) != nil {
				continue
			}
		} else if _, err := s.eng.DefineVoice(play); err != nil {
			continue
		} else {
			originals = append(originals, v)
		}
		voices[name], families[name] = play, family
	}
	return voices, families, func() {
		for _, v := range originals {
			s.eng.DefineVoice(v)
		}
	}
}

// The kinds of wave by the parameters they play: the oscillators share theirs
const (
	kindOsc = 1 << iota
	kindString
	kindModal
	kindAll = kindOsc | kindString | kindModal
)

func waveKind(wave string) int {
	switch wave {
	case "string":
		return kindString
	case "modal":
		return kindModal
	}
	return kindOsc
}

// stringLowest is the lowest key a string sounds: its line holds E1's period
// at the longest
const stringLowest = 28

// redraws is how a redraw moves each of a voice's parameters, by toml key, the
// vibrato, the vowel and the level aside: the kinds of wave that play it, and
// the most the logarithm of a value the voice sets moves, drawn evenly within
// it either way or, up, only up; a count is rounded back and 0 keeps a value as
// set. A value left unset stays unset; the amp's draw alone sets a drive.
var redraws = []struct {
	key   string
	kinds int
	by    float64
	up    bool
}{
	{"unison", kindOsc, 0, false},
	{"detune", kindOsc, 0.003, false}, // near 1, so its spread moves by up to 0.003
	{"sub", kindAll, 0, false},
	{"fm_ratio", kindOsc, 0, false},
	{"fm_index", kindOsc, 0, false},
	{"fm_decay", kindOsc, 0, false},
	{"bright", kindString | kindModal, math.Ln2 / 4, false},
	{"ring", kindString, math.Ln2 / 2, false},
	{"partials", kindModal, math.Ln2 / 3, false},
	{"strike_pos", kindString | kindModal, math.Ln2 / 4, false},
	{"tilt", kindModal, math.Ln2 / 3, false},
	{"inharm", kindModal, math.Ln2, false},
	{"inharm_track", kindModal, math.Ln2 / 3, false},
	{"decay_time", kindModal, math.Ln2, false},
	{"decay_track", kindString | kindModal, math.Ln2 / 6, false},
	{"damp_hz", kindModal, math.Ln2 / 2, false},
	{"pair", kindModal, math.Ln2 / 2, false},
	{"pair_level", kindModal, math.Ln2 / 2, false},
	{"pair_slow", kindModal, math.Ln2 / 2, false},
	{"hammer_hz", kindString | kindModal, math.Ln2 / 4, false},
	{"knock", kindModal, math.Ln2 / 2, false},
	{"cutoff", kindAll, math.Ln2 / 4, false},
	{"key_track", kindAll, math.Ln2 / 6, false},
	{"env_amount", kindAll, math.Ln2 / 2, false},
	{"env_decay", kindAll, math.Ln2 / 2, false},
	{"q", kindAll, math.Ln2 / 3, false},
	{"attack", kindAll, math.Ln2, false},
	{"decay", kindOsc, math.Ln2, false},
	{"sustain", kindOsc, math.Ln2 / 3, false},
	{"release", kindAll, math.Ln2 / 2, true}, // a damper no quicker, lest it cut a low note's period
	{"drive", kindAll, math.Ln2 / 2, false},
}

// levelBy is the most the logarithm of a redrawn voice's level moves from the
// level that keeps its registered voice's loudness: 3 dB
const levelBy = math.Ln10 * 3 / 20

// redrawFields is each redraws row's field in a VoiceDef
var redrawFields = sync.OnceValue(func() []int {
	t, out := reflect.TypeFor[audio.VoiceDef](), make([]int, len(redraws))
	for i, m := range redraws {
		out[i] = slices.IndexFunc(reflect.VisibleFields(t), func(f reflect.StructField) bool {
			name, _, _ := strings.Cut(f.Tag.Get("toml"), ",")
			return name == m.key
		})
	}
	return out
})

// redraw is a voice near v in sound, the registered voice it was drawn from, and
// whether the amp drives it: v, or in three of ten one on a wave drawn among
// v's and those of the registered voices the arranger gives sp's keys, such a
// voice standing for v on another wave. Each parameter it sets and its wave
// plays moves by redraws' row in its gene's range; its level keeps its loudness.
func redraw(v *audio.VoiceDef, registered []*audio.VoiceDef, sp span, rng *rand.Rand) (*audio.VoiceDef, *audio.VoiceDef, bool) {
	from := v
	r := *v
	if rng.Float64() < 0.3 {
		waves, donors := []string{cmp.Or(v.Wave, "sine")}, map[string][]*audio.VoiceDef{}
		for _, d := range registered {
			w, keys := cmp.Or(d.Wave, "sine"), voiceKeys(d.Name, d)
			if w != waves[0] && keys[0] <= sp.lo && sp.hi <= keys[1] {
				if donors[w] == nil {
					waves = append(waves, w)
				}
				donors[w] = append(donors[w], d)
			}
		}
		if of := donors[waves[rng.IntN(len(waves))]]; len(of) > 0 {
			from = of[rng.IntN(len(of))]
			r = *from
		}
	}
	r.Name = v.Name
	val, kind := reflect.ValueOf(&r).Elem(), waveKind(r.Wave)
	var moved []int
	for i, m := range redraws {
		f := val.Field(redrawFields()[i])
		if m.by == 0 || m.kinds&kind == 0 || f.IsZero() {
			continue
		}
		u := 2*rng.Float64() - 1
		if m.up {
			u = (u + 1) / 2
		}
		g := math.Exp(m.by * u)
		if f.Kind() == reflect.Int {
			f.SetInt(int64(math.Round(float64(f.Int()) * g)))
		} else {
			f.SetFloat(f.Float() * g)
		}
		moved = append(moved, i)
	}
	held := reflect.ValueOf(audio.VoiceFromGenes(r.Wave, r.Genes())).Elem()
	for _, i := range moved {
		val.Field(redrawFields()[i]).Set(held.Field(redrawFields()[i]))
	}
	driven := rng.Float64() < 0.15 // distorted, as a guitar through an amp
	if driven {
		r.Drive = 2 + rng.Float64()*14
	}
	// as loud as from where from is loudest over its keys, struck hard, and
	// moved no further than keeps its quietest key within levelBy of from's: a
	// voice that cannot is laid halfway between
	ex := extremes(from)
	base := math.Log(ex.atLoud / loudness(&r, ex.loud))
	d := base + math.Log(loudness(&r, ex.quiet)/ex.atQuiet)
	lo, hi := max(-levelBy, -levelBy-d), min(levelBy, levelBy-d)
	m := (lo + hi) / 2
	if lo < hi {
		m = lo + (hi-lo)*rng.Float64()
	}
	r.Level = min(max(cmp.Or(r.Level, 1)*math.Exp(base+m), 0.1), 2)
	return &r, from, driven
}

// familyKeys is the lowest and highest keys the arranger gives a voice: its
// family's, a voice it does not know playing all of them, a string's from
// stringLowest
func familyKeys(name string) [2]int { return voiceKeys(name, audio.VoiceDefByName(name)) }

// voiceKeys is familyKeys of name with v as its voice: a loop's redraws ask it
// of the voices read before any was redrawn, which a labels pass registers none of
func voiceKeys(name string, v *audio.VoiceDef) [2]int {
	r, ok := familyRanges[voiceFamilies[name]]
	if !ok {
		r = familyRanges["unknown"]
	}
	if v != nil && v.Wave == "string" {
		r[0] = max(r[0], stringLowest)
	}
	return r
}

// loudness is the loudest window of sampledWindow of v's note at key struck
// hard, with no rise and a stack's oscillators one, whose phases would beat:
// what a redraw holds a voice's level by
func loudness(v *audio.VoiceDef, key int) float64 {
	c := *v
	c.Attack, c.Unison = 0, min(c.Unison, 1)
	return max(loudest(audio.RenderNote(&c, key, 1, 0.06, 0), sampledWindow), 1e-12)
}

// extreme is where a registered voice is loudest and quietest over a run of keys
type extreme struct {
	loud, quiet     int
	atLoud, atQuiet float64
}

// extremes is a registered voice's loudest and quietest keys among those the
// arranger gives it, kept by its definition, which a corpus asks of each loop's
// redraws
func extremes(v *audio.VoiceDef) extreme {
	if e, ok := extremesOf.Load(*v); ok {
		return e.(extreme)
	}
	keys := familyKeys(v.Name)
	var e extreme
	for k := keys[0]; k <= keys[1]; k++ {
		l := loudness(v, k)
		if k == keys[0] || l > e.atLoud {
			e.loud, e.atLoud = k, l
		}
		if k == keys[0] || l < e.atQuiet {
			e.quiet, e.atQuiet = k, l
		}
	}
	extremesOf.Store(*v, e)
	return e
}

var extremesOf sync.Map

// voiceFamilies is the family each of the engine's voices plays as, by name: the
// bank's and those tool/rip-train/focus adds
var voiceFamilies = map[string]string{
	"piano": "piano", "bass": "bass", "pluck": "guitar", "pad": "synth", "lead": "synth",
	"vocal": "voice", "choir": "voice", "nylon": "guitar", "steel": "guitar", "plucked_bass": "bass",
}

// programFamilies is the family each General MIDI program plays as, a row a run
// of programs up to the next row's first: a `corpus from` note's when its list
// gives the recording none
var programFamilies = []struct {
	from   int
	family string
}{
	{0, "piano"},     // pianos, chromatic percussion
	{16, "synth"},    // organs
	{24, "guitar"},   // guitars
	{32, "bass"},     // basses
	{40, "strings"},  // violin to harp
	{47, "unknown"},  // timpani
	{48, "strings"},  // string ensembles, synth strings
	{52, "voice"},    // choir, voice, synth voice
	{55, "unknown"},  // orchestra hit
	{56, "winds"},    // brass, reeds, pipes
	{80, "synth"},    // synth leads, pads, effects
	{104, "guitar"},  // sitar, banjo, shamisen, koto, kalimba
	{109, "winds"},   // bagpipe
	{110, "strings"}, // fiddle
	{111, "winds"},   // shanai
	{112, "unknown"}, // percussive, sound effects
}

// programFamily is the family a note of a program plays as, -1 for a note whose
// file set no program (audio.RipNote.Program -1)
func programFamily(program int) int {
	for _, r := range slices.Backward(programFamilies) {
		if program >= r.from {
			return familyIndex(r.family)
		}
	}
	return -1
}

// familyReach is the RMS distance of genes within which a voice sounds as a
// registered one of its wave: a redraw lands 0.12 from its own, 0.16 at the 95th
// percentile, and the bank's two voices of a wave lie 0.19 and 0.22 apart
const familyReach = 0.2

// familyIndex is a family's index in audio.RipFamilies, -1 for a name of none
func familyIndex(name string) int { return slices.Index(audio.RipFamilies[:], name) }

// familyVoices is the registered voices voiceFamilies names, read before a loop
// redraws any under its name
func familyVoices() map[string]*audio.VoiceDef {
	known := map[string]*audio.VoiceDef{}
	for name := range voiceFamilies {
		if v := audio.VoiceDefByName(name); v != nil {
			known[name] = v
		}
	}
	return known
}

// voiceFamily is the family a voice played under name sounds as: name's while it
// stays within familyReach of the registered voice of that name on its wave, else
// that of the nearest registered voice within reach on its wave, else unknown
func voiceFamily(known map[string]*audio.VoiceDef, name string, v *audio.VoiceDef) int {
	genes := v.Genes()
	far := func(r *audio.VoiceDef) float64 {
		if cmp.Or(r.Wave, "sine") != cmp.Or(v.Wave, "sine") {
			return math.Inf(1)
		}
		var d float64
		for i, g := range r.Genes() {
			d += (g - genes[i]) * (g - genes[i])
		}
		return math.Sqrt(d / float64(len(genes)))
	}
	if r := known[name]; r != nil && far(r) <= familyReach {
		return familyIndex(voiceFamilies[name])
	}
	best, near := "unknown", familyReach
	for _, n := range slices.Sorted(maps.Keys(known)) {
		if d := far(known[n]); d <= near {
			best, near = voiceFamilies[n], d
		}
	}
	return familyIndex(best)
}

// degrade puts a room and a mix between a render and the frames a model hears,
// each drawn from rng so the model does not learn the synthesizer's clean
// output: a swell of up to 6 dB, for half the loops a low-pass, two equalizer
// bands, for a third a soft clip, for half a compressor, a booth's reverb or for
// a third a hall's further back, and for half a noise floor 40 to 65 dB down
func degrade(x []float64, rng *rand.Rand) []float64 {
	out, _, _ := room(x, rng, false)
	return out
}

// corpusRoom is what a recording's room drew (room), as its label holds it: the
// gain and the swell in dB, the low-pass's corner in Hz (0 none), the two
// equalizer bands' Hz, dB and Q, the soft clip's drive (1 none), the
// compressor's ratio and depth in dB (0 none), the reverb's decay in seconds
// and its share, and the noise floor's dB under the sound (0 none)
type corpusRoom struct {
	Gain    float64       `json:"gain"`
	Swell   float64       `json:"swell"`
	Low     float64       `json:"low"`
	Bands   [2][3]float64 `json:"bands"`
	Clip    float64       `json:"clip"`
	Squeeze [2]float64    `json:"squeeze"`
	Reverb  [2]float64    `json:"reverb"`
	Noise   float64       `json:"noise"`
}

// room is degrade, what it drew, and where carry asks, what carries a sound x
// sums from at through it in place as its share: the gains it gave x sample by
// sample, the clip's split in proportion, the compressor's turn and the reverb,
// and none of the noise
func room(x []float64, rng *rand.Rand, carry bool) ([]float64, func(at int, st []float64), corpusRoom) {
	sr := float64(audio.AudioSampleRate)
	out := make([]float64, len(x))
	var share []float64
	var shares [][]float64 // turned by the compressor as out is: the share, where carry asks
	if carry {
		share = make([]float64, len(x))
		shares = append(shares, share)
	}
	var drew corpusRoom
	drew.Gain = rng.Float64()*9 - 6
	gain := math.Pow(10, drew.Gain/20)
	swell, period, phase := rng.Float64()*6, (0.5+rng.Float64()*1.5)*float64(len(x)), rng.Float64()*2*math.Pi
	drew.Swell = swell
	g := func(i int) float64 { return gain * math.Pow(10, swell*math.Sin(2*math.Pi*float64(i)/period+phase)/20) }
	a := 1.0
	if rng.Float64() < 0.5 {
		drew.Low = 4000 + rng.Float64()*7000
		a = 1 - math.Exp(-2*math.Pi*drew.Low/sr)
	}
	drive := 1.0
	if rng.Float64() < 1.0/3 {
		drive = 1.5 + rng.Float64()*2
	}
	drew.Clip = drive
	var bands [2][3]float64
	for k := range bands {
		bands[k] = [3]float64{80 * math.Pow(100, rng.Float64()), rng.Float64()*12 - 6, 0.5 + rng.Float64()*1.5}
	}
	drew.Bands = bands
	eq := func() func(float64) float64 {
		lo, hi := audio.Peaking(bands[0][0], bands[0][1], bands[0][2]), audio.Peaking(bands[1][0], bands[1][1], bands[1][2])
		return func(v float64) float64 { return hi(lo(v)) }
	}
	mixEQ := eq()
	var lp float64
	clip := math.Tanh(drive)
	for i, v := range x {
		lp += a * (v*g(i) - lp)
		y := mixEQ(lp)
		out[i] = math.Tanh(drive*y) / clip
		if carry {
			share[i] = drive / clip
			if y != 0 {
				share[i] = out[i] / y
			}
		}
	}
	if rng.Float64() < 0.5 {
		drew.Squeeze = [2]float64{2 + rng.Float64()*4, 3 + rng.Float64()*9}
		compress(out, drew.Squeeze[0], drew.Squeeze[1], sr, shares...)
	}
	// a Schroeder reverb: four combs in parallel into two allpasses, at a decay
	// and a mix of the draw's
	rt, wet := 0.15+rng.Float64()*0.55, 0.05+rng.Float64()*0.25
	if rng.Float64() < 1.0/3 {
		rt, wet = 0.7+rng.Float64()*1.8, 0.03+rng.Float64()*0.12
	}
	drew.Reverb = [2]float64{rt, wet}
	reverb := func(y []float64) {
		combs := [4]int{int(0.0297 * sr), int(0.0371 * sr), int(0.0411 * sr), int(0.0437 * sr)}
		var lines [4][]float64
		var feedback [4]float64
		for k, n := range combs {
			lines[k] = make([]float64, n)
			feedback[k] = math.Pow(0.001, float64(n)/sr/rt)
		}
		aps := [2]int{int(0.005 * sr), int(0.0017 * sr)}
		var apLines [2][]float64
		for k, n := range aps {
			apLines[k] = make([]float64, n)
		}
		for i := range y {
			dry := y[i]
			var sum float64
			for k := range combs {
				j := i % len(lines[k])
				v := lines[k][j]
				lines[k][j] = dry + v*feedback[k]
				sum += v
			}
			sum *= 0.25
			for k := range aps {
				j := i % len(apLines[k])
				buf := apLines[k][j]
				apLines[k][j] = sum + buf*0.5
				sum = buf - sum*0.5
			}
			y[i] = dry + wet*sum
		}
	}
	reverb(out)
	var rms float64
	for _, v := range out {
		rms += v * v
	}
	rms = math.Sqrt(rms / float64(max(len(out), 1)))
	// a recording's hiss sits bare over a synthesizer's empty treble: half the loops have none
	noise := 0.0
	if rng.Float64() < 0.5 {
		drew.Noise = rng.Float64()*25 - 65
		noise = rms * math.Pow(10, drew.Noise/20)
	}
	var peak float64
	for i := range out {
		out[i] += rng.NormFloat64() * noise
		peak = max(peak, math.Abs(out[i]))
	}
	turn := 1.0
	if peak > 1 { // the room on top of the clip can pass full scale: turned down, not clipped hard
		turn = 1 / peak
		for i := range out {
			out[i] /= peak
		}
	}
	if !carry {
		return out, nil, drew
	}
	return out, func(at int, st []float64) {
		eq, lp := eq(), 0.0
		for i, v := range st {
			lp += a * (v*g(at+i) - lp)
			st[i] = eq(lp) * share[at+i] * turn
		}
		reverb(st)
	}, drew
}

// corpusDrive is what a recording's drive drew (drive), as its label holds it:
// the gain into the clip in dB, the high-pass that tightens what it clips and
// the speaker's low-pass in Hz, the clip's bias, and the tone's band in Hz and dB
type corpusDrive struct {
	Gain    float64    `json:"gain"`
	Tight   float64    `json:"tight"`
	Bias    float64    `json:"bias"`
	Speaker float64    `json:"speaker"`
	Tone    [2]float64 `json:"tone"`
}

// driveLevel is the dBFS a take's loudest window meets the drive's clip at
// before its gain, and driveGains the gain's range in dB: from a light break-up
// of its peaks to a full distortion of all of it
const driveLevel = -18.0

var driveGains = [2]float64{0, 40}

// drive is a guitar amplifier's, as a pedal into a speaker: the take at
// driveLevel, a high-pass that tightens it, a gain into a soft clip biased to
// break up unevenly, its antiderivative's slope taken so the clip folds little
// alias back under the band, then a speaker's band and a tone, at its own level
func drive(x []float64, rng *rand.Rand) ([]float64, corpusDrive) {
	sr := float64(audio.AudioSampleRate)
	d := corpusDrive{Gain: driveGains[0] + rng.Float64()*(driveGains[1]-driveGains[0]), Tight: 80 * math.Pow(9, rng.Float64()), Bias: 0.3 * rng.Float64(), Speaker: 2500 + rng.Float64()*3500}
	d.Tone = [2]float64{400 * math.Pow(6, rng.Float64()), rng.Float64()*12 - 6}
	out := make([]float64, len(x))
	was := 0.0
	if len(x) > 0 {
		was = loudest(x, loopWindow)
	}
	if was == 0 {
		return slices.Clone(x), d
	}
	g := math.Pow(10, (driveLevel+d.Gain)/20) / was
	pole := func(hz float64) float64 { return math.Exp(-2 * math.Pi * hz / sr) }
	tight, dc, cone := pole(d.Tight), pole(20), 1-pole(d.Speaker)
	logCosh := func(u float64) float64 { return math.Abs(u) + math.Log1p(math.Exp(-2*math.Abs(u))) - math.Ln2 }
	tone := audio.Peaking(d.Tone[0], d.Tone[1], 1)
	var hx, hy, last, cx, cy float64
	var cab [3]float64
	last = d.Bias
	for i, v := range x {
		hy = tight * (hy + v - hx) // the pedal's high-pass
		hx = v
		u := g*hy + d.Bias
		y := math.Tanh((u + last) / 2)
		if du := u - last; math.Abs(du) > 1e-9 {
			y = (logCosh(u) - logCosh(last)) / du
		}
		last = u
		cy = dc * (cy + y - cx) // the bias's offset out
		cx = y
		y = cy
		for k := range cab {
			cab[k] += cone * (y - cab[k])
			y = cab[k]
		}
		out[i] = tone(y)
	}
	var peak float64
	for _, v := range out {
		peak = max(peak, math.Abs(v))
	}
	g = min(was/loudest(out, loopWindow), 1/peak) // its own level, turned down rather than clipped past full scale
	for i := range out {
		out[i] *= g
	}
	return out, d
}

// compress turns down what rises over the loop's peak less under dB by ratio,
// on an envelope that rises in 5 ms and falls in 120 ms
func compress(x []float64, ratio, under, sr float64, gains ...[]float64) {
	var peak float64
	for _, v := range x {
		peak = max(peak, math.Abs(v))
	}
	threshold := peak * math.Pow(10, -under/20)
	rise, fall := 1-math.Exp(-1/(0.005*sr)), 1-math.Exp(-1/(0.12*sr))
	var env float64
	for i, v := range x {
		if a := math.Abs(v); a > env {
			env += rise * (a - env)
		} else {
			env += fall * (a - env)
		}
		if env > threshold {
			g := math.Pow(env/threshold, 1/ratio-1)
			x[i] = v * g
			for _, gs := range gains {
				gs[i] *= g
			}
		}
	}
}

// corpusEvent is one labeled event of an exported loop, in frames of the rip's
// grid: a drum's hit, or a note with the wave and voice genes it was played with
type corpusEvent struct {
	Frame  int       `json:"frame"`
	End    int       `json:"end"`
	Rings  int       `json:"rings,omitempty"` // a note let ring past its end: the frame its sound ends at, rung out, its string struck again or the pedal lifted
	Drum   int       `json:"drum"`            // kick 0, snare 1, hihat 2; -1 for a note
	MIDI   int       `json:"midi"`
	Vel    float64   `json:"vel"`    // 0 to 1, an amplitude over velocity one's; -1 where nothing says it, as a list's none or a note measured refused (velocityWords)
	Wave   int       `json:"wave"`   // index into the waves of the manifest; -1 unknown
	Family int       `json:"family"` // index into the families of the manifest; -1 unlabeled
	Voice  []float64 `json:"voice,omitempty"`
	Cents  centsList `json:"cents,omitempty"` // a note that moves or a pitch track places: cents from MIDI's cell center at each frame from Frame to End
	Part   string    `json:"part,omitempty"`  // the line of a rendered loop it plays in
	Instr  string    `json:"instr,omitempty"` // what it sounds on: a voice's name, a drum's, or a recorded instrument's
	Piece  *int      `json:"piece,omitempty"` // a strike of a loop's kit: its piece's number in the kit
	Key    int       `json:"key,omitempty"`   // a recorded kit's hit: its key in its MIDI file
}

// centsList is where a note sits at each of its frames, NaN at a frame its pitch
// track does not place, which a label writes as null
type centsList []float64

func (c centsList) MarshalJSON() ([]byte, error) {
	out := make([]any, len(c))
	for i, v := range c {
		if !math.IsNaN(v) {
			out[i] = v
		}
	}
	return json.Marshal(out)
}

// corpusLoop is an exported loop's label file
type corpusLoop struct {
	BPM    int           `json:"bpm"`
	Root   int           `json:"root"`
	Scale  int           `json:"scale"`
	Bars   int           `json:"bars"`
	Meter  string        `json:"meter,omitempty"` // the bars' time signature, absent for 4/4
	Frames int           `json:"frames"`
	Tuning float64       `json:"tuning"` // cents off A440 the loop sounds at
	Events []corpusEvent `json:"events"`
	Source string        `json:"source,omitempty"` // the recording a loop was heard from
	Kind   string        `json:"kind,omitempty"`   // a rendered loop's: arranged or overlap
	Placed bool          `json:"placed,omitempty"` // its notes' starts are placed on the recording, not heard struck (startsWords)
	Lag    *float64      `json:"lag,omitempty"`    // the seconds a recording of hits alone sounds after its file's, its hits and beats moved by them (placeHits)
	Skip   string        `json:"skip,omitempty"`   // or why they are not, a word of lagWhy: the loop is in skip.txt
	Left   []leftHit     `json:"left,omitempty"`   // of hits put on their sound, those its events leave out as drawing none
	Kit    []corpusPiece `json:"kit,omitempty"`    // the pieces its strikes name, in their numbers' order
	Drive  *corpusDrive  `json:"drive,omitempty"`  // a recording's drive, what was drawn (drive)
	Room   *corpusRoom   `json:"room,omitempty"`   // a recording's room, what was drawn (room)
	Codec  *corpusCodec  `json:"codec,omitempty"`  // the codec its sound went through and back, what was drawn (drawCodec)
	// its beats and bar lines in frames, where the render puts them or a
	// recording's list names them; a loop of neither, as an overlap, lists none
	Beats     []int         `json:"beats,omitempty"`
	Downbeats []int         `json:"downbeats,omitempty"`
	Chords    []corpusChord `json:"chords,omitempty"`
	Unasked   []openStretch `json:"unasked,omitempty"` // stretches of its frames in which truth asks nothing of a part (open); no corpus writes one
}

// corpusPiece is a piece of a loop's kit as its label holds it: the genes it
// was drawn as, in the manifest's struck_genes order, and the band its hit
// rises most in where it is struck (strikeBand)
type corpusPiece struct {
	Genes []float64 `json:"genes"`
	Band  int       `json:"band"`
}

// leftHit is a hit of a recording put on its sound that its label leaves out:
// the frame it would sit at, its key, its line (-1 a strike of no line), the
// strength its set gives it over 127 whatever its list says, and a word of
// hitWhy; and for left.tsv its file's seconds and the rise its onset read
type leftHit struct {
	Frame     int     `json:"frame"`
	Key       int     `json:"key"`
	Drum      int     `json:"drum"`
	MIDI      int     `json:"midi,omitempty"` // a note's pitch, where a mix's label leaves a note out
	Vel       float64 `json:"vel"`
	Why       string  `json:"why"`
	sec, rise float64
}

// event is h as the event its label leaves out: a note where it names its pitch,
// else a strike
func (h leftHit) event() corpusEvent {
	return corpusEvent{Frame: h.Frame, End: h.Frame, Drum: h.Drum, MIDI: h.MIDI, Vel: h.Vel, Key: h.Key}
}

// corpusChord is the chord an arranged loop sounds from a frame on: its pitch
// classes, its root's first
type corpusChord struct {
	Frame int   `json:"frame"`
	Tones []int `json:"tones"`
}

// notes is a label's notes as a truth on the loop's own clock, each filed under
// its track: its part's name and what it sounds on, as a slot's tracks share
// their part's name, an overlap's instruments theirs and a mix's takes their
// instrument's
func (l corpusLoop) notes() []audio.RipNote {
	var out []audio.RipNote
	for _, e := range l.Events {
		if e.Drum < 0 && e.MIDI > 0 {
			n := audio.RipNote{Start: float64(e.Frame) * audio.RipFrameSec, End: float64(e.End) * audio.RipFrameSec, MIDI: e.MIDI, Vel: e.Vel, Bass: e.MIDI < audio.RipBassTop}
			n.Part = strings.TrimSpace(e.Part + " " + e.Instr)
			out = append(out, n)
		}
	}
	return out
}

// sounding is a label's notes as notes gives them, each at the semitone its
// cents put its sound on where their median lies over half a semitone from its
// cell, and how many that moves; nil where it moves none
func (l corpusLoop) sounding() ([]audio.RipNote, int) {
	notes, moved, k := l.notes(), 0, 0
	for _, e := range l.Events {
		if e.Drum >= 0 || e.MIDI <= 0 {
			continue
		}
		if c := median(slices.DeleteFunc(slices.Clone(e.Cents), math.IsNaN)); math.Abs(c) > 50 {
			notes[k].MIDI, moved = notes[k].MIDI+int(math.Round(c/100)), moved+1
		}
		k++
	}
	if moved == 0 {
		return nil, 0
	}
	return notes, moved
}

// said is what a label says past its notes' pitches and starts, its hits' times
// and its bars: its key, where it names one (a root over MIDI 0, as no
// recording's and no overlap's is), its chords in its recording's seconds, each
// to the next's start, the last to its end, and which readings it states
func (l corpusLoop) said() *labelSaid {
	s := &labelSaid{}
	if l.Root > 0 {
		s.key, s.stated.keys = &[2]int{l.Root, l.Scale}, 1
	}
	for i, c := range l.Chords {
		end := l.Frames
		if i+1 < len(l.Chords) {
			end = l.Chords[i+1].Frame
		}
		s.chords, s.stated.chords = append(s.chords, audio.RipChord{Start: float64(c.Frame) * audio.RipFrameSec, End: float64(end) * audio.RipFrameSec, Tones: c.Tones}), 1
	}
	count := func(n *int, ok bool) {
		if ok {
			*n++
		}
	}
	for _, e := range l.Events {
		switch {
		case e.Drum >= 0:
			count(&s.stated.hitLoud, e.Vel > 0)
		case e.MIDI > 0:
			count(&s.stated.ends, e.End > e.Frame)
			count(&s.stated.loud, e.Vel > 0)
			count(&s.stated.parts, e.Part != "" || e.Instr != "")
		}
	}
	return s
}

// labelSaid is a label's key, its root and scale, nil for none, its chords,
// and what it states of each reading
type labelSaid struct {
	key    *[2]int
	chords []audio.RipChord
	stated statedCount
}

// statedCount is how many of a truth's notes state an end, a velocity and a
// part, of its hits a velocity, and of its recordings a key and chords: what
// says whether it gives a reading, which a rip that matches none still reads
type statedCount struct{ ends, loud, hitLoud, parts, keys, chords int }

// strikes is every strike of a label's, a drum's hit or one of no line, as a
// truth on the loop's own clock, and hits its drum hits
func (l corpusLoop) strikes() []audio.RipHit {
	var out []audio.RipHit
	for _, e := range l.Events {
		if e.Drum >= 0 || e.MIDI == 0 {
			out = append(out, audio.RipHit{Start: float64(e.Frame) * audio.RipFrameSec, Drum: audio.InstrumentType(e.Drum), Vel: e.Vel, Key: e.Key})
		}
	}
	return out
}

func (l corpusLoop) hits() []audio.RipHit { return lineHits(l.strikes()) }

// lineHits is the strikes that are a drum's
func lineHits(strikes []audio.RipHit) []audio.RipHit {
	return slices.DeleteFunc(slices.Clone(strikes), func(h audio.RipHit) bool { return h.Drum < 0 })
}

// grid is a label's beats and bar lines in seconds
func (l corpusLoop) grid() (beats, downbeats []float64) {
	for _, f := range l.Beats {
		beats = append(beats, float64(f)*audio.RipFrameSec)
	}
	for _, f := range l.Downbeats {
		downbeats = append(downbeats, float64(f)*audio.RipFrameSec)
	}
	return beats, downbeats
}

// corpusManifest names the corpus's layout for the trainer: its frames are the
// band frames of audio's RipLayout, which the trainer checks before it reads one,
// and a label holds every note's own pitch
type corpusManifest struct {
	Version    int      `json:"version"`
	Loops      int      `json:"loops"`
	Rate       int      `json:"rate"`
	Hop        int      `json:"hop"`
	Layout     int      `json:"layout"`
	Drums      []string `json:"drums"`
	Waves      []string `json:"waves"`
	Families   []string `json:"families"`
	VoiceGenes int      `json:"voice_genes"`
	// a corpus whose loops play kits names the struck genome's genes, the
	// order a kit's piece lists them in
	StruckGenes []string `json:"struck_genes,omitempty"`
}

// newCorpusManifest is the manifest of a corpus of loops
func newCorpusManifest(loops int) corpusManifest {
	return corpusManifest{Version: 1, Loops: loops, Rate: audio.RipRate, Hop: audio.RipHop, Layout: audio.RipLayout,
		Drums: []string{"kick", "snare", "hihat"}, Waves: audio.VoiceWaves[:], Families: audio.RipFamilies[:], VoiceGenes: audio.VoiceGeneCount}
}

func cmdCorpus(s *Session, a []string) error {
	if len(a) > 2 && a[1] == "from" {
		return s.corpusFrom(s.path(a[0]), s.path(a[2]), a[3:])
	}
	o := tuneOptions{loops: 24, bars: 4, seed: 1, tempos: corpusTempos}
	for more := true; more && len(a) > 1; {
		n := len(a)
		switch {
		case a[n-1] == "aug":
			o.aug = true
		case a[n-1] == "glide":
			o.glide = true
		case a[n-1] == "meters":
			o.meters = true
		case a[n-1] == "nowav":
			o.nowav = true
		case a[n-1] == "codec":
			o.codec = true
		case a[n-1] == "labels":
			o.labels = true
		case a[n-1] == "kits":
			o.kits = true
		case n > 2 && a[n-2] == "seed":
			v, err := strconv.ParseUint(a[n-1], 10, 64)
			if err != nil {
				return fmt.Errorf("seed %q: want a number", a[n-1])
			}
			o.seed = v
			a = a[:n-1]
		case a[n-1] == "overlaps":
			o.overlaps = overlapShare
		case n > 2 && a[n-2] == "overlaps":
			v, err := strconv.ParseFloat(a[n-1], 64)
			if err != nil || !(v > 0 && v <= 1) {
				return fmt.Errorf("overlaps %q: want the share of the loops, above 0 to 1", a[n-1])
			}
			o.overlaps = v
			a = a[:n-1]
		case n > 2 && a[n-2] == "sampled":
			set, err := loadSampleSet(s.path(a[n-1]))
			if err != nil {
				return err
			}
			o.samples = set
			a = a[:n-1]
		case n > 2 && a[n-2] == "tempos":
			tempos, err := parseTempos(a[n-1])
			if err != nil {
				return err
			}
			o.tempos = tempos
			a = a[:n-1]
		case n > 2 && a[n-2] == "part":
			var err error
			if o.part, o.parts, err = parsePart(a[n-1]); err != nil {
				return err
			}
			a = a[:n-1]
		default:
			more = false
			continue
		}
		a = a[:len(a)-1]
	}
	if len(a) > 3 {
		return fmt.Errorf("%q: not a word of corpus", a[len(a)-1])
	}
	for i, p := range []*int{&o.loops, &o.bars} {
		limit := 65536
		if i == 1 {
			limit = 64
		}
		if len(a) > i+1 {
			n, err := strconv.Atoi(a[i+1])
			if err != nil || n < 1 || n > limit {
				return fmt.Errorf("%q: want 1 to %d", a[i+1], limit)
			}
			*p = n
		}
	}
	return s.exportCorpus(s.path(a[0]), o)
}

// parsePart reads "k/n", the share of a job a run takes: its items i%n == k
func parsePart(arg string) (part, parts int, err error) {
	k, of, _ := strings.Cut(arg, "/")
	part, err1 := strconv.Atoi(k)
	parts, err2 := strconv.Atoi(of)
	if err1 != nil || err2 != nil || part < 0 || part >= parts {
		return 0, 0, fmt.Errorf("part %q: want k/n, k from 0 below n", arg)
	}
	return part, parts, nil
}

// velocityWords is what a list's velocity column may say of a recording's MIDI
// velocities, a word a cell: an empty cell keeps the MIDI's; none says they tell
// nothing of how the notes were played, as a lab's one velocity for every note
// does, so the labels give -1, which asks the velocity head nothing; measured
// gives a note the velocity it is heard at (hearRecording), a hit -1. A word is a row.
var velocityWords = map[string]struct {
	heard bool                      // the recording's notes are measured
	vel   func(vel float64) float64 // the velocity a label gives a note or a hit unmeasured
}{
	"":         {false, func(vel float64) float64 { return vel }},
	"none":     {false, func(float64) float64 { return -1 }},
	"measured": {true, func(float64) float64 { return -1 }},
}

// startsWords is what a list's starts column may say of its notes' starts: an
// empty cell that each is heard struck, placed that they are placed on the
// recording by a fitted alignment, missing by frames, so its labels say so and
// ask the onset head, and the strike head at their pitch, a rise within the
// corpus's reach (doc/rip-training.md)
var startsWords = map[string]bool{"": false, "placed": true}

// corpusFrom writes a corpus of recordings and the MIDI files they were played
// from, one loop each, as a CSV lists them (doc/rip-training.md §3): the frames
// as heard, the notes as the MIDI plays them, placed by the pitch track, hits
// alone put on their sound or the loop left out in skip.txt, the voices unknown.
// A loop on disk is kept, known by its source; labels writes it over.
func (s *Session) corpusFrom(dir, list string, a []string) error {
	split, hours, codec, labels, nowav, seed := "", math.Inf(1), false, false, false, uint64(1)
	var aug, driven bool
	for len(a) > 0 {
		if w := map[string]*bool{"codec": &codec, "labels": &labels, "aug": &aug, "drive": &driven, "nowav": &nowav}[a[0]]; w != nil {
			*w, a = true, a[1:]
			continue
		}
		if len(a) < 2 || a[0] != "split" && a[0] != "hours" && a[0] != "seed" {
			return fmt.Errorf("%q: want split <name>, hours <h>, seed <n>, aug, drive, codec, nowav or labels", a[0])
		}
		switch a[0] {
		case "split":
			split = a[1]
		case "seed":
			v, err := strconv.ParseUint(a[1], 10, 64)
			if err != nil {
				return fmt.Errorf("seed %q: want a number", a[1])
			}
			seed = v
		default:
			h, err := strconv.ParseFloat(a[1], 64)
			if err != nil || h <= 0 {
				return fmt.Errorf("hours %q: want a positive number", a[1])
			}
			hours = h
		}
		a = a[2:]
	}
	f, err := os.Open(list)
	if err != nil {
		return err
	}
	rows, err := csv.NewReader(f).ReadAll()
	f.Close()
	if err != nil {
		return err
	}
	if len(rows) == 0 {
		return fmt.Errorf("%s: no header", list)
	}
	col := map[string]int{}
	for i, name := range rows[0] {
		col[name] = i
	}
	wav, ok1 := col["audio_filename"]
	mid, ok2 := col["midi_filename"]
	if !ok1 || !ok2 {
		return fmt.Errorf("%s: want audio_filename and midi_filename columns", list)
	}
	rows, at := rows[1:], func(name string) string { return filepath.Join(filepath.Dir(list), name) }
	if c, ok := col["split"]; ok && split != "" {
		rows = slices.DeleteFunc(rows, func(r []string) bool { return r[c] != split })
	}
	family := func([]string) int { return -1 }
	if c, ok := col["family"]; ok {
		for _, r := range rows {
			if r[c] != "" && familyIndex(r[c]) < 0 {
				return fmt.Errorf("%s: family %q: want one of %s, or none", list, r[c], strings.Join(audio.RipFamilies[:], ", "))
			}
		}
		family = func(r []string) int { return familyIndex(r[c]) }
	}
	velocity := func([]string) string { return "" }
	if c, ok := col["velocity"]; ok {
		for _, r := range rows {
			if _, ok := velocityWords[r[c]]; !ok {
				words := slices.Sorted(maps.Keys(velocityWords))
				return fmt.Errorf("%s: velocity %q: want %s, or an empty cell for the MIDI's own", list, r[c], strings.Join(words[1:], ", "))
			}
		}
		velocity = func(r []string) string { return r[c] }
	}
	placed := func([]string) bool { return false }
	if c, ok := col["starts"]; ok {
		for _, r := range rows {
			if _, ok := startsWords[r[c]]; !ok {
				return fmt.Errorf("%s: starts %q: want placed, or an empty cell for notes heard struck", list, r[c])
			}
		}
		placed = func(r []string) bool { return startsWords[r[c]] }
	}
	// the recordings a measured note's unit is read over: those its unit cell
	// names alike, made at one gain as a singer's takes, or its own alone
	unit := func(r []string) string { return "\x00" + r[wav] }
	if c, ok := col["unit"]; ok {
		unit = func(r []string) string { return cmp.Or(r[c], "\x00"+r[wav]) }
	}
	// a share of a large set may be all that is on disk, and a recording heard may be gone
	listed := len(rows)
	rows = slices.DeleteFunc(rows, func(r []string) bool {
		_, err1 := os.Stat(at(r[wav]))
		_, err2 := os.Stat(at(r[mid]))
		return err1 != nil && !labels || err2 != nil
	})
	missing := listed - len(rows)
	// a column of files a recording may name, an empty cell none
	named := func(name string) (func([]string) string, error) {
		c, ok := col[name]
		if !ok {
			return func([]string) string { return "" }, nil
		}
		for _, r := range rows {
			if _, err := os.Stat(at(r[c])); r[c] != "" && err != nil {
				return nil, fmt.Errorf("%s: %s: %w", list, name, err)
			}
		}
		return func(r []string) string { return r[c] }, nil
	}
	pitch, err := named("pitch")
	if err != nil {
		return err
	}
	beats, err := named("beats")
	if err != nil {
		return err
	}
	strung, err := named("strings")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	loopFile := func(i int) string { return filepath.Join(dir, fmt.Sprintf("loop_%03d", i)) }
	taken, held, frames := map[int]bool{}, map[string]int{}, 0
	there, _ := filepath.Glob(filepath.Join(dir, "loop_*.json"))
	for _, name := range there {
		i, err := strconv.Atoi(strings.TrimSuffix(strings.TrimPrefix(filepath.Base(name), "loop_"), ".json"))
		data, rerr := os.ReadFile(name)
		var l corpusLoop
		if err != nil || rerr != nil || json.Unmarshal(data, &l) != nil {
			if labels {
				return fmt.Errorf("%s does not read, so its recording is not known: remove it and its frames, and run the line without labels", name)
			}
			continue // a label cut short is written again
		}
		taken[i], held[l.Source], frames = true, i, frames+l.Frames
	}
	// a run hears the recordings no loop holds, and labels writes those some loop does
	rows = slices.DeleteFunc(rows, func(r []string) bool { _, ok := held[r[wav]]; return ok != labels })
	// the same draw every run, so a share of the list spans its composers and years
	rng := rand.New(rand.NewPCG(1, 2))
	rng.Shuffle(len(rows), func(i, j int) { rows[i], rows[j] = rows[j], rows[i] })
	type job struct {
		at     int
		row    []string
		score  *audio.MIDIScore
		tracks []pitchTrack
		levels []heardLevel  // its notes', a measured recording's
		heard  []float64     // and their velocities
		failed *unmeasured   // or why it has none
		strung []heardString // its notes as its strings say them, its by-string file's
		rate   int           // the samples a second they are counted in
		moved  bool          // its hits were put on its sound
		skip   string        // or why they were not, a word of lagWhy
		left   []leftHit     // its hits left out of its label
	}
	var (
		jobs    []job
		skipped []string
		next    int
		sum     = float64(frames) * audio.RipFrameSec
	)
	for _, r := range rows {
		if !labels && sum >= hours*3600 {
			break
		}
		g, err := os.Open(at(r[mid]))
		if err != nil {
			return err
		}
		score, err := audio.ReadMIDI(g)
		g.Close()
		if errors.Is(err, audio.ErrMIDIUnlined) {
			skipped = append(skipped, r[mid])
			continue
		} else if err != nil {
			return fmt.Errorf("%s: %w", at(r[mid]), err)
		}
		if i, ok := held[r[wav]]; ok {
			jobs = append(jobs, job{at: i, row: r, score: score})
			continue
		}
		for taken[next] {
			next++
		}
		jobs = append(jobs, job{at: next, row: r, score: score})
		taken[next] = true
		if c, ok := col["duration"]; ok {
			d, _ := strconv.ParseFloat(r[c], 64)
			sum += d
		}
	}
	loops := len(taken)
	for i := range taken {
		if i >= loops {
			return fmt.Errorf("%s: %s.json past %d loops: a loop below it was removed", dir, loopFile(i), loops)
		}
	}
	if loops == 0 {
		return fmt.Errorf("%s: no recordings listed for split %q, %d skipped", list, split, len(skipped))
	}
	var (
		mu         sync.Mutex
		first      error
		sat, notes int // of the recordings a pitch track is named for
	)
	// each takes as many recordings at once as the process runs threads, in the
	// list's order, while the bytes those taken hold, a recording's seconds at
	// perSec of it, stay within half what the system says is free, the collector
	// letting a heap grow to twice what is live: one alone however large, and the
	// threads alone where the system does not say
	free, said := freeMemory()
	each := func(perSec func(j *job) float64, do func(j *job) error) error {
		budget, costs := math.Inf(1), make([]float64, len(jobs))
		if said {
			budget = float64(free) / 2
		}
		for i := range jobs {
			if r := perSec(&jobs[i]); r > 0 {
				if _, _, sec, _, err := soundForm(context.Background(), at(jobs[i].row[wav])); err == nil {
					costs[i] = sec * r
				}
			}
		}
		var held float64
		turn, fits := 0, sync.NewCond(&mu)
		genetic.Parallel(genetic.WithWorkers(context.Background(), 0), len(jobs), func(_ context.Context, i int) {
			mu.Lock()
			for turn != i || held > 0 && held+costs[i] > budget {
				fits.Wait()
			}
			held, turn = held+costs[i], turn+1
			fits.Broadcast()
			mu.Unlock()
			err := do(&jobs[i])
			mu.Lock()
			held, first = held-costs[i], cmp.Or(first, err)
			fits.Broadcast()
			mu.Unlock()
		})
		return first
	}
	// a recording measured note by note holds its rings, and one read by its
	// strings the strings: GuitarSet's held 0.8 GB of rings and 446 MB of
	// strings at the most over some 30 s
	heldWhile := func(j *job) float64 {
		switch {
		case strung(j.row) != "":
			return 15e6
		case velocityWords[velocity(j.row)].heard:
			return 27e6
		}
		return 0
	}
	if err := each(heldWhile, func(j *job) (err error) {
		if p := pitch(j.row); p != "" {
			j.tracks, err = readPitch(at(p))
		}
		switch {
		case err != nil:
		case strung(j.row) != "":
			j.strung, j.rate, j.failed = hearPickup(at(j.row[wav]), at(strung(j.row)), j.score, j.tracks)
		case velocityWords[velocity(j.row)].heard:
			j.levels, j.failed = hearRecording(at(j.row[wav]), j.score, j.tracks)
		}
		return err
	}); err != nil {
		return err
	}
	// a note ends where its string stops sounding it, and is measured on the
	// microphone where it sounds alone by the ends its strings give
	strungNotes := 0
	for i := range jobs {
		j := &jobs[i]
		if j.strung != nil && velocityWords[velocity(j.row)].heard {
			j.levels = make([]heardLevel, len(j.strung))
		}
		for k, h := range j.strung {
			if h.string < 0 {
				continue
			}
			if j.levels != nil {
				j.levels[k] = h.mic
			}
			if n := &j.score.Notes[k]; h.end != int(n.End*float64(j.rate)) {
				n.End = float64(h.end) / float64(j.rate)
			}
			strungNotes++
		}
	}
	// a measured note's velocity is its level over the unit read from every
	// recording its unit cell names alike, an instrument's apart
	key := func(j *job, i int) string { return unit(j.row) + "\x00" + strconv.Itoa(int(j.score.Notes[i].Program)) }
	units := map[string][]heardLevel{}
	for i := range jobs {
		for k, h := range jobs[i].levels {
			units[key(&jobs[i], k)] = append(units[key(&jobs[i], k)], h)
		}
	}
	unitOf := map[string]float64{}
	if len(units) > 0 {
		top := lineTop()
		for k, levels := range units {
			unitOf[k] = heardUnit(levels, top)
		}
	}
	// a recording the measure gives no levels is named but for one gone, and
	// its notes say nothing; the run goes on
	var opened, given, refused, none int
	unheard, unstrung := map[string]int{}, map[string]int{} // recordings, by why
	for i := range jobs {
		j := &jobs[i]
		if !velocityWords[velocity(j.row)].heard {
			if j.failed != nil {
				unstrung[j.failed.why]++
				fmt.Fprintf(s.out, "%s: no ends read on its strings, %s\n", j.row[wav], j.failed)
			}
			continue
		}
		j.heard = make([]float64, len(j.score.Notes))
		if j.failed != nil {
			for k := range j.heard {
				j.heard[k] = -1
			}
			none, refused, unheard[j.failed.why] = none+len(j.heard), refused+len(j.heard), unheard[j.failed.why]+1
			if j.failed.why != unmeasuredWhy[0] {
				fmt.Fprintf(s.out, "%s: no velocity measured, %s\n", j.row[wav], j.failed)
			}
			continue
		}
		opened++
		for k, h := range j.levels {
			if j.heard[k] = heardVelocity(h, unitOf[key(j, k)]); j.heard[k] < 0 {
				refused++
			} else {
				given++
			}
		}
	}
	if err := each(func(*job) float64 { return ripBytesPerSecond }, func(j *job) error {
		// a take's drive and room are drawn by the seed and its loop, as a rendered loop's room
		through := heardThrough{wav: (aug || driven) && !nowav}
		stream := func(salt uint64) *rand.Rand { return rand.New(rand.NewPCG(seed^salt, uint64(j.at)+1)) }
		if codec {
			through.coder = rand.New(rand.NewPCG(0xc0dec, uint64(j.at)+1))
		}
		if aug {
			through.room = stream(0xa5a5a5a5)
		}
		if driven {
			through.drive = stream(0xd71e)
		}
		var grid [2][]float64
		err := error(nil)
		if b := beats(j.row); b != "" {
			grid[0], grid[1], err = readBeats(at(b))
		}
		var lab corpusLoop
		placedNotes := 0
		if err == nil {
			lab, placedNotes, err = corpusRecording(loopFile(j.at), at(j.row[wav]), j.row[wav], family(j.row), velocityWords[velocity(j.row)].vel, j.heard, !placed(j.row), j.score, j.tracks, grid, through, labels)
		}
		j.moved, j.skip, j.left = lab.Lag != nil, lab.Skip, lab.Left
		mu.Lock()
		if !labels {
			frames += lab.Frames
		}
		if j.tracks != nil {
			sat, notes = sat+placedNotes, notes+len(j.score.Notes)
		}
		mu.Unlock()
		return err
	}); err != nil {
		return err
	}
	if err := writeJSON(filepath.Join(dir, "corpus.json"), newCorpusManifest(loops)); err != nil {
		return err
	}
	// a recording whose hits are not put on its sound is named, and its loop
	// joins skip.txt, which the trainer leaves out; the run goes on
	sounding, left, leave := 0, map[string]int{}, []string(nil)
	for _, j := range jobs {
		if j.moved {
			sounding++
		} else if j.skip != "" {
			left[j.skip]++
			leave = append(leave, filepath.Base(loopFile(j.at)))
			fmt.Fprintf(s.out, "%s: left out for %s\n", j.row[wav], j.skip)
		}
	}
	if err := skipLoops(filepath.Join(dir, "skip.txt"), leave); err != nil {
		return err
	}
	// a hit left out of its label keeps a row of left.tsv, for a later measure
	var cut []string
	labeled, gone := map[string]bool{}, map[string]int{}
	for _, j := range jobs {
		name := filepath.Base(loopFile(j.at))
		labeled[name] = true
		for _, h := range j.left {
			gone[h.Why]++
			cut = append(cut, fmt.Sprintf("%s\t%s\t%.5f\t%d\t%d\t%d\t%.4f\t%s\t%.3g", name, j.row[wav], h.sec, h.Frame, h.Key, h.Drum, h.Vel, h.Why, h.rise))
		}
	}
	if err := leaveHits(filepath.Join(dir, "left.tsv"), labeled, cut); err != nil {
		return err
	}
	what := fmt.Sprintf("wrote %d recording(s) to %s from %s", len(jobs), dir, list)
	if labels {
		heard := "none"
		if opened > 0 {
			heard = strconv.Itoa(opened)
		}
		what = fmt.Sprintf("wrote the labels of %d recording(s) in %s again from %s and heard %s", len(jobs), dir, list, heard)
	} else if codec {
		what += ", a third through a lossy codec"
	}
	if aug || driven {
		what += fmt.Sprintf(", each through %s drawn by seed %d", map[[2]bool]string{{true, false}: "a room", {false, true}: "a drive", {true, true}: "a drive and a room"}[[2]bool{aug, driven}], seed)
	}
	if notes > 0 {
		what += fmt.Sprintf(", %d of %d note(s) placed by a pitch track", sat, notes)
	}
	if given+refused > 0 {
		what += fmt.Sprintf(", %d note(s) given the velocity measured and %d none", given, refused)
	}
	if len(unheard) > 0 {
		var by []string
		for _, w := range unmeasuredWhy {
			if unheard[w] > 0 {
				by = append(by, fmt.Sprintf("%d %s", unheard[w], w))
			}
		}
		what += fmt.Sprintf(", %d of those none in recording(s) not measured: %s", none, strings.Join(by, ", "))
	}
	if strungNotes > 0 || len(unstrung) > 0 {
		what += fmt.Sprintf(", the ends of %d note(s) read on their strings", strungNotes)
		var by []string
		for _, w := range unmeasuredWhy {
			if unstrung[w] > 0 {
				by = append(by, fmt.Sprintf("%d %s", unstrung[w], w))
			}
		}
		if len(by) > 0 {
			what += fmt.Sprintf(" and none in recording(s) not read: %s", strings.Join(by, ", "))
		}
	}
	if sounding+len(leave) > 0 {
		what += fmt.Sprintf(", the hits of %d recording(s) put on their sound", sounding)
		var by []string
		for _, w := range lagWhy {
			if left[w] > 0 {
				by = append(by, fmt.Sprintf("%d for %s", left[w], w))
			}
		}
		if len(by) > 0 {
			what += fmt.Sprintf(" and %d left out in skip.txt: %s", len(leave), strings.Join(by, ", "))
		}
	}
	if len(cut) > 0 {
		var by []string
		for _, w := range hitWhy {
			if gone[w] > 0 {
				by = append(by, fmt.Sprintf("%d for %s", gone[w], w))
			}
		}
		what += fmt.Sprintf(", %d of their hit(s) left out of the labels in left.tsv: %s", len(cut), strings.Join(by, ", "))
	}
	if len(skipped) > 0 {
		fmt.Fprintf(s.out, "skipped %d whose MIDI has no notes and no kick, snare or hihat, as %s\n", len(skipped), skipped[0])
	}
	fmt.Fprintf(s.out, "%s, %d loop(s) and %.1f hours in all; %d listed were not on disk\n", what, loops, float64(frames)*audio.RipFrameSec/3600, missing)
	return nil
}

// leftHead is left.tsv's header: a hit left out of its label a row (leftHit)
const leftHead = "loop\tsource\tsec\tframe\tkey\tdrum\tvel\twhy\trise"

// leaveHits writes a corpus's left.tsv, the rows of the loops labeled replaced
// by theirs and the others' kept, in their loops' order; a corpus that never
// left a hit out has none
func leaveHits(file string, labeled map[string]bool, rows []string) error {
	held, err := os.ReadFile(file)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if len(held) == 0 && len(rows) == 0 {
		return nil
	}
	for _, r := range strings.Split(strings.TrimSuffix(string(held), "\n"), "\n")[1:] {
		if loop, _, _ := strings.Cut(r, "\t"); !labeled[loop] {
			rows = append(rows, r)
		}
	}
	loop := func(r string) string { l, _, _ := strings.Cut(r, "\t"); return l }
	slices.SortStableFunc(rows, func(a, b string) int { return strings.Compare(loop(a), loop(b)) })
	return os.WriteFile(file, []byte(strings.Join(append([]string{leftHead}, rows...), "\n")+"\n"), 0o644)
}

// skipLoops adds the loops named to a corpus's skip.txt, a name a line, those
// it holds kept: a name leaves it by hand
func skipLoops(file string, loops []string) error {
	if len(loops) == 0 {
		return nil
	}
	held, err := os.ReadFile(file)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	names := strings.Fields(string(held))
	for _, l := range loops {
		if !slices.Contains(names, l) {
			names = append(names, l)
		}
	}
	return os.WriteFile(file, []byte(strings.Join(names, "\n")+"\n"), 0o644)
}

// heardThrough is what a recording is heard through before its frames, each
// drawn from a stream of its own where it is set: an amplifier's drive, a room
// and a codec; and whether the sound heard is written as the loop's WAV
type heardThrough struct {
	drive, room, coder *rand.Rand
	wav                bool
}

// corpusRecording writes a recording's band frames, heard through what through
// sets, or under labels reads those on disk, and its score as one loop, which
// it returns with the notes its pitch tracks place: a note by family or its
// program's, a hit and a strike of no line by the drums, each at vel of its
// velocity or a note at its heard one. Hits alone are put on their sound.
func corpusRecording(base, wav, source string, family int, vel func(float64) float64, heard []float64, struck bool, score *audio.MIDIScore, tracks []pitchTrack, grid [2][]float64, through heardThrough, labels bool) (corpusLoop, int, error) {
	frames, whole, placed := 0, false, 0
	rows := bandsRows(base + ".bands")
	lab := corpusLoop{Source: source, Placed: !struck}
	var x []float64 // the recording; under labels none, a drive's and a room's draws needing no sound
	rate := audio.AudioSampleRate
	if !labels {
		var err error
		if x, rate, err = readMono(context.Background(), wav); err != nil {
			return corpusLoop{}, 0, fmt.Errorf("%s: %w", wav, err)
		}
	}
	if (through.drive != nil || through.room != nil) && rate != audio.AudioSampleRate {
		return corpusLoop{}, 0, fmt.Errorf("%s: %d Hz, where a drive and a room are drawn at %d", wav, rate, audio.AudioSampleRate)
	}
	if through.drive != nil {
		lab.Drive = new(corpusDrive)
		x, *lab.Drive = drive(x, through.drive)
	}
	if through.room != nil {
		lab.Room = new(corpusRoom)
		x, _, *lab.Room = room(x, through.room, false)
	}
	if through.coder != nil {
		lab.Codec = drawCodec(through.coder)
	}
	if labels {
		if frames, whole = bandsLength(base + ".bands"); !whole {
			return corpusLoop{}, 0, fmt.Errorf("%s.bands: no band frames of layout %d whole on disk to label", base, audio.RipLayout)
		}
	} else {
		if lab.Codec != nil {
			var err error
			if x, err = codecPass(x, rate, *lab.Codec); err != nil {
				return corpusLoop{}, 0, err
			}
		}
		if through.wav {
			if err := writeAudio(base+".wav", x); err != nil {
				return corpusLoop{}, 0, err
			}
		}
		bands := audio.BandFrames(x, rate)
		if err := writeRows(base+".bands", bands); err != nil {
			return corpusLoop{}, 0, err
		}
		frames, rows = len(bands), slices.Values(bands)
	}
	lab.Frames = frames
	hits := append(slices.Clip(score.Hits), score.Struck...)
	var lag float64
	var flux []float64
	if len(score.Notes) == 0 {
		at := make([]float64, len(hits))
		for i, h := range hits {
			at[i] = h.Start
		}
		flux = rise(rows)
		if lag, lab.Skip = placeHits(flux, strikeTimes(at)); lab.Skip == "" {
			lab.Lag = new(math.Round(lag*1e5)/1e5 + 0)
		}
	}
	frame := func(sec float64) int { return int(math.Floor((sec+lag)/audio.RipFrameSec + 0.5)) }
	for i, n := range score.Notes {
		f := family
		if f < 0 {
			f = programFamily(n.Program)
		}
		ev := corpusEvent{Frame: frame(n.Start), End: frame(n.End), Drum: -1, MIDI: n.MIDI, Vel: vel(n.Vel), Wave: -1, Family: f}
		if heard != nil {
			ev.Vel = heard[i]
		}
		if tr := trackOf(tracks, n); tr != nil {
			ev.Cents = tr.cents(n.MIDI, ev.Frame, ev.End)
			placed += min(len(ev.Cents), 1)
		}
		lab.Events = append(lab.Events, ev)
	}
	for _, h := range hits {
		e := corpusEvent{Frame: frame(h.Start), End: frame(h.Start), Drum: int(h.Drum), Vel: vel(h.Vel), Wave: -1, Family: familyIndex("drums"), Key: h.Key}
		// a hit put on its sound whose onset reads no rise there draws none
		if r := onsetRise(flux, h.Start+lag+lagRise); lab.Lag != nil && e.Frame >= 0 && e.Frame < frames && r < hitBound {
			lab.Left = append(lab.Left, leftHit{Frame: e.Frame, Key: h.Key, Drum: e.Drum, Vel: h.Vel, Why: hitWhy[0], sec: h.Start, rise: r})
			continue
		}
		lab.Events = append(lab.Events, e)
	}
	lab.Events = slices.DeleteFunc(lab.Events, func(e corpusEvent) bool { return e.Frame < 0 || e.Frame >= frames })
	if lab.Drive != nil { // a driven note is as loud as the drive leaves it, not as it was played
		for i := range lab.Events {
			lab.Events[i].Vel = -1
		}
	}
	for i, to := range []*[]int{&lab.Beats, &lab.Downbeats} {
		for _, sec := range grid[i] {
			if f := frame(sec); sec+lag >= 0 && f < frames {
				*to = append(*to, f)
			}
		}
	}
	return lab, placed, writeJSON(base+".json", lab)
}

// readBeats reads a recording's beats and bar lines, in its own seconds, by what
// their file is: a MIDI file's under its time signatures and tempo map, or a JAMS
// file's beat_position annotation
func readBeats(file string) (beats, downbeats []float64, err error) {
	data, err := os.ReadFile(file)
	if err != nil {
		return nil, nil, err
	}
	if isMIDI(file) {
		score, err := audio.ReadMIDI(bytes.NewReader(data))
		if err != nil {
			return nil, nil, fmt.Errorf("%s: %w", file, err)
		}
		beats, downbeats = score.Beats(func(sec float64) float64 { return sec })
		return beats, downbeats, nil
	}
	if beats, downbeats, err = audio.ReadJAMSBeats(bytes.NewReader(data)); err != nil {
		return nil, nil, fmt.Errorf("%s: %w", file, err)
	}
	return beats, downbeats, nil
}

// pitchTrack is a recording's pitch as its collection annotates it, one voice's
// or one string's: the seconds of its samples, ascending, the Hz there, 0 where
// nothing is voiced, and the usual time between two, which its reach is told in
type pitchTrack struct {
	sec, hz []float64
	step    float64
	notes   [][3]float64 // a string's notes: start, end, pitch; nil for a voice, whose track is every note's
}

// readPitch reads a pitch track by what its file is: a JAMS file's strings, each
// pitch_contour annotation beside the note_midi annotation of its data_source or
// its place, or a CSV's one voice, seconds and Hz a row under any header
func readPitch(file string) ([]pitchTrack, error) {
	data, err := os.ReadFile(file)
	if err != nil {
		return nil, err
	}
	var tracks []pitchTrack
	if !bytes.HasPrefix(bytes.TrimSpace(data), []byte("{")) {
		rows, err := csv.NewReader(bytes.NewReader(data)).ReadAll()
		if err != nil {
			return nil, fmt.Errorf("%s: %w", file, err)
		}
		tracks = []pitchTrack{{}}
		for i, r := range rows {
			sec, err1 := strconv.ParseFloat(strings.TrimSpace(r[0]), 64)
			hz, err2 := strconv.ParseFloat(strings.TrimSpace(r[len(r)-1]), 64)
			if len(r) != 2 || (err1 != nil || err2 != nil) && i > 0 {
				return nil, fmt.Errorf("%s: row %d: want seconds and Hz", file, i+1)
			} else if err1 == nil && err2 == nil {
				tracks[0].sec, tracks[0].hz = append(tracks[0].sec, sec), append(tracks[0].hz, hz)
			}
		}
	} else {
		var jam jamsFile
		if err := json.Unmarshal(data, &jam); err != nil {
			return nil, fmt.Errorf("%s: %w", file, err)
		}
		of, seen := map[string]int{}, map[string]int{} // a string's track, and the annotations seen of a namespace
		for _, a := range jam.Annotations {
			if a.Namespace != "pitch_contour" && a.Namespace != "note_midi" {
				continue
			}
			key := cmp.Or(a.Meta.Source, strconv.Itoa(seen[a.Namespace]))
			seen[a.Namespace]++
			k, ok := of[key]
			if !ok {
				k, of[key] = len(tracks), len(tracks)
				tracks = append(tracks, pitchTrack{notes: [][3]float64{}})
			}
			obs, err := jamsData(a.Data)
			if err != nil {
				return nil, fmt.Errorf("%s: %s: %w", file, a.Namespace, err)
			}
			for _, o := range obs {
				var note float64
				sample := struct {
					Frequency float64
					Voiced    *bool
				}{}
				if a.Namespace == "note_midi" && json.Unmarshal(o.Value, &note) == nil {
					tracks[k].notes = append(tracks[k].notes, [3]float64{o.Time, o.Time + o.Duration, note})
				} else if a.Namespace == "pitch_contour" && json.Unmarshal(o.Value, &sample) == nil {
					if sample.Voiced != nil && !*sample.Voiced {
						sample.Frequency = 0
					}
					tracks[k].sec, tracks[k].hz = append(tracks[k].sec, o.Time), append(tracks[k].hz, sample.Frequency)
				}
			}
		}
	}
	for k := range tracks {
		tr := &tracks[k]
		if !slices.IsSorted(tr.sec) {
			return nil, fmt.Errorf("%s: a pitch track's seconds do not ascend", file)
		}
		var gaps []float64
		for i := 1; i < len(tr.sec); i++ {
			gaps = append(gaps, tr.sec[i]-tr.sec[i-1])
		}
		if slices.Sort(gaps); len(gaps) > 0 {
			tr.step = gaps[len(gaps)/2]
		}
	}
	if !slices.ContainsFunc(tracks, func(t pitchTrack) bool { return len(t.sec) > 0 }) {
		return nil, fmt.Errorf("%s: no pitch track: want a CSV of seconds and Hz, or a JAMS file's pitch_contour annotations", file)
	}
	return tracks, nil
}

// jamsFile is what is read of a JAMS file: its annotations, each by its namespace and
// the source it names
type jamsFile struct {
	Annotations []struct {
		Namespace string
		Data      json.RawMessage
		Meta      struct {
			Source string `json:"data_source"`
		} `json:"annotation_metadata"`
	}
}

// jamsObservation is one of a JAMS annotation's observations
type jamsObservation struct {
	Time, Duration float64
	Value          json.RawMessage
}

// jamsData reads an annotation's data, written as a list of observations or as a
// list a field
func jamsData(raw json.RawMessage) ([]jamsObservation, error) {
	var obs []jamsObservation
	if json.Unmarshal(raw, &obs) == nil {
		return obs, nil
	}
	var cols struct {
		Time, Duration []float64
		Value          []json.RawMessage
	}
	if err := json.Unmarshal(raw, &cols); err != nil {
		return nil, err
	}
	if len(cols.Duration) != len(cols.Time) || len(cols.Value) != len(cols.Time) {
		return nil, errors.New("its time, duration and value lists differ in length")
	}
	for i, t := range cols.Time {
		obs = append(obs, jamsObservation{t, cols.Duration[i], cols.Value[i]})
	}
	return obs, nil
}

// trackOf is the track that places a note: a voice's own, or that of the string
// whose notes hold one of its pitch sounding at its onset, a frame's slack before
// it, the nearest onset first; nil where none does
func trackOf(tracks []pitchTrack, n audio.RipNote) *pitchTrack {
	var best *pitchTrack
	off := math.Inf(1)
	for k := range tracks {
		tr := &tracks[k]
		if tr.notes == nil {
			return tr
		}
		for _, a := range tr.notes {
			if d := math.Abs(a[0] - n.Start); math.Abs(a[2]-float64(n.MIDI)) <= 0.5 && n.Start >= a[0]-audio.RipFrameSec && n.Start <= a[1] && d < off {
				best, off = tr, d
			}
		}
	}
	return best
}

// pitchTrackReach is how far from a sample a pitch track still speaks, in its
// steps: past the half a whole track leaves, short of the step a missing sample does
const pitchTrackReach = 0.75

// at is the track's pitch at sec as a MIDI number, NaN where it voices nothing: its
// nearest sample's when that is voiced and in reach, and on the line to the
// sample across sec when that one is voiced and no sample is missing between
func (p *pitchTrack) at(sec float64) float64 {
	near := sort.SearchFloat64s(p.sec, sec)
	far := near - 1
	if near == len(p.sec) || near > 0 && sec-p.sec[far] < p.sec[near]-sec {
		near, far = far, near
	}
	voiced := func(k int, from, reach float64) bool {
		return k >= 0 && k < len(p.sec) && p.hz[k] > 0 && math.Abs(p.sec[k]-from) <= reach*p.step
	}
	midi := func(k int) float64 { return 69 + 12*math.Log2(p.hz[k]/440) }
	switch {
	case !voiced(near, sec, pitchTrackReach):
		return math.NaN()
	case !voiced(far, p.sec[near], 2*pitchTrackReach) || p.sec[far] == p.sec[near]:
		return midi(near)
	}
	return midi(near) + (sec-p.sec[near])/(p.sec[far]-p.sec[near])*(midi(far)-midi(near))
}

// cents is where the track places a note at each frame from from to to, as
// noteCents an engine's: NaN at a frame it does not voice, or voices a semitone
// or more from the note, and nil for a note it places at no frame
func (p *pitchTrack) cents(midi, from, to int) centsList {
	out, placed := make(centsList, max(to-from, 1)), false
	for i := range out {
		c := math.Round((p.at(float64(from+i)*audio.RipFrameSec)-float64(midi))*1000) / 10
		if out[i] = math.NaN(); math.Abs(c) < 100 {
			out[i], placed = c, true
		}
	}
	if !placed {
		return nil
	}
	return out
}

// parseTempos reads a range lo-hi, six tempos spread over it, or a list a,b,c,
// each within the sequencer's range: the tempos a corpus cycles through.
func parseTempos(arg string) ([]int, error) {
	var tempos []int
	if lo, hi, ok := strings.Cut(arg, "-"); ok {
		a, err1 := strconv.Atoi(lo)
		b, err2 := strconv.Atoi(hi)
		if err1 != nil || err2 != nil || a > b {
			return nil, fmt.Errorf("tempos %q: want lo-hi or a,b,c", arg)
		}
		for i := range 6 {
			tempos = append(tempos, a+(b-a)*i/5)
		}
	} else {
		for _, f := range strings.Split(arg, ",") {
			n, err := strconv.Atoi(f)
			if err != nil {
				return nil, fmt.Errorf("tempos %q: want lo-hi or a,b,c", arg)
			}
			tempos = append(tempos, n)
		}
	}
	for _, t := range tempos {
		if t < audio.MinBPM || t > audio.MaxBPM {
			return nil, fmt.Errorf("tempos %q: %d outside %d to %d", arg, t, audio.MinBPM, audio.MaxBPM)
		}
	}
	return tempos, nil
}

// exportCorpus writes loops into dir: loop_NNN.wav as rendered, loop_NNN.bands as
// the band frames a model hears (frames, values a frame, float32 rows, little-endian),
// loop_NNN.json as its label and corpus.json naming the layout. A loop whose label
// and frames are on disk is kept, so a rerun goes on; a part writes no layout, and
// labels renders no loop, writes each label over, and the layout once all frames are.
func (s *Session) exportCorpus(dir string, o tuneOptions) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	loopFile := func(i int) string { return filepath.Join(dir, fmt.Sprintf("loop_%03d", i)) }
	written, kept, unheard := 0, 0, 0
	o.skip = func(i int) bool {
		if o.parts > 0 && i%o.parts != o.part {
			return true
		}
		_, whole := bandsLength(loopFile(i) + ".bands")
		if o.labels {
			if !whole {
				unheard++
			}
			return false
		}
		_, err := os.Stat(loopFile(i) + ".json") // written last, so its loop is whole
		if err == nil && whole {
			kept++
		}
		return err == nil && whole
	}
	var sampled, tonal, metered, starts, overlaps, arranged, kits, sectioned, ringing int
	var raised []float64
	err := s.eachLoop(o, func(i int, l tuneLoop) error {
		written++
		sampled, tonal = sampled+l.sampled, tonal+l.tonal
		if len(l.label.Kit) > 0 {
			kits++
		}
		if l.texture == "overlap" {
			overlaps++
		} else {
			arranged++
			if l.label.Bars > o.bars {
				sectioned++
			}
			if l.raised > 0 {
				raised = append(raised, l.raised)
			}
		}
		if slices.ContainsFunc(l.label.Events, func(e corpusEvent) bool { return e.Rings > 0 }) {
			ringing++
		}
		if l.label.Meter != "" {
			metered++
		}
		if len(l.label.Downbeats) > 0 && l.label.Downbeats[0] > 0 {
			starts++
		}
		base := loopFile(i)
		if !o.labels {
			if !o.nowav {
				if err := writeAudio(base+".wav", l.audio); err != nil {
					return err
				}
			}
			bands := audio.BandFrames(l.audio, audio.AudioSampleRate)
			if len(bands) != l.label.Frames {
				return fmt.Errorf("loop %d: %d frames heard, its label counted %d", i, len(bands), l.label.Frames)
			}
			if err := writeRows(base+".bands", bands); err != nil {
				return err
			}
		}
		return writeJSON(base+".json", l.label)
	})
	if err != nil {
		return err
	}
	if o.parts == 0 && unheard == 0 {
		man := newCorpusManifest(o.loops)
		if o.kits {
			man.StruckGenes = audio.StruckGeneNames()
		}
		if err := writeJSON(filepath.Join(dir, "corpus.json"), man); err != nil {
			return err
		}
	}
	how := "as rendered"
	if o.aug {
		how = "through a room, a mix, voices redrawn near the registered ones and a tuning off A440"
	}
	if arranged > 0 {
		how += fmt.Sprintf(", %d arranged over the keyboard, %d of them in two sections", arranged, sectioned)
		if len(raised) > 0 {
			how += fmt.Sprintf(", the softer raised to within %g dB of the other by its own sound in %d, by a median %.1f dB and %.1f at the most", sectionGap, len(raised), median(raised), slices.Max(raised))
		}
	}
	if ringing > 0 {
		how += fmt.Sprintf(", %d letting their plucked and struck notes ring", ringing)
	}
	if o.glide {
		how += ", a share of the arranged notes bending into the next or scooping and of the voices swaying"
	}
	if o.meters {
		how += fmt.Sprintf(", %d in other meters than 4/4 and %d starting part-way into a bar", metered, starts)
	}
	if overlaps > 0 {
		how += fmt.Sprintf(", %d of single notes overlapping and no beat", overlaps)
	}
	if o.kits {
		how += fmt.Sprintf(", %d with drums on a kit of %d to %d struck sounds drawn from the genome", kits, kitFewest, kitMost)
	}
	if o.codec {
		how += ", a third through a lossy codec"
	}
	if o.samples != nil {
		how += fmt.Sprintf(", %d of %d tonal part(s) on the recorded notes in %s", sampled, tonal, o.samples.dir)
	}
	if kept > 0 {
		how += fmt.Sprintf("; %d were there", kept)
	}
	if o.labels {
		how += "; their labels alone, over those there, and no loop rendered"
	}
	if unheard > 0 {
		how += fmt.Sprintf("; %d with no frames whole on disk, so no corpus.json", unheard)
	}
	if o.parts > 0 {
		how += fmt.Sprintf("; part %d of %d, so no corpus.json", o.part, o.parts)
	}
	fmt.Fprintf(s.out, "wrote %d loop(s) of %d bar(s) to %s, %s\n", written, o.bars, dir, how)
	return nil
}

// noteCents is where a note the voice played sits at each of its frames, in cents
// from its pitch's cell center, the loop's tuning in it, to a tenth: nil for a
// note that holds its pitch, which sits at the tuning throughout
func noteCents(v *audio.VoiceDef, e audio.RipEvent, start, dur, tuning float64, from, to int) []float64 {
	out, moves := make([]float64, max(to-from, 1)), false
	for i := range out {
		c := v.NoteCents(e.Bend, e.BendAt, dur, min(max(float64(from+i)*audio.RipFrameSec-start, 0), dur))
		out[i], moves = math.Round((tuning+c)*10)/10, moves || c != 0
	}
	if !moves {
		return nil
	}
	return out
}

// corpusCodecs are what recordings are stored in, at rates about those at which a
// corpus's one channel is as near its sound as a stereo download of Opus at 135
// kbps. A model that has only heard lossless renders flips notes on the noise and
// smeared attacks they leave.
var corpusCodecs = []struct {
	name, ext string
	kbps      []int
}{{"libopus", "opus", []int{64, 80, 96}}, {"libmp3lame", "mp3", []int{96, 112, 128}}, {"aac", "m4a", []int{48, 64, 80}}}

// corpusCodec is a codec at a rate, by its name in ffmpeg, and its files' extension
type corpusCodec struct {
	Name string `json:"name"`
	Kbps int    `json:"kbps"`
	ext  string
}

// drawCodec is the codec a loop goes through and back, a row of corpusCodecs at
// one of its rates for a third of them, nil for the rest
func drawCodec(rng *rand.Rand) *corpusCodec {
	if rng.IntN(3) != 0 {
		return nil
	}
	c := corpusCodecs[rng.IntN(len(corpusCodecs))]
	return &corpusCodec{c.name, c.kbps[rng.IntN(len(c.kbps))], c.ext}
}

// codecPass codes x and decodes it, the same length and in time, through a file
// since a container read from a pipe loses the codec's delay. Only a corpus needs ffmpeg.
func codecPass(x []float64, sampleRate int, c corpusCodec) ([]float64, error) {
	tmp, err := os.CreateTemp("", "corpus-*."+c.ext)
	if err != nil {
		return nil, err
	}
	tmp.Close()
	defer os.Remove(tmp.Name())
	rate := strconv.Itoa(sampleRate)
	raw := make([]byte, 8*len(x))
	for i, v := range x {
		binary.LittleEndian.PutUint64(raw[8*i:], math.Float64bits(v))
	}
	enc := exec.Command("ffmpeg", "-loglevel", "error", "-y", "-f", "f64le", "-ar", rate, "-ac", "1", "-i", "pipe:0", "-c:a", c.Name, "-b:a", fmt.Sprintf("%dk", c.Kbps), tmp.Name())
	enc.Stdin = bytes.NewReader(raw)
	if out, err := enc.CombinedOutput(); err != nil {
		return nil, fmt.Errorf("codec %s needs ffmpeg: %w: %s", c.Name, err, out)
	}
	out, err := exec.Command("ffmpeg", "-loglevel", "error", "-i", tmp.Name(), "-f", "f64le", "-ar", rate, "-ac", "1", "pipe:1").Output()
	if err != nil {
		return nil, fmt.Errorf("codec %s: %w", c.Name, err)
	}
	y := make([]float64, len(x))
	for i := range min(len(y), len(out)/8) {
		y[i] = math.Float64frombits(binary.LittleEndian.Uint64(out[8*i:]))
	}
	return y, nil
}

// bandsLength is the frames a loop's .bands holds by its header, false for a file
// that is not there, not whole or not of RipLayout's frames, its fine plane's
// bands then its sharp plane's: what a labels pass reads in place of a render
func bandsLength(file string) (int, bool) {
	f, err := os.Open(file)
	if err != nil {
		return 0, false
	}
	defer f.Close()
	var head [2]uint32
	st, err := f.Stat()
	if err != nil || binary.Read(f, binary.LittleEndian, &head) != nil || head[1] != 2*audio.RipBands || st.Size() != 8+4*int64(head[0])*int64(head[1]) {
		return 0, false
	}
	return int(head[0]), true
}

// writeRows writes rows of float32s as a corpus's frames and a judge's rows are:
// the rows and the values a row as two uint32s, then the rows, little-endian
func writeRows(file string, rows [][]float32) error {
	f, err := os.Create(file)
	if err != nil {
		return err
	}
	w := bufio.NewWriter(f)
	le := binary.LittleEndian
	values := 0
	if len(rows) > 0 {
		values = len(rows[0])
	}
	binary.Write(w, le, uint32(len(rows)))
	binary.Write(w, le, uint32(values))
	buf := make([]byte, 0, 4*values) // binary.Write would allocate one a row
	for _, row := range rows {
		buf, _ = binary.Append(buf[:0], le, row)
		w.Write(buf)
	}
	if err := w.Flush(); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// writeAudio writes a loop's sound as a WAV file
func writeAudio(file string, x []float64) error {
	f, err := os.Create(file)
	if err != nil {
		return err
	}
	werr := audio.WriteWAV(f, x)
	if cerr := f.Close(); werr == nil {
		werr = cerr
	}
	return werr
}

func writeJSON(file string, v any) error {
	data, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return os.WriteFile(file, data, 0o644)
}

func cmdBench(s *Session, a []string) error {
	o := tuneOptions{loops: 8, bars: 4, seed: 7, steady: true}
	verbose := false
words:
	for n := len(a); n > 0; n = len(a) {
		switch {
		case n > 1 && a[n-2] == "sampled":
			set, err := loadSampleSet(s.path(a[n-1]))
			if err != nil {
				return err
			}
			o.samples, a = set, a[:n-2]
		case a[n-1] == "verbose":
			verbose, a = true, a[:n-1]
		case a[n-1] == "meters":
			o.meters, a = true, a[:n-1]
		default:
			break words
		}
	}
	if len(a) > 2 {
		return fmt.Errorf("%q: want verbose, meters or sampled <dir>", a[2])
	}
	for i, p := range []*int{&o.loops, &o.bars} {
		if len(a) > i {
			n, err := strconv.Atoi(a[i])
			if err != nil || n < 1 || n > 256 {
				return fmt.Errorf("%q: want 1 to 256", a[i])
			}
			*p = n
		}
	}
	return s.bench(o, verbose)
}

// benchRow is one loop as one front end ripped it, for bench's verbose listing
type benchRow struct {
	what  string // index, tempo, meter, key, kind, parts and front end, in columns
	sc    audio.RipScore
	err   error
	heard string // the meter the rip read, when not the loop's
}

// benchTally sums the scores of the loops one front end ripped, and counts the
// rips that read the loop's meter, and those that read a bar of its steps (3/4
// for 6/8), the grid right under another label
type benchTally struct {
	sum           audio.RipScore
	n, heard, bar int
}

func (t *benchTally) add(sc audio.RipScore, want, read audio.Meter) {
	t.sum.Tempo, t.sum.Bars, t.sum.Drums = t.sum.Tempo+sc.Tempo, t.sum.Bars+sc.Bars, t.sum.Drums+sc.Drums
	t.sum.Melody, t.sum.Bass, t.sum.Total = t.sum.Melody+sc.Melody, t.sum.Bass+sc.Bass, t.sum.Total+sc.Total
	t.n++
	if read.String() == want.String() {
		t.heard++
	}
	if read.Steps() == want.Steps() {
		t.bar++
	}
}

func (t *benchTally) mean() audio.RipScore {
	d := float64(t.n)
	return audio.RipScore{Tempo: t.sum.Tempo / d, Bars: t.sum.Bars / d, Drums: t.sum.Drums / d, Melody: t.sum.Melody / d, Bass: t.sum.Bass / d, Total: t.sum.Total / d}
}

// bench grades the loaded models on fresh arranged loops at a steady tempo from
// a bar line, clean and augmented, by the mean of each rip's score against the
// loop's expected rip, so a trained model is measured before it is trusted with
// a recording; under meters each meter's mean with the rips that read it,
// verbose every loop. With no model loaded it refuses
func (s *Session) bench(o tuneOptions, verbose bool) error {
	type front struct {
		name string
		fe   audio.RipFrontEnd
	}
	if s.frontEnd == nil {
		return fmt.Errorf("bench grades the models: %w", errNoModels)
	}
	fronts := []front{{"model", s.frontEnd}}
	var rows []benchRow
	for _, aug := range []bool{false, true} {
		o.aug = aug
		loops, err := s.corpus(o)
		if err != nil {
			return err
		}
		kind := "clean"
		if aug {
			kind = "augmented"
		}
		for _, f := range fronts {
			var all benchTally
			byMeter := map[audio.Meter]*benchTally{}
			for i, l := range loops {
				r, err := audio.Ripper{Params: s.rip, FrontEnd: f.fe}.Samples(l.audio, audio.AudioSampleRate)
				var sc audio.RipScore
				heard := ""
				if err == nil {
					sc = audio.CompareRips(r, l.want)
					all.add(sc, l.meter, r.Meter)
					if byMeter[l.meter] == nil {
						byMeter[l.meter] = &benchTally{}
					}
					byMeter[l.meter].add(sc, l.meter, r.Meter)
					if r.Meter.String() != l.meter.String() {
						heard = r.Meter.String()
					}
				}
				if verbose {
					what := fmt.Sprintf("%3d %3d bpm %-4s %-3s %-14s %-9s %-34s %-8s", i, l.bpm, l.meter, noteName(l.root), scaleName(l.scale), kind, l.texture, f.name)
					rows = append(rows, benchRow{what: what, sc: sc, err: err, heard: heard})
				}
			}
			if all.n == 0 {
				fmt.Fprintf(s.out, "%s on %s loops: no rip\n", f.name, kind)
				continue
			}
			fmt.Fprintf(s.out, "%s on %d %s loop(s): %s\n", f.name, all.n, kind, benchScore(all.mean()))
			if !o.meters {
				continue
			}
			for _, row := range corpusMeters {
				if m := row.m; byMeter[m] != nil {
					t := byMeter[m]
					fmt.Fprintf(s.out, "  in %s, %d loop(s): %s, the meter read in %d, its bar in %d\n", m, t.n, benchScore(t.mean()), t.heard, t.bar)
				}
			}
		}
	}
	if !verbose {
		return nil
	}
	var ripped []benchRow
	for _, r := range rows {
		if r.err != nil {
			fmt.Fprintf(s.out, "loop  %s no rip (%v)\n", r.what, r.err)
			continue
		}
		fmt.Fprintf(s.out, "loop  %s %s%s\n", r.what, benchScore(r.sc), r.read())
		ripped = append(ripped, r)
	}
	slices.SortStableFunc(ripped, func(a, b benchRow) int { return cmp.Compare(a.sc.Total, b.sc.Total) })
	for _, r := range ripped[:min(3, len(ripped))] {
		fmt.Fprintf(s.out, "worst %s %s%s\n", r.what, benchScore(r.sc), r.read())
	}
	return nil
}

// read is the meter a row's rip read when not the loop's, as a listing ends it
func (r benchRow) read() string {
	if r.heard == "" {
		return ""
	}
	return ", read in " + r.heard
}

func benchScore(sc audio.RipScore) string {
	return fmt.Sprintf("%.3f (tempo %.2f bars %.2f drums %.2f melody %.2f bass %.2f)", sc.Total, sc.Tempo, sc.Bars, sc.Drums, sc.Melody, sc.Bass)
}

// search runs the generational engine over genes within bounds from start, a
// genome scored once, on ctx's workers: near, its first pool is start and sets
// a step from it, the step widening while the best betters and narrowing while
// it stalls, as the fit's; else draws across the ranges. A score under zero is a
// set refused. It returns the best, settled, and the start's score.
func (s *Session) search(ctx context.Context, o tuneOptions, over string, bounds []genetic.ParameterBounds, start []float64, near bool, eval genetic.EvaluatorFunc[[]float64, float64]) (genetic.Candidate[[]float64, float64], float64, error) {
	eval = genetic.Memoize(func(g []float64) string { return fmt.Sprint(g) }, eval)
	base := eval(ctx, start)
	fmt.Fprintf(s.out, "tuning over %s: the current parameters score %.3f\n", over, base)
	cfg := genetic.DefaultConfig()
	cfg.PoolSize, cfg.EliteCount, cfg.MaxIterations = o.pool, max(o.pool/8, 1), o.generations
	cfg.Seed = o.seed
	cfg.PerturbationRate, cfg.PerturbationStrength = 0.25, 0.15
	step := &genetic.BoundedPerturbator{Bounds: bounds, Boundary: genetic.BoundaryReflect}
	draw := func(rng *rand.Rand) []float64 {
		g := make([]float64, len(bounds))
		for i, b := range bounds {
			g[i] = b.Min + rng.Float64()*(b.Max-b.Min)
		}
		return g
	}
	if near {
		cfg.PerturbationStrength = nearStep
		draw = func(rng *rand.Rand) []float64 {
			g := slices.Clone(start)
			for try := 0; try < 8 && slices.Equal(g, start); try++ { // a draw that moved no gene is the start again
				step.Perturb(&g, cfg.PerturbationRate, nearStep, rng)
			}
			return g
		}
	}
	e := genetic.NewEngine[[]float64, float64](eval, draw, &genetic.TournamentSelector[[]float64, float64]{TournamentSize: 3},
		&genetic.UniformCombiner[[]float64, float64, float64]{MixProbability: 0.5}, step, cfg)
	e.SetSeeds([][]float64{slices.Clone(start)})
	if near {
		e.SetSchedule(genetic.AdaptiveStrength[float64](cfg.PerturbationRate, nearStep, 0.01, 0.4, 1.5))
	}
	say := func(p *genetic.Pool[[]float64, float64], gen int) bool {
		var sum float64
		passed := 0
		for _, m := range p.Members {
			if m.Score >= 0 {
				sum, passed = sum+m.Score, passed+1
			}
		}
		fmt.Fprintf(s.out, "generation %d: best %.3f mean %.3f", gen, p.Stats.BestScore, sum/float64(max(passed, 1)))
		if refused := len(p.Members) - passed; refused > 0 {
			fmt.Fprintf(s.out, " of %d, %d refused", passed, refused)
		}
		fmt.Fprintln(s.out)
		return false
	}
	e.SetTerminator(say)
	pool, err := e.Run(ctx)
	if err != nil {
		return genetic.Candidate[[]float64, float64]{}, 0, cmp.Or(s.stopped(), err)
	}
	say(pool, pool.Generation) // the engine's loop ends before the last one's turn
	return settled(ctx, pool.Members[0], start, base, eval), base, nil
}

// settled is a search's best with each gene whose move the score does not see
// back at the start's: a pool moves genes the truths cannot read, the heads'
// weights under a model without them, and they are not to be written by chance.
// Each is put back alone, side by side on ctx's workers; those that cost
// nothing go back together, or one at a time where together they cost.
func settled(ctx context.Context, best genetic.Candidate[[]float64, float64], start []float64, base float64, eval genetic.EvaluatorFunc[[]float64, float64]) genetic.Candidate[[]float64, float64] {
	back := func(data []float64, genes ...int) []float64 {
		out := slices.Clone(data)
		for _, k := range genes {
			out[k] = start[k]
		}
		return out
	}
	var moved []int
	for k := range best.Data {
		if best.Score > base && best.Data[k] != start[k] {
			moved = append(moved, k)
		}
	}
	alone := make([]float64, len(moved))
	genetic.Parallel(ctx, len(moved), func(ctx context.Context, i int) { alone[i] = eval(ctx, back(best.Data, moved[i])) })
	var unseen []int
	for i, k := range moved {
		if alone[i] >= best.Score {
			unseen = append(unseen, k)
		}
	}
	if all := back(best.Data, unseen...); len(unseen) > 0 {
		if score := eval(ctx, all); score >= best.Score {
			best.Data, best.Score = all, score
			return best
		}
	}
	for _, k := range unseen {
		one := back(best.Data, k)
		if score := eval(ctx, one); score >= best.Score {
			best.Data, best.Score = one, score
		}
	}
	return best
}

// nearStep is the step a search near its start opens with, a share of each
// gene's range, as the voice fit's
const nearStep = 0.1

// keepRip writes p and listens with it from now on when its score beats the
// current parameters' base
func (s *Session) keepRip(file string, p audio.RipParams, score, base float64) error {
	if score <= base {
		fmt.Fprintf(s.out, "nothing beat the current parameters (%.3f); they stay\n", base)
		return nil
	}
	file, err := saveFile(file, s.ripSrc, s.files.ripTarget)
	if err != nil {
		return err
	}
	data, err := audio.MarshalRipParams(p)
	if err != nil {
		return err
	}
	if err := os.WriteFile(file, data, 0o644); err != nil {
		return err
	}
	s.rip, s.ripSrc = p, file
	fmt.Fprintf(s.out, "wrote %s: score %.3f, was %.3f; rip listens with it from now on\n", file, score, base)
	return nil
}

// modelGenes are the parameters a front end's strikes are decoded by, the bass
// line's own path among them, which tune truth searches; second_voice and cross
// part two lines of salience, which such a front end's register never reaches
var modelGenes = []func(*audio.RipParams) *float64{
	func(p *audio.RipParams) *float64 { return &p.Strike },
	func(p *audio.RipParams) *float64 { return &p.StrikeLow },
	func(p *audio.RipParams) *float64 { return &p.StrikeHold },
	func(p *audio.RipParams) *float64 { return &p.StrikeGap },
	func(p *audio.RipParams) *float64 { return &p.StrikeAgain },
	func(p *audio.RipParams) *float64 { return &p.Release },
	func(p *audio.RipParams) *float64 { return &p.Voicing },
	func(p *audio.RipParams) *float64 { return &p.MinNote },
	func(p *audio.RipParams) *float64 { return &p.MinPiano },
	func(p *audio.RipParams) *float64 { return &p.MinSung },
	func(p *audio.RipParams) *float64 { return &p.Jump },
	func(p *audio.RipParams) *float64 { return &p.Switch },
	func(p *audio.RipParams) *float64 { return &p.Retrigger },
}

// drumGenes is what tune truth searches beside them when a truth gives strikes,
// the bar a hit rises to against its drum's loudest and, where the models hear what
// is struck, that of a strike; barGenes when one gives bars: the tempo's prior,
// combs and cuts, the beats' tightness, the bar lines' weights and the meter's
// margins, the joint path's costs and levels and the grid's choice
var drumGenes = []func(*audio.RipParams) *float64{
	func(p *audio.RipParams) *float64 { return &p.OnsetMin },
	func(p *audio.RipParams) *float64 { return &p.Struck },
}

var barGenes = []func(*audio.RipParams) *float64{
	func(p *audio.RipParams) *float64 { return &p.TempoPrior },
	func(p *audio.RipParams) *float64 { return &p.TempoWidth },
	func(p *audio.RipParams) *float64 { return &p.Tightness },
	func(p *audio.RipParams) *float64 { return &p.TempoComb },
	func(p *audio.RipParams) *float64 { return &p.BeatComb2 },
	func(p *audio.RipParams) *float64 { return &p.BeatComb3 },
	func(p *audio.RipParams) *float64 { return &p.BeatComb4 },
	func(p *audio.RipParams) *float64 { return &p.BeatCut2 },
	func(p *audio.RipParams) *float64 { return &p.BeatCut3 },
	func(p *audio.RipParams) *float64 { return &p.BarLine },
	func(p *audio.RipParams) *float64 { return &p.BarBeat },
	func(p *audio.RipParams) *float64 { return &p.BarAccent },
	func(p *audio.RipParams) *float64 { return &p.BarHead },
	func(p *audio.RipParams) *float64 { return &p.BarMove },
	func(p *audio.RipParams) *float64 { return &p.MeterMargin },
	func(p *audio.RipParams) *float64 { return &p.MeterHead },
	func(p *audio.RipParams) *float64 { return &p.RepeatMargin },
	func(p *audio.RipParams) *float64 { return &p.NearMargin },
	func(p *audio.RipParams) *float64 { return &p.NearRepeat },
	func(p *audio.RipParams) *float64 { return &p.JointMove },
	func(p *audio.RipParams) *float64 { return &p.JointBeat },
	func(p *audio.RipParams) *float64 { return &p.JointLine },
	func(p *audio.RipParams) *float64 { return &p.JointMargin },
	func(p *audio.RipParams) *float64 { return &p.GridMargin },
}

// field copies a parameter from one set to another
func field(at func(*audio.RipParams) *float64) func(to, from *audio.RipParams) {
	return func(to, from *audio.RipParams) { *at(to) = *at(from) }
}

// geneOf is where a parameter stands in Genes' order, which names none
func geneOf(at func(*audio.RipParams) *float64) int {
	var p audio.RipParams
	*at(&p) = 1
	return slices.Index(p.Genes(), 1)
}

// genePart is a part tune truth's genes word names, with its genes
type genePart struct {
	name  string
	genes []func(*audio.RipParams) *float64
}

// names is a part's genes as rip.toml names them
func (p genePart) names() []string { return geneNames(p.genes) }

// geneParts are the parts tune truth's genes word names
var geneParts = []genePart{{"notes", modelGenes}, {"drums", drumGenes}, {"bars", barGenes}}

// geneNames is each parameter's key in rip.toml, which the genes word takes
func geneNames(genes []func(*audio.RipParams) *float64) []string {
	var p audio.RipParams
	v, out := reflect.ValueOf(&p).Elem(), make([]string, len(genes))
	for k, at := range genes {
		for i := range v.NumField() {
			if v.Field(i).Addr().Interface() == any(at(&p)) {
				out[k], _, _ = strings.Cut(v.Type().Field(i).Tag.Get("toml"), ",")
			}
		}
	}
	return out
}

// parseGenes is the genes a genes word names, a part's name standing for its own
func parseGenes(w string) ([]string, error) {
	var out []string
	for _, name := range strings.Split(w, ",") {
		n := len(out)
		for _, p := range geneParts {
			for _, g := range p.names() {
				if name == p.name || name == g {
					out = append(out, g)
				}
			}
		}
		if len(out) == n {
			known := make([]string, len(geneParts))
			for i, p := range geneParts {
				known[i] = p.name + " (" + strings.Join(p.names(), ", ") + ")"
			}
			return nil, fmt.Errorf("genes %q: want parts or their genes as rip.toml names them, by commas: %s", name, strings.Join(known, ", "))
		}
	}
	return out, nil
}

// tuneTruth searches the decoders' parameters against the recordings a list
// names, each heard once through fe or read back from o.frames, what a rip reads
// of it held up to o.hold GB and the rest read again: modelGenes, drumGenes where
// a truth gives strikes and barGenes where one gives bars, of them those o.genes
// names, the rest held. A set scores the mean of its conditions' scores (scores).
func (s *Session) tuneTruth(o tuneOptions, list, file string, fe audio.RipFrontEnd) error {
	takes, conds, err := readTruthList(list, fe, o.frames, s.earSum)
	if err != nil {
		return err
	}
	by := s.keptBy(o.frames, fe)
	half, err := s.halfOf(o.half, by)
	if err != nil {
		return err
	}
	// every phase, the search's candidates and each one's takes, on the threads given
	ahead := runtime.GOMAXPROCS(0)
	ctx := genetic.WithWorkers(s.stopCtx(), ahead)
	// the current parameters' rips hear every recording and read every
	// transcript, as many at once as the workers, each held after while o.hold
	// has room in the list's order: one heard ahead waits with its sound for
	// those before it, none starts more than the workers ahead of them, and a
	// take whose frames an earlier one keeps waits for it and reads them back
	keptBy, keeper := make([]int, len(takes)), map[string]int{}
	for i, t := range takes {
		if j, ok := keeper[t.file]; ok && t.file != "" {
			keptBy[i] = j
		} else {
			keptBy[i], keeper[t.file] = i, i
		}
	}
	cur, sums, read, halved := s.rip, make([]truthCount, len(conds)), 0, 0
	var sec, inHand float64 // the list's seconds of sound, and those held
	var held int            // the bytes held
	var letGo, heard bool   // of the takes let go: any, one its ear heard
	type heardTake struct {
		snd  *takeSound
		c    truthCount
		err  error
		done bool
	}
	got, decided := make([]heardTake, len(takes)), 0
	pass, failed := context.WithCancel(ctx)
	defer failed()
	var mu sync.Mutex
	room := sync.NewCond(&mu)
	var first error
	commit := func(i int) error { // mu held
		t, h := takes[i], &got[i]
		if h.err != nil {
			return h.err
		}
		if h.c.notes.given+h.c.drums.given+h.c.struck.own.given+h.c.lines == 0 {
			return fmt.Errorf("%s: no notes, hits or bars given", t.truthFile)
		}
		t.given, sums[t.cond] = h.c, sums[t.cond].plus(h.c)
		if h.snd.ear.read {
			read++
		}
		if h.snd.ear.halved {
			halved++
		}
		d := float64(len(h.snd.x)) / audio.RipRate
		sec += d
		if b := h.snd.bytes(); held+b <= int(o.hold*1e9) {
			t.held, held, inHand = h.snd, held+b, inHand+d
		} else {
			letGo, heard = true, heard || h.snd.ear.f != nil
		}
		h.snd = nil
		return nil
	}
	genetic.Parallel(pass, len(takes), func(_ context.Context, i int) {
		mu.Lock()
		for (i >= decided+ahead || keptBy[i] < i && !got[keptBy[i]].done) && first == nil && pass.Err() == nil {
			room.Wait()
		}
		stop := first != nil || pass.Err() != nil
		mu.Unlock()
		if stop {
			return
		}
		t := takes[i]
		t.judge, t.kinds, t.by, t.half = s.judge, s.kinds, by, half
		h := heardTake{}
		if h.snd, h.err = t.sound(); h.err == nil {
			h.c, h.err = t.count(h.snd, cur, s.lead)
			if kerr := h.snd.ear.keep(); h.err == nil {
				h.err = kerr
			}
		}
		h.done = true
		mu.Lock()
		got[i] = h
		for ; first == nil && decided < len(takes) && got[decided].done; decided++ {
			if first = commit(decided); first != nil {
				failed()
			}
		}
		room.Broadcast()
		mu.Unlock()
	})
	if err := cmp.Or(s.stopped(), first); err != nil {
		return err
	}
	var all truthCount
	for _, c := range sums {
		all = all.plus(c)
	}
	parts := []genePart{geneParts[0]}
	if all.drums.given+all.struck.own.given > 0 {
		parts = append(parts, geneParts[1])
	}
	if all.lines > 0 {
		parts = append(parts, geneParts[2])
	}
	// the genes free, by name, by their place in Genes' order and by their fields
	var names []string
	var at []int
	var fields []func(to, from *audio.RipParams)
	for _, p := range parts {
		for k, g := range p.names() {
			if o.genes != nil && !slices.Contains(o.genes, g) || g == "struck" && all.struck.read == 0 {
				continue
			}
			names, at, fields = append(names, g), append(at, geneOf(p.genes[k])), append(fields, field(p.genes[k]))
		}
	}
	if len(at) == 0 {
		return errors.New("genes: none named is searched here, the drums' only where a truth gives strikes, struck where the models hear them too and the bars' where one gives bars")
	}
	ranges, now := audio.RipGeneRanges(), cur.Genes()
	bounds, start := make([]genetic.ParameterBounds, len(at)), make([]float64, len(at))
	for k, i := range at {
		bounds[k], start[k] = genetic.ParameterBounds{Min: ranges[i][0], Max: ranges[i][1]}, now[i]
	}
	// a candidate is the current set with its free genes read back as rip.toml
	// holds them; a held gene stays as the current holds it, in its range or not
	params := func(data []float64) audio.RipParams {
		g := cur.Genes()
		for k, i := range at {
			g[i] = data[k]
		}
		read, p := audio.RipParamsFromGenes(g), cur
		for _, f := range fields {
			f(&p, &read)
		}
		return p
	}
	if o.frames != "" {
		fmt.Fprintf(s.out, "%d recording(s) heard and their frames kept in %s, %d read back from it\n", len(takes)-read, o.frames, read)
		if half != nil {
			fmt.Fprintln(s.out, half.says(halved))
		}
	}
	rest := "all held"
	if letGo {
		rest = "the rest read again as each is ripped from its recording"
		switch {
		case heard && o.frames != "":
			rest += ", its frames read back from " + o.frames
		case heard:
			rest += ", its frames heard again"
		}
	}
	fmt.Fprintf(s.out, "%.0f s of sound in %d recording(s), %.0f s of it held between rips in %.2f GB of hold's %g; %s\n", sec, len(takes), inHand, float64(held)/1e9, o.hold, rest)
	var free []string
	for _, p := range geneParts {
		own := p.names()
		in := slices.DeleteFunc(slices.Clone(own), func(g string) bool { return !slices.Contains(names, g) })
		if len(in) == len(own) {
			in = []string{p.name} // a part whole by its name
		}
		free = append(free, in...)
	}
	if o.generations > 0 {
		fmt.Fprintf(s.out, "the genes free: %s; the rest held at the current parameters\n", strings.Join(free, ", "))
	}
	before := scores(sums, sums, o.weigh)
	// a take let go that cannot be read again refuses every set after it and
	// ends the search, which writes nothing
	var lost error
	score := func(ctx context.Context, data []float64) float64 {
		if s.stopped() != nil {
			return math.Inf(-1)
		}
		counts, err := conditionCounts(ctx, takes, len(conds), params(data), s.lead)
		if err != nil {
			mu.Lock()
			if ctx.Err() == nil { // a stop loses nothing
				lost = cmp.Or(lost, err)
			}
			mu.Unlock()
			return math.Inf(-1)
		}
		return guarded(scores(counts, sums, o.weigh), before, o.guard)
	}
	given := fmt.Sprintf("%d recording(s) of %d condition(s) against %d note(s), %d hit(s), %d bar line(s) and %d beat(s) given",
		len(takes), len(conds), all.notes.given, all.drums.given, all.lines, all.beats)
	var weighing string
	if len(o.weigh) > 0 {
		weighing = ", weighing its " + strings.Join(o.weigh, ", ")
	}
	// a reading, over no generations, searches nothing: its best is the current
	// parameters, scored from the counts in hand as a search scores its start
	base := guarded(before, before, o.guard)
	best := genetic.Candidate[[]float64, float64]{Data: start, Score: base}
	if o.generations == 0 {
		fmt.Fprintf(s.out, "reading %s%s: the current parameters score %.3f; no set is searched or written\n", given, weighing, base)
	} else {
		best, base, err = s.search(ctx, o, fmt.Sprintf("%s, a set refused that takes over %g from a score%s", given, o.guard, weighing), bounds, start, true, score)
		if err = cmp.Or(s.stopped(), err, lost); err != nil {
			return err
		}
	}
	after := sums
	if best.Score > base {
		if after, err = conditionCounts(ctx, takes, len(conds), params(best.Data), s.lead); err != nil {
			return cmp.Or(s.stopped(), err)
		}
	}
	rate, struckRate := all.hitRate(), all.struck.rate()
	for c, name := range conds {
		if sums[c].notes.given > 0 {
			fmt.Fprintf(s.out, "%s: F1 %.3f before, %.3f after\n", name, sums[c].notes.f1(), after[c].notes.f1())
			if was, now := sums[c].sounding, after[c].sounding; was.given > 0 {
				fmt.Fprintf(s.out, "%s: by the pitch that sounds F1 %.3f before, %.3f after, %d and %d found of %d given, %d moved a semitone or more\n",
					name, was.f1(), now.f1(), was.hits, now.hits, was.given, sums[c].moved)
			}
			if was := loudWords(sums[c].byLoud); was != "" {
				fmt.Fprintf(s.out, "%s: found by how far under its recording's loudest note given, %s before; %s after\n", name, was, loudWords(after[c].byLoud))
			}
		} else if sums[c].noteless > 0 {
			fmt.Fprintf(s.out, "%s: notes %.1f a minute before, %.1f after, heard where none plays\n", name, float64(sums[c].notes.heard)/sums[c].noteless, float64(after[c].notes.heard)/sums[c].noteless)
		}
		if was, ok := sums[c].drumScore(sums[c], rate); ok {
			now, _ := after[c].drumScore(sums[c], rate)
			if sums[c].drums.given > 0 {
				fmt.Fprintf(s.out, "%s: drums F1 %.3f before, %.3f after\n", name, was, now)
			} else {
				wasDropped, _ := sums[c].dropped()
				nowDropped, _ := after[c].dropped()
				fmt.Fprintf(s.out, "%s: drums %.3f before, %.3f after: %.1f and %.1f hit(s) a minute heard where none plays, %.1f and %.1f more its kind dropped, against %.0f given elsewhere\n",
					name, was, now, float64(sums[c].drums.heard)/sums[c].drumless, float64(after[c].drums.heard)/sums[c].drumless,
					float64(wasDropped)/sums[c].drumless, float64(nowDropped)/sums[c].drumless, rate)
			}
			fmt.Fprintf(s.out, "%s: by drum before %s; after %s\n", name, drumFigures(sums[c].byDrum, countedName), drumFigures(after[c].byDrum, countedName))
			if was := drumFigures(sums[c].byCymbal, audio.InstrumentName); was != "" { // which cymbal, where any is given or heard
				fmt.Fprintf(s.out, "%s: by cymbal before %s; after %s\n", name, was, drumFigures(after[c].byCymbal, audio.InstrumentName))
			}
			if was := sums[c].claps.words(); was != "" {
				fmt.Fprintf(s.out, "%s: by clap before %s; after %s\n", name, was, after[c].claps.words())
			}
		}
		if k := sums[c].kinds; len(k) > 0 {
			var read []string
			for _, kind := range slices.Sorted(maps.Keys(k)) {
				read = append(read, fmt.Sprintf("%s %d", kind, k[kind]))
			}
			was, by := sums[c].dropped()
			now, _ := after[c].dropped()
			fmt.Fprintf(s.out, "%s: read as %s, %d and %d hit(s) dropped by a kind no drum plays in (%s before)\n", name, strings.Join(read, ", "), was, now, by)
		}
		if was, now := sums[c].struck, after[c].struck; was.by.given > 0 {
			fmt.Fprintf(s.out, "%s: struck F1 %.3f before, %.3f after, the lines' hits %.3f, %.3f, by time alone over %d instant(s) given; each of their %d strike(s) its own hit, %.3f, %.3f, the lines' %.3f, %.3f, and one hit an instant %.3f at most\n",
				name, was.by.f1(), now.by.f1(), was.lines.f1(), now.lines.f1(), was.by.given, was.own.given, was.own.f1(), now.own.f1(), was.linesOwn.f1(), now.linesOwn.f1(), was.most())
		} else if was.quiet > 0 {
			fmt.Fprintf(s.out, "%s: struck %.1f strike(s) a minute before, %.1f after, the lines' hits %.1f, %.1f, heard where none plays, against %.0f instant(s) given elsewhere\n",
				name, float64(was.own.heard)/was.quiet, float64(now.own.heard)/was.quiet, float64(was.linesOwn.heard)/was.quiet, float64(now.linesOwn.heard)/was.quiet, struckRate)
		}
		if sums[c].lines > 0 {
			l, b := sums[c].shares()
			la, ba := after[c].shares()
			e, ea := sums[c].edges, after[c].edges
			fmt.Fprintf(s.out, "%s: bars %.3f before, %.3f after: downbeats on a line %.3f, %.3f, beats on a beat %.3f, %.3f; of those before the first downbeat %d, %d of %d lost, after the last %d, %d of %d\n",
				name, sums[c].bars(), after[c].bars(), l, la, b, ba, e[1], ea[1], e[0], e[3], ea[3], e[2])
		}
		pw, pn := sums[c].paths, after[c].paths
		fmt.Fprintf(s.out, "%s: grids tracked %d before, %d after, joint %d, %d, cues %d, %d\n", name,
			pw[audio.PathTracked], pn[audio.PathTracked], pw[audio.PathJoint], pn[audio.PathJoint], pw[audio.PathCues], pn[audio.PathCues])
		var lacks []string
		for _, rd := range readings {
			switch {
			case rd.given(sums[c]):
				fmt.Fprintf(s.out, "%s: %s %.3f before, %.3f after, of %s\n", name, rd.name, rd.score(sums[c]), rd.score(after[c]), rd.of(sums[c]))
				if rd.beside == nil {
					break
				}
				if was, now := rd.beside(sums[c]), rd.beside(after[c]); was == now {
					fmt.Fprintf(s.out, "%s: %s %s, before and after\n", name, rd.name, was)
				} else {
					fmt.Fprintf(s.out, "%s: %s %s before; %s after\n", name, rd.name, was, now)
				}
			case rd.over(sums[c]):
				lacks = append(lacks, rd.name)
			}
		}
		if len(lacks) > 0 {
			fmt.Fprintf(s.out, "%s: no %s given\n", name, strings.Join(lacks, ", "))
		}
		was, now := stageLines(sums[c].stages, sums[c].unsaid), stageLines(after[c].stages, after[c].unsaid)
		for i, l := range was {
			if i < len(now) && l == now[i] {
				fmt.Fprintf(s.out, "%s: %s %s, before and after\n", name, l[0], l[1])
			} else if i < len(now) {
				fmt.Fprintf(s.out, "%s: %s %s before; %s after\n", name, l[0], l[1], now[i][1])
			}
		}
	}
	if o.generations == 0 {
		return nil
	}
	if err := s.keepRip(file, params(best.Data), best.Score, base); err != nil || best.Score <= base {
		return err
	}
	moved := params(best.Data).Genes()
	for k, g := range names {
		if i := at[k]; moved[i] != now[i] {
			fmt.Fprintf(s.out, "%s moved from %v to %v\n", g, now[i], moved[i]) // as rip.toml writes them
		}
	}
	return nil
}

// guarded is a set's score: the mean of its scores, or for a set that takes
// more than guard from any of them at the start, the most it takes under zero,
// so every set that passes scores over every set refused
func guarded(got, start []float64, guard float64) float64 {
	var sum, cost float64
	for c := range got {
		sum, cost = sum+got[c], max(cost, start[c]-got[c])
	}
	if cost > guard {
		return -cost
	}
	return sum / float64(len(got))
}

// heardOnce hears one recording once, or reads the frames kept in file: valid
// while the front end it wraps ignores the parameters, as the model does, so a
// search over the decoders pays them alone; a recording whose passage the ear
// lifts (audio.RipLift) keeps its frames under the lift's checksum, so none an ear
// that lifted it otherwise, or not at all, kept is read for it; and one whose kept
// frames lack the kit's pieces its front end gives is heard again (lacksPieces)
type heardOnce struct {
	fe   audio.RipFrontEnd
	file string // where the frames are kept between runs, "" for nowhere
	by   *keptBy
	half *halfKept
	once sync.Once
	f    *audio.RipFrames
	read bool // the frames came from file
	err  error
	// halved is whether one model alone heard it, the other's half taken from half's
	halved bool
}

func (h *heardOnce) Hear(x []float64, rate int, p audio.RipParams) (*audio.RipFrames, error) {
	h.once.Do(func() {
		if lift := audio.RipLift(audio.Resample(x, rate, audio.RipRate)); lift != nil && h.file != "" {
			b := make([]byte, 0, 8*len(lift))
			for _, g := range lift {
				b = binary.LittleEndian.AppendUint64(b, math.Float64bits(g))
			}
			sum := sha256.Sum256(b)
			h.file = fmt.Sprintf("%s-lift%x.frames", strings.TrimSuffix(h.file, ".frames"), sum[:8])
		}
		if h.f = readFrames(h.file); h.f != nil && !lacksPieces(h.f, h.fe) {
			h.read = true
		} else if h.f, h.err = h.half.hear(h.file, x, rate); h.f != nil || h.err != nil {
			h.halved = h.f != nil
		} else {
			h.f, h.err = (audio.Ripper{Params: p, FrontEnd: h.fe}).Hear(x, rate)
		}
	})
	return h.f, h.err
}

// lacksPieces says whether kept frames lack the kit's pieces fe gives: gob reads a
// field a file lacks as none, so frames kept before the pieces were read hold no
// tom and no cymbal, those kept before the cymbals were told apart not which, and
// those before a clap was heard none
func lacksPieces(f *audio.RipFrames, fe audio.RipFrontEnd) bool {
	g, ok := fe.(interface{ Gives(head string) bool })
	return ok && (f.Pieces[0] == nil && g.Gives(ripmodels.HeadTom) || f.Cymbals[0] == nil && g.Gives(ripmodels.HeadCrash) || f.Clap == nil && g.Gives(ripmodels.HeadClap))
}

// framesFile is where dir keeps what models heard of a recording: named by the
// checksums of its file and of the weight files, with the mark of the ear
func framesFile(dir string, sum [sha256.Size]byte, weights string) (string, error) {
	name := filepath.Join(dir, fmt.Sprintf("%x-%s", sum[:8], pairName(weights)))
	if _, err := os.Stat(name + ".frames"); err == nil { // without the ear's mark: frames heard whole, by Forward
		return "", fmt.Errorf("%s.frames: kept by a build that heard a recording whole, not by the ear; give frames a folder of its own", name)
	}
	return name + "-ear.frames", nil
}

// keptPair is what a folder of kept frames says of the models that heard them, a
// file a pair, <the frames' name for it>.json: each weight file's checksum, and what
// the front end that heard through it says of a fixed sound (ripmodels' Print)
type keptPair struct {
	Models, Prints []string
}

// pairName is how a file of kept frames names the models that heard it
func pairName(weights string) string { return fmt.Sprintf("%.16s", weights) }

// modelRole says which model of a pair the i-th is
func modelRole(i int) string { return [...]string{"frame", "notes"}[i] }

// keptBy is the loaded models as they keep frames in a folder
type keptBy struct {
	dir, name string
	pair      func() keptPair // theirs, printed once asked
	once      sync.Once
	err       error
}

// keptBy is s's models keeping frames in dir; nil for no folder or another front end
func (s *Session) keptBy(dir string, front audio.RipFrontEnd) *keptBy {
	fe, ok := front.(*ripmodels.FrontEnd)
	if dir == "" || !ok || fe != s.frontEnd {
		return nil
	}
	return &keptBy{dir: dir, name: pairName(s.earSum), pair: sync.OnceValue(func() keptPair {
		p := keptPair{Models: s.modelSums}
		for i := range fe.Models {
			p.Prints = append(p.Prints, fmt.Sprintf("%x", fe.Print(i)))
		}
		return p
	})}
}

// record makes the folder say whose frames it is about to hold, once a run: a pair
// it names already must print as this one does, and frames of this pair it does not
// name, which a build before the record kept, leave it unnamed
func (k *keptBy) record() error {
	if k == nil {
		return nil
	}
	k.once.Do(func() {
		// the frames first: whoever wrote one had named its pair before
		was, _ := filepath.Glob(filepath.Join(k.dir, "*-"+k.name+"-ear*.frames"))
		file := filepath.Join(k.dir, k.name+".json")
		if data, err := os.ReadFile(file); err == nil {
			var p keptPair
			if k.err = json.Unmarshal(data, &p); k.err == nil && !slices.Equal(p.Prints, k.pair().Prints) {
				k.err = fmt.Errorf("%s: another build's front end heard the frames kept there; give frames a folder of its own", k.dir)
			}
			return
		}
		if len(was) > 0 {
			return
		}
		part := fmt.Sprintf("%s.%d.part", file, os.Getpid())
		if k.err = writeJSON(part, k.pair()); k.err == nil {
			k.err = os.Rename(part, file)
		}
	})
	return k.err
}

// halfKept is a folder of frames kept through a pair one of whose models is
// loaded: own alone hears a recording kept there, the other's half taken as it is
type halfKept struct {
	fe        *ripmodels.FrontEnd
	dir, pair string // the folder, and its pair as its files name it
	mine      string // this pair as they name it
	own       int
	sum       string // the checksum of the model the two share
}

// halfOf is the pair whose frames dir keeps, one of its models by's; nil for no dir.
// It refuses frames of neither model, of both, of a front end that hears otherwise
// through the one shared, or that do not say whose they are.
func (s *Session) halfOf(dir string, by *keptBy) (*halfKept, error) {
	if dir == "" || by == nil {
		return nil, nil
	}
	if len(s.modelSums) != 2 {
		return nil, fmt.Errorf("half %s: the root holds %d model(s), and a half is one of two", dir, len(s.modelSums))
	}
	files, _ := filepath.Glob(filepath.Join(dir, "*.json"))
	var why []string
	for _, file := range files {
		data, err := os.ReadFile(file)
		if err != nil {
			return nil, err
		}
		var p keptPair
		if json.Unmarshal(data, &p) != nil || len(p.Models) != 2 || len(p.Prints) != 2 {
			continue
		}
		for i, sum := range p.Models {
			switch {
			case sum != s.modelSums[i]:
				why = append(why, fmt.Sprintf("its %s model %.16s is not %.16s, the one loaded", modelRole(i), sum, s.modelSums[i]))
			case p.Models[1-i] == s.modelSums[1-i]:
				return nil, fmt.Errorf("half %s: its frames are both of this pair's models': frames %[1]s reads them", dir)
			case p.Prints[i] != by.pair().Prints[i]:
				why = append(why, fmt.Sprintf("its %s model is the one loaded, and another build's front end heard through it", modelRole(i)))
			default:
				return &halfKept{fe: s.frontEnd, dir: dir, pair: strings.TrimSuffix(filepath.Base(file), ".json"), mine: by.name, own: 1 - i, sum: sum}, nil
			}
		}
	}
	if len(why) == 0 {
		why = []string{"it does not say which models heard its frames"}
	}
	return nil, fmt.Errorf("half %s: no half of its frames is this pair's: %s", dir, strings.Join(why, "; "))
}

// says is what a run took from half's folder, n recordings' halves
func (k *halfKept) says(n int) string {
	return fmt.Sprintf("%d of those heard by the %s model alone, the %s model's half taken from %s, where the same model %.16s heard them", n, modelRole(k.own), modelRole(1-k.own), k.dir, k.sum)
}

// hear is a recording's frames where k's folder keeps them through its pair, the
// own model hearing it beside the other's half; file is where this pair's are kept.
// Nil where k is none, the folder keeps none, or what it keeps lacks a kit's pieces
func (k *halfKept) hear(file string, x []float64, rate int) (*audio.RipFrames, error) {
	if k == nil {
		return nil, nil
	}
	kept := readFrames(filepath.Join(k.dir, strings.Replace(filepath.Base(file), "-"+k.mine+"-", "-"+k.pair+"-", 1)))
	if kept == nil || k.own == 1 && lacksPieces(kept, k.fe) {
		return nil, nil
	}
	return k.fe.HearHalf(x, rate, k.own, kept)
}

// keep writes what h heard to its file, where it has one and the frames did
// not come from it: a take's first rip keeps them, one read again never writes
func (h *heardOnce) keep() error {
	if h.file == "" || h.read || h.f == nil {
		return nil
	}
	if err := h.by.record(); err != nil {
		return err
	}
	return writeFrames(h.file, h.f)
}

// readFrames is the frames a file keeps, nil when it holds none whole
func readFrames(file string) *audio.RipFrames {
	f, err := os.Open(file)
	if err != nil {
		return nil
	}
	defer f.Close()
	var fr audio.RipFrames
	if gob.NewDecoder(bufio.NewReader(f)).Decode(&fr) != nil {
		return nil
	}
	return &fr
}

// writeFrames keeps a model's frames in file, whole or not at all: every field
// a model fills is exported, which is all gob writes
func writeFrames(file string, fr *audio.RipFrames) error {
	tmp, err := os.CreateTemp(filepath.Dir(file), "*.part")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	w := bufio.NewWriter(tmp)
	err = gob.NewEncoder(w).Encode(fr)
	if err == nil {
		err = w.Flush()
	}
	if err == nil {
		err = tmp.Chmod(0o644)
	}
	if cerr := tmp.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return err
	}
	return os.Rename(tmp.Name(), file)
}

// truthTake is a recording a truth list names, its condition, and its truth: a
// MIDI file's notes, or a transcript read against each rip as truth reads it;
// what a rip of it reads is held between rips or read again for each (sound)
type truthTake struct {
	wav, truthFile string
	path, file     string            // its recording, and where its frames are kept, "" for nowhere
	fe             audio.RipFrontEnd // what hears it
	held           *takeSound        // what a rip of it reads, nil where each rip reads it again
	truth          func(*audio.Rip) ([]audio.RipNote, error)
	hits           []audio.RipHit  // the drum hits its truth gives, nil for none
	strikes        []audio.RipHit  // every strike it gives, theirs and those of no line, nil for none
	drums          bool            // its truth knows the drums, so a hit heard that it does not give is false
	beats, lines   []float64       // the beats and bar lines a label gives, in the recording's seconds, nil for none
	given          truthCount      // what the truth gives, all missed by a rip that fails
	cond           int             // its condition, an index into the list's
	timed          bool            // the truth's seconds are the recording's
	pieces         bool            // its hits are read by a kit's five drums where its keys name a piece (byPiece)
	judge          *audio.RipJudge // what rules its rip's strikes, nil for the installed scores
	said           *labelSaid      // a label's key and chords, nil for a truth that is no label
	open           *openTruth      // what a label asks nothing of, nil for nothing (corpusLoop.open)
	sounding       []audio.RipNote // a label's notes at the pitch their cents sound at, nil where none moves (corpusLoop.sounding)
	moved          int             // the notes it moves
	// kinds are the sets a root holds for a kind of sound, and kind what its
	// first rip read it as (kindOf): one of a kind with a set is ripped under it,
	// and with no drums where its hits are of a kind no drum plays in (nodrums)
	kinds   map[string]audio.RipParams
	by      *keptBy   // the models as they keep its frames, nil where none are kept or no models hear
	half    *halfKept // a pair's kept frames whose half its ear may take, nil for none
	kind    *string
	nodrums bool
}

// takeSound is what a rip of a take reads: its samples at the rip's rate, so no
// candidate resamples them, and its ear
type takeSound struct {
	x   []float64
	ear *heardOnce
}

// bytes is what holding s costs: its samples and the frames its ear heard, each
// slice by its capacity
func (s *takeSound) bytes() int {
	return weight(reflect.ValueOf(s.x)) + weight(reflect.ValueOf(s.ear.f))
}

// weight is the bytes v's slices hold, through its pointers, structs and arrays
func weight(v reflect.Value) int {
	n := 0
	switch v.Kind() {
	case reflect.Pointer:
		if !v.IsNil() {
			n = weight(v.Elem())
		}
	case reflect.Struct:
		for i := range v.NumField() {
			n += weight(v.Field(i))
		}
	case reflect.Array:
		for i := range v.Len() {
			n += weight(v.Index(i))
		}
	case reflect.Slice:
		n = v.Cap() * int(v.Type().Elem().Size())
	}
	return n
}

// sound is what a rip of t reads: the one it holds, or else its recording read
// and resampled again and its frames read back from file or heard again, the
// same to the bit
func (t *truthTake) sound() (*takeSound, error) {
	if t.held != nil {
		return t.held, nil
	}
	x, rate, err := readMono(context.Background(), t.path)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", t.wav, err)
	}
	return &takeSound{x: audio.Resample(x, rate, audio.RipRate), ear: &heardOnce{fe: t.fe, file: t.file, by: t.by, half: t.half}}, nil
}

// truthLine is a truth list's line: a recording and its truth, relative paths
// read from dir, its condition, whether the truth's seconds are the recording's
// and whether no drum plays in it
type truthLine struct {
	dir, wav, truth, cond   string
	timed, drumless, pieces bool
}

func (l truthLine) at(p string) string {
	if filepath.IsAbs(p) {
		return p
	}
	return filepath.Join(l.dir, p)
}

// readTruthLines reads a line "wav<TAB>truth[<TAB>condition[<TAB>[timed] [drumless]]]"
// a recording, a relative path from the list's own folder, a line that names no
// condition one of its own under its recording's name
func readTruthLines(list string) ([]truthLine, error) {
	data, err := os.ReadFile(list)
	if err != nil {
		return nil, err
	}
	var lines []truthLine
	for i, line := range strings.Split(string(data), "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		f := strings.Split(line, "\t")
		for k := range f {
			f[k] = strings.TrimSpace(f[k])
		}
		var words []string
		if len(f) == 4 {
			words = strings.Fields(f[3])
		}
		other := func(w string) bool { return w != "timed" && w != "drumless" && w != "pieces" }
		if len(f) < 2 || len(f) > 4 || f[0] == "" || f[1] == "" || slices.ContainsFunc(words, other) {
			return nil, fmt.Errorf("%s line %d: want wav<TAB>truth[<TAB>condition[<TAB>[timed] [drumless] [pieces]]]", list, i+1)
		}
		l := truthLine{dir: filepath.Dir(list), wav: f[0], truth: f[1], cond: f[0], timed: slices.Contains(words, "timed"), drumless: slices.Contains(words, "drumless"),
			pieces: slices.Contains(words, "pieces")}
		if len(f) > 2 && f[2] != "" {
			l.cond = f[2]
		}
		lines = append(lines, l)
	}
	if len(lines) == 0 {
		return nil, fmt.Errorf("%s: no recordings listed", list)
	}
	return lines, nil
}

// take is a line's recording, heard through fe, and its truth, its recording's
// checksum given; with frames, its frames are kept there under the checksums of
// its file and of the weight files
func (l truthLine) take(sum [sha256.Size]byte, fe audio.RipFrontEnd, frames, weights string) (*truthTake, error) {
	given, err := os.ReadFile(l.at(l.truth))
	if err != nil {
		return nil, err
	}
	t := &truthTake{wav: l.wav, truthFile: l.truth, path: l.at(l.wav), fe: fe, timed: l.timed, drums: l.drumless, pieces: l.pieces}
	if frames != "" {
		if t.file, err = framesFile(frames, sum, weights); err != nil {
			return nil, err
		}
	}
	switch {
	case strings.EqualFold(filepath.Ext(l.truth), ".json"): // a corpus loop's label
		var lab corpusLoop
		if err := json.Unmarshal(given, &lab); err != nil {
			return nil, fmt.Errorf("%s: %w", l.truth, err)
		}
		beats, downbeats := lab.grid()
		notes := lab.notes()
		if lab, t.open, err = lab.open(); err != nil {
			return nil, fmt.Errorf("%s: %w", l.truth, err)
		}
		t.truth, t.hits, t.strikes, t.beats, t.lines, t.said = func(*audio.Rip) ([]audio.RipNote, error) { return notes, nil }, lab.hits(), lab.strikes(), beats, downbeats, lab.said()
		t.sounding, t.moved = lab.sounding()
		t.drums = true // a label holds every event of its loop, so no hit there is none played
	case isMIDI(l.truth):
		score, err := audio.ReadMIDI(bytes.NewReader(given))
		if err != nil {
			return nil, fmt.Errorf("%s: %w", l.truth, err)
		}
		// its drum channel's hits, and no bars: a transcription's are its writer's default signature and tempo
		t.truth, t.hits, t.strikes = func(*audio.Rip) ([]audio.RipNote, error) { return score.Notes, nil }, score.Hits, slices.Concat(score.Hits, score.Struck)
	default:
		text := string(given)
		t.truth = func(r *audio.Rip) ([]audio.RipNote, error) { return transcript(text, r) }
	}
	if l.drumless && len(t.strikes) > 0 {
		return nil, fmt.Errorf("%s: drumless, and its truth gives %d strike(s)", l.truth, len(t.strikes))
	}
	if l.pieces {
		t.hits = byPiece(t.strikes)
	}
	t.drums = t.drums || len(t.hits) > 0
	return t, nil
}

// readTruthList reads a truth list's takes, each recording read for its checksum
// alone, and the conditions in the list's order; with frames, each recording's
// are kept there
func readTruthList(list string, fe audio.RipFrontEnd, frames, weights string) ([]*truthTake, []string, error) {
	lines, err := readTruthLines(list)
	if err != nil {
		return nil, nil, err
	}
	if frames != "" {
		if err := os.MkdirAll(frames, 0o755); err != nil {
			return nil, nil, err
		}
	}
	var takes []*truthTake
	var conds []string
	for _, l := range lines {
		recording, err := os.ReadFile(l.at(l.wav))
		if err != nil {
			return nil, nil, err
		}
		t, err := l.take(sha256.Sum256(recording), fe, frames, weights)
		if err != nil {
			return nil, nil, err
		}
		if t.cond = slices.Index(conds, l.cond); t.cond < 0 {
			t.cond, conds = len(conds), append(conds, l.cond)
		}
		takes = append(takes, t)
	}
	return takes, conds, nil
}

// count rips the take's sound under p and counts it against its truth: its
// notes by pitch and onset, its hits within half a step as truth counts them,
// every hit heard false where the truth knows the drums and gives none, its
// strikes by time alone (countStruck), the downbeats given that fall on a bar line of
// a bar the given's length and the beats given that a beat of it falls on (MatchBars)
func (t *truthTake) count(snd *takeSound, p audio.RipParams, lead audio.LeadRule) (truthCount, error) {
	missed := truthCount{notes: noteCount{given: t.given.notes.given}, drums: noteCount{given: t.given.drums.given}, struck: t.given.struck.missed(), lines: t.given.lines, beats: t.given.beats}
	if t.said != nil { // a rip that fails names no key and no chord
		missed.stated, missed.keys.given, missed.chords = t.said.stated, t.said.stated.keys, audio.MatchChords(&audio.Rip{}, t.said.chords)
	}
	if minutes := float64(len(snd.x)) / audio.RipRate / 60; len(t.hits) > 0 {
		missed.drummed = minutes
	} else if t.drums {
		missed.drumless = minutes
	}
	missed.noteless = t.given.noteless
	rip := func(p audio.RipParams) (*audio.Rip, error) {
		return audio.Ripper{Params: p, FrontEnd: snd.ear, Lead: lead, Judge: t.judge, Stages: true}.Samples(snd.x, audio.RipRate)
	}
	if t.kind != nil {
		if kp, ok := t.kinds[*t.kind]; ok {
			p = kp
		}
	}
	r, err := rip(p)
	if err == nil && t.kinds != nil && t.kind == nil { // its kind is read once, as rip reads it
		k, nodrums := readKind(r, snd.ear.f)
		if t.kind, t.nodrums = &k, nodrums; t.kinds[k] != p {
			if kp, ok := t.kinds[k]; ok {
				r, err = rip(kp)
			}
		}
	}
	if err != nil {
		return missed, fmt.Errorf("%s: %w", t.wav, err)
	}
	heard := func() []audio.RipHit { // the hits a drum count reads, a clap's in a count of its own: by a kit's five drums, or its three lines
		if t.pieces {
			return slices.DeleteFunc(oneCymbal(r.Hits()), isClap)
		}
		return onLines(r.Hits())
	}
	var dropped [audio.DrumCount]int
	if t.nodrums {
		for _, h := range slices.Concat(heard(), claps(r.Hits())) {
			if h.Drum >= 0 && h.Drum < audio.DrumCount {
				dropped[h.Drum]++
			}
		}
		dropDrums(r)
	}
	given, err := t.truth(r)
	if err != nil {
		return missed, fmt.Errorf("%s: %w", t.truthFile, err)
	}
	if t.open != nil {
		given = t.open.asked
	}
	ag, counted := matchHeard(r, given, t.timed)
	ag = t.open.notes(ag)
	ag = ag.Until(float64(len(snd.x)) / audio.RipRate) // nothing heard ends past the recording
	c := truthCount{notes: everyNote(ag), lines: len(t.lines), drummed: missed.drummed, drumless: missed.drumless, droppedBy: dropped,
		unsaid: unsaid(ag, counted), byLoud: byLoudness(ag, counted)}
	if t.sounding != nil {
		as, _ := matchHeard(r, t.sounding, t.timed)
		c.sounding, c.moved = everyNote(t.open.notes(as)), t.moved
	}
	if t.kind != nil {
		c.kinds = map[string]int{cmp.Or(*t.kind, "no kind"): 1}
	}
	if c.notes.given == 0 { // a truth is its recording's notes: one that gives none says none plays
		c.noteless = float64(len(snd.x)) / audio.RipRate / 60
	}
	if c.lines > 0 && len(t.beats) > 1 {
		c.beats = len(t.beats)
	}
	var hg *audio.HitsAgreement
	tol := 30 / float64(r.BPM) / audio.StepsPerBeat
	if t.drums {
		hg = new(t.open.hits(audio.MatchHits(heard(), t.hits, tol, t.timed), t.open.left(t.pieces), tol))
		for d, l := range hg.Drums {
			c.drums, c.byDrum[d] = c.drums.plus(noteCount{l.Matched, l.B, l.A}), noteCount{l.Matched, l.B, l.A}
		}
		if t.pieces {
			apart := t.open.hits(audio.MatchHits(eachCymbal(r.Hits()), eachCymbal(t.hits), tol, t.timed), eachCymbal(t.open.left(true)), tol)
			for _, d := range []audio.InstrumentType{audio.InstrCrash, audio.InstrRide} {
				l := apart.Drums[d]
				c.byCymbal[d] = noteCount{l.Matched, l.B, l.A}
			}
		}
		if !slices.ContainsFunc(t.strikes, func(h audio.RipHit) bool { return h.Drum < 0 && h.Key == 0 }) { // a strike of no key may be a clap
			c.claps = countClaps(r, t.strikes, t.open, *hg, tol)
		}
	}
	if t.drums || len(t.strikes) > 0 {
		c.struck = countStruck(r, t.strikes, t.open, tol, t.timed, float64(len(snd.x))/audio.RipRate/60)
	}
	c.stages = audio.ReadStages(r, ag, hg, tol)
	c.paths[r.Path]++
	if t.said != nil {
		c.read(r, ag, hg, t.said)
	}
	if c.lines > 0 {
		b := audio.MatchBars(r, t.beats, t.lines)
		c.onLine, c.onBeat = b.Downbeats*float64(c.lines), b.Beats*float64(c.beats)
		c.edges = [4]int{b.Before, b.BeforeLost, b.After, b.AfterLost}
	}
	return c, nil
}

// truthCount is a rip against a truth: its notes, its drum hits, its strikes by
// time alone, of the downbeats the truth gives those on a bar line of the rip's and
// of its beats those a beat of the rip's falls on, and those at its grid's edges
// with those lost (edges); the minutes of the recordings whose truth gives hits, of
// those it knows play no drum and of those it gives no note of; and what a label
// says past them (readings)
type truthCount struct {
	notes, drums                noteCount
	struck                      struckCount
	lines, beats                int
	onLine, onBeat              float64
	edges                       [4]int
	drummed, drumless, noteless float64
	ends                        audio.EndReading
	loud, hitLoud               audio.LevelReading
	parts                       audio.PartReading
	keys                        keyCount
	chords                      audio.ChordReading
	stated                      statedCount
	stages                      audio.StageReading       // what each stage of the decoders lost and added
	paths                       [audio.PathJoint + 1]int // the rips whose grid each path decoded
	byDrum                      [audio.DrumCount]noteCount
	byCymbal                    [audio.DrumCount]noteCount // the cymbals', a crash's and a ride's apart (eachCymbal)
	claps                       clapCount                  // the claps', apart from the drums' count (countClaps)
	unsaid                      [len(unsaidKinds)]int      // the notes heard and not given, by what each sounds beside (unsaid)
	byLoud                      [len(loudBands)]noteCount  // the notes given a velocity, by how far under the loudest given (byLoudness)
	sounding                    noteCount                  // the notes by the pitch that sounds, where cents move one (corpusLoop.sounding)
	moved                       int                        // of those, the notes moved
	droppedBy                   [audio.DrumCount]int       // the hits a kind no drum plays in dropped, by drum
	kinds                       map[string]int             // the recordings read as each kind of sound (kindOf)
}

// keyCount is of the recordings whose truth names a key those whose rip names
// its tonic and its scale, and those a rip named by the kind of its miss,
// KeyRight's both
type keyCount struct {
	given, tonic, scale int
	miss                [audio.KeyMisses]int
}

func (c keyCount) plus(o keyCount) keyCount {
	k := keyCount{given: c.given + o.given, tonic: c.tonic + o.tonic, scale: c.scale + o.scale}
	for i := range k.miss {
		k.miss[i] = c.miss[i] + o.miss[i]
	}
	return k
}

func (c truthCount) plus(o truthCount) truthCount {
	levels := func(a, b audio.LevelReading) audio.LevelReading {
		return audio.LevelReading{Given: a.Given + b.Given, Right: a.Right + b.Right, Off: slices.Concat(a.Off, b.Off)}
	}
	return truthCount{c.notes.plus(o.notes), c.drums.plus(o.drums), c.struck.plus(o.struck), c.lines + o.lines, c.beats + o.beats, c.onLine + o.onLine, c.onBeat + o.onBeat,
		[4]int{c.edges[0] + o.edges[0], c.edges[1] + o.edges[1], c.edges[2] + o.edges[2], c.edges[3] + o.edges[3]}, c.drummed + o.drummed, c.drumless + o.drumless, c.noteless + o.noteless,
		audio.EndReading{Given: c.ends.Given + o.ends.Given, Right: c.ends.Right + o.ends.Right, Past: c.ends.Past + o.ends.Past, PastWrong: c.ends.PastWrong + o.ends.PastWrong,
			Off: slices.Concat(c.ends.Off, o.ends.Off)},
		levels(c.loud, o.loud), levels(c.hitLoud, o.hitLoud),
		addParts(c.parts, o.parts),
		c.keys.plus(o.keys),
		audio.ChordReading{Given: c.chords.Given + o.chords.Given, Right: c.chords.Right + o.chords.Right},
		statedCount{c.stated.ends + o.stated.ends, c.stated.loud + o.stated.loud, c.stated.hitLoud + o.stated.hitLoud, c.stated.parts + o.stated.parts, c.stated.keys + o.stated.keys, c.stated.chords + o.stated.chords},
		addStages(c.stages, o.stages), addPaths(c.paths, o.paths), addDrums(c.byDrum, o.byDrum), addDrums(c.byCymbal, o.byCymbal), c.claps.plus(o.claps),
		addUnsaid(c.unsaid, o.unsaid), addCounts(c.byLoud, o.byLoud), c.sounding.plus(o.sounding), c.moved + o.moved, addDropped(c.droppedBy, o.droppedBy), addKinds(c.kinds, o.kinds)}
}

// addParts is two readings of the parts as one, each part's notes by its name
func addParts(a, b audio.PartReading) audio.PartReading {
	r := audio.PartReading{Given: a.Given + b.Given, InPart: a.InPart + b.InPart, OnLine: a.OnLine + b.OnLine, Parts: slices.Clone(a.Parts),
		Pairs: a.Pairs + b.Pairs, Changed: a.Changed + b.Changed}
	for _, p := range b.Parts {
		if i := slices.IndexFunc(r.Parts, func(q audio.PartLine) bool { return q.Part == p.Part }); i >= 0 {
			r.Parts[i].Found, r.Parts[i].Own = r.Parts[i].Found+p.Found, r.Parts[i].Own+p.Own
		} else {
			r.Parts = append(r.Parts, p)
		}
	}
	return r
}

func addUnsaid(a, b [len(unsaidKinds)]int) [len(unsaidKinds)]int {
	for i := range a {
		a[i] += b[i]
	}
	return a
}

func addDropped(a, b [audio.DrumCount]int) [audio.DrumCount]int {
	for i := range a {
		a[i] += b[i]
	}
	return a
}

// dropped is the hits a kind no drum plays in dropped, and those by drum as words
func (c truthCount) dropped() (int, string) {
	var n int
	var by []string
	for d, k := range c.droppedBy {
		if n += k; k > 0 {
			by = append(by, fmt.Sprintf("%s %d", countedName(audio.InstrumentType(d)), k))
		}
	}
	return n, strings.Join(by, ", ")
}

func addCounts(a, b [len(loudBands)]noteCount) [len(loudBands)]noteCount {
	for i := range a {
		a[i] = a[i].plus(b[i])
	}
	return a
}

// addKinds is two counts of kinds as one, nil where neither holds any
func addKinds(a, b map[string]int) map[string]int {
	if a == nil && b == nil {
		return nil
	}
	out := maps.Clone(a)
	if out == nil {
		out = map[string]int{}
	}
	for k, n := range b {
		out[k] += n
	}
	return out
}

func addPaths(a, b [audio.PathJoint + 1]int) [audio.PathJoint + 1]int {
	for i := range a {
		a[i] += b[i]
	}
	return a
}

// addStages is two stage readings counted as one, nil where neither has any
func addStages(a, b audio.StageReading) audio.StageReading {
	add := func(x, y audio.StageCount) audio.StageCount {
		if x == nil && y == nil {
			return nil
		}
		out := audio.StageCount{}
		for _, c := range []audio.StageCount{x, y} {
			for k, v := range c {
				out[k] += v
			}
		}
		return out
	}
	return audio.StageReading{Lost: add(a.Lost, b.Lost), Refused: add(a.Refused, b.Refused), Added: add(a.Added, b.Added), Ends: add(a.Ends, b.Ends),
		HitsLost: add(a.HitsLost, b.HitsLost), HitsAdded: add(a.HitsAdded, b.HitsAdded)}
}

// shares is the share of the downbeats given that fall on a bar line, and of the
// beats given that a beat falls on
func (c truthCount) shares() (lines, beats float64) {
	return c.onLine / float64(max(c.lines, 1)), c.onBeat / float64(max(c.beats, 1))
}

// bars is the mean of the two shares, the lines' alone where no beat is given:
// a bar of the given's length whose beats are not the given's, a 12/8 read over
// its dotted quarters, has every line and a third of the beats
func (c truthCount) bars() float64 {
	lines, beats := c.shares()
	if c.beats == 0 {
		return lines
	}
	return (lines + beats) / 2
}

// hitRate is the hits a minute the truths give over the recordings with drums,
// what a hit heard where none plays is weighed against: 0 when none gives any
func (c truthCount) hitRate() float64 {
	if c.drummed == 0 {
		return 0
	}
	return float64(c.drums.given) / c.drummed
}

// drumScore is c's drums where given carries a score of them, the minutes it
// knows none plays weighed at rate hits a minute (hitScore)
func (c truthCount) drumScore(given truthCount, rate float64) (float64, bool) {
	return hitScore(c.drums, given.drums, given.drumless, rate)
}

// hitScore is c's score where given carries one: the F1 where it gives hits;
// where it knows that none plays over minutes, the F1 of a rip that heard c's
// hits beside every hit such minutes hold at rate a minute, so one by none
// heard and less by degrees. With no rate nothing weighs a hit: no score.
func hitScore(c, given noteCount, minutes, rate float64) (float64, bool) {
	if given.given > 0 {
		return c.f1(), true
	}
	even := rate * minutes
	if even == 0 {
		return 0, false
	}
	return 2 * even / (2*even + float64(c.heard)), true
}

// struckCount is a rip's strikes of no pitch against those a truth gives, by their
// time alone: by instant (audio's Instants), and each given strike with a hit of its
// own, which one hit an instant cannot reach; the lines' hits counted alike; the
// recordings whose rip keeps strikes, their minutes and those where none is struck
type struckCount struct {
	by, lines, own, linesOwn noteCount
	read                     int
	minutes, quiet           float64
}

// countStruck is r's strikes and its lines' hits against the strikes given, none
// where r's front end hears no strike: what is heard alone where none is given,
// and nothing of what open asks nothing of
func countStruck(r *audio.Rip, given []audio.RipHit, open *openTruth, tol float64, timed bool, minutes float64) struckCount {
	if r.Struck == nil {
		return struckCount{}
	}
	oneDrum := func(hits []audio.RipHit) []audio.RipHit { // by their time alone, as audio's MatchStruck matches them
		hits = slices.Clone(hits)
		for i := range hits {
			hits[i].Drum = audio.InstrKick
		}
		return hits
	}
	count := func(heard, given, left []audio.RipHit) noteCount {
		l := open.hits(audio.MatchHits(oneDrum(heard), oneDrum(given), tol, timed), oneDrum(left), tol).Drums[audio.InstrKick]
		return noteCount{l.Matched, l.B, l.A}
	}
	at := func(hits []audio.RipHit) []audio.RipHit { return audio.Instants(hits, r.Params.OnsetGap) }
	hits, left := r.Hits(), open.struck()
	c := struckCount{by: count(at(r.Struck), at(given), at(left)), lines: count(at(hits), at(given), at(left)), own: count(r.Struck, given, left), linesOwn: count(hits, given, left), read: 1}
	if len(given) > 0 {
		c.minutes = minutes
	} else {
		c.quiet = minutes
	}
	return c
}

// missed is c as a rip that fails counts: nothing heard of what is given
func (c struckCount) missed() struckCount {
	none := func(n noteCount) noteCount { return noteCount{given: n.given} }
	return struckCount{by: none(c.by), lines: none(c.lines), own: none(c.own), linesOwn: none(c.linesOwn), read: c.read, minutes: c.minutes, quiet: c.quiet}
}

func (c struckCount) plus(o struckCount) struckCount {
	return struckCount{c.by.plus(o.by), c.lines.plus(o.lines), c.own.plus(o.own), c.linesOwn.plus(o.linesOwn), c.read + o.read, c.minutes + o.minutes, c.quiet + o.quiet}
}

// rate is the instants a minute the truths give, 0 where none gives any
func (c struckCount) rate() float64 {
	if c.minutes == 0 {
		return 0
	}
	return float64(c.by.given) / c.minutes
}

// most is the F1 one hit an instant reads where each given strike asks its own
func (c struckCount) most() float64 {
	return noteCount{c.by.given, c.own.given, c.by.given}.f1()
}

// scores is every score the conditions carry, in their order: each one's notes'
// F1, its drums' (drumScore), its strikes' by instant and its bars where given gives
// it any to count, and each reading of weigh's words it gives, each a share of one
// capability, so a set is weighed by their mean and held by each
func scores(counts, given []truthCount, weigh []string) []float64 {
	var all truthCount
	for _, g := range given {
		all = all.plus(g)
	}
	var out []float64
	for i, c := range counts {
		if given[i].notes.given > 0 {
			out = append(out, c.notes.f1())
		}
		if d, ok := c.drumScore(given[i], all.hitRate()); ok {
			out = append(out, d)
		}
		if d, ok := hitScore(c.struck.by, given[i].struck.by, given[i].struck.quiet, all.struck.rate()); ok {
			out = append(out, d)
		}
		if given[i].lines > 0 {
			out = append(out, c.bars())
		}
		for _, rd := range readings {
			if slices.Contains(weigh, rd.word) && rd.given(given[i]) {
				out = append(out, rd.score(c))
			}
		}
	}
	return out
}

// noteCount is a rip's notes against a truth's: those that hit, those given and
// those heard
type noteCount struct{ hits, given, heard int }

// everyNote counts an agreement's notes by pitch and onset, whatever line holds
// each: the count a search or a round is picked by
func everyNote(ag audio.Agreement) noteCount {
	return noteCount{ag.All.Matched, ag.All.B, ag.All.A}
}

// agreed counts an agreement's notes within their lines, every note once: the
// melody register's hits as one line or as its two lines apart, whichever is
// more, and the bass's
func agreed(ag audio.Agreement) noteCount {
	reg, bass := ag.Register, ag.Lines[2]
	return noteCount{max(reg.Matched, ag.Lines[0].Matched+ag.Lines[1].Matched) + bass.Matched, reg.B + bass.B, reg.A + bass.A}
}

func (c noteCount) plus(o noteCount) noteCount {
	return noteCount{c.hits + o.hits, c.given + o.given, c.heard + o.heard}
}

// f1 is twice the hits over the notes given and heard
func (c noteCount) f1() float64 { return 2 * float64(c.hits) / float64(max(c.given+c.heard, 1)) }

// pieceKeys are the General MIDI keys a recorded kit's hit is read by as one of a
// kit's pieces (audio.RipPieces): the trainer's PIECES (tool/rip-train), whose
// keys these must be
var pieceKeys = map[audio.InstrumentType][]int{
	audio.InstrTom:   {48, 50, 45, 47, 43, 58},
	audio.InstrHihat: {42, 22, 44, 46, 26},
	countedCymbal:    slices.Concat(cymbalKeys[audio.InstrRide], cymbalKeys[audio.InstrRideBell], cymbalKeys[audio.InstrCrash]),
}

// cymbalKeys are the engine's cymbals, each by the General MIDI keys it is struck
// on, the trainer's CYMBALS. A count takes them as one drum, as the piece a model
// names is a cymbal and not which: every one is counted, on both sides, as
// countedCymbal, the drum a rip writes a cymbal as where nothing says which, and
// named a cymbal; which each is has a count of its own (eachCymbal)
var cymbalKeys = map[audio.InstrumentType][]int{
	audio.InstrCrash:    {49, 55, 57, 52},
	audio.InstrRide:     {51, 59},
	audio.InstrRideBell: {53},
}

const countedCymbal = audio.InstrRide

// eachCymbal is a truth's hits or a rip's with every cymbal a crash or a ride, a
// truth's by its key: a ride's bell is a stroke of the ride, as a rip writes it
func eachCymbal(hits []audio.RipHit) []audio.RipHit {
	hits = slices.Clone(hits)
	for i, h := range hits {
		switch {
		case h.Drum == audio.InstrRideBell:
			hits[i].Drum = audio.InstrRide
		case h.Drum == countedCymbal && slices.Contains(cymbalKeys[audio.InstrCrash], h.Key):
			hits[i].Drum = audio.InstrCrash
		}
	}
	return hits
}

// oneCymbal is a rip's hits with every cymbal the one drum a count takes it as
func oneCymbal(hits []audio.RipHit) []audio.RipHit {
	for i, h := range hits {
		if cymbalKeys[h.Drum] != nil {
			hits[i].Drum = countedCymbal
		}
	}
	return hits
}

// countedName is a drum as a count names it
func countedName(d audio.InstrumentType) string {
	if d == countedCymbal {
		return "cymbal"
	}
	return audio.InstrumentName(d)
}

// clapKeys are the General MIDI keys a recorded kit's hit is read by as a clap, the
// trainer's CLAPS, and isClap whether a hit is one, a truth's by its key
var clapKeys = []int{39}

func isClap(h audio.RipHit) bool {
	return h.Drum == audio.InstrClap || h.Drum < 0 && slices.Contains(clapKeys, h.Key)
}

// claps is the claps of a truth's strikes or a rip's hits
func claps(hits []audio.RipHit) []audio.RipHit {
	hits = slices.DeleteFunc(slices.Clone(hits), func(h audio.RipHit) bool { return !isClap(h) })
	for i := range hits {
		hits[i].Drum = audio.InstrClap
	}
	return hits
}

// clapCount is a rip's claps against a truth's, and the claps given and not found
// that the rip writes as another drum, by drum: a hit of it within the tolerance that
// answers none given. One written as two drums counts under both.
type clapCount struct {
	noteCount
	as [audio.DrumCount]int
}

// countClaps counts r's claps against those of strikes on the map the drums' hits
// are matched under, hg
func countClaps(r *audio.Rip, strikes []audio.RipHit, open *openTruth, hg audio.HitsAgreement, tol float64) clapCount {
	given := claps(strikes)
	for i := range given {
		given[i].Start = hg.Stretch*given[i].Start + hg.Offset
	}
	own := audio.MatchHits(claps(r.Hits()), given, tol, true)
	own.Stretch, own.Offset = hg.Stretch, hg.Offset
	l := open.hits(own, claps(open.struck()), tol).Drums[audio.InstrClap]
	c := clapCount{noteCount: noteCount{l.Matched, l.B, l.A}}
	for d, other := range hg.Drums {
		only := slices.Clone(other.OnlyA)
		for i := range only {
			only[i].Drum = audio.InstrClap
		}
		c.as[d] = audio.MatchHits(only, l.OnlyB, tol, true).Drums[audio.InstrClap].Matched
	}
	return c
}

func (c clapCount) plus(o clapCount) clapCount {
	return clapCount{c.noteCount.plus(o.noteCount), addDropped(c.as, o.as)}
}

// words is the count as a reading's line says it, empty where none is given or heard
func (c clapCount) words() string {
	out := drumFigures([audio.DrumCount]noteCount{audio.InstrClap: c.noteCount}, audio.InstrumentName)
	var as []string
	for d, n := range c.as {
		if n > 0 {
			as = append(as, fmt.Sprintf("%s %d", countedName(audio.InstrumentType(d)), n))
		}
	}
	if len(as) > 0 {
		out += ", written as " + strings.Join(as, ", ")
	}
	return out
}

// byPiece is a truth's strikes as hits of a kit's five drums: one whose key names
// a piece is that piece's drum, one of another key keeps its line, and one of no
// line and no piece, a clap's too, is left out
func byPiece(strikes []audio.RipHit) []audio.RipHit {
	var out []audio.RipHit
	for _, h := range strikes {
		for d, keys := range pieceKeys {
			if slices.Contains(keys, h.Key) {
				h.Drum = d
			}
		}
		if h.Drum >= 0 {
			out = append(out, h)
		}
	}
	return out
}

// onLines is a rip's hits as the drums' three lines name them, for a truth that
// names no piece: a cymbal is the hihat's, a tom and a clap no line's
func onLines(hits []audio.RipHit) []audio.RipHit {
	var out []audio.RipHit
	for _, h := range oneCymbal(hits) {
		switch h.Drum {
		case audio.InstrTom, audio.InstrClap:
			continue
		case countedCymbal:
			h.Drum = audio.InstrHihat
		}
		out = append(out, h)
	}
	return out
}

func addDrums(a, b [audio.DrumCount]noteCount) [audio.DrumCount]noteCount {
	for d := range a {
		a[d] = a[d].plus(b[d])
	}
	return a
}

// drumFigures is each drum's F1 of the hits given of it, those found and those
// heard that none given answers, the drum called as name calls it and one neither
// side has left out
func drumFigures(b [audio.DrumCount]noteCount, name func(audio.InstrumentType) string) string {
	var out []string
	for d, c := range b {
		if c.given+c.heard > 0 {
			out = append(out, fmt.Sprintf("%s %.3f of %d (%d found, %d false)", name(audio.InstrumentType(d)), c.f1(), c.given, c.hits, c.heard-c.hits))
		}
	}
	return strings.Join(out, ", ")
}

// conditionCounts is each of n conditions' count under p, its recordings' as
// one, its takes counted at once on ctx's workers and summed in the list's
// order, so a score is the same to the bit: a rip that fails hears none of what
// its truth gives, and a take let go that cannot be read again, or a stop, is
// the count's error
func conditionCounts(ctx context.Context, takes []*truthTake, n int, p audio.RipParams, lead audio.LeadRule) ([]truthCount, error) {
	counts, errs := make([]truthCount, len(takes)), make([]error, len(takes))
	genetic.Parallel(ctx, len(takes), func(_ context.Context, i int) {
		snd, err := takes[i].sound()
		if err != nil {
			errs[i] = err
			return
		}
		counts[i], _ = takes[i].count(snd, p, lead)
	})
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	sums := make([]truthCount, n)
	for i, t := range takes {
		if errs[i] != nil {
			return nil, errs[i]
		}
		sums[t.cond] = sums[t.cond].plus(counts[i])
	}
	return sums, nil
}
