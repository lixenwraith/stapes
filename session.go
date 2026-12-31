// Package stapes is the audio authoring environment over lixenwraith/audio: a
// session holding the engine and the working documents, the verb table every front
// end dispatches through (Execute), the script runner and the full-screen TUI over
// any terminal.Terminal. cmd/stapes is its terminal command; a host with its own
// screen and speakers runs it in-process, handing NewSession the speakers.
package stapes

import (
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/audio/bank"
	"github.com/lixenwraith/audio/ripmodels"
	"github.com/lixenwraith/toml"
)

// Session owns the engine and the working documents: the sounds and the voices,
// one file, and the patterns. Single-goroutine by construction, every mutation
// funneling through Execute, which is what lets document and registry pointers
// flow into RenderPreview without locks.
type Session struct {
	eng    *audio.AudioEngine
	sounds *doc[*audio.SoundDef]
	voices *doc[*audio.VoiceDef]
	pats   *doc[*audio.PatternDef]
	out    io.Writer

	// bpm mirrors the last requested tempo so `note` can size durations in
	// steps. The sequencer clamps and beat-quantizes its own copy; one pending
	// change of skew does not matter for an audition length.
	bpm int
	// meter mirrors the transport's bar, which render plays and a rip or a song sets
	meter audio.Meter
	// root, scale and prog mirror the harmony `key` set, which the mixer keeps to
	// itself: the editors name notes and place a played one on a degree by them
	root  int
	scale audio.ScaleID
	prog  []int
	// slots is what slot last asked of each sequencer slot; the engine reports
	// what sounds a mixer tick later, which render cannot wait for
	slots [audio.MusicSlots]audio.PatternID
	// tracks are the tracks mute track and solo track hold in each slot's pattern
	tracks   [audio.MusicSlots]trackMutes
	startErr error
	files    Files
	// rip is what rip listens with, the root's rip.toml when one holds it, and
	// ripSrc that file, where tune writes; frontEnd is the frame model the root's
	// ripframe.bin holds, with its notes model, nil where none loaded and a rip refuses
	rip        audio.RipParams
	ripSrc     string
	kinds      map[string]audio.RipParams // the sets the root holds for a kind of sound (kindOf), nil for none
	frontEnd   *ripmodels.FrontEnd
	modelFiles []string // the weight files frontEnd loaded, in their order
	earSum     string   // the checksum of the weight files frontEnd loaded, which names the frames tune truth keeps
	modelSums  []string // each of those files' own, which says whose half of a pair's frames is whose (halfOf)
	// judge rules the model's strikes in the installed scores' place: the root's
	// ripjudge.bin, fitted through the heads its row reads; nil for the installed scores
	judge *audio.RipJudge
	// harness is what a rip with no model hears through: audio's analysis, the
	// tests' own front end, which no session a person runs sets
	harness audio.RipLiveFrontEnd
	bars    holdBars // what a fit is held to the voice heard by: the root's ripbars.toml, or the built-in
	// rips keeps what rip heard of each recording, by the name it was ripped as,
	// with the samples, so fit and compress work on it without the file; songs
	// are the timelines compress makes and the pattern document carries
	rips  map[string]*ripped
	songs *doc[*audio.SongDef]
	// fit and compressOpt size the searches rip, fit and compress run
	fit         fitOptions
	compressOpt compressOptions
	refineOpt   refineOptions
	lead        audio.LeadRule // which of the melody register's lines rip calls the melody
	// song is the timeline being conducted through the live sequencer, nil when
	// none; ticked says a front end drives conduct, so song play returns at once
	song  *songPlay
	alone *alonePlay // a pattern play sounds by itself, nil when none
	// startAsked is when music start last went to the audio thread, which sets the
	// transport running a moment later: a note in that moment sounds with it
	startAsked time.Time
	heard      player  // what hear plays, on the engine's deck
	loaded     *ripped // whose sounds the deck holds, and loadedOf what they were made of
	loadedOf   []string
	opened     map[string]*ripped // the recordings heard with no rip, by their whole path, and the notes laid on one by their file's
	review     *review            // the set of cuts in hand, nil for none
	laid       string             // which of those a label laid last
	tuning     float64            // cents off A440 the transport plays at, a rip's or the tuning verb's
	bed        audio.Binaural     // the binaural bed the binaural verb laid under the music, none at its zero
	kit        map[string]string  // the sound each drum the transport plays, the last song's matched kit
	base       string             // the running script's directory, its relative paths read from there; empty outside one
	ticked     bool
	hist       history   // what undo steps back over
	ripEdit    *ripsEdit // the rips the edit in progress changed, as they were
	// noModel is what a rip of a recording refuses with where no model loaded:
	// errNoModels and why, the root's files missing, refused or a bundle's refusal
	noModel error
	// halt is the stop a host may ask of the long line it runs: armed as the line
	// starts, asked from the host's goroutine, and read by the verb at its steps
	halt struct {
		ctx context.Context
		ask context.CancelFunc
	}
	// live is a live rip as a screen draws it while the verb runs, handed over
	// whole at each block; laid out only where a screen asked, liveWanted, set
	// before the verb's goroutine starts and cleared once it has ended
	live       atomic.Pointer[liveShow]
	liveWanted bool
	// left is a long verb a closed screen left running on its own goroutine
	left struct {
		mu     sync.Mutex
		line   string        // its line, "" once it ends
		unkept string        // what was unwritten as it started
		done   chan struct{} // closed when it ends
	}
}

// The root's files, flat, and the documents a search path's folder holds
const (
	rootName     = "stapes" // the root's folder under os.UserConfigDir
	settingsFile = "stapes.toml"
	ripFile      = "rip.toml"
	frameFile    = "ripframe.bin"
	oldFrameFile = "ripmodel.bin"    // frameFile's old name, which a root is told to rename and is never loaded from
	notesFile    = "ripnotes.bin"    // a notes model beside the frame model, which then gives the notes
	judgeFile    = "ripjudge.bin"    // a judge of the strikes beside the weights it was fitted on, which then rules them
	barsFile     = "ripbars.toml"    // the bars a fit is held to the voice heard by, beside the notes model they were fitted through
	bundleFile   = "rip.bundle.toml" // the rip's files as one line, which the root is then loaded by
	musicFile    = "music.toml"
	soundsFile   = "sounds.toml"
	// vifAudio is the search path's default under os.UserConfigDir: vif's audio
	// folder, which vif reads its overrides from
	vifAudio = "vif/audio"
	// bankDir is vif's bank under the root or a search path's folder, as a vif
	// install lays it under its audio folder: bankSfx its sound effects, and its
	// patterns a musicFile
	bankDir = "bank"
	bankSfx = "sfx.toml"
)

// Files is what a session reads and where an untitled save lands: the root's
// settings, rip parameters and model, the documents the search path holds and
// the bank's, which no save lands in, resolved by ResolveFiles
type Files struct {
	music, sounds             string   // "" = no override
	bankSounds                string   // "" = no sound effect of the bank's
	bankMusic                 string   // "" = no pattern of the bank's
	bankDirs                  []string // the folders a bank is looked for in, the root's first
	rip                       string   // "" = the built-in parameters
	frame                     string   // "" = no frame model: a rip refuses
	oldFrame                  string   // "" = no frame model under its old name, which is named and never loaded
	notes                     string   // "" = no notes model: the frame model gives the notes
	judge                     string   // "" = no judge: the installed scores judge the strikes
	bars                      string   // "" = no bars: a fit is held to the voice heard by the built-in ones
	bundle                    string   // "" = no bundle: the root's files are read by their names
	models                    []string // a bundle's models in the order they load, the frame model first
	musicTarget, soundsTarget string   // "" = no search path
	ripTarget                 string   // "" = no root
	buffer                    time.Duration
}

// settings is the root's stapes.toml
type settings struct {
	Audio struct {
		BufferMs int `toml:"buffer_ms"` // the mixer period; 0 is the engine's 50
	} `toml:"audio"`
}

// ResolveFiles finds the root, -config-dir or else os.UserConfigDir plus stapes,
// the documents along the search path, whose first folder an untitled save lands
// in, and the bank's, each in the first bank folder holding it, the root's then
// the search path's; -config-music and -config-sounds name a document outright. It
// reads the root's stapes.toml, refusing an unknown key; no working-directory probe.
func ResolveFiles(dir, music, sounds string) (Files, error) {
	var f Files
	root, search := dir, []string(nil)
	if base, err := os.UserConfigDir(); err == nil {
		root, search = cmp.Or(dir, filepath.Join(base, rootName)), []string{filepath.Join(base, vifAudio)}
	}
	for _, d := range append([]string{root}, search...) {
		if d != "" {
			f.bankDirs = append(f.bankDirs, filepath.Join(d, bankDir))
		}
	}
	f.bankSounds, f.bankMusic = f.bankFile(bankSfx), f.bankFile(musicFile)
	if dir != "" {
		if info, err := os.Stat(dir); err != nil {
			return f, fmt.Errorf("-config-dir: %w", err)
		} else if !info.IsDir() {
			return f, fmt.Errorf("-config-dir %q is not a directory", dir)
		}
	}
	var err error
	if f.music, f.musicTarget, err = findDocument(search, music, musicFile); err != nil {
		return f, fmt.Errorf("music config: %w", err)
	}
	if f.sounds, f.soundsTarget, err = findDocument(search, sounds, soundsFile); err != nil {
		return f, fmt.Errorf("sound config: %w", err)
	}
	if root == "" {
		return f, nil
	}
	f.rip, f.frame, f.ripTarget = regular(filepath.Join(root, ripFile)), regular(filepath.Join(root, frameFile)), filepath.Join(root, ripFile)
	f.notes, f.judge, f.bars = regular(filepath.Join(root, notesFile)), regular(filepath.Join(root, judgeFile)), regular(filepath.Join(root, barsFile))
	f.oldFrame, f.bundle = regular(filepath.Join(root, oldFrameFile)), regular(filepath.Join(root, bundleFile))
	file := filepath.Join(root, settingsFile)
	data, err := os.ReadFile(file)
	if errors.Is(err, fs.ErrNotExist) {
		return f, nil
	}
	var set settings
	if err == nil {
		err = decodeSettings(data, &set)
	}
	if err != nil {
		return f, fmt.Errorf("%s: %w", file, err)
	}
	f.buffer = time.Duration(set.Audio.BufferMs) * time.Millisecond
	return f, nil
}

// bankFile is the bank's document of a name in the first of its folders holding it
func (f Files) bankFile(name string) string {
	for _, dir := range f.bankDirs {
		if file := regular(filepath.Join(dir, name)); file != "" {
			return file
		}
	}
	return ""
}

// bankLine says where a session's bank came from, each folder and its documents,
// or that none was found and what the session then has
func (f Files) bankLine() string {
	var found []string
	last := ""
	for _, p := range []string{f.bankSounds, f.bankMusic} {
		switch dir := filepath.Dir(p); {
		case p == "":
		case dir == last:
			found[len(found)-1] += ", " + filepath.Base(p)
		default:
			found, last = append(found, dir+": "+filepath.Base(p)), dir
		}
	}
	if len(found) > 0 {
		return "bank " + strings.Join(found, "; ")
	}
	where := ""
	if len(f.bankDirs) > 0 {
		where = " in " + strings.Join(f.bankDirs, " or ")
	}
	return "no bank found" + where + ": the session has the instruments alone"
}

// base is what a session's engine starts on, as the game's does: the bank's sound
// effects where found, then the audio module's instruments, an entry of an
// instrument's name left out, and the bank's patterns. What a document holds
// that does not load is said, and the rest stands.
func (f Files) base(out io.Writer) (*audio.SoundSpecFile, []*audio.Pattern, error) {
	played, err := bank.Sounds()
	if err != nil {
		return nil, nil, err
	}
	base := &audio.SoundSpecFile{}
	if p := f.bankSounds; p != "" {
		b, err := audio.LoadSoundsFS(os.DirFS(filepath.Dir(p)), filepath.Base(p))
		if err != nil {
			fmt.Fprintf(out, "bank %s: %v\n", p, err)
		}
		if b != nil {
			base.Sound = slices.DeleteFunc(b.Sound, func(d *audio.SoundDef) bool {
				return slices.ContainsFunc(played.Sound, func(i *audio.SoundDef) bool { return i.Name == d.Name })
			})
			base.Voice = slices.DeleteFunc(b.Voice, func(v *audio.VoiceDef) bool {
				return slices.ContainsFunc(played.Voice, func(i *audio.VoiceDef) bool { return i.Name == v.Name })
			})
		}
	}
	base.Sound, base.Voice = append(base.Sound, played.Sound...), append(base.Voice, played.Voice...)
	var patterns []*audio.Pattern
	if p := f.bankMusic; p != "" {
		data, err := os.ReadFile(p)
		if err == nil {
			patterns, err = audio.LoadPatternsTOML(data)
		}
		if err != nil {
			fmt.Fprintf(out, "bank %s: %v\n", p, err)
		}
	}
	return base, patterns, nil
}

// decodeSettings reads a stapes.toml, whose keys are stapes' own, so one it has
// no field for is a mistake to name
func decodeSettings(data []byte, s *settings) error {
	doc, err := toml.ParseDocument(data)
	if err != nil {
		return err
	}
	if keys := doc.Unmapped(s); len(keys) > 0 {
		return toml.UnknownKeys(keys)
	}
	return doc.Decode(s)
}

// findDocument is the first file the search path's folders hold under name, and
// where an untitled save of it lands, the first folder; an explicit file is both
func findDocument(search []string, explicit, name string) (file, target string, err error) {
	if explicit != "" {
		info, err := os.Stat(explicit)
		if err != nil {
			return "", "", err
		}
		if info.IsDir() {
			return "", "", fmt.Errorf("%s is a directory", explicit)
		}
		return explicit, explicit, nil
	}
	if len(search) == 0 {
		return "", "", nil
	}
	for _, dir := range search {
		if file = regular(filepath.Join(dir, name)); file != "" {
			break
		}
	}
	return file, filepath.Join(search[0], name), nil
}

// regular is file when it names a regular file, else ""
func regular(file string) string {
	if info, err := os.Stat(file); err != nil || !info.Mode().IsRegular() {
		return ""
	}
	return file
}

// Options opens a session: the backend forced by name ("" detects, "null"
// discards) or the host's own speakers in its place, the sfx volume, the writer
// the session reports to, and the files it reads (ResolveFiles)
type Options struct {
	Backend   string
	Sink      io.WriteCloser
	SfxVolume float64
	Out       io.Writer
	Files     Files
}

// NewSession starts the engine on the bank and the overrides the game would load,
// where a bank is found, and seeds each document from its override so a save writes
// back what the game reads. With no bank it says so and starts on the instruments.
func NewSession(o Options) (*Session, error) {
	files, out := o.Files, o.Out
	cfg := audio.DefaultAudioConfig()
	cfg.Enabled = true
	cfg.SfxVolume = o.SfxVolume
	cfg.ForceBackend = o.Backend
	cfg.Sink = o.Sink
	cfg.Buffer = files.buffer
	fmt.Fprintln(out, files.bankLine())
	base, patterns, err := files.base(out)
	if err != nil {
		return nil, err
	}
	cfg.BaseSounds, cfg.BaseVoices, cfg.BasePatterns = base.Sound, base.Voice, patterns
	if files.music != "" {
		if cfg.PatternTOML, err = os.ReadFile(files.music); err != nil {
			return nil, err
		}
	}
	if p := files.sounds; p != "" {
		cfg.SoundFS, cfg.SoundFile = os.DirFS(filepath.Dir(p)), filepath.Base(p)
	}

	eng, err := audio.NewAudioEngine(cfg)
	if err != nil {
		return nil, err
	}
	s := &Session{
		eng:    eng,
		sounds: newSoundDoc(),
		voices: newVoiceDoc(),
		pats:   newPatternDoc(),
		out:    out,
		bpm:    audio.DefaultBPM,
		root:   audio.DefaultRootNote,
		scale:  audio.ScalePhrygian,
		files:  files,
		rip:    audio.DefaultRipParams(),
		bars:   builtInBars,
		rips:   map[string]*ripped{},
		songs:  newSongDoc(),
		fit:    defaultFit,
		heard:  player{level: 1, speed: 1},
	}
	s.compressOpt, s.refineOpt = defaultCompress, defaultRefine
	why := "" // why no model loads, where a file the root holds says
	if f := files.bundle; f != "" {
		if b, err := readBundle(filepath.Dir(f)); err != nil {
			fmt.Fprintf(out, "bundle %s: %v (no model loads, so a rip refuses; the built-in parameters)\n", f, err)
			why = fmt.Sprintf("bundle %s: %v", f, err)
			files.rip, files.frame, files.notes, files.judge, files.bars, files.oldFrame, files.ripTarget = "", "", "", "", "", "", ""
		} else {
			fmt.Fprintf(out, "bundle %s: its %d file(s) as it names them, read under audio %s\n", f, b.count(), b.Needs)
			files.notes, files.models = "", b.files(filepath.Dir(f))
		}
	}
	if f := files.rip; f != "" {
		if data, err := os.ReadFile(f); err != nil {
			fmt.Fprintf(out, "rip params %s: %v (built-in used)\n", f, err)
		} else if p, err := audio.LoadRipParams(data); err != nil {
			fmt.Fprintf(out, "rip params %s: %v (built-in used)\n", f, err)
		} else {
			s.rip, s.ripSrc = p, f
			fmt.Fprintf(out, "rip params %s\n", f)
		}
	}
	if t := files.ripTarget; t != "" {
		s.kinds = loadKinds(filepath.Dir(t), func(l string) { fmt.Fprintln(out, l) })
	}
	if f := files.frame; f != "" {
		if err := s.loadModels(files.load()); err != nil {
			fmt.Fprintf(out, "frame model %s: %v (no model loads, so a rip refuses)\n", f, err)
			why = fmt.Sprintf("frame model %s: %v", f, err)
		} else {
			if j := files.judge; j != "" {
				if err := s.loadJudge(j); err != nil {
					fmt.Fprintf(out, "judge %s: %v (the installed scores judge)\n", j, err)
				}
			}
			fmt.Fprintf(out, "rip hears with %s\n", s.ear())
			fmt.Fprintln(out, s.loadBars(files.bars))
		}
	} else if files.oldFrame != "" {
		fmt.Fprintf(out, "frame model: %s is now %s, so rename %s (no model loads, so a rip refuses)\n", oldFrameFile, frameFile, files.oldFrame)
		why = fmt.Sprintf("%s is now %s, so rename %s", oldFrameFile, frameFile, files.oldFrame)
	} else if files.notes != "" {
		fmt.Fprintf(out, "notes model %s: no %s beside it (no model loads, so a rip refuses)\n", files.notes, frameFile)
		why = fmt.Sprintf("notes model %s: no %s beside it", files.notes, frameFile)
	}
	if s.frontEnd == nil {
		switch t := s.files.ripTarget; {
		case why != "":
		case t != "":
			why = "none in " + filepath.Dir(t)
		default:
			why = "no root: -config-dir names one"
		}
		s.noModel = fmt.Errorf("%w (%s)", errNoModels, why)
	}
	// A failed Start latches silent mode but the engine stays valid, and
	// rendering is engine-independent: edit, validate and export all work
	// with no backend. Record the error and continue rather than abort.
	s.startErr = eng.Start()
	// Editor policy: deterministic slots. The engine's auto-fill swaps slot 2
	// to a random fill once per phrase — game drama, editor confusion. Forced
	// off here; :fill on restores it for auditioning the fill bank.
	s.eng.SetAutoFill(false)
	if err := eng.SpecError(); err != nil {
		fmt.Fprintf(out, "override errors, the game falls back the same way:\n%v\n", err)
	}
	s.adoptOverrides()
	return s, nil
}

// adoptOverrides loads each override the engine registered as a clean document that
// saves back to the file it came from. One that fails to load loses its target, so
// an untitled save cannot overwrite it.
func (s *Session) adoptOverrides() {
	if f := s.files.sounds; f != "" {
		fmt.Fprintf(s.out, "sounds override %s\n", f)
		if err := s.loadSoundFile(f, true); err != nil {
			fmt.Fprintf(s.out, "not adopted: %v\n", err)
			s.files.soundsTarget = ""
		} else {
			s.sounds.replaceAll(s.sounds.all(), s.sounds.src, false)
			s.voices.replaceAll(s.voices.all(), s.voices.src, false)
		}
	}
	if f := s.files.music; f != "" {
		fmt.Fprintf(s.out, "music override %s\n", f)
		if err := s.loadPatternFile(f, true); err != nil {
			fmt.Fprintf(s.out, "not adopted: %v\n", err)
			s.files.musicTarget = ""
		} else {
			s.pats.replaceAll(s.pats.all(), s.pats.src, false)
			s.songs.replaceAll(s.songs.all(), s.songs.src, false)
		}
	}
}

func (s *Session) Close() {
	s.eng.Stop()
	if !s.eng.Stopped() {
		fmt.Fprintln(s.out, "warning: mixer did not stop; a backend write is wedged")
	}
}

// load is the model files the root loads in order, the frame model first: a
// bundle's, or ripframe.bin and ripnotes.bin beside it
func (f Files) load() []string {
	if f.models != nil {
		return f.models
	}
	return slices.DeleteFunc([]string{f.frame, f.notes}, func(m string) bool { return m == "" })
}

// loadFrontEnd is the front end of weight files in the order they load, the frame
// model first, and the checksum of the files, which names the frames tune truth
// keeps: the frame model's sha256, then each file's after it hashed on; and each's
func loadFrontEnd(files []string) (fe *ripmodels.FrontEnd, ear string, each []string, err error) {
	var sum [32]byte
	readers := make([]io.Reader, len(files))
	for i, file := range files {
		data, err := os.ReadFile(file)
		if err != nil {
			return nil, "", nil, err
		}
		h := sha256.Sum256(data)
		if each = append(each, hex.EncodeToString(h[:])); i == 0 {
			sum = h
		} else {
			sum = sha256.Sum256(append(sum[:], h[:]...))
		}
		readers[i] = bytes.NewReader(data)
	}
	fe, err = ripmodels.Load(readers[0], readers[1:]...)
	return fe, hex.EncodeToString(sum[:]), each, err
}

// loadModels makes weight files, the frame model's first, the front end rip
// hears with
func (s *Session) loadModels(files []string) error {
	fe, sum, each, err := loadFrontEnd(files)
	if err != nil {
		return err
	}
	s.frontEnd, s.earSum, s.modelSums, s.modelFiles = fe, sum, each, files
	return nil
}

// loadJudge makes a judge file the judge of the loaded model's strikes
func (s *Session) loadJudge(file string) error {
	f, err := os.Open(file)
	if err != nil {
		return err
	}
	defer f.Close()
	j, err := audio.LoadRipJudge(f, s.frontEnd.Weights)
	if err != nil {
		return err
	}
	s.judge = j
	return nil
}

// loadBars makes the bars of a ripbars.toml fitted through the loaded notes
// model what a fit is held to the voice heard by, and says which it is held by:
// the built-in where the root holds none, one it cannot read or another model's
func (s *Session) loadBars(file string) string {
	if file == "" {
		return fmt.Sprintf("bars: the root holds no %s (built-in used)", barsFile)
	}
	b, notes, err := readBars(file)
	if have := s.notesModel(); err == nil && notes != have {
		err = fmt.Errorf("fitted through the notes model %.16s, not the one loaded, %.16s", notes, cmp.Or(have, "none"))
	}
	if err != nil {
		return fmt.Sprintf("bars %s: %v (built-in used)", file, err)
	}
	s.bars = b
	return "bars " + file
}

// notesModel is the sha256 of the notes model's file the front end loaded, ""
// where it loaded none
func (s *Session) notesModel() string {
	for _, f := range s.modelFiles {
		if filepath.Base(f) == notesFile {
			sum, _ := fileSum(f)
			return sum
		}
	}
	return ""
}

// ear names each model the front end loaded with its file and its weights, and
// the judge of its strikes
func (s *Session) ear() string {
	var parts []string
	for i, m := range s.frontEnd.Models {
		role := "the model"
		switch filepath.Base(s.modelFiles[i]) {
		case frameFile:
			role = "the frame model"
		case notesFile:
			role = "the notes model"
		}
		parts = append(parts, fmt.Sprintf("%s %s (%d weights)", role, s.modelFiles[i], m.Parameters()))
	}
	if s.judge != nil {
		parts = append(parts, "the judge "+s.files.judge)
	}
	return strings.Join(parts, ", ")
}

// ripper is what rip listens with: the parameters, and the models with their
// judge; with none loaded, a front end that refuses every rip (noModels), audio's
// analysis being the tests' harness alone (harness)
func (s *Session) ripper() audio.Ripper {
	r := audio.Ripper{Params: s.rip, Lead: s.lead, Stages: true}
	switch {
	case s.frontEnd != nil:
		r.FrontEnd, r.Judge = s.frontEnd, s.judge
	case s.harness != nil:
		r.FrontEnd = s.harness
	default:
		r.FrontEnd = noModels{s.noModel}
	}
	return r
}

// ripRefusal is what a rip of a recording refuses with before it reads one, nil
// where it can hear: the models loaded, or the tests' harness hears
func (s *Session) ripRefusal() error {
	if n, none := s.ripper().FrontEnd.(noModels); none {
		return n.refusal()
	}
	return nil
}

// errNoModels is a rip's refusal where no model loaded: the file a root needs,
// the frame model, a notes model beside it loaded where there is one (Files.load)
var errNoModels = fmt.Errorf("no models loaded: a rip needs %s in the root", frameFile)

// noModels is the front end of a session no model loaded in: it hears nothing,
// so every rip, offline or live, refuses with errNoModels and why (Session.noModel)
type noModels struct{ err error }

func (n noModels) refusal() error { return cmp.Or(n.err, errNoModels) }

func (n noModels) Hear([]float64, int, audio.RipParams) (*audio.RipFrames, error) {
	return nil, n.refusal()
}

func (n noModels) Ear(audio.RipParams, bool) (audio.RipEar, error) { return nil, n.refusal() }

// StartError is why the engine runs silent, nil when a backend took the stream;
// editing, validation and export work either way.
func (s *Session) StartError() error { return s.startErr }

// SetOut redirects what the session says, as a front end does when its screen
// opens or closes.
func (s *Session) SetOut(w io.Writer) { s.out = w }

// --- documents ---

// loadSoundFile parses one document, its sounds and voices, with includes
// resolved relative to the file's directory. DirFS confines every include to that
// subtree, so a spec cannot reach ../, which is LoadSoundsFS's capability model
// kept intact.
func (s *Session) loadSoundFile(file string, replace bool) error {
	abs, err := filepath.Abs(file)
	if err != nil {
		return err
	}
	dir, base := filepath.Dir(abs), filepath.Base(abs)
	bank, lerr := audio.LoadSoundsFS(os.DirFS(dir), base)
	if bank == nil || (len(bank.Sound)+len(bank.Voice) == 0 && lerr != nil) {
		return lerr
	}
	// The root's include list must survive to save (SaveSoundsFile), but
	// LoadSoundsFS flattens. Recover it with a lax decode: the decoder
	// ignores unknown keys, so this reads only what it names.
	var head struct {
		Include []string `toml:"include"`
	}
	if raw, rerr := os.ReadFile(abs); rerr == nil {
		_ = toml.Unmarshal(raw, &head)
	}
	if replace {
		s.sounds.replaceAll(bank.Sound, abs, true) // diverges from registry until apply
		s.voices.replaceAll(bank.Voice, abs, true)
		s.sounds.include = head.Include
	} else {
		s.sounds.mergeAll(bank.Sound, true)
		s.voices.mergeAll(bank.Voice, true)
	}
	if lerr != nil {
		fmt.Fprintf(s.out, "loaded with errors (invalid entries dropped):\n%v\n", lerr)
	}
	fmt.Fprintf(s.out, "%d sound(s) and %d voice(s) loaded\n", len(bank.Sound), len(bank.Voice))
	return nil
}

func (s *Session) loadPatternFile(file string, replace bool) error {
	data, err := os.ReadFile(file)
	if err != nil {
		return err
	}
	// Authoring form on purpose: an invalid pattern stays editable in the
	// document and fails at validate/apply with a specific error, instead of
	// being dropped at load the way LoadPatternsTOML would.
	f, err := audio.LoadPatternFile(data)
	if err != nil {
		return err
	}
	if replace {
		abs, _ := filepath.Abs(file)
		s.pats.replaceAll(f.Pattern, abs, true)
		s.songs.replaceAll(f.Song, abs, true)
	} else {
		s.pats.mergeAll(f.Pattern, true)
		s.songs.mergeAll(f.Song, true)
	}
	fmt.Fprintf(s.out, "%d pattern(s) loaded", len(f.Pattern))
	if len(f.Song) > 0 {
		fmt.Fprintf(s.out, " and %d song(s)", len(f.Song))
	}
	fmt.Fprintln(s.out)
	return nil
}

// seedBuiltinSounds seeds the sound document, voices included, from a fresh
// parse of what the session started on, so nothing aliases the registry.
func (s *Session) seedBuiltinSounds() error {
	shipped, _, err := s.files.base(s.out)
	if err != nil {
		return err
	}
	s.sounds.replaceAll(shipped.Sound, "", false) // registry holds identical content: clean
	s.voices.replaceAll(shipped.Voice, "", false)
	s.sounds.include = nil
	fmt.Fprintf(s.out, "%d built-in sound(s) and %d voice(s) seeded\n", len(shipped.Sound), len(shipped.Voice))
	return nil
}

func (s *Session) seedBuiltinVoices() error {
	shipped, _, err := s.files.base(s.out)
	if err != nil {
		return err
	}
	s.voices.replaceAll(shipped.Voice, s.sounds.src, false)
	fmt.Fprintf(s.out, "%d built-in voice(s) seeded\n", len(shipped.Voice))
	return nil
}

// soundsModified reports the sound document, voices included, diverging from disk
func (s *Session) soundsModified() bool { return s.sounds.modified || s.voices.modified }

// patsModified reports the pattern document, songs included, diverging from disk
func (s *Session) patsModified() bool { return s.pats.modified || s.songs.modified }

// errStopped is a long verb ended early at its host's asking; what wraps it says
// what of the verb stands
var errStopped = errors.New("stopped")

// armStop readies a stop for the long line about to run, before its goroutine
// starts; askStop asks it, from the host's goroutine, and the verb ends at its
// next step; dropStop, once the line has ended, leaves nothing to ask
func (s *Session) armStop() { s.halt.ctx, s.halt.ask = context.WithCancel(context.Background()) }

func (s *Session) askStop() {
	if s.halt.ask != nil {
		s.halt.ask()
	}
}

func (s *Session) dropStop() {
	s.askStop()
	s.halt.ctx, s.halt.ask = nil, nil
}

// stopped is errStopped once the host has asked the running line to stop: a
// long verb asks at each step it can end on with nothing half made
func (s *Session) stopped() error {
	if s.halt.ctx != nil && s.halt.ctx.Err() != nil {
		return errStopped
	}
	return nil
}

// stoppedAs words a long verb's error that a stop made with what of it stands,
// and leaves any other error as it is
func stoppedAs(verb string, err error, stands string) error {
	if errors.Is(err, errStopped) {
		return fmt.Errorf("%s %w: %s", verb, errStopped, stands)
	}
	return err
}

// stopCtx is the running line's stop as a search takes it
func (s *Session) stopCtx() context.Context {
	if s.halt.ctx == nil {
		return context.Background()
	}
	return s.halt.ctx
}

// apart runs a long call into another module, which nothing can cut short, off
// the verb's goroutine where a stop can be asked: the verb then ends at once and
// the call runs out unseen, what it made dropped. fn changes nothing of the
// session, and one that panics does so on the verb's goroutine.
func apart[T any](s *Session, fn func() (T, error)) (T, error) {
	var none T
	if s.halt.ctx == nil {
		return fn()
	}
	if err := s.stopped(); err != nil {
		return none, err
	}
	type made struct {
		v     T
		err   error
		panic any
	}
	c := make(chan made, 1)
	go func() {
		defer func() {
			if p := recover(); p != nil {
				c <- made{panic: p}
			}
		}()
		v, err := fn()
		c <- made{v: v, err: err}
	}()
	select {
	case m := <-c:
		if m.panic != nil {
			panic(m.panic)
		}
		return m.v, m.err
	case <-s.halt.ctx.Done():
		return none, errStopped
	}
}

// Running is the long verb a closed screen left running on its own goroutine,
// "" for none: a host that goes on with the session waits for it (Wait), and a
// process that exits cuts it short
func (s *Session) Running() string {
	s.left.mu.Lock()
	defer s.left.mu.Unlock()
	return s.left.line
}

// Wait returns once the long verb a closed screen left running has ended, at
// once where none runs
func (s *Session) Wait() {
	s.left.mu.Lock()
	done := s.left.done
	s.left.mu.Unlock()
	if done != nil {
		<-done
	}
}

// leave hands the session back from a closed screen, no longer ticked: at once,
// or as the long verb the screen closed on (line) ends, which errc says
func (s *Session) leave(line string, errc <-chan error, unkept string) {
	if line == "" {
		s.ticked = false
		return
	}
	done := make(chan struct{})
	s.left.mu.Lock()
	s.left.line, s.left.unkept, s.left.done = line, unkept, done
	s.left.mu.Unlock()
	go func() {
		<-errc
		s.dropStop()
		s.ticked = false
		s.left.mu.Lock()
		s.left.line = ""
		s.left.mu.Unlock()
		close(done)
	}()
}

// unsavedWords names the documents that diverge from disk, and the rips whose
// patterns are among the changes
func (s *Session) unsavedWords() string {
	var docs []string
	if s.soundsModified() {
		docs = append(docs, "the sound document")
	}
	if s.patsModified() {
		w := "the pattern document"
		if len(s.rips) > 0 {
			w += " (" + strings.Join(slices.Sorted(maps.Keys(s.rips)), ", ") + "'s patterns among them)"
		}
		docs = append(docs, w)
	}
	return strings.Join(docs, " and ")
}

// Unkept says what the session ending now leaves unwritten, "" for nothing: the
// documents that diverge from disk, and the rips, which live in the session
// alone and a restart rips again. While a verb a closed screen left runs, the
// session is its, and what was unwritten as it started is said
func (s *Session) Unkept() string {
	s.left.mu.Lock()
	running, unkept := s.left.line != "", s.left.unkept
	s.left.mu.Unlock()
	if running {
		return unkept
	}
	var lost []string
	if s.soundsModified() {
		lost = append(lost, "the sound document's changes")
	}
	if s.patsModified() {
		lost = append(lost, "the pattern document's changes, songs included")
	}
	if len(s.rips) > 0 {
		lost = append(lost, fmt.Sprintf("what rip heard of %s, which hear, fit and refine need ripped again", strings.Join(slices.Sorted(maps.Keys(s.rips)), ", ")))
	}
	return strings.Join(lost, "; ")
}

// seedBuiltinPatterns snapshots the registry, which Start filled from the bank
// found plus the code-owned melody_gen. Def() allocates, so live mixer pointers
// are untouched. The snapshot is no file's, so it is marked with the bank's music,
// which its save then writes over: byte for byte until an edit, which is why it
// stands in the bank's order and not the registry's.
func (s *Session) seedBuiltinPatterns() error {
	var defs []*audio.PatternDef
	for _, p := range audio.RegisteredPatterns() {
		if p == nil || p.Name == "" {
			continue // anonymous: cannot be reloaded or overridden
		}
		defs = append(defs, p.Def())
	}
	// The registry holds melody_gen first, by its fixed ID, where the bank writes
	// it among its melodies; a pattern the bank does not name keeps its place
	// after the bank's
	if text, err := os.ReadFile(s.files.bankMusic); err == nil {
		if f, err := audio.LoadPatternFile(text); err == nil {
			at := make(map[string]int, len(f.Pattern))
			for i, p := range f.Pattern {
				at[p.Name] = i - len(f.Pattern)
			}
			slices.SortStableFunc(defs, func(a, b *audio.PatternDef) int { return cmp.Compare(at[a.Name], at[b.Name]) })
		}
	}
	s.pats.replaceAll(defs, "", false)
	s.pats.bank = s.files.bankMusic
	fmt.Fprintf(s.out, "%d registered pattern(s) seeded\n", len(defs))
	return nil
}

// saveFile picks where a save lands: the named file, else the document's own, else
// the file the next run with this session's roots reads first. The directory of an
// override the user root never held yet is created.
func saveFile(named, src, target string) (string, error) {
	file := cmp.Or(named, src, target)
	if file == "" {
		return "", errors.New("no save target; name a file")
	}
	return file, os.MkdirAll(filepath.Dir(file), 0o755)
}

// authored is the text a document came from, read when its save runs, so the
// macros and comments kept are the ones there and no bytes ride through undo:
// its file as it stands on disk, or the bank's own document for one seeded from
// the bank that no file holds yet; nil, which saves as marshaled, with none
func authored[T any](d *doc[T]) []byte {
	data, err := os.ReadFile(cmp.Or(d.src, d.bank))
	if err != nil {
		return nil
	}
	return data
}

func (s *Session) saveSounds(named string) error {
	file, err := saveFile(named, s.sounds.src, s.files.soundsTarget)
	if err != nil {
		return err
	}
	// Name-shadow model: the root re-emits every sound and voice in the document.
	// Includes still load first and are overridden per name, so reloading
	// reproduces this document exactly while the include set is preserved.
	data, err := audio.SaveSoundsFile(authored(s.sounds), &audio.SoundSpecFile{Include: s.sounds.include, Sound: s.sounds.all(), Voice: s.voices.all()})
	if err != nil {
		return err
	}
	if err := os.WriteFile(file, data, 0o644); err != nil {
		return err
	}
	s.sounds.src, s.voices.src = file, file
	fmt.Fprintf(s.out, "wrote %s (%d sounds, %d voices", file, len(s.sounds.order), len(s.voices.order))
	if len(s.sounds.include) > 0 {
		fmt.Fprintf(s.out, ", %d includes preserved; root overrides by name", len(s.sounds.include))
	}
	fmt.Fprintln(s.out, ")")
	s.sounds.modified, s.voices.modified = false, false
	return nil
}

func (s *Session) savePatterns(named string) error {
	file, err := saveFile(named, s.pats.src, s.files.musicTarget)
	if err != nil {
		return err
	}
	data, err := audio.SavePatternFile(authored(s.pats), &audio.PatternSpecFile{Pattern: s.pats.all(), Song: s.songs.all()})
	if err != nil {
		return err
	}
	if err := os.WriteFile(file, data, 0o644); err != nil {
		return err
	}
	s.pats.src, s.songs.src = file, file
	fmt.Fprintf(s.out, "wrote %s (%d patterns", file, len(s.pats.order))
	if n := len(s.songs.order); n > 0 {
		fmt.Fprintf(s.out, ", %d songs", n)
	}
	fmt.Fprintln(s.out, ")")
	s.pats.modified, s.songs.modified = false, false
	return s.keepRipRecords()
}

// --- unified validate / apply / revert ---

// validateName checks one entry regardless of kind. Patterns validate through
// Pattern(), so instrument-name conversion errors surface with the same verb
// as range errors.
func (s *Session) validateName(name string) error {
	if d, ok := s.sounds.get(name); ok {
		return audio.ValidateSound(d)
	}
	if d, ok := s.voices.get(name); ok {
		return audio.ValidateVoice(d)
	}
	if d, ok := s.pats.get(name); ok {
		_, err := d.Pattern()
		return err
	}
	return fmt.Errorf("%q: not in any document", name)
}

func (s *Session) validateAll() error {
	fails := 0
	check := func(names []string) {
		for _, n := range names {
			if err := s.validateName(n); err != nil {
				fails++
				fmt.Fprintf(s.out, "  FAIL %-24s %v\n", n, err)
			} else {
				fmt.Fprintf(s.out, "  ok   %s\n", n)
			}
		}
	}
	check(s.sounds.order)
	check(s.voices.order)
	check(s.pats.order)
	if fails > 0 {
		return fmt.Errorf("%d invalid", fails)
	}
	return nil
}

func (s *Session) applyName(name string) error {
	if d, ok := s.sounds.get(name); ok {
		// Clone severs registry-document aliasing: DefineSound stores the
		// pointer it is given, and a later doc edit must not mutate the
		// registered spec behind the render cache.
		id, err := s.eng.DefineSound(d.Clone())
		if err != nil {
			return err
		}
		s.sounds.clearDirty(name)
		fmt.Fprintf(s.out, "applied sound %q (id %d)\n", name, id)
		return nil
	}
	if d, ok := s.voices.get(name); ok {
		id, err := s.eng.DefineVoice(d.Clone()) // the mixer reads what it is given
		if err != nil {
			return err
		}
		s.voices.clearDirty(name)
		fmt.Fprintf(s.out, "applied voice %q (instrument %d)\n", name, id)
		return nil
	}
	if d, ok := s.pats.get(name); ok {
		p, err := d.Pattern() // fresh render form each apply: no mixer aliasing
		if err != nil {
			return err
		}
		old := audio.GetPattern(audio.PatternIDByName(name))
		id, err := s.eng.DefinePattern(p)
		if err != nil {
			return err
		}
		s.pats.clearDirty(name)
		fmt.Fprintf(s.out, "applied pattern %q (id %d)\n", name, id)
		for slot := range audio.MusicSlots {
			if s.slots[slot] == id && s.tracks[slot].moved(old, p) {
				s.dropTracks(slot, "the apply moved its tracks")
			}
		}
		return nil
	}
	return fmt.Errorf("%q: not in any document", name)
}

// applyVoicesOf applies, quietly, the dirty voices a pattern's tracks name,
// before the pattern applies to play or render: a load leaves what it brings
// unapplied, and a pattern naming a voice the registry lacks is refused
func (s *Session) applyVoicesOf(pd *audio.PatternDef) error {
	for _, t := range pd.Track {
		if v, ok := s.voices.get(t.Instr); ok && s.voices.isDirty(t.Instr) {
			if _, err := s.eng.DefineVoice(v.Clone()); err != nil {
				return fmt.Errorf("voice %q: %w", t.Instr, err)
			}
			s.voices.clearDirty(t.Instr)
		}
	}
	return nil
}

// applyAll flushes dirty entries only; re-rendering clean sounds would burn
// full variant-set renders for nothing.
func (s *Session) applyAll() error {
	names := append(append(s.sounds.dirtyNames(), s.voices.dirtyNames()...), s.pats.dirtyNames()...)
	fails := 0
	for _, n := range names {
		if err := s.applyName(n); err != nil {
			fails++
			fmt.Fprintf(s.out, "  FAIL %-24s %v\n", n, err)
		}
	}
	fmt.Fprintf(s.out, "applied %d of %d dirty\n", len(names)-fails, len(names))
	if fails > 0 {
		return fmt.Errorf("%d failed", fails)
	}
	return nil
}

// sameCanonical reports whether two defs serialize to identical canonical TOML,
// the honest equality for revert: what matters is whether save would emit the same
// document (cmdShow leans on the same property). reflect.DeepEqual is the wrong
// predicate; it distinguishes representations that serialize, validate and render
// identically.
func sameCanonical[T any](marshal func([]T) ([]byte, error), a, b T) bool {
	x, ex := marshal([]T{a})
	y, ey := marshal([]T{b})
	return ex == nil && ey == nil && bytes.Equal(x, y)
}

// revertName restores one document entry from the live registry. That is the
// whole contract — registry-level, never disk-level; load restores a file.
// Corollary: revert after apply is the identity, because apply moved the
// edits into the registry. Report that case instead of claiming a restore.
func (s *Session) revertName(name string) error {
	if cur, ok := s.sounds.get(name); ok {
		reg := audio.SoundDefByName(name)
		if reg == nil {
			return fmt.Errorf("%q: never registered; nothing to revert to (del to drop)", name)
		}
		noop := sameCanonical(audio.MarshalSounds, cur, reg)
		s.sounds.put(reg.Clone(), false) // normalizes ownership, clears a stale '*'
		if noop {
			fmt.Fprintf(s.out, "%q matches registry — nothing to revert (apply committed these edits; load restores disk state)\n", name)
		} else {
			fmt.Fprintf(s.out, "reverted sound %q to registry state\n", name)
		}
		return nil
	}
	if cur, ok := s.voices.get(name); ok {
		reg := audio.VoiceDefByName(name)
		if reg == nil {
			return fmt.Errorf("%q: never registered; nothing to revert to (del to drop)", name)
		}
		noop := sameCanonical(audio.MarshalVoices, cur, reg)
		s.voices.put(reg.Clone(), false)
		if noop {
			fmt.Fprintf(s.out, "%q matches registry — nothing to revert (apply committed these edits; load restores disk state)\n", name)
		} else {
			fmt.Fprintf(s.out, "reverted voice %q to registry state\n", name)
		}
		return nil
	}
	if cur, ok := s.pats.get(name); ok {
		id := audio.PatternIDByName(name)
		p := audio.GetPattern(id)
		if id == audio.PatternSilence || p == nil {
			return fmt.Errorf("%q: never registered; nothing to revert to (del to drop)", name)
		}
		def := p.Def() // Def allocates; the live mixer pointer stays untouched
		noop := sameCanonical(audio.MarshalPatternDefs, cur, def)
		s.pats.put(def, false)
		if noop {
			fmt.Fprintf(s.out, "%q matches registry — nothing to revert (apply committed these edits; load restores disk state)\n", name)
		} else {
			fmt.Fprintf(s.out, "reverted pattern %q to registry state\n", name)
		}
		return nil
	}
	return fmt.Errorf("%q: not in any document", name)
}

func (s *Session) revertAll() error {
	names := append(append(s.sounds.dirtyNames(), s.voices.dirtyNames()...), s.pats.dirtyNames()...)
	for _, n := range names {
		if err := s.revertName(n); err != nil {
			fmt.Fprintf(s.out, "  skip %-24s %v\n", n, err)
		}
	}
	return nil
}

// --- resolution helpers ---

// resolveSoundDef prefers the document, then the live registry entry. The
// registry pointer is only ever read here (RenderPreview/RenderVariants are
// pure reads) and this session is the sole DefineSound caller, so no clone.
func (s *Session) resolveSoundDef(name string) (*audio.SoundDef, bool) {
	if d, ok := s.sounds.get(name); ok {
		return d, true
	}
	if d := audio.SoundDefByName(name); d != nil {
		return d, true
	}
	return nil, false
}

// docRoot maps a path head to its owning document entry. Sounds shadow voices
// and patterns on a name collision; the collision is user-inflicted and mv
// fixes it.
func (s *Session) docRoot(name string) (root any, mark func(), err error) {
	if d, ok := s.sounds.get(name); ok {
		return d, func() { s.sounds.markDirty(name) }, nil
	}
	if d, ok := s.voices.get(name); ok {
		return d, func() { s.voices.markDirty(name) }, nil
	}
	if d, ok := s.pats.get(name); ok {
		return d, func() { s.pats.markDirty(name) }, nil
	}
	if d, ok := s.songs.get(name); ok {
		return d, func() { s.songs.markDirty(name) }, nil
	}
	return nil, nil, fmt.Errorf("%q: not in document (new / load / builtin first)", name)
}

func patName(id audio.PatternID) string {
	if id == audio.PatternSilence {
		return "-"
	}
	for _, p := range audio.RegisteredPatterns() {
		if p.ID == id {
			if p.Name != "" {
				return p.Name
			}
			return fmt.Sprintf("anon#%d", id)
		}
	}
	return id.String()
}

func soundDur(d *audio.SoundDef) float64 {
	if d.Duration > 0 {
		return d.Duration
	}
	var m float64
	for i := range d.Layer {
		if e := d.Layer[i].Offset + d.Layer[i].Length; e > m {
			m = e
		}
	}
	return m
}

// pitch is the MIDI note a degree and octave above the root sound in the mirrored
// key, as the sequencer resolves a track that does not follow the chord
func (s *Session) pitch(deg, oct int) int {
	sc := audio.ScaleIntervals(s.scale)
	n := len(sc)
	oct += deg / n
	if deg %= n; deg < 0 {
		deg += n
		oct--
	}
	return min(max(s.root+12*oct+sc[deg], 0), 127)
}

// degreeOf is the degree and octave nearest midi in the mirrored key, the lower
// on a tie, and whether midi is exactly that degree
func (s *Session) degreeOf(midi int) (deg, oct int, exact bool) {
	deg, oct, acc := audio.PitchStep(s.root, s.scale, midi)
	return deg, oct, acc == 0
}

// keyName is the mirrored key as the header shows it, "E2 phrygian"
// path is p as a running script names it: read from the script's own directory
// when p is relative, so a recipe runs from anywhere; p as given otherwise
func (s *Session) path(p string) string {
	if s.base == "" || p == "" || filepath.IsAbs(p) {
		return p
	}
	return filepath.Join(s.base, p)
}

func (s *Session) keyName() string { return noteName(s.root) + " " + scaleName(s.scale) }

var pitchNames = [12]string{"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"}

// noteName is a MIDI note in scientific pitch, middle C (60) being C4
func noteName(midi int) string {
	midi = min(max(midi, 0), 127)
	return pitchNames[midi%12] + strconv.Itoa(midi/12-1)
}
