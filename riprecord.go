package stapes

// A rip's record: what a rip of a session is, kept in the root's rips folder
// when the patterns are saved, so a later session brings the rip back whole,
// its stack, its passes and its keys, from the recording read again, with no
// rip run. A record names the file and its checksum, and comes back only while
// the file is the one ripped and the documents' patterns are that rip's.

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"math"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/lixenwraith/audio"
)

// ripRecordVersion is the version a record is written in, and those before it are
// read: a record of a later one is refused by name
const ripRecordVersion = 3

// ripRecordDir is the root's folder of rips' records, a JSON file a rip by its
// name, and beside it <name>.<checksum>.json where two recordings gave one name
const ripRecordDir = "rips"

// ripRecord is a rip as its record holds it
type ripRecord struct {
	Version  int
	File     string // the whole path, and As what was typed where that is another
	As       string `json:",omitempty"`
	Doc      string `json:",omitempty"` // the document it was saved with
	Sum      string // the file's checksum, hex; "" in a score's of version 1
	By       string `json:",omitempty"` // what decoded the file, "" for a WAV
	Rate     int
	Channels int
	Kind     string
	Words    []string // the words it was ripped with, as rip reads them
	Voices   string
	Compress bool
	Heard    []*audio.VoiceDef
	Passes   []ripPassRecord
	Rip      *audio.Rip
	// Made is each entry of the documents the rip, its song and its fit wrote, with
	// the checksum of what they wrote, "" for one edited by hand since
	Made map[string]string `json:",omitempty"`
}

// ripPassRecord is a pass as a record holds it
type ripPassRecord struct {
	What     string
	From, To int
	Line     string
	Says     string
	At       []float64
}

// ripRecordsDir is the folder the root keeps records in; "" with no root
func (s *Session) ripRecordsDir() string {
	if s.files.ripTarget == "" {
		return ""
	}
	return filepath.Join(filepath.Dir(s.files.ripTarget), ripRecordDir)
}

// ripRecordPath is the file the record of the rip name is kept in, what no file is
// named by written as in a URL; "" with no root
func (s *Session) ripRecordPath(name string) string {
	d := s.ripRecordsDir()
	if d == "" {
		return ""
	}
	return filepath.Join(d, strings.NewReplacer("%", "%25", "/", "%2F", `\`, "%5C", ":", "%3A").Replace(name)+".json")
}

// ripRecordFiles are the files that hold a record of the rip name: its own, and
// those of other recordings ripped under it
func (s *Session) ripRecordFiles(name string) []string {
	own := s.ripRecordPath(name)
	if own == "" {
		return nil
	}
	var out []string
	files, _ := os.ReadDir(filepath.Dir(own))
	stem := strings.TrimSuffix(filepath.Base(own), "json")
	for _, f := range files {
		if n := f.Name(); (n == filepath.Base(own) || strings.HasPrefix(n, stem)) && ripRecordName(n) == name {
			out = append(out, filepath.Join(filepath.Dir(own), n))
		}
	}
	return out
}

// ripRecordName is the rip a file of the records' folder is of, "" for one that is no
// record: a rip's name holds no dot
func ripRecordName(file string) string {
	stem, ok := strings.CutSuffix(file, ".json")
	if !ok {
		return ""
	}
	stem, _, _ = strings.Cut(stem, ".")
	name, err := url.PathUnescape(stem)
	if err != nil {
		return ""
	}
	return name
}

// hasRipRecord says whether the root keeps a record of the rip name
func (s *Session) hasRipRecord(name string) bool { return len(s.ripRecordFiles(name)) > 0 }

// recordsRead are the records read last, each parsed once while its file stands as it was:
// a save or a quit asks for one several times, and a long recording's is megabytes
var recordsRead struct {
	sync.Mutex
	of   map[string]readRecord
	size int64
}

type readRecord struct {
	at  diskState
	rec *ripRecord
}

// recordsReadMost is how many bytes of records are held parsed
const recordsReadMost = 32 << 20

// readRipRecord is a record as its file stands, its rip shared with whoever read it last:
// parseRipRecord gives one to keep
func readRipRecord(path string) (*ripRecord, error) {
	m, at := &recordsRead, diskOf(path)
	m.Lock()
	defer m.Unlock()
	was, held := m.of[path]
	if !held || was.at != at || at.size == 0 {
		rec, err := parseRipRecord(path)
		if err != nil {
			return nil, err
		}
		if m.size += at.size; m.of == nil || m.size > recordsReadMost {
			m.of, m.size = map[string]readRecord{}, at.size
		}
		was = readRecord{at, rec}
		m.of[path] = was
	}
	rec := *was.rec
	rec.Made, rec.Passes = maps.Clone(rec.Made), slices.Clone(rec.Passes)
	return &rec, nil
}

// parseRipRecord reads a record, refusing one of a later version by it
func parseRipRecord(path string) (*ripRecord, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var v struct{ Version int }
	if err := json.Unmarshal(data, &v); err != nil {
		return nil, fmt.Errorf("%s: not a rip's record: %w", path, err)
	}
	if v.Version < 1 || v.Version > ripRecordVersion {
		return nil, fmt.Errorf("%s: a record of version %d, this stapes reads %d: rip %s again", path, v.Version, ripRecordVersion, ripRecordName(filepath.Base(path)))
	}
	rec := new(ripRecord)
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(rec); err != nil {
		return nil, fmt.Errorf("%s: not a rip's record: %w", path, err)
	}
	if rec.Rip == nil {
		return nil, fmt.Errorf("%s: not a rip's record: it holds no rip", path)
	}
	if rec.Version == 1 { // its words are quoted as a line holds them
		rec.Words = splitArgs(strings.Join(rec.Words, " "))
	}
	return rec, nil
}

// ripEntries are the documents' entries named as a rip under name, its song and its
// fit name theirs: its patterns and voices, the song, its patterns and its drums
func (s *Session) ripEntries(name string) []string {
	out := s.ripWrote(name)
	for _, n := range s.pats.order {
		if dictionaryName(name, n) {
			out = append(out, n)
		}
	}
	for d := range audio.DrumCount {
		if n := name + "_" + audio.InstrumentName(d); s.sounds.has(n) {
			out = append(out, n)
		}
	}
	if s.songs.has(name) {
		out = append(out, name)
	}
	return out
}

// ripHere is whether the documents hold a pattern or the song of the rip name: its drums
// and voices stand in the sounds' document, which may be any
func (s *Session) ripHere(name string) bool {
	return slices.ContainsFunc(s.ripEntries(name), func(n string) bool { return s.pats.has(n) || s.songs.has(n) })
}

// entrySum is the checksum of an entry as a document writes it, a song's before
// another's of the name; "" for none
func (s *Session) entrySum(n string) string {
	var data []byte
	var err error
	if d, ok := s.songs.get(n); ok {
		data, err = audio.MarshalPatternFile(&audio.PatternSpecFile{Song: []*audio.SongDef{d}})
	} else if d, ok := s.pats.get(n); ok {
		return patternSum(d)
	} else if d, ok := s.sounds.get(n); ok {
		data, err = audio.MarshalSounds([]*audio.SoundDef{d})
	} else if d, ok := s.voices.get(n); ok {
		data, err = audio.MarshalVoices([]*audio.VoiceDef{d})
	} else {
		return ""
	}
	return textSum(data, err)
}

func patternSum(d *audio.PatternDef) string {
	return textSum(audio.MarshalPatternDefs([]*audio.PatternDef{d}))
}

func textSum(data []byte, err error) string {
	if err != nil {
		return "" // what no document holds
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:8])
}

// keepRipRecords writes the record of each rip of this session whose patterns or
// song the documents hold to the root's rips folder, as the patterns are saved;
// nothing with no root. One that cannot be kept is said, and fails neither the save
// nor the others.
func (s *Session) keepRipRecords() error {
	dir := s.ripRecordsDir()
	if dir == "" {
		return nil
	}
	var kept []string
	script := s.hist.press != 0 && s.hist.depth > 1 // the TUI's, which else holds no rip over another's patterns
	for _, name := range slices.Sorted(maps.Keys(s.rips)) {
		if !s.ripHere(name) || script && s.ofAnother(name, s.rips[name]) {
			continue
		}
		if err := s.keepRipRecord(name, s.rips[name]); err != nil {
			fmt.Fprintf(s.out, "the record of %s is not kept: %v\n", name, err)
			continue
		}
		kept = append(kept, name)
	}
	if len(kept) > 0 {
		fmt.Fprintf(s.out, "kept the record of %s in %s\n", listOf(kept, 3), dir)
	}
	return nil
}

// ofAnother is whether the document in hand holds more of the patterns a record's rip
// made than of the rip in hand: a script opened it over that one's. Where the lines so far
// did open it, and made nothing of the rip, its own record need hold no fewer.
func (s *Session) ofAnother(name string, rp *ripped) bool {
	opened := s.pats.edit != nil && s.pats.edit.srcSet
	if s.ripEdit != nil {
		if _, made := s.ripEdit.was[name]; made {
			opened = false
		}
	}
	return slices.ContainsFunc(s.ripRecordFiles(name), func(f string) bool {
		rec, err := readRipRecord(f)
		if err != nil {
			return false
		}
		held, _, _ := s.madeOwn(rec)
		return s.madeMore(rec, name, rp) || opened && s.savedWith(name, rec) && !(rec.ripAs(rp) && rec.passed(rp)) && held >= s.asWrote(name, rp)
	})
}

// madeMore is whether a record's rip made more of the patterns the documents hold of the
// name than the rip in hand did: as they were made, then with those edited since, then
// where it made them all and some of the other's are gone
func (s *Session) madeMore(rec *ripRecord, name string, rp *ripped) bool {
	held, there, whole := s.madeOwn(rec)
	as, here := s.asWrote(name, rp), 0
	for n := range rp.wrote {
		if s.pats.has(n) {
			here++
		}
	}
	return held > as || held == as && (there > here || there == here && whole && here < len(rp.wrote))
}

// madeOwn is how many patterns of its own a record's rip made that the documents hold as
// it made them, how many they hold at all, and whether the first is all of them
func (s *Session) madeOwn(rec *ripRecord) (held, there int, whole bool) {
	whole = true
	for n, sum := range rec.Made {
		if _, _, own := ripNamed(n); !own {
			continue
		}
		if s.pats.has(n) {
			there++
		}
		if sum != "" && s.entrySum(n) == sum {
			held++
		} else {
			whole = false
		}
	}
	return held, there, whole
}

// asWrote is how many patterns of a rip the documents hold as it wrote them, but for the
// voices a fit gave its tracks
func (s *Session) asWrote(name string, rp *ripped) (n int) {
	for k, d := range rp.wrote {
		if now, ok := s.pats.get(k); ok && patternSum(onVoicesOf(now, d, name)) == patternSum(d) {
			n++
		}
	}
	return n
}

// wrote is whether a record's rip wrote the patterns the rip rp did
func (rec *ripRecord) wrote(name string, rp *ripped) bool {
	made := rec.written(name, rp.opts.patternBars())
	return len(made) == len(rp.wrote) && !slices.ContainsFunc(made, func(d *audio.PatternDef) bool {
		was, ok := rp.wrote[d.Name]
		return !ok || patternSum(was) != patternSum(d)
	})
}

// keepRipRecord writes a rip's record, in the place of the one of its name, or beside
// it where that is of another recording, or of the rip as another document holds it
func (s *Session) keepRipRecord(name string, rp *ripped) error {
	file, err := filepath.Abs(s.path(rp.file))
	if err != nil {
		return err
	}
	as := rp.file
	if as == file {
		as = ""
	}
	rec := ripRecord{Version: ripRecordVersion, File: file, As: as, By: rp.by, Rate: rp.rate, Channels: rp.channels, Kind: rp.kind,
		Words: splitArgs(strings.Join(rp.opts.words(), " ")), Voices: rp.voices, Compress: s.songMade(name), Heard: rp.heard, Rip: rp.rip}
	switch {
	case rp.x == nil:
		data, err := os.ReadFile(file)
		if err != nil {
			return err
		}
		sum := sha256.Sum256(data)
		rec.Sum = hex.EncodeToString(sum[:])
	case rp.sum == [sha256.Size]byte{}: // heard as a stream, which reads no whole file
		again, err := s.readRecording(file)
		if err != nil {
			return err
		}
		if len(again.x) != len(rp.x) {
			return fmt.Errorf("%s changed since it was heard", file)
		}
		rp.channels, rp.sum, rp.by = again.channels, again.sum, again.by
		rec.Channels, rec.By, rec.Sum = again.channels, again.by, hex.EncodeToString(again.sum[:])
	default:
		rec.Sum = hex.EncodeToString(rp.sum[:])
	}
	for _, p := range rp.passes {
		rec.Passes = append(rec.Passes, ripPassRecord{What: p.what, From: p.from, To: p.to, Line: p.line, Says: p.says, At: p.at})
	}
	rec.Made = s.madeOf(name, rp)
	if s.pats.src != "" {
		rec.Doc, _ = filepath.Abs(s.pats.src)
	}
	return s.placeRecord(name, &rec)
}

// placeRecord writes a record of the rip name where it goes (recordPlace), any other of the
// document's, of another recording, then no document's
func (s *Session) placeRecord(name string, rec *ripRecord) error {
	path := s.recordPlace(name, rec)
	for _, f := range s.ripRecordFiles(name) {
		if was, err := readRipRecord(f); err == nil && f != path && was.Doc != "" && was.Doc == rec.Doc {
			its := *was
			its.Doc = ""
			if err := writeRipRecord(f, &its); err != nil {
				return err
			}
		}
	}
	return writeRipRecord(path, rec)
}

// madeOf is what a record says a rip made: each entry the documents hold of it as they
// hold it, but a pattern edited since as the rip wrote it, and one a hand made beside
// them under a name of its as edited
func (s *Session) madeOf(name string, rp *ripped) map[string]string {
	made := map[string]string{}
	for _, n := range s.ripEntries(name) {
		made[n] = s.entrySum(n)
		if _, _, own := ripNamed(n); own && len(rp.wrote) > 0 && rp.wrote[n] == nil {
			made[n] = ""
		}
	}
	for n, d := range rp.wrote { // the rip's voices, which a fit gave its tracks, are no edit
		if now, ok := s.pats.get(n); !ok || patternSum(onVoicesOf(now, d, name)) != patternSum(d) {
			made[n] = patternSum(d)
		}
	}
	return made
}

// recordPlace is the file a record of the rip name goes into: over the one of the same
// recording and document, else the name's own where that is free, or of a version that
// names no document and of what the one in hand holds, else one beside it, so that no
// save takes another document's
func (s *Session) recordPlace(name string, rec *ripRecord) string {
	own := s.ripRecordPath(name)
	same := func(was *ripRecord) bool { return was.Sum == rec.Sum || was.Sum == "" && was.File == rec.File }
	for _, f := range s.ripRecordFiles(name) {
		if was, err := readRipRecord(f); err == nil && same(was) && was.Doc == rec.Doc {
			return f
		}
	}
	beside := func(mark string) string { return strings.TrimSuffix(own, "json") + mark[:8] + ".json" }
	was, err := readRipRecord(own)
	switch {
	case errors.Is(err, fs.ErrNotExist):
		return own
	case err != nil || !same(was):
		if at := beside(rec.Sum); !fileThere(at) {
			return at
		}
	case was.Doc == "":
		if o, err := readRipWords(was.File, was.Words); err == nil {
			if s.holds(name, was, o.patternBars()).any() {
				return own
			}
		}
	}
	sum := sha256.Sum256([]byte(rec.Sum + rec.Doc))
	return beside(hex.EncodeToString(sum[:]))
}

// onVoicesOf is a pattern of the rip name with the voices of was on the tracks that
// play the rip's own, as fit leaves them
func onVoicesOf(d, was *audio.PatternDef, name string) *audio.PatternDef {
	d = clonePatternDef(d)
	for i := range d.Track {
		if i < len(was.Track) && slices.Contains(ripVoices(name), d.Track[i].Instr) {
			d.Track[i].Instr = was.Track[i].Instr
		}
	}
	return d
}

// writeRipRecord writes a record whole or not at all, one in its place standing
// until the new one is on the disk
func writeRipRecord(path string, rec *ripRecord) error {
	data, err := json.Marshal(rec)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp := path + ".new"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		os.Remove(tmp)
		return err
	}
	recordsRead.Lock() // two writes may fall in one tick of the file's clock
	delete(recordsRead.of, path)
	recordsRead.Unlock()
	return os.Rename(tmp, path)
}

// markEdited notes in a rip's record the entries of it edited by hand, which a later
// session asks about before it writes over them
func (s *Session) markEdited(name string, edited, made []string) error {
	rec, path, err := s.ripRecordOf(name)
	for _, f := range s.ripRecordFiles(name) { // the document's own, just kept, before any it holds more of
		if own, err := readRipRecord(f); err == nil && s.savedWith(name, own) && own.wrote(name, s.rips[name]) {
			rec, path = own, f
		}
	}
	if err != nil {
		return err
	}
	if rec.Made == nil { // of version 1, which the patterns' next save writes anew
		return nil
	}
	was := maps.Clone(rec.Made)
	for _, n := range edited {
		rec.Made[n] = ""
	}
	for _, n := range made { // one marked before, and made again since
		if rec.Made[n] == "" {
			rec.Made[n] = s.entrySum(n)
		}
	}
	if maps.Equal(was, rec.Made) {
		return nil
	}
	return writeRipRecord(path, rec)
}

// songMade is whether the documents hold the song compress made of a rip
func (s *Session) songMade(name string) bool {
	rp := s.rips[name]
	return rp != nil && rp.compress && s.songs.has(name)
}

// ofSounds is whether an entry of the rip name is a voice or a drum, which stands in the
// sounds' document, whichever is in hand
func ofSounds(name, entry string) bool {
	drum, is := audio.InstrumentByName(strings.TrimPrefix(entry, name+"_"))
	return slices.Contains(ripVoices(name), entry) || is && drum.IsDrum()
}

// ripHeld is how far the documents are the ones a record was kept of: how many of the
// rip's own patterns they hold as it made them, how many of all its entries, its song's
// among them, how many edited since, and how many they lack
type ripHeld struct{ own, as, edited, gone int }

func (h ripHeld) any() bool { return h.as+h.edited > 0 }

func (s *Session) holds(name string, rec *ripRecord, bars int) (h ripHeld) {
	made := rec.Made
	if made == nil { // of version 1, which kept the rip alone
		made = map[string]string{}
		for _, d := range rec.written(name, bars) {
			made[d.Name] = patternSum(d)
		}
	}
	for e, sum := range made {
		switch now := s.entrySum(e); {
		case ofSounds(name, e):
		case !s.pats.has(e) && !s.songs.has(e):
			h.gone++
		case now == sum:
			h.as++
			if _, _, own := ripNamed(e); own {
				h.own++
			}
		case sum == "":
			h.edited++
		}
	}
	if h.any() {
		return h
	}
	for _, d := range rec.written(name, bars) { // each edited since the record was kept
		if now, ok := s.pats.get(d.Name); ok && mostly(now, d) {
			h.edited++
		}
	}
	return h
}

// holdsAll is whether the documents hold every pattern of a record's rip, and its song,
// as they were made, as a copy of its document does
func (s *Session) holdsAll(name string, rec *ripRecord) bool {
	all := false
	for n, sum := range rec.Made {
		if ofSounds(name, n) {
			continue
		}
		if all = sum != "" && s.entrySum(n) == sum; !all {
			return false
		}
	}
	return all
}

// savedWith is whether a record was saved with the very document in hand, which holds
// patterns named as the rip's, however they were edited since
func (s *Session) savedWith(name string, rec *ripRecord) bool {
	doc, err := filepath.Abs(s.pats.src)
	return s.pats.src != "" && err == nil && rec.Doc == doc && s.ripHere(name)
}

// written is the patterns the rip wrote, whose tracks name its lines' voices as heard: a
// fit names its own on the rip since, and in no pattern
func (rec *ripRecord) written(name string, bars int) []*audio.PatternDef {
	lines := ripLines(rec.Rip)
	fitted := make([]*audio.VoiceDef, len(lines))
	for i, l := range lines {
		if fitted[i] = *l.voice; i < len(rec.Heard) {
			*l.voice = rec.Heard[i]
		}
	}
	out := rec.Rip.Patterns(name, bars)
	for i, l := range lines {
		*l.voice = fitted[i]
	}
	return out
}

// isOf is whether a record is of the rip rp as it stands, with its passes, its voices and
// its song
func (rec *ripRecord) isOf(rp *ripped) bool {
	return rec.ripAs(rp) && rec.Voices == rp.voices && rec.Compress == rp.compress && rec.passed(rp)
}

// ripAs is whether a record is of the recording of the rip rp, or the score, by its notes,
// ripped as it was
func (rec *ripRecord) ripAs(rp *ripped) bool {
	score := rp.x == nil && slices.EqualFunc(rec.Rip.Notes, rp.rip.Notes, func(x, y audio.RipNote) bool { return x.Start == y.Start && x.MIDI == y.MIDI })
	words := func(of []string) []string {
		return slices.DeleteFunc(slices.Clone(of), func(w string) bool { return w == "again" })
	}
	return (rec.Sum == hex.EncodeToString(rp.sum[:]) || score) &&
		slices.Equal(words(rec.Words), words(splitArgs(strings.Join(rp.opts.words(), " ")))) && len(rec.Rip.Bars) == len(rp.rip.Bars) && rec.Rip.BPM == rp.rip.BPM
}

// passed is whether a record holds the passes a rip was given, and no other: the same
// taps, however written, or the same line named over the same notes
func (rec *ripRecord) passed(rp *ripped) bool {
	last := func(line string) string { return line[strings.LastIndexByte(line, ' ')+1:] }
	return slices.EqualFunc(rec.Passes, rp.passes, func(p ripPassRecord, q ripPass) bool {
		return p.What == q.what && p.From == q.from && p.To == q.to && (p.What == doubtBeat || last(p.Line) == last(q.line)) &&
			slices.EqualFunc(p.At, q.at, func(x, y float64) bool { return math.Abs(x-y) < 0.001 })
	})
}

// mostly is whether a pattern still holds three in four of another's notes and hits
func mostly(d, was *audio.PatternDef) bool {
	held, all := 0, 0
	for i, t := range was.Track {
		for _, e := range t.Event {
			all++
			if i < len(d.Track) && slices.ContainsFunc(d.Track[i].Event, func(x audio.StepDef) bool { return x.Pos == e.Pos && x.Deg == e.Deg && x.Oct == e.Oct }) {
				held++
			}
		}
	}
	return all > 0 && 4*held >= 3*all
}

// ripRecordOf is the record of the rip name the documents' entries are of, and its file:
// of several, the one whose rip's patterns they hold most of, then the one saved with the
// document in hand, the one they hold most of in all, lack least of and have the song of,
// else the newest. It refuses where they hold entries of the name and none is as any
// record's rip made it, unless the song names its file.
func (s *Session) ripRecordOf(name string) (*ripRecord, string, error) {
	files := s.ripRecordFiles(name)
	switch {
	case s.ripRecordsDir() == "":
		return nil, "", fmt.Errorf("no root to keep records in: %s can be ripped again", name)
	case len(files) == 0:
		return nil, "", fmt.Errorf("no record of %s in %s: a rip's record is kept as its patterns are saved", name, s.ripRecordsDir())
	}
	var best *ripRecord
	var path string
	var refused error
	var most []int
	slices.SortStableFunc(files, func(x, y string) int { return modTime(y).Compare(modTime(x)) }) // of equals the newest
	for _, f := range files {
		rec, err := readRipRecord(f)
		if err != nil {
			refused = cmp.Or(refused, err)
			continue
		}
		o, err := readRipWords(rec.File, rec.Words)
		if err != nil {
			refused = cmp.Or(refused, fmt.Errorf("%s: %w", f, err))
			continue
		}
		h := s.holds(name, rec, o.patternBars())
		if !h.any() && rec.File == s.ripFrom(name) {
			h.edited = 1
		}
		is := func(b bool) int { return map[bool]int{true: 1}[b] }
		saved := s.savedWith(name, rec)
		if fit := []int{is(saved || h.any()), h.own, is(saved), h.as, -h.gone, is(rec.Compress && s.songs.has(name)), h.edited}; best == nil || slices.Compare(fit, most) > 0 {
			best, path, most = rec, f, fit
		}
	}
	switch {
	case best == nil:
		return nil, "", refused
	case most[0] == 0 && len(files) > 1:
		return nil, "", fmt.Errorf("%s names %d rips, of %s among them: load the patterns of the one meant first", name, len(files), best.File)
	case most[0] == 0 && s.ripHere(name):
		return nil, "", fmt.Errorf("the record of %s is of another rip, of %s: none of the documents' entries named of %s is that rip's", name, best.File, name)
	}
	return best, path, nil
}

// recordPasses are the passes a record holds of the rip a rip again takes the place
// of, where that is of an earlier session and not brought back: passAgain gives them
// to the new one as it does a rip's in hand
func (s *Session) recordPasses(f []string) (passes []ripPass) {
	if len(f) < 4 || f[0] != "rip" || !slices.Contains(f[3:], "again") || s.rips[f[2]] != nil {
		return nil
	}
	rec, _, err := s.ripRecordOf(f[2])
	if err != nil {
		return nil
	}
	return rec.passes()
}

// passes are a record's, each of the recording the record is of
func (rec *ripRecord) passes() (passes []ripPass) {
	var of [sha256.Size]byte
	hex.Decode(of[:], []byte(rec.Sum))
	for _, p := range rec.Passes {
		passes = append(passes, ripPass{what: p.What, from: p.From, to: p.To, line: p.Line, says: p.Says, at: p.At, of: of})
	}
	return passes
}

// cmdReopen brings back a rip of an earlier session from its record, the
// recording read again and known by its checksum; the documents as they are
func cmdReopen(s *Session, a []string) error {
	name := a[0]
	if s.rips[name] != nil {
		return fmt.Errorf("%s is ripped in this session already", name)
	}
	_, path, err := s.ripRecordOf(name)
	if err != nil {
		return err
	}
	rec, err := parseRipRecord(path) // its rip is the session's from here
	if err != nil {
		return err
	}
	o, err := readRipWords(rec.File, rec.Words)
	if err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	if !fileThere(s.path(rec.File)) {
		return fmt.Errorf("%s, which %s was ripped from, is gone: rip a file again under its name", rec.File, name)
	}
	rp := &ripped{rip: rec.Rip, file: rec.File, rate: rec.Rate, channels: rec.Channels, kind: rec.Kind, opts: o,
		voices: rec.Voices, compress: rec.Compress, heard: rec.Heard}
	if at, err := filepath.Abs(s.path(rec.As)); rec.As != "" && err == nil && at == rec.File { // as typed, where that still finds it
		rp.file = rec.As
	}
	changed := fmt.Errorf("%s changed since %s was ripped: rip it again", rec.File, name)
	if isMIDI(rec.File) {
		data, err := os.ReadFile(s.path(rec.File))
		if err != nil {
			return err
		}
		if sum := sha256.Sum256(data); rec.Sum != "" && hex.EncodeToString(sum[:]) != rec.Sum {
			return changed
		}
	} else {
		if sum, err := sumOf(s.path(rec.File)); err != nil { // before another's file is decoded
			return err
		} else if hex.EncodeToString(sum[:]) != rec.Sum {
			return changed
		}
		again, err := s.readRecording(rec.File)
		if err != nil {
			return err
		}
		rp.x, rp.rate, rp.channels, rp.sum, rp.by = again.x, again.rate, again.channels, again.sum, again.by
		if rp.by != rec.By {
			fmt.Fprintf(s.out, "%s was decoded by %s when %s was ripped and by %s now: its samples may differ by a hair from those the rip heard\n", rec.File, rec.By, name, rp.by)
		}
	}
	rp.passes = rec.passes()
	rp.wrote = map[string]*audio.PatternDef{}
	for _, d := range rec.written(name, o.patternBars()) {
		rp.wrote[d.Name] = d
	}
	s.rips[name] = rp
	held := ""
	if len(rp.passes) > 0 {
		held = ", " + strings.TrimPrefix(ripPassesSaid(rp), " ")
	}
	fmt.Fprintf(s.out, "%s is back from its record: %s of %s%s, its patterns as the documents hold them\n", name, plural(len(rp.rip.Bars), "bar"), rp.file, held)
	return nil
}

// recordTitle is a record as records lists it: its rip's name, and where another of the
// name stands beside it, the mark that parts them
func recordTitle(file string) string {
	stem := strings.TrimSuffix(file, ".json")
	title, err := url.PathUnescape(stem)
	if err != nil {
		return stem
	}
	return title
}

// cmdRecords lists the root's records of rips, and with del removes those named: the
// one thing that does, as a save replaces a rip's own and no other
func cmdRecords(s *Session, a []string) error {
	dir := s.ripRecordsDir()
	if dir == "" {
		return errors.New("no root to keep records in")
	}
	if len(a) > 0 {
		if a[0] != "del" || len(a) < 2 {
			return fmt.Errorf("usage: %s", commands["records"].usage)
		}
		return s.delRecords(dir, a[1:])
	}
	files, err := os.ReadDir(dir)
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	n, gone := 0, 0
	for _, f := range files {
		name := ripRecordName(f.Name())
		if name == "" {
			continue
		}
		n++
		word, here := s.recordStands(name, filepath.Join(dir, f.Name()))
		if !here {
			gone++
		}
		fmt.Fprintf(s.out, "%s  %s\n", recordTitle(f.Name()), word)
	}
	fmt.Fprintf(s.out, "%s in %s, %d of patterns the documents in hand do not hold: records del <name> ... removes the ones named\n", plural(n, "record"), dir, gone)
	return nil
}

// recordStands says of a record what it is of, and how it stands to the documents and
// to the file it was ripped from; false where the documents hold nothing it made
func (s *Session) recordStands(name, path string) (string, bool) {
	rec, err := readRipRecord(path)
	if err != nil {
		return err.Error(), true // what it is of cannot be told, so nor that it is gone
	}
	o, err := readRipWords(rec.File, rec.Words)
	if err != nil {
		return err.Error(), true
	}
	parts := []string{plural(len(rec.Rip.Bars), "bar") + " of " + rec.File}
	if !fileThere(s.path(rec.File)) {
		parts[0] += ", which is gone"
	}
	if n := len(rec.Passes); n > 0 {
		parts = append(parts, strings.TrimPrefix(ripPassesSaid(&ripped{passes: make([]ripPass, n)}), " "))
	}
	if fi, err := os.Stat(path); err == nil {
		with := ""
		if rec.Doc != "" {
			with = " with " + filepath.Base(rec.Doc)
		}
		parts = append(parts, "kept "+fi.ModTime().Format(time.DateOnly)+with)
	}
	_, best, err := s.ripRecordOf(name) // of two of a name one, which reopen brings back
	here := err == nil && best == path && (s.savedWith(name, rec) || s.holds(name, rec, o.patternBars()).any()) || s.holdsAll(name, rec)
	if here {
		parts = append(parts, "its patterns are in hand")
	} else {
		parts = append(parts, "its patterns are not in the documents in hand")
	}
	return strings.Join(parts, " · "), here
}

// delRecords removes the records named, as the list names them, all of them there or
// none removed
func (s *Session) delRecords(dir string, names []string) error {
	files, _ := os.ReadDir(dir)
	var paths []string
	names = slices.Compact(slices.Sorted(slices.Values(names)))
	for _, n := range names {
		at := slices.IndexFunc(files, func(f os.DirEntry) bool { return ripRecordName(f.Name()) != "" && recordTitle(f.Name()) == n })
		if at < 0 {
			return fmt.Errorf("no record %s in %s: nothing removed", n, dir)
		}
		paths = append(paths, filepath.Join(dir, files[at].Name()))
	}
	for i, p := range paths {
		if err := os.Remove(p); err != nil {
			return err
		}
		fmt.Fprintf(s.out, "removed the record %s\n", names[i])
	}
	return nil
}

func modTime(file string) time.Time {
	if info, err := os.Stat(file); err == nil {
		return info.ModTime()
	}
	return time.Time{}
}

// recordsOwed are the rips of this session the documents hold entries of whose record
// is not kept, or not as they stand now: a fit, a song or a pass since
func (s *Session) recordsOwed() []string {
	if s.ripRecordsDir() == "" {
		return nil
	}
	var owed []string
	for _, name := range slices.Sorted(maps.Keys(s.rips)) {
		rp := s.rips[name]
		if !s.ripHere(name) {
			continue
		}
		rec, _, err := s.ripRecordOf(name)
		if err != nil || !rec.ripAs(rp) || rec.Voices != rp.voices && (rp.voices == "" || s.voicesSum(name) != "") || !rec.Compress && s.songMade(name) || !rec.passed(rp) {
			owed = append(owed, name)
			continue
		}
		at, _ := filepath.Abs(s.path(rp.file)) // a recording moved is ripped again from where it is
		if was, _ := filepath.Abs(s.path(rec.File)); was != at {
			owed = append(owed, name)
		}
	}
	return owed
}
