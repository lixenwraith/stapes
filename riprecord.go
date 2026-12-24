package stapes

// A rip's record: what a rip of a session is, kept in the root's rips folder
// when the patterns are saved, so a later session brings the rip back whole,
// its stack, its passes and its keys, from the recording read again, with no
// rip run. A record names the file and its checksum, and comes back only while
// the file is the one ripped.

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/lixenwraith/audio"
)

// ripRecordVersion is the version a record is written in: a record of another
// is refused by name, and its rip run again brings a new one
const ripRecordVersion = 1

// ripRecordDir is the root's folder of rips' records, a JSON file a rip by its
// name
const ripRecordDir = "rips"

// ripRecord is a rip as its record holds it
type ripRecord struct {
	Version  int
	File     string
	Sum      string // the recording's checksum, hex; "" for a score
	Rate     int
	Channels int
	Kind     string
	Words    []string // the words it was ripped with, as rip reads them
	Voices   string
	Compress bool
	Heard    []*audio.VoiceDef
	Passes   []ripPassRecord
	Rip      *audio.Rip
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

// ripRecordPath is the file the record of the rip name is kept in; "" with no
// root
func (s *Session) ripRecordPath(name string) string {
	if d := s.ripRecordsDir(); d != "" {
		return filepath.Join(d, name+".json")
	}
	return ""
}

// keepRipRecords writes the record of each rip of this session to the root's
// rips folder, as the patterns it wrote are saved; nothing with no root
func (s *Session) keepRipRecords() error {
	dir := s.ripRecordsDir()
	if dir == "" || len(s.rips) == 0 {
		return nil
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	for _, name := range slices.Sorted(maps.Keys(s.rips)) {
		rp := s.rips[name]
		rec := ripRecord{Version: ripRecordVersion, File: rp.file, Rate: rp.rate, Channels: rp.channels, Kind: rp.kind,
			Words: rp.opts.words(), Voices: rp.voices, Compress: rp.compress, Heard: rp.heard, Rip: rp.rip}
		if rp.x != nil {
			rec.Sum = hex.EncodeToString(rp.sum[:])
		}
		for _, p := range rp.passes {
			rec.Passes = append(rec.Passes, ripPassRecord{What: p.what, From: p.from, To: p.to, Line: p.line, Says: p.says, At: p.at})
		}
		data, err := json.Marshal(rec)
		if err != nil {
			return fmt.Errorf("the record of %s: %w", name, err)
		}
		if err := os.WriteFile(s.ripRecordPath(name), data, 0o644); err != nil {
			return err
		}
	}
	fmt.Fprintf(s.out, "kept the record of %s in %s\n", listOf(slices.Sorted(maps.Keys(s.rips)), 3), dir)
	return nil
}

// hasRipRecord says whether the root keeps a record of the rip name
func (s *Session) hasRipRecord(name string) bool {
	p := s.ripRecordPath(name)
	return p != "" && fileThere(p)
}

// cmdReopen brings back a rip of an earlier session from its record, the
// recording read again and known by its checksum; the documents as they are
func cmdReopen(s *Session, a []string) error {
	name := a[0]
	if s.rips[name] != nil {
		return fmt.Errorf("%s is ripped in this session already", name)
	}
	path := s.ripRecordPath(name)
	if path == "" {
		return fmt.Errorf("no root to keep records in: %s can be ripped again", name)
	}
	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("no record of %s in %s: a rip's record is kept as its patterns are saved", name, s.ripRecordsDir())
	}
	if err != nil {
		return err
	}
	var rec ripRecord
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&rec); err != nil || rec.Rip == nil {
		return fmt.Errorf("%s: not a rip's record: %v", path, err)
	}
	if rec.Version != ripRecordVersion {
		return fmt.Errorf("%s: a record of version %d, this stapes reads %d: rip %s again", path, rec.Version, ripRecordVersion, name)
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
	if rec.Sum != "" {
		x, rate, channels, sum, err := s.readRecording(rec.File)
		if err != nil {
			return err
		}
		if hex.EncodeToString(sum[:]) != rec.Sum {
			return fmt.Errorf("%s changed since %s was ripped: rip it again", rec.File, name)
		}
		rp.x, rp.rate, rp.channels, rp.sum = x, rate, channels, sum
	}
	for _, p := range rec.Passes {
		rp.passes = append(rp.passes, ripPass{what: p.What, from: p.From, to: p.To, line: p.Line, says: p.Says, at: p.At})
	}
	rp.wrote = map[string]*audio.PatternDef{}
	for _, n := range s.ripWrote(name) {
		if d, ok := s.pats.get(n); ok {
			rp.wrote[n] = clonePatternDef(d)
		}
	}
	s.rips[name] = rp
	held := ""
	if len(rp.passes) > 0 {
		held = ", " + strings.TrimPrefix(ripPassesSaid(rp), " ")
	}
	fmt.Fprintf(s.out, "%s is back from its record: %s of %s%s, its patterns as the documents hold them\n", name, plural(len(rp.rip.Bars), "bar"), rp.file, held)
	return nil
}
