package stapes

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/lixenwraith/audio"
)

// saidSet is what the listener said of a set, as it is kept beside it
type saidSet struct {
	About   string           `json:"about"`
	Dir     string           `json:"dir"`
	Updated string           `json:"updated"`
	Page    saidPage         `json:"page"`
	Clips   map[string]*told `json:"clips"`
}

// saidPage is what was said of the set as a whole: words, an answer a question, and when
// the listener was done
type saidPage struct {
	Note    string         `json:"note"`
	Answers []reviewAnswer `json:"answers"`
	Done    string         `json:"done,omitempty"`
}

type reviewAnswer struct {
	Key   string `json:"key"`
	Ask   string `json:"ask"`
	Said  string `json:"said"`
	Words string `json:"words"`
}

// told is what was said of a cut, or of a rip or a recording with no set: a verdict,
// words, and the marks, each with when it was said last
type told struct {
	Title   string  `json:"title"`
	Secs    float64 `json:"secs"`
	Verdict string  `json:"verdict"`
	Note    string  `json:"note"`
	Updated struct {
		Verdict string `json:"verdict,omitempty"`
		Note    string `json:"note,omitempty"`
		Marks   string `json:"marks,omitempty"`
	} `json:"updated"`
	Marks []mark `json:"marks"`
}

// mark is a stretch the listener marked, with a kind of fault and words, either of which
// may be none: drawn by hand, made by a key as it played, or that of the notes it is about
type mark struct {
	T0    float64    `json:"t0"`
	T1    float64    `json:"t1"`
	By    string     `json:"by"` // a row of markedBy
	ID    string     `json:"id"`
	N     int        `json:"n"`
	Fault string     `json:"fault"`
	Text  string     `json:"text"`
	About string     `json:"about,omitempty"` // the line a stretch is about
	Made  string     `json:"made"`
	Notes []markNote `json:"notes,omitempty"`
}

var markedBy = []string{"note", "drag", "key"}

// markNote is a note or a hit a mark is about: a hit has no key, no name and no length
type markNote struct {
	Part   string  `json:"part"`
	Key    *int    `json:"key"`
	Pitch  string  `json:"pitch"`
	Start  float64 `json:"start"`
	Length float64 `json:"length"`
	Title  string  `json:"title"`
}

func utc() string { return time.Now().UTC().Format(time.RFC3339) }

// readSaid is what was said of a set, nothing where nothing was. A file that does not
// read is refused, for it would be written over.
func readSaid(dir string) (saidSet, error) {
	var out saidSet
	data, err := os.ReadFile(filepath.Join(dir, saidFile))
	switch {
	case errors.Is(err, fs.ErrNotExist):
	case err != nil:
		return out, err
	default:
		if err := json.Unmarshal(data, &out); err != nil {
			return out, fmt.Errorf("%s: %w: it holds what was said, and stays as it is until it reads or is put elsewhere", filepath.Join(dir, saidFile), err)
		}
	}
	if out.Clips == nil {
		out.Clips = map[string]*told{}
	}
	return out, nil
}

// keep writes what was said beside the set, whole and at once
func (r *review) keep() error {
	r.said.About, r.said.Dir, r.said.Updated = "What the listener marked and wrote", filepath.Base(r.dir), utc()
	if r.said.Page.Answers == nil {
		r.said.Page.Answers = []reviewAnswer{}
	}
	for _, t := range r.said.Clips {
		if t.Marks == nil {
			t.Marks = []mark{}
		}
	}
	data, err := json.MarshalIndent(&r.said, "", " ")
	if err != nil {
		return err
	}
	return writeWhole(filepath.Join(r.dir, saidFile), data)
}

// toldAt is what was said of a cut, a rip, or a recording opened, by its name; nil for
// nothing yet
func (s *Session) toldAt(name string) *told {
	if i := s.review.cut(name); i >= 0 {
		return s.review.said.Clips[s.review.set.Clips[i].Key]
	}
	if rp := s.heardAs(name); rp != nil {
		return rp.told
	}
	return nil
}

// toldOf is the same to be said something of, blank where nothing was
func (s *Session) toldOf(name string) (*told, error) {
	rp := s.heardAs(name)
	if rp != nil && !rp.recalled {
		s.recall(name, rp)
	}
	if t := s.toldAt(name); t != nil {
		return t, nil
	}
	if i := s.review.cut(name); i >= 0 {
		c, secs := &s.review.set.Clips[i], 0.0
		if rp != nil {
			secs = finely(rp.seconds())
		}
		return &told{Title: c.Title, Secs: cmp.Or(c.Secs, secs)}, nil
	}
	if rp == nil {
		return nil, fmt.Errorf("%q: nothing ripped or opened under that name", name)
	}
	return &told{Title: recordingWord(name), Secs: finely(rp.seconds())}, nil
}

// keepTold keeps what was said of a name as it is said: beside its set, or in the root's
// folder of what was set of a recording
func (s *Session) keepTold(name string, t *told) error {
	if i := s.review.cut(name); i >= 0 {
		s.review.said.Clips[s.review.set.Clips[i].Key] = t
		return s.review.keep()
	}
	rp := s.heardAs(name)
	rp.told = t
	return s.keepListened(rp, func(l *listened) {
		if l.Said == nil {
			l.Said = map[string]*told{}
		}
		l.Said[rp.keptAs(name)] = rp.told
	})
}

// keptAs is what a rip's channels and marks are kept under among its recording's: its
// name, the file's of the notes laid on it, or none for the recording itself
func (rp *ripped) keptAs(name string) string {
	if rp.plain {
		return ""
	}
	return recordingWord(name)
}

// sayKept says what was done, and that it is not kept where that failed
func (s *Session) sayKept(err error, format string, words ...any) error {
	kept := ""
	if err != nil {
		kept = " · not kept past this session: " + err.Error()
	}
	fmt.Fprintf(s.out, format+"%s\n", append(words, kept)...)
	return nil
}

// --- the kinds of fault ---

// fault is a kind of fault a mark says: its key, its short name and its whole name, the
// group it is offered under, and old for one shown where it was given and offered no more
type fault struct {
	key, short, whole string
	old               bool
}

// ownFaults are the kinds offered where no set names any
var ownFaults = []fault{
	{"missing", "missing", "missing (a note played and not written)", false}, {"extra", "extra", "extra (a note nobody plays)", false},
	{"long", "too long", "too long", false}, {"short", "too short", "too short", false}, {"pitch", "wrong pitch", "wrong pitch", false},
	{"line", "wrong line", "wrong line", false}, {"timing", "late or early", "late or early", false},
	{"xhit", "extra hit", "extra hit", false}, {"mhit", "missing hit", "missing hit", false}, {"bars", "bars", "bars (tempo or bar lines)", false},
}

// everFaults are offered always
var everFaults = []fault{{"sound", "the sound", "the sound itself", false}, {"other", "something else", "something else", false}, {"right", "nothing wrong", "nothing wrong here", false}}

// faultsOf are the kinds of fault a name's marks take: its set's, or stapes' own
func (s *Session) faultsOf(name string) []fault {
	out := slices.Clone(ownFaults)
	if s.review.cut(name) >= 0 && len(s.review.set.Faults) > 0 {
		out = nil
		for _, f := range s.review.set.Faults {
			at := func(i int) string {
				if i < len(f) {
					return f[i]
				}
				return ""
			}
			if at(0) != "" {
				out = append(out, fault{at(0), cmp.Or(at(1), at(0)), cmp.Or(at(2), at(1), at(0)), at(3) == "old"})
			}
		}
	}
	for _, f := range everFaults {
		if !slices.ContainsFunc(out, func(o fault) bool { return o.key == f.key }) {
			out = append(out, f)
		}
	}
	return out
}

// faultNamed is a kind by its key, named by the key itself where none has it
func (s *Session) faultNamed(name, key string) fault {
	all := s.faultsOf(name)
	if i := slices.IndexFunc(all, func(f fault) bool { return f.key == key }); i >= 0 {
		return all[i]
	}
	return fault{key: key, short: key, whole: key}
}

// markWords says a mark
func (s *Session) markWords(name string, m *mark) string {
	at := stamp(m.T0) + " to " + stamp(m.T1)
	if m.T1 <= m.T0 {
		at = stamp(m.T0)
	}
	parts := []string{at}
	if m.Fault != "" {
		parts = append(parts, s.faultNamed(name, m.Fault).short)
	}
	var of []string
	for _, n := range m.Notes {
		of = append(of, strings.TrimSpace(n.Part+" "+n.Pitch))
	}
	if len(of) > 0 {
		parts = append(parts, listOf(of, 4))
	} else if m.About != "" {
		parts = append(parts, m.About)
	}
	if m.Text != "" {
		parts = append(parts, m.Text)
	}
	return strings.Join(parts, " · ")
}

// --- the verbs ---

// cmdVerdict gives the cut in hand one of its set's answers, or takes back the one it has
func cmdVerdict(s *Session, a []string) error {
	r := s.review
	if r == nil {
		return errors.New("a verdict is of a cut of a set: review <folder> opens one")
	}
	name, key := r.name(r.at), r.set.Clips[r.at].Key
	if s.opened[name] == nil {
		return fmt.Errorf("no cut of %s is in hand: review go %s takes one", r.title(), key)
	}
	t, err := s.toldOf(name)
	if err != nil {
		return err
	}
	if a[0] == "none" {
		t.Verdict, t.Updated.Verdict = "", utc()
		return s.sayKept(s.keepTold(name, t), "%s has no verdict", key)
	}
	all := r.choices()
	i := slices.IndexFunc(all, func(c choice) bool { return c.Key == a[0] })
	if i < 0 {
		var keys []string
		for _, c := range all {
			keys = append(keys, c.Key)
		}
		return fmt.Errorf("%q: want %s, or none", a[0], strings.Join(keys, ", "))
	}
	t.Verdict, t.Updated.Verdict = all[i].Key, utc()
	if len(a) > 1 {
		t.Note, t.Updated.Note = strings.Join(a[1:], " "), utc()
	}
	return s.sayKept(s.keepTold(name, t), "%s: %s", key, all[i].Name)
}

// cmdSay writes words on the whole of a cut, a rip or a recording, or with none takes
// back those there are
func cmdSay(s *Session, a []string) error {
	name := s.heardName(a[0])
	t, err := s.toldOf(name)
	if err != nil {
		return err
	}
	t.Note, t.Updated.Note = strings.Join(a[1:], " "), utc()
	return s.sayKept(s.keepTold(name, t), "%s: %s", recordingWord(name), cmp.Or(t.Note, "no words"))
}

// markDoes is what mark does to a mark by its id: how few words it takes, and the doing,
// which gives the mark back, nil for one gone
var markDoes = map[string]struct {
	takes int
	do    func(s *Session, name string, m *mark, a []string) (*mark, error)
}{
	"del": {0, func(*Session, string, *mark, []string) (*mark, error) { return nil, nil }},
	"kind": {1, func(s *Session, name string, m *mark, a []string) (*mark, error) {
		return m, s.setFault(name, m, a[0])
	}},
	"about": {1, func(_ *Session, _ string, m *mark, a []string) (*mark, error) {
		if m.About = a[0]; a[0] == "none" {
			m.About = ""
		}
		return m, nil
	}},
	"says": {0, func(_ *Session, _ string, m *mark, a []string) (*mark, error) {
		m.Text = strings.Join(a, " ")
		return m, nil
	}},
}

func (s *Session) setFault(name string, m *mark, key string) error {
	if key == "none" {
		m.Fault = ""
		return nil
	}
	var keys []string
	for _, f := range s.faultsOf(name) {
		if f.key == key {
			m.Fault = key
			return nil
		}
		if !f.old {
			keys = append(keys, f.key)
		}
	}
	return fmt.Errorf("%q: no kind of fault here: want %s, or none", key, strings.Join(keys, ", "))
}

// cmdMark marks a stretch, or the notes named, of a cut, a rip or a recording; changes a
// mark or takes it away by its id; or lists them
func cmdMark(s *Session, a []string) error {
	name := s.heardName(a[0])
	t, err := s.toldOf(name)
	if err != nil {
		return err
	}
	if len(a) == 1 {
		for i := range t.Marks {
			fmt.Fprintf(s.out, "%-4s %s\n", t.Marks[i].ID, s.markWords(name, &t.Marks[i]))
		}
		fmt.Fprintf(s.out, "%s: %s%s\n", recordingWord(name), plural(len(t.Marks), "mark"), said(t.Note))
		return nil
	}
	if i := slices.IndexFunc(t.Marks, func(m mark) bool { return m.ID == a[1] }); i >= 0 {
		m, words := t.Marks[i], a[2:]
		if len(words) == 0 {
			return fmt.Errorf("usage: %s", commands["mark"].usage)
		}
		c, ok := markDoes[words[0]]
		if !ok || len(words)-1 < c.takes {
			return fmt.Errorf("usage: %s", commands["mark"].usage)
		}
		now, err := c.do(s, name, &m, words[1:])
		if err != nil {
			return err
		}
		t.Updated.Marks = utc()
		if now == nil {
			t.Marks = slices.Delete(t.Marks, i, i+1)
			return s.sayKept(s.keepTold(name, t), "%s is taken away: %s", m.ID, s.markWords(name, &m))
		}
		t.Marks[i] = m
		return s.sayKept(s.keepTold(name, t), "%s: %s", m.ID, s.markWords(name, &m))
	}
	m, err := s.readMark(name, a[1:])
	if err != nil {
		return err
	}
	for _, o := range t.Marks {
		m.N = max(m.N, o.N)
	}
	m.N++
	m.ID, m.Made = "m"+strconv.Itoa(m.N), utc()
	t.Marks, t.Updated.Marks = append(t.Marks, *m), m.Made
	return s.sayKept(s.keepTold(name, t), "%s: %s", m.ID, s.markWords(name, m))
}

// finely is a second as a mark keeps it, to a tenth of a millisecond
func finely(t float64) float64 { return math.Round(t*1e4) / 1e4 }

// readMark reads a new mark's words: its two seconds, or the notes it is of
func (s *Session) readMark(name string, a []string) (*mark, error) {
	rp := s.heardAs(name)
	if rp == nil {
		return nil, fmt.Errorf("%s is not open", recordingWord(name))
	}
	m, spanned := &mark{By: "drag"}, false
	if len(a) > 1 {
		from, err := strconv.ParseFloat(a[0], 64)
		to, err2 := strconv.ParseFloat(a[1], 64)
		if err == nil && err2 == nil {
			if !(from >= 0 && to >= from) || from > rp.seconds() {
				return nil, fmt.Errorf("mark %s to %s: want seconds of its %s, in order", a[0], a[1], clock(rp.seconds()))
			}
			m.T0, m.T1, spanned, a = finely(from), finely(min(to, rp.seconds())), true, a[2:]
		}
	}
	by := ""
	for len(a) > 0 {
		if a[0] == "says" {
			m.Text = strings.Join(a[1:], " ")
			break
		}
		if len(a) < 2 {
			return nil, fmt.Errorf("usage: %s", commands["mark"].usage)
		}
		switch w := a[1]; a[0] {
		case "kind":
			if err := s.setFault(name, m, w); err != nil {
				return nil, err
			}
		case "by":
			if by = w; !slices.Contains(markedBy, w) {
				return nil, fmt.Errorf("by %q: want %s", w, strings.Join(markedBy, ", "))
			}
		case "about":
			m.About = w
		case "note":
			if len(a) < 3 {
				return nil, fmt.Errorf("usage: %s", commands["mark"].usage)
			}
			n, err := rp.noteAt(w, a[2])
			if err != nil {
				return nil, err
			}
			m.Notes = append(m.Notes, n)
			a = a[1:]
		default:
			return nil, fmt.Errorf("usage: %s", commands["mark"].usage)
		}
		a = a[2:]
	}
	switch {
	case !spanned && len(m.Notes) == 0:
		return nil, errors.New("a mark is of a stretch, from a second to a second, or of a note")
	case !spanned: // the notes' own
		m.T0, m.T1, m.By = math.Inf(1), 0, "note"
		for _, n := range m.Notes {
			m.T0, m.T1 = min(m.T0, n.Start), finely(max(m.T1, n.Start+n.Length))
		}
	}
	m.By = cmp.Or(by, m.By)
	return m, nil
}

// noteAt is the note or the hit of a line at a second, a note's named with its pitch
// before it: E4@0.9, or 1.1
func (rp *ripped) noteAt(line, at string) (markNote, error) {
	pitch, sec, named := strings.Cut(at, "@")
	if !named {
		pitch, sec = "", at
	}
	t, err := strconv.ParseFloat(sec, 64)
	if err != nil {
		return markNote{}, fmt.Errorf("note %s %q: want a second, or a pitch, @ and its second", line, at)
	}
	const near = 2e-3 // what a second written to the millisecond is off by
	if hits, drum := rp.drum(line); drum {
		for _, h := range hits {
			if math.Abs(h.Start-t) < near {
				start := finely(h.Start)
				return markNote{Part: line, Start: start, Title: cmp.Or(rp.words(line, -1, h.Start), fmt.Sprintf("%s, %.2f s", line, start))}, nil
			}
		}
		return markNote{}, fmt.Errorf("no %s at %s", line, stamp(t))
	}
	var at0 *audio.RipNote
	for i := range rp.rip.Notes {
		n := &rp.rip.Notes[i]
		if d := math.Abs(n.Start - t); lineOf(rp.rip, *n) == line && d < near && (!named || noteName(n.MIDI) == pitch) && (at0 == nil || d < math.Abs(at0.Start-t)) {
			at0 = n
		}
	}
	if at0 == nil {
		return markNote{}, fmt.Errorf("no note %s of the %s at %s", pitch, line, stamp(t))
	}
	n := markNote{Part: line, Key: &at0.MIDI, Pitch: noteName(at0.MIDI), Start: finely(at0.Start), Length: finely(at0.End - at0.Start)}
	n.Title = cmp.Or(rp.words(line, at0.MIDI, at0.Start), fmt.Sprintf("%s, %.2f to %.2f s", n.Pitch, at0.Start, at0.End))
	return n, nil
}

// words are those a file has for a note or a hit of its own
func (rp *ripped) words(line string, key int, start float64) string {
	if rp.given == nil {
		return ""
	}
	return rp.given.words[wordsKey(line, key, start)]
}

func wordsKey(line string, key int, start float64) string {
	return fmt.Sprintf("%s %d %.4f", line, key, start)
}
