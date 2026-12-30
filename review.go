package stapes

import (
	"bytes"
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/lixenwraith/audio"
)

// reviewFile is the file of a folder that names a set of cuts, whose sounds lie beside
// it, and saidFile the one what the listener says is written to. A notes.json there is
// another program's, and never written.
const (
	reviewFile = "review.json"
	saidFile   = "stapes-notes.json"
)

// reviewSet is a set of cuts as its file has it: what is read of it, the rest let be
type reviewSet struct {
	Name     string       `json:"name"`
	Title    string       `json:"title"`
	Question string       `json:"question"`
	Info     lines        `json:"info"`
	Faults   [][]string   `json:"faults"` // each its key, its short name, its whole name and its group
	Choices  []choice     `json:"choices"`
	Asks     []reviewAsk  `json:"asks"`
	Clips    []reviewClip `json:"clips"`
}

// choice is an answer to a cut: its mood says what it means, a row of moods, and tell
// that words are wanted with it
type choice struct {
	Key  string `json:"key"`
	Name string `json:"name"`
	Mood string `json:"mood"`
	Tell bool   `json:"tell"`
}

// reviewAsk is a question a set asks of some of its cuts, of the whole set with none
type reviewAsk struct {
	Key  string   `json:"key"`
	Text string   `json:"text"`
	Of   []string `json:"of"`
}

// reviewClip is a cut: its sounds, whole files of one length, its notes in its seconds,
// and by a sound's place among them the notes that are that sound's own
type reviewClip struct {
	Key        string        `json:"key"`
	Title      string        `json:"title"`
	Facts      lines         `json:"facts"`
	Secs       float64       `json:"secs"`
	At         float64       `json:"at"`
	Group      string        `json:"group"`
	GroupWords lines         `json:"groupWords"`
	LegendTail lines         `json:"legendTail"`
	Made       lines         `json:"made"`
	Sounds     []reviewSound `json:"sounds"`
	reviewNotes
	By map[string]struct {
		Lanes map[string][]reviewNote `json:"lanes"`
		Hits  map[string][]reviewHit  `json:"hits"`
	} `json:"by"`
}

// reviewSound is a sound of a cut, a file by each speed made ahead, "1" its own
type reviewSound struct {
	Name string            `json:"name"`
	What string            `json:"what"`
	Src  map[string]string `json:"src"`
}

// lines are words written as a list of lines, or as one
type lines []string

func (l *lines) UnmarshalJSON(data []byte) error {
	var one string
	if json.Unmarshal(data, &one) == nil {
		if *l = nil; one != "" {
			*l = lines{one}
		}
		return nil
	}
	return json.Unmarshal(data, (*[]string)(l))
}

func (l lines) String() string { return strings.Join(l, " · ") }

// reviewNotes are a cut's notes a lane and its hits a drum
type reviewNotes struct {
	Lanes []struct {
		Name  string       `json:"name"`
		Notes []reviewNote `json:"notes"`
	} `json:"lanes"`
	Hits []struct {
		Name  string      `json:"name"`
		Marks []reviewHit `json:"marks"`
	} `json:"hits"`
}

// reviewNote is a note as a set writes it, a list: its start and end in seconds, its
// MIDI key, its strength of 100, and words
type reviewNote struct {
	start, end, strength float64
	key                  int
	words                string
}

func (n *reviewNote) UnmarshalJSON(data []byte) error {
	v, words, err := numbersOf(data, 3)
	if err == nil {
		n.start, n.end, n.key, n.strength, n.words = v[0], v[1], int(v[2]), v[3], words
	}
	return err
}

// reviewHit is a hit as a set writes it: its second, its strength of 100, and words
type reviewHit struct {
	at, strength float64
	words        string
}

func (h *reviewHit) UnmarshalJSON(data []byte) error {
	v, words, err := numbersOf(data, 1)
	if err == nil {
		h.at, h.strength, h.words = v[0], v[1], words
	}
	return err
}

// numbersOf are the numbers a list opens with, least of them at the least, a 0 for each
// it lacks after, and the words that follow them
func numbersOf(data []byte, least int) (v [4]float64, words string, err error) {
	var list []json.RawMessage
	if err := json.Unmarshal(data, &list); err != nil {
		return v, "", err
	}
	n := 0
	for ; n < min(len(list), len(v)) && json.Unmarshal(list[n], &v[n]) == nil; n++ {
	}
	if n < least {
		return v, "", errors.New("a note is [start, end, key, strength, words], a hit [second, strength, words]")
	}
	if n < len(list) {
		json.Unmarshal(list[n], &words)
	}
	return v, words, nil
}

func (g *given) laneNotes(line string, notes []reviewNote) {
	g.line(line)
	for _, n := range notes {
		g.note(line, n.start, n.end, n.key, n.strength/100)
		g.say(line, n.key, n.start, n.words)
	}
}

func (g *given) drumHits(drum string, hits []reviewHit) {
	g.drum(drum)
	for _, h := range hits {
		g.hit(drum, audio.RipHit{Start: h.at, Vel: h.strength / 100})
		g.say(drum, -1, h.at, h.words)
	}
}

// given is a cut's notes and hits as a file's are
func (c *reviewClip) given() *given {
	g := &given{}
	for _, l := range c.Lanes {
		g.laneNotes(l.Name, l.Notes)
	}
	for _, d := range c.Hits {
		g.drumHits(d.Name, d.Marks)
	}
	return g
}

// pictures are the notes of each of a cut's sounds, the cut's own where a sound has none,
// all on the same rows
func (c *reviewClip) pictures() []*given {
	rows := c.given()
	for _, by := range slices.Sorted(maps.Keys(c.By)) {
		for _, l := range slices.Sorted(maps.Keys(c.By[by].Lanes)) {
			rows.line(l)
		}
		for _, d := range slices.Sorted(maps.Keys(c.By[by].Hits)) {
			rows.drum(d)
		}
	}
	out := make([]*given, len(c.Sounds))
	for i := range out {
		by, own := c.By[strconv.Itoa(i)]
		if !own {
			out[i] = rows
			continue
		}
		g := &given{}
		for _, l := range rows.lines {
			g.laneNotes(l.name, by.Lanes[l.name])
		}
		for _, d := range rows.drums {
			g.drumHits(d.name, by.Hits[d.name])
		}
		out[i] = g
	}
	return out
}

// --- a set opened ---

// review is a set of cuts opened, which of them is in hand, and what was said of it
type review struct {
	dir  string
	set  reviewSet
	at   int
	sum  [32]byte // of the set's file
	said saidSet
}

// name is a cut's, as a recording opened is known: by a path, under its set's folder
func (r *review) name(i int) string { return filepath.Join(r.dir, r.set.Clips[i].Key) }

// cut is which cut a name is of, -1 for none
func (r *review) cut(name string) int {
	if r == nil {
		return -1
	}
	return slices.IndexFunc(r.set.Clips, func(c reviewClip) bool { return filepath.Join(r.dir, c.Key) == name })
}

// title is a set's name as it is said
func (r *review) title() string {
	return cmp.Or(r.set.Title, r.set.Name, filepath.Base(r.dir))
}

// choices are the answers a cut takes: the set's own, or the three that stand without
func (r *review) choices() []choice {
	if len(r.set.Choices) > 0 {
		return r.set.Choices
	}
	return []choice{{Key: "ok", Name: "OK", Mood: "ok"}, {Key: "no", Name: "Not right", Mood: "no", Tell: true}, {Key: "unsure", Name: "Cannot tell", Mood: "unsure"}}
}

// verdict is the answer given to a cut, nil for none
func (r *review) verdict(i int) *choice {
	if s := r.said.Clips[r.set.Clips[i].Key]; s != nil && s.Verdict != "" {
		all := r.choices()
		if k := slices.IndexFunc(all, func(c choice) bool { return c.Key == s.Verdict }); k >= 0 {
			return &all[k]
		}
		return &choice{Key: s.Verdict, Name: s.Verdict}
	}
	return nil
}

// left is where the listener left the set: the first cut with no verdict after the last
// one said something of, or that one where there is none
func (r *review) left() int {
	last, when := 0, ""
	for i, c := range r.set.Clips {
		if s := r.said.Clips[c.Key]; s != nil {
			if w := max(s.Updated.Verdict, s.Updated.Note, s.Updated.Marks); w >= when {
				last, when = i, w
			}
		}
	}
	if when == "" || r.verdict(last) == nil {
		return last
	}
	for k := range r.set.Clips {
		if i := (last + 1 + k) % len(r.set.Clips); r.verdict(i) == nil {
			return i
		}
	}
	return last
}

// take is a sound of a cut: its file, and one for each speed that was made ahead
type take struct {
	name, what string
	src        map[float64]string
}

// takesOf are a cut's sounds, their files under the set's folder
func (r *review) takesOf(c *reviewClip) ([]take, error) {
	var out []take
	for i, s := range c.Sounds {
		t := take{name: cmp.Or(s.Name, strconv.Itoa(i+1)), what: s.What, src: map[float64]string{}}
		for speed, file := range s.Src {
			v, err := strconv.ParseFloat(speed, 64)
			if err != nil || !filepath.IsLocal(file) || !isSound(file) {
				return nil, fmt.Errorf("%s: %s at %q is %q, no sound beside the set", c.Key, t.name, speed, file)
			}
			t.src[v] = filepath.Join(r.dir, file)
		}
		if t.src[1] == "" {
			return nil, fmt.Errorf(`%s: %s has no file at speed "1"`, c.Key, t.name)
		}
		if slices.ContainsFunc(out, func(o take) bool { return o.name == t.name }) {
			return nil, fmt.Errorf("%s: two sounds are named %s", c.Key, t.name)
		}
		out = append(out, t)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("%s has no sound", c.Key)
	}
	return out, nil
}

// picture is a cut's notes as one of its sounds has them, and those as a rip of their own,
// which the cut is drawn against
type picture struct {
	rip   *audio.Rip
	given *given
	alone *ripped
}

// pictureAt is a cut's notes as the sound of that place has them, a rip of the cut's
// recording to be drawn against
func (rp *ripped) pictureAt(i int) *ripped {
	p := &rp.pictures[i]
	if p.alone == nil {
		p.alone = &ripped{rip: p.rip, given: p.given, x: rp.x, rate: rp.rate, channels: rp.channels, sum: rp.sum, by: rp.by, file: rp.file}
	}
	return p.alone
}

// pictureNamed is one by the name it goes by, its cut's and its sound's after it; nil for
// none
func (s *Session) pictureNamed(name string) *ripped {
	if s.review == nil {
		return nil
	}
	rp := s.opened[s.review.name(s.review.at)]
	if rp == nil || filepath.Dir(name) != s.review.name(s.review.at) {
		return nil
	}
	if i := rp.takeAt(filepath.Base(name)); i >= 0 {
		return rp.pictureAt(i)
	}
	return nil
}

// takeAt is which of a cut's sounds a word of hear names, -1 for none
func (rp *ripped) takeAt(what string) int {
	return slices.IndexFunc(rp.takes, func(t take) bool { return t.name == what })
}

// base is the sound a rip is of: its recording, or the first a cut has
func (rp *ripped) base() string {
	if len(rp.takes) > 0 {
		return rp.takes[0].name
	}
	return hearsRecording
}

// mixes is whether a word is both, the recording with another sound beside it, and not a
// cut's own sound of that name
func (rp *ripped) mixes(what string) bool { return what == hearsBoth && rp.takeAt(what) < 0 }

// show puts the notes of a cut's sound in the place of those shown
func (rp *ripped) show(i int) {
	if i >= 0 && i < len(rp.pictures) {
		rp.rip, rp.given, rp.picture = rp.pictures[i].rip, rp.pictures[i].given, i
	}
}

func (rp *ripped) takeNames() []string {
	names := make([]string, len(rp.takes))
	for i, t := range rp.takes {
		names[i] = t.name
	}
	return names
}

// readyTakes gives the deck the files made ahead at the speed heard at, of the cut it
// holds
func (s *Session) readyTakes() {
	rp := s.heard.of
	if rp == nil || len(rp.takes) == 0 {
		return
	}
	for _, t := range rp.takes {
		if err := s.makeSound(s.heard.name, rp, t.name, ""); err != nil {
			fmt.Fprintf(s.out, "%s: %v\n", t.name, err)
		}
	}
	s.loadDeck()
}

// takeClip is a sound's file as the deck plays it
func (s *Session) takeClip(file string) (audio.Clip, error) {
	data, _, err := soundWAV(s.stopCtx(), file)
	if err != nil {
		return audio.Clip{}, err
	}
	ears, rate, err := splitWAV(data)
	if err != nil || len(ears) > 2 {
		var x []float64
		if x, rate, err = audio.ReadWAV(bytes.NewReader(data)); err != nil {
			return audio.Clip{}, fmt.Errorf("%s: %w", filepath.Base(file), err)
		}
		ears = [][]float64{x}
	}
	c := audio.Clip{Gain: 1, Left: atDeckRate(ears[0], rate)}
	if len(ears) == 2 {
		c.Right = atDeckRate(ears[1], rate)
	}
	return c, nil
}

// takeState is the speeds a cut's sound has been read at, the one heard at among them
// where a file was made of it
func (s *Session) takeState(rp *ripped, t *take) string {
	of, v := cmp.Or(rp.made[t.name].of, "1"), strconv.FormatFloat(s.heard.speed, 'g', -1, 64)
	if t.src[s.heard.speed] != "" && !slices.Contains(strings.Fields(of), v) {
		of += " " + v
	}
	return of
}

// takeSound is a cut's sound with each file made ahead of it that its state names, read
// once. One that does not read is passed over, and the deck slows the sound itself.
func (s *Session) takeSound(rp *ripped, t *take, of string) (madeSound, error) {
	m, had := rp.made[t.name]
	if !had {
		c, err := s.takeClip(t.src[1])
		if err != nil {
			return madeSound{}, err
		}
		m = madeSound{tracks: []string{""}, sound: audio.DeckSound{Tracks: []audio.DeckTrack{{Level: 1, Clips: []audio.Clip{c}}}}}
	}
	m.sound.Slowed, m.says = slices.Clone(m.sound.Slowed), nil
	for _, w := range strings.Fields(of) {
		if v, _ := strconv.ParseFloat(w, 64); v != 1 && !slices.Contains(strings.Fields(m.of), w) {
			c, err := s.takeClip(t.src[v])
			if err != nil {
				m.says = append(m.says, fmt.Sprintf("%s at %s does not read, and is slowed here: %v", t.name, speedWords(v), err))
				continue
			}
			m.sound.Slowed = append(m.sound.Slowed, audio.SlowedTake{Speed: v, Clip: c})
		}
	}
	m.of = of
	return m, nil
}

// openReview reads a set, and what was said of it before
func (s *Session) openReview(path string) (*review, error) {
	at, err := filepath.Abs(s.path(path))
	if err != nil {
		return nil, err
	}
	if isDir(at) {
		at = filepath.Join(at, reviewFile)
	}
	data, err := os.ReadFile(at)
	if err != nil {
		return nil, err
	}
	r := &review{dir: filepath.Dir(at)}
	if err := json.Unmarshal(data, &r.set); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if len(r.set.Clips) == 0 {
		return nil, fmt.Errorf("%s: no cut in it", path)
	}
	for i, c := range r.set.Clips {
		if c.Key == "" || r.cut(r.name(i)) != i {
			return nil, fmt.Errorf("%s: cut %d has no key of its own: %q", path, i+1, c.Key)
		}
	}
	if r.sum, err = sumOf(at); err != nil {
		return nil, err
	}
	if r.said, err = readSaid(r.dir); err != nil {
		return nil, err
	}
	r.at = r.left()
	if l, err := s.readListened(r.place()); err == nil && l.At != "" { // looked at since, with nothing said
		if i := slices.IndexFunc(r.set.Clips, func(c reviewClip) bool { return c.Key == l.At }); i >= 0 {
			r.at = i
		}
	}
	return r, nil
}

// place is what where the listener is in a set is kept under, its file
func (r *review) place() *ripped {
	return &ripped{file: filepath.Join(r.dir, reviewFile), sum: r.sum}
}

// openCut puts a cut of the set in hand, its sounds read side by side, and lets go of the
// one before
func (s *Session) openCut(i int) error {
	r := s.review
	c, name := &r.set.Clips[i], r.name(i)
	if s.opened[name] == nil {
		takes, err := r.takesOf(c)
		if err != nil {
			return err
		}
		var rec *recording
		sounds, failed := make([]madeSound, len(takes)), make([]error, len(takes)+1)
		rp := &ripped{takes: takes}
		var wg sync.WaitGroup
		wg.Go(func() { rec, failed[len(takes)] = s.readRecording(takes[0].src[1]) })
		of := make([]string, len(takes))
		for k := range takes {
			of[k] = s.takeState(rp, &takes[k])
			wg.Go(func() { sounds[k], failed[k] = s.takeSound(rp, &takes[k], of[k]) })
		}
		wg.Wait()
		if err := errors.Join(failed...); err != nil {
			return fmt.Errorf("%s: %w", c.Key, err)
		}
		from := rec.rip(takes[0].src[1])
		held := *from
		rp = &held
		rp.takes, rp.plain, rp.made = takes, false, map[string]madeSound{}
		for k, t := range takes {
			rp.made[t.name] = sounds[k]
			s.sayMade(sounds[k])
		}
		for k, g := range c.pictures() {
			if k > 0 && g == rp.pictures[0].given { // the cut's own, one picture
				rp.pictures = append(rp.pictures, rp.pictures[0])
				continue
			}
			p := givenRip(&ripped{rip: from.rip, plain: true}, g)
			rp.pictures = append(rp.pictures, picture{rip: p.rip, given: p.given})
		}
		rp.show(0)
		if s.opened == nil {
			s.opened = map[string]*ripped{}
		}
		s.opened[name] = rp
	}
	if was := r.name(r.at); was != name {
		s.closeSound(was)
	}
	r.at = i
	s.keepListened(r.place(), func(l *listened) { l.At = c.Key }) // with no root it goes by what was said
	fmt.Fprintf(s.out, "%s, %d of %d: %s\n", c.Key, i+1, len(r.set.Clips), r.about(i))
	return nil
}

// about says what a cut is, and what was said of it
func (r *review) about(i int) string {
	c := &r.set.Clips[i]
	parts := []string{cmp.Or(c.Title, c.Key)}
	for _, w := range []string{c.Facts.String(), c.Group, c.GroupWords.String()} {
		if w != "" {
			parts = append(parts, w)
		}
	}
	if v := r.verdict(i); v != nil {
		parts = append(parts, v.Name)
	}
	if s := r.said.Clips[c.Key]; s != nil && len(s.Marks) > 0 {
		parts = append(parts, plural(len(s.Marks), "mark"))
	}
	return strings.Join(parts, " · ")
}

// closeReview lets go of the set, what was said of it kept as it was said
func (s *Session) closeReview() {
	if r := s.review; r != nil {
		s.closeSound(r.name(r.at))
		s.review = nil
	}
}

// reviewDoes is what review does to the set in hand, by its word: how few words it
// takes, and the doing
var reviewDoes = map[string]struct {
	takes int
	do    func(s *Session, r *review, a []string) error
}{
	"next": {0, func(s *Session, r *review, _ []string) error { return s.stepCut(r, 1) }},
	"back": {0, func(s *Session, r *review, _ []string) error { return s.stepCut(r, -1) }},
	"go": {1, func(s *Session, r *review, a []string) error {
		i := slices.IndexFunc(r.set.Clips, func(c reviewClip) bool { return c.Key == a[0] })
		if i < 0 {
			return fmt.Errorf("%q: no cut of %s", a[0], r.title())
		}
		return s.openCut(i)
	}},
	"close": {0, func(s *Session, r *review, _ []string) error {
		s.closeReview()
		fmt.Fprintf(s.out, "%s is closed · what was said of it is in %s\n", r.title(), filepath.Join(r.dir, saidFile))
		return nil
	}},
	"note": {0, func(s *Session, r *review, a []string) error {
		r.said.Page.Note = strings.Join(a, " ")
		return s.sayKept(r.keep(), "%s: %s", r.title(), cmp.Or(r.said.Page.Note, "no words"))
	}},
	"answer": {2, func(s *Session, r *review, a []string) error {
		i := slices.IndexFunc(r.set.Asks, func(q reviewAsk) bool { return q.Key == a[0] })
		if i < 0 {
			return fmt.Errorf("%q: no question of %s", a[0], r.title())
		}
		said := reviewAnswer{Key: a[0], Ask: r.set.Asks[i].Text, Said: a[1], Words: strings.Join(a[2:], " ")}
		page := &r.said.Page
		if k := slices.IndexFunc(page.Answers, func(o reviewAnswer) bool { return o.Key == a[0] }); k >= 0 {
			page.Answers[k] = said
		} else {
			page.Answers = append(page.Answers, said)
		}
		return s.sayKept(r.keep(), "%s %s", said.Ask, said.Said)
	}},
	"done": {0, func(s *Session, r *review, _ []string) error {
		r.said.Page.Done = utc()
		open := 0
		for i := range r.set.Clips {
			if r.verdict(i) == nil {
				open++
			}
		}
		left := ""
		if open > 0 {
			left = fmt.Sprintf(", %d of its cuts with no verdict", open)
		}
		return s.sayKept(r.keep(), "%s is done%s", r.title(), left)
	}},
}

func (s *Session) stepCut(r *review, by int) error {
	i := r.at + by
	if i < 0 || i >= len(r.set.Clips) {
		return fmt.Errorf("%s is the %s cut of %s", r.set.Clips[r.at].Key, map[bool]string{true: "first", false: "last"}[i < 0], r.title())
	}
	return s.openCut(i)
}

// cmdReview opens a set of cuts where the listener left it, goes from cut to cut, and
// takes what is said of the set as a whole
func cmdReview(s *Session, a []string) error {
	r := s.review
	if len(a) == 0 {
		if r == nil {
			return errors.New("no set of cuts is open: review <folder> opens one")
		}
		fmt.Fprintf(s.out, "%s · %s\n", r.title(), r.dir)
		for i := range r.set.Clips {
			at := " "
			if i == r.at {
				at = "›"
			}
			fmt.Fprintf(s.out, "%s %-12s %s\n", at, r.set.Clips[i].Key, r.about(i))
		}
		for _, q := range r.said.Page.Answers {
			fmt.Fprintf(s.out, "%s %s %s\n", q.Ask, q.Said, q.Words)
		}
		return nil
	}
	if c, ok := reviewDoes[a[0]]; ok && (r != nil || !fileThere(filepath.Join(s.path(a[0]), reviewFile))) {
		switch {
		case r == nil:
			return errors.New("no set of cuts is open: review <folder> opens one")
		case len(a)-1 < c.takes:
			return fmt.Errorf("usage: %s", commands["review"].usage)
		}
		return c.do(s, r, a[1:])
	}
	next, err := s.openReview(a[0])
	if err != nil {
		return err
	}
	at := next.at
	if len(a) > 1 {
		if at = slices.IndexFunc(next.set.Clips, func(c reviewClip) bool { return c.Key == a[1] }); at < 0 {
			return fmt.Errorf("%q: no cut of %s", a[1], next.title())
		}
	}
	s.closeReview() // first, for it may be the same set, read again
	s.review, next.at = next, at
	if err := s.openCut(at); err != nil {
		return stoppedAs("review", err, "the set is open, and none of its cuts in hand")
	}
	judged := 0
	for i := range next.set.Clips {
		if next.verdict(i) != nil {
			judged++
		}
	}
	fmt.Fprintf(s.out, "%s: %d of %d cuts judged%s\n", next.title(), judged, len(next.set.Clips), said(next.set.Question))
	return nil
}
