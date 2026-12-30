package stapes

// Judging by ear in Rip: a set of cuts taken one after another, each heard as its sounds
// are named and answered by one key, and the marks and words a listener leaves on a cut,
// a rip or a recording. Each key is a line, and what is said is kept as it is said.

import (
	"cmp"
	"fmt"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"unicode"

	"github.com/lixenwraith/color"
	"github.com/lixenwraith/terminal"
	"github.com/lixenwraith/terminal/tui"
)

// moods are what an answer to a cut may mean: the key that gives it, the sign beside a
// cut that has it, and its color. A second answer of a mood takes the first free of
// moodKeys.
var moods = map[string]struct {
	r    rune
	sign rune
	fg   func(*palette) color.RGB
}{
	"ok":     {'y', '+', func(p *palette) color.RGB { return p.Selected }},
	"no":     {'x', '×', func(p *palette) color.RGB { return p.Error }},
	"unsure": {'c', '?', func(p *palette) color.RGB { return p.Warning }},
	"same":   {'s', '=', func(p *palette) color.RGB { return p.HintFg }},
	"other":  {'f', '*', func(p *palette) color.RGB { return p.Fg }},
}

const moodKeys = "789"

// mostTakes is how many of a cut's sounds have a digit of their own
const mostTakes = 6

// choiceKeys are the keys of a set's answers, in their order, 0 for one past them all
func choiceKeys(all []choice) []rune {
	out := make([]rune, len(all))
	free := []rune(moodKeys)
	for i, c := range all {
		if r := moods[c.Mood].r; r != 0 && !slices.Contains(out[:i], r) {
			out[i] = r
		} else if len(free) > 0 {
			out[i], free = free[0], free[1:]
		}
	}
	return out
}

// cutShown is which cut of the set Rip shows or its row is on, -1 for none
func (a *tuiApp) cutShown() int { return a.s.review.cut(a.rv.name) }

// showCut brings Rip up on the cut in hand, and hears it once the line that took it there
// has ended: as the sound of that name was heard before it, else as its first
func (a *tuiApp) showCut() {
	r := a.s.review
	if r == nil {
		a.rv, a.ripOpen = ripView{}, false
		return
	}
	name, src := r.name(r.at), a.rv.src
	rp := a.s.heardAs(name)
	if rp == nil {
		return
	}
	if a.rv.name != name {
		a.rv = ripView{name: name}
	}
	if src != hearsNotes && !rp.mixes(src) && rp.takeAt(src) < 0 {
		src = rp.base()
	}
	a.rv.src = src
	a.view, a.ripOpen, a.ripNew, a.files.open = viewRip, true, false, false
	a.next = "hear " + a.hearName() + " " + quotePath(src) + " from 0"
}

// goCut takes the cut by places from the one in hand
func (a *tuiApp) goCut(by int) {
	r := a.s.review
	if i := r.at + by; i < 0 || i >= len(r.set.Clips) {
		fmt.Fprintf(a.log, "%s is the %s cut\n", r.set.Clips[r.at].Key, map[bool]string{true: "first", false: "last"}[i < 0])
		return
	}
	a.exec("review " + map[bool]string{true: "next", false: "back"}[by > 0])
}

// cutKey takes the keys of a cut that no rip has: its sounds, its answers, the cut before
// and after, and what is said of the set; false for any other
func (a *tuiApp) cutKey(rp *ripped, ev terminal.Event, r rune) bool {
	rv, set := &a.rv, a.s.review
	switch at := int(r - '1'); {
	case at >= 0 && at < min(len(rp.takes), mostTakes):
		a.hearTake(rp, at)
	case r == 'e' && filepath.Dir(rv.against) == rv.name:
		a.hearTake(rp, rp.takeAt(filepath.Base(rv.against)))
	case r == 'e' && rv.against == "":
		a.hearTake(rp, (rp.takeAt(a.ripSource(rv.name, rv.src))+1)%len(rp.takes))
	case r == 'H' || r == 'L':
		a.goCut(map[rune]int{'H': -1, 'L': 1}[r])
	case r == 'A':
		a.askNext()
	case r == 'D':
		a.exec("review done")
	case isDelete(ev) && !a.onMark():
		a.exec("review close")
	case r != 0 && slices.Contains(choiceKeys(set.choices()), r):
		a.judge(set.choices()[slices.Index(choiceKeys(set.choices()), r)])
	default:
		return false
	}
	return true
}

// hearTake hears a cut's sound, and shows its notes. Those it was drawn against now
// shown, it is drawn against those shown before.
func (a *tuiApp) hearTake(rp *ripped, at int) {
	rv, was := &a.rv, rp.takes[rp.picture].name
	a.ripHear(rp, rp.takes[at].name)
	if rv.against == filepath.Join(rv.name, rp.takes[at].name) {
		rv.against = filepath.Join(rv.name, was)
	}
}

// judge gives the cut in hand an answer, or takes it back where it has it, and goes on to
// the next with none, words asked for first where the answer wants them
func (a *tuiApp) judge(c choice) {
	r := a.s.review
	was := r.verdict(r.at)
	if was != nil && was.Key == c.Key {
		a.exec("verdict none")
		return
	}
	if a.exec("verdict "+quotePath(c.Key)) != nil {
		return
	}
	next := func() {
		if was != nil { // judged again, it is still being heard
			return
		}
		for k := range r.set.Clips {
			if i := (r.at + 1 + k) % len(r.set.Clips); r.verdict(i) == nil {
				a.exec("review go " + quotePath(r.set.Clips[i].Key))
				return
			}
		}
		fmt.Fprintf(a.log, "every cut has its verdict · %sD says the set is done\n", a.askWord())
	}
	if !c.Tell {
		next()
		return
	}
	a.askWords(c.Name+", words on "+r.set.Clips[r.at].Key+": ", next)
}

// askWords asks on the line for the words on the whole of what is shown, those there are
// to change
func (a *tuiApp) askWords(label string, then func()) {
	was := ""
	if t := a.s.toldAt(a.rv.name); t != nil {
		was = t.Note
	}
	a.openPrompt(label, was, func(v string) {
		if v != was {
			a.exec(strings.TrimSpace("say " + a.hearName() + " " + quoteWords(v)))
		}
		if then != nil {
			then()
		}
	})
	a.promptBare = true
}

// quoteWords is words as one of a line's
func quoteWords(v string) string {
	if v == "" {
		return ""
	}
	return `"` + strings.ReplaceAll(v, `"`, `""`) + `"`
}

// askWord says that A asks what the set asks, while something is not answered
func (a *tuiApp) askWord() string {
	if q := a.unanswered(); q != nil {
		return "A answers: " + q.Text + " · "
	}
	return ""
}

// unanswered is the set's first question with no answer, nil for none
func (a *tuiApp) unanswered() *reviewAsk {
	r := a.s.review
	for i, q := range r.set.Asks {
		if !slices.ContainsFunc(r.said.Page.Answers, func(o reviewAnswer) bool { return o.Key == q.Key }) {
			return &r.set.Asks[i]
		}
	}
	return nil
}

// askNext asks the set's first question with no answer, and once each has one goes round
// them again, and to words on the whole set between
func (a *tuiApp) askNext() {
	r := a.s.review
	q := a.unanswered()
	if q == nil {
		if a.askAt = a.askAt % (len(r.set.Asks) + 1); a.askAt > 0 {
			q = &r.set.Asks[a.askAt-1]
		}
		a.askAt++
	}
	if q == nil {
		a.openPrompt("words on the whole set: ", r.said.Page.Note, func(v string) {
			a.exec(strings.TrimSpace("review note " + quoteWords(v)))
		})
		a.promptBare = true
		return
	}
	of := ""
	if len(q.Of) > 0 {
		of = " (" + listOf(q.Of, 4) + ")"
	}
	was := reviewAnswer{}
	if i := slices.IndexFunc(r.said.Page.Answers, func(o reviewAnswer) bool { return o.Key == q.Key }); i >= 0 {
		was = r.said.Page.Answers[i]
		of += said(strings.TrimSpace(was.Said + " " + was.Words))
	}
	says := []string{"Yes", "No", "Cannot tell"}
	a.openPick(q.Text+of, []keyHelp{{"y", "yes"}, {"n", "no"}, {"c", "cannot tell"}}, func(i int) {
		if i < 0 {
			return
		}
		a.openPrompt(says[i]+", words: ", was.Words, func(v string) {
			a.exec(strings.TrimSpace("review answer " + quotePath(q.Key) + " " + quotePath(says[i]) + " " + quoteWords(v)))
		})
		a.promptBare = true
	})
}

// --- marks ---

const rowMarks = "marks"

// behindEar is the seconds of sound a mark on nothing chosen holds, those just heard as the
// key came down or, stopped, those from the cursor on, and roundMark those heard on either
// side of a mark looped
const (
	behindEar = 0.3
	roundMark = 0.3
)

// marksRow is the row of what the listener marked, nil for no mark: a lane of them, and
// one more for each that another lies over, so that every mark can be gone to
func (a *tuiApp) marksRow(rp *ripped) *ripRow {
	t := a.s.toldAt(a.rv.name)
	if t == nil || len(t.Marks) == 0 {
		return nil
	}
	x := axisOf(rp.rip)
	marks := make([]ripMark, len(t.Marks))
	var kinds []string
	for i := range t.Marks {
		m := &t.Marks[i]
		name := "mark"
		if m.Fault != "" {
			name = a.s.faultNamed(a.rv.name, m.Fault).short
		}
		kinds = append(kinds, name)
		from, to := x.step(m.T0), x.step(m.T1)
		marks[i] = ripMark{from: cellOf(from, 1), to: max(cellOf(to, 1), cellOf(from, 1)+1), t0: from, t1: max(to, from+0.01), start: m.T0, dur: m.T1 - m.T0,
			note: name, unlike: a.s.markWords(a.rv.name, m), id: m.ID}
	}
	slices.SortStableFunc(marks, func(a, b ripMark) int { return cmp.Compare(a.start, b.start) })
	lanes := []ripLane{{name: rowMarks, said: true}}
	for _, m := range marks {
		at := slices.IndexFunc(lanes, func(l ripLane) bool { return len(l.marks) == 0 || l.marks[len(l.marks)-1].t1 <= m.t0 })
		if at < 0 {
			at, lanes = len(lanes), append(lanes, ripLane{name: "over them", said: true})
		}
		lanes[at].marks = append(lanes[at].marks, m)
	}
	return &ripRow{name: rowMarks, whole: plural(len(t.Marks), "mark") + " · " + listOf(kinds, 6), lanes: lanes}
}

// marksAt says the marks a lane holds in the cursor's cell
func (l *ripLane) marksAt(at, cs float64) string {
	var says []string
	for i := range l.marks {
		if from, to := l.marks[i].ends(cs); from <= at+1e-6 && at < to || cellOf(from, cs) == cellOf(at, cs) {
			says = append(says, l.marks[i].unlike)
		}
	}
	return strings.Join(says, " | ")
}

// markHere is the mark under the cursor while the keys are in their lane, nil for none
func (a *tuiApp) markHere(rp *ripped) *ripMark {
	rv := &a.rv
	if !a.onMark() {
		return nil
	}
	return noteIn(&rv.curLanes()[min(rv.lane, len(rv.curLanes())-1)], rv.at, rv.cellSteps(rp.rip.Meter))
}

// onMark is whether the keys are in the marks' lanes, where del takes one away
func (a *tuiApp) onMark() bool {
	return len(a.rv.rows) > 0 && a.rv.open && a.rv.rows[a.rv.rowAt()].name == rowMarks
}

// delMark takes away the mark under the cursor
func (a *tuiApp) delMark(rp *ripped) {
	if m := a.markHere(rp); m != nil {
		a.exec("mark " + a.hearName() + " " + m.id + " del")
		return
	}
	fmt.Fprintln(a.log, "del takes away the mark under the cursor: none is here, ( and ) go to one")
}

// saidKey takes the keys that say something of what is shown, a rip, a recording or a
// cut: ! marks, W words on the whole; false for any other
func (a *tuiApp) saidKey(rp *ripped, r rune) bool {
	switch r {
	case '!':
		a.markKey(rp)
	case 'W':
		a.askWords("words on "+recordingWord(a.rv.name)+": ", nil)
	default:
		return false
	}
	return true
}

// markKey is !: a mark on the notes and hits chosen, the stretch chosen or both, with
// neither on the note under the cursor while nothing sounds, and else on what was just
// heard or stands at the cursor; then its kind is asked for by a key, and its words
func (a *tuiApp) markKey(rp *ripped) {
	rv := &a.rv
	line, about := "mark "+a.hearName(), ""
	notes := rv.notes
	if len(notes) == 0 && !rv.chosen() && !a.playing(rp) && rv.noteLanes() && rv.lane < len(rv.curLanes()) {
		l := &rv.curLanes()[rv.lane]
		if m := noteIn(l, rv.at, rv.cellSteps(rp.rip.Meter)); m != nil {
			notes = []chosenNote{chosenOf(l, m)}
		}
	}
	switch {
	case rv.chosen():
		line += fmt.Sprintf(" %s %s by %s", secs(rv.stretch[0]), secs(rv.stretch[1]), cmp.Or(rv.stretchBy, "drag"))
		about = rv.about
	case len(notes) == 0:
		from, to := a.moment(rp), a.moment(rp)+behindEar
		if a.playing(rp) {
			from, to = max(from-behindEar*a.s.heard.speed, 0), from
		}
		line += fmt.Sprintf(" %s %s by key", secs(from), secs(to))
	}
	for _, n := range notes {
		at := strconv.FormatFloat(n.start, 'f', 4, 64)
		if n.key >= 0 {
			at = noteName(n.key) + "@" + at
		}
		line += " note " + quotePath(n.part) + " " + at
	}
	if a.exec(line) != nil {
		return
	}
	rv.unchoose()
	if t := a.s.toldAt(rv.name); t != nil && len(t.Marks) > 0 {
		if a.lay(rp); about != "" && len(notes) == 0 {
			about = "@" + about + " "
		} else {
			about = ""
		}
		a.askFault(rp, t.Marks[len(t.Marks)-1].ID, about)
	}
}

// askFault asks by a key for a mark's kind of fault, enter for none, and then for its
// words, which may name the line it is about first, after an @
func (a *tuiApp) askFault(rp *ripped, id, words string) {
	name := a.rv.name
	t := a.s.toldAt(name)
	i := slices.IndexFunc(t.Marks, func(m mark) bool { return m.ID == id })
	if i < 0 {
		return
	}
	m := t.Marks[i]
	kinds := slices.DeleteFunc(a.s.faultsOf(name), func(f fault) bool { return f.old })
	keys := faultKeys(kinds)
	picks := make([]keyHelp, len(kinds))
	for k, f := range kinds {
		picks[k] = keyHelp{string(keys[k]), f.short}
	}
	a.openPick("what is it at "+a.s.markWords(name, &m)+"?", picks, func(k int) {
		label := "words: "
		if k >= 0 {
			if a.exec("mark "+a.hearName()+" "+id+" kind "+quotePath(kinds[k].key)) != nil {
				return
			}
			label = kinds[k].whole + ", words: "
		}
		if m.Text != "" {
			words += m.Text
		}
		a.openPrompt(label, words, func(v string) {
			set := "mark " + a.hearName() + " " + id
			if of, rest, _ := strings.Cut(v, " "); strings.HasPrefix(of, "@") {
				line := of[1:]
				for _, n := range channelsOf(rp) {
					if line != "" && strings.HasPrefix(n, line) {
						line = n
						break
					}
				}
				a.execQ(set + " about " + quotePath(cmp.Or(line, "none")))
				v = strings.TrimSpace(rest)
			}
			if v != m.Text {
				a.exec(strings.TrimSpace(set + " says " + quoteWords(v)))
			}
		})
		a.promptBare, a.promptHint = true, "words on it, or none · @"+append(channelsOf(rp), "line")[0]+" before them says which line it is about"
	})
}

// faultKeys are the letters that name kinds of fault, each the first of its key, then of
// its name, that none before it has
func faultKeys(kinds []fault) []rune {
	out := make([]rune, len(kinds))
	for i, f := range kinds {
		for _, r := range f.key + f.short + "abcdefghijklmnopqrstuvwxyz0123456789" {
			if r = unicode.ToLower(r); (unicode.IsLetter(r) || unicode.IsDigit(r)) && !slices.Contains(out[:i], r) {
				out[i] = r
				break
			}
		}
	}
	return out
}

// --- a pick of a few by a key ---

// openPick asks for one of a few, each by its key: do has its place, -1 for enter, which
// takes none; esc leaves it
func (a *tuiApp) openPick(asks string, picks []keyHelp, do func(int)) {
	a.mode, a.asks, a.picks, a.pickDo = modePick, strings.ReplaceAll(asks, "\n", " · "), picks, do
}

func (a *tuiApp) pickKey(ev terminal.Event) {
	at, do := -1, a.pickDo
	switch {
	case ev.Key == terminal.KeyRune:
		if at = slices.IndexFunc(a.picks, func(k keyHelp) bool { return k.keys == string(ev.Rune) }); at < 0 {
			return
		}
	case ev.Key == terminal.KeyEscape:
		do = nil
	case ev.Key != terminal.KeyEnter:
		return
	}
	a.mode, a.picks, a.pickDo = modeNormal, nil, nil
	if do != nil {
		do(at)
	}
}

// --- what is drawn ---

// cutTitle is the line over a cut
func (a *tuiApp) cutTitle(i, room int) string {
	r := a.s.review
	c := &r.set.Clips[i]
	parts := []string{fmt.Sprintf("%s, %d of %d", c.Key, i+1, len(r.set.Clips))}
	for _, w := range []string{c.Title, c.Facts.String(), c.Group, c.GroupWords.String()} {
		if w != "" {
			parts = append(parts, w)
		}
	}
	return fitParts(strings.Join(parts, " · "), room)
}

// cutSign is what stands beside a cut's name on the row, how it was judged, and its color
func (a *tuiApp) cutSign(i int) (string, color.RGB) {
	c := a.s.review.verdict(i)
	if c == nil {
		return "", a.theme.Fg
	}
	m, ok := moods[c.Mood]
	if !ok {
		m = moods["other"]
	}
	return " " + string(m.sign), m.fg(&a.theme)
}

// choicesSay is a set's answers with their keys
func (a *tuiApp) choicesSay() string {
	all := a.s.review.choices()
	var parts []string
	for i, r := range choiceKeys(all) {
		if r != 0 {
			parts = append(parts, string(r)+" "+all[i].Name)
		}
	}
	return strings.Join(parts, " · ")
}

// cutLine is the line over the keys while they are in a cut: what is chosen, what the
// mark under the cursor says, or what the set asks and how it is answered
func (a *tuiApp) cutLine(rp *ripped, i int) (string, color.RGB) {
	th, r := &a.theme, a.s.review
	if line := a.chosenLine(rp); line != "" {
		return line, th.Fg
	}
	if v := r.verdict(i); v != nil {
		_, fg := a.cutSign(i)
		word := v.Name
		if t := a.s.toldAt(a.rv.name); t.Note != "" {
			word += ": " + t.Note
		}
		rest := "L goes on"
		if i == len(r.set.Clips)-1 {
			rest = a.askWord() + "D says the set is done"
		}
		return word + " · " + rest, fg
	}
	return cmp.Or(r.set.Question, "how is it?") + " · " + a.choicesSay(), th.Fg
}

// chosenLine says what is chosen, or marked under the cursor in the marks' lane, and what
// the keys do to it; "" for nothing
func (a *tuiApp) chosenLine(rp *ripped) string {
	rv := &a.rv
	switch m := a.markHere(rp); {
	case len(rv.notes) > 0:
		return rv.chosenWords() + " · ! marks it · esc lets go"
	case rv.chosen():
		return stamp(rv.stretch[0]) + " to " + stamp(rv.stretch[1]) + " · ! marks it · u loops it · esc lets go"
	case m != nil:
		return m.unlike + " · enter changes it, del takes it away, u loops it"
	case a.onMark():
		return "( and ) go from mark to mark"
	}
	return ""
}

// cutBar is a cut's keys as the frame shows them
func (a *tuiApp) cutBar(rp *ripped) []keyHelp {
	space := keyHelp{"space", "play"}
	if a.s.sounding() {
		space.what = "stop"
	}
	keys := []keyHelp{space}
	for i, t := range rp.takes[:min(len(rp.takes), mostTakes)] {
		keys = append(keys, keyHelp{strconv.Itoa(i + 1), t.name})
	}
	all := a.s.review.choices()
	for i, r := range choiceKeys(all) {
		if r != 0 {
			keys = append(keys, keyHelp{string(r), all[i].Name})
		}
	}
	keys = append(keys, keyHelp{"!", "mark"}, keyHelp{"H L", "cuts"}, keyHelp{"W", "words"})
	if len(a.s.review.set.Asks) > 0 {
		keys = append(keys, keyHelp{"A", "the set's questions"})
	}
	if len(a.besideOf(rp)) > 0 {
		keys = append(keys, keyHelp{"d", "differences"})
	}
	keys = append(append(keys, hearBar...), keyHelp{"←→", "time"}, keyHelp{"- = w", "zoom"}, keyHelp{"n b", "its notes, both"})
	if a.channelHere() != "" {
		keys = append(keys, laneBar...)
	}
	return append(keys, keyHelp{"D", "done"}, keyHelp{"del", "close"})
}

// renderCut is what Rip shows of a cut the row is on and that is not in hand: what it is
// and what was said of it
func (a *tuiApp) renderCut(frame tui.Region, i int) {
	th, r := &a.theme, a.s.review
	frame.Text(1, 0, a.cutTitle(i, frame.W-2), th.Fg, th.Bg, terminal.AttrNone)
	c := frame.Sub(1, 1, frame.W-2, frame.H-1)
	y := 0
	if v := r.verdict(i); v != nil {
		_, fg := a.cutSign(i)
		y = sayWrapped(c, y, v.Name, fg, th.Bg)
	}
	t := r.said.Clips[r.set.Clips[i].Key]
	if t == nil {
		return
	}
	if t.Note != "" {
		y = sayWrapped(c, y, t.Note, th.Fg, th.Bg)
	}
	for k := range t.Marks {
		c.Text(0, y, fitParts(a.s.markWords(a.rv.name, &t.Marks[k]), c.W), th.Fg, th.Bg, terminal.AttrNone)
		y++
	}
}

// reviewHelp is the open set's own words, as the keys are shown over it
func (a *tuiApp) reviewHelp() helpSection {
	r := a.s.review
	sec := helpSection{r.title(), nil}
	for i, l := range append(slices.Clone(r.set.Info), r.set.Question) {
		if l != "" {
			sec.lines = append(sec.lines, keyHelp{map[bool]string{true: "about it"}[i == 0], l})
		}
	}
	c := &r.set.Clips[r.at]
	for _, s := range c.Sounds {
		sec.lines = append(sec.lines, keyHelp{s.Name, s.What})
	}
	for _, l := range slices.Concat(c.LegendTail, c.Made) {
		sec.lines = append(sec.lines, keyHelp{"", l})
	}
	return sec
}
