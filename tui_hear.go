package stapes

// Hearing in Rip: a rip, or a recording opened with none, played on its own clock.
// One line is the place in it: it moves as the sound does, a key moves it and the
// sound goes with it, and what stops goes on from it. Each key is a hear line.

import (
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/lixenwraith/terminal"
)

// speeds are what < and > step through
var speeds = []float64{0.125, 0.25, 0.5, 1}

// secs is a second as a hear line names it
func secs(t float64) string { return strconv.FormatFloat(t, 'f', 3, 64) }

// shown is what Rip shows under its row: a rip of this session, or a recording opened
func (a *tuiApp) shown() *ripped { return a.s.heardAs(a.rv.name) }

// onDeck is whether the deck holds the rip shown, so that its clock is the cursor's
func (a *tuiApp) onDeck(rp *ripped) bool {
	return rp != nil && a.s.heard.of != nil && sameRecording(a.s.heard.of, rp)
}

// playing is whether the rip shown sounds now
func (a *tuiApp) playing(rp *ripped) bool {
	return a.onDeck(rp) && a.s.eng.Deck().State().Playing
}

// moment is the second the cursor is at: the deck's, where it holds what is shown
func (a *tuiApp) moment(rp *ripped) float64 {
	if a.onDeck(rp) {
		return a.s.heardAt()
	}
	return max(axisOf(rp.rip).at(a.rv.at), 0)
}

// followSound puts the cursor where the sound is, and turns the page where it leaves
// the cells shown
func (a *tuiApp) followSound(rp *ripped) {
	if !a.onDeck(rp) {
		return
	}
	rv := &a.rv
	cs := rv.cellSteps(rp.rip.Meter)
	rv.at = min(max(axisOf(rp.rip).step(a.s.heardAt())+1e-4, float64(rv.lo)), float64(rv.hi)-min(cs, 1))
	if c := cellOf(rv.at, cs); a.playing(rp) && rv.pageW > 0 && c >= rv.left+rv.pageW {
		rv.left = c - rv.pageW/8
	}
}

// seek takes the sound to the cursor, playing or not, once a key has moved it
func (a *tuiApp) seek(rp *ripped) {
	if a.onDeck(rp) {
		a.execQ("hear at " + secs(max(axisOf(rp.rip).at(a.rv.at), 0)))
	}
}

// hearName is the rip shown as a line names it
func (a *tuiApp) hearName() string { return quotePath(a.rv.name) }

// hearKey takes the keys that hear what Rip shows; false for any other
func (a *tuiApp) hearKey(rp *ripped, r rune) bool {
	h := &a.s.heard
	step := func(v, d, lo, hi float64) float64 { return min(max(v+d, lo), hi) }
	switch r {
	case ' ':
		a.ripSpace(rp)
	case 'r', 'n', 's', 'b':
		a.ripHear(rp, map[rune]string{'r': hearsRecording, 'n': hearsNotes, 's': hearsSong, 'b': hearsBoth}[r])
	case 'a':
		a.hearFrom(rp, a.ripSource(a.rv.name, a.rv.src), a.rv.began)
	case '<', '>':
		at := slices.IndexFunc(speeds, func(v float64) bool { return v >= h.speed })
		if r == '<' {
			at = max(at-1, 0)
		} else if at = max(at, 0); speeds[at] == h.speed {
			at = min(at+1, len(speeds)-1)
		}
		a.execQ("hear speed " + strconv.FormatFloat(speeds[at], 'g', -1, 64))
	case ',', '.':
		db := math.Round(20*math.Log10(max(h.level, 1e-3))/3) * 3
		if db += 3; r == ',' {
			db -= 6
		}
		a.execQ("hear level " + strconv.FormatFloat(min(math.Pow(10, db/20), mostLevel), 'f', 4, 64))
	case '{', '}':
		d := 0.25
		if r == '{' {
			d = -d
		}
		a.execQ("hear balance " + strconv.FormatFloat(step(h.balance, d, -1, 1), 'g', -1, 64))
	case 'i', 'o':
		a.markEnd(rp, r == 'o')
	case 'u':
		a.loopKey(rp)
	case 'z', 'Z':
		a.bandKey(rp, r)
	case 'm', 'S', 'J', 'K', 'T':
		a.channelKey(rp, r)
	default:
		return false
	}
	return true
}

// channelHere is the line or the drum the keys are on, in the lines' or the bars' lanes;
// "" elsewhere
func (a *tuiApp) channelHere() string {
	rv := &a.rv
	if lanes := rv.curLanes(); rv.lane < len(lanes) {
		if notesRow(rv.rows[rv.rowAt()].name) {
			return lanes[rv.lane].name
		}
	}
	return ""
}

// channelKey sets how the line or the drum the keys are on is heard: m its mute, S its
// solo, J and K its level, T the sound its notes play on, asked for on the line
func (a *tuiApp) channelKey(rp *ripped, r rune) {
	line := a.channelHere()
	if line == "" {
		fmt.Fprintf(a.log, "%c is a key of a line or a drum: enter on the lines or the bars opens their lanes\n", r)
		return
	}
	set := func(words string) error { return a.execQ("channel " + a.hearName() + " " + line + " " + words) }
	onOff := map[bool]string{true: "on", false: "off"}
	switch c := rp.mix[line]; r {
	case 'm':
		set("mute " + onOff[!c.Mute])
	case 'S':
		set("solo " + onOff[!c.Solo])
	case 'J', 'K':
		d := 3.0
		if r == 'J' {
			d = -d
		}
		set("level " + strconv.FormatFloat(min(max(c.Level+d, -60), 24), 'g', -1, 64))
	default:
		a.askSound(line, c.Plays, a.s.channelSounds(a.rv.name, rp, line), set)
	}
}

// askSound asks on the line which sound a line's notes play on: a name, or what one
// alone of those there are holds, or own for its player's
func (a *tuiApp) askSound(line, now string, sounds []string, set func(words string) error) {
	hint := fmt.Sprintf("a name, or enough of one · own · %s", strings.Join(sounds, " "))
	var ask func(text string)
	ask = func(text string) {
		a.openPrompt(line+" plays on: ", text, func(v string) {
			var with []string
			for _, n := range append([]string{"own"}, sounds...) {
				if n == v {
					with = []string{n}
					break
				}
				if strings.Contains(strings.ToLower(n), strings.ToLower(v)) {
					with = append(with, n)
				}
			}
			switch len(with) {
			case 0:
				fmt.Fprintf(a.log, "error: no sound here is named with %q\n", v)
			case 1:
				set("plays " + with[0])
				return
			default:
				fmt.Fprintf(a.log, "%d hold %q: %s\n", len(with), v, strings.Join(with, " "))
			}
			ask(v)
			a.promptHint = ""
		})
		a.promptHint = hint
	}
	ask(now)
}

// markEnd puts one end of the chosen stretch at the cursor, dropping the other where
// they would cross
func (a *tuiApp) markEnd(rp *ripped, end bool) {
	st, at := &a.rv.stretch, a.moment(rp)
	a.rv.stretchBy, a.rv.about = "drag", ""
	if a.playing(rp) {
		a.rv.stretchBy = "key"
	}
	if end {
		if st[1] = at; st[0] >= at {
			st[0] = 0
		}
		fmt.Fprintf(a.log, "the stretch ends at %s · u loops it\n", stamp(at))
		return
	}
	if st[0] = at; st[1] <= at {
		st[1] = rp.seconds()
	}
	fmt.Fprintf(a.log, "the stretch begins at %s · o ends it, u loops it\n", stamp(at))
}

// chosen is whether a stretch is chosen
func (rv *ripView) chosen() bool { return rv.stretch[1] > rv.stretch[0] }

// unchoose lets go of the stretch and the notes chosen; false where none is
func (rv *ripView) unchoose() bool {
	was := rv.chosen() || len(rv.notes) > 0
	rv.stretch, rv.notes = [2]float64{}, nil
	return was
}

// loopKey is u: what loops plays on, and what does not goes round the stretch chosen,
// or with none round what is in view, sounding if it did not
func (a *tuiApp) loopKey(rp *ripped) {
	h, st := &a.s.heard, a.rv.stretch
	if a.onDeck(rp) && h.loop[1] > h.loop[0] {
		a.execQ("hear loop off")
		return
	}
	if m := a.markHere(rp); !a.rv.chosen() && m != nil { // what a mark is of is short: with what is around it
		st = [2]float64{max(m.start-roundMark, 0), min(m.start+m.dur+roundMark, rp.seconds())}
	} else if !a.rv.chosen() {
		x, cs := axisOf(rp.rip), a.rv.cellSteps(rp.rip.Meter)
		st[0] = min(max(x.at(float64(a.rv.left)*cs), 0), rp.seconds())
		st[1] = min(x.at(float64(a.rv.left+max(a.rv.pageW, 1))*cs), rp.seconds())
	}
	line := "hear loop " + secs(st[0]) + " " + secs(st[1])
	if !a.playing(rp) {
		at := a.moment(rp)
		if at < st[0] || at >= st[1] {
			at = st[0]
		}
		if a.hearFrom(rp, a.ripSource(a.rv.name, a.rv.src), at); a.busy != "" || !a.playing(rp) {
			return // made first, or refused in words: u again loops it
		}
	}
	a.execQ(line)
}

// hearFrom plays a sound of what is shown from a second
func (a *tuiApp) hearFrom(rp *ripped, what string, from float64) {
	if from >= rp.seconds() {
		from = 0
	}
	if a.exec(fmt.Sprintf("hear %s %s from %s", a.hearName(), quotePath(what), secs(from))) == nil {
		a.rv.src, a.rv.began = what, from
	}
}

// ripHear hears what is shown as another of its sounds: at the moment the one before
// had reached where the deck holds it, else from the cursor; and makes it the one
// Space plays, where it can be heard
func (a *tuiApp) ripHear(rp *ripped, what string) {
	if what == hearsRecording {
		what = rp.base()
	}
	switch name := recordingWord(a.rv.name); {
	case rp.plain && what != hearsRecording:
		fmt.Fprintf(a.log, "%s is not ripped, and a recording alone is all there is to hear: 0 rips it\n", name)
		return
	case rp.given != nil && what == hearsSong:
		fmt.Fprintf(a.log, "no song is made of the notes a file gives, as %s's: n plays them\n", name)
		return
	case rp.x == nil && (what == hearsRecording || what == hearsBoth):
		fmt.Fprintf(a.log, "%s is a score: no recording to hear; s plays the song, n the notes\n", name)
		return
	case what == hearsSong && !a.s.songMade(a.rv.name):
		fmt.Fprintf(a.log, "%s has no song of its own yet: c compresses the rip into one, and then s plays it\n", name)
		return
	}
	if at := a.moment(rp); !a.onDeck(rp) || at >= rp.seconds() {
		if at >= rp.seconds() {
			at = a.rv.began
		}
		a.hearFrom(rp, what, at)
		return
	}
	if !a.playing(rp) {
		a.rv.began = a.moment(rp)
	}
	if a.exec("hear "+a.hearName()+" "+quotePath(what)) == nil {
		a.rv.src = what
	}
}

// ripSource is what Space plays of what is shown: what was heard last, while the
// documents hold a song where that was it, else the recording, or a score's song, or its
// notes until it has one
func (a *tuiApp) ripSource(name, last string) string {
	rp := a.s.heardAs(name)
	song := last == hearsSong || last == hearsBoth && a.s.heard.beside == hearsSong
	switch {
	case len(rp.takes) > 0 && last != hearsNotes && !rp.mixes(last) && rp.takeAt(last) < 0: // no sound of this cut's
		return rp.base()
	case rp.given != nil && last == hearsBoth && len(rp.takes) == 0:
		return last
	case last != "" && (!song || a.s.songMade(name)):
		return last
	case rp.x == nil && a.s.songMade(name):
		return hearsSong
	case rp.x == nil:
		return hearsNotes
	}
	return hearsRecording
}

// ripSpace is Space on what is shown: what sounds stops where it is, and with nothing
// sounding it goes on from there, or plays from the cursor
func (a *tuiApp) ripSpace(rp *ripped) {
	switch {
	case a.s.sounding():
		a.exec("hear stop")
	case rp == nil:
		fmt.Fprintf(a.log, "%s was ripped in an earlier session: %s, and then space plays it\n", a.rv.name, a.ripWayBack())
	case a.s.heard.of == rp && a.s.heard.end == 0 && a.moment(rp) < rp.seconds() && a.s.heard.what == a.ripSource(a.rv.name, a.rv.src):
		a.rv.began = a.moment(rp)
		a.exec("hear on")
	default:
		a.ripHear(rp, a.ripSource(a.rv.name, a.rv.src))
	}
}

// hearHint says at the end of the title what is heard and how, or what Space plays
func (a *tuiApp) hearHint(rp *ripped) string {
	h := &a.s.heard
	what := a.ripSource(a.rv.name, a.rv.src)
	parts := []string{"space " + what}
	if a.playing(rp) {
		parts[0] = "▶ " + what
	}
	mixes := rp.mixes(what)
	if n := rp.made[hearsNotes]; (what == hearsNotes || mixes && h.beside == hearsNotes) && n.tracks != nil && a.s.ownVoices(rp) {
		parts = append(parts, "own voices")
	}
	if mixes && h.beside != "" {
		p, q := a.s.bothLevels()
		parts[0] = strings.TrimSuffix(parts[0], what) + fmt.Sprintf("%s %.0f + %s %.0f", rp.base(), 100*p, h.beside, 100*q)
	}
	if h.speed != 1 {
		parts = append(parts, speedWords(h.speed))
	}
	if h.level != 1 {
		parts = append(parts, levelWords(h.level))
	}
	if h.band[1] > 0 {
		parts = append(parts, hertz(h.band[0])+" to "+hertz(h.band[1]))
	}
	if a.onDeck(rp) && h.loop[1] > h.loop[0] {
		parts = append(parts, fmt.Sprintf("loop %s to %s", stamp(h.loop[0]), stamp(h.loop[1])))
	}
	return strings.Join(parts, " · ")
}

// showSound brings Rip up on a recording opened, the keys in it
func (a *tuiApp) showSound(name string) {
	a.showRip(name)
	a.view, a.ripOpen, a.rv.src = viewRip, true, hearsRecording
}

// plainKey takes the keys of a recording with no rip, or of the notes a file gives of
// one, that the hearing keys do not
func (a *tuiApp) plainKey(rp *ripped, ev terminal.Event, r rune) {
	rv, at := &a.rv, a.rv.at
	switch {
	case ev.Key == terminal.KeyEscape && rv.unchoose():
	case ev.Key == terminal.KeyEscape && rv.open && (rp.given != nil || len(rv.rows) > 1):
		rv.open = false
	case ev.Key == terminal.KeyEscape:
		a.ripOpen = false
	case (rp.given != nil || len(rv.rows) > 1) && ev.Key == terminal.KeyEnter:
		a.ripEnter(rp)
	case isDelete(ev) && a.onMark():
		a.delMark(rp)
	case a.noteKey(rp, r):
	case r == '0':
		a.promptRip(rp.file, "", "")
	case isDelete(ev):
		a.closeShown()
	case rv.move(ev, r, rp.rip.Meter):
		if rv.clamp(rp.rip.Meter); rv.at != at {
			a.seek(rp)
		}
	case rp.given != nil && r != 0 && strings.ContainsRune("123456cpfFxy", r):
		fmt.Fprintf(a.log, "%s is notes a file gives of %s: 0 rips the recording, and then the keys of a rip work on that\n", recordingWord(rv.name), filepath.Base(rp.file))
	case r != 0 && strings.ContainsRune("123456cpfFxyt", r), ev.Key == terminal.KeyEnter:
		fmt.Fprintf(a.log, "%s is not ripped: 0 asks for its rip on the line, and then the keys of one work\n", recordingWord(rv.name))
	}
}

// noteKey takes the keys of the notes in the lanes: ( and ) step through them, v chooses
// one; false for any other
func (a *tuiApp) noteKey(rp *ripped, r rune) bool {
	switch r {
	case '(', ')':
		a.stepNote(rp, r == '(')
	case 'v':
		if !a.chooseNote(rp, a.rv.lane, a.rv.at, true) {
			fmt.Fprintln(a.log, "v chooses the note or the hit under the cursor, in the lanes of the lines or the bars: none is here")
		}
	default:
		return false
	}
	return true
}

// closeShown lets go of the recording opened that Rip shows
func (a *tuiApp) closeShown() {
	name := a.rv.name
	if a.exec("close "+quotePath(name)) == nil {
		a.ripOpen, a.rv = false, ripView{}
	}
}

// plainTitle is the line over a recording with no rip
func plainTitle(rp *ripped) string {
	return filepath.Base(rp.file) + " · " + soundLine(rp) + " · not ripped"
}

// cmdClose lets go of a recording opened to be heard
func cmdClose(s *Session, a []string) error {
	at, err := filepath.Abs(s.path(a[0]))
	if err != nil {
		return err
	}
	if s.opened[at] == nil {
		return fmt.Errorf("%s: not open (hear <sound> opens one)", a[0])
	}
	s.closeSound(at)
	fmt.Fprintf(s.out, "%s is closed\n", recordingWord(at))
	return nil
}
