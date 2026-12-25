package stapes

// The keyboard of the pattern in hand: the tonal voices on a tracker keyboard,
// drawn as a piano with the key's scale marked. Notes go through
// Execute("note ...") like everything else, echoed quietly. A take records what
// was played over the pattern's length, quantized to the sixteenth, and goes
// into it through take.

import (
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/terminal"
	"github.com/lixenwraith/terminal/tui"
)

// keyCaps are the keycaps drawn on the keyboard, by semitone above its first C:
// the bottom row an octave, the top row the next and a third
var keyCaps = [...]rune{'z', 's', 'x', 'd', 'c', 'v', 'g', 'b', 'h', 'n', 'j', 'm',
	'q', '2', 'w', '3', 'e', 'r', '5', 't', '6', 'y', '7', 'u', 'i', '9', 'o', '0', 'p'}

// keySemis plays each keycap: the drawn ones, and the bottom row running on into
// the second octave as trackers lay it out
var keySemis = func() map[rune]int {
	m := make(map[rune]int, len(keyCaps)+5)
	for i, c := range keyCaps {
		m[c] = i
	}
	for i, c := range ",l.;/" {
		m[c] = 12 + i
	}
	return m
}()

var (
	keyLengths  = []int{1, 2, 4, 8, 16} // note lengths in steps, [ and ] walk them
	patternBars = []int{1, 2, 4}        // the lengths \ walks a pattern through
)

// keysSlot is the slot the engine sounds an auditioned note through, the melody's, and
// the one the sequencer writes melody_gen in
const keysSlot = 1

func blackKey(semi int) bool {
	switch semi % 12 {
	case 1, 3, 6, 8, 10:
		return true
	}
	return false
}

// keysState is the keyboard: what a key plays and the take being recorded
type keysState struct {
	oct   int // octave of the keyboard's first C
	vel   float64
	dur   int // steps a note sounds, and a take records
	instr audio.InstrumentType
	lit   map[int]int // MIDI note -> ticks it stays lit
	rec   bool
	take  []takeNote
	lent  *lentSlot // for the take, nil for a pattern the mix plays anyway
}

// lentSlot is a slot a pattern out of the mix plays in while a take is recorded
// into it: what it held, under which mutes, and whether the mix was playing
type lentSlot struct {
	slot   int
	held   string
	ours   bool // a pattern of the documents
	tracks trackMutes
	ran    bool
}

// takeNote is one note of a take, at its step in the take
type takeNote struct {
	pos, midi, dur int
	vel            float64
	instr          audio.InstrumentType
}

func newKeysState() keysState {
	return keysState{oct: 3, vel: 0.8, dur: 2, instr: audio.InstrPiano, lit: map[int]int{}}
}

// decay dims the lit keys by a tick, reporting whether any was lit before it: the last
// one going out is drawn too
func (k *keysState) decay() bool {
	lit := len(k.lit) > 0
	for n, t := range k.lit {
		if t <= 1 {
			delete(k.lit, n)
		} else {
			k.lit[n] = t - 1
		}
	}
	return lit
}

// keysKey plays the keyboard; the editor took its own keys first
func (a *tuiApp) keysKey(ev terminal.Event) {
	k := &a.keys
	switch ev.Key {
	case terminal.KeyUp:
		k.instr = nextVoice(k.instr, -1)
	case terminal.KeyDown:
		k.instr = nextVoice(k.instr, 1)
	case terminal.KeyLeft:
		k.oct = max(k.oct-1, 0)
	case terminal.KeyRight:
		k.oct = min(k.oct+1, 7)
	case terminal.KeyRune:
		a.keysRune(ev.Rune)
	}
}

// keysRune plays a note, or sets what the next one takes with the keys the beat
// view edits a note's with: - = velocity, [ ] length, { } octave
func (a *tuiApp) keysRune(r rune) {
	k := &a.keys
	switch r {
	case '{':
		k.oct = max(k.oct-1, 0)
	case '}':
		k.oct = min(k.oct+1, 7) // the keyboard's top E stays under MIDI 127
	case '-':
		k.vel = max(k.vel-0.05, 0.05)
	case '=', '+':
		k.vel = min(k.vel+0.05, 1.0)
	case '[':
		k.dur = keyLengths[max(slices.Index(keyLengths, k.dur)-1, 0)]
	case ']':
		k.dur = keyLengths[min(slices.Index(keyLengths, k.dur)+1, len(keyLengths)-1)]
	case '\\':
		a.cycleBars()
	default:
		semi, ok := keySemis[r]
		if !ok {
			return
		}
		if !a.s.eng.IsMusicPlaying() && !a.s.eng.IsMusicMuted() {
			a.startMusic() // the voices sound through the sequencer
		}
		if a.s.eng.IsSlotMuted(keysSlot) {
			fmt.Fprintf(a.log, "slot %d is muted, and the keys with it: :mute slot %d off\n", keysSlot, keysSlot)
		}
		midi := audio.MIDINote(audio.NoteC, k.oct) + semi
		a.execQ(fmt.Sprintf("note %d %.2f %d %s", midi, k.vel, k.dur, voiceArg(k.instr)))
		// lit for as long as it sounds, at the tick's resolution
		k.lit[midi] = max(k.dur*60000/(a.s.bpm*audio.StepsPerBeat)/int(tickEvery.Milliseconds())+1, 2)
		if k.rec {
			a.captureNote(midi)
		}
	}
}

// dropTakeNote is Delete, or Backspace, at the keyboard: the take's last note
// goes, and the line over the keys says which, or why there was none to drop
func (a *tuiApp) dropTakeNote() {
	k := &a.keys
	switch n := len(k.take); {
	case n > 0:
		last := k.take[n-1]
		k.take = k.take[:n-1]
		fmt.Fprintf(a.log, "dropped %s from the take, %s left\n", noteName(last.midi), plural(n-1, "note"))
	case k.rec:
		fmt.Fprintln(a.log, "the take holds no note yet: del drops its last note")
	default:
		fmt.Fprintln(a.log, "no take is recorded: enter starts one · in the grid, esc away, del deletes a note or a track")
	}
}

// voiceArg is a voice's name as a command's word, a document's own as the drums'
func voiceArg(i audio.InstrumentType) string { return quotePath(audio.InstrumentName(i)) }

// nextVoice steps through the tonal voices, the drums skipped
func nextVoice(i audio.InstrumentType, d int) audio.InstrumentType {
	fam := audio.TonalInstruments()
	n := len(fam)
	return fam[(max(slices.Index(fam, i), 0)+d+n)%n]
}

// cycleBars walks the pattern through 1, 2 and 4 bars of its meter, as many as a
// pattern holds, refusing a length that would cut a note off; s in the grid sets
// any length
func (a *tuiApp) cycleBars() {
	d := a.edPat()
	if a.keys.rec {
		fmt.Fprintf(a.log, "the take runs over %s's %s: enter writes it, and then \\ changes the length\n", d.Name, lengthWord(d.Steps, d.Signature()))
		return
	}
	bar := d.Signature().Steps()
	at := slices.Index(patternBars, d.Steps/bar)
	next := bar
	for i := 1; i < len(patternBars); i++ {
		if n := patternBars[(at+i)%len(patternBars)] * bar; n <= audio.MaxPatternLen {
			next = n
			break
		}
	}
	for _, tr := range d.Track {
		for _, e := range tr.Event {
			if e.Pos >= next {
				fmt.Fprintf(a.log, "%s has notes past step %d — s in the grid sets any length\n", d.Name, next)
				return
			}
		}
	}
	a.exec(fmt.Sprintf("set %s.steps %d", d.Name, next))
}

// toggleRecord starts a take over the pattern's length, playing the pattern so
// the take lands where it is heard, or writes the take recorded. A pattern apply
// refuses does not play, and no take starts over it.
func (a *tuiApp) toggleRecord(d *audio.PatternDef) {
	k := &a.keys
	switch {
	case k.rec:
		a.finishRecording()
		return
	case a.fullOf(d, 1):
		return
	case a.s.eng.IsMusicMuted():
		fmt.Fprintln(a.log, "the music is muted, and a take needs it: :mute none")
		return
	}
	if !a.editPlay() {
		return
	}
	if a.s.startErr != nil { // no bar runs to record over
		a.giveBack()
		a.sayNoDevice()
		return
	}
	k.rec, k.take = true, k.take[:0]
	fmt.Fprintf(a.log, "recording into %s over its %s — notes land on the sixteenth; enter writes them in\n", d.Name, lengthWord(d.Steps, d.Signature()))
}

// captureNote places a played note at the pattern's step the transport is on, or
// stopped at where the note itself has just started it
func (a *tuiApp) captureNote(midi int) {
	_, step, running := a.s.eng.Transport()
	d := a.edPat()
	switch {
	case a.s.eng.IsMusicMuted():
		fmt.Fprintln(a.log, "the music is muted, and the transport stands: :mute none, and then the take goes on")
		return
	case d == nil || !running && time.Since(a.s.startAsked) >= startTakes:
		fmt.Fprintln(a.log, "the transport is stopped — nothing to record against")
		return
	}
	k := &a.keys
	if deg, oct, acc := audio.PitchStep(a.s.root, a.s.scale, midi); audio.StepPitchBounds(deg, oct, acc) != nil {
		fmt.Fprintf(a.log, "%s is not in the take: a step holds octaves %d to %d of %s\n", noteName(midi), audio.MinStepOctave, audio.MaxStepOctave, a.s.keyName())
		return
	}
	n := takeNote{pos: step % d.Steps, midi: midi, vel: k.vel, dur: k.dur, instr: k.instr}
	if v := takeVoices(append(slices.Clone(k.take), n)); a.fullOf(d, len(v)) { // a track a voice
		return
	}
	k.take = append(k.take, n)
}

// takeVoices are the voices a take plays, in the order they first do
func takeVoices(take []takeNote) []audio.InstrumentType {
	var voices []audio.InstrumentType
	for _, n := range take {
		if !slices.Contains(voices, n.instr) {
			voices = append(voices, n.instr)
		}
	}
	return voices
}

// finishRecording writes the take into the pattern, a track per voice played,
// through take, and applies it so the loop plays it from its next pass. A line that
// cut the pattern short meanwhile leaves the notes past its end out, and says so.
func (a *tuiApp) finishRecording() {
	k := &a.keys
	k.rec = false
	defer a.giveBack()
	d := a.edPat()
	if d != nil {
		n := len(k.take)
		if k.take = slices.DeleteFunc(k.take, func(t takeNote) bool { return t.pos >= d.Steps }); len(k.take) < n {
			fmt.Fprintf(a.log, "%s past %s's end left out\n", plural(n-len(k.take), "note"), d.Name)
		}
	}
	switch {
	case d == nil:
		a.giveBack()
		fmt.Fprintln(a.log, "the pattern is gone, or holds no steps — take dropped")
	case len(k.take) == 0:
		fmt.Fprintln(a.log, "take empty — nothing written")
	default:
		for _, v := range takeVoices(k.take) {
			line := fmt.Sprintf("take %s %s", d.Name, voiceArg(v))
			for _, n := range k.take {
				if n.instr == v {
					line += fmt.Sprintf(" %d:%d:%d:%s", n.pos, n.midi, n.dur, fmtF(n.vel))
				}
			}
			if a.exec(line) != nil {
				return
			}
		}
		a.ed.trk, a.ed.step = max(len(d.Track)-1, 0), k.take[len(k.take)-1].pos // the take in sight
		if a.ed.roll {
			a.rollIn(d)
		}
		a.exec("apply " + d.Name)
	}
	k.take = k.take[:0]
}

// giveBack gives the slot lent to the pattern in hand for a take back to what it
// held, the mix stopped where the take started it: no key of a pattern puts it in the
// mix or another out. One a line has moved since is left as the line put it.
func (a *tuiApp) giveBack() {
	l := a.keys.lent
	a.keys.lent = nil
	if l == nil || a.ed == nil || a.slotOf(a.ed.name) != l.slot && (a.s.slots[l.slot] != audio.PatternSilence || a.s.pats.has(a.ed.name)) {
		return
	}
	a.s.closeEdit(true) // the take's, which undo names by what it wrote
	at := ""
	switch playing := a.musicOn(); {
	case !l.ran && playing:
		a.exec("music stop")
	case playing: // one that was stopped meanwhile has no bar line to come
		at = " 250 q"
	}
	if l.held == a.ed.name || l.ours && !a.s.pats.has(l.held) || a.exec(fmt.Sprintf("slot %d %s%s", l.slot, l.held, at)) != nil {
		a.exec(fmt.Sprintf("slot %d -%s", l.slot, at)) // what it held is gone since
	}
	for n := range audio.MaxPatternTracks { // the mutes its pattern went under, which the slot forgot
		for verb, bits := range map[string]uint32{"mute": l.tracks.muted, "solo": l.tracks.soloed} {
			if bits&(1<<n) != 0 {
				a.exec(fmt.Sprintf("%s track %d %d on", verb, l.slot, n))
			}
		}
	}
	if a.s.pats.has(a.ed.name) { // else what became of the take is the last word
		fmt.Fprintf(a.log, "%s is out of the mix again, slot %d as it was · space hears it alone\n", a.ed.name, l.slot)
	}
}

// cmpInts orders by pairs of ints in turn, (x0, y0) first
func cmpInts(pairs ...int) int {
	for i := 0; i+1 < len(pairs); i += 2 {
		if c := pairs[i] - pairs[i+1]; c != 0 {
			return c
		}
	}
	return 0
}

// keysBar is the keyboard's keys as the frame shows them; del drops a take's
// last note, so it shows while a take is recorded
func (a *tuiApp) keysBar() []keyHelp {
	keys := []keyHelp{{"z…p", "notes"}, {"enter", "record"}, {"space", "hear"}, {"←→", "octave"}, {"↑↓", "voice"}, {"- =", "velocity"},
		{"[ ]", "length"}}
	if a.keys.rec { // the pattern waits for its take: neither its length nor undo is offered
		keys[1].what = "write it"
		return append(keys, keyHelp{"del", "drop last note"})
	}
	if d := a.edPat(); d != nil && len(d.Track) >= audio.MaxPatternTracks || a.sig.musicMuted || a.s.startErr != nil { // no take can be, as the line says
		keys = slices.Delete(keys, 1, 2)
	}
	return append(keys, keyHelp{"\\", "bars"}, keyHelp{"^Z", "undo"})
}

// whiteKeys counts the keyboard's white keys
var whiteKeys = func() int {
	n := 0
	for s := range keyCaps {
		if !blackKey(s) {
			n++
		}
	}
	return n
}()

// keysLayout sizes the keyboard to w by h cells: white keys three to seven cells
// wide, each two rows taller than it is wide where h has them, and four at least
func keysLayout(w, h int) (kw, kh int) {
	kw = min(max(w/whiteKeys, 3), 7)
	return kw, max(min(kw+2, h), 4)
}

// takeLayout lays a take of bars of bar steps out across w: the widest steps
// that keep it on one row, else a step a cell and as many bars a row as fit
func takeLayout(w, bars, bar int) (cw, perRow, rows int) {
	row := func(cw, n int) int { return columns(takeLabel) + n*(1+bar*cw) }
	for cw = 3; cw >= 1; cw-- {
		if row(cw, bars) <= w {
			return cw, bars, 1
		}
	}
	perRow = 1
	for perRow < bars && row(1, perRow*2) <= w {
		perRow *= 2
	}
	return 1, perRow, (bars + perRow - 1) / perRow
}

// takeUnit is the steps a take's row breaks at: a bar's, or where the row has not the
// room, as many of its beats as part it evenly
func takeUnit(w int, m audio.Meter) int {
	unit := m.Steps()
	_, beat := m.Felt()
	for k := 2; columns(takeLabel)+1+unit > w && unit > beat; k++ {
		unit = (m.Steps()/beat + k - 1) / k * beat
	}
	return unit
}

const takeLabel = "take "

// keysSetH is the rows of settings over the keyboard: the voice and velocity, and
// the key, the range and the length
const keysSetH = 2

// keysViewH is the least height the keyboard is whole in at width w, and the height it
// wants: its settings and a gap, the keys with their names, a gap and the take
func (a *tuiApp) keysViewH(w int, d *audio.PatternDef) (least, most int) {
	_, short := keysLayout(w, 0)
	_, kh := keysLayout(w, w)
	unit := takeUnit(w, d.Signature())
	_, _, rows := takeLayout(w, barsOf(d.Steps, unit), unit)
	return keysSetH + short + 1 + rows, keysSetH + 1 + kh + 1 + 1 + rows
}

// renderKeys draws the keyboard: the voice and velocity, the key, the range and
// the take being recorded, the keyboard, and the take over the pattern's length. A
// short screen has shorter keys, and then no gaps, so that no row covers another.
func (a *tuiApp) renderKeys(c tui.Region, d *audio.PatternDef) {
	k := &a.keys
	th := &a.theme
	meter := velMeter(k.vel, 10)
	mx := c.W - columns(meter)
	instrFamilyRow(c.Sub(0, 0, mx-1, 1), instrFamily(k.instr), k.instr, th)
	c.Text(mx, 0, meter, th.HintFg, th.Bg, terminal.AttrNone)
	lo := audio.MIDINote(audio.NoteC, k.oct)
	info := fmt.Sprintf("%s · %s–%s · note %s", a.s.keyName(), noteName(lo), noteName(lo+len(keyCaps)-1), stepsWord(k.dur))
	c.Text(0, 1, fitParts(info, c.W), th.Fg, th.Bg, terminal.AttrNone)
	if k.rec {
		take := fmt.Sprintf("● recording · %s", plural(len(k.take), "note"))
		if tx := c.W - columns(take); tx > columns(info)+1 {
			c.Text(tx, 1, take, th.Error, th.Bg, terminal.AttrBold)
		}
	}

	m := d.Signature()
	unit := takeUnit(c.W, m)
	tcw, perRow, rows := takeLayout(c.W, barsOf(d.Steps, unit), unit)
	tw := columns(takeLabel) + perRow*(1+unit*tcw)
	kw, kh := keysLayout(c.W, c.H-keysSetH-1-rows)
	spare := c.H - keysSetH - kh - 1 - rows
	y := keysSetH + min(max(spare, 0), 1)
	x0 := max((c.W-whiteKeys*kw)/2, 0)
	a.drawKeyboard(c.Sub(x0, y, whiteKeys*kw, kh+1), lo, kw, kh)
	y += kh + 1 + min(max(spare-1, 0), 1)
	a.drawTake(c.Sub(max((c.W-tw)/2, 0), y, tw, rows), d.Steps, unit, m, tcw, perRow)
}

// barsOf is the bars of bar steps that steps run over, the last one partly
func barsOf(steps, bar int) int { return (steps + bar - 1) / bar }

// drawKeyboard draws the keys from MIDI note lo, white keys kw wide and kh tall
// with the black keys over their upper rows, then the Cs' names under them
func (a *tuiApp) drawKeyboard(r tui.Region, lo, kw, kh int) {
	th := &a.theme
	bh := kh - 2         // black keys' height
	bw := (kw*2 + 1) / 3 // black keys' width, two thirds of a white key's
	mark := func(semi int) (rune, bool) {
		midi := lo + semi
		_, _, in := a.s.degreeOf(midi)
		root := (midi-a.s.root)%12 == 0
		switch {
		case root:
			return '●', true
		case in:
			return '•', false
		}
		return ' ', false
	}
	// White keys first, each a crack and its face, its cap at the foot
	w := 0
	for semi := range keyCaps {
		if blackKey(semi) {
			continue
		}
		bg := th.Ivory
		if a.keys.lit[lo+semi] > 0 {
			bg = th.Selected
		}
		x := w * kw
		for y := range kh {
			r.Cell(x, y, '│', th.KeyLine, bg, terminal.AttrNone)
			for dx := 1; dx < kw; dx++ {
				r.Cell(x+dx, y, ' ', th.Ebony, bg, terminal.AttrNone)
			}
		}
		cx := x + kw/2
		m, root := mark(semi)
		mfg := th.KeyLine
		if root {
			mfg = th.Root
		}
		r.Cell(cx, kh-2, m, mfg, bg, terminal.AttrNone)
		r.Cell(cx, kh-1, keyCaps[semi], th.Ebony, bg, terminal.AttrBold)
		if semi%12 == 0 {
			r.Text(x, kh, noteName(lo+semi), th.HintFg, th.Bg, terminal.AttrNone)
		}
		w++
	}
	// Black keys over the crack between their neighbors
	w = 0
	for semi := range keyCaps {
		if !blackKey(semi) {
			w++
			continue
		}
		bg := th.Ebony
		if a.keys.lit[lo+semi] > 0 {
			bg = th.Selected
		}
		x := w*kw - bw/2
		for y := range bh {
			for dx := range bw {
				r.Cell(x+dx, y, ' ', th.Fg, bg, terminal.AttrNone)
			}
		}
		cx := x + (bw-1)/2
		m, root := mark(semi)
		mfg := th.Unselected
		if root {
			mfg = th.Warning
		}
		r.Cell(cx, bh-2, m, mfg, bg, terminal.AttrNone)
		r.Cell(cx, bh-1, keyCaps[semi], th.Fg, bg, terminal.AttrBold)
	}
}

// drawTake shows the take over the pattern's steps in meter m, a bar of them or as much
// of one as a row holds at a time, cw cells a step and perRow of those a row, a note as
// its name cut to the step (* for a chord, x for a drum) and, while recording, the step
// the transport is at lit
func (a *tuiApp) drawTake(r tui.Region, steps, bar int, m audio.Meter, cw, perRow int) {
	_, beat := m.Felt()
	k := &a.keys
	th := &a.theme
	at := map[int][]takeNote{}
	for _, n := range k.take {
		at[n.pos] = append(at[n.pos], n)
	}
	_, step, running := a.s.eng.Transport()
	play := -1
	if running && k.rec {
		play = step % steps
	}
	r.Text(0, 0, takeLabel, th.HintFg, th.Bg, terminal.AttrNone)
	for b := range barsOf(steps, bar) {
		y := b / perRow
		x := columns(takeLabel) + b%perRow*(1+bar*cw)
		r.Cell(x, y, '│', th.Border, th.Bg, terminal.AttrNone)
		x++
		for s := range min(bar, steps-b*bar) {
			pos := b*bar + s
			text, fg := "·", th.Unselected
			if s%beat == 0 {
				fg = th.HintFg
			}
			if ns := at[pos]; len(ns) > 0 {
				last := ns[len(ns)-1]
				text, fg = noteLabel(last.midi, cw), th.Fg
				switch {
				case len(ns) > 1:
					text = "*"
				case last.instr.IsDrum():
					text = "x"
				}
			}
			bg := th.Bg
			if pos == play {
				bg = th.CursorBg
			}
			for i, c := range tui.PadRight(text, cw) {
				r.Cell(x+s*cw+i, y, c, fg, bg, terminal.AttrNone)
			}
		}
	}
}

// velMeter draws a velocity as a bar of n cells and its value
func velMeter(v float64, n int) string {
	full := int(v*float64(n) + 0.5)
	return "vel " + strings.Repeat("▮", full) + strings.Repeat("▯", n-full) + fmt.Sprintf(" %.2f", v)
}

func stepsWord(n int) string {
	if n == 1 {
		return "1 step"
	}
	return fmt.Sprintf("%d steps", n)
}

// instrFamily is the drums or the tonal voices, whichever i belongs to
func instrFamily(i audio.InstrumentType) []audio.InstrumentType {
	if !i.IsDrum() {
		return audio.TonalInstruments()
	}
	f := make([]audio.InstrumentType, 0, audio.InstrBass)
	for j := audio.InstrKick; j < audio.InstrBass; j++ {
		f = append(f, j)
	}
	return f
}

// instrFamilyRow writes a family across the region's first row, cur marked and lit,
// from as late a voice as keeps cur whole on it
func instrFamilyRow(r tui.Region, fam []audio.InstrumentType, cur audio.InstrumentType, th *palette) {
	name := func(i audio.InstrumentType) string { return fitName(audio.InstrumentName(i), max(r.W-4, 1)) }
	wide := func(i audio.InstrumentType) int { return columns(name(i)) + 3 }
	first, used := 0, 0
	for _, i := range fam {
		if used += wide(i); i == cur {
			break
		}
	}
	for ; fam[first] != cur && used+2 > r.W; first++ {
		used -= wide(fam[first])
	}
	x := 0
	if first > 0 {
		r.Text(0, 0, "…", th.HintFg, th.Bg, terminal.AttrNone)
		x = 1
	}
	for _, i := range fam[first:] {
		if x+wide(i) > r.W+1 {
			r.Text(min(x, r.W-1), 0, "…", th.HintFg, th.Bg, terminal.AttrNone)
			return
		}
		word, fg, bg, attr := " "+name(i)+" ", th.HintFg, th.Bg, terminal.AttrNone
		if i == cur {
			word, fg, bg, attr = "›"+word[1:], th.Bg, th.Selected, terminal.AttrBold
		}
		r.Text(x, 0, word, fg, bg, attr)
		x += wide(i)
	}
}
