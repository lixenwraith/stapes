package stapes

import (
	"cmp"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/color"
	"github.com/lixenwraith/terminal"
	"github.com/lixenwraith/terminal/tui"
)

// focusArea is where Synth's keys go: its list, the fields of an entry beside
// the list, or the grid or the keyboard of the pattern in hand
type focusArea int

const (
	focusMain   focusArea = iota // the list
	focusKeys                    // the keyboard of the pattern in hand
	focusGrid                    // its grid
	focusFields                  // a row's fields beside the list: Enter or f puts the keys there, Esc back
)

// view is what the body shows. Two places hold everything, a Tab apart: Synth,
// its list with the mix or the pattern in hand, and Rip.
type view int

const (
	viewList view = iota
	viewEdit
	viewRip
)

// uiMode is where typed keys go: the view, or a line being typed above the keys
type uiMode int

const (
	modeNormal uiMode = iota
	modeCommand
	modeEdit
	modePrompt // one-shot named-input line for n/c/w/+ and first saves
	modeAsk    // a question Enter answers yes and Esc no
)

const (
	tickEvery = 100 * time.Millisecond
	// minW and minH fit the drawn keyboard and the grid's bar
	minW, minH = 60, 16
)

// palette is the shell's colors by role
type palette struct {
	Bg, Fg, FocusBg, CursorBg, HeaderBg, HeaderFg color.RGB
	Selected, Unselected, Warning, Error          color.RGB
	Border, HintFg                                color.RGB
	Ivory, Ebony, KeyLine                         color.RGB
}

var defaultPalette = palette{
	Bg: color.RGB{R: 20, G: 20, B: 30}, Fg: color.RGB{R: 200, G: 200, B: 200},
	FocusBg: color.RGB{R: 30, G: 35, B: 45}, CursorBg: color.RGB{R: 50, G: 50, B: 70},
	HeaderBg: color.RGB{R: 40, G: 60, B: 90}, HeaderFg: color.RGB{R: 255, G: 255, B: 255},
	Selected: color.RGB{R: 80, G: 200, B: 80}, Unselected: color.RGB{R: 100, G: 100, B: 100},
	Warning: color.RGB{R: 255, G: 180, B: 60}, Error: color.RGB{R: 255, G: 80, B: 80},
	Border: color.RGB{R: 60, G: 80, B: 100}, HintFg: color.RGB{R: 100, G: 180, B: 200},
	Ivory: color.RGB{R: 225, G: 222, B: 210}, Ebony: color.RGB{R: 34, G: 34, B: 40},
	KeyLine: color.RGB{R: 120, G: 118, B: 110},
}

// widgets is the palette as the theme the terminal module's widgets draw from
func (p *palette) widgets() tui.Theme {
	th := tui.Theme{
		Text: tui.Style{Fg: p.Fg, Bg: p.Bg}, Muted: tui.Style{Fg: p.HintFg}, Accent: tui.Style{Fg: p.HeaderFg, Attr: terminal.AttrBold},
		Error: tui.Style{Fg: p.Error}, Warning: tui.Style{Fg: p.Warning}, Border: tui.Style{Fg: p.Border},
		Selected: tui.Style{Bg: p.CursorBg}, Idle: tui.Style{Bg: p.FocusBg}, Bar: tui.Style{Bg: p.HeaderBg},
		Input: tui.Style{Bg: p.FocusBg}, Cursor: tui.Style{Fg: p.Bg, Bg: p.Fg},
		Glyphs: tui.GlyphsUnicode,
	}
	th.Glyphs.Folded, th.Glyphs.Unfolded = '▶', '▼'
	return th
}

// overlay draws a box over root, w by h cells at most and centered, bordered in
// border with the title on its top edge, and returns the inside
func (p *palette) overlay(root tui.Region, title string, border color.RGB, w, h int) tui.Region {
	w, h = max(min(w, root.W-2), 5), max(min(h, root.H), 3)
	th := p.widgets()
	th.Border = tui.Style{Fg: border}
	return tui.Center(root, w, h).Modal(tui.ModalOpts{Title: title, Border: tui.LineDouble, Theme: th})
}

// engineSig is the engine state the screen shows; a tick redraws only when it moved
type engineSig struct {
	bar        int64
	step       int
	meter      audio.Meter
	running    bool
	slots      [audio.MusicSlots]audio.PatternID // what each slot sounds
	asked      [audio.MusicSlots]audio.PatternID // what it was asked to, from its next bar line
	muted      [audio.MusicSlots]bool
	tracks     [audio.MusicSlots]trackMutes
	backend    string
	silent     bool
	musicMuted bool
	alone      string // the pattern sounding by itself, the mix waiting
	sounding   bool   // a span or a song a key started still plays: Rip's Space stops it
}

// tuiApp is the TUI shell over the dispatch table the REPL uses. Every mutation
// and every audition goes through Execute, the keys assembling command lines, so
// nothing the TUI can do is unreachable from a script.
type tuiApp struct {
	s    *Session
	term terminal.Terminal
	log  *LogBuffer
	// msgUntil is when the line over the keys stops showing what the session said
	// last; a tick past it lays the frame out again without it
	msgUntil time.Time
	theme    palette

	w, h  int
	quit  bool
	dirty bool // something changed since the last frame
	sig   engineSig
	cells []terminal.Cell

	view  view
	focus focusArea
	mode  uiMode

	kind       int
	listCursor [kindCount]int
	listScroll [kindCount]int
	listPageH  int             // rows the list showed last render, a page for PgUp/PgDn
	songOpen   map[string]bool // the songs whose patterns the list shows under them
	search     string          // the last / term, prefilled so / again finds the next

	exp    *tui.TreeExpansion
	tree   *tui.TreeState
	nodes  []tui.TreeNode
	selKey string

	cmdField *tui.TextFieldState
	history  []string
	histIdx  int

	editField *tui.TextFieldState
	editPath  string

	promptLabel  string
	promptCommit func(string) // one-shot; consumed by promptKey
	promptHint   string       // what the row over a prompt says it takes; "" leaves the row to the log

	// asks is the question on the line, askYes what Enter does and askNo what Esc
	// goes back to, nil for the place
	asks          string
	askYes, askNo func()

	logScroll int // lines the log is scrolled back by while the command line is open

	keys  keysState
	ed    *editState
	files fileBrowser // the files, Synth's last list
	rv    ripView     // the rip Rip shows, or last showed
	// ripOpen is the keys in that rip, where they are otherwise on the row of
	// rips over it; ripNew is the row's cursor on its plus, past the rips
	ripOpen bool
	ripNew  bool
	// fresh is the entry n made, new to the editor or the fields that have it until
	// that closes
	fresh string

	// busy is the long verb running on its own goroutine, "" for none, with when
	// it started, the channel its error comes back on and what was unwritten as it
	// started; keys wait while it runs, and the session is its alone
	busy       string
	busyArgs   []string // its words, as Execute dispatches them
	busySince  time.Time
	busyDone   chan error
	busyTold   bool
	busyUnkept string
	// stopAsk is Esc's question over a running verb, on the line until Enter
	// answers it or Esc lets the verb run on; stopSent is that Enter answered it
	stopAsk, stopSent bool
	// busyFrame is the frame as the verb found it, busyW wide, which stays while it
	// runs; busyRip the rip it makes, on the row of rips meanwhile, and ripBack where
	// the keys were as it started, where a rip that keeps nothing goes back to
	busyFrame []terminal.Cell
	busyW     int
	busyRip   string
	ripBack   ripPlace

	quitArmed  bool         // one warning issued for unsaved-on-quit
	quitAsk    string       // the question it asked, on the screen until another key
	quitTyped  bool         // the command line's last line was a quit that asked: another quits
	delArmed   string       // what Delete was pressed on once; a second press there deletes it
	delAsk     string       // its question, as quitAsk is
	yank       []yanked     // the tracks y and Y took in the pattern editor, which p pastes
	hintedFill bool         // slot-2 auto-fill hint shown once
	disk       [2]diskState // the patterns' file and the sounds', as last read or written
	kept       [2]string    // what each document held as its file, or its seeding, last did
	help       bool         // the keys are shown in the place's stead; any key but j/k takes them down
	helpTop    int          // their first row shown
	helpMore   int          // their rows under the last one shown
}

func newTUIApp(s *Session, lb *LogBuffer) *tuiApp {
	return &tuiApp{
		s: s, log: lb, theme: defaultPalette, dirty: true,
		exp:       tui.NewTreeExpansion(),
		tree:      tui.NewTreeState(10),
		cmdField:  tui.NewTextFieldState(""),
		editField: tui.NewTextFieldState(""),
		songOpen:  map[string]bool{},
		keys:      newKeysState(),
	}
}

// RunTUI takes over term until the player quits, the host posts EventClosed (a
// signal, a view going away) or the input ends (EventError: a hung-up terminal
// reads EOF); lb is the log the session already writes to. A long verb still
// running goes on after: Session.Running names it, Session.Wait waits for it.
func RunTUI(s *Session, lb *LogBuffer, term terminal.Terminal) error {
	if err := term.Init(); err != nil {
		return err
	}
	defer term.Fini()

	// The transport readout animates without input: a ticker wakes the
	// blocking PollEvent with KeyNone, which unknown escape sequences already
	// decode to, so the app tolerates it by construction.
	stop := make(chan struct{})
	defer close(stop)
	go func() {
		t := time.NewTicker(tickEvery)
		defer t.Stop()
		for {
			select {
			case <-stop:
				return
			case <-t.C:
				term.PostEvent(terminal.Event{Type: terminal.EventKey, Key: terminal.KeyNone})
			}
		}
	}()

	a := newTUIApp(s, lb)
	a.term = term
	a.w, a.h = term.Size()
	s.ticked = true // the tick conducts a playing song, until leave
	a.seed()

	for !a.quit {
		if a.dirty {
			a.dirty = false
			a.render()
		}
		a.handle(term.PollEvent())
	}
	// The screen goes at once, a long verb or not: one still running goes on to
	// its end on its own goroutine, which a host that keeps the session waits
	// for (Session.Wait) and a process that exits cuts short
	if a.busy != "" {
		fmt.Fprintf(lb, "%s was running as the screen closed: a process that exits now cuts it short\n", a.busyArgs[0])
	}
	s.leave(a.busy, a.busyDone, a.busyUnkept)
	if lost := s.Unkept(); lost != "" {
		fmt.Fprintf(lb, "closed with %s unwritten\n", lost)
	}
	return nil
}

// seed fills each document that holds nothing from the built-ins, since an empty
// session has nothing to browse; the REPL and scripts leave that to builtin, and own
// their state. An override the session could not read is said last, over the seeding.
func (a *tuiApp) seed() {
	s := a.s
	if len(s.pats.order)+len(s.songs.order) == 0 {
		_ = s.seedBuiltinPatterns()
	}
	if len(s.sounds.order)+len(s.voices.order) == 0 {
		if err := s.seedBuiltinSounds(); err != nil {
			fmt.Fprintf(a.log, "seed sounds: %v\n", err)
		}
	}
	for _, f := range []struct{ file, target string }{{s.files.sounds, s.files.soundsTarget}, {s.files.music, s.files.musicTarget}} {
		if f.file != "" && f.target == "" { // adoptOverrides leaves no target to one it refused
			fmt.Fprintf(a.log, "error: %s does not load, so the built-ins stand in its place and no save writes over it; : shows why\n", f.file)
		}
	}
	a.noteDisk(nil)
	a.kept = [2]string{a.s.docText(kindPattern), a.s.docText(kindSound)}
}

// tooSmall is a terminal the views cannot be laid out in; it shows a notice alone
func (a *tuiApp) tooSmall() bool { return a.w < minW || a.h < minH }

// exec runs one command line, echoing it and any error into the log, and
// returns the error for a caller whose next step depends on it.
func (a *tuiApp) exec(line string) error {
	fmt.Fprintf(a.log, "> %s\n", line)
	return a.execQ(line)
}

// longVerbs take seconds or minutes: a search, a render, a rip, a script. They
// run on a goroutine of their own, so the screen stays alive under the frame
// they found, and keys wait for them but Esc, : and quit.
var longVerbs = map[string]bool{"rip": true, "pass": true, "live": true, "fit": true, "fits": true, "compress": true, "refine": true, "tune": true,
	"bench": true, "corpus": true, "render": true, "song": true, "run": true, "notes": true}

// stopVerbs end at their next step when Esc asks and Enter answers, the session
// as they found it or as far as they say; the other long verbs run to their end
var stopVerbs = map[string]bool{"rip": true, "pass": true, "live": true, "run": true, "fit": true, "refine": true, "tune": true}

// ripPlace is where the keys were as a rip started
type ripPlace struct {
	view      view
	rv        ripView
	open, new bool
}

// lineArgs are a command line's words as Execute dispatches them: past the - that
// tolerates its failure or the ! that asks for it
func lineArgs(line string) []string {
	line = strings.TrimSpace(line)
	if line != "" && (line[0] == '-' || line[0] == '!') {
		line = line[1:]
	}
	return splitArgs(line)
}

// loadsScript is whether a load or a merge runs a script, as either does a .slab
// named without a kind
func loadsScript(f []string) bool {
	return len(f) == 2 && (f[0] == "load" || f[0] == "merge") && strings.EqualFold(filepath.Ext(f[1]), ".slab")
}

// isLong is whether a command line runs behind the screen: a long verb, a script
// loaded, or hear of a transcript, which renders it on recorded notes first
func isLong(f []string) bool {
	return len(f) > 0 && (longVerbs[f[0]] || loadsScript(f) || f[0] == "hear" && len(f) > 2 && f[2] == "notes")
}

// canStop is whether Esc can stop a line that runs behind the screen
func canStop(f []string) bool { return stopVerbs[f[0]] || loadsScript(f) }

// execQ runs without echoing the command — the keys would otherwise flood
// the log with one line per note. Errors still surface. A long verb starts
// behind the screen and returns nil at once; its error reaches the log when it
// ends.
func (a *tuiApp) execQ(line string) error {
	a.logScroll = 0 // new output re-sticks the log to its tail
	f := lineArgs(line)
	if a.busy != "" { // the session is the running verb's until it ends: never two at once
		err := fmt.Errorf("%s waits: %s is running, and one runs at a time", cmp.Or(strings.Join(f[:min(len(f), 1)], ""), "the line"), a.busyArgs[0])
		fmt.Fprintf(a.log, "error: %v\n", err)
		return err
	}
	if isLong(f) {
		a.busy, a.busyArgs, a.busySince, a.busyDone, a.busyTold = line, f, time.Now(), make(chan error, 1), false
		a.busyUnkept = a.s.Unkept() // what a close says, the session the verb's from here
		// Rip shows a rip being made, where it comes up when it ends
		if (f[0] == "rip" || f[0] == "live") && len(f) > 2 {
			a.ripBack, a.busyRip = ripPlace{a.view, a.rv, a.ripOpen, a.ripNew}, f[2]
			a.showRip(f[2])
			a.view, a.ripOpen = viewRip, false
			if f[0] == "live" { // its rows fill as it is heard, the keys in them
				a.ripOpen, a.rv.follow = true, true
				a.s.live.Store(nil)
				a.s.liveWanted = true
			}
		}
		mode := a.mode
		if mode == modeCommand {
			a.mode = modeNormal // the frame under the log, which : takes away
		}
		a.drawNow() // the screen as the key left it, which stays while the verb runs
		a.mode, a.busyFrame, a.busyW = mode, slices.Clone(a.cells), a.w
		a.s.armStop()
		done := a.busyDone
		go func() {
			// a verb that fails inside says so in words, and the screen stays
			defer func() {
				if p := recover(); p != nil {
					done <- fmt.Errorf("%s stopped inside: %v; the session goes on, what it was making perhaps half made", f[0], p)
				}
			}()
			done <- Execute(a.s, line)
		}()
		return nil
	}
	err := Execute(a.s, line)
	switch {
	case errors.Is(err, ErrQuit):
		a.requestQuit()
	case err != nil:
		fmt.Fprintf(a.log, "error: %v\n", err)
	}
	if len(f) > 0 {
		a.settled(f)
	}
	return err
}

// settled brings what the screen goes by into step with the session after a line:
// what undo or redo gave back and the registry holds otherwise marked unapplied, how
// the documents' files stand, and whether each holds its document
func (a *tuiApp) settled(f []string) {
	if f[0] == "undo" || f[0] == "redo" {
		a.s.markUnapplied()
	}
	a.noteDisk(f)
	if keepVerbs[f[0]] || isLong(f) {
		a.noteKept(f[0])
	}
}

// keepVerbs change a document, or what its file holds, past the mark an edit leaves:
// an entry put back from the registry, a seeding, a load or an undone edit
var keepVerbs = map[string]bool{"save": true, "load": true, "merge": true, "builtin": true, "revert": true, "undo": true, "redo": true}

// noteKept sets whether each document is unsaved by what its file holds, or its
// seeding held where none does: a voice a rip registered, or an entry reverted, no
// edit marked, and an edit undone leaves nothing to save
func (a *tuiApp) noteKept(verb string) {
	for i := range a.kept {
		now, src := a.s.docText(i), a.s.pats.src
		if i == kindSound {
			src = a.s.sounds.src
		}
		held := now == a.kept[i] || src != "" && now == a.s.fileText(i, src) || src == "" && verb == "builtin"
		if held {
			a.kept[i] = now
		}
		if i == kindSound {
			a.s.sounds.modified, a.s.voices.modified = !held, false
		} else {
			a.s.pats.modified, a.s.songs.modified = !held, false
		}
	}
}

// docText is a document as a save with no source would write it, by its kind
func (s *Session) docText(kind int) string {
	var data []byte
	var err error
	if kind == kindSound {
		data, err = audio.MarshalSoundsFile(&audio.SoundSpecFile{Include: s.sounds.include, Sound: s.sounds.all(), Voice: s.voices.all()})
	} else {
		data, err = audio.MarshalPatternFile(&audio.PatternSpecFile{Pattern: s.pats.all(), Song: s.songs.all()})
	}
	if err != nil {
		return "\x00" + err.Error() // what no file holds
	}
	return string(data)
}

// fileText is docText of what a document's file holds, "" where it does not load
func (s *Session) fileText(kind int, src string) string {
	var data []byte
	if kind == kindSound {
		f, _ := audio.LoadSoundsFS(os.DirFS(filepath.Dir(src)), filepath.Base(src))
		if f == nil {
			return ""
		}
		data, _ = audio.MarshalSoundsFile(&audio.SoundSpecFile{Include: s.sounds.include, Sound: f.Sound, Voice: f.Voice})
	} else {
		text, err := os.ReadFile(src)
		if err != nil {
			return ""
		}
		f, err := audio.LoadPatternFile(text)
		if err != nil {
			return ""
		}
		data, _ = audio.MarshalPatternFile(&audio.PatternSpecFile{Pattern: f.Pattern, Song: f.Song})
	}
	return string(data)
}

// markUnapplied marks each entry the registry holds otherwise than its document,
// which an edit that applied what it wrote leaves so once it is undone
func (s *Session) markUnapplied() {
	for _, n := range s.pats.order {
		if p := audio.GetPattern(audio.PatternIDByName(n)); p != nil && !s.pats.isDirty(n) && !sameCanonical(audio.MarshalPatternDefs, s.pats.byName[n], p.Def()) {
			s.pats.dirty[n] = true
		}
	}
	for _, n := range s.sounds.order {
		if d := audio.SoundDefByName(n); d != nil && !s.sounds.isDirty(n) && !sameCanonical(audio.MarshalSounds, s.sounds.byName[n], d) {
			s.sounds.dirty[n] = true
		}
	}
	for _, n := range s.voices.order {
		if d := audio.VoiceDefByName(n); d != nil && !s.voices.isDirty(n) && !sameCanonical(audio.MarshalVoices, s.voices.byName[n], d) {
			s.voices.dirty[n] = true
		}
	}
}

// requestQuit guards a running verb and unsaved work once, then quits, for Ctrl+Q
// and :quit alike. The question it asks stays on the screen until another key.
func (a *tuiApp) requestQuit() {
	switch {
	case a.quitArmed:
		a.quit = true
	case a.busy != "":
		verb, lost := a.busyArgs[0], ""
		a.quitArmed, a.quitAsk = true, verb+" still runs: ^Q again cuts it short and quits"
		if a.busyUnkept != "" {
			lost = ", and leaves unwritten " + a.busyUnkept
			a.quitAsk += " · unwritten: " + a.busyUnkept
		}
		a.quitAsk += " · any other key lets it run"
		fmt.Fprintf(a.log, "%s is still running: quit again cuts it short, nothing of it kept%s\n", verb, lost)
	case a.keys.rec && len(a.keys.take) > 0:
		a.quitArmed, a.quitAsk = true, plural(len(a.keys.take), "note")+" of a take not written: ^Q again quits without them · enter writes them · any other key goes on"
		fmt.Fprintf(a.log, "a take of %s is being recorded: enter writes it into %s; quit again to drop it\n", plural(len(a.keys.take), "note"), a.ed.name)
	case a.s.soundsModified() || a.s.patsModified():
		a.quitArmed, a.quitAsk = true, "unsaved "+strings.Join(a.unsaved(), " and ")+": ^Q again quits without them · ^S saves them · any other key stays"
		fmt.Fprintf(a.log, "unsaved changes in %s — ^S saves to provenance (:save sound|pattern <file> picks a path); quit again to discard\n", a.s.unsavedWords())
	default:
		a.quit = true
	}
}

// unsaved names the documents that diverge from disk, as the lists do
func (a *tuiApp) unsaved() []string {
	var docs []string
	if a.s.patsModified() {
		docs = append(docs, "patterns")
	}
	if a.s.soundsModified() {
		docs = append(docs, "sounds")
	}
	return docs
}

// question is what a key pressed once asks of its second press, "" for none: it
// stands over the keys until that press, or until any other key withdraws it
func (a *tuiApp) question() string {
	switch {
	case a.quitArmed:
		return a.quitAsk
	case a.delArmed != "":
		return a.delAsk
	case a.rv.armed != "":
		return a.rv.ask
	}
	return ""
}

// ask puts a question on the line: Enter answers it with yes, Esc withdraws it and
// goes back to no, the line it came from, and no other key answers it
func (a *tuiApp) ask(question string, yes, no func()) {
	a.mode, a.asks, a.askYes, a.askNo = modeAsk, question, yes, no
}

func (a *tuiApp) askKey(ev terminal.Event) {
	yes, no := a.askYes, a.askNo
	switch ev.Key {
	case terminal.KeyEnter:
		a.mode, a.askYes, a.askNo = modeNormal, nil, nil
		yes()
	case terminal.KeyEscape:
		a.mode, a.askYes, a.askNo = modeNormal, nil, nil
		if no != nil {
			no()
		}
	}
}

// saveModified writes every document that diverges from disk, the patterns and then
// the sounds: to its provenance path, or, the first time, to a path a prompt asks
// for, offering the search path's first folder, where vif reads it next run. A take
// being recorded is written into its pattern first.
func (a *tuiApp) saveModified() {
	if a.keys.rec {
		a.finishRecording()
	}
	if !a.savePending("pattern") && !a.savePending("sound") {
		fmt.Fprintln(a.log, "nothing to save — no document diverges from disk")
		return
	}
	a.saveInTurn("pattern", "sound")
}

// savePending is whether a document of the kind is to be written: changed since its
// file was read or written, or its file gone
func (a *tuiApp) savePending(kind string) bool {
	src, modified := a.s.pats.src, a.s.patsModified()
	if kind == "sound" {
		src, modified = a.s.sounds.src, a.s.soundsModified()
	}
	if modified || src == "" {
		return modified
	}
	_, err := os.Stat(src)
	return errors.Is(err, fs.ErrNotExist)
}

// saveInTurn saves the first of kinds that is to be written and then the rest, a
// refusal's words said again after the others' so that none covers it
func (a *tuiApp) saveInTurn(kinds ...string) {
	if len(kinds) == 0 {
		return
	}
	kind, rest := kinds[0], func() { a.saveInTurn(kinds[1:]...) }
	if !a.savePending(kind) {
		rest()
		return
	}
	src, target := a.s.pats.src, a.s.files.musicTarget
	if kind == "sound" {
		src, target = a.s.sounds.src, a.s.files.soundsTarget
	}
	if a.inBank(src) { // vif's own, opened from the files: read, and saved elsewhere
		src = ""
	}
	save := func(line string) {
		err := a.exec(line)
		if rest(); err != nil && len(kinds) > 1 {
			fmt.Fprintf(a.log, "error: the %ss are not saved: %v\n", kind, err)
		}
	}
	a.askInvalid(kind, func() {
		switch {
		case src == "":
			var first func(path string)
			first = func(path string) {
				a.promptSavePath("save "+kind+" -> file: ", "", path, "", docEnds, func(file string) {
					if a.exec("save "+kind+" "+quotePath(file)) != nil {
						first(file) // the refusal over the line, open again on what was typed
						return
					}
					rest()
				})
			}
			first(cmp.Or(target, kind+"s.toml"))
		case a.changedOnDisk(kind, src):
			a.ask(filepath.Base(src)+" changed on disk since it was read · enter writes over it · esc leaves it", func() { save("save " + kind) }, nil)
		default:
			save("save " + kind)
		}
	})
}

// askInvalid goes on to a save of the kind at once, or asks first where the sound
// document holds what no load takes, which would be gone from it the next time
func (a *tuiApp) askInvalid(kind string, save func()) {
	var bad []string
	if kind == "sound" {
		for _, n := range slices.Concat(a.s.sounds.order, a.s.voices.order) {
			if a.s.validateName(n) != nil {
				bad = append(bad, n)
			}
		}
	}
	if len(bad) == 0 {
		save()
		return
	}
	a.ask(listOf(bad, 2)+" does not validate, and a load leaves it out · enter saves all the same · esc goes back, v says why", save, nil)
}

// promptSavePath asks for the path a document is written to, a name with no ending a
// .toml, in dir where one is given, and asks again before it writes over a file but
// own, the document's. A name of another ending than ends holds, a recording's among
// them, and one in vif's bank are refused, the line open again on it.
func (a *tuiApp) promptSavePath(label, dir, path, own string, ends []string, save func(file string)) {
	again := func(path string) { a.promptSavePath(label, dir, path, own, ends, save) }
	a.openPrompt(label, path, func(typed string) {
		file := homePath(typed)
		if filepath.Ext(file) == "" {
			file += ends[0]
		}
		if !filepath.IsAbs(file) {
			file = filepath.Join(dir, file)
		}
		switch ext := strings.ToLower(filepath.Ext(file)); {
		case !slices.Contains(ends, ext):
			fmt.Fprintf(a.log, "error: %s: want a name ending in %s\n", filepath.Base(file), strings.Join(ends, " or "))
			again(typed)
		case a.inBank(file):
			fmt.Fprintf(a.log, "error: %s is vif's bank, which no save lands in\n", filepath.Dir(file))
			again(typed)
		case file == own:
			save(file)
		default:
			a.overFile(file, func() { save(file) }, func() { again(typed) })
		}
	})
}

// inBank is whether a file is in a folder vif's bank is read from
func (a *tuiApp) inBank(file string) bool {
	return file != "" && slices.Contains(a.s.files.bankDirs, filepath.Dir(file))
}

// docEnds is what a document's file ends in
var docEnds = []string{".toml"}

// diskState is a document's file as it stood when the session read or wrote it last
type diskState struct {
	path string
	size int64
	at   time.Time
}

func diskOf(path string) diskState {
	d := diskState{path: path}
	if fi, err := os.Stat(path); path != "" && err == nil {
		d.size, d.at = fi.Size(), fi.ModTime()
	}
	return d
}

// noteDisk keeps how the documents' files stand after a line, each once the line
// read or wrote it
func (a *tuiApp) noteDisk(f []string) {
	for i, src := range []string{a.s.pats.src, a.s.sounds.src} {
		read := len(f) == 0 || f[0] == "run" || loadsScript(f) || f[0] == "save" && f[min(1, len(f)-1)] == kindWords[i]
		if f0 := append(f, "")[0]; f0 == "load" && len(f) > 1 {
			abs, _ := filepath.Abs(a.s.path(f[len(f)-1]))
			read = abs == src
		}
		if read || a.disk[i].path != src {
			a.disk[i] = diskOf(src)
		}
	}
}

// changedOnDisk is whether a document's file is another's now: written since the
// session read or wrote it
func (a *tuiApp) changedOnDisk(kind, src string) bool {
	was := a.disk[0]
	if kind == "sound" {
		was = a.disk[1]
	}
	now := diskOf(src)
	return was.path == src && !was.at.IsZero() && !now.at.IsZero() && now != was
}

// yanked is a track y took: where it was, and a copy, so a paste refuses a path
// whose track has changed or moved since
type yanked struct {
	pat   string
	n     int
	track audio.TrackDef
}

func (y yanked) path() string { return fmt.Sprintf("%s.track.%d", y.pat, y.n) }

// yankPaths is the yank as a command's arguments; false, said in the log, when
// it is empty or a track in it has changed or moved since it was taken
func (a *tuiApp) yankPaths() (string, bool) {
	if len(a.yank) == 0 {
		fmt.Fprintln(a.log, "nothing yanked: y on a track in the pattern editor takes one, Y adds one")
		return "", false
	}
	paths := make([]string, len(a.yank))
	for i, y := range a.yank {
		d, ok := a.s.pats.get(y.pat)
		if !ok || y.n >= len(d.Track) || !sameTrack(d.Track[y.n], y.track) {
			fmt.Fprintf(a.log, "%s changed since it was yanked: paste before deleting or editing it, or yank it again\n", y.path())
			return "", false
		}
		paths[i] = y.path()
	}
	return strings.Join(paths, " "), true
}

func sameTrack(x, y audio.TrackDef) bool {
	return x.Instr == y.Instr && x.Desc == y.Desc && x.FollowChord == y.FollowChord &&
		x.Humanize == y.Humanize && slices.Equal(x.Event, y.Event)
}

// promptPasteNew makes a new pattern of the yanked tracks, under the name given
func (a *tuiApp) promptPasteNew() {
	src, ok := a.yankPaths()
	if !ok {
		return
	}
	a.openPrompt(fmt.Sprintf("new pattern of %d yanked track(s): ", len(a.yank)), "", func(dst string) {
		a.exec("cp " + src + " " + dst)
		a.cursorTo(dst)
	})
}

// promptMix: '+' in the list — pull the selection's tracks/layers into a
// named destination. cp's direction (selection = src) for consistency.
func (a *tuiApp) promptMix() {
	src, ok := a.addressableSel()
	if !ok {
		return
	}
	a.openPrompt("mix "+src+" into: ", "", func(dst string) {
		a.exec("mix " + src + " " + dst)
		a.cursorTo(dst) // land on the combined entry
	})
}

func (a *tuiApp) handle(ev terminal.Event) {
	switch ev.Type {
	case terminal.EventResize:
		a.w, a.h = ev.Width, ev.Height
		a.dirty = true
		return
	case terminal.EventClosed:
		a.quit = true // signal path: must exit so the deferred Fini runs
		return
	case terminal.EventError:
		// The reader has stopped for good: a hung-up terminal reads EOF, a
		// failed read its error. No key can come after it, so the screen closes
		// as on EventClosed, rather than ticking on with no one to answer.
		fmt.Fprintf(a.log, "input ended (%v): the screen closes\n", ev.Err)
		a.quit = true
		return
	case terminal.EventKey:
	default:
		return
	}
	if ev.Key == terminal.KeyNone {
		a.tick()
		return
	}
	if ev.Key == terminal.KeyCtrlQ || ev.Key == terminal.KeyCtrlC {
		a.requestQuit()
		a.dirty = true
		return
	}
	if a.tooSmall() { // nothing it would act on is on screen
		a.dirty = a.dirty || a.quitArmed
		a.quitArmed = false
		return
	}
	if a.busy != "" {
		a.quitArmed = false
		a.busyKey(ev)
		a.dirty = true
		return
	}
	a.dirty = true
	a.s.hist.press++ // the commands one key runs undo as one edit
	if a.help {
		switch {
		case ev.Key == terminal.KeyDown || ev.Key == terminal.KeyRune && ev.Rune == 'j':
			a.helpTop++
		case ev.Key == terminal.KeyUp || ev.Key == terminal.KeyRune && ev.Rune == 'k':
			a.helpTop = max(a.helpTop-1, 0)
		default:
			a.help, a.helpTop = false, 0
		}
		return
	}

	// Any other real key withdraws a pending confirm; Delete must survive this
	// to be its own second press
	a.quitArmed = false
	if !isDelete(ev) {
		a.delArmed = ""
	}

	switch a.mode {
	case modeCommand:
		a.commandKey(ev)
	case modeEdit:
		a.editKey(ev)
	case modePrompt:
		a.promptKey(ev)
	case modeAsk:
		a.askKey(ev)
	default:
		if a.globalKey(ev) || a.view != viewRip && a.undoKey(ev) {
			a.rv.armed = ""
			return
		}
		switch a.view {
		case viewEdit:
			a.editorKey(ev)
			return
		case viewRip:
			a.ripKey(ev)
			return
		}
		if a.files.open {
			a.filesKey(ev)
			return
		}
		a.normalKey(ev)
	}
}

// globalKey takes the keys that mean one thing in both places: Tab is the other
// place, ? shows the keys, : opens the command line over the log, ^S saves, ^O
// is the files, Synth's last list, and < > step the tempo
func (a *tuiApp) globalKey(ev terminal.Event) bool {
	switch {
	case ev.Key == terminal.KeyTab:
		a.swapPlace()
	case ev.Key == terminal.KeyCtrlS:
		a.saveModified()
	case ev.Key == terminal.KeyCtrlO:
		a.openFiles()
	case ev.Key == terminal.KeyRune && ev.Rune == '?':
		a.help = true
	case ev.Key == terminal.KeyRune && ev.Rune == ':':
		a.openCommand()
	case ev.Key == terminal.KeyRune && (ev.Rune == '<' || ev.Rune == '>'):
		d := 5
		if ev.Rune == '<' {
			d = -5
		}
		a.exec(fmt.Sprintf("bpm %d", a.s.bpm+d))
	default:
		return false
	}
	return true
}

// undoKey is ^Z and ^Y, wherever Synth's keys are: the last edit taken back, and
// the last one taken made again. The pattern in hand and the cursors are fitted
// to what is left, which may lack what they stood on.
func (a *tuiApp) undoKey(ev terminal.Event) bool {
	on := a.selName()
	if !a.undoes(ev) {
		return false
	}
	a.editClamp()
	c := &a.listCursor[a.kind]
	*c = min(max(*c, 0), max(len(a.listRows())-1, 0))
	// the fields stay on their entry, which the list may have moved under the
	// cursor, and the keys leave the fields of one that is gone
	if a.focus == focusFields && a.selName() != on && !a.cursorTo(on) {
		a.focus, a.fresh = focusMain, ""
	}
	return true
}

// undoes runs undo for ^Z and redo for ^Y, in either place; false for any other
// key. A pattern it takes from the document goes out of its slot too, where no list
// would hold what plays on; a take being recorded keeps both keys off its pattern.
func (a *tuiApp) undoes(ev terminal.Event) bool {
	verb := map[terminal.Key]string{terminal.KeyCtrlZ: "undo", terminal.KeyCtrlY: "redo"}[ev.Key]
	switch {
	case verb == "":
		return false
	case a.keys.rec:
		fmt.Fprintf(a.log, "a take is being recorded: del drops its last note, enter writes it, and %s is for after\n", verb)
		return true
	}
	had := map[string]bool{}
	for _, id := range a.s.slots {
		had[patName(id)] = a.s.pats.has(patName(id))
	}
	a.exec(verb)
	for slot, id := range a.s.slots {
		if n := patName(id); had[n] && !a.s.pats.has(n) {
			a.exec(fmt.Sprintf("slot %d -", slot))
			a.stopIfClear(slot)
		}
	}
	return true
}

// isDelete: Delete, and Backspace as its equal, the key a laptop has in its place
func isDelete(ev terminal.Event) bool {
	return ev.Key == terminal.KeyDelete || ev.Key == terminal.KeyBackspace || ev.Key == terminal.KeyCtrlH
}

// armDelete is Delete on what holds work: the first press on a thing asks, over the
// keys and in the log, what the second, with no other key between, would do: del
// names the thing, and then what goes with it or stays
func (a *tuiApp) armDelete(what, del, then string) bool {
	if a.delArmed != what {
		a.delArmed, a.delAsk = what, "del again deletes "+del+" · "+then+" · any other key keeps it"
		fmt.Fprintf(a.log, "delete %s? del again deletes it · %s\n", del, then)
		return false
	}
	a.delArmed = ""
	return true
}

// swapPlace is Tab: the other of the two places, a take being recorded written
// first. Rip opens on the rip the list's selection is of, else, and from the files,
// as it was left; Synth comes back as it was left, the pattern in hand still open.
func (a *tuiApp) swapPlace() {
	if a.keys.rec { // written before the letters stop being its notes
		a.finishRecording()
	}
	if a.view == viewRip {
		a.view = viewList
		if a.ed != nil {
			a.view = viewEdit
		}
		return
	}
	if n := a.s.ripOf(a.selName()); n != "" && !a.files.open {
		a.openRip(n)
		return
	}
	a.view = viewRip
}

// tick decays the keys' highlights and redraws only when the engine moved, so an
// idle screen, or one too small to show anything, is left alone
func (a *tuiApp) tick() {
	if a.busy != "" {
		select {
		case err := <-a.busyDone:
			a.finishBusy(err)
		default:
		}
		a.dirty = true // the line counts the seconds
		return
	}
	a.s.conduct()
	if a.tooSmall() {
		return
	}
	if a.keys.decay() || a.engineSig() != a.sig {
		a.dirty = true
	}
	if !a.msgUntil.IsZero() && !time.Now().Before(a.msgUntil) {
		a.msgUntil, a.dirty = time.Time{}, true
	}
}

func (a *tuiApp) engineSig() engineSig {
	e := a.s.eng
	g := engineSig{backend: e.BackendName(), silent: e.IsSilent(), musicMuted: e.IsMusicMuted(), sounding: a.s.sounding()}
	if a.s.alone != nil {
		g.alone = a.s.alone.name
	}
	g.bar, g.step, g.running = e.Transport()
	g.meter, g.asked = e.MusicMeter(), a.s.slots
	for i := range g.slots {
		g.slots[i], g.muted[i], g.tracks[i] = e.SlotPattern(i), e.IsSlotMuted(i), a.s.heldTracks(i)
	}
	return g
}

// busyKey takes a key while a verb runs, the session its: Esc asks to stop a
// verb that can stop part way and Enter answers, Esc again letting it run on;
// : shows the log over the body and hides it, PgUp and PgDn scroll it; any
// other key says once that it waits
func (a *tuiApp) busyKey(ev terminal.Event) {
	verb := a.busyArgs[0]
	page := max(a.h-6, 1)
	esc := ev.Key == terminal.KeyEscape
	switch {
	case a.stopAsk && ev.Key == terminal.KeyEnter:
		a.stopAsk, a.stopSent = false, true
		a.s.askStop()
	case a.stopAsk && esc:
		a.stopAsk = false
	case a.mode != modeCommand && a.liveKey(ev):
	case esc && canStop(a.busyArgs) && !a.stopSent:
		a.stopAsk = true
	case esc && !canStop(a.busyArgs):
		fmt.Fprintf(a.log, "%s can't stop part way: it runs to its end (^Q quits)\n", verb)
	case ev.Key == terminal.KeyRune && ev.Rune == ':':
		if a.mode == modeCommand {
			a.mode = modeNormal
		} else {
			a.openCommand()
		}
	case a.mode == modeCommand && ev.Key == terminal.KeyPageUp:
		a.logScroll += page // clamped to the top at render
	case a.mode == modeCommand && ev.Key == terminal.KeyPageDown:
		a.logScroll = max(a.logScroll-page, 0)
	case !a.busyTold && !a.stopAsk && !esc:
		a.busyTold = true
		fmt.Fprintf(a.log, "%s is running, and other keys wait for it\n", verb)
	}
}

// finishBusy takes a long verb's end: its error to the log, a stop said as what
// it is, and after a rip Rip on what it heard, Synth's list behind it on its
// patterns, or where the keys were as it started where it keeps nothing
func (a *tuiApp) finishBusy(err error) {
	f, asked, rip := a.busyArgs, a.stopSent, a.busyRip
	a.busy, a.quitArmed = "", false // a quit armed over the verb weighed what its end changes
	a.stopAsk, a.stopSent, a.busyRip, a.busyFrame = false, false, "", nil
	a.s.dropStop()
	a.s.liveWanted, a.rv.follow = false, false
	a.s.live.Store(nil)
	switch {
	case errors.Is(err, ErrQuit):
		a.requestQuit()
	case errors.Is(err, errStopped):
		fmt.Fprintln(a.log, err) // asked for: not an error
	case err != nil:
		fmt.Fprintf(a.log, "error: %v\n", err)
	case asked:
		fmt.Fprintf(a.log, "%s ended before the stop reached it: what it made stands\n", f[0])
	}
	a.settled(f)
	switch {
	case rip != "" && err == nil && a.s.rips[rip] != nil:
		a.kind = kindPattern
		if !a.cursorTo(rip + "_melody_1") {
			a.cursorTo(rip + "_beat_1")
		}
		a.openRip(rip)
		fmt.Fprintf(a.log, "%s: space plays it from the cursor, esc goes to its rows, 1 to 6 correct it, c compresses it; ^S saves its patterns\n", rip)
	case rip != "":
		b := a.ripBack
		a.view, a.rv, a.ripOpen, a.ripNew = b.view, b.rv, b.open, b.new
	}
}

// openCommand opens the command line in either place, the log over the body
func (a *tuiApp) openCommand() {
	a.mode = modeCommand
	a.cmdField.Clear()
	a.histIdx = len(a.history)
}

func (a *tuiApp) normalKey(ev terminal.Event) {
	r := rune(0)
	if ev.Key == terminal.KeyRune {
		r = ev.Rune
	}
	if a.focus == focusFields {
		a.fieldsKey(ev, r)
		return
	}
	a.listKey(ev, r)
}

// listKey takes the keys of Synth's list. Enter does the row's main thing, which
// the line above the keys says, Space only sounds the row, and Esc has nothing
// to back out of here; a song's row takes the few keys a song has.
func (a *tuiApp) listKey(ev terminal.Event, r rune) {
	c := &a.listCursor[a.kind]
	row, _ := a.selRow()
	switch {
	case ev.Key == terminal.KeyDown || r == 'j':
		*c++
	case ev.Key == terminal.KeyUp || r == 'k':
		*c--
	case ev.Key == terminal.KeyPageDown:
		*c += max(a.listPageH-1, 1)
	case ev.Key == terminal.KeyPageUp:
		*c -= max(a.listPageH-1, 1)
	case r == 'g' || ev.Key == terminal.KeyHome:
		*c = 0
	case r == 'G' || ev.Key == terminal.KeyEnd:
		*c = len(a.listRows()) - 1
	case ev.Key == terminal.KeyLeft || r == 'h':
		a.stepList(-1)
	case ev.Key == terminal.KeyRight || r == 'l':
		a.stepList(1)
	case ev.Key == terminal.KeyEnter:
		a.enterSel()
	case r == ' ':
		a.hearSel()
	case r == '/' || ev.Key == terminal.KeyCtrlF:
		a.promptSearch()
	case r == 'n':
		a.promptNew()
	case isDelete(ev):
		a.deleteSel()
	case r == 'p' && a.kind == kindPattern:
		a.promptPasteNew()
	case row.song:
		if r != 0 && strings.ContainsRune("0123msefw+=avr", r) || ev.Key == terminal.KeyCtrlD {
			fmt.Fprintf(a.log, "%s is a song: enter shows its patterns, space plays it, del del deletes it\n", row.name)
		}
	case r == 'e':
		a.editSel()
	case r == 'f' && row.name != "":
		a.focus = focusFields
	case ev.Key == terminal.KeyCtrlD:
		a.promptClone()
	case r == 'w':
		a.promptWrite()
	case r == '+' || r == '=':
		a.promptMix()
	case r >= '0' && r < '0'+audio.MusicSlots:
		a.assignSlot(int(r - '0'))
	case r == 'm':
		a.muteSel()
	case r == 's':
		a.soloSel()
	case r == 'a':
		a.nameCmd("apply")
	case r == 'v':
		a.nameCmd("validate")
	case r == 'r':
		a.nameCmd("revert")
	}
	c = &a.listCursor[a.kind] // h and l change the list
	*c = min(max(*c, 0), max(len(a.listRows())-1, 0))
}

// stepList is h and l: the list before or after the one shown, of the patterns,
// the sounds, the voices and the files
func (a *tuiApp) stepList(d int) {
	i := a.kind
	if a.files.open {
		i = kindCount
	}
	i = (i + d + kindCount + 1) % (kindCount + 1)
	if i == kindCount {
		a.openFiles()
		return
	}
	a.kind, a.files.open = i, false
}

// enterSel is Enter in the list, the row's main thing: a pattern goes into the
// mix or comes out of it, a sound or a voice opens its fields, a song shows its
// patterns under it or folds them away
func (a *tuiApp) enterSel() {
	row, ok := a.selRow()
	switch {
	case !ok:
	case row.song:
		a.songOpen[row.name] = !a.songOpen[row.name]
	case a.kind != kindPattern:
		a.focus = focusFields
	default:
		if n, ok := a.addressableSel(); ok {
			a.placeInSlot(a.homeSlot(n), n)
		}
	}
}

// deleteSel is Delete on the list's selection, asked for twice. The ask states
// what survives: del is document-level, so an applied entry keeps its registry
// copy; one never applied or saved exists only here.
func (a *tuiApp) deleteSel() {
	n, ok := a.addressableSel()
	if !ok {
		return
	}
	where := "it is unapplied and unsaved, ^Z brings it back"
	row, _ := a.selRow()
	switch {
	case row.song:
		where = "a song, its patterns stay in the list"
	case (a.kind == kindSound && audio.SoundDefByName(n) != nil) ||
		(a.kind == kindVoice && audio.VoiceDefByName(n) != nil) ||
		(a.kind == kindPattern && audio.PatternIDByName(n) != audio.PatternSilence):
		where = "from the document, the registry keeps the applied copy"
	}
	slot := -1
	if a.kind == kindPattern && !row.song {
		if slot = a.slotOf(n); slot >= 0 {
			where = "out of its slot too, ^Z brings it back"
		}
	}
	if a.armDelete("entry:"+n, n, where) {
		if slot >= 0 {
			a.exec(fmt.Sprintf("slot %d -", slot))
			a.stopIfClear(slot)
		}
		a.exec("del " + n)
	}
}

// hearSel is Space, in the list and over an entry's fields: the selection sounds
// and nothing else changes. A pattern plays alone while the mix waits for it,
// and Space on it again ends that; a song plays through the slots, which the
// line above the keys says before it does.
func (a *tuiApp) hearSel() {
	n, ok := a.addressableSel()
	if !ok {
		return
	}
	if row, _ := a.selRow(); row.song {
		playing := a.s.song != nil && a.s.song.name == n
		a.exec("hear stop")
		if !playing {
			a.exec("song " + n + " play")
		}
		return
	}
	a.hearAlone(n)
}

// hearAlone plays a sound, a voice's note or a pattern by itself; a pattern
// sounding alone stops instead, and the mix it held goes on
func (a *tuiApp) hearAlone(n string) {
	if al := a.s.alone; al != nil && al.name == n {
		a.exec("hear stop")
		if al.resume {
			a.exec("music start")
		}
		return
	}
	a.exec("play " + n)
}

// mixSlot is the slot the selected pattern plays in; -1, said in the log, when
// it plays in none
func (a *tuiApp) mixSlot() int {
	n := a.selName()
	if a.kind == kindPattern && n != "" {
		if slot := a.slotOf(n); slot >= 0 {
			return slot
		}
		fmt.Fprintf(a.log, "%s is not in the mix — enter puts it in, then m mutes its slot and s solos it\n", n)
		return -1
	}
	fmt.Fprintln(a.log, "m and s mute and solo a pattern's slot in the mix")
	return -1
}

// muteSel is m: the slot the selected pattern plays in goes quiet, or sounds
// again; it plays on in time
func (a *tuiApp) muteSel() {
	slot := a.mixSlot()
	if slot < 0 {
		return
	}
	mute := "on"
	if a.s.eng.IsSlotMuted(slot) {
		mute = "off"
	}
	a.exec(fmt.Sprintf("mute slot %d %s", slot, mute))
}

// soloSel is s: the selected pattern's slot sounds alone, the others muted, and
// on a slot that already does, every slot sounds again
func (a *tuiApp) soloSel() {
	slot := a.mixSlot()
	if slot < 0 {
		return
	}
	alone := !a.s.eng.IsSlotMuted(slot)
	for i := range audio.MusicSlots {
		alone = alone && (i == slot || a.s.eng.IsSlotMuted(i))
	}
	for i := range audio.MusicSlots {
		mute := i != slot && !alone
		if a.s.eng.IsSlotMuted(i) == mute {
			continue
		}
		a.exec(fmt.Sprintf("mute slot %d %s", i, map[bool]string{true: "on", false: "off"}[mute]))
	}
}

// slotOf is the slot the pattern named is asked to play in, which it plays or takes
// up at the slot's next bar line; -1 for none
func (a *tuiApp) slotOf(n string) int {
	if id := audio.PatternIDByName(n); id != audio.PatternSilence {
		return slices.Index(a.s.slots[:], id)
	}
	return -1
}

// waits is whether a slot has a pattern asked, or taken out, that it takes up at a
// bar line to come
func (a *tuiApp) waits(slot int) bool {
	return a.sig.running && a.sig.asked[slot] != a.sig.slots[slot]
}

// roleSlot is the slot the game draws a pattern's role into, -1 for a pattern
// without one
func (a *tuiApp) roleSlot(name string) int {
	if d, ok := a.s.pats.get(name); ok {
		for i, r := range slotRoles {
			if d.Role == r {
				return i
			}
		}
	}
	return -1
}

// assignSlot toggles the cursor pattern in a slot: assigning the pattern a slot
// already holds clears it, so one key both layers and un-layers, and clearing the
// last slot asked to play stops the transport. Assignment starts the transport, and
// while it runs lands on the slot's next bar line, so the pattern enters in step.
func (a *tuiApp) assignSlot(slot int) {
	if a.kind != kindPattern {
		fmt.Fprintln(a.log, "slots take patterns — space plays a sound or a voice's note")
		return
	}
	n, ok := a.addressableSel()
	if !ok {
		return
	}
	a.placeInSlot(slot, n)
}

// placeInSlot puts a pattern in a slot, out of any other as it enters there, and
// starts the transport; one the slot refuses leaves the mix as it was
func (a *tuiApp) placeInSlot(slot int, n string) {
	was := a.slotOf(n)
	if was == slot {
		a.exec(fmt.Sprintf("slot %d -", slot))
		a.stopIfClear(slot)
		return
	}
	at := "" // the bar line both slots change on
	if a.s.eng.IsMusicPlaying() {
		at = " 250 q"
	}
	if a.exec(fmt.Sprintf("slot %d %s%s", slot, n, at)) != nil {
		return
	}
	if was >= 0 {
		a.exec(fmt.Sprintf("slot %d -%s", was, at))
	}
	if slot == 2 && !a.hintedFill {
		a.hintedFill = true
		fmt.Fprintln(a.log, "note: with :fill on, slot 2 auto-fill swaps once per phrase — :fill off to pin")
	}
	if !a.s.eng.IsMusicPlaying() {
		if a.s.eng.IsMusicMuted() {
			fmt.Fprintln(a.log, "music is muted — :mute none to hear it")
			return
		}
		a.exec("music start")
	}
}

// stopIfClear stops the transport once no slot but the one just cleared is asked to
// play a pattern, so a bar count never runs on over silence; music reset zeroes it.
// A pattern sounding alone then has no mix to give back.
func (a *tuiApp) stopIfClear(cleared int) {
	for i, id := range a.s.slots {
		if i != cleared && id != audio.PatternSilence {
			return
		}
	}
	if al := a.s.alone; al != nil {
		al.resume = false
	}
	if a.s.eng.IsMusicPlaying() {
		a.exec("music stop")
		fmt.Fprintln(a.log, "every slot clear — transport stopped; :music reset zeroes the bar count")
	}
}

func (a *tuiApp) nameCmd(verb string) {
	if n, ok := a.addressableSel(); ok {
		a.exec(verb + " " + n)
	}
}

func (a *tuiApp) fieldsKey(ev terminal.Event, r rune) {
	total := len(a.nodes)
	m, full := a.curMeta()
	switch {
	case ev.Key == terminal.KeyDown || r == 'j':
		a.tree.MoveCursor(1, total)
	case ev.Key == terminal.KeyUp || r == 'k':
		a.tree.MoveCursor(-1, total)
	case r == 'g' || ev.Key == terminal.KeyHome:
		a.tree.JumpStart()
	case r == 'G' || ev.Key == terminal.KeyEnd:
		a.tree.JumpEnd(total)
	case ev.Key == terminal.KeyRight || r == 'l':
		if m != nil && a.curExpandable() {
			a.exp.Expand(full)
		}
	case r == 'L':
		a.expandAll()
	case ev.Key == terminal.KeyLeft || r == 'h':
		if m != nil {
			a.exp.Collapse(full)
		}
	case r == 'H':
		a.collapseAll()
	case ev.Key == terminal.KeyEnter:
		a.fieldsEnter(m, full)
	case r == 'a':
		a.fieldsAdd(m)
	case isDelete(ev):
		// a track or a layer holds work and is asked for twice; what one holds goes at once
		if m != nil && m.elem && (strings.Count(full, ".") > 2 ||
			a.armDelete("field:"+full, full, "^Z brings it back")) {
			a.exec("del " + full)
		}
	case r == ' ':
		a.hearSel()
	case ev.Key == terminal.KeyEscape:
		a.focus, a.fresh = focusMain, ""
	}
}

// expandAll runs to fixpoint: children exist in the node list only after
// their parent expands, so each pass can reveal new expandables. Depth is
// bounded by the spec shape (~5); 8 passes is slack.
func (a *tuiApp) expandAll() {
	name := a.selName()
	if name == "" {
		return
	}
	for range 8 {
		a.buildNodes(name)
		changed := false
		for i := range a.nodes {
			n := &a.nodes[i]
			if n.Expandable && !a.exp.IsExpanded(n.Key) {
				a.exp.Expand(n.Key)
				changed = true
			}
		}
		if !changed {
			break
		}
	}
}

func (a *tuiApp) collapseAll() {
	for i := range a.nodes {
		if a.nodes[i].Expandable {
			a.exp.Collapse(a.nodes[i].Key)
		}
	}
	a.tree.JumpStart()
}

func (a *tuiApp) fieldsEnter(m *nodeMeta, full string) {
	switch {
	case m == nil:
	case m.ro:
		fmt.Fprintln(a.log, "name is the registration identity; rename with :mv")
	case m.leaf:
		a.startEdit(m)
	case m.slice && !a.curExpandable(): // empty list: Enter appends
		a.fieldsAdd(m)
	default:
		a.exp.Toggle(full)
	}
}

func (a *tuiApp) fieldsAdd(m *nodeMeta) {
	if m == nil {
		return
	}
	var segs []string
	switch {
	case m.slice:
		segs = m.segs
	case m.elem:
		segs = m.segs[:len(m.segs)-1] // append to the element's parent list
	default:
		fmt.Fprintln(a.log, "a: cursor a list or a list element to append")
		return
	}
	p := a.selName() + "." + strings.Join(segs, ".")
	a.exec("add " + p)
	a.exp.Expand(p)
}

func (a *tuiApp) startEdit(m *nodeMeta) {
	name := a.selName()
	a.editPath = name + "." + strings.Join(m.segs, ".")
	a.editField.SetValue(a.leafPrefill(name, m.segs))
	a.mode = modeEdit
}

// toggleTrack mutes or solos a track of what a slot plays, or lets it sound again;
// a slot waiting for its bar line to change pattern has its tracks left alone
func (a *tuiApp) toggleTrack(slot, trk int, solo bool) {
	if a.s.eng.SlotPattern(slot) != a.s.slots[slot] {
		fmt.Fprintf(a.log, "slot %d changes to %s on its bar line; mute its tracks once it plays\n", slot, patName(a.s.slots[slot]))
		return
	}
	verb, bits, on := "mute", a.s.tracks[slot].muted, "on"
	if solo {
		verb, bits = "solo", a.s.tracks[slot].soloed
	}
	if bits&(1<<trk) != 0 {
		on = "off"
	}
	a.exec(fmt.Sprintf("%s track %d %d %s", verb, slot, trk, on))
}

// commandKey types the command line, the log over the body for as long as it is
// open: Enter runs the line and the line stays for the next, an empty one or Esc
// closes it, and PgUp PgDn scroll the log
func (a *tuiApp) commandKey(ev terminal.Event) {
	page := max(a.h-6, 1)
	switch ev.Key {
	case terminal.KeyEnter:
		line := strings.TrimSpace(a.cmdField.Value())
		if line == "" {
			a.mode = modeNormal
			return
		}
		if n := len(a.history); n == 0 || a.history[n-1] != line {
			a.history = append(a.history, line)
		}
		a.histIdx = len(a.history)
		a.cmdField.Clear()
		a.quitArmed = a.quitTyped && line == "quit" // typed on the line after the one that asked
		a.exec(line)
		a.quitTyped = a.quitArmed
	case terminal.KeyEscape:
		a.mode, a.quitTyped = modeNormal, false
	case terminal.KeyPageUp:
		a.logScroll += page // clamped to the top at render
	case terminal.KeyPageDown:
		a.logScroll = max(a.logScroll-page, 0)
	case terminal.KeyUp:
		if a.histIdx > 0 {
			a.histIdx--
			a.cmdField.SetValue(a.history[a.histIdx])
		}
	case terminal.KeyDown:
		if a.histIdx < len(a.history) {
			a.histIdx++
			if a.histIdx == len(a.history) {
				a.cmdField.SetValue("")
			} else {
				a.cmdField.SetValue(a.history[a.histIdx])
			}
		}
	default:
		a.cmdField.HandleKey(ev.Key, ev.Rune, ev.Modifiers)
	}
}

func (a *tuiApp) editKey(ev terminal.Event) {
	switch ev.Key {
	case terminal.KeyEnter:
		val := strings.TrimSpace(a.editField.Value())
		a.mode = modeNormal
		if val == "" {
			fmt.Fprintf(a.log, "empty value; clear a field with :unset %s\n", a.editPath)
			return
		}
		a.exec("set " + a.editPath + " " + quoteValue(val))
	case terminal.KeyEscape:
		a.mode = modeNormal
	default:
		a.editField.HandleKey(ev.Key, ev.Rune, ev.Modifiers)
	}
}

// openPrompt arms a one-shot input line: label as the field prefix, commit
// invoked with the trimmed value on Enter. Reuses editField — prompt and
// edit modes are mutually exclusive by construction.
func (a *tuiApp) openPrompt(label, prefill string, commit func(string)) {
	a.promptLabel, a.promptHint = label, ""
	a.promptCommit = commit
	a.editField.SetValue(prefill)
	a.mode = modePrompt
}

func (a *tuiApp) promptKey(ev terminal.Event) {
	switch ev.Key {
	case terminal.KeyEnter:
		val := strings.TrimSpace(a.editField.Value())
		commit := a.promptCommit
		// Close before commit: a commit may open the next prompt (chained saves)
		a.mode, a.promptCommit = modeNormal, nil
		if val == "" || commit == nil {
			return
		}
		commit(val)
	case terminal.KeyEscape:
		a.mode, a.promptCommit = modeNormal, nil
	default:
		a.editField.HandleKey(ev.Key, ev.Rune, ev.Modifiers)
	}
}

// promptSearch: '/' in the list. The next row after the cursor whose name holds
// the term, case-insensitive and wrapping, then a pattern under a song that is
// folded away, which opens; the term stays prefilled, so / and Enter again walk
// the matches.
func (a *tuiApp) promptSearch() {
	a.openPrompt("find: ", a.search, func(term string) {
		a.search = term
		holds := func(n string) bool { return strings.Contains(strings.ToLower(n), strings.ToLower(term)) }
		rows := a.listRows()
		c := &a.listCursor[a.kind]
		for i := 1; i <= len(rows); i++ {
			if j := (*c + i) % len(rows); holds(rows[j].name) {
				*c = j
				return
			}
		}
		for _, n := range a.kindNames() {
			if holds(n) && a.cursorTo(n) {
				return
			}
		}
		fmt.Fprintf(a.log, "no name contains %q\n", term)
	})
}

// promptNew: n in the list, of the list's kind. A pattern opens in the editor's
// keys, new and empty, playing along in its home slot; a sound or a voice opens
// its fields. Either says it is new until it closes.
func (a *tuiApp) promptNew() {
	kind := kindWord(a.kind)
	name := "new_1"
	for i := 2; a.s.has(name); i++ {
		name = fmt.Sprintf("new_%d", i)
	}
	a.openPrompt("new "+kind+" name: ", name, func(name string) {
		if a.exec("new "+kind+" "+name) != nil {
			return
		}
		a.cursorTo(name)
		if kind != "pattern" {
			a.focus, a.fresh = focusFields, name
			return
		}
		a.exec(fmt.Sprintf("del %s.track.0", name)) // its seed hit; a new pattern starts empty
		a.openEditor(name, focusGrid)
		a.fresh = name
		slot := a.homeSlot(name)
		a.placeInSlot(slot, name)
		fmt.Fprintf(a.log, "%s is new and empty, in slot %d beside what plays — enter adds a track and places notes, del del deletes it\n", name, slot)
	})
}

// editSel: e in the list. A pattern opens in the editor's grid, a sound or a
// voice opens its fields, either to write what is there.
func (a *tuiApp) editSel() {
	n, ok := a.addressableSel()
	switch {
	case !ok:
	case a.kind != kindPattern:
		a.focus = focusFields
	default:
		a.openEditor(n, focusGrid)
	}
}

// promptClone: ^D in the list, a duplicate under a name asked for, prefilled
// with the next free one. Commit lands the cursor on the copy and puts the
// keys in its fields with the primary list pre-expanded.
func (a *tuiApp) promptClone() {
	src, ok := a.addressableSel()
	if !ok {
		return
	}
	a.openPrompt("duplicate "+src+" as: ", a.s.freeName(src), func(dst string) {
		a.exec("cp " + src + " " + dst)
		if !a.cursorTo(dst) {
			return // cp failed (exists / bad name); error already logged
		}
		a.focus = focusFields
		switch a.kind {
		case kindPattern:
			a.exp.Expand(dst + ".track")
		case kindSound:
			a.exp.Expand(dst + ".layer")
		}
	})
}

// promptWrite: 'w' in the list — standalone single-entry export of the
// selection, prefilled with <name>.toml.
func (a *tuiApp) promptWrite() {
	n, ok := a.addressableSel()
	if !ok {
		return
	}
	ends := docEnds
	if a.kind == kindPattern {
		ends = append(slices.Clone(ends), ".mid", ".midi")
	}
	a.promptSavePath("write "+n+" -> file: ", "", n+".toml", "", ends, func(file string) {
		a.exec("write " + n + " " + quotePath(file))
	})
}
