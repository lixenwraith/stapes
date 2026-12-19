package stapes

import (
	"cmp"
	"errors"
	"fmt"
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
	slots      [audio.MusicSlots]audio.PatternID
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
	busySince  time.Time
	busyDone   chan error
	busyTold   bool
	busyUnkept string
	// stopAsk is Esc's question over a running verb, on the line until Enter
	// answers it or Esc lets the verb run on; stopSent is that Enter answered it
	stopAsk, stopSent bool
	// busyFrame is the frame as the verb found it, which stays while it runs;
	// busyRip the rip it makes, on the row of rips meanwhile, and ripBack where
	// the keys were as it started, where a rip that keeps nothing goes back to
	busyFrame []terminal.Cell
	busyRip   string
	ripBack   ripPlace

	quitArmed  bool     // one warning issued for unsaved-on-quit
	delArmed   string   // what Delete was pressed on once; a second press there deletes it
	yank       []yanked // the tracks y and Y took in the pattern editor, which p pastes
	hintedFill bool     // slot-2 auto-fill hint shown once
	help       bool     // the keys are shown in the place's stead; any key but j/k takes them down
	helpTop    int      // their first row shown
	helpMore   int      // their rows under the last one shown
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
	// An empty session has nothing to browse; the TUI seeds builtins per
	// empty document. REPL and scripts stay unseeded — they own their state.
	if len(s.pats.order) == 0 {
		_ = s.seedBuiltinPatterns()
	}
	if len(s.sounds.order) == 0 {
		if err := s.seedBuiltinSounds(); err != nil {
			fmt.Fprintf(lb, "seed sounds: %v\n", err)
		}
	}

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
		fmt.Fprintf(lb, "%s was running as the screen closed: a process that exits now cuts it short\n", splitArgs(a.busy)[0])
	}
	s.leave(a.busy, a.busyDone, a.busyUnkept)
	if lost := s.Unkept(); lost != "" {
		fmt.Fprintf(lb, "closed with %s unwritten\n", lost)
	}
	return nil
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

// isLong is whether a command line runs behind the screen: a long verb, or hear
// of a transcript, which renders it on recorded notes first
func isLong(f []string) bool {
	return len(f) > 0 && (longVerbs[f[0]] || f[0] == "hear" && len(f) > 2 && f[2] == "notes")
}

// execQ runs without echoing the command — the keys would otherwise flood
// the log with one line per note. Errors still surface. A long verb starts
// behind the screen and returns nil at once; its error reaches the log when it
// ends.
func (a *tuiApp) execQ(line string) error {
	a.logScroll = 0 // new output re-sticks the log to its tail
	f := splitArgs(line)
	if a.busy != "" { // the session is the running verb's until it ends: never two at once
		err := fmt.Errorf("%s waits: %s is running, and one runs at a time", cmp.Or(strings.Join(f[:min(len(f), 1)], ""), "the line"), splitArgs(a.busy)[0])
		fmt.Fprintf(a.log, "error: %v\n", err)
		return err
	}
	if isLong(f) {
		a.busy, a.busySince, a.busyDone, a.busyTold = line, time.Now(), make(chan error, 1), false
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
		a.mode, a.busyFrame = mode, slices.Clone(a.cells)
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
	return err
}

// requestQuit guards unsaved work once, then quits. Applies to Ctrl+Q and
// :quit alike.
func (a *tuiApp) requestQuit() {
	if a.busy != "" && !a.quitArmed {
		a.quitArmed = true
		lost := ""
		if a.busyUnkept != "" {
			lost = ", and leaves unwritten " + a.busyUnkept
		}
		fmt.Fprintf(a.log, "%s is still running: quit again cuts it short, nothing of it kept%s\n", splitArgs(a.busy)[0], lost)
		return
	}
	if !a.quitArmed && (a.s.soundsModified() || a.s.patsModified()) {
		a.quitArmed = true
		fmt.Fprintf(a.log, "unsaved changes in %s — ^S saves to provenance (:save sound|pattern <file> picks a path); quit again to discard\n", a.s.unsavedWords())
		return
	}
	a.quit = true
}

// saveModified writes every document that diverges from disk: to its provenance
// path, or, the first time, to a path a prompt asks for, offering the search path's
// first folder, where vif reads it next run.
func (a *tuiApp) saveModified() {
	if !a.s.soundsModified() && !a.s.patsModified() {
		fmt.Fprintln(a.log, "nothing to save — no document diverges from disk")
		return
	}
	if a.s.patsModified() {
		if a.s.pats.src == "" {
			a.promptSavePath("pattern", a.s.files.musicTarget)
			return // resumes from the commit
		}
		a.exec("save pattern")
	}
	if a.s.soundsModified() {
		if a.s.sounds.src == "" {
			a.promptSavePath("sound", a.s.files.soundsTarget)
			return
		}
		a.exec("save sound")
	}
}

// promptSavePath asks for a first-save path, then resumes saveModified so
// the other document gets its turn (or its own prompt). A failed save
// leaves modified set, so the next pass re-prompts; Escape bails out.
func (a *tuiApp) promptSavePath(kind, target string) {
	a.openPrompt("save "+kind+" -> file: ", cmp.Or(target, kind+"s.toml"), func(file string) {
		a.exec("save " + kind + " " + file)
		if a.s.soundsModified() || a.s.patsModified() {
			a.saveModified()
		}
	})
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
	if a.busy != "" {
		a.busyKey(ev)
		a.dirty = true
		return
	}
	if a.tooSmall() {
		return // nothing it would act on is on screen, and nothing redraws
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
	default:
		if a.globalKey(ev) || a.view != viewRip && a.undoKey(ev) {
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
	switch ev.Key {
	case terminal.KeyCtrlZ:
		a.exec("undo")
	case terminal.KeyCtrlY:
		a.exec("redo")
	default:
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

// isDelete: Delete, and Backspace as its equal, the key a laptop has in its place
func isDelete(ev terminal.Event) bool {
	return ev.Key == terminal.KeyDelete || ev.Key == terminal.KeyBackspace || ev.Key == terminal.KeyCtrlH
}

// armDelete is Delete on what holds work: the first press on a thing asks, in
// the log, and the second, with no other key between, is true
func (a *tuiApp) armDelete(what, ask string) bool {
	if a.delArmed != what {
		a.delArmed = what
		fmt.Fprintln(a.log, ask)
		return false
	}
	a.delArmed = ""
	return true
}

// swapPlace is Tab: the other of the two places. Rip opens on the rip the list's
// selection is of, else, and from the files, as it was left; Synth comes back
// as it was left, the pattern in hand still open.
func (a *tuiApp) swapPlace() {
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
	g.meter = e.MusicMeter()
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
	verb := splitArgs(a.busy)[0]
	page := max(a.h-6, 1)
	esc := ev.Key == terminal.KeyEscape
	switch {
	case a.stopAsk && ev.Key == terminal.KeyEnter:
		a.stopAsk, a.stopSent = false, true
		a.s.askStop()
	case a.stopAsk && esc:
		a.stopAsk = false
	case a.mode != modeCommand && a.liveKey(ev):
	case esc && stopVerbs[verb] && !a.stopSent:
		a.stopAsk = true
	case esc && !stopVerbs[verb]:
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
	line, asked, rip := a.busy, a.stopSent, a.busyRip
	a.busy, a.quitArmed = "", false // a quit armed over the verb weighed what its end changes
	a.stopAsk, a.stopSent, a.busyRip, a.busyFrame = false, false, "", nil
	a.s.dropStop()
	a.s.liveWanted, a.rv.follow = false, false
	a.s.live.Store(nil)
	f := splitArgs(line)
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
	where := "unapplied and unsaved — ^Z undoes the discard"
	row, _ := a.selRow()
	switch {
	case row.song:
		where = "a song; its patterns stay in the list"
	case (a.kind == kindSound && audio.SoundDefByName(n) != nil) ||
		(a.kind == kindVoice && audio.VoiceDefByName(n) != nil) ||
		(a.kind == kindPattern && audio.PatternIDByName(n) != audio.PatternSilence):
		where = "registry keeps the applied copy (load/builtin to re-import)"
	}
	if a.armDelete("entry:"+n, fmt.Sprintf("delete %q from document? %s — del again to confirm", n, where)) {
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
		if id := audio.PatternIDByName(n); id != audio.PatternSilence && a.slotOf(id) >= 0 {
			return a.slotOf(id)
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

// slotOf is the slot sounding id, -1 for none
func (a *tuiApp) slotOf(id audio.PatternID) int {
	for i := range audio.MusicSlots {
		if a.s.eng.SlotPattern(i) == id {
			return i
		}
	}
	return -1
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
// last sounding slot stops the transport. Assignment starts the transport, and
// while it runs lands on the next bar, so the pattern enters in step.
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

// placeInSlot puts a pattern in a slot, out of any other, and starts the transport
func (a *tuiApp) placeInSlot(slot int, n string) {
	if id := audio.PatternIDByName(n); id != audio.PatternSilence {
		if a.s.eng.SlotPattern(slot) == id {
			a.exec(fmt.Sprintf("slot %d -", slot))
			a.stopIfClear(slot)
			return
		}
		for i := range audio.MusicSlots {
			if i != slot && a.s.eng.SlotPattern(i) == id {
				a.exec(fmt.Sprintf("slot %d -", i))
			}
		}
	}
	if a.s.eng.IsMusicPlaying() {
		a.exec(fmt.Sprintf("slot %d %s 250 q", slot, n))
	} else {
		a.exec(fmt.Sprintf("slot %d %s", slot, n))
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

// stopIfClear stops the transport once no slot but the one just cleared holds a
// pattern, so a bar count never runs on over silence; music reset zeroes it.
func (a *tuiApp) stopIfClear(cleared int) {
	for i := range audio.MusicSlots {
		if i != cleared && a.s.eng.SlotPattern(i) != audio.PatternSilence {
			return
		}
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
			a.armDelete("field:"+full, fmt.Sprintf("delete %s? del again deletes it, ^Z brings it back", full))) {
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
		a.exec(line)
	case terminal.KeyEscape:
		a.mode = modeNormal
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
		a.exec("set " + a.editPath + " " + val)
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
	a.openPrompt("write "+n+" -> file: ", n+".toml", func(file string) {
		a.exec("write " + n + " " + file)
	})
}
