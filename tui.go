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

// focusArea is the pane the keys go to; Tab walks the panes on screen in this order
type focusArea int

const (
	focusMain focusArea = iota // the browser
	focusKeys                  // the editor's keys tab
	focusGrid                  // the editor's grid tab
	focusMixer
	focusLog
	focusInspector // the browser's overlay: Enter opens it, Esc closes it
)

// view is what the body shows: the browser with the mixer and log, the pattern
// editor with the mixer, or a rip
type view int

const (
	viewBrowse view = iota
	viewEdit
	viewRip
)

// uiMode is where typed keys go: the view, or a line being typed in the footer
type uiMode int

const (
	modeNormal uiMode = iota
	modeCommand
	modeEdit
	modePrompt // one-shot named-input line for n/c/w/+ and first saves
)

const (
	tickEvery = 100 * time.Millisecond
	// minW and minH fit the keys tab's drawn keyboard and the grid's bar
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

// overlay draws a box over root, w by h cells at most and centered, bordered in
// border with the title on its top edge, and returns the inside
func (p *palette) overlay(root tui.Region, title string, border color.RGB, w, h int) tui.Region {
	w, h = max(min(w, root.W-2), 5), max(min(h, root.H-2), 3)
	return tui.Center(root, w, h).Modal(tui.ModalOpts{Title: title, Border: tui.LineDouble, BorderFg: border, TitleFg: p.HeaderFg, Bg: p.Bg})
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
}

// tuiApp is the TUI shell over the dispatch table the REPL uses. Every mutation
// and every audition goes through Execute, the keys assembling command lines, so
// nothing the TUI can do is unreachable from a script.
type tuiApp struct {
	s     *Session
	term  terminal.Terminal
	log   *LogBuffer
	theme palette

	w, h  int
	quit  bool
	dirty bool // something changed since the last frame
	sig   engineSig
	cells []terminal.Cell

	view  view
	focus focusArea
	panes []focusArea // the panes the last frame laid out, in Tab order
	mode  uiMode

	kind     int
	brCursor [kindCount]int
	brScroll [kindCount]int
	brPageH  int    // rows the browser showed last render, a page for PgUp/PgDn
	search   string // the last / term, prefilled so / again finds the next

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

	logScroll int

	// The mixer's cursor and first row shown, as rows, so a slot changing what it
	// plays leaves them on the track they were on
	mixCur, mixTop mixRow
	mixPageH       int

	keys  keysState
	ed    *editState
	files fileBrowser // the ^O overlay
	rv    ripView     // the rip view's
	form  ripForm     // the form a rip starts from, over the files overlay or the rip view
	// fresh is the entry n made, new to the editor or inspector that has it until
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

	quitArmed  bool     // one warning issued for unsaved-on-quit
	delArmed   string   // browser 'd' pressed once for this name; second press deletes
	yank       []yanked // the tracks y and Y took in the pattern editor, which p pastes
	hintedFill bool     // slot-2 auto-fill hint shown once
	help       bool     // the key overlay is up; any key but j/k takes it down
	helpTop    int      // the overlay's first row shown
}

func newTUIApp(s *Session, lb *LogBuffer) *tuiApp {
	return &tuiApp{
		s: s, log: lb, theme: defaultPalette, dirty: true,
		exp:       tui.NewTreeExpansion(),
		tree:      tui.NewTreeState(10),
		cmdField:  tui.NewTextFieldState(""),
		editField: tui.NewTextFieldState(""),
		mixCur:    mixRow{trk: -1},
		mixTop:    mixRow{trk: -1},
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
	fmt.Fprintln(lb, "stapes — n new pattern, e edit, ^O files, : commands, ? keys, ^S save, ^Q quit")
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

// exec runs one command line, echoing it and any error into the log pane, and
// returns the error for a caller whose next step depends on it.
func (a *tuiApp) exec(line string) error {
	fmt.Fprintf(a.log, "> %s\n", line)
	return a.execQ(line)
}

// longVerbs take seconds or minutes: a search, a render, a rip, a script. They
// run on a goroutine of their own behind a working box, so the screen stays
// alive and a key other than quit waits for them.
var longVerbs = map[string]bool{"rip": true, "live": true, "fit": true, "fits": true, "compress": true, "refine": true, "tune": true,
	"bench": true, "corpus": true, "render": true, "song": true, "run": true, "notes": true}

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
		a.drawNow() // the screen as the key left it, under the working box
		a.busy, a.busySince, a.busyDone, a.busyTold = line, time.Now(), make(chan error, 1), false
		a.busyUnkept = a.s.Unkept() // what a close says, the session the verb's from here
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

// promptMix: '+' in the browser — pull the selection's tracks/layers into a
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
		if !a.busyTold {
			a.busyTold = true
			fmt.Fprintf(a.log, "%s is running; keys wait for it (^Q quits)\n", splitArgs(a.busy)[0])
		}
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

	// Any other real key withdraws pending destructive confirms; 'd' must
	// survive this to be its own second press (the grid keeps its own 'x').
	a.quitArmed = false
	if ev.Key != terminal.KeyRune || ev.Rune != 'd' {
		a.delArmed = ""
	}

	if a.form.open && a.mode == modeNormal {
		a.ripFormKey(ev)
		return
	}
	if a.files.open && a.mode == modeNormal {
		a.filesKey(ev)
		return
	}
	switch a.mode {
	case modeCommand:
		a.commandKey(ev)
	case modeEdit:
		a.editKey(ev)
	case modePrompt:
		a.promptKey(ev)
	default:
		if a.globalKey(ev) {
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
		a.normalKey(ev)
	}
}

// globalKey takes the keys that mean one thing in every view and pane: Tab and
// Shift-Tab walk the panes on screen, Esc brings the keys back from a side pane to
// the view's own, ? shows the keys, : opens the command line, ^S saves and < >
// step the tempo
func (a *tuiApp) globalKey(ev terminal.Event) bool {
	switch {
	case ev.Key == terminal.KeyTab || ev.Key == terminal.KeyBacktab:
		a.cycleFocus(ev.Key == terminal.KeyTab)
	case ev.Key == terminal.KeyEscape && (a.focus == focusMixer || a.focus == focusLog):
		a.focus = a.mainPane()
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

// mainPane is the view's own pane: the browser or the rip, or the editor's tab
// shown
func (a *tuiApp) mainPane() focusArea {
	if a.view == viewEdit && a.ed != nil {
		return a.ed.tab
	}
	return focusMain
}

// cycleFocus moves the keys to the next pane on screen, or the previous; the
// inspector counts as the browser it opened over
func (a *tuiApp) cycleFocus(next bool) {
	n := len(a.panes)
	if n == 0 {
		return
	}
	d := 1
	if !next {
		d = n - 1
	}
	a.focus = a.panes[(max(slices.Index(a.panes, a.focus), 0)+d)%n]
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
		a.dirty = true // the box counts the seconds
		return
	}
	a.s.conduct()
	if a.tooSmall() {
		return
	}
	if a.keys.decay() || a.engineSig() != a.sig {
		a.dirty = true
	}
}

func (a *tuiApp) engineSig() engineSig {
	e := a.s.eng
	g := engineSig{backend: e.BackendName(), silent: e.IsSilent(), musicMuted: e.IsMusicMuted()}
	g.bar, g.step, g.running = e.Transport()
	g.meter = e.MusicMeter()
	for i := range g.slots {
		g.slots[i], g.muted[i], g.tracks[i] = e.SlotPattern(i), e.IsSlotMuted(i), a.s.heldTracks(i)
	}
	return g
}

// finishBusy takes a long verb's end: its error to the log, and after a rip the
// rip view on what it heard, the browser behind it on its patterns
func (a *tuiApp) finishBusy(err error) {
	line := a.busy
	a.busy, a.quitArmed = "", false // a quit armed over the verb weighed what its end changes
	f := splitArgs(line)
	switch {
	case errors.Is(err, ErrQuit):
		a.requestQuit()
	case err != nil:
		fmt.Fprintf(a.log, "error: %v\n", err)
	}
	if len(f) > 2 && f[0] == "rip" && err == nil {
		a.kind = kindPattern
		if !a.cursorTo(f[2] + "_melody_1") {
			a.cursorTo(f[2] + "_beat_1")
		}
		a.openRip(f[2])
		fmt.Fprintf(a.log, "%s: r s n hear it from the cursor, 1 to 6 correct it, c compresses it; esc goes to its patterns, ^S saves them\n", f[2])
	}
}

// openCommand opens the command line in any view; Enter runs it there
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
	switch a.focus {
	case focusMain:
		a.browserKey(ev, r)
	case focusInspector:
		a.inspectorKey(ev, r)
	case focusMixer:
		a.mixerKey(ev, r)
	case focusLog:
		a.logKey(ev, r)
	}
}

// toggleMusic starts or stops the transport. Stop preserves the playhead by
// engine design (aligned resume); m / music reset zeroes it.
func (a *tuiApp) toggleMusic() {
	if a.s.eng.IsMusicPlaying() {
		a.exec("music stop")
		return
	}
	if a.s.eng.IsMusicMuted() {
		fmt.Fprintln(a.log, "music is muted — :mute none first")
		return
	}
	a.exec("music start")
	silent := true
	for i := range audio.MusicSlots {
		if a.s.eng.SlotPattern(i) != audio.PatternSilence {
			silent = false
			break
		}
	}
	if silent {
		fmt.Fprintln(a.log, "all slots silent — 0-3 on a pattern assigns it")
	}
}

func (a *tuiApp) browserKey(ev terminal.Event, r rune) {
	ns := a.browserNames()
	c := &a.brCursor[a.kind]
	switch {
	case ev.Key == terminal.KeyDown || r == 'j':
		*c++
	case ev.Key == terminal.KeyUp || r == 'k':
		*c--
	case ev.Key == terminal.KeyPageDown:
		*c += max(a.brPageH-1, 1)
	case ev.Key == terminal.KeyPageUp:
		*c -= max(a.brPageH-1, 1)
	case r == 'g' || ev.Key == terminal.KeyHome:
		*c = 0
	case r == 'G' || ev.Key == terminal.KeyEnd:
		*c = len(ns) - 1
	case r == '/':
		a.promptSearch()
	case r == 'n':
		a.promptNew(-1)
	case r == 'e':
		a.editSel()
	case r == 'c':
		a.promptClone()
	case r == 'w':
		a.promptWrite()
	case r == '+' || r == '=':
		a.promptMix()
	case r == 'p' && a.kind == kindPattern:
		a.promptPasteNew()
	case r == 'd':
		a.deleteSel()
	case ev.Key == terminal.KeyLeft || r == 'h':
		a.kind = (a.kind + kindCount - 1) % kindCount
	case ev.Key == terminal.KeyRight || r == 'l':
		a.kind = (a.kind + 1) % kindCount
	case ev.Key == terminal.KeyEnter:
		if a.selName() != "" {
			a.focus = focusInspector
		}
	case ev.Key == terminal.KeySpace || r == ' ':
		a.auditionSel()
	case r >= '0' && r < '0'+audio.MusicSlots:
		a.assignSlot(int(r - '0'))
	case r == 'a':
		a.nameCmd("apply")
	case r == 'm':
		a.exec("music reset")
	case r == 'v':
		a.nameCmd("validate")
	case r == 'r':
		a.nameCmd("revert")
	case r == 'u':
		a.exec("undo")
	case r == 'R':
		a.openRipOf(a.selName())
		return
	}
	ns = a.browserNames()
	*c = min(max(*c, 0), max(len(ns)-1, 0))
}

// deleteSel arms-then-deletes the selection, quitArmed-style. The arm message
// states what survives: del is document-level, so an applied entry keeps its
// registry copy; one never applied or saved exists only here.
func (a *tuiApp) deleteSel() {
	n, ok := a.addressableSel()
	if !ok {
		return
	}
	if a.delArmed != n {
		a.delArmed = n
		where := "unapplied and unsaved — u undoes the discard"
		if (a.kind == kindSound && audio.SoundDefByName(n) != nil) ||
			(a.kind == kindVoice && audio.VoiceDefByName(n) != nil) ||
			(a.kind == kindPattern && audio.PatternIDByName(n) != audio.PatternSilence) {
			where = "registry keeps the applied copy (load/builtin to re-import)"
		}
		fmt.Fprintf(a.log, "delete %q from document? %s — d again to confirm\n", n, where)
		return
	}
	a.delArmed = ""
	a.exec("del " + n)
}

// auditionSel is the space action, shared by browser and inspector: sounds
// audition immediately, a voice plays middle C through the sequencer, and
// patterns ensure they are audible.
func (a *tuiApp) auditionSel() {
	if a.kind == kindPattern {
		a.playPattern()
		return
	}
	n, ok := a.addressableSel()
	if !ok {
		return
	}
	if a.kind == kindVoice {
		if !a.s.eng.IsMusicPlaying() && !a.s.eng.IsMusicMuted() {
			a.exec("music start") // the voices sound through the sequencer
		}
		a.exec(fmt.Sprintf("note %d 0.8 4 %s", audio.MIDINote(audio.NoteC, 4), n))
		return
	}
	a.exec("play " + n)
}

// playPattern makes space mean "hear this": already in a slot, it toggles the
// transport; otherwise it takes its role's slot, or the lowest empty one, through
// assignSlot (auto-apply, auto-start, fill hint).
func (a *tuiApp) playPattern() {
	n, ok := a.addressableSel()
	if !ok {
		return
	}
	if id := audio.PatternIDByName(n); id != audio.PatternSilence && a.slotOf(id) >= 0 {
		a.toggleMusic()
		return
	}
	if slot := a.roleSlot(n); slot >= 0 && a.s.eng.SlotPattern(slot) == audio.PatternSilence {
		a.assignSlot(slot)
		return
	}
	for i := range audio.MusicSlots {
		if a.s.eng.SlotPattern(i) == audio.PatternSilence {
			a.assignSlot(i)
			return
		}
	}
	fmt.Fprintln(a.log, "all slots full — 0-3 replaces a slot (same key again clears it)")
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
		fmt.Fprintln(a.log, "slots take patterns — space plays a sound or a voice")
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
// pattern, so a bar count never runs on over silence; m still resets it.
func (a *tuiApp) stopIfClear(cleared int) {
	for i := range audio.MusicSlots {
		if i != cleared && a.s.eng.SlotPattern(i) != audio.PatternSilence {
			return
		}
	}
	if a.s.eng.IsMusicPlaying() {
		a.exec("music stop")
		fmt.Fprintln(a.log, "every slot clear — transport stopped; m resets the bar count")
	}
}

func (a *tuiApp) nameCmd(verb string) {
	if n, ok := a.addressableSel(); ok {
		a.exec(verb + " " + n)
	}
}

func (a *tuiApp) inspectorKey(ev terminal.Event, r rune) {
	total := len(a.nodes)
	m, full := a.curMeta()
	switch {
	case ev.Key == terminal.KeyDown || r == 'j':
		a.tree.MoveCursor(1, total)
	case ev.Key == terminal.KeyUp || r == 'k':
		a.tree.MoveCursor(-1, total)
	case r == 'g':
		a.tree.JumpStart()
	case r == 'G':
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
		a.inspectorEnter(m, full)
	case r == 'a':
		a.inspectorAdd(m)
	case r == 'x':
		if m != nil && m.elem {
			a.exec("del " + full)
		}
	case ev.Key == terminal.KeySpace || r == ' ':
		a.auditionSel()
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

func (a *tuiApp) inspectorEnter(m *nodeMeta, full string) {
	switch {
	case m == nil:
	case m.ro:
		fmt.Fprintln(a.log, "name is the registration identity; rename with :mv")
	case m.leaf:
		a.startEdit(m)
	case m.slice && !a.curExpandable(): // empty list: Enter appends
		a.inspectorAdd(m)
	default:
		a.exp.Toggle(full)
	}
}

func (a *tuiApp) inspectorAdd(m *nodeMeta) {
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

// mixerKey moves the mixer's cursor over its rows, each slot's title and tracks;
// the rows shown follow it, and stay where it leaves them
func (a *tuiApp) mixerKey(ev terminal.Event, r rune) {
	rows := a.mixRows()
	i := mixIndex(rows, a.mixCur)
	switch {
	case ev.Key == terminal.KeyDown || r == 'j':
		i++
	case ev.Key == terminal.KeyUp || r == 'k':
		i--
	case ev.Key == terminal.KeyPageDown:
		i += max(a.mixPageH-1, 1)
	case ev.Key == terminal.KeyPageUp:
		i -= max(a.mixPageH-1, 1)
	case r == 'g' || ev.Key == terminal.KeyHome:
		i = 0
	case r == 'G' || ev.Key == terminal.KeyEnd:
		i = len(rows) - 1
	case r == 'e':
		a.editSlot(a.mixCur.slot)
	case r == 'n':
		a.promptNew(a.mixCur.slot)
	case (ev.Key == terminal.KeySpace || r == ' ' || r == 'm') && a.mixCur.trk >= 0:
		a.toggleTrack(a.mixCur.slot, a.mixCur.trk, false)
	case r == 's' && a.mixCur.trk >= 0:
		a.toggleTrack(a.mixCur.slot, a.mixCur.trk, true)
	case ev.Key == terminal.KeySpace || r == ' ' || r == 'm':
		slot, mute := a.mixCur.slot, "on"
		if a.s.eng.IsSlotMuted(slot) {
			mute = "off"
		}
		a.exec(fmt.Sprintf("mute slot %d %s", slot, mute))
	}
	a.mixCur = rows[min(max(i, 0), len(rows)-1)]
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

func (a *tuiApp) logKey(ev terminal.Event, r rune) {
	switch {
	case ev.Key == terminal.KeyDown || r == 'j':
		a.logScroll--
	case ev.Key == terminal.KeyUp || r == 'k':
		a.logScroll++
	case ev.Key == terminal.KeyPageDown:
		a.logScroll -= 5
	case ev.Key == terminal.KeyPageUp:
		a.logScroll += 5
	case r == 'G':
		a.logScroll = 0
	case r == 'g':
		a.logScroll = 1 << 20 // clamped to the top at render
	}
	a.logScroll = max(a.logScroll, 0)
}

func (a *tuiApp) commandKey(ev terminal.Event) {
	switch ev.Key {
	case terminal.KeyEnter:
		line := strings.TrimSpace(a.cmdField.Value())
		a.mode = modeNormal
		if line == "" {
			return
		}
		if n := len(a.history); n == 0 || a.history[n-1] != line {
			a.history = append(a.history, line)
		}
		a.histIdx = len(a.history)
		a.exec(line)
	case terminal.KeyEscape:
		a.mode = modeNormal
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
	a.promptLabel = label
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

// promptSearch: '/' in the browser. The next name after the cursor containing the
// term, case-insensitive and wrapping; the term stays prefilled, so / and Enter
// again walk the matches.
func (a *tuiApp) promptSearch() {
	a.openPrompt("search: ", a.search, func(term string) {
		a.search = term
		ns := a.browserNames()
		c := &a.brCursor[a.kind]
		for i := 1; i <= len(ns); i++ {
			if j := (*c + i) % len(ns); strings.Contains(strings.ToLower(ns[j]), strings.ToLower(term)) {
				*c = j
				return
			}
		}
		fmt.Fprintf(a.log, "no name contains %q\n", term)
	})
}

// promptNew: n in the browser, of the tab's kind when pressed, or on the mixer, a
// pattern for the cursor's slot. A pattern opens in the editor's keys, new and
// empty, playing along in slot, its home slot for -1; a sound opens in the
// inspector. Either says it is new until it closes.
func (a *tuiApp) promptNew(slot int) {
	kind := kindWord(a.kind)
	if slot >= 0 {
		kind = "pattern"
	}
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
			a.focus, a.fresh = focusInspector, name
			return
		}
		a.exec(fmt.Sprintf("del %s.track.0", name)) // its seed hit; a new pattern starts empty
		a.openEditor(name, focusKeys)
		a.fresh = name
		if slot < 0 {
			slot = a.homeSlot(name)
		}
		a.placeInSlot(slot, name)
		fmt.Fprintf(a.log, "%s is new and empty, in slot %d beside what plays — ^R records into it, ^D ^D deletes it\n", name, slot)
	})
}

// editSel: e in the browser. A pattern opens in the editor's grid, a sound or a
// voice in the inspector, either to edit what is there.
func (a *tuiApp) editSel() {
	n, ok := a.addressableSel()
	switch {
	case !ok:
	case a.kind != kindPattern:
		a.focus = focusInspector
	default:
		a.openEditor(n, focusGrid)
	}
}

// editSlot: e on the mixer. The editor opens on what the slot plays.
func (a *tuiApp) editSlot(slot int) {
	id := a.s.eng.SlotPattern(slot)
	switch n := patName(id); {
	case id == audio.PatternSilence:
		fmt.Fprintf(a.log, "slot %d is silent — n in the browser makes a pattern\n", slot)
	case !a.s.pats.has(n):
		fmt.Fprintf(a.log, "%q is not in the document — :builtin pattern brings the built-ins in\n", n)
	default:
		a.openEditor(n, focusGrid)
	}
}

// promptClone: 'c' in the browser, prefilled with the source name — the
// common case is a suffix edit. Commit lands the cursor on the copy and
// opens it in the inspector with the primary list pre-expanded.
func (a *tuiApp) promptClone() {
	src, ok := a.addressableSel()
	if !ok {
		return
	}
	a.openPrompt("cp "+src+" -> ", src, func(dst string) {
		a.exec("cp " + src + " " + dst)
		if !a.cursorTo(dst) {
			return // cp failed (exists / bad name); error already logged
		}
		a.focus = focusInspector
		switch a.kind {
		case kindPattern:
			a.exp.Expand(dst + ".track")
		case kindSound:
			a.exp.Expand(dst + ".layer")
		}
	})
}

// promptWrite: 'w' in the browser — standalone single-entry export of the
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
