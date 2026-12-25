package stapes

import (
	"cmp"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"reflect"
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
	focusMix                     // the mix beside the list: x puts the keys there, Esc back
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
	Root                                          color.RGB // the root's mark on a white key
}

var defaultPalette = palette{
	Bg: color.RGB{R: 20, G: 20, B: 30}, Fg: color.RGB{R: 200, G: 200, B: 200},
	FocusBg: color.RGB{R: 30, G: 35, B: 45}, CursorBg: color.RGB{R: 66, G: 68, B: 84},
	HeaderBg: color.RGB{R: 44, G: 54, B: 72}, HeaderFg: color.RGB{R: 255, G: 255, B: 255},
	Selected: color.RGB{R: 80, G: 200, B: 80}, Unselected: color.RGB{R: 128, G: 128, B: 128},
	Warning: color.RGB{R: 255, G: 180, B: 60}, Error: color.RGB{R: 255, G: 80, B: 80},
	Border: color.RGB{R: 60, G: 80, B: 100}, HintFg: color.RGB{R: 100, G: 180, B: 200},
	Ivory: color.RGB{R: 225, G: 222, B: 210}, Ebony: color.RGB{R: 34, G: 34, B: 40},
	KeyLine: color.RGB{R: 120, G: 118, B: 110}, Root: color.RGB{R: 170, G: 40, B: 40},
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
	colors   terminal.ColorMode // what the terminal shows of the theme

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
	mixAt      mixRow          // the row of the mix the keys are on, while they are in it
	mixTop     int             // its first row shown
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
	editWas   string // the value the field held as it opened

	promptLabel  string
	promptCommit func(string) // one-shot; consumed by promptKey
	promptBare   bool         // it takes an empty line too, which closes any other
	promptHint   string       // what the row over a prompt says it takes; "" leaves the row to the log

	// asks is the question on the line, askYes what Enter does and askNo what Esc
	// goes back to, nil for the place
	asks          string
	askYes, askNo func()

	logScroll int                 // lines the log is scrolled back by while the command line is open
	wraps     map[string][]string // its lines as wrapped to wrapW cells
	wrapW     int
	logTotal  int // the lines it had as it was drawn last

	keys  keysState
	ed    *editState
	files fileBrowser // the files, Synth's last list
	rv    ripView     // the rip Rip shows, or last showed
	// ripOpen is the keys in that rip, where they are otherwise on the row of
	// rips over it; ripNew is the row's cursor on its plus, past the rips
	ripOpen bool
	ripNew  bool
	// renames are the patterns' of the session, each from and to, for one undone
	renames [][2]string
	// recordOf is the recording each rip's record, or its song, names, read once a line
	recordOf   map[string]string
	wasUnsaved [2]bool                           // each document, by its kind, as the line in hand found it
	sums       map[string]string                 // of the rips' entries, as the verb in hand found them
	still      bool                              // the mix stands stopped and settled
	stood      [audio.MusicSlots]audio.PatternID // the slots it was settled at
	stopAsked  time.Time                         // when the transport was last asked to stop
	putIn      *songPlay                         // the song a key put a pattern in a slot under
	put        [audio.MusicSlots]int             // and the bar the song was to ask next then, by slot
	away       map[string]bool                   // the entries that went with a document a load took the place of
	disks      map[string]diskState              // each file as the session read or wrote it last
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
	busyFrame           []terminal.Cell
	busyW               int
	busyOn              string    // the entry the list was on
	busyNames           []string  // the patterns, songs, sounds and voices there were
	busyText            [2]string // the documents a script found, by their kind
	busyOwed            []string  // and the rips no record held as they stood
	busyRips            map[string]*ripped
	voicesBack          func()            // gives a rip's lines back the voices a compress went without
	forVoice            map[string]bool   // the patterns a load marked for the voice they play on
	marksWas, marksNext []map[string]bool // those before each load, and after each that undo took back
	marked              undoer            // the edit whose marks were kept last
	voicesWas           map[string]string // each rip's voices, by their checksum, as undo found them
	busySong            string            // the checksum of the song a compress found of its name
	busyRip             string
	ripBack             ripPlace
	tapGiven            *tapPass             // the taps a beat's pass was given, until it stands
	refused             map[string]diskState // the earlier session's rips whose record brought nothing back, and the recording it met
	srcWas              string               // what Space played in Rip before the notes were asked for
	asked               string               // the line logged of the last thing a second press was asked of

	quitArmed  bool                   // one warning issued for unsaved-on-quit
	quitAsk    string                 // the question it asked, on the screen until another key
	quitTyped  bool                   // the command line's last line was a quit that asked: another quits
	delArmed   string                 // what Delete was pressed on once; a second press there deletes it
	delAsk     string                 // its question, as quitAsk is
	yank       []yanked               // the tracks y and Y took in the pattern editor, which p pastes
	hintedFill bool                   // slot-2 auto-fill hint shown once
	fillOn     bool                   // auto-fill was turned on
	soloed     int                    // the slot s left alone, from 1; 0 for none
	muteWas    [audio.MusicSlots]bool // the slots muted before it did
	aside      *aside                 // what plays while a long verb has the session
	endedAt    time.Time              // when a verb ended by itself under the question whether to stop it
	made       madeState
	disk       [2]diskState         // the patterns' file and the sounds', as last read or written
	kept       [2]map[string]string // what each document held as its file, or its seeding, last did, by its path, "" the seeding
	help       bool                 // the keys are shown in the place's stead
	helpTop    int                  // their first row shown
	helpMore   int                  // their rows under the last one shown
}

func newTUIApp(s *Session, lb *LogBuffer) *tuiApp {
	a := &tuiApp{
		s: s, log: lb, theme: defaultPalette, dirty: true,
		exp:       tui.NewTreeExpansion(),
		tree:      tui.NewTreeState(10),
		cmdField:  tui.NewTextFieldState(""),
		editField: tui.NewTextFieldState(""),
		songOpen:  map[string]bool{},
		keys:      newKeysState(),
	}
	a.keptNow()
	return a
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

	lb.keep(logLines)
	a := newTUIApp(s, lb)
	a.term, a.colors = term, term.ColorMode()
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
	lost := a.busyUnkept // of a verb that runs on, whose the session is
	if a.busy == "" {
		lost = a.unkept()
	}
	if lost != "" {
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
	a.noteDisk(nil)
	a.keptNow()
	a.markUnapplied(true)
	a.sayLeftOut()
	switch n := len(s.pats.dirty) + len(s.sounds.dirty) + len(s.voices.dirty); n {
	case 0:
	case 1:
		fmt.Fprintln(a.log, "error: 1 entry, marked *, does not sound as its document holds it · v on its row says why")
	default:
		fmt.Fprintf(a.log, "error: %d entries, marked *, do not sound as their documents hold them · v on a row says why\n", n)
	}
	var bad []string // said last, as the cause of what is marked
	for _, f := range []struct{ file, target string }{{s.files.sounds, s.files.soundsTarget}, {s.files.music, s.files.musicTarget}} {
		if f.file != "" && f.target == "" { // adoptOverrides leaves no target to one it refused
			bad = append(bad, f.file)
		}
	}
	switch len(bad) {
	case 0:
	case 1:
		fmt.Fprintf(a.log, "error: %s does not load, so the built-ins stand in its place and no save writes over it; : shows why\n", bad[0])
	default:
		fmt.Fprintf(a.log, "error: %s do not load, so the built-ins stand in their place and no save writes over them; : shows why\n", strings.Join(bad, " and "))
	}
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
	"bench": true, "corpus": true, "render": true, "song": true, "run": true, "notes": true, "rows": true, "truth": true, "agree": true, "wait": true}

// stopVerbs end at their next step when Esc asks and Enter answers, the session
// as they found it or as far as they say; the other long verbs run to their end
var stopVerbs = map[string]bool{"rip": true, "pass": true, "live": true, "run": true, "fit": true, "refine": true, "tune": true,
	"render": true, "song": true, "notes": true, "hear": true, "compress": true, "fits": true}

// ripPlace is where the keys were as a rip started
type ripPlace struct {
	view      view
	rv        ripView
	open, new bool
	files     bool
}

// names are the entries of every document
func (a *tuiApp) names() []string {
	return slices.Concat(a.s.pats.order, a.s.songs.order, a.s.sounds.order, a.s.voices.order)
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
	if odd := a.oddFile(f); odd != "" {
		err := fmt.Errorf("%s is no regular file: a pipe or a device", odd)
		fmt.Fprintf(a.log, "error: %v\n", err)
		return err
	}
	if err := a.overKept(f); err != nil {
		fmt.Fprintf(a.log, "error: %v\n", err)
		return err
	}
	a.wasUnsaved = [2]bool{kindPattern: a.modified(kindPattern), kindSound: a.modified(kindSound)}
	if len(f) > 0 && makeVerbs[f[0]] {
		if a.sums = a.s.ripSums(); f[0] == "compress" && len(f) > 1 {
			a.voicesBack = a.voicesThere(f[1])
		}
	}
	if isLong(f) {
		a.busy, a.busyArgs, a.busySince, a.busyDone, a.busyTold = line, f, time.Now(), make(chan error, 1), false
		a.busyUnkept = a.unkept() // what a close says, the session the verb's from here
		a.busyOn, a.busyNames = a.selName(), a.names()
		if f[0] == "run" || loadsScript(f) {
			a.busyText, a.busyOwed = a.s.docTexts(), a.recordsOwed()
		}
		a.srcWas = a.rv.src
		a.busyRips, a.busySong = maps.Clone(a.s.rips), ""
		if f[0] == "compress" && len(f) > 1 && a.s.songs.has(f[1]) {
			a.busySong = a.s.entrySum(f[1])
		}
		passes := a.s.recordPasses(f)
		a.setAside(f)
		// Rip shows a rip being made, where it comes up when it ends
		if (f[0] == "rip" || f[0] == "live") && len(f) > 2 {
			a.ripBack, a.busyRip = ripPlace{a.view, a.rv, a.ripOpen, a.ripNew, a.files.open}, f[2]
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
			err := Execute(a.s, line)
			if err == nil && len(passes) > 0 { // in the rip's own edit
				a.s.beginLine("pass")
				a.s.passAgain(f[2], passes)
				a.s.endLine()
			}
			done <- err
		}()
		return nil
	}
	put := a.s.asItIs(f)
	var err error
	rips := maps.Clone(a.s.rips)
	if len(f) > 0 && (f[0] == "load" || f[0] == "builtin") {
		was, names, unsaved, owed := a.s.docTexts(), a.names(), a.wasUnsaved, a.recordsOwed()
		a.andSlots(false, func() { err = Execute(a.s, line) })
		a.wasUnsaved = unsaved // which the lines that cleared a slot set for themselves
		now := a.s.docTexts()
		lost := unsaved[kindPattern] && was[kindPattern] != now[kindPattern] || unsaved[kindSound] && was[kindSound] != now[kindSound]
		a.noteAway(names)
		if err == nil && was[kindPattern] != now[kindPattern] {
			gone := a.letGo(rips)
			lost = lost || slices.ContainsFunc(owed, func(n string) bool { return slices.Contains(gone, n) || !a.s.ripHere(n) })
		}
		gone := slices.ContainsFunc(names, func(n string) bool { return !slices.Contains(a.names(), n) })
		said, _, _ := a.log.newest()
		if err == nil && f[0] == "load" && len(f) > 1 && (f[1] == kindWords[kindSound] || was[kindSound] != now[kindSound]) {
			a.sayLeftOut()
		}
		switch {
		case err != nil:
		case lost:
			fmt.Fprintf(a.log, "^Z brings back what was not saved · %s\n", said)
		case gone && f[0] == "builtin":
			fmt.Fprintf(a.log, "^Z brings back what they took the place of · %s\n", said)
		}
	} else if len(f) > 0 && (f[0] == "undo" || f[0] == "redo") {
		was := map[string]string{}
		for _, n := range a.s.voices.order {
			was[n] = a.s.entrySum(n)
		}
		a.voicesWas = map[string]string{}
		for name := range a.s.rips {
			a.voicesWas[name] = a.s.voicesSum(name)
		}
		n, _ := editCount(f[0], f[1:])
		loads := a.stepMarks(f[0], n)
		a.andSlots(true, func() {
			err = Execute(a.s, line)
			if h := &a.s.hist; len(h.edits) > 0 {
				a.marked = h.edits[len(h.edits)-1].docs[0]
			}
			for _, n := range a.s.pats.order { // on a voice of another document's again
				if loads && slices.ContainsFunc(a.s.pats.byName[n].Track, func(t audio.TrackDef) bool { sum, had := was[t.Instr]; return had && sum != a.s.entrySum(t.Instr) }) {
					a.forVoice[n] = true
				}
			}
			a.markUnapplied(false) // so that a slot given what came back applies it
		})
	} else if len(f) > 0 && f[0] == "merge" {
		was := map[string]string{}
		for _, n := range a.names() {
			was[n] = a.s.entrySum(n)
		}
		err = Execute(a.s, line)
		came := slices.DeleteFunc(a.names(), func(n string) bool { sum, had := was[n]; return had && sum == a.s.entrySum(n) })
		over := slices.DeleteFunc(slices.Clone(came), func(n string) bool { _, had := was[n]; return !had })
		if err == nil {
			a.s.closeEdit(true)                                       // whose undo gives back a rip it takes the place of
			maps.DeleteFunc(rips, func(name string, _ *ripped) bool { // one it brings nothing of stands
				return !slices.ContainsFunc(came, func(n string) bool { return (a.s.pats.has(n) || a.s.songs.has(n)) && (n == name || ripsOwn(name, n)) })
			})
			a.letGo(rips)
		}
		if said, _, _ := a.log.newest(); err == nil && len(over) > 0 {
			fmt.Fprintf(a.log, "%s · in the place of your %s, which ^Z brings back\n", said, listOf(over, 2))
		}
	} else {
		song, slots := a.s.song, a.slots()
		if err = Execute(a.s, line); song != nil && a.s.song == nil { // its next bar's go with it, what a key asked for stays
			a.settleSlots(slots)
		}
	}
	said, _, _ := a.log.newest()
	switch {
	case errors.Is(err, ErrQuit):
		a.requestQuit()
	case err != nil:
		put()
		fmt.Fprintf(a.log, "error: %v\n", err)
	case strings.HasPrefix(said, "ignored: ") || strings.HasPrefix(said, "expected error: "): // of a line opened with - or !
		put()
	}
	if len(f) > 0 {
		a.settled(f, err)
		if f[0] == "undo" || f[0] == "redo" {
			a.followRips(rips)
			if n := a.rv.name; rips[n] != nil && a.s.rips[n] == nil && a.s.ripHere(n) { // its row says what brings the other back
				a.ripOpen = false
			}
		}
	}
	return err
}

// oddFile is the file a line reads or writes that is a pipe or a device, "" for none:
// opening one may wait for good, and no key ends that
func (a *tuiApp) oddFile(f []string) string {
	if len(f) < 2 || !slices.Contains([]string{"load", "merge", "run", "rip", "live", "play", "truth", "save", "write", "export", "render", "song", "notes"}, f[0]) {
		return ""
	}
	for _, w := range f[1:] {
		if info, err := os.Stat(a.s.path(w)); err == nil && !info.Mode().IsRegular() && !info.IsDir() {
			return w
		}
	}
	return ""
}

// sameFile is whether two paths, written in any way, are of one file
func (a *tuiApp) sameFile(x, y string) bool {
	if x == "" || y == "" || x == y {
		return x != "" && x == y
	}
	x, _ = filepath.Abs(a.s.path(x))
	y, _ = filepath.Abs(a.s.path(y)) // one gone is known by its path
	at, err := os.Stat(x)
	of, err2 := os.Stat(y)
	return x == y || err == nil && err2 == nil && os.SameFile(at, of)
}

// overKept refuses a line that would write over what it cannot mean to: what a rip was
// read from, a recording or a score by a document, and a document's own file by one
// entry of it or by the other document
func (a *tuiApp) overKept(f []string) error {
	if len(f) < 2 || !slices.Contains([]string{"save", "write", "song", "notes", "render", "export"}, f[0]) {
		return nil
	}
	for _, w := range f[1:] {
		if of := a.rippedFrom(w); of != "" {
			return fmt.Errorf("%s is what %s was ripped from: name another", filepath.Base(w), of)
		}
	}
	file := f[len(f)-1]
	wav, own := strings.EqualFold(filepath.Ext(file), ".wav"), ""
	if f[0] != "write" && f[0] != "save" { // a sound or notes
		if i := slices.IndexFunc(f[1:], func(w string) bool { return a.sameFile(w, a.s.pats.src) || a.sameFile(w, a.s.sounds.src) }); i >= 0 {
			return fmt.Errorf("%s is a document's own file: name another", filepath.Base(f[i+1]))
		}
	}
	switch {
	case f[0] == "save" && len(f) == 2: // where its document came from
		if file = a.s.pats.src; f[1] == kindWords[kindSound] {
			file = a.s.sounds.src
		}
	case len(f) < 3:
		return nil
	case f[0] == "write" || f[0] == "save" && f[1] == kindWords[kindSound]:
		own = a.s.pats.src
	case f[0] == "save":
		own = a.s.sounds.src
	default:
		return nil
	}
	switch {
	case a.inBank(file):
		return fmt.Errorf("%s is vif's bank, which no save lands in", filepath.Dir(file))
	case a.sameFile(file, own) || f[0] == "write" && a.sameFile(file, a.s.sounds.src):
		return fmt.Errorf("%s is a document's own file, which ^S saves whole: name another", filepath.Base(file))
	case !fileThere(a.s.path(file)):
	case wav || isMIDI(file) && f[0] == "save":
		return fmt.Errorf("%s is a recording or a score, and %s would write a document over it: name a .toml", filepath.Base(file), f[0])
	}
	return nil
}

// asItIs puts the entry a set or an add is of back as it is now: one refused on its
// value has by then made the tables its path goes through, which nothing says
func (s *Session) asItIs(f []string) (put func()) {
	put = func() {}
	if len(f) < 2 || f[0] != "set" && f[0] != "add" {
		return put
	}
	name, _, _ := strings.Cut(f[1], ".")
	root, _, err := s.docRoot(name)
	if err != nil {
		return put
	}
	v := reflect.ValueOf(root).Elem()
	was := deepCopy(v)
	return func() { v.Set(was) }
}

// settled brings what the screen goes by into step with the session after a line:
// what undo or redo gave back and the registry holds otherwise marked unapplied, how
// the documents' files stand, and whether each holds its document
func (a *tuiApp) settled(f []string, err error) {
	switch {
	case f[0] == "builtin" || f[0] == "merge":
		a.markUnapplied(true)
	case f[0] == "mv" && len(f) == 3 && !a.s.has(f[1]) && a.s.has(f[2]):
		if a.renames = append(a.renames, [2]string{f[1], f[2]}); a.s.pats.has(f[2]) {
			a.renamed(f[1], f[2])
		}
		if by := a.stillNamed(f[1]); len(by) > 0 {
			fmt.Fprintf(a.log, "%s still %s %s, which a rename does not reach · ^Z takes it back\n", listOf(by, 2), map[bool]string{true: "names", false: "name"}[len(by) == 1], f[1])
		}
	case f[0] == "fill" && len(f) == 2:
		a.fillOn = f[1] == "on"
	case f[0] == "compress" && len(f) > 1:
		a.songStands(f[1])
	case f[0] == "live" && err == nil && len(f) > 2 && a.s.rips[f[2]] != nil: // which hears its channels mixed
		if _, n, _, err := wavForm(a.s.path(f[1])); err == nil {
			a.s.rips[f[2]].channels = n
		}
	case f[0] == "run" && len(f) > 1 || loadsScript(f):
		a.scriptRips(f[1])
	case f[0] == "load" && err == nil:
		a.markUnapplied(true)
	case f[0] == "load": // which may have changed some of it
		a.pushMarks()
	case (f[0] == "music" || f[0] == "hear") && len(f) > 1 && (f[1] == "stop" || f[1] == "reset"):
		a.stopAsked = time.Now()
	case f[0] == "slot" && err == nil && len(f) > 2 && a.s.song != nil:
		if p := a.s.song; a.putIn != p {
			a.putIn, a.put = p, [audio.MusicSlots]int{}
		}
		slot, _ := parseSlot(f[1])
		a.put[slot] = a.putIn.next
	}
	if a.voicesBack != nil {
		a.voicesBack()
		a.voicesBack = nil
	}
	if f[0] == "undo" || f[0] == "redo" || makeVerbs[f[0]] {
		a.noteMade(f, err != nil)
		a.rv.lanesOf = nil // laid out again: a pass may leave the rip as it was and settle a doubt
	}
	switch {
	case f[0] == "reopen" && len(f) == 2 && a.s.rips[f[1]] != nil:
		a.noteReopened(f[1])
	case f[0] == "save":
		a.noteEdited(len(f) < 2 || f[1] != kindWords[kindSound]) // the patterns' save keeps the records
	}
	a.noteDocs()
	a.unstar()
	a.recordOf = nil // a line may write a record, or what one is known by
	maps.DeleteFunc(a.away, func(n string, _ bool) bool { return a.s.has(n) })
	if keepVerbs[f[0]] || f[0] == "run" || f[0] == "records" { // which may leave a record what it was refused for
		clear(a.refused)
	}
	a.noteDisk(f)
	if keepVerbs[f[0]] || isLong(f) {
		a.noteKept(f[0])
	}
	if a.files.open { // which a line may have written into
		a.files.reload()
	}
}

// unstar takes the mark a load gave a pattern for its voice off once that is applied
func (a *tuiApp) unstar() {
	maps.DeleteFunc(a.forVoice, func(n string, _ bool) bool {
		if a.s.pats.has(n) && !a.s.onUnapplied(n) && a.s.registryHolds(n) {
			delete(a.s.pats.dirty, n)
		}
		return !a.s.pats.isDirty(n)
	})
}

// brings is whether an edit's verbs bring entries in from a file or the built-ins
func brings(verbs []string) bool {
	return slices.ContainsFunc(verbs, func(v string) bool { return v == "load" || v == "merge" || v == "builtin" || v == "run" })
}

// pushMarks keeps the marks as they stood before the edit just made, where that brought
// entries in, for undo to give back
func (a *tuiApp) pushMarks() {
	if a.forVoice == nil {
		a.forVoice = map[string]bool{}
	}
	h := &a.s.hist
	if len(h.edits) == 0 {
		return
	}
	if e := h.edits[len(h.edits)-1]; brings(e.verbs) && e.docs[0] != a.marked {
		a.marked = e.docs[0]
		a.marksWas, a.marksNext = append(a.marksWas, maps.Clone(a.forVoice)), nil
	}
}

// stepMarks gives back the marks as they stood before or after the edits that undo or
// redo, as verb says, steps over next, n of them, and says whether any brought entries in
func (a *tuiApp) stepMarks(verb string, n int) (loads bool) {
	h, next := &a.s.hist, [][]string{}
	edits, from, to := h.edits, &a.marksWas, &a.marksNext
	if verb == "redo" {
		edits, from, to = h.redos, to, from
	} else if h.open && a.s.making() {
		next = append(next, h.verbs)
	}
	for _, e := range slices.Backward(edits) {
		next = append(next, e.verbs)
	}
	for _, verbs := range next[:min(n, len(next))] {
		if k := len(*from) - 1; brings(verbs) && k >= 0 {
			*to = append(*to, a.forVoice)
			a.forVoice, *from, loads = maps.Clone((*from)[k]), (*from)[:k], true
		}
	}
	return loads
}

// onUnapplied is whether a pattern plays on a voice whose edit is not applied
func (s *Session) onUnapplied(n string) bool {
	return slices.ContainsFunc(s.pats.byName[n].Track, func(t audio.TrackDef) bool { return s.voices.isDirty(t.Instr) })
}

// registryHolds is whether a pattern sounds as its document holds it
func (s *Session) registryHolds(n string) bool {
	id := audio.PatternIDByName(n)
	p := audio.GetPattern(id)
	byHand := func(d *audio.PatternDef) *audio.PatternDef {
		if made, err := d.Pattern(); err == nil { // as the registry writes it, a meter of 4/4 left out
			d = made.Def()
		}
		if id == audio.PatternMelodyGen && len(d.Track) > 0 { // its last track the sequencer writes, bar by bar
			d = clonePatternDef(d)
			d.Track[len(d.Track)-1].Event = nil
		}
		return d
	}
	return p != nil && sameCanonical(audio.MarshalPatternDefs, byHand(s.pats.byName[n]), byHand(p.Def()))
}

// renamed keeps a pattern in the slot it plays in under its new name, where it would
// play on under one no list holds, and the one in hand in hand, a take being recorded
// with it
func (a *tuiApp) renamed(from, to string) {
	said, _, _ := a.log.newest()
	if a.ed != nil && a.ed.name == from {
		a.ed.name = to
	}
	if a.fresh == from {
		a.fresh = to
	}
	if l := a.keys.lent; l != nil && l.held == from {
		l.held = to
	}
	if a.slotOf(from) < 0 {
		return
	}
	a.s.closeEdit(true) // undo names the rename, and no slot
	at := ""            // a mix that stands stopped stays so
	if a.musicOn() {
		at = " 250 q"
	}
	id := audio.PatternIDByName(from)
	for slot, held := range a.slots() { // a line may have put it in two
		if held == id {
			a.exec(fmt.Sprintf("slot %d %s%s", slot, to, at))
		}
	}
	fmt.Fprintln(a.log, said) // what the line or the undo did is the last word
}

// stillNamed are the songs and the patterns that name an entry to play it
func (a *tuiApp) stillNamed(n string) []string {
	var by []string
	for _, d := range a.s.songs.all() {
		in := slices.Contains(slices.Collect(maps.Values(d.Kit)), n)
		for i := range d.Bars {
			in = in || slices.Contains(d.Patterns(i), n)
		}
		if in {
			by = append(by, d.Name)
		}
	}
	for _, d := range a.s.pats.all() {
		if slices.ContainsFunc(d.Track, func(t audio.TrackDef) bool { return t.Instr == n }) {
			by = append(by, d.Name)
		}
	}
	return by
}

// keepVerbs change a document, or what its file holds, past the mark an edit leaves:
// an entry put back from the registry, a seeding, a load or an undone edit
var keepVerbs = map[string]bool{"save": true, "load": true, "merge": true, "builtin": true, "revert": true, "undo": true, "redo": true}

// keptNow takes each document as it stands for what its file, or its seeding, holds
func (a *tuiApp) keptNow() {
	s := a.s
	a.kept = [2]map[string]string{kindPattern: {s.pats.src: s.docText(kindPattern)}, kindSound: {s.sounds.src: s.docText(kindSound)}}
}

// noteKept sets whether each document is unsaved by what its file holds, or its
// seeding held where none does: a voice a rip registered, or an entry reverted, no
// edit marked, and an edit undone leaves nothing to save
func (a *tuiApp) noteKept(verb string) {
	for i := range a.kept {
		now, src, edited := a.s.docText(i), a.s.pats.src, a.s.patsModified()
		if i == kindSound {
			src, edited = a.s.sounds.src, a.s.soundsModified()
		}
		was, seen := a.kept[i][src]
		if verb == "undo" || verb == "redo" { // the file may have been written since
			seen = seen && (src == "" || a.disks[src] == diskOf(src))
		}
		held := seen && now == was || src != "" && now == a.s.fileText(i, src) || src == "" && verb == "builtin" && !a.wasUnsaved[i] ||
			verb == "save" && !edited // whose file holds an entry that will not load too
		if held {
			a.kept[i][src] = now
		}
		if i == kindSound {
			a.s.sounds.modified, a.s.voices.modified = !held, false
		} else {
			a.s.pats.modified, a.s.songs.modified = !held, false
		}
	}
}

// docTexts is docText of both documents, by their kind
func (s *Session) docTexts() [2]string {
	return [2]string{kindPattern: s.docText(kindPattern), kindSound: s.docText(kindSound)}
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

// markUnapplied marks each entry the registry holds otherwise than its document, which
// an edit that applied what it wrote leaves so once it is undone, and no other; after a
// load a pattern on a voice so marked too, which plays on the one applied, till that is
func (a *tuiApp) markUnapplied(loaded bool) {
	s := a.s
	mark := func(dirty map[string]bool, n string, same bool) {
		if delete(dirty, n); !same {
			dirty[n] = true
		}
	}
	for _, n := range s.sounds.order {
		d := audio.SoundDefByName(n)
		mark(s.sounds.dirty, n, d != nil && sameCanonical(audio.MarshalSounds, s.sounds.byName[n], d))
	}
	for _, n := range s.voices.order {
		d := audio.VoiceDefByName(n)
		mark(s.voices.dirty, n, d != nil && sameCanonical(audio.MarshalVoices, s.voices.byName[n], d))
	}
	if loaded {
		a.pushMarks()
		a.forVoice = map[string]bool{}
	}
	for _, n := range s.pats.order {
		same, on := s.registryHolds(n), s.onUnapplied(n)
		if loaded && same && on {
			a.forVoice[n] = true
		}
		mark(s.pats.dirty, n, same && !(on && a.forVoice[n]))
	}
}

// requestQuit guards a running verb and unsaved work once, then quits, for Ctrl+Q
// and :quit alike. The question it asks stays on the screen until another key.
func (a *tuiApp) requestQuit() {
	save := func(what string) string { // a line, a question and the help keep ^S for themselves
		if a.mode == modeNormal && !a.help {
			return " · ^S " + what
		}
		return ""
	}
	switch {
	case a.quitArmed:
		a.quit = true
	case a.busy != "":
		verb, lost := a.busyArgs[0], ""
		a.quitArmed, a.quitAsk = true, verb+" still runs: ^Q again cuts it short and quits"
		if a.busyUnkept != "" {
			lost = ", and leaves unwritten " + a.busyUnkept
			a.quitAsk = verb + " runs, work is unsaved: ^Q again quits and loses both · unwritten: " + a.busyUnkept
		}
		a.quitAsk += " · any other key lets it run"
		a.logAsk("%s is still running: quit again cuts it short where it is%s", verb, lost)
	case a.keys.rec && len(a.keys.take) > 0:
		also := a.alsoLost()
		if un := a.unsaved(); len(un) > 0 {
			also = ", unsaved " + strings.Join(un, " and ") + also
		}
		take := plural(len(a.keys.take), "note") + " of a take"
		a.quitArmed, a.quitAsk = true, "^Q again quits without "+take+also+" · enter writes the take · any other key goes on"
		a.logAsk("%s being recorded: enter writes it into %s; quit again to drop it%s", take, a.ed.name, also)
	case (a.s.soundsModified() || a.s.patsModified()) && a.alsoLost() != "":
		lost := "unsaved " + strings.Join(a.unsaved(), " and ") + a.alsoLost()
		a.quitArmed, a.quitAsk = true, "^Q again quits without "+lost+save("saves them")+" · any other key stays"
		a.logAsk("%s — ^S saves; quit again to discard", lost)
	case a.s.soundsModified() || a.s.patsModified():
		a.quitArmed, a.quitAsk = true, "unsaved "+strings.Join(a.unsaved(), " and ")+": ^Q again quits without them"+save("saves them")+" · any other key stays"
		a.logAsk("unsaved changes in %s — ^S saves to provenance (:save sound|pattern <file> picks a path); quit again to discard", a.s.unsavedWords())
	case len(a.recordsOwed()) > 0: // a pass that moved no note, a recording ripped again from where it is now
		a.quitArmed, a.quitAsk = true, "^Q again quits without the record of "+listOf(a.recordsOwed(), 2)+save("keeps it")+" · any other key stays"
	case a.fileGone() != "":
		a.quitArmed, a.quitAsk = true, "^Q again quits without "+a.fileGone()+", on no disk now"+save("writes it again")+" · any other key stays"
	default:
		a.quit = true
	}
}

// alsoLost is what a quit loses beside the documents not saved and a take: the records
// their save does not keep, a document whose file is gone
func (a *tuiApp) alsoLost() string {
	out := ""
	if owed := a.recordsOwed(); len(owed) > 0 && !a.s.patsModified() { // else the patterns' save keeps them
		out += ", the record of " + listOf(owed, 2)
	}
	if gone := a.fileGone(); gone != "" {
		out += ", " + gone + " on no disk"
	}
	return out
}

// modified is whether a document has work no file holds, by its kind
func (a *tuiApp) modified(kind int) bool {
	if kind == kindSound {
		return a.s.soundsModified()
	}
	return a.s.patsModified()
}

// fileGone is the file of a document with nothing else to save that is there no more, ""
// for none: what it held is in the session alone
func (a *tuiApp) fileGone() string {
	for i, src := range []string{a.s.pats.src, a.s.sounds.src} {
		if _, err := os.Stat(src); src != "" && errors.Is(err, fs.ErrNotExist) && !a.modified(i) {
			return filepath.Base(src)
		}
	}
	return ""
}

// logAsk logs what a first press asks, which the row says for as long as it is asked and
// no longer
func (a *tuiApp) logAsk(format string, args ...any) {
	fmt.Fprintf(a.log, format+"\n", args...)
	a.asked, _, _ = a.log.newest()
}

// unkept is what a close would leave unwritten, "" for nothing: as the session says
// it, but for rips whose record is kept and brings them back
func (a *tuiApp) unkept() string {
	lost := a.s.Unkept()
	i := strings.Index(lost, "what rip heard of ")
	if i < 0 || len(a.recordsOwed()) > 0 {
		return lost
	}
	for name := range a.s.rips {
		if !a.s.hasRipRecord(name) {
			return lost
		}
	}
	return strings.TrimSuffix(lost[:i], "; ")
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
// goes back to no, the line it came from, and no other key answers it. What is asked
// may quote an error of several lines.
func (a *tuiApp) ask(question string, yes, no func()) {
	a.mode, a.asks, a.askYes, a.askNo = modeAsk, strings.ReplaceAll(question, "\n", " · "), yes, no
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
	filed := func(src string) bool { return src != "" && !a.inBank(src) }
	if filed(a.s.sounds.src) && !filed(a.s.pats.src) { // the prompt last, which esc ends
		a.saveInTurn("sound", "pattern")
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
	return errors.Is(err, fs.ErrNotExist) || kind == "pattern" && len(a.recordsOwed()) > 0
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
			a.ask(filepath.Base(src)+" changed on disk since it was read · enter writes over it · esc leaves it", func() { save("save " + kind) }, rest)
		default:
			save("save " + kind)
		}
	})
}

// leftOut is why the sound document's file holds what no load takes, which takes the
// rest; "" for one that loads whole
func (s *Session) leftOut() string {
	src := s.sounds.src
	if src == "" {
		return ""
	}
	f, err := audio.LoadSoundsFS(os.DirFS(filepath.Dir(src)), filepath.Base(src))
	if f == nil || err == nil {
		return ""
	}
	return strings.ReplaceAll(err.Error(), "\n", " · ")
}

// sayLeftOut says after a load what the file holds that is not in the lists
func (a *tuiApp) sayLeftOut() {
	if why := a.s.leftOut(); why != "" {
		fmt.Fprintf(a.log, "error: %s holds what did not load: %s\n", filepath.Base(a.s.sounds.src), why)
	}
}

// askInvalid goes on to a save of the kind at once, or asks first where the sound
// document holds what no load takes, which would be gone from it the next time
func (a *tuiApp) askInvalid(kind string, save func()) {
	var bad []string
	if kind == "sound" {
		if why := a.s.leftOut(); why != "" {
			a.ask(filepath.Base(a.s.sounds.src)+" holds what did not load, and a save drops it · enter saves all the same · esc goes back · "+why, save, nil)
			return
		}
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
	do := " does not validate, and a load leaves it out"
	if len(bad) > 1 {
		do = " do not validate, and a load leaves them out"
	}
	a.ask(listOf(bad, 2)+do+" · enter saves all the same · esc goes back, v says why", save, nil)
}

// promptSavePath asks for the path a document is written to, a name with no ending a
// .toml, in dir where one is given, and asks again before it writes over a file but
// own, the document's. A name of another ending than ends holds, what a rip was read
// from, a document's file and one in vif's bank are refused, the line open again on it.
func (a *tuiApp) promptSavePath(label, dir, path, own string, ends []string, save func(file string)) {
	again := func(path string) { a.promptSavePath(label, dir, path, own, ends, save) }
	a.openPrompt(label, path, func(typed string) {
		file := homePath(typed)
		if !filepath.IsAbs(file) {
			file = filepath.Join(dir, file)
		}
		info, err := os.Stat(a.s.path(file))
		folder := strings.HasSuffix(typed, "/") || err == nil && info.IsDir() // a name still to be typed after it
		if filepath.Ext(file) == "" {
			file += ends[0]
		}
		switch ext := strings.ToLower(filepath.Ext(file)); {
		case folder:
			fmt.Fprintf(a.log, "error: %s is a folder: type the file's name after it\n", typed)
			again(typed)
		case filepath.Base(file) == ext:
			fmt.Fprintf(a.log, "error: %s names no file: type its name before the %s\n", typed, ext)
			again(typed)
		case !slices.Contains(ends, ext):
			fmt.Fprintf(a.log, "error: %s: want a name ending in %s\n", filepath.Base(file), strings.Join(ends, " or "))
			again(typed)
		case a.inBank(file):
			fmt.Fprintf(a.log, "error: %s is vif's bank, which no save lands in\n", filepath.Dir(file))
			again(typed)
		case a.rippedFrom(file) != "":
			fmt.Fprintf(a.log, "error: %s is what %s was ripped from: name it otherwise\n", filepath.Base(file), a.rippedFrom(file))
			again(typed)
		case !a.sameFile(file, own) && (a.sameFile(file, a.s.pats.src) || a.sameFile(file, a.s.sounds.src)): // one entry of it would be all it held
			fmt.Fprintf(a.log, "error: %s is a document's own file, which ^S saves whole: name another\n", filepath.Base(file))
			again(typed)
		case a.sameFile(file, own):
			save(file)
		default:
			a.overFile(file, func() { save(file) }, func() { again(typed) })
		}
	})
}

// inBank is whether a file is in a folder vif's bank is read from
func (a *tuiApp) inBank(file string) bool {
	return file != "" && slices.ContainsFunc(a.s.files.bankDirs, func(dir string) bool { return a.sameFile(dir, filepath.Dir(file)) })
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
	if a.disks == nil {
		a.disks = map[string]diskState{}
	}
	for i, src := range []string{a.s.pats.src, a.s.sounds.src} {
		read := len(f) == 0 || f[0] == "save" && f[min(1, len(f)-1)] == kindWords[i]
		switch f0 := append(f, "")[0]; {
		case f0 == "run" || loadsScript(f): // which may have done either
			read = src != "" && a.s.docText(i) == a.s.fileText(i, src) || a.saidSince("wrote "+src)
		case f0 == "load" && len(f) > 1:
			abs, _ := filepath.Abs(a.s.path(f[len(f)-1]))
			read = abs == src
		}
		was, known := a.disks[src] // an undone load gives the document of another back
		if read || !known {
			was = diskOf(src)
		}
		a.disk[i], a.disks[src] = was, was
	}
}

// saidSince is whether a line the last command printed opens with words
func (a *tuiApp) saidSince(words string) bool {
	for _, l := range slices.Backward(a.log.Lines()) {
		if strings.HasPrefix(l, "> ") {
			return false
		}
		if strings.HasPrefix(l, words) {
			return true
		}
	}
	return false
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
	a.askName("new pattern of "+plural(len(a.yank), "yanked track")+": ", "", func(dst string) error {
		err := a.exec("cp " + src + " " + dst)
		if err == nil {
			a.cursorTo(dst)
		}
		return err
	})
}

// askName asks on the line for a new entry's name, and asks again on what was typed
// where the command line cannot say it, another entry has it, or make fails
func (a *tuiApp) askName(label, offer string, make func(name string) error) {
	a.openPrompt(label, offer, func(name string) {
		err := badName(name)
		switch {
		case err != nil:
		case !slices.Equal(splitArgs(name), []string{name}):
			err = fmt.Errorf("%s: a command's line reads the \" in it as its own", name)
		case name == "all" || name == "-":
			err = fmt.Errorf("%q names no entry: to a command it is every one, or none", name)
		case a.s.has(name):
			err = fmt.Errorf("%q: already exists", name)
		default:
			if make(name) != nil { // said by the command that failed
				a.askName(label, name, make)
			}
			return
		}
		fmt.Fprintf(a.log, "error: %v\n", err)
		a.askName(label, name, make)
	})
}

// promptMix: '+' in the list — pull the selection's tracks/layers into a
// named destination. cp's direction (selection = src) for consistency. A pattern's
// go track by track, as a paste's do, so that the two meet at one length.
func (a *tuiApp) promptMix() {
	src, ok := a.addressableSel()
	if !ok {
		return
	}
	from := src
	if d, ok := a.s.pats.get(src); ok && a.kind == kindPattern {
		if len(d.Track) == 0 {
			fmt.Fprintf(a.log, "%s has no track to mix into another\n", src)
			return
		}
		paths := make([]string, len(d.Track))
		for i := range d.Track {
			paths[i] = fmt.Sprintf("%s.track.%d", src, i)
		}
		from = strings.Join(paths, " ")
	}
	var into func(offer string)
	into = func(offer string) {
		a.openPrompt("mix "+src+" into: ", offer, func(dst string) {
			switch d, ok := a.s.pats.get(dst); {
			case ok && a.kind == kindPattern && dst != src && a.fullOf(d, strings.Count(from, " ")+1):
			case a.exec("mix "+from+" "+quotePath(dst)) == nil:
				a.cursorTo(dst) // land on the combined entry
				return
			}
			into(dst)
		})
	}
	into("")
}

func (a *tuiApp) handle(ev terminal.Event) {
	switch ev.Type {
	case terminal.EventResize:
		a.w, a.h = ev.Width, ev.Height
		a.dirty = true
		return
	case terminal.EventClosed:
		a.quit = true                   // signal path: must exit so the deferred Fini runs
		if a.keys.rec && a.busy == "" { // into its pattern, which what is unwritten names
			a.finishRecording()
		}
		return
	case terminal.EventError:
		// The reader has stopped for good: a hung-up terminal reads EOF, a
		// failed read its error. No key can come after it, so the screen closes
		// as on EventClosed, rather than ticking on with no one to answer.
		fmt.Fprintf(a.log, "input ended (%v): the screen closes\n", ev.Err)
		if a.quit = true; a.keys.rec && a.busy == "" {
			a.finishRecording()
		}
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
		a.quitArmed, a.delArmed, a.rv.armed = false, "", ""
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
	// Any other real key withdraws a pending confirm; Delete must survive this
	// to be its own second press
	a.quitArmed = false
	if !isDelete(ev) {
		a.delArmed = ""
	}
	if ended := a.endedAt; !ended.IsZero() {
		a.endedAt = time.Time{}
		if time.Since(ended) < answerLate && (ev.Key == terminal.KeyEnter || ev.Key == terminal.KeyEscape) {
			return // the answer to a question its verb's end took away
		}
	}
	if a.help {
		a.helpKey(ev)
		return
	}

	if a.mode == modeNormal && ev.Rune != ':' { // a quit typed twice may have the line put away between
		a.quitTyped = false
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

// answerLate is how long after a verb ended by itself Enter or Esc still answers the
// question whether to stop it, and not the place that is back
const answerLate = time.Second

// helpKey moves through the keys shown in the place's stead; a key that moves
// nothing takes them down
func (a *tuiApp) helpKey(ev terminal.Event) {
	r := rune(0)
	if ev.Key == terminal.KeyRune {
		r = ev.Rune
	}
	page := max(a.h-footH-2, 1)
	switch {
	case ev.Key == terminal.KeyDown || r == 'j':
		a.helpTop++
	case ev.Key == terminal.KeyUp || r == 'k':
		a.helpTop--
	case ev.Key == terminal.KeyPageDown || r == ' ':
		a.helpTop += page
	case ev.Key == terminal.KeyPageUp:
		a.helpTop -= page
	case ev.Key == terminal.KeyHome || r == 'g':
		a.helpTop = 0
	case ev.Key == terminal.KeyEnd || r == 'G':
		a.helpTop += a.helpMore
	default:
		a.help, a.helpTop = false, 0
	}
	a.helpTop = max(a.helpTop, 0) // held to its last row as it is drawn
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
		if to := min(max(a.s.bpm+d, audio.MinBPM), audio.MaxBPM); to != a.s.bpm {
			a.exec(fmt.Sprintf("bpm %d", to))
		} else {
			fmt.Fprintf(a.log, "%d bpm is as far as the transport goes: %d to %d\n", to, audio.MinBPM, audio.MaxBPM)
		}
	default:
		return false
	}
	return true
}

// undoKey is ^Z and ^Y, wherever Synth's keys are: the last edit taken back, and
// the last one taken made again. The pattern in hand and the cursors are fitted
// to what is left, which may lack what they stood on.
func (a *tuiApp) undoKey(ev terminal.Event) bool {
	on, was, before := a.selName(), a.edPat(), a.names()
	if was != nil {
		was = clonePatternDef(was)
	}
	if !a.undoes(ev) {
		return false
	}
	a.refit(on, before)
	a.gridFollow(was)
	return true
}

// refit brings the pattern in hand, the list's cursor and the fields into step with
// what a line left of the documents, on being the entry the list was on before it.
// The fields stay on their entry, which the list may have moved under the cursor,
// and the keys leave the fields of one that is gone.
func (a *tuiApp) refit(on string, before []string) {
	a.editClamp()
	c := &a.listCursor[a.kind]
	*c = min(max(*c, 0), max(len(a.listRows())-1, 0))
	if a.focus == focusFields && a.selName() != on && !a.cursorTo(on) && !a.cursorTo(a.otherName(on, before)) {
		a.focus, a.fresh = focusMain, ""
	}
}

// noteRenames notes what a script renamed of the patterns named before it: one gone that
// another now stands for, as the registry holds it but for the name
func (a *tuiApp) noteRenames(before []string) {
	for _, n := range before {
		id := audio.PatternIDByName(n)
		p := audio.GetPattern(id)
		if id == audio.PatternSilence || p == nil || a.s.has(n) {
			continue
		}
		d := clonePatternDef(p.Def())
		for _, to := range a.s.pats.order {
			if d.Name = to; !slices.Contains(before, to) && sameCanonical(audio.MarshalPatternDefs, a.s.pats.byName[to], d) {
				a.renames = append(a.renames, [2]string{n, to})
				break
			}
		}
	}
}

// otherName is what a rename, or one taken back or made again, left an entry that is gone
// under, none of those there before; "" for none
func (a *tuiApp) otherName(n string, before []string) string {
	if a.s.has(n) {
		return ""
	}
	met := []string{n}
	for k := 0; k < len(met); k++ { // through each name it had
		for _, r := range slices.Backward(a.renames) {
			for i := range r {
				switch to := r[1-i]; {
				case r[i] != met[k] || slices.Contains(met, to):
				case a.s.has(to) && !slices.Contains(before, to):
					return to
				case !a.s.has(to):
					met = append(met, to)
				}
			}
		}
	}
	return ""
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
	on, before := a.selName(), a.names()
	a.exec(verb)
	a.refit(on, before) // in Rip too, over which Synth keeps its place
	return true
}

// andSlots runs what may take patterns from the document and clears the slots of
// those it does, as no row of the list would be left to take them out of the mix by
func (a *tuiApp) andSlots(undone bool, run func()) {
	names := slices.Clone(a.s.pats.order)
	run()
	a.s.closeEdit(true) // undo gives back the documents, and no slot
	a.outOfMix(names, undone)
}

// outOfMix takes out of the mix the patterns gone from the document since it held names,
// but where an undo or a redo gave one back under another
func (a *tuiApp) outOfMix(names []string, undone bool) {
	said, _, _ := a.log.newest()
	other := func(n string) string { // the name a rename taken back, or made again, gave it, "" for none
		if to := a.otherName(n, names); undone && a.s.pats.has(to) {
			return to
		}
		return ""
	}
	if ed := a.ed; ed != nil && !a.s.pats.has(ed.name) && other(ed.name) != "" {
		a.renamed(ed.name, other(ed.name))
	}
	var out []string
	if p := a.s.song; p != nil { // which ends where the document lacks a pattern of its, and what a key put stays
		gone := func(id audio.PatternID) bool {
			n := patName(id)
			return slices.Contains(names, n) && !a.s.pats.has(n) && other(n) == ""
		}
		if slices.ContainsFunc(p.bars, func(bar [audio.MusicSlots]audio.PatternID) bool { return slices.ContainsFunc(bar[:], gone) }) {
			stay := a.slots()
			for slot, id := range stay {
				if gone(id) {
					out, stay[slot] = append(out, patName(id)), audio.PatternSilence
				}
			}
			a.exec("music stop")
			a.settleSlots(stay)
		}
	}
	for slot, id := range a.s.slots {
		n, sounds := patName(id), patName(a.sig.slots[slot])
		if !slices.Contains(names, n) || a.s.pats.has(n) {
			continue
		}
		if to := other(n); to != "" {
			a.renamed(n, to)
			continue
		}
		if slices.Contains(names, sounds) && !a.s.pats.has(sounds) && a.otherName(sounds, nil) == "" { // gone as well
			a.sig.slots[slot] = audio.PatternSilence
		}
		a.vacate(slot, "")
		out = append(out, n)
	}
	if len(out) > 0 { // the last thing said is what the line did
		fmt.Fprintf(a.log, "%s · %s out of the mix, in no document now\n", said, listOf(out, 2))
	}
}

// stopTakes is how long the audio thread may take to stop the transport, a few buffers
const stopTakes = 300 * time.Millisecond

// musicOn is whether the mix plays, or will as the audio thread takes what was asked of
// it last: a second key comes before that does
func (a *tuiApp) musicOn() bool {
	s := a.s
	asked := s.startAsked.After(a.stopAsked)
	switch {
	case s.alone != nil: // for which it waits
		return false
	case s.song != nil: // from the moment it is asked for, over another it may be
		return true
	case s.eng.IsMusicPlaying():
		return asked || time.Since(a.stopAsked) > stopTakes
	}
	return asked && s.startErr == nil && !s.eng.IsMusicMuted() && time.Since(s.startAsked) < startTakes
}

// startMusic starts the transport, or says why it cannot sound
func (a *tuiApp) startMusic() {
	if a.exec("music start"); a.s.startErr != nil {
		a.sayNoDevice()
	}
}

func (a *tuiApp) sayNoDevice() {
	fmt.Fprintf(a.log, "error: no audio device to play the mix on: %v\n", a.s.startErr)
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
		a.logAsk("delete %s? del again deletes it · %s", del, then)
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
			if a.aside != nil {
				a.aside.s.conduct()
			}
		}
		a.dirty = true // the line counts the seconds
		return
	}
	a.s.conduct()
	switch {
	case a.s.song != nil:
	case a.s.eng.IsMusicPlaying():
		a.still = false
	case !a.still || a.stood != a.s.slots: // stopped by any way there is
		a.still, a.stood = true, a.s.slots
		a.settleSlots(a.s.slots)
	}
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

// busyWord answers a key a running verb leaves without use
const busyWord = "only the keys below work until it ends"

// busyKey takes a key while a verb runs, the session its: Esc asks to stop a
// verb that can stop part way and Enter answers, Esc again letting it run on;
// : shows the log over the body and hides it, PgUp and PgDn scroll it; of any
// other key it is said once that it does nothing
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
	case a.mode == modeCommand && esc: // the log, a level over the screen
		a.mode = modeNormal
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
		fmt.Fprintf(a.log, "%s is running: %s\n", verb, busyWord)
	}
}

// aside is a song, or a pattern heard alone, that plays on while a long verb has the
// session: conducted by the tick in a session of its own, over the one engine
type aside struct {
	s     *Session
	song  *songPlay
	alone *alonePlay
	bpm   int // the tempo and the meter as they stood, which the verb may set
	meter audio.Meter
}

// setAside hands what plays to the tick for as long as f runs, unless f is one that
// plays for itself
func (a *tuiApp) setAside(f []string) {
	s := a.s
	if s.song == nil && s.alone == nil || slices.Contains([]string{"run", "song", "hear"}, f[0]) || loadsScript(f) {
		return
	}
	a.aside = &aside{song: s.song, alone: s.alone, bpm: s.bpm, meter: s.meter,
		s: &Session{eng: s.eng, out: a.log, ticked: true, song: s.song, alone: s.alone, slots: s.slots, tracks: s.tracks, bpm: s.bpm, meter: s.meter}}
}

// takeAside brings the session into step with what the tick conducted while a verb
// had it, unless the verb played something else
func (a *tuiApp) takeAside() {
	s, o := a.s, a.aside
	a.aside = nil
	if o == nil || s.song != o.song || s.alone != o.alone {
		return
	}
	s.song, s.alone, s.slots, s.tracks = o.s.song, o.s.alone, o.s.slots, o.s.tracks
	if o.song != nil && s.bpm == o.bpm { // the song's, where the verb set none of its own
		s.bpm = o.s.bpm
	}
	if o.song != nil && s.meter == o.meter {
		s.meter = o.s.meter
	}
}

// finishBusy takes a long verb's end: its error to the log, a stop said as what
// it is, and after a rip Rip on what it heard, Synth's list behind it on its
// patterns, or where the keys were as it started where it keeps nothing
func (a *tuiApp) finishBusy(err error) {
	f, asked, rip, unsaved := a.busyArgs, a.stopSent, a.busyRip, a.wasUnsaved
	a.busy, a.quitArmed = "", false // a quit armed over the verb weighed what its end changes
	a.takeAside()
	if a.stopAsk {
		a.endedAt = time.Now()
	}
	if f[0] == "run" && !slices.Equal(a.busyNames, a.names()) { // what a script loads or makes lands in its list
		a.files.open = false
		for kind, names := range [][]string{kindPattern: a.s.pats.order, kindSound: a.s.sounds.order, kindVoice: a.s.voices.order} {
			if i := slices.IndexFunc(names, func(n string) bool { return !slices.Contains(a.busyNames, n) }); i >= 0 {
				a.kind = kind
				a.cursorTo(names[i])
				break
			}
		}
	}
	a.stopAsk, a.stopSent, a.busyRip, a.busyFrame = false, false, "", nil
	if said, _, _ := a.log.newest(); a.busyTold && strings.HasSuffix(said, busyWord) {
		fmt.Fprintf(a.log, "%s has ended\n", f[0])
	}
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
		if tp := a.tapGiven; tp != nil && f[0] == "pass" { // the taps are there to give again
			a.rv.tap = tp
		}
	case asked:
		fmt.Fprintf(a.log, "%s ended before the stop reached it: what it made stands\n", f[0])
	}
	if err != nil && f[0] == "hear" { // which sounds nothing, so Space goes on with what it had
		a.rv.src = a.srcWas
	}
	a.tapGiven = nil
	script := f[0] == "run" && len(f) > 1 || loadsScript(f)
	var over [2]bool
	var now [2]string
	var gone []string
	if script {
		a.s.closeEdit(true) // undo gives back what it did, and no slot
		over, now = loadsOver(a.s.path(f[1]), 4), a.s.docTexts()
		if over[kindPattern] && a.busyText[kindPattern] != now[kindPattern] {
			gone = a.letGo(a.busyRips) // and none the script made
		}
	}
	a.settled(f, err)
	loads := over != [2]bool{}
	if script {
		if loads {
			a.markUnapplied(true)
		} else {
			a.pushMarks()
		}
		if !loads {
			a.noteRenames(a.busyNames)
		}
		a.outOfMix(a.busyNames, !loads)
	}
	a.refit(a.busyOn, a.busyNames)
	if script {
		if loads {
			a.noteAway(a.busyNames)
		}
		lost := func(kind int) bool { return over[kind] && unsaved[kind] && a.busyText[kind] != now[kind] }
		if lost(kindPattern) || lost(kindSound) || over[kindPattern] && slices.ContainsFunc(a.busyOwed, func(n string) bool { return slices.Contains(gone, n) || !a.s.ripHere(n) }) {
			said, _, _ := a.log.newest()
			fmt.Fprintf(a.log, "^Z brings back what was not saved · %s\n", said)
		}
	}
	switch {
	case rip != "" && err == nil && a.s.rips[rip] != nil:
		a.kind, a.files.open = kindPattern, false
		if f[0] == "live" { // it comes up as any rip does, not where the sound ended
			a.rv = ripView{name: rip, zoom: a.rv.zoom}
		}
		if a.focus == focusFields || a.focus == focusMix { // the list is on the rip's patterns
			a.focus, a.fresh = focusMain, ""
		}
		if !a.cursorTo(rip + "_melody_1") {
			a.cursorTo(rip + "_beat_1")
		}
		a.openRip(rip)
		fmt.Fprintln(a.log, a.ripDone(rip, asked))
	case rip != "":
		b := a.ripBack
		a.view, a.rv, a.ripOpen, a.ripNew, a.files.open = b.view, b.rv, b.open, b.new, b.files
	}
}

// openCommand opens the command line in either place, the log's end over the body
func (a *tuiApp) openCommand() {
	a.mode, a.logScroll = modeCommand, 0
	a.cmdField.Clear()
	a.histIdx = len(a.history)
}

func (a *tuiApp) normalKey(ev terminal.Event) {
	r := rune(0)
	if ev.Key == terminal.KeyRune {
		r = ev.Rune
	}
	switch a.focus {
	case focusFields:
		a.fieldsKey(ev, r)
	case focusMix:
		a.mixKey(ev, r)
	default:
		a.listKey(ev, r)
	}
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
	case r == 'x':
		a.openMix()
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
		a.openFields()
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
		if a.songOpen[row.name] = !a.songOpen[row.name]; a.songOpen[row.name] && len(a.songPatterns(row.name)) == 0 {
			fmt.Fprintf(a.log, "%s has no pattern to show: those it plays are in no document here\n", row.name)
		}
	case a.kind != kindPattern:
		a.openFields()
	default:
		if n, ok := a.addressableSel(); ok {
			slot := a.homeSlot(n)
			in := a.slotOf(n) == slot
			a.placeInSlot(slot, n)
			for i, id := range a.s.slots { // out of the mix, where a line put it in two
				if in && i != slot && patName(id) == n {
					a.placeInSlot(i, n)
				}
			}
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
	if row.song && (a.s.pats.has(n) || a.s.sounds.has(n) || a.s.voices.has(n)) { // del takes a song last
		fmt.Fprintf(a.log, "error: :mv %s <name> first · another entry has the song's name, and del would take that\n", n)
		return
	}
	del := n
	switch by := a.playedBy(n); {
	case row.song:
		where = "a song, its patterns stay in the list"
	case len(by) > 0:
		del += ", which " + listOf(by, 2) + map[bool]string{true: " plays", false: " play"}[len(by) == 1]
		where = map[bool]string{true: "it lacks", false: "they lack"}[len(by) == 1] + " it from the next start"
		if a.shipped(n) {
			where = "the built-in of the name plays there from the next start"
		}
	case a.registered(n):
		where = "from the document, the registry keeps the applied copy"
	}
	slot := -1
	if a.kind == kindPattern && !row.song {
		if slot = a.slotOf(n); slot >= 0 {
			where += ", out of its slot too"
		}
	}
	if a.armDelete("entry:"+n, del, where) {
		if slot >= 0 {
			a.clearSlots(n)
		}
		a.exec("del " + n)
	}
}

// clearSlots takes a pattern about to go out of each slot it is in, or its wait for one
// back; undo gives the entry back, and no slot
func (a *tuiApp) clearSlots(n string) {
	for range audio.MusicSlots { // a line may put one in two
		if slot := a.slotOf(n); slot >= 0 {
			a.placeInSlot(slot, n)
		}
	}
	a.s.closeEdit(true)
}

// shipped is whether an entry of the list has the name of a built-in, which the next
// start brings where the document has none
func (a *tuiApp) shipped(n string) bool {
	if a.kind == kindPattern {
		text, err := os.ReadFile(a.s.files.bankMusic)
		f, bad := audio.LoadPatternFile(text)
		return err == nil && bad == nil && slices.ContainsFunc(f.Pattern, func(d *audio.PatternDef) bool { return d.Name == n })
	}
	f, _, err := a.s.files.base(io.Discard)
	return err == nil && (slices.ContainsFunc(f.Sound, func(d *audio.SoundDef) bool { return d.Name == n }) ||
		slices.ContainsFunc(f.Voice, func(d *audio.VoiceDef) bool { return d.Name == n }))
}

// playedBy are the entries that name an entry of the list to play it: the songs of a
// pattern or of a drum's sound, the patterns of a voice
func (a *tuiApp) playedBy(n string) []string {
	var by []string
	for _, song := range a.s.songs.all() {
		if a.kind == kindPattern && slices.Contains(a.songPatterns(song.Name), n) ||
			a.kind == kindSound && slices.Contains(slices.Collect(maps.Values(song.Kit)), n) {
			by = append(by, song.Name)
		}
	}
	if a.kind == kindVoice {
		for _, d := range a.s.pats.all() {
			if slices.ContainsFunc(d.Track, func(t audio.TrackDef) bool { return t.Instr == n }) {
				by = append(by, d.Name)
			}
		}
	}
	return by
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
		if a.s.song != nil && a.s.song.name == n {
			a.exec("hear stop")
			return
		}
		a.playSongOf(n)
		return
	}
	a.hearAlone(n)
}

// playSongOf plays a song from its start, what a key started before it stopped; one
// that cannot play leaves what sounds sounding
func (a *tuiApp) playSongOf(n string) {
	if d, ok := a.s.songs.get(n); ok && a.s.sounding() {
		if _, err := a.s.songTimeline(d); err != nil {
			fmt.Fprintf(a.log, "error: %v\n", err)
			return
		}
		a.exec("hear stop")
	}
	a.exec("song " + n + " play")
}

// hearAlone plays a sound, a voice's note or a pattern by itself; a pattern
// sounding alone stops instead, and the mix it held goes on
func (a *tuiApp) hearAlone(n string) {
	if al := a.s.alone; al != nil && al.name == n {
		a.exec("hear stop")
		if al.resume {
			a.startMusic()
		}
		return
	}
	if why := a.silent(n); why != "" && !a.s.sounds.has(n) && !a.s.voices.has(n) {
		fmt.Fprintf(a.log, "%s %s\n", n, why)
		return
	}
	a.exec("play " + n)
}

// silent is why a pattern heard alone would sound nothing, "" where it sounds
func (a *tuiApp) silent(n string) string {
	d, ok := a.s.pats.get(n)
	noted := func(t audio.TrackDef) bool { return len(t.Event) > 0 }
	voiced := func(t audio.TrackDef) bool {
		_, known := audio.InstrumentByName(t.Instr)
		return known || a.s.voices.has(t.Instr)
	}
	switch {
	case !ok:
		return ""
	case !slices.ContainsFunc(d.Track, noted) && audio.PatternIDByName(n) == audio.PatternMelodyGen:
		return fmt.Sprintf("holds no note of its own: the sequencer writes them as it plays in slot %d", keysSlot)
	case !slices.ContainsFunc(d.Track, noted):
		return "holds no note yet: nothing to hear"
	case slices.ContainsFunc(d.Track, voiced):
		return ""
	}
	var voices []string
	for _, t := range d.Track {
		if t.Instr != "" {
			voices = append(voices, t.Instr)
		}
	}
	if len(voices) == 0 {
		return "is silent: its tracks name no voice, and t in its grid gives one"
	}
	return "is silent: this session lacks its voices, " + listOf(voices, 2)
}

// mixSlot is the slot the selected pattern plays in; -1, said in the log, when
// it plays in none
func (a *tuiApp) mixSlot() int {
	n := a.selName()
	if a.kind == kindPattern && n != "" {
		if slot := a.slotOf(n); slot >= 0 {
			return slot
		}
		if _, ok := a.addressableSel(); !ok {
			return -1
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
	if slot := a.mixSlot(); slot >= 0 {
		a.muteSlot(slot)
	}
}

// soloSel is s: the slot the selected pattern plays in sounds alone, or no longer
func (a *tuiApp) soloSel() {
	if slot := a.mixSlot(); slot >= 0 {
		a.soloSlot(slot)
	}
}

// soloSlot has a slot sound alone, the others muted, and where it already does the
// others are as they were before it did
func (a *tuiApp) soloSlot(slot int) {
	var now, to [audio.MusicSlots]bool
	alone := [audio.MusicSlots]bool{0: true, 1: true, 2: true, 3: true}
	alone[slot] = false
	for i := range now {
		now[i] = a.s.eng.IsSlotMuted(i)
	}
	switch {
	case now != alone:
		if a.soloed == 0 {
			a.muteWas = now
		}
		to, a.soloed = alone, slot+1
	case a.soloed == slot+1:
		to, a.soloed = a.muteWas, 0
		to[slot] = false
	}
	for i := range now {
		if now[i] != to[i] {
			a.exec(fmt.Sprintf("mute slot %d %s", i, map[bool]string{true: "on", false: "off"}[to[i]]))
		}
	}
}

// openFields puts the keys in the fields of the list's row, which a command has to name
func (a *tuiApp) openFields() {
	if _, ok := a.addressableSel(); ok {
		a.focus = focusFields
	}
}

// slots are the patterns the keys and the screen go by: what each slot is asked to
// play, or while a song plays, which asks its next bar's ahead, what each sounds
func (a *tuiApp) slots() [audio.MusicSlots]audio.PatternID {
	p := a.s.song
	if p == nil || !a.sig.running {
		return a.s.slots
	}
	out := a.sig.slots
	for i, asked := range a.s.slots { // what a key put there since the song asked its next bar
		if at := min(p.next, len(p.bars)) - 1; at >= 0 && (asked != p.bars[at][i] || a.putIn == p && a.put[i] == p.next) {
			out[i] = asked
		}
	}
	return out
}

// slotOf is the slot the pattern named plays in, or takes up at the slot's next bar
// line; -1 for none
func (a *tuiApp) slotOf(n string) int {
	if id := audio.PatternIDByName(n); id != audio.PatternSilence {
		s := a.slots()
		return slices.Index(s[:], id)
	}
	return -1
}

// waits is whether a slot has a pattern asked, or taken out, that it takes up at a
// bar line to come
func (a *tuiApp) waits(slot int) bool {
	return a.sig.running && a.slots()[slot] != a.sig.slots[slot]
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
		a.vacate(slot, "")
		return
	}
	at := "" // the bar line both slots change on
	if a.musicOn() {
		at = " 250 q"
	}
	if a.exec(fmt.Sprintf("slot %d %s%s", slot, n, at)) != nil {
		return
	}
	if was >= 0 {
		if p := audio.GetPattern(a.s.slots[was]); was == keysSlot && p != nil && p.Steps > a.s.meter.Steps() {
			at = "" // the melody's slot changes as its pattern comes round, which would play it in both till then
		}
		a.vacate(was, at)
	}
	if slot == 2 && a.fillOn && !a.hintedFill {
		a.hintedFill = true
		fmt.Fprintln(a.log, "note: with :fill on, slot 2 auto-fill swaps once per phrase — :fill off to pin")
	}
	switch {
	case a.s.startErr != nil:
		a.sayNoDevice()
		return
	case a.s.eng.IsSlotMuted(slot):
		defer fmt.Fprintf(a.log, "slot %d is muted: m on %s lets it sound\n", slot, n)
	}
	if !a.musicOn() {
		if a.s.eng.IsMusicMuted() {
			fmt.Fprintln(a.log, "music is muted — :mute none to hear it")
			return
		}
		a.startMusic()
	}
}

// vacate takes a slot's pattern out, at once or, as at says, at its bar line; where it
// only waited there for what sounds to end, that plays on
func (a *tuiApp) vacate(slot int, at string) {
	now, waits := a.sig.slots[slot], a.waits(slot)
	switch moved := slices.Contains(a.s.slots[:], now); { // to another slot, which it goes over to at the bar line
	case !waits || now == audio.PatternSilence:
	case moved:
		at = " 250 q"
	default: // under the name it has now, or where an edit of it does not apply, as it sounds
		if a.exec(fmt.Sprintf("slot %d %s 250 q", slot, cmp.Or(a.otherName(patName(now), nil), patName(now)))) != nil {
			a.s.setSlot(slot, now, 0, true)
		}
		return
	}
	a.exec(fmt.Sprintf("slot %d -%s", slot, at))
	a.stopIfClear()
}

// stopIfClear stops the transport once no slot is asked to play a pattern, so a bar
// count never runs on over silence; music reset zeroes it. A pattern sounding alone
// then has no mix to give back.
func (a *tuiApp) stopIfClear() {
	for _, id := range a.s.slots {
		if id != audio.PatternSilence {
			return
		}
	}
	if al := a.s.alone; al != nil {
		al.resume = false
	}
	if a.musicOn() {
		a.exec("music stop")
		a.settleSlots(a.s.slots)
		fmt.Fprintln(a.log, "every slot clear — transport stopped; :music reset zeroes the bar count")
	}
}

// stopMusic stops the transport, and has a slot whose change waited for a bar line take
// it now: the line will not come, and the mix would start on what it no longer shows
func (a *tuiApp) stopMusic() {
	a.exec("music stop")
	a.settleSlots(a.s.slots)
}

// settleSlots has each slot hold its pattern of want at once, none waiting for a bar line
// that a stopped mix does not come to
func (a *tuiApp) settleSlots(want [audio.MusicSlots]audio.PatternID) {
	for slot, id := range want {
		if a.s.slots[slot] != id || a.s.eng.SlotPattern(slot) != id {
			a.s.setSlot(slot, id, 0, false)
		}
	}
}

// nameCmd runs a verb on the list's selection. A pattern's voices are applied before
// it, as they are where the mix takes it, and an entry with no edit is not reverted,
// since undo would count that as one.
func (a *tuiApp) nameCmd(verb string) {
	n, ok := a.addressableSel()
	if !ok {
		return
	}
	if d, is := a.s.pats.get(n); is && a.kind == kindPattern && verb == "apply" {
		for _, t := range d.Track {
			if a.s.voices.has(t.Instr) && a.s.voices.isDirty(t.Instr) && a.exec("apply "+quoteValue(t.Instr)) != nil {
				return
			}
		}
	}
	if verb == "revert" && a.registered(n) && !a.unapplied(n) {
		fmt.Fprintf(a.log, "%s has no edit to revert: it sounds as the document holds it\n", n)
		return
	}
	if d, is := a.s.pats.get(n); a.exec(verb+" "+n) != nil && is && a.kind == kindPattern {
		for _, t := range d.Track {
			if _, known := audio.InstrumentByName(t.Instr); !known && a.s.voices.has(t.Instr) {
				said, _, _ := a.log.newest()
				fmt.Fprintf(a.log, "%s · %s is among the voices, not applied: a applies both\n", said, t.Instr)
				return
			}
		}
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
	case ev.Key == terminal.KeyPageDown:
		a.tree.MoveCursor(max(a.tree.Visible-1, 1), total)
	case ev.Key == terminal.KeyPageUp:
		a.tree.MoveCursor(-max(a.tree.Visible-1, 1), total)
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
	case isDelete(ev) && m != nil && strings.HasSuffix(full, ".name") && strings.Count(full, ".") == 1:
		fmt.Fprintf(a.log, ":mv %s <name> renames it · del deletes an entry of a list\n", strings.TrimSuffix(full, ".name"))
	case isDelete(ev) && m != nil && !m.elem:
		fmt.Fprintf(a.log, ":unset %s clears it · del deletes an entry of a list\n", full)
	case isDelete(ev):
		// a track or a layer holds work and is asked for twice; what one holds goes at once
		if m != nil && (strings.Count(full, ".") > 2 ||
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

// collapseAll folds everything in the entry's fields, what a list folded by hand
// hides with it
func (a *tuiApp) collapseAll() {
	for key := range a.exp.State {
		if strings.HasPrefix(key, a.selName()+".") {
			a.exp.Collapse(key)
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
	a.editWas = a.leafPrefill(name, m.segs)
	a.editField.SetValue(a.editWas)
	a.mode = modeEdit
}

// toggleTrack mutes or solos a track of what a slot plays, or lets it sound again;
// a slot waiting for its bar line to change pattern has its tracks left alone
func (a *tuiApp) toggleTrack(slot, trk int, solo bool) {
	if now := a.s.eng.SlotPattern(slot); now != a.s.slots[slot] {
		if a.s.slots[slot] == audio.PatternSilence {
			fmt.Fprintf(a.log, "%s goes out of slot %d at its bar line already\n", patName(now), slot)
			return
		}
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
	if ev.Key == terminal.KeyRune && ev.Rune == ':' && a.cmdField.Value() == "" { // open already: a line pasted with its : is the line
		return
	}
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
		on, before := a.selName(), a.names()
		if a.exec(line); a.busy == "" {
			a.refit(on, before)
		}
		a.quitTyped = a.quitArmed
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
		switch {
		case val == "":
			fmt.Fprintf(a.log, "empty value; clear a field with :unset %s\n", a.editPath)
		case val == strings.TrimSpace(a.editWas), // a set of the value it has would mark an edit
			a.exec("set "+a.editPath+" "+quoteValue(val)) == nil: // refused, it stays on the line
			a.mode = modeNormal
		}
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
	a.promptLabel, a.promptHint, a.promptBare = label, "", false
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
		if commit != nil && (val != "" || a.promptBare) {
			commit(val)
		}
	case terminal.KeyEscape:
		a.mode, a.promptCommit = modeNormal, nil
	default:
		a.editField.HandleKey(ev.Key, ev.Rune, ev.Modifiers)
	}
}

// promptSearch: '/' in the list. The next row after the cursor whose name holds
// the term, case-insensitive and wrapping, those of a song that is folded away
// among them, which opens; the term stays prefilled, so / and Enter again walk
// the matches.
func (a *tuiApp) promptSearch() {
	a.openPrompt("find: ", a.search, func(term string) {
		a.search = term
		rows := a.rowsOf(func(string) bool { return true })
		on, _ := a.selRow()
		names := make([]string, len(rows))
		for i, r := range rows {
			names[i] = r.name
		}
		at := findNext(names, slices.Index(rows, on), term)
		if at < 0 {
			fmt.Fprintf(a.log, "no name contains %q\n", term)
			return
		}
		if row := rows[at]; !row.song {
			a.cursorTo(row.name)
		} else {
			a.listCursor[a.kind] = slices.Index(a.listRows(), row)
		}
	})
}

// findNext is the first of names after at that holds the term, whatever its case,
// from the first again past the last, -1 where none does
func findNext(names []string, at int, term string) int {
	for i := 1; i <= len(names); i++ {
		if j := (max(at, -1) + i) % len(names); strings.Contains(strings.ToLower(names[j]), strings.ToLower(term)) {
			return j
		}
	}
	return -1
}

// promptNew: n in the list, of the list's kind. A pattern opens in the editor's
// keys, new and empty, playing along in its home slot; a sound or a voice opens
// its fields. Either says it is new until it closes.
func (a *tuiApp) promptNew() {
	kind := kindWord(a.kind)
	if a.kind == kindPattern {
		a.promptNewIn(-1)
		return
	}
	a.askName("new "+kind+" name: ", a.newName(), func(name string) error {
		if err := a.exec("new " + kind + " " + name); err != nil {
			return err
		}
		a.cursorTo(name)
		a.focus, a.fresh = focusFields, name
		return nil
	})
}

// newName is the first of new_1, new_2 … that no entry holds
func (a *tuiApp) newName() string {
	name := "new_1"
	for i := 2; a.s.has(name); i++ {
		name = fmt.Sprintf("new_%d", i)
	}
	return name
}

// promptNewIn asks for a new pattern's name and opens it, playing along in slot, or
// under 0 in its home slot
func (a *tuiApp) promptNewIn(slot int) {
	label, back := "new pattern name: ", a.focus
	if slot >= 0 {
		label = fmt.Sprintf("new pattern in slot %d: ", slot)
	}
	a.askName(label, a.newName(), func(name string) error {
		if err := a.exec("new pattern " + name); err != nil {
			return err
		}
		a.cursorTo(name)
		a.exec(fmt.Sprintf("del %s.track.0", name)) // its seed hit; a new pattern starts empty
		a.openEditor(name, focusGrid)
		a.fresh, a.ed.back = name, back
		where := "beside what plays"
		if !a.musicOn() {
			where = "· the mix starts with it"
		}
		if slot < 0 {
			slot = a.homeSlot(name)
		}
		if held := a.s.slots[slot]; held != audio.PatternSilence {
			where = "in place of " + patName(held)
		}
		a.s.closeEdit(true) // undo names the pattern, and no slot
		a.placeInSlot(slot, name)
		fmt.Fprintf(a.log, "%s is new and empty, in slot %d %s · enter adds a track and places notes · del del deletes it\n", name, slot, where)
		return nil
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
	a.askName("duplicate "+src+" as: ", a.s.freeName(src), func(dst string) error {
		if err := a.exec("cp " + src + " " + dst); err != nil {
			return err
		}
		a.cursorTo(dst)
		a.focus = focusFields
		switch a.kind {
		case kindPattern:
			a.exp.Expand(dst + ".track")
		case kindSound:
			a.exp.Expand(dst + ".layer")
		}
		return nil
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
	var ask func(offer string)
	ask = func(offer string) {
		a.promptSavePath("write "+n+" -> file: ", "", offer, "", ends, func(file string) {
			if a.exec("write "+n+" "+quotePath(file)) != nil {
				ask(file) // the refusal over the line, open again on what was typed
			}
		})
	}
	ask(n + ".toml")
}
