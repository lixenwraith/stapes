package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/lixenwraith/stapes"
	"github.com/lixenwraith/terminal"
)

// CLI flags under vif's names; -config-dir names the stapes root, not vif's
var (
	flagBackend   = flag.String("ab", "", "Force audio backend by name (pacat, aplay, null, wav:out.wav, ...)")
	flagHeadless  = flag.Bool("headless", false, "Discard audio output (equivalent to -ab null)")
	flagScript    = flag.String("s", "", "Execute script file and exit")
	flagConfigDir = flag.String("config-dir", "", "The stapes root, holding stapes.toml, rip.toml and ripframe.bin (default: the user config folder's stapes/)")
	flagMusic     = flag.String("config-music", "", "Music pattern document TOML, in place of the search path's music.toml")
	flagSounds    = flag.String("config-sounds", "", "Sound definition document TOML, in place of the search path's sounds.toml")
	flagVol       = flag.Float64("vol", 0.7, "Sound effect volume 0..1; music keeps its own level")
	flagTUI       = flag.Bool("tui", false, "Full-screen TUI (default: line REPL)")
)

func main() {
	flag.BoolVar(flagTUI, "T", false, "Full-screen TUI, as -tui")
	flag.Parse()
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run() error {
	backend := *flagBackend
	if *flagHeadless {
		backend = "null"
	}
	files, err := stapes.ResolveFiles(*flagConfigDir, *flagMusic, *flagSounds)
	if err != nil {
		return err
	}
	// The TUI's log takes what the session says from the start, which stdout would
	// show only after the full screen closes
	tui := *flagTUI && *flagScript == ""
	var out io.Writer = os.Stdout
	lb := stapes.NewLogBuffer(500)
	if tui {
		out = lb
	}
	s, err := stapes.NewSession(stapes.Options{Backend: backend, SfxVolume: *flagVol, Out: out, Files: files})
	if err != nil {
		return err
	}
	defer s.Close()
	if err := s.StartError(); err != nil {
		fmt.Fprintf(out, "audio backend: %v (silent mode; edit/validate/export still work)\n", err)
	}

	if *flagScript != "" {
		return stapes.RunScriptFile(s, *flagScript)
	}
	if tui {
		return runTUI(s, lb)
	}
	sig := make(chan os.Signal, 1)
	signal.Notify(sig, os.Interrupt, syscall.SIGTERM, syscall.SIGHUP)
	go func() { <-sig; s.Close(); os.Exit(130) }()
	runREPL(s, os.Stdin, os.Stdout)
	return nil
}

// runTUI runs the TUI on this process's terminal. A signal, a hung-up terminal's
// among them, becomes a clean loop exit rather than os.Exit, so the terminal is
// never left raw on the alternate screen; once the screen is gone a signal's
// close says what it cut short and left unsaved, and Close's warning reaches
// stdout.
func runTUI(s *stapes.Session, lb *stapes.LogBuffer) error {
	term := terminal.New()
	_ = term.SetSignalMode(false) // the signals are taken here, which says what one cut short
	sig := make(chan os.Signal, 1)
	signal.Notify(sig, os.Interrupt, syscall.SIGTERM, syscall.SIGHUP)
	defer signal.Stop(sig)
	done := make(chan struct{})
	defer close(done)
	signaled := make(chan os.Signal, 1)
	go func() {
		select {
		case g := <-sig:
			signaled <- g
		case <-done:
			return
		}
		// Posted until the loop ends: a post finding the event queue full of
		// ticks (the loop held by a slow verb) is dropped, not queued.
		t := time.NewTicker(50 * time.Millisecond)
		defer t.Stop()
		for {
			term.PostEvent(terminal.Event{Type: terminal.EventClosed})
			select {
			case <-done:
				return
			case <-t.C:
			}
		}
	}()
	err := stapes.RunTUI(s, lb, term)
	if err != nil {
		for _, l := range lb.Lines() { // what the session said before the screen failed to open
			fmt.Println(l)
		}
	}
	running := s.Running()
	select {
	case g := <-signaled:
		if running != "" {
			fmt.Fprintf(os.Stderr, "stapes: %v cut %q short\n", g, running)
		}
		if lost := s.Unkept(); lost != "" {
			fmt.Fprintf(os.Stderr, "stapes: %v closed it with %s unwritten\n", g, lost)
		}
	default:
	}
	if running == "" { // a verb still running writes to the session's log as the process ends
		s.SetOut(os.Stdout)
	}
	return err
}
