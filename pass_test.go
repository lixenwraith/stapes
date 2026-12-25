package stapes

import (
	"bytes"
	"math"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/terminal"
)

// TestTappedBeatsTakeTheSpansPlace: the taps of a span's bars stand in place of
// its beats, the next bar's downbeat and the rest staying the rip's; a gap of a
// beat and a half or more is a tap missed, filled in evenly; taps that are not
// the span's beats, or lie past the beats around it, are refused.
func TestTappedBeatsTakeTheSpansPlace(t *testing.T) {
	var beats []float64
	for b := range 13 { // three bars of 4/4 at 120, from 0.5 s
		beats = append(beats, 0.5+0.5*float64(b))
	}
	taps := []float64{2.55, 3.04, 3.56, 4.05}
	got, filled, err := tappedBeats(beats, 4, 1, 1, 2, taps)
	if err != nil || filled != 0 || len(got) != 4 {
		t.Fatalf("bar 2 tapped: %v, %d filled, %v", got, filled, err)
	}
	for i := range got { // the line through the taps, its steps even
		if math.Abs(got[i]-taps[i]) > 0.02 || i > 0 && math.Abs((got[i]-got[i-1])-(got[1]-got[0])) > 1e-9 {
			t.Errorf("bar 2's beat %d %.4f, the tap %.4f", i, got[i], taps[i])
		}
	}
	got, filled, err = tappedBeats(beats, 4, 1, 1, 2, []float64{4.05, 2.55, 3.55}) // out of order, one missed
	if err != nil || filled != 1 || len(got) != 4 || math.Abs(got[1]-3.05) > 0.01 {
		t.Errorf("a missed tap: %v, %d filled, %v", got, filled, err)
	}
	for _, bad := range [][]float64{
		{2.55, 3.05, 3.55},            // a beat short
		{2.55, 3.05, 3.55, 4.05, 4.3}, // a beat over
		{1.9, 2.5, 3.0, 3.5},          // before the beat ahead of the span
		{2.5, 3.0, 3.5, 4.5},          // on the next bar's downbeat
		{2.5},                         // one tap
	} {
		if got, _, err := tappedBeats(beats, 4, 1, 1, 2, bad); err == nil {
			t.Errorf("taps %v taken: %v", bad, got)
		}
	}
}

// TestAPassOfTheBeatRipsAgainOnTheTaps: pass ... beat rips the recording again
// with the span's beats as tapped and the rip's own around them, its patterns
// written again as rip ... again writes them, the pass kept on the rip and said
// as one line; a score, a span past the rip and a pass of no kind are refused,
// the rip standing.
func TestAPassOfTheBeatRipsAgainOnTheTaps(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	loops, err := s.corpus(tuneOptions{loops: 1, bars: 4, seed: 1, tempos: []int{120}, steady: true})
	if err != nil {
		t.Fatal(err)
	}
	wav := filepath.Join(t.TempDir(), "loop.wav")
	writeWAV(t, wav, loops[0].audio)
	runOrFatal(t, s, &out, "rip "+wav+" take\n")
	rp := s.rips["take"]
	if rp == nil || len(rp.rip.Bars) < 3 {
		t.Fatalf("the rip: %v\n%s", rp, out.String())
	}
	bpb := rp.rip.Meter.Steps() / rp.rip.Meter.Beat()
	was := slices.Clone(rp.rip.Beats)
	var taps []string
	var tapped []float64
	for i := bpb; i < 2*bpb; i++ { // bar 2 a little late, as a hand taps
		tapped = append(tapped, was[i]+0.02)
		taps = append(taps, strconv.FormatFloat(was[i]+0.02, 'f', 3, 64))
	}
	line := "pass take beat 2 2 " + strings.Join(taps, " ")
	out.Reset()
	runOrFatal(t, s, &out, line+"\n")
	next := s.rips["take"]
	if next == rp {
		t.Fatal("the pass left the rip as it was")
	}
	for i, b := range tapped { // a beat of the rip's reads its sound that early
		if got := next.rip.Beats[bpb+i]; math.Abs(got-(b-ripOnsetLeadSec)) > audio.RipFrameSec {
			t.Errorf("beat %d: %.3f, want the tap %.3f read %.3f early", bpb+i, got, b, ripOnsetLeadSec)
		}
	}
	for _, i := range []int{0, 2 * bpb, 3 * bpb} {
		if got := next.rip.Beats[i]; math.Abs(got-was[i]) > audio.RipFrameSec/2 {
			t.Errorf("beat %d moved: %.3f, want %.3f", i, got, was[i])
		}
	}
	if len(next.passes) != 1 || next.passes[0].line != line || next.passes[0].from != 1 || next.passes[0].to != 2 {
		t.Errorf("the pass kept: %+v", next.passes)
	}
	if !strings.Contains(out.String(), "take, bar 2: the beat as tapped, 4 taps") {
		t.Errorf("the pass said:\n%s", out.String())
	}
	for _, bad := range []string{"pass take beat 2 99 1 2", "pass take tempo 2 2 1 2", "pass none beat 1 1 1 2", "pass take beat 2 2 x 1"} {
		if err := Execute(s, bad); err == nil {
			t.Errorf("%q taken", bad)
		}
	}
	if s.rips["take"] != next {
		t.Error("a refused pass changed the rip")
	}
}

// TestYTapsTheBeatOfABarInDoubt: on the grid's row in doubt, y plays the
// recording from the bar before the span to the beat after it and b taps the
// beat, each tap read a mixer period early, the line over the keys counting
// the taps; Enter gives them to pass as one line, Esc drops them, and a row
// that doubts nothing says so.
func TestYTapsTheBeatOfABarInDoubt(t *testing.T) {
	at := time.Unix(1000, 0)
	tuiNow = func() time.Time { return at }
	defer func() { tuiNow = time.Now }()
	a := newApp(t, 100, 30)
	r := offBeatRip(8, 2, 4)
	a.s.rips["off"] = &ripped{rip: r, x: make([]float64, 1800), rate: 100, channels: 1, file: "off.wav"}
	a.openRip("off")
	a.render()
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyRune, 'y')
	lacks(t, a, "y on the bars", "bars doubts nothing here")
	for a.rv.row != rowGrid {
		press(a, terminal.KeyUp, 0)
	}
	lacks(t, a, "on the grid in doubt", "grid is unsure where the beat falls in bars 3 to 4 · y: hear it and tap the beat", "y help it")
	press(a, terminal.KeyRune, 'y')
	if a.rv.tap == nil || a.rv.tap.lead != r.Beats[4] {
		t.Fatalf("y: the pass %+v", a.rv.tap)
	}
	lacks(t, a, "tapping", "b on each beat of bars 3 to 4 as it plays: 0 of 8 tapped", "b tap", "enter keep", "esc drop")
	for k := range 8 {
		at = time.Unix(1000, 0).Add(time.Duration(2000+500*k) * time.Millisecond)
		press(a, terminal.KeyRune, 'b')
	}
	lacks(t, a, "eight taps", "8 of 8 tapped")
	press(a, terminal.KeyEnter, 0)
	settle(t, a)
	log := strings.Join(a.log.lines, "\n")
	if !strings.Contains(log, "> hear off recording from 2.500 to 9.000") {
		t.Errorf("y heard no span from the bar before to the beat after:\n%s", log)
	}
	if !strings.Contains(log, "> pass off beat 3 4 4.450 4.950 5.450 5.950 6.450 6.950 7.450 7.950") { // a mixer period, 50 ms, off each
		t.Errorf("enter ran:\n%s", log)
	}
	if a.rv.tap == nil || len(a.rv.tap.taps) != 8 { // the made-up recording rips to nothing
		t.Errorf("a refused pass left no tap to give again: %+v\n%s", a.rv.tap, log)
	}
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyRune, 'y')
	press(a, terminal.KeyRune, 'b')
	press(a, terminal.KeyEscape, 0)
	if a.rv.tap != nil || !a.ripOpen {
		t.Errorf("esc: the pass %+v, the rip open %v", a.rv.tap, a.ripOpen)
	}
	lacks(t, a, "esc", "the beat's pass is dropped")
}

// TestAPassOfThePlayerGivesUnsureNotesToALine: pass ... player gives the notes
// over the bass of the span that no player was told of surely to the line
// named, in the transcript and on the bars, the rest where the rip put them,
// and writes the patterns again; a line the rip has not, and a span with no
// such note off the line, are refused, the rip standing.
func TestAPassOfThePlayerGivesUnsureNotesToALine(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	r := playedRip(3, 1)
	s.rips["take"] = &ripped{rip: r, x: make([]float64, 700), rate: 100, channels: 1, file: "take.wav"}
	runOrFatal(t, s, &out, "pass take player 2 2 strings\n")
	next := s.rips["take"].rip
	if got := []int{len(next.Bars[1].Lines[0]), len(next.Bars[1].Lines[1])}; got[0] != 0 || got[1] != 8 {
		t.Errorf("bar 2's lines hold %v steps, want [0 8]", got)
	}
	for _, b := range []int{0, 2} {
		if got := []int{len(next.Bars[b].Lines[0]), len(next.Bars[b].Lines[1])}; got[0] != 4 || got[1] != 4 {
			t.Errorf("bar %d's lines hold %v steps, want [4 4]", b+1, got)
		}
	}
	if len(r.Bars[1].Lines[0]) != 4 {
		t.Error("the pass changed the rip it was given, not a copy")
	}
	moved := 0
	for _, n := range next.Notes {
		if n.Line == 1 && n.MIDI == 60 {
			moved++
		}
	}
	if moved != 4 {
		t.Errorf("%d of bar 2's piano notes are strings', want 4", moved)
	}
	if !strings.Contains(out.String(), "take, bar 2: 4 notes of no sure player given to strings") {
		t.Errorf("the pass said:\n%s", out.String())
	}
	if d, ok := s.pats.get("take_melody_1"); !ok || len(d.Track) != 2 || len(d.Track[0].Event) != 8 || len(d.Track[1].Event) != 16 {
		t.Errorf("take_melody_1 written again: %v %+v", ok, d)
	}
	out.Reset()
	runOrFatal(t, s, &out, "pass take player 2 2 strings\n") // agreed with, which settles the bar as a change does
	if !strings.Contains(out.String(), "of no sure player left with strings") || len(ripDoubts(s.rips["take"])) != 0 {
		t.Errorf("an answer that agrees with the rip:\n%s", out.String())
	}
	before := s.rips["take"]
	for _, bad := range []string{"pass take player 2 2 violin", "pass take player 1 1 strings"} {
		if err := Execute(s, bad); err == nil {
			t.Errorf("%q taken", bad)
		}
	}
	if s.rips["take"] != before {
		t.Error("a refused pass changed the rip")
	}
}

// TestYNamesThePlayerOfBarsInDoubt: on the lines row in doubt, y plays the
// recording from the bar before the span and asks on the line who plays its
// notes of no sure player, Enter giving the answer to pass.
func TestYNamesThePlayerOfBarsInDoubt(t *testing.T) {
	a := newApp(t, 100, 30)
	a.s.rips["take"] = &ripped{rip: playedRip(3, 1, 2), x: make([]float64, 700), rate: 100, channels: 1, file: "take.wav"}
	a.openRip("take")
	a.render()
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyUp, 0)
	press(a, terminal.KeyRune, 'y')
	lacks(t, a, "y", "who plays bars 2 to 3:", "piano or strings · the notes there of no sure player go to it")
	typeIn(a, "strings")
	press(a, terminal.KeyEnter, 0)
	settle(t, a)
	if log := strings.Join(a.log.lines, "\n"); !strings.Contains(log, "> pass take player 2 3 strings") {
		t.Errorf("enter ran:\n%s", log)
	}
	if got := len(a.s.rips["take"].rip.Bars[2].Lines[1]); got != 8 {
		t.Errorf("bar 3's strings hold %d steps after the pass, want 8", got)
	}
}

// TestAKeptPassIsARowThatUndoTakesBack: a pass kept is the you row, over the
// grid, saying each pass in its span, its lane marking where it acted; the row
// it changed ends in ‹ you and its span in the place of the ? it settled. ^Z in
// Rip takes the pass back, the rip as it was and its row gone, and ^Y makes it
// again; undo and redo do the same from a script.
func TestAKeptPassIsARowThatUndoTakesBack(t *testing.T) {
	a := newApp(t, 100, 30)
	was := &ripped{rip: playedRip(3, 1, 2), x: make([]float64, 700), rate: 100, channels: 1, file: "take.wav"}
	a.s.rips["take"] = was
	a.openRip("take")
	a.render()
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyUp, 0)
	press(a, terminal.KeyRune, 'y')
	typeIn(a, "strings")
	press(a, terminal.KeyEnter, 0)
	settle(t, a)
	a.render()
	rows := func() string {
		var names []string
		for _, r := range a.rv.rows {
			names = append(names, r.name)
		}
		return strings.Join(names, " ")
	}
	if got, want := rows(), "sound you grid strikes path lines bars patterns song"; got != want {
		t.Errorf("the rows after a pass %q, want %q", got, want)
	}
	lacks(t, a, "a pass kept",
		"   you         pass 1 · bars 2 to 3, 8 notes of no sure player given to strings",
		"‹ you, bars 2 to 3", "^Z undo")
	if scr := screenOf(a); strings.Contains(scr, "? player") {
		t.Errorf("the pass's bars still doubted:\n%s", scr)
	}
	if lane := a.rv.rows[1].lanes[0]; len(lane.marks) != 8 {
		t.Errorf("the you lane marks %d notes, want 8", len(lane.marks))
	}
	passed := a.s.rips["take"]
	press(a, terminal.KeyCtrlZ, 0)
	if a.s.rips["take"] != was {
		t.Fatal("^Z left the pass's rip")
	}
	a.render()
	if got, want := rows(), "sound grid strikes path lines bars patterns song"; got != want {
		t.Errorf("the rows after ^Z %q, want %q", got, want)
	}
	lacks(t, a, "^Z", "? player, bars 2 to 3")
	press(a, terminal.KeyCtrlY, 0)
	if a.s.rips["take"] != passed {
		t.Error("^Y did not bring the pass back")
	}
	if err := Execute(a.s, "undo"); err != nil || a.s.rips["take"] != was {
		t.Errorf("undo: %v, the rip back %v", err, a.s.rips["take"] == was)
	}
}

// TestHearPlaysARecordingToASecondPastThirtySeconds: hear ... to bounds a
// recording heard, past the 30 s it plays alone; a to before from, and a to on
// a song or notes, are refused.
func TestHearPlaysARecordingToASecondPastThirtySeconds(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	s.rips["long"] = &ripped{rip: synthRip(30, []string{"melody"}), x: make([]float64, 100*61), rate: 100, channels: 1, file: "long.wav"}
	runOrFatal(t, s, &out, "hear long recording from 2 to 47.5\n")
	if !strings.Contains(out.String(), "hearing long's recording from 2.0s, 45.5s of it") {
		t.Errorf("hear to said:\n%s", out.String())
	}
	for _, bad := range []string{"hear long recording from 10 to 5", "hear long song to 40", "hear long notes from 1 to 2"} {
		if err := Execute(s, bad); err == nil {
			t.Errorf("%q taken", bad)
		}
	}
}

// TestARipAgainKeepsItsPasses: a rip again under other words is given the
// passes the rip in its place was given, over the new rip's bars that hold
// their seconds; a pass the new rip cannot take, its beats counted otherwise,
// is said and dropped.
func TestARipAgainKeepsItsPasses(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	loops, err := s.corpus(tuneOptions{loops: 1, bars: 4, seed: 1, tempos: []int{120}, steady: true})
	if err != nil {
		t.Fatal(err)
	}
	wav := filepath.Join(t.TempDir(), "loop.wav")
	writeWAV(t, wav, loops[0].audio)
	runOrFatal(t, s, &out, "rip "+wav+" take\n")
	rp := s.rips["take"]
	bpb := rp.rip.Meter.Steps() / rp.rip.Meter.Beat()
	var taps []string
	for i := bpb; i < 2*bpb; i++ { // before the beats, as a hand is as often
		taps = append(taps, strconv.FormatFloat(rp.rip.Beats[i]-0.03, 'f', 3, 64))
	}
	runOrFatal(t, s, &out, "pass take beat 2 2 "+strings.Join(taps, " ")+"\n")
	out.Reset()
	runOrFatal(t, s, &out, "rip "+wav+" take nodrums again\n")
	next := s.rips["take"]
	if next == rp || !next.opts.nodrums {
		t.Fatal("the rip again did not stand")
	}
	if len(next.passes) != 1 || next.passes[0].what != doubtBeat || next.passes[0].from != 1 || next.passes[0].to != 2 {
		t.Errorf("the rip again's passes %+v\n%s", next.passes, out.String())
	}
	out.Reset()
	runOrFatal(t, s, &out, "rip "+wav+" take bpm 60 nodrums again\n")
	if got := s.rips["take"].passes; len(got) != 0 {
		t.Errorf("a pass of 4 taps kept on half a bar: %+v", got)
	}
	if !strings.Contains(out.String(), "take's pass over bar 2 is not kept: ") {
		t.Errorf("the dropped pass unsaid:\n%s", out.String())
	}
}

// TestAPlayerPassGoesToTheRipInItsPlace: the passes of a player go to a rip in
// its place over the bars that hold the notes they moved, and one whose notes
// the new rip told surely is said and dropped.
func TestAPlayerPassGoesToTheRipInItsPlace(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	s.rips["take"] = &ripped{rip: playedRip(3, 1), x: make([]float64, 700), rate: 100, channels: 1, file: "take.wav"}
	runOrFatal(t, s, &out, "pass take player 2 2 strings\n")
	passes := s.rips["take"].passes
	s.rips["take"] = &ripped{rip: playedRip(3, 1), x: make([]float64, 700), rate: 100, channels: 1, file: "take.wav"}
	out.Reset()
	s.passAgain("take", passes)
	if got := s.rips["take"]; len(got.passes) != 1 || len(got.rip.Bars[1].Lines[1]) != 8 {
		t.Errorf("the pass on the rip in its place: %+v\n%s", got.passes, out.String())
	}
	s.rips["take"] = &ripped{rip: playedRip(3), x: make([]float64, 700), rate: 100, channels: 1, file: "take.wav"}
	out.Reset()
	s.passAgain("take", passes)
	if len(s.rips["take"].passes) != 0 || !strings.Contains(out.String(), "take's pass over bar 2 is not kept: bar 2 holds no note of no sure player") {
		t.Errorf("a pass with no note to move kept, or unsaid: %+v\n%s", s.rips["take"].passes, out.String())
	}
}

// TestTapsGoWithTheRipTheyWereOn: taps in hand as the rip under them becomes another, of
// fewer bars, are dropped, and space hears the rip there is.
func TestTapsGoWithTheRipTheyWereOn(t *testing.T) {
	a := newApp(t, 100, 30)
	of := func(bars int) *ripped {
		return &ripped{rip: offBeatRip(bars, 2, 4), x: make([]float64, 1800), rate: 100, channels: 1, file: "off.wav"}
	}
	a.s.rips["off"] = of(8)
	a.openRip("off")
	a.render()
	press(a, terminal.KeyEscape, 0)
	for a.rv.row != rowGrid {
		press(a, terminal.KeyUp, 0)
	}
	press(a, terminal.KeyRune, 'y')
	press(a, terminal.KeyRune, 'b')
	if a.rv.tap == nil {
		t.Fatal("y offers no pass")
	}
	r := *of(2).rip
	r.Beats = r.Beats[:3] // the span of the taps is past its end
	a.s.rips["off"].rip = &r
	press(a, terminal.KeyRune, ' ')
	if a.rv.tap != nil || strings.Contains(rowOf(a, lineRow), "tapped") {
		t.Errorf("the taps %+v over another rip, the line %q", a.rv.tap, rowOf(a, lineRow))
	}
}

// TestAPassToALineThereIsNoneOfIsRefused: a player's pass on a rip that heard no line over
// the bass is refused in words.
func TestAPassToALineThereIsNoneOfIsRefused(t *testing.T) {
	s := newTestSession(t, &bytes.Buffer{})
	defer teardown(t, s)
	r := *synthRip(2, []string{"melody"})
	r.Lines = nil
	if _, _, err := passPlayer(s, "take", &ripped{rip: &r}, 0, 1, []string{"melody"}); err == nil || !strings.Contains(err.Error(), "take has no line over the bass") {
		t.Errorf("said %v", err)
	}
}

// TestAPassIsFoundAgainInItsBars: a pass's taps, early or late and a felt beat each or
// every beat, are of the bars they were tapped over, and a player's notes of the bars they
// start in, a hair before a bar line too.
func TestAPassIsFoundAgainInItsBars(t *testing.T) {
	for _, c := range []struct {
		what  string
		meter audio.Meter
		each  int // the beats between two
		shift float64
		to    int
	}{
		{doubtBeat, audio.Meter{}, 1, -0.04, 1}, {doubtBeat, audio.Meter{}, 1, 0.04, 1},
		{doubtBeat, audio.Meter{Num: 6, Den: 8}, 3, -0.04, 1}, {doubtBeat, audio.Meter{Num: 6, Den: 8}, 1, -0.04, 1}, {doubtBeat, audio.Meter{Num: 6, Den: 8}, 1, 0.04, 1},
		{doubtPlayer, audio.Meter{}, 1, 0, 1},
	} {
		bpb := c.meter.Steps() / c.meter.Beat()
		r := &audio.Rip{Meter: c.meter, Bars: make([]audio.RipBar, 4)}
		for i := range 4*bpb + 1 {
			r.Beats = append(r.Beats, float64(i)*0.25)
		}
		p := ripPass{what: c.what}
		for i := bpb; i < 2*bpb; i += c.each {
			p.at = append(p.at, r.Beats[i]+c.shift)
		}
		if c.what == doubtPlayer {
			p.at = append(p.at, r.Beats[2*bpb]-0.01)
		}
		if from, to := p.barsIn(r); from != 1 || to != c.to {
			t.Errorf("%+v: bars %d to %d", c, from, to)
		}
	}
}
