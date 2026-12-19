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
	got, filled, err := tappedBeats(beats, 4, 1, 2, taps)
	if err != nil || filled != 0 || len(got) != 4 {
		t.Fatalf("bar 2 tapped: %v, %d filled, %v", got, filled, err)
	}
	for i := range got { // the line through the taps, its steps even
		if math.Abs(got[i]-taps[i]) > 0.02 || i > 0 && math.Abs((got[i]-got[i-1])-(got[1]-got[0])) > 1e-9 {
			t.Errorf("bar 2's beat %d %.4f, the tap %.4f", i, got[i], taps[i])
		}
	}
	got, filled, err = tappedBeats(beats, 4, 1, 2, []float64{4.05, 2.55, 3.55}) // out of order, one missed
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
		if got, _, err := tappedBeats(beats, 4, 1, 2, bad); err == nil {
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
	loops, err := s.corpus(tuneOptions{loops: 1, bars: 6, seed: 1, tempos: []int{120}, steady: true})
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
// recording from the bar before the span and b taps the beat, the line over
// the keys counting the taps; Enter gives them to pass as one line, Esc drops
// them, and a row that doubts nothing says so.
func TestYTapsTheBeatOfABarInDoubt(t *testing.T) {
	at := time.Unix(1000, 0)
	tuiNow = func() time.Time { return at }
	defer func() { tuiNow = time.Now }()
	a := newApp(t, 100, 30)
	r := stagedRip(3, []string{"melody"})
	for i := range r.Notes {
		if n := &r.Notes[i]; n.Start >= r.Beats[4] && n.Start < r.Beats[8] {
			n.Start += 0.06
		}
	}
	a.s.rips["off"] = &ripped{rip: r, x: make([]float64, 700), rate: 100, channels: 1, file: "off.wav"}
	a.openRip("off")
	a.render()
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyRune, 'y')
	lacks(t, a, "y on the bars", "bars doubts nothing here")
	for a.rv.row != rowGrid {
		press(a, terminal.KeyUp, 0)
	}
	typeIn(a, "]")
	lacks(t, a, "on the grid in doubt", "grid is unsure where the beat falls in bar 2 · y: hear it and tap the beat", "y help it")
	press(a, terminal.KeyRune, 'y')
	if a.rv.tap == nil || a.rv.tap.lead != r.Beats[0] {
		t.Fatalf("y: the pass %+v", a.rv.tap)
	}
	lacks(t, a, "tapping", "b on each beat of bar 2 as it plays: 0 of 4 tapped", "b tap", "enter keep", "esc drop")
	for k := range 4 {
		at = time.Unix(1000, 0).Add(time.Duration(2000+500*k) * time.Millisecond)
		press(a, terminal.KeyRune, 'b')
	}
	lacks(t, a, "four taps", "4 of 4 tapped")
	press(a, terminal.KeyEnter, 0)
	settle(t, a)
	if log := strings.Join(a.log.lines, "\n"); !strings.Contains(log, "> pass off beat 2 2 2.500 3.000 3.500 4.000") {
		t.Errorf("enter ran:\n%s", log)
	}
	if a.rv.tap != nil {
		t.Error("the pass stayed open after enter")
	}
	press(a, terminal.KeyRune, 'y')
	press(a, terminal.KeyRune, 'b')
	press(a, terminal.KeyEscape, 0)
	if a.rv.tap != nil || !a.ripOpen {
		t.Errorf("esc: the pass %+v, the rip open %v", a.rv.tap, a.ripOpen)
	}
	lacks(t, a, "esc", "the beat's pass is dropped")
}
