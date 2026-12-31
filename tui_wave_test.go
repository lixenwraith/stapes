package stapes

import (
	"math"
	"strings"
	"testing"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/terminal"
)

// burstAt is seconds of quiet with a burst of 10 ms at a second, in one channel
func burstAt(seconds, at float64) []float64 {
	x := make([]float64, int(seconds*audio.AudioSampleRate))
	for i := range int(0.01 * audio.AudioSampleRate) {
		x[int(at*audio.AudioSampleRate)+i] = 0.5
	}
	return x
}

// pointer sends an event of the mouse at a cell and lays the frame out
func pointer(a *tuiApp, b terminal.MouseButton, act terminal.MouseAction, x, y int, mods ...terminal.Modifier) {
	ev := terminal.Event{Type: terminal.EventMouse, MouseBtn: b, MouseAction: act, MouseX: x, MouseY: y}
	for _, m := range mods {
		ev.Modifiers |= m
	}
	a.handle(ev)
	a.render()
}

// TestTheZoomGoesFromTheWholeToMilliseconds: - and = go from the whole on one screen to
// a few milliseconds a cell, the cursor in its column, w shows the whole and goes back,
// and at each zoom the wave's burst is drawn in the cells its seconds are.
func TestTheZoomGoesFromTheWholeToMilliseconds(t *testing.T) {
	a := newApp(t, 100, 30)
	const at = 100.3
	rp := &ripped{rip: synthRip(90, []string{"melody"}), x: burstAt(180, at), rate: audio.AudioSampleRate, channels: 1, file: "long.wav"}
	a.s.rips["long"] = rp
	a.openRip("long")
	a.render()
	a.rv.row, a.rv.open = rowSound, true
	x := axisOf(rp.rip)
	a.rv.at = x.step(at + 0.005)
	a.render()
	drawn := func() (first, last int) { // the cells of the wave's lowest line that draw anything
		first = -1
		d := a.rv.drawn
		y := d.y
		for i, l := range d.lines {
			if l.lane == 0 {
				y = d.y + i
			}
		}
		for c := range d.w {
			if r := a.cells[y*a.w+d.x+c].Rune; r != ' ' && r != 0 {
				if last = c; first < 0 {
					first = c
				}
			}
		}
		return first, last
	}
	var words []string
	for range 12 {
		cs := a.rv.cellSteps(rp.rip.Meter)
		first, last := drawn()
		from, to := cellOf(x.step(at), cs)-a.rv.left, min(cellOf(x.step(at+0.01), cs)-a.rv.left, a.rv.pageW-1)
		if first < from-1 || first > from+1 || last < to-1 || last > to+1 {
			t.Errorf("by the %s the burst is drawn in cells %d to %d, not %d to %d", a.rv.zoomWord(rp), first, last, from, to)
		}
		words = append(words, a.rv.zoomWord(rp))
		press(a, terminal.KeyRune, '=')
	}
	if got := strings.Join(words, ", "); !strings.HasPrefix(got, "step, 62.5 ms, 31.2 ms, 15.6 ms, 7.81 ms, 3.91 ms, 1.95 ms, 1.95 ms") {
		t.Errorf("= zooms through %s", got)
	}
	if c := cellOf(a.rv.at, a.rv.cellSteps(rp.rip.Meter)) - a.rv.left; c < 0 || c >= a.rv.pageW {
		t.Errorf("zoomed in, the cursor is in column %d", c)
	}
	was := a.rv.zoom
	typeIn(a, "w")
	if whole := float64(rp.rip.Meter.Steps()*90) / a.rv.cellSteps(rp.rip.Meter); whole > float64(a.rv.pageW) || whole < float64(a.rv.pageW)/2 || a.rv.left > 0 {
		t.Errorf("w shows %.0f cells from %d on %d", whole, a.rv.left, a.rv.pageW)
	}
	if first, _ := drawn(); first < 0 {
		t.Error("of the whole, the burst is not drawn")
	}
	if typeIn(a, "w"); a.rv.zoom != was {
		t.Errorf("w again goes to zoom %d, not %d", a.rv.zoom, was)
	}
	if row := rowOf(a, 4); !strings.Contains(row, "1:40.") {
		t.Errorf("the seconds say %q about 100.3", row)
	}
}

// TestTheWaveIsOfWhatSounds: the sound's row draws the recording's two channels, the
// notes as their lines are heard, or the recording over the notes.
func TestTheWaveIsOfWhatSounds(t *testing.T) {
	a := newApp(t, 100, 30)
	rp := twoLines(a.s, "two.wav")
	rp.x = burstAt(9, 3)
	a.openRip("two")
	names := func() string {
		var out []string
		for _, l := range a.waveLanes(rp) {
			out = append(out, l.name)
		}
		return strings.Join(out, " ")
	}
	if got := names(); got != "recording" {
		t.Errorf("not heard yet, it draws %s", got)
	}
	typeIn(a, "n")
	settle(t, a)
	if got := names(); got != "notes" {
		t.Errorf("the notes heard, it draws %s", got)
	}
	x := axisOf(rp.rip)
	loud := func() float64 { l := a.waveLanes(rp)[0]; return l.peak(1, 1.4, 0, 0) }
	if was := loud(); was < 0.01 {
		t.Errorf("the notes are drawn at %.3f", was)
	}
	a.exec("channel two melody mute on")
	a.exec("channel two synth mute on")
	a.exec("channel two kick mute on")
	if loud() != 0 {
		t.Errorf("each line muted, the wave is drawn at %.3f", loud())
	}
	typeIn(a, "b")
	settle(t, a)
	if got := names(); got != "recording notes" {
		t.Errorf("both heard, it draws %s", got)
	}
	if l := a.waveLanes(rp)[0]; math.Abs(l.peak(3, 3.01, 0, 0)-0.5) > 0.01 || levelAt(&l, x, 1, cellOf(x.step(3.005), 1)) != "peak -6.0 dB" {
		t.Errorf("the burst is %.3f", l.peak(3, 3.01, 0, 0))
	}
}

// TestTheMouseDoesInRipWhatTheKeysDo: a press puts the cursor and the sound there, a
// drag chooses a stretch, the wheel zooms about the pointer, a press on a note chooses
// it and one on a row's name opens it; elsewhere the terminal keeps the mouse.
func TestTheMouseDoesInRipWhatTheKeysDo(t *testing.T) {
	a := newApp(t, 100, 30)
	rp := twoLines(a.s, "two.wav")
	if a.mouseMode() != terminal.MouseModeNone {
		t.Error("the mouse is taken from the terminal in Synth")
	}
	a.openRip("two")
	a.render()
	if a.mouseMode() != terminal.MouseModeClick|terminal.MouseModeDrag {
		t.Error("the mouse is not asked for in Rip")
	}
	d := func() ripDrawn { return a.rv.drawn }
	x := axisOf(rp.rip)
	const left, press_, drag, release = terminal.MouseBtnLeft, terminal.MouseActionPress, terminal.MouseActionDrag, terminal.MouseActionRelease
	line := func(row string, lane int) int {
		for i, l := range d().lines {
			if a.rv.rows[l.row].name == row && l.lane == lane {
				return d().y + i
			}
		}
		t.Fatalf("no line of %s, lane %d", row, lane)
		return 0
	}
	cell := func(step float64) int { return d().x + cellOf(step, a.rv.cellSteps(rp.rip.Meter)) - a.rv.left }
	typeIn(a, "r")
	pointer(a, left, press_, cell(20), line(rowSound, -1))
	pointer(a, left, release, cell(20), line(rowSound, -1))
	if at := a.s.heardAt(); math.Abs(at-x.at(20)) > 0.3 || !a.playing(rp) {
		t.Errorf("a press at %.2f plays from %.2f", x.at(20), at)
	}
	typeIn(a, " ")
	pointer(a, left, press_, cell(30), line(rowBars, 0))
	pointer(a, left, drag, cell(24), line(rowBars, 0))
	pointer(a, left, release, cell(24), line(rowBars, 0))
	if st := a.rv.stretch; math.Abs(st[0]-x.at(24)) > 1e-6 || math.Abs(st[1]-x.at(31)) > 1e-6 || math.Abs(a.s.heardAt()-x.at(24)) > 1e-3 {
		t.Errorf("a drag from step 30 to 24 chooses %v with the sound at %.3f, not %.3f to %.3f", st, a.s.heardAt(), x.at(24), x.at(31))
	}
	press(a, terminal.KeyEscape, 0)
	if a.rv.chosen() || len(a.rv.notes) > 0 {
		t.Error("esc keeps what was chosen")
	}
	pointer(a, left, press_, cell(4), line(rowBars, 1))
	if n := a.rv.notes; len(n) != 1 || n[0].part != "synth" || n[0].key < 0 || !strings.HasPrefix(rowOf(a, lineRow), " synth ") {
		t.Fatalf("a press on a note chooses %v, and the line says %q", n, rowOf(a, lineRow))
	}
	pointer(a, left, press_, cell(4), line(rowBars, 0), terminal.ModCtrl)
	if len(a.rv.notes) != 2 {
		t.Errorf("with ctrl another beside it makes %v", a.rv.notes)
	}
	typeIn(a, "v")
	if len(a.rv.notes) != 1 || a.rv.notes[0].part != "synth" {
		t.Errorf("v on one chosen leaves %v", a.rv.notes)
	}
	typeIn(a, ")")
	if math.Abs(a.rv.at-8) > 1e-3 {
		t.Errorf(") goes to step %g, not the next note's 8", a.rv.at)
	}
	col := cell(40)
	was := x.at(float64(col-d().x+a.rv.left) * a.rv.cellSteps(rp.rip.Meter))
	pointer(a, terminal.MouseBtnWheelUp, press_, col, line(rowBars, 0))
	pointer(a, terminal.MouseBtnWheelUp, press_, col, line(rowBars, 0))
	cs := a.rv.cellSteps(rp.rip.Meter)
	if now := x.at(float64(col-d().x+a.rv.left) * cs); cs != 0.25 || math.Abs(now-was) > 0.07 {
		t.Errorf("the wheel makes a cell %g steps, and %.3f s under the pointer %.3f", cs, was, now)
	}
	pointer(a, left, press_, 5, line(rowBars, -1))
	if a.rv.open {
		t.Error("a press on the opened row's name leaves it open")
	}
	pointer(a, left, press_, 5, line(rowLines, -1))
	if pointer(a, left, press_, 5, line(rowLines, -1)); a.rv.row != rowLines || !a.rv.open {
		t.Errorf("two presses on the lines' name: on %q, opened %v", a.rv.row, a.rv.open)
	}
}
