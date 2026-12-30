package stapes

// The mouse in Rip, each thing it does a key's too: a press puts the cursor there, the
// sound with it, a drag chooses a stretch, the wheel zooms about the pointer, and a
// press on a note chooses it. Elsewhere the terminal keeps it, for its own selection.

import (
	"github.com/lixenwraith/terminal"
)

// ripDrawn is where the last frame drew a rip: its first cell's column, its first line's
// row, the cells of its timeline, its first ruler's row, and what each line is
type ripDrawn struct {
	x, y, w, ruler int
	lines          []ripDrawnLine
}

// ripDrawnLine is a line of the stack: a row, or a lane of the one opened, -1 for the
// row itself, and of a tall lane which of its lines
type ripDrawnLine struct{ row, lane, part int }

// mouseMode is what is asked of the terminal: presses, drags and the wheel while Rip
// shows a rip, else nothing
func (a *tuiApp) mouseMode() terminal.MouseMode {
	if a.view != viewRip || a.help || a.mode != modeNormal || a.tooSmall() {
		return terminal.MouseModeNone
	}
	return terminal.MouseModeClick | terminal.MouseModeDrag
}

// mouse takes an event of the pointer in Rip
func (a *tuiApp) mouse(ev terminal.Event) {
	rv, d := &a.rv, &a.rv.drawn
	rp := a.shown()
	if a.busy != "" || a.mode != modeNormal || a.help || a.view != viewRip || a.rv.tap != nil || rp == nil {
		return
	}
	a.lay(rp)
	m := rp.rip.Meter
	cs := rv.cellSteps(m)
	col := ev.MouseX - d.x
	at := float64(rv.left+min(max(col, 0), max(d.w-1, 0))) * cs
	step := func() float64 { return min(max(at, float64(rv.lo)), float64(rv.hi)-min(cs, 1)) }
	line := ev.MouseY - d.y
	switch {
	case ev.MouseBtn == terminal.MouseBtnWheelUp || ev.MouseBtn == terminal.MouseBtnWheelDown:
		if ev.MouseY < d.ruler {
			return
		}
		by := 1
		if ev.MouseBtn == terminal.MouseBtnWheelUp {
			by = -1
		}
		rv.zoomTo(rv.zoom+by, at, m)
		rv.wheeled = true
	case ev.MouseBtn == terminal.MouseBtnWheelLeft || ev.MouseBtn == terminal.MouseBtnWheelRight:
		by := max(d.w/8, 1)
		if ev.MouseBtn == terminal.MouseBtnWheelLeft {
			by = -by
		}
		rv.left += by
		rv.wheeled = true
	case ev.MouseBtn != terminal.MouseBtnLeft:
	case ev.MouseAction == terminal.MouseActionDrag && rv.pressed:
		x := axisOf(rp.rip)
		from, to := x.at(min(rv.pressAt, at)), x.at(max(rv.pressAt, at)+cs)
		if rv.dragged = rv.dragged || at != rv.pressAt; rv.dragged {
			rv.stretch, rv.stretchBy = [2]float64{max(from, 0), min(to, rp.seconds())}, "drag"
		}
	case ev.MouseAction == terminal.MouseActionRelease:
		if rv.pressed && rv.dragged { // the line at the stretch's start, where space then plays from
			rv.at = max(axisOf(rp.rip).step(rv.stretch[0]), float64(rv.lo))
			a.seek(rp)
		}
		rv.pressed, rv.dragged = false, false
	case ev.MouseAction == terminal.MouseActionPress && line >= 0 && line < len(d.lines) && col < 0:
		a.pressName(rp, d.lines[line])
	case ev.MouseAction == terminal.MouseActionPress && col >= 0 && col < d.w && ev.MouseY >= d.ruler && line < len(d.lines):
		a.ripOpen, a.ripNew = true, false
		rv.pressed, rv.dragged, rv.pressAt, rv.about = true, false, at, ""
		if line >= 0 && d.lines[line].lane >= 0 {
			if rv.lane = d.lines[line].lane; rv.noteLanes() && rv.lane < len(rv.curLanes()) { // the line a drag from here is about
				rv.about = rv.curLanes()[rv.lane].name
			}
			if more := ev.Modifiers&terminal.ModCtrl != 0; !a.chooseNote(rp, rv.lane, at, more) && !more {
				rv.notes = nil
			}
		}
		rv.at = step()
		a.seek(rp)
	}
}

// pressName is a press on a row's name, which puts the cursor on it and on the cursor's
// own opens or closes it, or on a lane's, which puts the cursor on that
func (a *tuiApp) pressName(rp *ripped, l ripDrawnLine) {
	rv := &a.rv
	in := a.ripOpen
	a.ripOpen, a.ripNew = true, false
	switch {
	case l.lane >= 0:
		rv.lane = l.lane
	case rv.open && l.row == rv.rowAt():
		rv.open = false
	case in && l.row == rv.rowAt() && len(rv.rows[l.row].lanes) > 0:
		rv.open, rv.lane = true, 0
	default:
		rv.row, rv.open, rv.lane = rv.rows[l.row].name, false, 0
	}
}

// keepInView holds the cells shown to the rip, and to the cursor unless the wheel has
// moved them from it
func (rv *ripView) keepInView(cc, w int, first, last int) {
	if !rv.wheeled {
		if cc < rv.left {
			rv.left = cc
		}
		if cc >= rv.left+w {
			rv.left = cc - w + 1
		}
	}
	rv.left = max(min(rv.left, last-w+1), first)
	rv.wheeled = rv.wheeled && (cc < rv.left || cc >= rv.left+w)
}
