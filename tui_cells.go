package stapes

// A frame's cells on the terminal there is: a name in any script laid in the
// columns it takes, and what a color alone would mark marked without one.

import (
	"unicode"

	"github.com/lixenwraith/terminal"
	"github.com/lixenwraith/terminal/tui"
)

// flush hands the frame to the terminal
func (a *tuiApp) flush(w, h int) {
	for y := range h {
		widen(a.cells[y*w : (y+1)*w])
	}
	if a.colors == terminal.ColorMode16 || a.colors == terminal.ColorModeNone {
		a.unlit(a.colors == terminal.ColorModeNone)
	}
	a.term.Flush(a.cells, w, h)
}

// unlit shows in reverse video what a background alone marks, on a terminal that
// draws the palette's dark ones as one, or with none no background at all
func (a *tuiApp) unlit(none bool) {
	th := &a.theme
	for i := range a.cells {
		switch bg := a.cells[i].Bg; {
		case bg == th.CursorBg, none && (bg == th.Fg || bg == th.HeaderFg || bg == th.Selected):
			a.cells[i].Attrs |= terminal.AttrReverse
		}
	}
}

// unseen is whether a rune takes no column: a mark that joins the letter before it, or
// one that says how others are laid out
func unseen(r rune) bool { return unicode.In(r, unicode.M, unicode.Cf) }

// widen lays a row in the columns its runes take: a wide one in two cells, one unseen
// left out, and a control character, which a file's name can hold, a blank. What
// follows, up to the next run of blanks, moves over them, so a column after a padded
// name stays where it is.
func widen(row []terminal.Cell) {
	for x := 0; x < len(row); x++ {
		r := row[x].Rune
		if r != 0 && unicode.IsControl(r) {
			row[x].Rune = ' '
		}
		if r < 0xa0 || row[x].Attrs&terminal.AttrWide != 0 {
			continue
		}
		wide := terminal.RuneWidth(r) == 2
		if !wide && !unseen(r) {
			continue
		}
		end := x + 1 // the blank a wide rune takes, or the end a mark leaves one at; a line's cursor is no blank
		for end < len(row)-1 && !(row[end].Rune == ' ' && row[end+1].Rune == ' ' && row[end].Bg == row[end+1].Bg) {
			end++
		}
		switch {
		case !wide:
			blank := row[x]
			blank.Rune = ' '
			copy(row[x:], row[x+1:end])
			row[end-1] = blank
			x--
		case x+1 < len(row):
			copy(row[x+2:end+1], row[x+1:end])
			spacer := row[x]
			spacer.Rune, spacer.Attrs = 0, spacer.Attrs|terminal.AttrSpacer
			row[x].Attrs |= terminal.AttrWide
			row[x+1] = spacer
			x++
		}
	}
}

// columns is the cells a string takes once widen has laid it out
func columns(s string) int {
	n := 0
	for _, r := range s {
		switch {
		case r < 0xa0:
			n++
		case !unseen(r):
			n += max(terminal.RuneWidth(r), 1)
		}
	}
	return n
}

// fitName cuts a name to w cells in its middle, as names of one family differ at
// their ends
func fitName(s string, w int) string {
	for n := max(w, 1); ; n-- {
		if cut := tui.TruncateMiddle(s, n); columns(cut) <= w || n <= 1 {
			return cut
		}
	}
}
