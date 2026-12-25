package stapes

// A frame's cells on the terminal there is: a name in any script laid in the
// columns it takes, and what a color alone would mark marked without one.

import (
	"slices"
	"strings"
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

// unseen is whether a rune takes no column: a mark or a syllable's part that joins the
// letter before it, or one that says how others are laid out
func unseen(r rune) bool { return unicode.In(r, unicode.M, unicode.Cf) || r >= 0x1160 && r < 0x1200 }

// joined are the letters a mark written after them makes one rune with, and that rune:
// a file system may hold a name's accents apart
var joined = map[rune][2]string{
	0x300:  {"AEIOUaeiou", "ÀÈÌÒÙàèìòù"},
	0x301:  {"AEIOUYaeiouyCcNnRrSsZz", "ÁÉÍÓÚÝáéíóúýĆćŃńŔŕŚśŹź"},
	0x302:  {"AEIOUaeiouCcGgSsWwYy", "ÂÊÎÔÛâêîôûĈĉĜĝŜŝŴŵŶŷ"},
	0x303:  {"ANOanoIiUu", "ÃÑÕãñõĨĩŨũ"},
	0x304:  {"AaEeIiOoUu", "ĀāĒēĪīŌōŪū"},
	0x306:  {"AaEeGgIiOoUuиИ", "ĂăĔĕĞğĬĭŎŏŬŭйЙ"},
	0x307:  {"CcEeGgIZz", "ĊċĖėĠġİŻż"},
	0x308:  {"AEIOUaeiouyYеЕіІ", "ÄËÏÖÜäëïöüÿŸёЁїЇ"},
	0x30a:  {"AaUu", "ÅåŮů"},
	0x30b:  {"OoUu", "ŐőŰű"},
	0x30c:  {"CcDdEeLlNnRrSsTtZz", "ČčĎďĚěĽľŇňŘřŠšŤťŽž"},
	0x327:  {"CcGgSsTt", "ÇçĢģŞşŢţ"},
	0x328:  {"AaEeIiUu", "ĄąĘęĮįŲų"},
	0x3099: {"かきくけこさしすせそたちつてとはひふへほうカキクケコサシスセソタチツテトハヒフヘホウ", "がぎぐげござじずぜぞだぢづでどばびぶべぼゔガギグゲゴザジズゼゾダヂヅデドバビブベボヴ"},
	0x309a: {"はひふへほハヒフヘホ", "ぱぴぷぺぽパピプペポ"},
}

// join is the one rune a letter and what is written after it are, a mark or the next
// part of a Hangul syllable; 0 for none
func join(a, b rune) rune {
	const lead, vowel, tail, whole = 0x1100, 0x1161, 0x11a7, 0xac00
	set := joined[b]
	switch at := slices.Index([]rune(set[0]), a); {
	case at >= 0:
		return []rune(set[1])[at]
	case a >= lead && a < lead+19 && b >= vowel && b < vowel+21:
		return whole + ((a-lead)*21+b-vowel)*28
	case a >= whole && a < whole+19*21*28 && (a-whole)%28 == 0 && b > tail && b < tail+28:
		return a + b - tail
	}
	return 0
}

// widen lays a row in the columns its runes take: a wide one in two cells, one unseen
// joined to the letter before it or left out, and a control character, which a file's
// name can hold, a blank. What follows, up to the next run of blanks, moves over them,
// so a column after a padded name stays where it is.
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
			if p := x - 1; p >= 0 {
				if row[p].Attrs&terminal.AttrSpacer != 0 {
					p--
				}
				if one := join(row[p].Rune, r); one != 0 {
					row[p].Rune = one
				}
			}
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
// their ends; fitEnd cuts a string at its end and fitStart at its start
func fitName(s string, w int) string  { return fitBy(tui.TruncateMiddle, s, max(w, 1)) }
func fitEnd(s string, w int) string   { return fitBy(tui.Truncate, s, w) }
func fitStart(s string, w int) string { return fitBy(tui.TruncateLeft, s, w) }

// fitBy cuts a string to the most letters whose columns fit w
func fitBy(cut func(string, int) string, s string, w int) string {
	n := w
	for n > 0 && columns(cut(s, n)) > w {
		n--
	}
	return cut(s, n)
}

// fitLabel cuts a prompt's label to w cells in its longest word, a file's or an
// entry's name
func fitLabel(s string, w int) string {
	long := ""
	for f := range strings.FieldsSeq(s) {
		if columns(f) > columns(long) {
			long = f
		}
	}
	if over := columns(s) - w; over > 0 {
		s = strings.Replace(s, long, fitName(long, max(columns(long)-over, 8)), 1)
	}
	return fitName(s, w)
}

// wrapped breaks a string into rows of w cells at its blanks
func wrapped(s string, w int) []string {
	if columns(s) == tui.RuneLen(s) {
		return tui.WrapText(s, w)
	}
	var rows []string
	row, at := "", 0
	for word := range strings.SplitSeq(s, " ") {
		if n := columns(word); row != "" && at+1+n <= w {
			row, at = row+" "+word, at+1+n
			continue
		}
		if row != "" {
			rows = append(rows, row)
		}
		row, at = "", 0
		for _, r := range word { // which may be longer than a row
			n := columns(string(r))
			if at+n > w && row != "" {
				rows, row, at = append(rows, row), "", 0
			}
			row, at = row+string(r), at+n
		}
	}
	return append(rows, row)
}

// typedField draws a line's field, in as much of the row as leaves its wide letters
// their second cells
func typedField(row tui.Region, state *tui.TextFieldState, opts tui.TextFieldOpts) {
	for n := row.W; n > row.W/2; n-- {
		row.TextField(tui.NewTextFieldState(""), tui.TextFieldOpts{Theme: opts.Theme}) // blank to the row's end
		row.Sub(0, 0, n, 1).TextField(state, opts)
		wide := 0
		for _, c := range row.Cells[row.Y*row.TotalW+row.X:][:n] {
			if c.Rune >= 0xa0 && terminal.RuneWidth(c.Rune) == 2 {
				wide++
			}
		}
		if n+wide <= row.W {
			return
		}
	}
}
