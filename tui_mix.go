package stapes

// The mix with the keys in it, from x in Synth's list: a cursor on its slots and
// their tracks, which mutes, solos, opens and empties what it is on, and the whole
// mix played, stopped and started over. Under 80 columns it has the width.

import (
	"fmt"
	"slices"
	"strings"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/color"
	"github.com/lixenwraith/terminal"
)

// openMix puts the keys in the mix, on the slot the list's selection plays in or would
func (a *tuiApp) openMix() {
	a.mixAt = mixRow{a.mixFrom(), -1}
	a.focus = focusMix
}

// mixOn is the mix's rows and which of them the cursor is on: its slot's, whatever the
// slots take up meanwhile, and of a track gone the slot's last
func (a *tuiApp) mixOn() (rows []mixRow, at int) {
	rows = a.mixRows()
	for i, r := range rows {
		if r.slot == a.mixAt.slot && r.trk <= a.mixAt.trk {
			at = i
		}
	}
	a.mixAt = rows[at]
	return rows, at
}

// mixKey takes the keys while they are in the mix
func (a *tuiApp) mixKey(ev terminal.Event, r rune) {
	rows, at := a.mixOn()
	row := rows[at]
	to := func(slot int) { a.mixAt = mixRow{min(max(slot, 0), audio.MusicSlots-1), -1} } // its title
	switch {
	case ev.Key == terminal.KeyDown || r == 'j':
		a.mixAt = rows[min(at+1, len(rows)-1)]
	case ev.Key == terminal.KeyUp || r == 'k':
		a.mixAt = rows[max(at-1, 0)]
	case ev.Key == terminal.KeyPageDown:
		to(row.slot + 1)
	case ev.Key == terminal.KeyPageUp && row.trk >= 0:
		to(row.slot)
	case ev.Key == terminal.KeyPageUp:
		to(row.slot - 1)
	case ev.Key == terminal.KeyHome || r == 'g':
		a.mixAt = rows[0]
	case ev.Key == terminal.KeyEnd || r == 'G':
		a.mixAt = rows[len(rows)-1]
	case r >= '0' && r < '0'+audio.MusicSlots:
		to(int(r - '0'))
	case r == ' ':
		a.mixPlay()
	case ev.Key == terminal.KeyEnter:
		a.mixEnter(row)
	case (r == 'm' || r == 's') && a.mixPattern(row.slot) == audio.PatternSilence && !(r == 'm' && a.sig.muted[row.slot]):
		fmt.Fprintf(a.log, "slot %d is empty: nothing in it to %s\n", row.slot, map[rune]string{'m': "mute", 's': "solo"}[r])
	case r == 'm' && row.trk < 0:
		a.muteSlot(row.slot)
	case r == 's' && row.trk < 0:
		a.soloSlot(row.slot)
	case r == 'm' || r == 's':
		a.toggleTrack(row.slot, row.trk, r == 's')
	case r == 'r':
		a.mixRestart()
	case isDelete(ev):
		a.mixTakeOut(row)
	case ev.Key == terminal.KeyEscape || r == 'x':
		if a.focus = focusMain; a.kind == kindPattern {
			a.cursorTo(patName(a.mixPattern(row.slot)))
		}
	}
}

// mixPlay is Space in the mix: the whole of it stops, or starts, a pattern or a song a
// key started ending with it
func (a *tuiApp) mixPlay() {
	switch {
	case a.musicOn():
		a.stopMusic()
	case a.s.slots == [audio.MusicSlots]audio.PatternID{}:
		fmt.Fprintln(a.log, "every slot is empty: enter on one makes a pattern in it")
	default:
		a.startMusic() // which says where the music is muted
	}
}

// mixRestart is r in the mix: over from bar 1, a song from its first, playing on where
// it played
func (a *tuiApp) mixRestart() {
	playing, song := a.musicOn() || a.s.alone != nil && a.s.alone.resume, a.s.song // or waits for what is heard alone
	if playing && song != nil {
		a.exec("song " + song.name + " play")
		return
	}
	if a.exec("music reset"); playing {
		a.startMusic()
	}
}

// mixPattern is the pattern a slot's rows are of: the one it sounds, or takes up next
func (a *tuiApp) mixPattern(slot int) audio.PatternID {
	id, asked := a.sig.slots[slot], a.s.slots[slot]
	if id == audio.PatternSilence || patName(asked) == a.otherName(patName(id), nil) { // one renamed sounds under its old name to the bar line
		return asked
	}
	return id
}

// mixEnter is Enter in the mix: the slot's pattern in hand, on the cursor's track, or in
// an empty slot a new one
func (a *tuiApp) mixEnter(row mixRow) {
	n := patName(a.mixPattern(row.slot))
	switch {
	case a.mixPattern(row.slot) == audio.PatternSilence:
		a.promptNewIn(row.slot)
	case !a.s.pats.has(n):
		fmt.Fprintf(a.log, "%s is in no document, so there is nothing of it to edit\n", n)
	default:
		if a.openEditor(n, focusGrid); a.ed != nil {
			a.ed.trk, a.ed.back = max(row.trk, 0), focusMix
			a.editClamp()
		}
	}
}

// mixTakeOut is Delete in the mix, which deletes no pattern: the slot's goes out of it
func (a *tuiApp) mixTakeOut(row mixRow) {
	switch now := a.mixPattern(row.slot); {
	case a.s.slots[row.slot] == audio.PatternSilence && now != audio.PatternSilence:
		fmt.Fprintf(a.log, "%s goes out of slot %d at its bar line already\n", patName(now), row.slot)
	case a.s.slots[row.slot] == audio.PatternSilence:
		fmt.Fprintf(a.log, "slot %d is empty\n", row.slot)
	case row.trk >= 0:
		opens := ""
		if a.s.pats.has(patName(now)) {
			opens = ", and enter opens it to edit"
		}
		fmt.Fprintf(a.log, "del on slot %d's own row takes its pattern out; m here mutes track %d%s\n", row.slot, row.trk, opens)
	case a.s.song != nil && a.sig.running: // which fills the slot again as it changes
		fmt.Fprintf(a.log, "%s fills the slots bar by bar: space stops it, and then del takes a pattern out\n", a.s.song.name)
	default:
		n := patName(a.s.slots[row.slot])
		if a.exec(fmt.Sprintf("slot %d -", row.slot)) == nil {
			switch a.stopIfClear(); {
			case now != audio.PatternSilence && patName(now) != n: // which sounded till its bar line
				fmt.Fprintf(a.log, "%s is out of the mix, and %s, which waited for its bar line, with it\n", patName(now), n)
			case a.s.pats.has(n):
				fmt.Fprintf(a.log, "%s is out of the mix · %d on its row of the list puts it back\n", n, row.slot)
			}
		}
	}
}

// muteSlot mutes a slot, or lets it sound again, its pattern playing on in time
func (a *tuiApp) muteSlot(slot int) {
	mute := "on"
	if a.s.eng.IsSlotMuted(slot) {
		mute = "off"
	}
	a.exec(fmt.Sprintf("mute slot %d %s", slot, mute))
}

// mixLine says what Enter does on the mix's row, and Space on the whole of it
func (a *tuiApp) mixLine() (string, color.RGB) {
	a.mixOn()
	row, th := a.mixAt, &a.theme
	n := patName(a.mixPattern(row.slot))
	enter := "enter opens " + n + " to edit"
	switch {
	case a.mixPattern(row.slot) == audio.PatternSilence:
		enter = fmt.Sprintf("enter makes a new pattern in slot %d", row.slot)
	case !a.s.pats.has(n) && (row.trk >= 0 || a.s.song != nil && a.sig.running): // del is the slot's row's, or the song fills it again
		enter = n + " is in no document"
	case !a.s.pats.has(n):
		enter = n + " is in no document: del takes it out"
	case row.trk >= 0:
		enter = fmt.Sprintf("enter opens %s on track %d", n, row.trk)
	}
	switch {
	case a.sig.running:
		return enter + " · space stops the mix", th.Fg
	case a.s.slots == [audio.MusicSlots]audio.PatternID{}:
		return enter, th.Fg
	case a.sig.musicMuted:
		return enter + " · the music is muted: :mute none lets space start it", th.Fg
	}
	return enter + " · space starts the mix", th.Fg
}

// mixBar is the mix's keys, those that work on the row the cursor is on
func (a *tuiApp) mixBar() []keyHelp {
	a.mixOn()
	row := a.mixAt
	keys := []keyHelp{{"↑↓", "move"}, {"space", "start"}, {"enter", "open"}, {"m", "mute"}, {"s", "solo"}, {"del", "take out"}, {"r", "from bar 1"},
		{"0-3", "to a slot"}}
	if a.sig.running {
		keys[1].what = "stop"
	}
	drop := ""
	switch {
	case a.mixPattern(row.slot) == audio.PatternSilence:
		keys[2].what, drop = "new", "m s del"
		if a.sig.muted[row.slot] {
			drop = "s del"
		}
	case row.trk >= 0 && a.sig.slots[row.slot] != a.s.slots[row.slot]: // the tracks' mutes are of the pattern to come
		drop = "m s del"
	case row.trk < 0 && a.s.slots[row.slot] == audio.PatternSilence: // on its way out
		drop = "del"
	case row.trk >= 0:
		keys[3].what, keys[4].what, drop = "mute track", "solo track", "del"
	}
	if (a.s.slots == [audio.MusicSlots]audio.PatternID{} || a.sig.musicMuted) && !a.sig.running {
		drop += " space r"
	}
	if a.s.song != nil && a.sig.running { // which fills the slots itself
		drop += " del"
	}
	if n := patName(a.mixPattern(row.slot)); n != "" && a.mixPattern(row.slot) != audio.PatternSilence && !a.s.pats.has(n) {
		drop += " enter"
	}
	return slices.DeleteFunc(keys, func(k keyHelp) bool { return slices.Contains(strings.Fields(drop), k.keys) })
}
