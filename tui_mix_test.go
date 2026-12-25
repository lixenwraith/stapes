package stapes

import (
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/terminal"
)

// onMix presses x in the list and goes to a row of the mix
func onMix(t *testing.T, a *tuiApp, row mixRow) {
	t.Helper()
	if a.focus != focusMix {
		press(a, terminal.KeyRune, 'x')
	}
	a.mixAt = row
	press(a, terminal.KeyNone, 0)
	if a.mixAt != row || a.focus != focusMix {
		t.Fatalf("no row %v in the mix, or its keys are elsewhere (%d):\n%s", row, a.focus, screenOf(a))
	}
}

// ticks presses nothing until cond holds, as the frame's ticker does
func ticks(t *testing.T, a *tuiApp, what string, cond func() bool) {
	t.Helper()
	waitFor(t, func() bool { press(a, terminal.KeyNone, 0); return cond() }, what)
}

// marks are the rows of the screen a › stands on
func marks(a *tuiApp) (rows []int) {
	for y, l := range strings.Split(screenOf(a), "\n") {
		if strings.Contains(l, "›") {
			rows = append(rows, y)
		}
	}
	return rows
}

// TestTheMixTakesTheKeys: x in the list puts the keys in the mix, where Space stops and
// starts the whole of it, r starts it over, m and s mute and solo the slot or the
// track the cursor is on, Enter opens it to edit and in an empty slot makes a new one,
// del takes it out, and Esc goes back to the list on the slot's pattern.
func TestTheMixTakesTheKeys(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern pp", "set pp.track.0.instr kick", "add pp.track", "set pp.track.1.instr snare", "apply pp",
		"new pattern qq", "apply qq", "slot 0 pp", "slot 2 qq")
	ticks(t, a, "the slots were never taken up", func() bool { return a.s.eng.SlotPattern(2) == audio.PatternIDByName("qq") })
	press(a, terminal.KeyRune, 'x')
	if a.focus != focusMix || len(marks(a)) != 1 {
		t.Fatalf("x put the keys at %d, the cursor's marks on rows %v:\n%s", a.focus, marks(a), screenOf(a))
	}
	press(a, terminal.KeyRune, ' ')
	ticks(t, a, "space must start the mix", a.s.eng.IsMusicPlaying)
	shows(t, a, "a mix playing", lineRow, "space stops the mix")
	press(a, terminal.KeyRune, 'r')
	press(a, terminal.KeyRune, ' ')
	ticks(t, a, "space must stop the mix", func() bool { return !a.s.eng.IsMusicPlaying() })
	if log := logOf(a); !strings.Contains(log, "> music start") || !strings.Contains(log, "> music reset") || !strings.Contains(log, "> music stop") {
		t.Errorf("space, r and space ran:\n%s", log)
	}

	onMix(t, a, mixRow{0, 1})
	shows(t, a, "a track's row", lineRow, "enter opens pp on track 1 · space starts the mix")
	press(a, terminal.KeyRune, 'm')
	press(a, terminal.KeyRune, 's')
	if got := a.s.tracks[0]; got.muted != 1<<1 || got.soloed != 1<<1 {
		t.Errorf("m and s on track 1 of slot 0: muted %b soloed %b", got.muted, got.soloed)
	}
	press(a, terminal.KeyDelete, 0)
	if a.s.slots[0] != audio.PatternIDByName("pp") || !strings.Contains(rowOf(a, saidRow), "del on slot 0's own row") {
		t.Errorf("del on a track's row: %q", rowOf(a, saidRow))
	}
	press(a, terminal.KeyEnter, 0)
	if a.view != viewEdit || a.ed.name != "pp" || a.ed.trk != 1 {
		t.Fatalf("enter on track 1 opened %+v", a.ed)
	}
	press(a, terminal.KeyEscape, 0)
	if a.focus != focusMix || a.mixAt != (mixRow{0, 1}) {
		t.Errorf("esc went to %d, the mix's row %v", a.focus, a.mixAt)
	}

	press(a, terminal.KeyRune, '2')
	press(a, terminal.KeyRune, 's')
	waitFor(t, func() bool { return a.s.eng.IsSlotMuted(0) && !a.s.eng.IsSlotMuted(2) }, "s on slot 2 must mute the others")
	press(a, terminal.KeyRune, 's')
	waitFor(t, func() bool { return !a.s.eng.IsSlotMuted(0) }, "s again must let them sound")
	press(a, terminal.KeyDelete, 0)
	if a.s.slots[2] != audio.PatternSilence || !a.s.pats.has("qq") || !strings.Contains(rowOf(a, saidRow), "qq is out of the mix · 2 on its row") {
		t.Errorf("del on slot 2: %v in it, qq in the document %v, said %q", patName(a.s.slots[2]), a.s.pats.has("qq"), rowOf(a, saidRow))
	}

	onMix(t, a, mixRow{3, -1})
	shows(t, a, "an empty slot", lineRow, "enter makes a new pattern in slot 3")
	press(a, terminal.KeyRune, 'm')
	if a.s.eng.IsSlotMuted(3) || !strings.Contains(rowOf(a, saidRow), "slot 3 is empty") {
		t.Errorf("m on an empty slot muted it: %q", rowOf(a, saidRow))
	}
	press(a, terminal.KeyEnter, 0)
	answer(a, "deep")
	if a.view != viewEdit || a.slotOf("deep") != 3 {
		t.Fatalf("a new pattern in slot 3 stands in %d:\n%s", a.slotOf("deep"), logOf(a))
	}
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyEscape, 0)
	if a.focus != focusMain || a.selName() != "deep" {
		t.Errorf("esc from the mix went to %d on %q", a.focus, a.selName())
	}
}

// TestTheMixHasTheWidthOfANarrowScreen: under 80 columns x brings the mix up in the
// list's place, whole or a window that follows its cursor, the rows out of it counted,
// from a list of sounds too, and Esc puts the list back.
func TestTheMixHasTheWidthOfANarrowScreen(t *testing.T) {
	for _, size := range [][2]int{{minW, minH}, {79, 24}} {
		a := newApp(t, size[0], size[1])
		runs(t, a, "new sound ss")
		for slot := range audio.MusicSlots {
			n := fmt.Sprintf("p%d", slot)
			runs(t, a, "new pattern "+n)
			for trk := 1; trk < 4; trk++ {
				runs(t, a, "add "+n+".track", fmt.Sprintf("set %s.track.%d.instr kick", n, trk))
			}
			runs(t, a, "apply "+n, fmt.Sprintf("slot %d %s", slot, n))
		}
		ticks(t, a, "the slots were never taken up", func() bool { return len(a.mixRows()) == 20 })
		a.kind = kindSound
		press(a, terminal.KeyRune, 'x')
		shown := map[string]bool{}
		for i, row := range a.mixRows() {
			y := marks(a)
			want := fmt.Sprintf("slot %d", row.slot)
			if row.trk >= 0 {
				want = fmt.Sprintf("%d kick", row.trk)
			}
			lines := strings.Split(screenOf(a), "\n")
			if a.mixAt != row || len(y) != 1 || !strings.Contains(lines[y[0]], want) {
				t.Fatalf("%v, row %d (%v): the cursor's marks on rows %v:\n%s", size, i, row, y, screenOf(a))
			}
			if !strings.Contains(lines[2], "the mix · ") || a.h == minH && !strings.Contains(lines[2], "rows · ") {
				t.Fatalf("%v: the mix's line %q", size, lines[2])
			}
			for _, l := range lines[3 : a.h-footH] {
				if strings.HasPrefix(strings.TrimLeft(l, " ›"), "slot ") {
					shown[strings.TrimLeft(l, " ›")[:6]] = true
				}
			}
			press(a, terminal.KeyDown, 0)
		}
		if len(shown) != audio.MusicSlots {
			t.Errorf("%v: down the rows the mix showed %v", size, shown)
		}
		press(a, terminal.KeyEscape, 0)
		if a.focus != focusMain || a.kind != kindSound || a.selName() != "ss" || strings.Contains(screenOf(a), "the mix · ") {
			t.Errorf("%v: esc went to %d, list %d, on %q", size, a.focus, a.kind, a.selName())
		}
	}
}

// TestTheMixsCursorStaysOnItsSlot: a slot that takes up another pattern over the
// cursor's, with more tracks or fewer, leaves the cursor where it was, and one whose own
// track goes puts it on the slot's last, a mark on the screen all along.
func TestTheMixsCursorStaysOnItsSlot(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern one", "apply one", "new pattern three", "add three.track", "set three.track.1.instr snare", "add three.track", "set three.track.2.instr hihat", "apply three",
		"slot 0 one", "slot 2 three")
	ticks(t, a, "the slots were never taken up", func() bool { return len(a.mixRows()) == 8 })
	onMix(t, a, mixRow{2, 2})
	at := func(what string, row mixRow) {
		t.Helper()
		if y := marks(a); a.mixAt != row || len(y) != 1 {
			t.Errorf("%s: the cursor on %v, want %v, its marks on rows %v:\n%s", what, a.mixAt, row, y, screenOf(a))
		}
	}
	runs(t, a, "slot 0 three")
	ticks(t, a, "slot 0 was never taken up", func() bool { return len(a.mixRows()) == 10 })
	at("slot 0 with two tracks more", mixRow{2, 2})
	runs(t, a, "slot 2 one")
	ticks(t, a, "slot 2 was never taken up", func() bool { return len(a.mixRows()) == 8 })
	at("slot 2 with one track", mixRow{2, 0})
	runs(t, a, "slot 2 -")
	ticks(t, a, "slot 2 was never cleared", func() bool { return len(a.mixRows()) == 7 })
	at("slot 2 empty", mixRow{2, -1})
}

// TestADeletionLeavesTheMixWhereItIs: the frame that shows the list without its last
// pattern, just deleted in its grid, shows the mix from the slot of the one before it.
func TestADeletionLeavesTheMixWhereItIs(t *testing.T) {
	a := newApp(t, 79, 20)
	for slot, n := range []string{"pa", "pb", "pc", "pd"} {
		runs(t, a, "new pattern "+n, "add "+n+".track", "set "+n+".track.1.instr kick", "apply "+n, fmt.Sprintf("slot %d %s", slot, n))
	}
	runs(t, a, "new pattern last", "del last.track.0")
	ticks(t, a, "the slots were never taken up", func() bool { return len(a.mixRows()) == 12 })
	a.openEditor("last", focusGrid)
	press(a, terminal.KeyDelete, 0)
	press(a, terminal.KeyDelete, 0)
	was := screenOf(a)
	press(a, terminal.KeyNone, 0)
	if now := screenOf(a); a.selName() != "pd" || !strings.Contains(was, "slot 3 bass") || now != was {
		t.Errorf("on %q the frame of the deletion:\n%s\nand the next:\n%s", a.selName(), was, now)
	}
}

// TestTheMixGoesByWhatSoundsUnderASong: while a song plays, whose next bar the slots are
// asked ahead, the pattern a slot sounds is the one in the mix, Enter in the mix opens
// it on the cursor's track, and no key of a track is offered that would act on the next.
func TestTheMixGoesByWhatSoundsUnderASong(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern now", "add now.track", "set now.track.1.instr snare", "apply now", "new pattern next", "apply next", "slot 0 now", "music start")
	ticks(t, a, "now must sound", func() bool { return a.sig.running && a.s.eng.SlotPattern(0) == audio.PatternIDByName("now") })
	a.s.song = playingSong("tune")
	a.s.slots[0] = audio.PatternIDByName("next") // as conduct asks a bar ahead
	a.s.song.bars[a.s.song.next-1] = a.s.slots
	if a.slotOf("now") != 0 || a.slotOf("next") >= 0 || a.waits(0) {
		t.Errorf("under a song now stands in slot %d, next in %d, waiting %v", a.slotOf("now"), a.slotOf("next"), a.waits(0))
	}
	onMix(t, a, mixRow{0, 1})
	shows(t, a, "a track under a song", lineRow, "enter opens now on track 1")
	if bar := rowOf(a, -2) + rowOf(a, -1); strings.Contains(bar, "mute track") {
		t.Errorf("a track's mute offered while its slot changes: %q", bar)
	}
	press(a, terminal.KeyEnter, 0)
	if a.ed == nil || a.ed.name != "now" || a.ed.trk != 1 {
		t.Errorf("enter opened %+v", a.ed)
	}
}

// TestRStartsTheMixOver: r in the mix goes on from bar 1, playing where it played and
// stopped where it stood.
func TestRStartsTheMixOver(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern now", "apply now", "slot 0 now")
	press(a, terminal.KeyRune, 'x')
	press(a, terminal.KeyRune, 'r')
	if a.s.eng.IsMusicPlaying() || strings.Contains(logOf(a), "> music start") {
		t.Errorf("r on a mix that stands started it:\n%s", logOf(a))
	}
	press(a, terminal.KeyRune, ' ')
	ticks(t, a, "a step must pass", func() bool { return a.sig.running && a.sig.step > 0 })
	press(a, terminal.KeyRune, 'r')
	ticks(t, a, "r must go on playing", func() bool { return a.sig.running && a.sig.bar == 0 })
	if !strings.HasSuffix(logOf(a), "> music reset\n> music start") {
		t.Errorf("r ran:\n%s", logOf(a))
	}
}

// TestAStoppedMixShowsWhatItWillPlay: a change that waited for its bar line as the mix was
// stopped is taken then, so that the list, the mix and the next start agree.
func TestAStoppedMixShowsWhatItWillPlay(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern one", "apply one", "new pattern two", "apply two", "slot 0 one", "music start")
	ticks(t, a, "one must sound", func() bool { return a.sig.running && a.s.eng.SlotPattern(0) == audio.PatternIDByName("one") })
	runs(t, a, "slot 0 two 250 q")
	onMix(t, a, mixRow{0, -1})
	press(a, terminal.KeyRune, ' ')
	ticks(t, a, "slot 0 must take two", func() bool {
		return !a.s.eng.IsMusicPlaying() && a.s.eng.SlotPattern(0) == audio.PatternIDByName("two")
	})
}

// TestUndoOfADeletionNamesWhatItGivesBack: a pattern deleted out of its slot comes back to
// the list, and undo says so of it alone, as the slot stays empty.
func TestUndoOfADeletionNamesWhatItGivesBack(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern one", "apply one", "slot 0 one", "music start")
	a.cursorTo("one")
	press(a, terminal.KeyDelete, 0)
	press(a, terminal.KeyDelete, 0)
	press(a, terminal.KeyCtrlZ, 0)
	if got := strings.TrimSpace(rowOf(a, saidRow)); got != "undid del: one back to 1 track" || !a.s.pats.has("one") {
		t.Errorf("undo said %q", got)
	}
}

// TestEnterOnAPatternThatWaitsKeepsWhatPlays: a pattern put in another's place and taken
// back before the bar line leaves the other playing on, as the line says.
func TestEnterOnAPatternThatWaitsKeepsWhatPlays(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern one", "apply one", "new pattern two", "apply two", "slot 0 one", "music start")
	one := audio.PatternIDByName("one")
	ticks(t, a, "one must sound", func() bool { return a.sig.running && a.s.eng.SlotPattern(0) == one })
	runs(t, a, "slot 0 two 250 q")
	a.cursorTo("two")
	shows(t, a, "a pattern that waits", lineRow, "enter has one play on, where two waits for its bar line")
	press(a, terminal.KeyEnter, 0)
	if a.s.slots[0] != one || !a.s.eng.IsMusicPlaying() || a.s.eng.SlotPattern(0) != one {
		t.Errorf("slot 0 is asked for %s, sounds %s, playing %v", patName(a.s.slots[0]), patName(a.s.eng.SlotPattern(0)), a.s.eng.IsMusicPlaying())
	}
}

// TestTheMixsLineSaysWhereItCannotSound: a muted music is no mix Space starts, and a
// song's slot no one del empties, and either is said.
func TestTheMixsLineSaysWhereItCannotSound(t *testing.T) {
	a := newApp(t, 120, 30)
	runs(t, a, "slot 0 beat_basic", "mute music")
	onMix(t, a, mixRow{0, -1})
	shows(t, a, "a muted music", lineRow, "the music is muted: :mute none lets space start it")
	runs(t, a, "mute none", "music start")
	ticks(t, a, "the mix must run", func() bool { return a.sig.running })
	a.s.song = playingSong("tune")
	press(a, terminal.KeyDelete, 0)
	shows(t, a, "del under a song", saidRow, "tune fills the slots bar by bar: space stops it, and then del takes a pattern out")
	if a.slotOf("beat_basic") != 0 {
		t.Error("the slot is emptied")
	}
}

// TestEnterTakesAPatternOutOfEverySlot: a pattern a line put in two slots goes out of the
// mix by one Enter, as the line over the keys says.
func TestEnterTakesAPatternOutOfEverySlot(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern one", "apply one", "slot 1 one", "slot 3 one")
	a.cursorTo("one")
	shows(t, a, "a pattern in two slots", lineRow, "enter takes one out of the mix")
	press(a, terminal.KeyEnter, 0)
	if a.slotOf("one") >= 0 {
		t.Errorf("slot %d still holds it", a.slotOf("one"))
	}
}

// TestASongStoppedLeavesWhatSounded: a song stopped inside a bar leaves its slots with
// what sounded, in the list as in the mix, and nothing it asked for its next bar.
func TestASongStoppedLeavesWhatSounded(t *testing.T) {
	for _, stop := range []func(a *tuiApp){func(a *tuiApp) { a.hearSel() }, func(a *tuiApp) { a.stopMusic() }} {
		a := newApp(t, 100, 30)
		runs(t, a, "new pattern one", "apply one", "new pattern two", "apply two")
		a.s.songs.put(&audio.SongDef{Name: "tune", BPM: 60, Root: 40, Scale: "minor", Bars: [][]string{{"one", "", "", ""}, {"two", "", "", ""}, {"one", "", "", ""}}}, true)
		a.exec("song tune play")
		settle(t, a)
		one, two := audio.PatternIDByName("one"), audio.PatternIDByName("two")
		ticks(t, a, "the song must ask its second bar", func() bool { return a.s.slots[0] == two && a.s.eng.SlotPattern(0) == one })
		press(a, terminal.KeyEnd, 0)
		stop(a)
		a.render()
		waitFor(t, func() bool { return !a.s.eng.IsMusicPlaying() }, "the song must stop")
		if a.s.slots[0] != one || a.s.eng.SlotPattern(0) != one || a.slotOf("one") != 0 {
			t.Errorf("slot 0 is asked for %s and holds %s", patName(a.s.slots[0]), patName(a.s.eng.SlotPattern(0)))
		}
	}
}

// TestAPatternAKeyPutInUnderASongIsInTheMix: a pattern put in a slot while a song plays is
// in the mix from the key on, waiting for its bar line, and goes out by the same key.
func TestAPatternAKeyPutInUnderASongIsInTheMix(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern one", "apply one", "new pattern mine", "apply mine")
	a.s.songs.put(&audio.SongDef{Name: "tune", BPM: 60, Root: 40, Scale: "minor", Bars: [][]string{{"one", "", "", ""}, {"one", "", "", ""}, {"one", "", "", ""}}}, true)
	a.exec("song tune play")
	settle(t, a)
	ticks(t, a, "the song must play", func() bool { return a.sig.running && a.s.song != nil && a.s.song.begun })
	a.cursorTo("mine")
	press(a, terminal.KeyRune, '2')
	if !a.inMix("mine") || a.slotOf("mine") != 2 || strings.Contains(rowOf(a, lineRow), "in place of mine") {
		t.Errorf("slot %d, the line %q", a.slotOf("mine"), rowOf(a, lineRow))
	}
	press(a, terminal.KeyRune, '2')
	if a.inMix("mine") {
		t.Errorf("still in slot %d", a.slotOf("mine"))
	}
}

// TestADeletionOfWhatWaitsKeepsWhatPlays: del del on a pattern that waits in another's
// place leaves the other playing on.
func TestADeletionOfWhatWaitsKeepsWhatPlays(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "bpm 60", "new pattern one", "apply one", "new pattern two", "apply two", "slot 0 one", "music start")
	one := audio.PatternIDByName("one")
	ticks(t, a, "one must sound", func() bool { return a.sig.running && a.s.eng.SlotPattern(0) == one })
	runs(t, a, "slot 0 two 250 q")
	a.cursorTo("two")
	press(a, terminal.KeyDelete, 0)
	press(a, terminal.KeyDelete, 0)
	if a.s.pats.has("two") || a.s.slots[0] != one || !a.s.eng.IsMusicPlaying() {
		t.Errorf("two there %v, slot 0 asked for %s, playing %v", a.s.pats.has("two"), patName(a.s.slots[0]), a.s.eng.IsMusicPlaying())
	}
}

// TestRStartsAMixThatWaits: r while the mix waits for a pattern heard alone starts it over
// from bar 1, as one that plays.
func TestRStartsAMixThatWaits(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern one", "apply one", "new pattern two", "apply two", "slot 0 one", "music start")
	waitFor(t, a.s.eng.IsMusicPlaying, "the mix must run")
	runs(t, a, "play two")
	if a.s.alone == nil || !a.s.alone.resume {
		t.Fatal("no mix waits")
	}
	waitFor(t, func() bool { return !a.s.eng.IsMusicPlaying() }, "the mix must wait")
	onMix(t, a, mixRow{0, -1})
	press(a, terminal.KeyRune, 'r')
	waitFor(t, a.s.eng.IsMusicPlaying, "r must start the mix that waited")
}

// TestDelInTheMixNamesWhatGoes: del on a slot whose pattern another waits to follow takes
// both out and says so, and enter on one renamed opens it under its new name.
func TestDelInTheMixNamesWhatGoes(t *testing.T) {
	a := newApp(t, 120, 30)
	runs(t, a, "bpm 60", "new pattern one", "apply one", "new pattern two", "apply two", "slot 0 one", "music start")
	one := audio.PatternIDByName("one")
	ticks(t, a, "one must sound", func() bool { return a.sig.running && a.sig.slots[0] == one })
	runs(t, a, "slot 0 two 250 q")
	onMix(t, a, mixRow{0, -1})
	press(a, terminal.KeyDelete, 0)
	shows(t, a, "del", saidRow, "one is out of the mix, and two, which waited for its bar line, with it")
	runs(t, a, "slot 0 one", "music start")
	ticks(t, a, "one must sound again", func() bool { return a.sig.running && a.sig.slots[0] == one })
	line(a, "mv one uno")
	onMix(t, a, mixRow{0, -1})
	press(a, terminal.KeyEnter, 0)
	if a.ed == nil || a.ed.name != "uno" {
		t.Errorf("enter opened %v: %q", a.ed, rowOf(a, saidRow))
	}
}

// TestAStoppedMixAgreesWithTheListHoweverItStopped: a change that waited for its bar line
// is taken as the mix stops, by a line as by a key.
func TestAStoppedMixAgreesWithTheListHoweverItStopped(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "bpm 60", "new pattern one", "apply one", "new pattern two", "apply two", "slot 0 one", "music start")
	one, two := audio.PatternIDByName("one"), audio.PatternIDByName("two")
	ticks(t, a, "one must sound", func() bool { return a.sig.running && a.s.eng.SlotPattern(0) == one })
	runs(t, a, "slot 0 two 250 q")
	line(a, "music stop")
	ticks(t, a, "slot 0 must hold two", func() bool { return a.s.eng.SlotPattern(0) == two })
	if said, _, _ := a.log.newest(); strings.Contains(said, "slot 0 <-") {
		t.Errorf("the settling is the last word: %q", said)
	}
	line(a, "music start")
	ticks(t, a, "two must sound", func() bool { return a.sig.running && a.s.eng.SlotPattern(0) == two })
	runs(t, a, "slot 0 one 250 q", "slot 0 two 250 q", "slot 0 - 250 q") // the slots as they were settled once
	line(a, "music stop")
	ticks(t, a, "slot 0 must be empty", func() bool { return a.s.eng.SlotPattern(0) == audio.PatternSilence })
}

// TestAPatternPutWhereItsSongTakesItIsSaidToWait: enter under a song on the pattern of its
// next bar says it waits, not that it goes in its own place, and enter again takes it back;
// without the key the line names what sounds.
func TestAPatternPutWhereItsSongTakesItIsSaidToWait(t *testing.T) {
	a := newApp(t, 140, 30)
	runs(t, a, "new pattern one", "set one.role rhythm", "apply one", "new pattern two", "set two.role rhythm", "add two.track", "set two.track.1.instr snare", "apply two")
	a.s.songs.put(&audio.SongDef{Name: "tune", BPM: 40, Root: 40, Scale: "minor", Bars: [][]string{{"two", "", "", ""}, {"one", "", "", ""}, {"two", "", "", ""}}}, true)
	a.exec("song tune play")
	settle(t, a)
	one, two := audio.PatternIDByName("one"), audio.PatternIDByName("two")
	ticks(t, a, "the song must ask its second bar", func() bool { return a.s.slots[0] == one && a.sig.slots[0] == two })
	a.cursorTo("one")
	a.render()
	shows(t, a, "before", lineRow, "enter puts one in slot 0, in place of two")
	press(a, terminal.KeyEnter, 0)
	shows(t, a, "after", lineRow, "enter has two play on, where one waits for its bar line")
	press(a, terminal.KeyEnter, 0)
	shows(t, a, "taken back", lineRow, "enter puts one in slot 0, in place of two")
	a.cursorTo("two")
	press(a, terminal.KeyRune, 'e')
	press(a, terminal.KeyRune, 'm')
	if said := rowOf(a, saidRow); strings.Contains(said, "with its tracks as they were") {
		t.Errorf("m on the pattern that sounds: %q", said)
	}
}

// TestADeletionClearsEachSlot: del del on a pattern a line put in two slots takes it out
// of both.
func TestADeletionClearsEachSlot(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern one", "apply one", "new pattern two", "apply two", "slot 0 one", "slot 2 one", "slot 3 two", "music start")
	a.cursorTo("one")
	press(a, terminal.KeyDelete, 0)
	press(a, terminal.KeyDelete, 0)
	if a.s.pats.has("one") || a.s.slots[0] != audio.PatternSilence || a.s.slots[2] != audio.PatternSilence {
		t.Errorf("one there %v, the slots %v", a.s.pats.has("one"), a.s.slots)
	}
}

// TestATypedUndoIsTheKeys: undo typed over a pattern in the mix takes it out as ^Z does,
// and a load after a rename puts nothing in the mix by the name the rename took.
func TestATypedUndoIsTheKeys(t *testing.T) {
	a := newApp(t, 100, 30)
	other := filepath.Join(t.TempDir(), "other.toml")
	runs(t, a, "new pattern one", "save pattern "+other, "mv one uno")
	a.s.closeEdit(true)
	runs(t, a, "new pattern mine", "apply mine")
	a.s.closeEdit(true)
	runs(t, a, "slot 0 mine", "music start")
	a.s.closeEdit(true)
	for a.s.pats.has("mine") {
		if err := a.exec("undo"); err != nil {
			t.Fatal(err)
		}
	}
	if a.s.slots[0] != audio.PatternSilence {
		t.Errorf("slot 0 holds %s, in no document", patName(a.s.slots[0]))
	}
	b := newApp(t, 100, 30)
	runs(t, b, "new pattern one", "apply one", "slot 0 one", "music start")
	b.exec("mv one uno")
	b.exec("load pattern " + other)
	if !b.s.pats.has("one") || b.s.slots[0] != audio.PatternSilence {
		t.Errorf("after a load slot 0 is asked for %s", patName(b.s.slots[0]))
	}
}

// TestWhatWaitedLeavesWhatSounds: a pattern that waits in another's place, taken back by
// an undo or put in another slot, leaves what sounds there playing on.
func TestWhatWaitedLeavesWhatSounds(t *testing.T) {
	for _, undone := range []bool{true, false} {
		a := newApp(t, 100, 30)
		runs(t, a, "bpm 40", "new pattern one", "apply one", "slot 0 one", "music start")
		one := audio.PatternIDByName("one")
		ticks(t, a, "one must sound", func() bool { return a.sig.running && a.s.eng.SlotPattern(0) == one })
		a.s.closeEdit(true)
		a.exec("new pattern two")
		a.s.closeEdit(true)
		a.cursorTo("two")
		press(a, terminal.KeyRune, '0')
		if a.s.slots[0] != audio.PatternIDByName("two") || a.sig.slots[0] != one {
			t.Fatalf("two does not wait: %v, sounding %v", a.s.slots, a.sig.slots)
		}
		if undone {
			for a.s.pats.has("two") {
				press(a, terminal.KeyCtrlZ, 0)
			}
		} else {
			press(a, terminal.KeyRune, '2')
		}
		if a.s.slots[0] != one || !a.s.eng.IsMusicPlaying() {
			t.Errorf("undone %v: slot 0 is asked for %s, playing %v", undone, patName(a.s.slots[0]), a.s.eng.IsMusicPlaying())
		}
	}
}

// TestARenameIsFollowedInEverySlot: a pattern renamed plays on under its new name in both
// slots a line put it in, and in the slot lent for a take, which gets it back.
func TestARenameIsFollowedInEverySlot(t *testing.T) {
	a := inGrid(t, 100, 30, "new pattern was", "apply was", "slot 0 was", "slot 1 was", "music start", "new pattern p", "set p.role rhythm", "apply p")
	was, p := audio.PatternIDByName("was"), audio.PatternIDByName("p")
	ticks(t, a, "was must sound", func() bool { return a.s.eng.SlotPattern(0) == was })
	press(a, terminal.KeyRune, 'i')
	press(a, terminal.KeyEnter, 0)
	ticks(t, a, "p must sound for the take", func() bool { return a.s.eng.SlotPattern(0) == p })
	a.exec("mv was is")
	is := audio.PatternIDByName("is")
	if a.s.slots[1] != is {
		t.Errorf("slot 1 is asked for %s", patName(a.s.slots[1]))
	}
	press(a, terminal.KeyRune, 'z')
	press(a, terminal.KeyEnter, 0)
	if a.s.slots[0] != is {
		t.Errorf("the slot lent is asked for %s", patName(a.s.slots[0]))
	}
}

// TestAPatternOnItsWayOutIsSaidToGo: the grid's title of a pattern that sounds on to its
// bar line says when it goes, and the mix's keys offer no del where a song fills the slots.
func TestAPatternOnItsWayOutIsSaidToGo(t *testing.T) {
	a := newApp(t, 140, 30)
	runs(t, a, "bpm 40", "new pattern one", "apply one", "new pattern two", "apply two", "slot 0 one", "slot 2 two", "music start")
	one := audio.PatternIDByName("one")
	ticks(t, a, "one must sound", func() bool { return a.sig.running && a.sig.slots[0] == one })
	runs(t, a, "slot 0 - 250 q")
	a.cursorTo("one")
	press(a, terminal.KeyRune, 'e')
	a.render()
	if a.sig.slots[0] == one {
		shows(t, a, "the title", 1, "out of slot 0 at its bar line")
	}
	press(a, terminal.KeyEscape, 0)
	a.s.songs.put(&audio.SongDef{Name: "tune", BPM: 60, Root: 40, Scale: "minor", Bars: [][]string{{"two", "", "", ""}, {"two", "", "", ""}}}, true)
	onMix(t, a, mixRow{2, -1})
	if bar := rowOf(a, -2) + rowOf(a, -1); !strings.Contains(bar, "del take out") {
		t.Errorf("no del in the mix: %q", bar)
	}
	a.exec("song tune play")
	settle(t, a)
	ticks(t, a, "the song must play", func() bool { return a.sig.running && a.s.song != nil && a.s.song.begun })
	onMix(t, a, mixRow{0, -1})
	if bar := rowOf(a, -2) + rowOf(a, -1); strings.Contains(bar, "del take out") {
		t.Errorf("del offered under a song: %q", bar)
	}
}

// TestAnEditOfWhatPlaysIsStarred: a pattern in the mix edited and not applied has its star
// beside its slot's number, on the cursor's row and off it.
func TestAnEditOfWhatPlaysIsStarred(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern one", "new pattern two", "apply all", "slot 0 one", "slot 2 two")
	for _, c := range []string{"one", "two"} {
		a.cursorTo(c)
		a.render()
		if scr := screenOf(a); strings.Contains(scr, "*") {
			t.Errorf("nothing is edited:\n%s", scr)
		}
	}
	runs(t, a, "set one.steps 32")
	for c, row := range map[string]string{"one": "›0*one ", "two": " 0*one "} {
		a.cursorTo(c)
		a.render()
		if scr := screenOf(a); !strings.Contains(scr, row) || strings.Contains(scr, "2*two") {
			t.Errorf("on %s no %q:\n%s", c, row, scr)
		}
	}
}

// TestAKeyTwiceInOneBufferActsTwice: a second press that comes before the audio thread
// took the first goes by what was asked: enter enter leaves the mix stopped and empty, and
// space space in the mix leaves it playing.
func TestAKeyTwiceInOneBufferActsTwice(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern one", "apply one")
	a.cursorTo("one")
	press(a, terminal.KeyEnter, 0)
	press(a, terminal.KeyEnter, 0)
	time.Sleep(4 * audio.AudioBufferDuration)
	if a.s.eng.IsMusicPlaying() || a.s.slots != [audio.MusicSlots]audio.PatternID{} {
		t.Errorf("enter enter: playing %v, the slots %v", a.s.eng.IsMusicPlaying(), a.s.slots)
	}
	press(a, terminal.KeyEnter, 0)
	waitFor(t, a.s.eng.IsMusicPlaying, "the mix must play")
	onMix(t, a, mixRow{2, -1})
	press(a, terminal.KeyRune, ' ')
	press(a, terminal.KeyRune, ' ')
	time.Sleep(4 * audio.AudioBufferDuration)
	if !a.s.eng.IsMusicPlaying() {
		t.Errorf("space space: %q", rowOf(a, saidRow))
	}
}

// TestASongsPatternsTakenOutStayOut: a load over a song that plays, and enter on the one
// pattern it sounds, leave every slot empty, as the words say.
func TestASongsPatternsTakenOutStayOut(t *testing.T) {
	for _, load := range []bool{true, false} {
		a := newApp(t, 140, 30)
		other := filepath.Join(t.TempDir(), "other.toml")
		runs(t, a, "new pattern alien", "save pattern "+other, "del alien", "new pattern one", "set one.role rhythm", "apply one")
		a.s.songs.put(&audio.SongDef{Name: "tune", BPM: 60, Root: 40, Scale: "minor", Bars: [][]string{{"one", "", "", ""}, {"one", "", "", ""}}}, true)
		a.exec("song tune play")
		settle(t, a)
		ticks(t, a, "the song must play", func() bool { return a.sig.running && a.s.song != nil && a.s.song.begun })
		if load {
			a.exec("load pattern " + other)
		} else {
			a.cursorTo("one")
			press(a, terminal.KeyEnter, 0)
		}
		empty := [audio.MusicSlots]audio.PatternID{}
		ticks(t, a, "the mix must stop", func() bool { return !a.sig.running })
		if a.s.slots != empty || a.sig.slots != empty {
			t.Errorf("load %v: the slots are asked for %v and hold %v", load, a.s.slots, a.sig.slots)
		}
	}
}

// playingOne is a mix at a slow tempo in which one sounds in slot 0, two and three beside
// it in the list
func playingOne(t *testing.T) (a *tuiApp, one, two audio.PatternID) {
	t.Helper()
	a = newApp(t, 140, 30)
	runs(t, a, "bpm 40", "new pattern one", "new pattern two", "new pattern three", "apply all", "slot 0 one", "music start")
	one, two = audio.PatternIDByName("one"), audio.PatternIDByName("two")
	ticks(t, a, "one must sound", func() bool { return a.sig.running && a.s.eng.SlotPattern(0) == one })
	return a, one, two
}

// TestAKeysSlotStaysAsASongStops: a pattern a key put in a slot under a song is there when
// the song is stopped before its bar line, and what the song asked for its next bar is not.
func TestAKeysSlotStaysAsASongStops(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern one", "new pattern two", "new pattern mine", "apply all")
	a.s.songs.put(&audio.SongDef{Name: "tune", BPM: 40, Root: 40, Scale: "minor", Bars: [][]string{{"one", "", "", ""}, {"two", "", "", ""}, {"one", "", "", ""}}}, true)
	a.exec("song tune play")
	settle(t, a)
	one, two := audio.PatternIDByName("one"), audio.PatternIDByName("two")
	ticks(t, a, "the song must ask its second bar", func() bool { return a.s.slots[0] == two && a.sig.slots[0] == one })
	a.cursorTo("mine")
	press(a, terminal.KeyRune, '1')
	line(a, "music stop")
	if a.s.slots != [audio.MusicSlots]audio.PatternID{one, audio.PatternIDByName("mine")} {
		t.Errorf("the slots are asked for %v", a.s.slots)
	}
}

// TestAScriptTakesWhatItLoadsAwayOutOfTheMix: a script that loads another document, or
// deletes what plays, leaves no pattern playing that no list holds, and says so.
func TestAScriptTakesWhatItLoadsAwayOutOfTheMix(t *testing.T) {
	a, _, _ := playingOne(t)
	script := filepath.Join(t.TempDir(), "t.slab")
	writeFile(t, script, "del one\n")
	a.exec("run " + script)
	settle(t, a)
	if a.s.slots[0] != audio.PatternSilence {
		t.Errorf("slot 0 is asked for %s", patName(a.s.slots[0]))
	}
	a.render()
	shows(t, a, "after it", saidRow, "one out of the mix, in no document now")
	a, _, _ = playingOne(t)
	other := filepath.Join(filepath.Dir(script), "other.toml")
	writeFile(t, other, "[[pattern]]\nname = \"alien\"\nsteps = 16\n")
	writeFile(t, script, "load pattern other.toml\n")
	a.exec("run " + script)
	settle(t, a)
	a.render()
	shows(t, a, "a load of a script's over unsaved patterns", saidRow, "^Z brings back what was not saved", "one out of the mix")
	a, _, _ = playingOne(t)
	writeFile(t, script, "mv one uno\n")
	a.exec("run " + script)
	settle(t, a)
	if n := patName(a.s.slots[0]); n != "uno" || !a.musicOn() {
		t.Errorf("renamed by a script: slot 0 is asked for %s, the mix plays %v", n, a.musicOn())
	}
}

// TestASongEndsWithItsDocument: a song whose patterns a load takes away stops, no pattern
// of it left in a slot though its next bar leaves the slot empty.
func TestASongEndsWithItsDocument(t *testing.T) {
	a := newApp(t, 140, 30)
	other := filepath.Join(t.TempDir(), "other.toml")
	writeFile(t, other, "[[pattern]]\nname = \"alien\"\nsteps = 16\n")
	runs(t, a, "new pattern one", "new pattern two", "apply all")
	a.s.songs.put(&audio.SongDef{Name: "tune", BPM: 40, Root: 40, Scale: "minor", Bars: [][]string{{"one", "", "", ""}, {"", "two", "", ""}, {"one", "", "", ""}}}, true)
	a.exec("song tune play")
	settle(t, a)
	one, two := audio.PatternIDByName("one"), audio.PatternIDByName("two")
	ticks(t, a, "the song must ask its second bar", func() bool { return a.s.slots[1] == two && a.sig.slots[0] == one })
	line(a, "load pattern "+other)
	if a.s.song != nil || a.s.slots != [audio.MusicSlots]audio.PatternID{} {
		t.Errorf("the song plays %v, the slots are asked for %v", a.s.song != nil, a.s.slots)
	}
	shows(t, a, "the row", saidRow, "tune stopped: one, two in no document now · 1 pattern(s) loaded")
}

// TestWhatSoundsIsGivenBackOnce: a wait taken back gives the slot what sounds there under
// the name it has now, but not one a key has moved to another slot, and one whose edit does
// not apply as it sounds.
func TestWhatSoundsIsGivenBackOnce(t *testing.T) {
	a, one, two := playingOne(t)
	a.cursorTo("one")
	press(a, terminal.KeyRune, '2')
	a.cursorTo("two")
	press(a, terminal.KeyRune, '0')
	press(a, terminal.KeyRune, '0')
	if a.s.slots != [audio.MusicSlots]audio.PatternID{2: one} {
		t.Errorf("moved to slot 2: the slots are asked for %v", a.s.slots)
	}
	a, _, two = playingOne(t)
	a.cursorTo("two")
	press(a, terminal.KeyRune, '0')
	line(a, "mv one uno")
	if a.s.slots[0] != two || a.sig.slots[0] == two {
		t.Fatal("two does not wait")
	}
	press(a, terminal.KeyRune, '0')
	if n := patName(a.s.slots[0]); n != "uno" {
		t.Errorf("renamed meanwhile: slot 0 is asked for %s", n)
	}
	a, one, _ = playingOne(t)
	a.cursorTo("two")
	press(a, terminal.KeyRune, '0')
	runs(t, a, "set one.track.0.event.0.pos 60")
	press(a, terminal.KeyDelete, 0)
	press(a, terminal.KeyDelete, 0)
	if a.s.slots[0] != one || a.s.pats.has("two") {
		t.Errorf("an edit that does not apply: slot 0 is asked for %s", patName(a.s.slots[0]))
	}
}

// TestASlotLentGetsNoPatternThatIsGone: a take in a lent slot over which another document
// is loaded ends with the slot empty and the take said to be dropped.
func TestASlotLentGetsNoPatternThatIsGone(t *testing.T) {
	a, one, _ := playingOne(t)
	other := filepath.Join(t.TempDir(), "other.toml")
	writeFile(t, other, "[[pattern]]\nname = \"alien\"\nsteps = 16\n")
	runs(t, a, "set two.role rhythm", "apply two")
	a.cursorTo("two")
	press(a, terminal.KeyRune, 'e')
	press(a, terminal.KeyRune, 'i')
	press(a, terminal.KeyEnter, 0)
	if a.keys.lent == nil || a.keys.lent.held != "one" {
		t.Fatalf("no slot is lent: %+v", a.keys.lent)
	}
	press(a, terminal.KeyRune, 'z')
	line(a, "load pattern "+other)
	press(a, terminal.KeyEnter, 0)
	if slices.Contains(a.s.slots[:], one) {
		t.Errorf("one, in no document, is in the mix: %v", a.s.slots)
	}
	if said := rowOf(a, saidRow); strings.Contains(said, "as it was") {
		t.Errorf("said %q", said)
	}
}

// TestTheMixNamesWhatSoundsThoughInNoDocument: the row of a slot whose sounding pattern no
// document holds, another waiting, names it on the line as it is drawn.
func TestTheMixNamesWhatSoundsThoughInNoDocument(t *testing.T) {
	a, _, _ := playingOne(t)
	runs(t, a, "slot 0 two 250 q")
	line(a, "del one")
	onMix(t, a, mixRow{0, -1})
	shows(t, a, "the line", lineRow, "one is in no document: del takes it out")
	onMix(t, a, mixRow{0, 0})
	if row := rowOf(a, lineRow); !strings.Contains(row, "one is in no document") || strings.Contains(row, "del takes it out") {
		t.Errorf("on its track's row, where del takes nothing out: %q", row)
	}
}

// TestASongStartedOverAnotherIsStoppedAtOnce: space stops the mix from the moment a song
// is asked for, while the audio thread still stops the one before it.
func TestASongStartedOverAnotherIsStoppedAtOnce(t *testing.T) {
	a := newApp(t, 100, 30)
	runs(t, a, "new pattern one", "apply all")
	for _, n := range []string{"first", "second"} {
		a.s.songs.put(&audio.SongDef{Name: n, BPM: 60, Root: 40, Scale: "minor", Bars: [][]string{{"one", "", "", ""}, {"one", "", "", ""}}}, true)
	}
	for _, n := range []string{"first", "second"} {
		a.listCursor[kindPattern] = slices.IndexFunc(a.listRows(), func(r listRow) bool { return r.song && r.name == n })
		press(a, terminal.KeyRune, ' ')
		settle(t, a)
		ticks(t, a, n+" must sound", func() bool { return a.s.song != nil && a.s.song.name == n && a.s.eng.IsMusicPlaying() })
	}
	if a.mixPlay(); a.s.song != nil {
		t.Errorf("space did not stop it:\n%s", logOf(a))
	}
}

// TestAPatternACorrectionDropsLeavesTheMix: a rip again without its drums takes the beat
// out of the mix with the document, and leaves the melody in its slot.
func TestAPatternACorrectionDropsLeavesTheMix(t *testing.T) {
	a := rooted(t, 140, 30, t.TempDir())
	wav := filepath.Join(t.TempDir(), "take.wav")
	madeUp(t, a, "take", wav, playedRip(3, 1))
	a.exec("slot 0 take_beat_1")
	a.exec("slot 1 take_melody_1")
	a.busy, a.busyArgs, a.busyNames, a.busyRip = "rip", []string{"rip", wav, "take", "nodrums", "again"}, a.names(), "take"
	ripAgain(t, a, "take", beatless(playedRip(3, 1)))
	a.finishBusy(nil)
	if a.slotOf("take_beat_1") >= 0 || a.slotOf("take_melody_1") != 1 || !strings.Contains(logOf(a), "take_beat_1 out of the mix, in no document now") {
		t.Errorf("the beat in slot %d, the melody in %d:\n%s", a.slotOf("take_beat_1"), a.slotOf("take_melody_1"), logOf(a))
	}
}
