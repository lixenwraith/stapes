package stapes

// The * of Synth's lists marks an entry the session does not play as its document holds
// it. An edit marks what it leaves unapplied; here the marks are read back once a load,
// undo or redo changed the documents. A pattern that stands as written sounds otherwise
// where a load put another voice in the place of the one it plays on: it is marked then,
// where a hand's edit to a voice marks the voice alone.

import (
	"slices"

	"github.com/lixenwraith/audio"
)

// voiceMarks is why voices are not applied, and which patterns are marked for one
type voiceMarks struct {
	loaded     map[string]bool            // the voices that are another's than the one applied, by a load and no hand
	left       map[string]map[string]bool // each text of a voice a load so left, by its checksum
	pats       map[string]bool            // the patterns marked for one of them
	hand       map[string]bool            // those a hand's edit left unapplied, as the line in hand found them
	text       map[string]string          // each voice's checksum then
	undo, redo []map[string]bool          // hand before each load, and after each that undo took back
	then       map[string]bool            // hand at the load undo or redo goes back to, nil for none
	kept       undoer                     // the load whose hand was kept last
}

// onLoaded is whether a pattern plays on a voice a load left unapplied
func (a *tuiApp) onLoaded(n string) bool {
	d, ok := a.s.pats.get(n)
	return ok && slices.ContainsFunc(d.Track, func(t audio.TrackDef) bool { return a.marks.loaded[t.Instr] })
}

// noteMarks notes, before a line that may change the documents otherwise than by an edit,
// the voices a hand's edit left unapplied and what each voice is
func (a *tuiApp) noteMarks() {
	m := &a.marks
	m.hand, m.text = map[string]bool{}, map[string]string{}
	for _, n := range a.s.voices.order {
		if m.text[n] = a.s.entrySum(n); a.s.voices.isDirty(n) && !m.loaded[n] {
			m.hand[n] = true
		}
	}
}

// brings is whether an edit's verbs bring entries in from a file or the built-ins
func brings(verbs []string) bool {
	return slices.ContainsFunc(verbs, func(v string) bool { return v == "load" || v == "merge" || v == "builtin" || v == "run" })
}

// keepMarks keeps what noteMarks noted for undo of the edit just made, where that brought
// entries in
func (a *tuiApp) keepMarks() {
	m, h := &a.marks, &a.s.hist
	if len(h.edits) == 0 {
		return
	}
	if e := h.edits[len(h.edits)-1]; brings(e.verbs) && e.docs[0] != m.kept {
		m.kept, m.undo, m.redo = e.docs[0], append(m.undo, m.hand), nil
	}
}

// stepMarks finds, before undo or redo, as verb says, steps over n edits, the voices a
// hand had left unapplied at the last load among them
func (a *tuiApp) stepMarks(verb string, n int) {
	m, h, next := &a.marks, &a.s.hist, [][]string{}
	edits, from, to := h.edits, &m.undo, &m.redo
	if verb == "redo" {
		edits, from, to = h.redos, to, from
	} else if h.open && a.s.making() {
		next = append(next, h.verbs)
	}
	for _, e := range slices.Backward(edits) {
		next = append(next, e.verbs)
	}
	hand := m.hand
	for _, verbs := range next[:min(n, len(next))] {
		if k := len(*from) - 1; k >= 0 && brings(verbs) {
			*to = append(*to, hand)
			hand, *from = (*from)[k], (*from)[:k]
			m.then = hand
		}
	}
}

// markUnapplied marks each entry the registry holds otherwise than its document, which an
// edit that applied what it wrote leaves so once it is undone, each pattern on a voice a
// load left unapplied, and no other: after a load, or else after undo or redo
func (a *tuiApp) markUnapplied(loaded bool) {
	s, m := a.s, &a.marks
	mark := func(dirty map[string]bool, n string, same bool) {
		if delete(dirty, n); !same {
			dirty[n] = true
		}
	}
	for _, n := range s.sounds.order {
		d := audio.SoundDefByName(n)
		mark(s.sounds.dirty, n, d != nil && sameCanonical(audio.MarshalSounds, s.sounds.byName[n], d))
	}
	was := m.loaded
	if m.loaded = map[string]bool{}; m.left == nil {
		m.left = map[string]map[string]bool{}
	}
	for _, n := range s.voices.order {
		d := audio.VoiceDefByName(n)
		if mark(s.voices.dirty, n, d != nil && sameCanonical(audio.MarshalVoices, s.voices.byName[n], d)); !s.voices.isDirty(n) {
			continue
		}
		switch {
		case loaded:
			if m.loaded[n] = !m.hand[n] || m.text[n] != s.entrySum(n); m.loaded[n] {
				set(m.left, n, s.entrySum(n), true)
			}
		case m.then != nil: // one that stood applied at that load, and does not now
			m.loaded[n] = !m.then[n]
		default:
			m.loaded[n] = was[n] || m.left[n][s.entrySum(n)] // put back by undo of what took it away
		}
	}
	if loaded {
		a.keepMarks()
	} else if h := &s.hist; len(h.edits) > 0 {
		m.kept = h.edits[len(h.edits)-1].docs[0]
	}
	m.then, m.pats = nil, map[string]bool{}
	for _, n := range s.pats.order {
		same, on := a.registryHolds(n), a.onLoaded(n)
		if same && on {
			m.pats[n] = true
		}
		mark(s.pats.dirty, n, same && !on)
	}
}

// unmark takes the marks off the patterns whose voices are applied since
func (a *tuiApp) unmark() {
	m := &a.marks
	for n := range m.loaded {
		if !a.s.voices.isDirty(n) {
			delete(m.loaded, n)
		}
	}
	for n := range m.pats {
		if a.s.pats.has(n) && !a.onLoaded(n) && a.registryHolds(n) {
			delete(a.s.pats.dirty, n)
		}
		if !a.s.pats.isDirty(n) {
			delete(m.pats, n)
		}
	}
}

// registryHolds is whether a pattern sounds as its document holds it
func (a *tuiApp) registryHolds(n string) bool {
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
	return p != nil && sameCanonical(audio.MarshalPatternDefs, byHand(a.s.pats.byName[n]), byHand(p.Def()))
}
