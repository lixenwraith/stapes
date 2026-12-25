package stapes

// What the documents hold of a rip, as Rip goes by it: whose an entry is, which the
// verbs wrote and which a hand edited since, and how the rip's song and voices stand
// once undo has stepped back over the verbs that made them.

import (
	"crypto/sha256"
	"fmt"
	"maps"
	"path/filepath"
	"slices"
	"strings"

	"github.com/lixenwraith/audio"
)

// ripNamed is the name a pattern's opens with before a part and a number, as a rip
// names its patterns, or a part and letters, as its song does; "" for any other
func ripNamed(n string) (name, part string, own bool) {
	i := strings.LastIndexByte(n, '_')
	if i <= 0 || i == len(n)-1 {
		return "", "", false
	}
	own = strings.Trim(n[i+1:], "0123456789") == ""
	if !own && strings.Trim(n[i+1:], "abcdefghijklmnopqrstuvwxyz") != "" {
		return "", "", false
	}
	for _, part := range audio.RipPartNames {
		if name, ok := strings.CutSuffix(n[:i], "_"+part); ok && name != "" {
			return name, part, own
		}
	}
	return "", "", false
}

// ripOf is the rip a document's entry is of: one of this session it is named of, else
// one of an earlier session that a record, a song or the patterns speak for; "" for none
func (s *Session) ripOf(n string) string {
	best := ""
	for name := range s.rips {
		if len(name) > len(best) && (n == name || ripsOwn(name, n)) {
			best = name
		}
	}
	if best != "" {
		return best
	}
	if s.ripFrom(n) != "" {
		return n
	}
	if name, _, _ := ripNamed(n); name != "" && s.ripStood(name) {
		return name
	}
	return ""
}

// ripsOwn is whether n is named as an entry of the rip under name is: a pattern of it
// or of its song, a voice of its or a drum
func ripsOwn(name, n string) bool {
	rest, ok := strings.CutPrefix(n, name+"_")
	if !ok {
		return false
	}
	of, _, _ := ripNamed(n)
	drum, is := audio.InstrumentByName(rest)
	return of == name || slices.Contains(ripVoices(name), n) || is && drum.IsDrum()
}

// ripStood is whether an earlier session ripped a rip under name: a record of it is
// kept, a song of the name says it was ripped from a file, or the patterns named of it
// are of two parts or more, as one alone may be named so by hand
func (s *Session) ripStood(name string) bool {
	return s.ripFrom(name) != "" || s.hasRipRecord(name) || slices.ContainsFunc(s.pats.order, func(n string) bool {
		of, _, own := ripNamed(n)
		return of == name && own && slices.Contains(s.pats.byName[n].Groups, name)
	})
}

// madeState is what the verbs made of the session's rips, by the checksum of what
// they wrote: undo gives an entry back as an earlier verb left it, and no flag
type madeState struct {
	wrote  map[string]map[string]bool         // of each entry, every text a verb gave it
	songs  map[string]map[string][]*audio.Rip // of each song, the rips each text was made of
	voices map[*ripped]map[string]voicesHeld  // how each rip stood with each text of the voices named of it
	passes map[*ripped]int                    // the passes a rip brought back from its record came with
	docs   map[*ripped]string                 // the patterns' file as each rip's were last in hand
}

// voicesHeld is how a rip's voices stand, and those its lines are played in, which a song
// made of it takes: a fit writes them into the rip, and undo gives back no rip
type voicesHeld struct {
	how   string
	lines []*audio.VoiceDef
}

// voicesThere has each line of a rip whose own voice no document holds any more, another
// sound document loaded or the voice deleted, play on a built-in one while its song is
// made, so that it names none that is gone, and gives what puts them back
func (a *tuiApp) voicesThere(name string) (back func()) {
	rp := a.s.rips[name]
	if rp == nil {
		return func() {}
	}
	lines, was := ripLines(rp.rip), rp.lineVoices()
	for _, l := range lines {
		if !a.s.voices.has(name + "_" + l.word + "_voice") {
			*l.voice = nil
		}
	}
	return func() {
		for i, l := range lines {
			*l.voice = was[i]
		}
	}
}

// lineVoices are the voices a rip's lines are played in
func (rp *ripped) lineVoices() []*audio.VoiceDef {
	var out []*audio.VoiceDef
	for _, l := range ripLines(rp.rip) {
		out = append(out, *l.voice)
	}
	return out
}

// makeVerbs write entries of a rip, which are then as a verb left them
var makeVerbs = map[string]bool{"rip": true, "pass": true, "live": true, "compress": true, "fit": true, "fits": true, "refine": true, "tune": true, "run": true, "reopen": true}

// songStands takes a song a compress wrote before it failed, as it scores the song
// last, for its rip's own
func (a *tuiApp) songStands(name string) {
	rp := a.s.rips[name]
	why, _, _ := a.log.newest() // the error, which this row would else cover
	switch {
	case rp == nil || !a.s.songs.has(name) || !strings.HasPrefix(why, "error: "):
		return
	case rp.compress && !a.saidSince(name+": "): // refused before it made one again
		return
	case !rp.compress && a.s.entrySum(name) == a.busySong: // an earlier rip's
		return
	}
	rp.compress = true
	fmt.Fprintf(a.log, "%s · the song %s stands all the same, with no score\n", why, name)
}

// scriptRips gives the rips a script made of files it names from its own folder their
// whole paths, by which a rip again, a pass and a record read them from any
func (a *tuiApp) scriptRips(script string) {
	for name, rp := range a.s.rips {
		if at := filepath.Join(filepath.Dir(script), rp.file); rp != a.busyRips.rips[name] && rp.file != "" && !filepath.IsAbs(rp.file) && fileThere(at) {
			if rp.file = at; !filepath.IsAbs(at) {
				rp.file, _ = filepath.Abs(at)
			}
		}
	}
}

// ripSums is the checksum of each entry of the session's rips
func (s *Session) ripSums() map[string]string {
	sums := map[string]string{}
	for name := range s.rips {
		for _, n := range s.ripEntries(name) {
			sums[n] = s.entrySum(n)
		}
	}
	return sums
}

// givesBack are the verbs that may put entries of a rip back as they stood before, after
// which how its song and voices stand is read from them
var givesBack = map[string]bool{"undo": true, "redo": true, "load": true, "merge": true, "builtin": true}

// noteMade keeps what a verb wrote of the rips' entries: those it changed, which failed
// or not it left so, and all of its own where it writes them whole. After one that gives
// entries back it reads how each rip's song and voices stand.
func (a *tuiApp) noteMade(f []string, failed bool) {
	m, s, verb, own := &a.made, a.s, f[0], ""
	if loadsScript(f) {
		verb = "run"
	}
	if verb == "run" && len(f) < 2 { // refused
		return
	}
	switch {
	case failed || len(f) < 2:
	case verb == "pass" || verb == "compress":
		own = f[1]
	case (verb == "rip" || verb == "live") && len(f) > 2:
		own = f[2]
	}
	if m.wrote == nil {
		*m = madeState{map[string]map[string]bool{}, map[string]map[string][]*audio.Rip{}, map[*ripped]map[string]voicesHeld{}, map[*ripped]int{}, map[*ripped]string{}}
	}
	for name, rp := range s.rips {
		song, voices := "", s.voicesSum(name)
		if s.songs.has(name) {
			song = s.entrySum(name)
		}
		if verb == "run" && a.busyOver[kindPattern] && s.ripHere(name) && !slices.Contains(scriptVerbs(s.path(f[1]), name), "compress") { // one it loaded
			if by, known := m.songs[name][song]; known || song == "" {
				rp.compress = song != "" && slices.Contains(by, rp.rip)
			}
		}
		switch {
		case givesBack[verb] && !s.ripHere(name): // of a document not in hand
		case givesBack[verb]:
			if by, known := m.songs[name][song]; known || song == "" {
				rp.compress = song != "" && slices.Contains(by, rp.rip)
			}
			if voices == "" && (failed || !a.s.voicesStepped(f, name)) { // another sounds' document is in hand
				continue
			}
			held, known := m.voices[rp][voices]
			if !known && voices == "" { // as heard
				held.lines = rp.heard
			}
			if known || voices == "" {
				rp.voices = held.how
				for i, l := range ripLines(rp.rip) {
					if i < len(held.lines) {
						*l.voice = held.lines[i]
					}
				}
			}
		case makeVerbs[verb]:
			verbs := []string{verb}
			if verb == "run" && slices.Contains(a.busyBack, name) { // of which its record speaks, but for what the script made after
				verbs = scriptVerbs(s.path(f[1]), name)
			}
			for _, n := range s.ripEntries(name) {
				by := slices.ContainsFunc(verbs, func(v string) bool { return writes(v, name, n) })
				if now := s.entrySum(n); by && (name == own || now != a.sums[n]) && !(verb == "run" && a.busyOver[kindPattern] && s.editedIn(name, rp, n)) {
					set(m.wrote, n, now, true)
				}
			}
			if by := m.songs[name][song]; rp.compress && !slices.Contains(by, rp.rip) {
				set(m.songs, name, song, append(by, rp.rip))
			} else if !rp.compress {
				set(m.songs, name, song, by) // an earlier rip's, where none is known
			}
		}
	}
	a.noteVoices()
}

// writes is whether a verb writes the entry n of the rip under name: a rip its patterns
// and voices, a compress the song, a fit and a refinement the voices, a script any
func writes(verb, name, n string) bool {
	_, _, own := ripNamed(n)
	voice := slices.Contains(ripVoices(name), n)
	switch verb {
	case "run":
		return true
	case "fit", "fits", "refine":
		return voice
	case "compress":
		return !own && !voice
	case "reopen": // its record says what was edited
		return false
	}
	return own || voice
}

// editedIn is whether a document holds a pattern of a rip otherwise than the rip wrote it
func (s *Session) editedIn(name string, rp *ripped, n string) bool {
	d, made := rp.wrote[n]
	now, ok := s.pats.get(n)
	return made && ok && patternSum(onVoicesOf(now, d, name)) != patternSum(d)
}

// scriptVerbs are the verbs a script runs on a rip that write entries of it, once it
// loaded what patterns it loads
func scriptVerbs(script, name string) (verbs []string) {
	lines := scriptLines(script, scriptDeep)
	loaded := 0
	for i, f := range lines {
		if (f[0] == "load" || f[0] == "builtin") && len(f) > 1 && f[1] != kindWords[kindSound] && f[1] != kindWords[kindVoice] {
			loaded = i
		}
	}
	for _, f := range lines[loaded:] {
		if makeVerbs[f[0]] && f[0] != "run" && len(f) > 1 && f[1] == name {
			verbs = append(verbs, f[0])
		}
	}
	return verbs
}

func set[T any](m map[string]map[string]T, k, sum string, v T) {
	if m[k] == nil {
		m[k] = map[string]T{}
	}
	m[k][sum] = v
}

// voicesStepped is whether undo or redo stepped just now over a change to a rip's voices
// themselves, as a fit or a hand makes, and not over another sounds' document, or over a
// change of the rip, which comes back as it stood
func (s *Session) voicesStepped(f []string, name string) bool {
	edits := s.hist.redos // where undo puts what it takes back
	switch f[0] {
	case "undo":
	case "redo":
		edits = s.hist.edits
	default:
		return false
	}
	n, _ := editCount(f[0], f[1:])
	stepped := false
	for _, e := range edits[max(0, len(edits)-n):] { // in the order it stepped over them
		back := false
		for _, u := range e.docs {
			switch d := u.(type) {
			case *ripsEdit: // but a fit's own, which keeps the rip and changes its voices
				_, back = d.was[name]
				back = back && !slices.Contains(e.verbs, "fit") && !slices.Contains(e.verbs, "refine")
			case *docEdit[*audio.VoiceDef]:
				stepped = stepped || !d.srcSet && slices.ContainsFunc(d.names, func(v string) bool { return slices.Contains(ripVoices(name), v) })
			}
		}
		if back { // but redo of what made it makes it as heard
			stepped = f[0] == "redo" && slices.ContainsFunc(e.verbs, func(v string) bool { return v == "rip" || v == "live" || v == "pass" })
		}
	}
	return stepped
}

// noteVoices keeps how each rip stands with the voices of its name now in the document,
// a hand's edit of them among them, for a line that brings them back. Of those a verb
// wrote for another version one played as heard says nothing.
func (a *tuiApp) noteVoices() {
	for name, rp := range a.s.rips {
		others := rp.voices == "" && slices.ContainsFunc(ripVoices(name), func(v string) bool {
			return a.s.voices.has(v) && a.made.wrote[v][a.s.entrySum(v)] && !a.s.playsOn(name, rp, v)
		})
		if sum := a.s.voicesSum(name); sum != "" && a.made.voices != nil && !others {
			if a.made.voices[rp] == nil {
				a.made.voices[rp] = map[string]voicesHeld{}
			}
			a.made.voices[rp][sum] = voicesHeld{rp.voices, rp.lineVoices()}
		}
	}
}

// voicesSum is the checksum of the voices named of a rip, "" where the document holds
// none
func (s *Session) voicesSum(name string) string {
	return sumOfVoices(name, func(v string) string {
		if !s.voices.has(v) {
			return ""
		}
		return s.entrySum(v)
	})
}

// sumOfVoices is voicesSum of voices whose checksums are sum's, "" for one there is none of
func sumOfVoices(name string, sum func(v string) string) string {
	var sums []string
	for _, v := range ripVoices(name) {
		if of := sum(v); of != "" {
			sums = append(sums, v+of)
		}
	}
	if len(sums) == 0 {
		return ""
	}
	return textSum([]byte(strings.Join(sums, " ")), nil)
}

// noteReopened keeps what a rip's record says the verbs made, and how many passes came
// back with it, which no undo of this session takes back. Of the voices and the drums,
// which versions of a rip may share, each record of the name says so.
func (a *tuiApp) noteReopened(name string) {
	rec := a.documentsRecord(name)
	if rec == nil {
		return
	}
	for n, sum := range rec.Made {
		set(a.made.wrote, n, sum, true)
	}
	for _, f := range a.s.ripRecordFiles(name) {
		if of, err := readRipRecord(f); err == nil {
			for n, sum := range of.Made {
				if ofSounds(name, n) && sum != "" {
					set(a.made.wrote, n, sum, true)
				}
			}
		}
	}
	if rp := a.s.rips[name]; a.made.voices != nil { // and how it stood with the voices it was kept beside
		if kept := sumOfVoices(name, func(v string) string { return rec.Made[v] }); kept != "" {
			a.made.voices[rp] = map[string]voicesHeld{kept: {rec.Voices, rp.lineVoices()}}
		}
	}
	a.made.passes[a.s.rips[name]] = len(rec.Passes)
	a.s.ofItsLoad(name)
}

// byHand are those of a document's entries that differ from anything a verb left of
// them; one no verb of this session or of a record speaks for is not known to
func (a *tuiApp) byHand(entries []string) []string {
	var out []string
	for _, n := range entries {
		if wrote, now := a.made.wrote[n], a.s.entrySum(n); len(wrote) > 0 && now != "" && !wrote[now] { // one gone is not edited
			out = append(out, n)
		}
	}
	return out
}

// ripEdited is the patterns named of a rip of this session that are not now as it
// wrote them: edited, gone, or made beside them under a name of its
func (s *Session) ripEdited(name string) []string {
	rp := s.rips[name]
	if rp == nil {
		return nil
	}
	var out []string
	for _, n := range slices.Sorted(maps.Keys(rp.wrote)) {
		if d, ok := s.pats.get(n); !ok || !sameCanonical(audio.MarshalPatternDefs, d, rp.wrote[n]) {
			out = append(out, n)
		}
	}
	for _, n := range s.ripWrote(name) {
		if s.pats.has(n) && rp.wrote[n] == nil {
			out = append(out, n)
		}
	}
	return out
}

// lost is what a rip under name in its place would write over that a hand made: its
// patterns, and its voices
func (a *tuiApp) lost(name string) []string {
	return slices.Concat(a.editedPats(name), a.byHand(ripVoices(name)), a.ownVoices(name))
}

// ownVoices are the voices named as a rip's that no verb is known to have written, where
// what the verbs wrote of it is known
func (a *tuiApp) ownVoices(name string) []string {
	made := func(n string) bool { return len(a.made.wrote[n]) > 0 }
	ripped := slices.ContainsFunc(a.s.ripWrote(name), func(n string) bool { return a.s.pats.has(n) && made(n) })
	if a.s.rips[name] == nil || !ripped { // a record of version 1 says nothing of them
		return nil
	}
	return slices.DeleteFunc(ripVoices(name), func(n string) bool { return made(n) || !a.s.voices.has(n) })
}

// editedPats is the patterns of a rip a hand edited since, but one a fit or a record
// left as it is
func (a *tuiApp) editedPats(name string) []string {
	return slices.DeleteFunc(a.s.ripEdited(name), func(n string) bool {
		now := a.s.entrySum(n)
		return now == "" && a.away[n] || now != "" && a.made.wrote[n][now]
	})
}

// noteAway notes the entries that went with the document a load put another in the
// place of: they stand there, and nobody edited them, but for one the rip of the document
// now in hand made, as its own record says: a hand deleted it there
func (a *tuiApp) noteAway(names []string) {
	if a.away == nil {
		a.away = map[string]bool{}
	}
	made := map[string]map[string]string{}                                                   // by the rip's name
	for _, n := range slices.AppendSeq(slices.Clone(names), maps.Keys(maps.Clone(a.away))) { // those away before too, whose own document this may be
		if a.s.has(n) {
			continue
		}
		name, _, own := ripNamed(n)
		if _, known := made[name]; own && !known {
			made[name] = nil
			if rec, _, err := a.s.ripRecordOf(name); err == nil && a.s.savedWith(name, rec) {
				made[name] = rec.Made
			}
		}
		_, deleted := made[name][n]
		a.away[n] = !deleted
	}
}

// overLost runs what would write over the entries a hand edited, asked for first where
// there are any: since says since what, does what Enter does, and back is where Esc
// goes, nil for the place
func (a *tuiApp) overLost(edited []string, since, does string, run, back func()) {
	switch n := len(edited); n {
	case 0:
		run()
	case 1:
		a.ask(edited[0]+" was edited since "+since+" · enter "+does+" · esc keeps them", run, back)
	default:
		a.ask(fmt.Sprintf("%s and %d more were edited since %s · enter %s · esc keeps them", edited[0], n-1, since, does), run, back)
	}
}

// documentsRecord is the record of a rip the documents hold patterns of, nil for none. One
// of version 1, which named no document, is told it is of the one in hand, so that a rip
// saved with another leaves it.
func (a *tuiApp) documentsRecord(name string) *ripRecord {
	rec, path, err := a.s.ripRecordOf(name)
	if err != nil {
		return nil
	}
	if doc := a.s.patsFile(); rec.Doc == "" && doc != "" {
		its := *rec
		its.Doc = doc
		_ = writeRipRecord(path, &its) // a root that takes no file is told of at a rip's save
		return &its
	}
	return rec
}

// recordsHere are the records of the rips the documents hold patterns of and none in hand,
// by the rip's name, before a line that saves them
func (a *tuiApp) recordsHere(f []string) map[string]*ripRecord {
	if len(f) < 2 || f[0] != "save" || f[1] == kindWords[kindSound] {
		return nil
	}
	here := map[string]*ripRecord{}
	for _, n := range a.s.pats.order {
		name, _, own := ripNamed(n)
		if _, seen := here[name]; own && !seen && a.s.rips[name] == nil && a.s.hasRipRecord(name) {
			here[name] = a.documentsRecord(name)
		}
	}
	return here
}

// carryRecords has the records of the patterns just saved under another name go with them:
// what is done to the first's since leaves the copy's
func (a *tuiApp) carryRecords(here map[string]*ripRecord) {
	for name, rec := range here {
		if doc := a.s.patsFile(); rec != nil && doc != "" && rec.Doc != doc {
			its := *rec
			its.Doc = doc
			_ = a.s.placeRecord(name, &its)
		}
	}
}

// noteScriptSave has the records of what a script saved as a save typed leaves them: the
// rips now in hand kept, and what a hand edited of them marked
func (a *tuiApp) noteScriptSave(script string) {
	var saved [2]bool
	for _, f := range scriptLines(a.s.path(script), scriptDeep) {
		if f[0] == "save" {
			sounds := len(f) > 1 && f[1] == kindWords[kindSound]
			saved[kindPattern], saved[kindSound] = saved[kindPattern] || !sounds, saved[kindSound] || sounds || len(f) < 2
		}
	}
	switch {
	case saved[kindPattern] && !a.s.patsModified() && a.s.pats.src != "":
		if len(a.recordsOwed()) > 0 {
			_ = a.s.keepRipRecords() // says itself what it could not
		}
		a.noteEdited(true)
	case saved[kindSound]:
		a.noteEdited(false)
	}
}

// recordsOwed are the rips whose record does not hold them as they stand: what the
// session knows, and those of which a verb has written an entry since
func (a *tuiApp) recordsOwed() []string {
	owed := a.s.recordsOwed()
	for name, rp := range a.s.rips {
		rec, _, err := a.s.ripRecordOf(name)
		if err != nil || !a.s.ripHere(name) || slices.Contains(owed, name) {
			continue
		}
		made := a.s.madeOf(name, rp)
		for n, sum := range rec.Made {
			if ofSounds(name, n) && !a.s.playsOn(name, rp, n) { // another rip's of the name
				continue
			}
			if now := a.s.entrySum(n); sum != "" && now != "" && made[n] != sum && a.made.wrote[n][now] {
				owed = append(owed, name)
				break
			}
		}
	}
	return slices.Sorted(slices.Values(owed))
}

// playsOn is whether a line of the rip name plays on a voice of the document, as that
// holds it
func (s *Session) playsOn(name string, rp *ripped, n string) bool {
	now, ok := s.voices.get(n)
	return ok && slices.ContainsFunc(ripLines(rp.rip), func(l ripLine) bool {
		if *l.voice == nil || name+"_"+l.word+"_voice" != n {
			return false
		}
		v := (*l.voice).Clone() // which the rip holds under no name
		v.Name = n
		return sameCanonical(audio.MarshalVoices, now, v)
	})
}

// ripsBefore is the rips in hand as a line found them, those whose patterns or song the
// documents held then, and the patterns' file each was of
type ripsBefore struct {
	rips map[string]*ripped
	here map[string]bool
	docs map[*ripped]string
}

func (a *tuiApp) ripsNow() ripsBefore {
	b := ripsBefore{maps.Clone(a.s.rips), map[string]bool{}, maps.Clone(a.made.docs)}
	for name := range a.s.rips {
		b.here[name] = a.s.ripHere(name)
	}
	return b
}

// patsFile is the whole path of the patterns' file, "" for none
func (s *Session) patsFile() string {
	if s.pats.src == "" {
		return ""
	}
	at, _ := filepath.Abs(s.path(s.pats.src))
	return at
}

// newestEdit is what tells the edit undo would take back first, one an earlier key press
// left open ended, from any other; nil for none
func (s *Session) newestEdit() undoer {
	h := &s.hist
	if h.open && h.openPress != h.press {
		s.closeEdit(true)
	}
	if len(h.edits) == 0 {
		return nil
	}
	return h.edits[len(h.edits)-1].docs[0]
}

// editsSince are the edits made since was the newest
func (s *Session) editsSince(was undoer) []edit {
	h := s.hist.edits
	i := len(h)
	for i > 0 && h[i-1].docs[0] != was {
		i--
	}
	return h[i:]
}

// replacedSince is which kinds of document the edits made since was the newest put
// another in the place of, or the same again
func (s *Session) replacedSince(was undoer) (over [2]bool) {
	for _, e := range s.editsSince(was) {
		for _, u := range e.docs {
			switch d := u.(type) {
			case *docEdit[*audio.PatternDef]:
				over[kindPattern] = over[kindPattern] || d.srcSet
			case *docEdit[*audio.SongDef]:
				over[kindPattern] = over[kindPattern] || d.srcSet
			case *docEdit[*audio.SoundDef]:
				over[kindSound] = over[kindSound] || d.srcSet
			case *docEdit[*audio.VoiceDef]:
				over[kindSound] = over[kindSound] || d.srcSet
			}
		}
	}
	return over
}

// noteDocs notes which patterns' file each rip in hand is of
func (a *tuiApp) noteDocs() {
	if a.made.docs == nil {
		a.made.docs = map[*ripped]string{}
	}
	for name, rp := range a.s.rips {
		if a.s.ripHere(name) {
			a.made.docs[rp] = a.s.patsFile()
		}
	}
	a.dropRips()
}

// dropRips forgets the rips neither in hand nor undo's to give back, and has the others of
// one recording hold its samples once: a correction and a rip brought back read them anew
func (a *tuiApp) dropRips() {
	live, samples := map[*ripped]bool{}, map[[sha256.Size]byte][]float64{}
	keep := func(rips map[string]*ripped) {
		for _, rp := range rips {
			live[rp] = true
		}
	}
	if keep(a.s.rips); a.s.ripEdit != nil { // the edit in the making's
		keep(a.s.ripEdit.was)
	}
	for _, e := range slices.Concat(a.s.hist.edits, a.s.hist.redos) {
		for _, u := range e.docs {
			if r, ok := u.(*ripsEdit); ok {
				keep(r.was)
			}
		}
	}
	for rp := range live {
		switch {
		case rp == nil || rp.sum == [sha256.Size]byte{}: // none, a score, or one heard as a stream
		case len(samples[rp.sum]) == len(rp.x):
			rp.x = samples[rp.sum]
		default:
			samples[rp.sum] = rp.x
		}
	}
	maps.DeleteFunc(a.made.docs, func(rp *ripped, _ string) bool { return !live[rp] })
	maps.DeleteFunc(a.made.passes, func(rp *ripped, _ int) bool { return !live[rp] })
	maps.DeleteFunc(a.made.voices, func(rp *ripped, _ map[string]voicesHeld) bool { return !live[rp] })
}

// owedOver are the rips whose record is owed and which the patterns of path, loaded, take
// out of hand (letGo)
func (a *tuiApp) owedOver(path string) []string {
	at, _ := filepath.Abs(path)
	return slices.DeleteFunc(a.recordsOwed(), func(name string) bool {
		rp := a.s.rips[name]
		rec, _, err := a.s.ripRecordOf(name)
		return err == nil && a.made.docs[rp] == at && rec.ripAs(rp) && rec.passed(rp)
	})
}

// letGo gives up, once a load changed the patterns in hand, each rip in hand before it
// whose name they have for another, or for another state of it, as its record says, or
// where none is theirs the patterns. One ahead of its own document's record alone stays as
// that comes back, and by its voices and song alone where the document was in hand and is
// loaded over itself. Undo of the load gives it back. It returns their names.
func (a *tuiApp) letGo(before ripsBefore) (gone []string) {
	for name, rp := range a.s.rips {
		if before.rips[name] != rp || len(rp.wrote) == 0 || !a.s.ripHere(name) {
			continue
		}
		was, known := before.docs[rp]
		own := known && was == a.s.patsFile()
		rec, _, err := a.s.ripRecordOf(name)
		switch {
		case err != nil && (own || 2*a.s.asWrote(name, rp) > len(rp.wrote)):
			continue
		case err != nil:
		case rec.isOf(rp), own && rec.wrote(name, rp) && (rp.compress || !rec.Compress) && (!before.here[name] || rec.ripAs(rp) && rec.passed(rp)):
			continue
		}
		if h := &a.s.hist; len(h.edits) > 0 {
			h.edits[len(h.edits)-1].undoGives(a.s, name, rp)
		}
		delete(a.s.rips, name)
		if gone = append(gone, name); a.rv.name == name { // its row says what brings the other back
			a.ripOpen = false
		}
	}
	return gone
}

// letGoMerged is letGo after a merge, which takes out of hand those rips alone whose
// patterns another's record now speaks for more of, or for as many, all it made, some of
// them in the place of the rip's own
func (a *tuiApp) letGoMerged(before ripsBefore) {
	before.rips = maps.Clone(before.rips)
	maps.DeleteFunc(before.rips, func(name string, rp *ripped) bool {
		rec, _, err := a.s.ripRecordOf(name)
		if err != nil {
			return true
		}
		as, _, whole := a.s.madeOwn(rec)
		over := slices.ContainsFunc(slices.Collect(maps.Keys(rp.wrote)), func(n string) bool {
			return a.s.entrySum(n) == rec.Made[n] && a.s.editedIn(name, rp, n)
		})
		return !a.s.madeMore(rec, name, rp) && !(whole && over && as == a.s.asWrote(name, rp))
	})
	a.letGo(before)
}

// scriptBack are the rips a script brought back from their records, which no edit of its
// says it made; and it has undo of the script give back the rips in hand before it
func (a *tuiApp) scriptBack() (back []string) {
	made := map[string]bool{}
	for _, e := range a.s.editsSince(a.busyEdit) {
		for _, u := range e.docs {
			if r, ok := u.(*ripsEdit); ok {
				for name := range r.was {
					if !made[name] {
						r.was[name] = a.busyRips.rips[name]
					}
					made[name] = true
				}
			}
		}
	}
	for name, rp := range a.s.rips {
		if a.busyRips.rips[name] != rp && !made[name] {
			back = append(back, name)
		}
	}
	return back
}

// undoGives has undo of an edit put the rip of name back to rp, nil for none, where the
// edit says nothing of it yet
func (e *edit) undoGives(s *Session, name string, rp *ripped) {
	at := slices.IndexFunc(e.docs, func(u undoer) bool { _, rips := u.(*ripsEdit); return rips })
	if at < 0 {
		at, e.docs = len(e.docs), append(e.docs, &ripsEdit{s: s, was: map[string]*ripped{}})
	}
	was := e.docs[at].(*ripsEdit).was
	if _, says := was[name]; !says {
		was[name] = rp
	}
}

// ofItsLoad has undo of the load or the merge that brought the patterns in hand take away
// the rip of name with them, which was brought back for them, and so redo of the next
func (s *Session) ofItsLoad(name string) {
	for _, edits := range [][]edit{s.hist.edits, s.hist.redos} {
		for i := range slices.Backward(edits) {
			e := &edits[i]
			merge := slices.Contains(e.verbs, "merge")
			if slices.ContainsFunc(e.docs, func(u undoer) bool {
				d, pats := u.(*docEdit[*audio.PatternDef])
				return pats && (d.srcSet || merge && slices.ContainsFunc(d.names, func(n string) bool { return ripsOwn(name, n) }))
			}) {
				e.undoGives(s, name, nil)
				break
			}
		}
	}
}

// noteEdited marks in the records what of each rip's entries a hand edited: after the
// patterns' save, which has just kept them, all, and says of one it could not that the
// next tries again; after the sounds' its voices and drums alone
func (a *tuiApp) noteEdited(kept bool) {
	for name := range a.s.rips {
		if a.s.ripHere(name) && a.s.hasRipRecord(name) {
			entries := slices.DeleteFunc(a.s.ripEntries(name), func(n string) bool { return !kept && !ofSounds(name, n) })
			made := slices.DeleteFunc(slices.Clone(entries), func(n string) bool { return !a.made.wrote[n][a.s.entrySum(n)] })
			edited := append(a.byHand(entries), a.ownVoices(name)...)
			if kept && a.s.songs.has(name) && len(a.made.wrote[name]) > 0 { // a pattern a hand made beside its song's
				edited = append(edited, slices.DeleteFunc(slices.Clone(entries), func(n string) bool {
					_, _, own := ripNamed(n)
					return own || !a.s.pats.has(n) || len(a.made.wrote[n]) > 0
				})...)
			}
			if err := a.s.markEdited(name, edited, made); err != nil && len(edited) > 0 {
				fmt.Fprintf(a.log, "the record of %s does not say what was edited: %v\n", name, err)
			}
		}
	}
	if owed := a.recordsOwed(); kept && len(owed) > 0 && len(a.s.ripRecordsDir()) > 0 {
		fmt.Fprintf(a.log, "error: the record of %s is not kept, and without it the next start has its patterns alone · ^S tries again\n", listOf(owed, 2))
	}
}
