package stapes

import (
	"bytes"
	"cmp"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"hash/fnv"
	"io"
	"io/fs"
	"maps"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/audio/bank"
	"github.com/lixenwraith/audio/ripmodels"
	"github.com/lixenwraith/genetic"
	"github.com/lixenwraith/terminal"
	"github.com/lixenwraith/terminal/tui"
	"github.com/lixenwraith/transformer"
)

// testBank is the bank a test session plays: the test data's music, six patterns
// cut whole from vif's, read with no root and no search path, so its sounds and
// voices are the instruments alone
var testBank = Files{bankMusic: "testdata/bank/music.toml"}

func newTestSession(t testing.TB, out *bytes.Buffer) *Session {
	t.Helper()
	s, err := NewSession(Options{Backend: "null", SfxVolume: 0.5, Out: out, Files: testBank})
	if err != nil {
		t.Fatal(err)
	}
	out.Reset() // the line that names its bank
	if s.startErr != nil {
		t.Fatalf("null backend must start: %v", s.startErr)
	}
	s.harness = audio.RipTestHarness() // a rip with no model hears through audio's analysis, as only a test's may
	// the searches sized for a test: enough to run every path, not to be good
	s.fit = fitOptions{notes: 2, generations: 1, pool: 4, seed: 1}
	s.compressOpt = compressOptions{generations: 3, pool: 6, seed: 1}
	s.refineOpt = refineOptions{generations: 1, pool: 4, seed: 1}
	return s
}

func writeWAV(t testing.TB, file string, buf []float64) {
	t.Helper()
	f, err := os.Create(file)
	if err != nil {
		t.Fatal(err)
	}
	if err := audio.WriteWAV(f, buf); err != nil {
		t.Fatal(err)
	}
	f.Close()
}

func runOrFatal(t *testing.T, s *Session, out *bytes.Buffer, script string) {
	t.Helper()
	if err := RunScript(s, strings.NewReader(script)); err != nil {
		t.Fatalf("script: %v\noutput:\n%s", err, out.String())
	}
}

func teardown(t testing.TB, s *Session) {
	t.Helper()
	s.Close()
	// ResetRegistries is only defined once the mix goroutine has returned;
	// Stopped is the happens-before edge that makes it safe. Stop's own wait is
	// bounded for a wedged backend, and a loaded tick can outlast it.
	waitFor(t, s.eng.Stopped, "mixer did not stop; registries cannot be reset")
	audio.ResetRegistries()
}

// TestEndToEnd is the deliverable-4 script: author from nothing, validate,
// apply, audition headless, export, save; then a fresh engine reloads and the
// re-render must be byte-identical — RenderPreview seeds its rng from the
// sound name, so audio-identical means exact bytes, not a tolerance.
func TestEndToEnd(t *testing.T) {
	dir := t.TempDir()
	wavA := filepath.Join(dir, "a.wav")
	wavB := filepath.Join(dir, "b.wav")
	sndFile := filepath.Join(dir, "sounds.toml")
	patFile := filepath.Join(dir, "patterns.toml")

	var out1 bytes.Buffer
	s1 := newTestSession(t, &out1)

	script1 := fmt.Sprintf(`
# --- author a sound over the seed ---
new sound blip                       # seeded minimal valid spec
validate blip                        # seed must be valid
play blip
set blip.layer.0.source.kind wrong
! validate blip                      # unknown kind must fail
set blip.layer.0.source.kind osc
set blip.duration 0.2
set blip.layer.0.source.wave sine
set blip.layer.0.source.freq 440
set blip.layer.0.chain.0.attack 0.005
set blip.layer.0.chain.0.release 0.05
! set blip.layer.0.source.nope 1     # unknown key must fail with sibling hint
validate blip
apply blip
play blip 0.8
hit kick                             # registry fallback path
export blip %s
# --- author a pattern ---
new pattern p1
validate p1                          # its seed too
set p1.steps 16
set p1.track.0.instr kick
set p1.track.0.event.0.pos 0
set p1.track.0.event.0.vel 0.9
validate p1
apply p1
set p1.track.0.event.0.vel 0.8       # dirty again
slot 0 p1                            # must auto-apply
music start
bpm 150
wait 20
where
music stop
save sound %s
save pattern %s
stat
`, wavA, sndFile, patFile)
	runOrFatal(t, s1, &out1, script1)
	if !strings.Contains(out1.String(), "auto-applied dirty pattern") {
		t.Fatalf("slot did not auto-apply:\n%s", out1.String())
	}
	if s1.sounds.modified || s1.pats.modified {
		t.Fatal("save must clear modified")
	}
	teardown(t, s1)

	var out2 bytes.Buffer
	s2 := newTestSession(t, &out2)
	script2 := fmt.Sprintf(`
load sound %s
load pattern %s
validate all
show p1.track.0.event.0.vel
export blip %s
`, sndFile, patFile, wavB)
	runOrFatal(t, s2, &out2, script2)
	teardown(t, s2)

	if !strings.Contains(out2.String(), "0.8") {
		t.Fatalf("edited velocity lost on round-trip:\n%s", out2.String())
	}
	a, err := os.ReadFile(wavA)
	if err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(wavB)
	if err != nil {
		t.Fatal(err)
	}
	if len(a) <= 44 {
		t.Fatalf("export produced a header-only WAV (%d bytes)", len(a))
	}
	if !bytes.Equal(a, b) {
		t.Fatalf("reloaded render diverges: %d vs %d bytes", len(a), len(b))
	}
}

// TestPathDiagnostics pins the failure mode the reflection walk was chosen
// for: an unknown key names its siblings.
func TestPathDiagnostics(t *testing.T) {
	d := &audio.SoundDef{Name: "x"}
	_, err := resolve(reflect.ValueOf(d), []string{"nope"}, false)
	if err == nil {
		t.Fatal("want error for unknown key")
	}
	msg := err.Error()
	if !strings.Contains(msg, `"nope"`) || !strings.Contains(msg, "duration") {
		t.Fatalf("want sibling hint listing known keys, got: %v", err)
	}
}

// TestListElementsInsertCopyAndMove: over any list a path reaches, add inserts
// a zero element at an index, dup a copy sharing nothing with its original, and
// mv moves an element, the rest shifting; a song's bars are listed after each,
// numbered as the paths that address them.
func TestListElementsInsertCopyAndMove(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	s.songs.put(&audio.SongDef{Name: "tune", BPM: 120, Scale: "major", Bars: [][]string{{"a"}, {"b"}, {"c"}}}, true)
	runOrFatal(t, s, &out, `
add tune.bars 1
dup tune.bars.3 0
mv tune.bars.1 3
set tune.bars.0.0 d
new pattern p
take p lead 0:60
dup p.track.1
set p.track.2.instr pad
set p.track.2.event.0.pos 8
mv p.track.2 0
! add tune.bars 6
! mv tune.bars.0 5
! dup tune.bars.5
! mv tune.bars.0 x
`)
	d, _ := s.songs.get("tune")
	if got := fmt.Sprint(d.Bars); got != "[[d] [] [b] [a] [c]]" || !strings.Contains(out.String(), "  3: a  -  -  -") {
		t.Fatalf("add at 1, dup of bar 3 at 0, mv of bar 1 to 3, then the copy's slot set: got %s\n%s", got, out.String())
	}
	p, _ := s.pats.get("p")
	var got []string
	for _, tr := range p.Track {
		got = append(got, fmt.Sprintf("%s@%d", tr.Instr, tr.Event[0].Pos))
	}
	if strings.Join(got, " ") != "pad@8 kick@0 lead@0" {
		t.Fatalf("dup of the lead edited as a pad and moved to 0: want pad@8 kick@0 lead@0, got %v", got)
	}
}

// TestGridJKMoveTheTrack: J and K move the cursor's track down and up through
// mv, the cursor with it, and stop at the ends.
func TestGridJKMoveTheTrack(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, "new pattern g\ntake g lead 0:60\ntake g pad 0:48")
	a := newTUIApp(s, NewLogBuffer(50))
	a.openEditor("g", focusGrid)
	for _, r := range "JJJK" {
		a.editorKey(terminal.Event{Type: terminal.EventKey, Key: terminal.KeyRune, Rune: r})
	}
	d, _ := s.pats.get("g")
	var got []string
	for _, tr := range d.Track {
		got = append(got, tr.Instr)
	}
	if strings.Join(got, " ") != "lead kick pad" || a.ed.trk != 1 {
		t.Fatalf("J J J K from the kick: want lead kick pad, the cursor on the kick at 1; got %v at %d:\n%s", got, a.ed.trk, strings.Join(a.log.lines, "\n"))
	}
}

func TestUnset(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)

	runOrFatal(t, s, &out, `
new sound u1                           # seeded: layer.0 already exists
set u1.duration 0.1
set u1.layer.0.source.freq 100
set u1.layer.0.source.vibrato.rate 5   # create-on-write through a nil pointer
show u1.layer.0.source.vibrato.rate
unset u1.layer.0.source.vibrato
show u1.layer.0.source.vibrato
validate u1
`)
	o := out.String()
	if !strings.Contains(o, "= 5") || !strings.Contains(o, "<unset>") {
		t.Fatalf("unset round-trip failed:\n%s", o)
	}
}

// TestNoPhantomModified pins bug 1: the TUI seeds builtins through
// replaceAll at startup, and replaceAll used to latch modified — every TUI
// session claimed unsaved changes before the first keystroke. Seeding and
// the entire play path must be state-neutral on both axes.
func TestNoPhantomModified(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)

	runOrFatal(t, s, &out, `
builtin sound
builtin pattern
`)
	if s.sounds.modified || s.pats.modified {
		t.Fatalf("seeding alone latched modified (sounds=%v patterns=%v)",
			s.sounds.modified, s.pats.modified)
	}

	runOrFatal(t, s, &out, `
music start
bpm 150
slot 0 beat_driving
wait 30
note 52
hit kick
music stop
`)
	if s.sounds.modified || s.pats.modified {
		t.Fatalf("play path latched modified (sounds=%v patterns=%v)\n%s",
			s.sounds.modified, s.pats.modified, out.String())
	}
	if d := s.sounds.dirtyNames(); len(d) != 0 {
		t.Fatalf("phantom dirty sounds: %v", d)
	}
	if d := s.pats.dirtyNames(); len(d) != 0 {
		t.Fatalf("phantom dirty patterns: %v", d)
	}
	if strings.Contains(out.String(), "auto-applied") {
		t.Fatalf("play path applied something:\n%s", out.String())
	}
}

// TestRevertContract pins bug 2. Contract: revert is registry-level. (1) An
// un-applied edit reverts to the last-applied content. (2) Revert after
// apply is the identity — apply moved the edits into the registry — and must
// say so rather than claim a restore. (3) modified stays latched either way:
// it tracks disk divergence and only save/replaceAll re-anchor (see doc[T]).
func TestRevertContract(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)

	runOrFatal(t, s, &out, `
new pattern rp
apply rp
set rp.track.0.event.0.vel 0.4
revert rp
show rp.track.0.event.0.vel
`)
	o := out.String()
	i := strings.Index(o, `reverted pattern "rp"`)
	if i < 0 {
		t.Fatalf("real revert not reported:\n%s", o)
	}
	if !strings.Contains(o[i:], "= 0.9") { // new seeds vel 0.9; apply snapshotted it
		t.Fatalf("revert did not restore the applied content:\n%s", o)
	}
	if d := s.pats.dirtyNames(); len(d) != 0 {
		t.Fatalf("revert must clear dirty: %v", d)
	}
	if !s.pats.modified {
		t.Fatal("modified must stay latched after revert (disk was never written)")
	}

	out.Reset()
	runOrFatal(t, s, &out, `
set rp.track.0.event.0.vel 0.4
apply rp
revert rp
show rp.track.0.event.0.vel
`)
	o = out.String()
	if strings.Contains(o, "reverted pattern") {
		t.Fatalf("revert-after-apply must not claim a restore:\n%s", o)
	}
	if !strings.Contains(o, "matches registry") {
		t.Fatalf("no-op revert not reported:\n%s", o)
	}
	if !strings.Contains(o, "= 0.4") {
		t.Fatalf("apply-then-revert must keep the applied content:\n%s", o)
	}

	// Sound branch shares the mechanism; pin the shape once.
	out.Reset()
	runOrFatal(t, s, &out, `
new sound rs
apply rs
set rs.duration 0.35
revert rs
show rs.duration
`)
	if o = out.String(); !strings.Contains(o, `reverted sound "rs"`) || !strings.Contains(o, "= 0.2") {
		t.Fatalf("sound revert failed:\n%s", o)
	}
}

// TestEditOpensWhatIsSelected: e opens a pattern in the editor's grid and puts
// the keys in a sound's fields, neither as new; enter in the grid takes a hit off
// and puts one on, and a clone lands in its fields with its tracks open.
func TestEditOpensWhatIsSelected(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, "new pattern bp1\nnew sound bs1")
	a := newTUIApp(s, NewLogBuffer(100))
	key := func(k terminal.Key, r rune) { a.editorKey(terminal.Event{Type: terminal.EventKey, Key: k, Rune: r}) }

	a.kind = kindSound
	a.cursorTo("bs1")
	a.editSel()
	if a.focus != focusFields || a.fresh != "" {
		t.Fatalf("e on a sound: focus %d, fresh %q; want its fields, editing", a.focus, a.fresh)
	}
	a.focus, a.kind = focusMain, kindPattern
	a.cursorTo("bp1")
	a.editSel()
	if a.view != viewEdit || a.focus != focusGrid || a.ed.name != "bp1" || a.fresh != "" {
		t.Fatalf("e on a pattern: view %d, focus %d; want its grid, editing", a.view, a.focus)
	}
	key(terminal.KeyEnter, 0) // the seed's hit at step 0
	if d, _ := s.pats.get("bp1"); eventAt(d, 0, 0) != -1 {
		t.Fatal("enter on a hit must take it off")
	}
	key(terminal.KeyRune, 'l')
	key(terminal.KeyEnter, 0)
	if d, _ := s.pats.get("bp1"); eventAt(d, 0, 1) < 0 || d.Track[0].Event[eventAt(d, 0, 1)].Vel != gridDefaultVel {
		t.Fatalf("enter on an empty step must put a hit there at %g", gridDefaultVel)
	}
	key(terminal.KeyEscape, 0)

	a.promptClone()
	a.editField.SetValue("bp2")
	a.promptKey(terminal.Event{Type: terminal.EventKey, Key: terminal.KeyEnter})
	if !s.pats.has("bp2") || a.selName() != "bp2" || a.focus != focusFields || !a.exp.IsExpanded("bp2.track") {
		t.Fatalf("a clone must land in its fields, its tracks open: at %q, focus %d", a.selName(), a.focus)
	}
}

// TestWriteSingleEntry pins the export contract: exactly one entry lands in
// the file, it round-trips through the loader, and neither dirty nor
// modified move — write is not a baseline event.
func TestWriteSingleEntry(t *testing.T) {
	dir := t.TempDir()
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)

	pf := filepath.Join(dir, "one_pat.toml")
	sf := filepath.Join(dir, "one_snd.toml")
	runOrFatal(t, s, &out, fmt.Sprintf(`
new pattern wp1
new pattern wp2
new sound ws1
write wp1 %s
write ws1 %s
`, pf, sf))

	if !s.pats.modified || !s.sounds.modified {
		t.Fatal("write must not clear modified — save owns the baseline")
	}
	if !s.pats.isDirty("wp1") || !s.sounds.isDirty("ws1") {
		t.Fatal("write must not clear dirty — the registry axis is untouched")
	}

	data, err := os.ReadFile(pf)
	if err != nil {
		t.Fatal(err)
	}
	pdefs, err := audio.LoadPatternDefs(data)
	if err != nil {
		t.Fatal(err)
	}
	if len(pdefs) != 1 || pdefs[0].Name != "wp1" {
		t.Fatalf("want exactly wp1, got %d pattern(s)", len(pdefs))
	}

	if data, err = os.ReadFile(sf); err != nil {
		t.Fatal(err)
	}
	sdefs, err := audio.LoadSoundsTOML(data)
	if err != nil {
		t.Fatal(err)
	}
	if len(sdefs.Sound) != 1 || sdefs.Sound[0].Name != "ws1" {
		t.Fatalf("want exactly ws1, got %d sound(s)", len(sdefs.Sound))
	}
}

// TestVoicesAreAuthoredAsData is the rule that a tonal voice is an entry of the
// sound document: made, edited, validated, applied and heard like a sound, saved
// with the sounds and loaded back, a new name an instrument a pattern takes.
func TestVoicesAreAuthoredAsData(t *testing.T) {
	dir := t.TempDir()
	sndFile := filepath.Join(dir, "sounds.toml")
	var out bytes.Buffer
	s := newTestSession(t, &out)
	runOrFatal(t, s, &out, fmt.Sprintf(`
builtin voice
ls voice
new voice glass
set glass.wave modal
set glass.partials 16
set glass.decay_time 1.5
set glass.unison 9                   # set checks syntax alone; the bound holds at validate
! validate glass
unset glass.unison
validate glass
new voice kick                       # a drum's name is not a voice's: validate says so
! validate kick
del kick
set lead.wave square                 # retune a shipped voice in place
apply all
music start
note 60 0.8 2 glass
new pattern gp
set gp.track.0.instr glass
set gp.track.0.event.0.deg 2
validate gp
apply gp
music stop
save sound %s
stat
`, sndFile))
	if !strings.Contains(out.String(), "auto-applied") && !strings.Contains(out.String(), "applied voice \"glass\"") {
		t.Fatalf("glass was never applied:\n%s", out.String())
	}
	if id, ok := audio.InstrumentByName("glass"); !ok || id < audio.InstrumentCount {
		t.Fatalf("glass is not an instrument after apply: %d %v", id, ok)
	}
	if audio.VoiceDefByName("lead").Wave != "square" {
		t.Fatal("the retuned lead did not reach the registry")
	}
	teardown(t, s)

	var out2 bytes.Buffer
	s2 := newTestSession(t, &out2)
	runOrFatal(t, s2, &out2, fmt.Sprintf(`
load sound %s
show glass
ls voice glass
`, sndFile))
	teardown(t, s2)
	if !strings.Contains(out2.String(), "wave = \"modal\"") || !strings.Contains(out2.String(), "voice(s) loaded") {
		t.Fatalf("the saved voice did not come back:\n%s", out2.String())
	}
}

// TestMixVerb pins mix's contract: append-only into dst, src untouched,
// dst-only dirty, same-kind enforced, result validates.
func TestMixVerb(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)

	runOrFatal(t, s, &out, `
new pattern base
new pattern part
set part.track.0.instr snare
set part.track.0.event.0.pos 8
mix part base
validate base
new sound sa
new sound sb
mix sb sa
validate sa
! mix sa part                 # cross-kind must fail
! mix base base               # self-mix is an accident, not a feature
`)
	d, _ := s.pats.get("base")
	if len(d.Track) != 2 {
		t.Fatalf("want 2 tracks in dst, got %d", len(d.Track))
	}
	if p, _ := s.pats.get("part"); len(p.Track) != 1 {
		t.Fatal("mix must not mutate src")
	}
	if sd, _ := s.sounds.get("sa"); len(sd.Layer) != 2 {
		t.Fatalf("want 2 layers in dst, got %d", len(sd.Layer))
	}
}

// TestUndoStepsBackOverEdits: undo [n] steps back over the last n commands that
// changed a document, whatever their verb; a command that changed none is no
// edit, and a script run inside one line undoes with it.
func TestUndoStepsBackOverEdits(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "two.slab"), []byte("new pattern r1\nnew pattern r2\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	runOrFatal(t, s, &out, fmt.Sprintf(`
new pattern a
set a.steps 32
take a lead 0:60
apply a
validate a
ls pattern
undo 2
run %s
undo
! undo 0
`, filepath.Join(dir, "two.slab")))
	if got := patternSteps(s, "a"); got != "16: kick 0" || s.has("r1") || s.has("r2") {
		t.Fatalf("want a as new, r1 and r2 gone, got %q:\n%s", got, out.String())
	}
	for _, want := range []string{"undid take: a back to 1 track", "undid set: a back to 1 track", "undid run: r1 removed, r2 removed"} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("want %q said:\n%s", want, out.String())
		}
	}
	runOrFatal(t, s, &out, "undo 5\n! undo")
	if s.has("a") || !strings.Contains(out.String(), "the history held 1 edit") {
		t.Fatalf("undo 5 over one edit: want a gone and the shortfall said:\n%s", out.String())
	}
}

// TestUndoRestoresWhatTheEditChanged: an undo puts back the entries one edit
// changed as they were, a new one removed and a deleted one back, with their
// marks and order, a mark an apply since made stale left dirty; a command that
// wrote many entries undoes as one, and the registry stays as it is.
func TestUndoRestoresWhatTheEditChanged(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	file := filepath.Join(t.TempDir(), "p.toml")
	runOrFatal(t, s, &out, fmt.Sprintf(`
new pattern a
new pattern src
new pattern dst
take src lead 0:60
apply all
mix src dst
undo
del src
mv a z
undo 2
save pattern %s
builtin pattern
undo
set a.steps 32
apply a
undo
`, file))
	if !strings.Contains(out.String(), "undid mix: dst back to 1 track") {
		t.Fatalf("want the mix's undo said:\n%s", out.String())
	}
	if got := strings.Join(s.pats.order, " "); got != "a src dst" || s.pats.src != file || patternSteps(s, "src") != "16: kick 0 lead 0" {
		t.Fatalf("want a, src and dst in order from %s, src whole, got %q from %s", file, got, s.pats.src)
	}
	if !strings.Contains(out.String(), "undid builtin: ") || !strings.Contains(out.String(), " patterns removed") {
		t.Fatalf("want builtin undone at once, counted:\n%s", out.String())
	}
	if s.pats.isDirty("src") || s.pats.isDirty("dst") || !s.pats.isDirty("a") || patternSteps(s, "a") != "16: kick 0" {
		t.Fatalf("want src and dst clean as applied, a at 16 steps and dirty: the registry holds its 32; dirty %v", s.pats.dirtyNames())
	}
	if p := audio.GetPattern(audio.PatternIDByName("a")); p == nil || p.Def().Steps != 32 {
		t.Fatal("undo must leave the registry as the apply left it")
	}
	for range undoDepth + 1 {
		runOrFatal(t, s, &out, "set a.steps 16")
	}
	out.Reset()
	runOrFatal(t, s, &out, "undo 1000")
	if !strings.Contains(out.String(), fmt.Sprintf("the history held %d edits", undoDepth)) {
		t.Fatalf("want the history bounded at %d:\n%s", undoDepth, out.String())
	}
}

// TestRedoMakesAgainWhatUndoTook: redo [n] makes again the last n edits undo took,
// the last taken first, a deleted entry gone again and a removed one back with
// its mark; an edit made since drops them, and undo takes a redo back.
func TestRedoMakesAgainWhatUndoTook(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, "new pattern a\nset a.steps 32\ntake a lead 0:60\nundo 2\nredo")
	if got := patternSteps(s, "a"); got != "32: kick 0" || !strings.HasSuffix(out.String(), "redid set: a back to 1 track\n") {
		t.Fatalf("redo after undo 2: want the set made again and the take not, got %q:\n%s", got, out.String())
	}
	runOrFatal(t, s, &out, "redo 5\n! redo")
	if got := patternSteps(s, "a"); got != "32: kick 0 lead 0" || !strings.Contains(out.String(), "redid take: a back to 2 tracks\nundo had taken 1 edit\n") {
		t.Fatalf("redo 5 over one undone edit: want the take back and the shortfall said, got %q:\n%s", got, out.String())
	}
	runOrFatal(t, s, &out, "undo\nset a.steps 8\n! redo\n! redo 0")
	if got := patternSteps(s, "a"); got != "8: kick 0" {
		t.Fatalf("an edit after an undo must drop what undo took, got %q:\n%s", got, out.String())
	}
	runOrFatal(t, s, &out, "apply a\nnew pattern b\ndel a\nundo 2\nredo 2")
	if s.has("a") || !s.has("b") || !s.pats.isDirty("b") || !strings.HasSuffix(out.String(), "redid new: b back to 1 track\nredid del: a removed\n") {
		t.Fatalf("redo 2: want b made again, unapplied, and a deleted again:\n%s", out.String())
	}
	runOrFatal(t, s, &out, "undo")
	if got := strings.Join(s.pats.order, " "); got != "a b" || s.pats.isDirty("a") || patternSteps(s, "a") != "8: kick 0" {
		t.Fatalf("undo of a redo: want a back as applied, before b, got %q, dirty %v", got, s.pats.dirtyNames())
	}
}

// TestCtrlZAndCtrlYUndoAndRedoAKeysEdit: ^Z in a pattern, the list and the fields
// takes back the last edit, every command one key ran at once, and ^Y makes it
// again; the keys leave the fields of an entry ^Z took away.
func TestCtrlZAndCtrlYUndoAndRedoAKeysEdit(t *testing.T) {
	a := newApp(t, 100, 24)
	s := a.s
	press(a, terminal.KeyRune, 'n')
	press(a, terminal.KeyEnter, 0)
	if !s.pats.has("new_1") || a.ed == nil {
		t.Fatalf("n: want new_1 open in the grid:\n%s", logOf(a))
	}
	press(a, terminal.KeyEnter, 0)
	press(a, terminal.KeyEnter, 0)
	a.ed.step = 4
	press(a, terminal.KeyEnter, 0)
	if got := patternSteps(s, "new_1"); got != "16: kick 0,4" {
		t.Fatalf("enter: want a first track and a hit at step 4, got %q", got)
	}
	press(a, terminal.KeyCtrlZ, 0)
	if got := patternSteps(s, "new_1"); got != "16: kick 0" {
		t.Fatalf("^Z in the grid: want the hit's add and sets undone at once, got %q:\n%s", got, logOf(a))
	}
	press(a, terminal.KeyCtrlY, 0)
	if got := patternSteps(s, "new_1"); got != "16: kick 0,4" {
		t.Fatalf("^Y in the grid: want the hit back, got %q:\n%s", got, logOf(a))
	}
	press(a, terminal.KeyEscape, 0)
	a.cursorTo("new_1")
	press(a, terminal.KeyDelete, 0)
	press(a, terminal.KeyDelete, 0)
	if s.pats.has("new_1") {
		t.Fatalf("delete twice left new_1:\n%s", logOf(a))
	}
	press(a, terminal.KeyCtrlZ, 0)
	if !s.pats.has("new_1") || a.selName() != "new_1" {
		t.Fatalf("^Z in the list: want new_1 back under the cursor, on %q:\n%s", a.selName(), logOf(a))
	}
	press(a, terminal.KeyCtrlY, 0)
	if s.pats.has("new_1") {
		t.Fatalf("^Y in the list: want new_1 deleted again:\n%s", logOf(a))
	}
	press(a, terminal.KeyCtrlZ, 0)
	press(a, terminal.KeyRune, 'f')
	if a.focus != focusFields {
		t.Fatalf("f: focus %d", a.focus)
	}
	for s.pats.has("new_1") && len(s.hist.edits) > 0 {
		press(a, terminal.KeyCtrlZ, 0)
	}
	if scr := screenOf(a); s.pats.has("new_1") || a.focus != focusMain || strings.Contains(scr, "fields · ") {
		t.Fatalf("^Z over the fields of a pattern it took away: focus %d\n%s", a.focus, scr)
	}
	press(a, terminal.KeyCtrlY, 0)
	if !s.pats.has("new_1") {
		t.Fatalf("^Y: want new_1 made again:\n%s", logOf(a))
	}
	// a row ^Z brings back over the cursor leaves the fields on their entry
	press(a, terminal.KeyRune, 'n')
	press(a, terminal.KeyEnter, 0)
	press(a, terminal.KeyEscape, 0)
	a.cursorTo("new_1")
	press(a, terminal.KeyDelete, 0)
	press(a, terminal.KeyDelete, 0)
	press(a, terminal.KeyRune, 'f')
	if a.selName() != "new_2" || a.focus != focusFields {
		t.Fatalf("f after the delete: on %q, focus %d", a.selName(), a.focus)
	}
	press(a, terminal.KeyCtrlZ, 0)
	if !s.pats.has("new_1") || a.selName() != "new_2" || a.focus != focusFields {
		t.Fatalf("^Z bringing new_1 back over the cursor: on %q, focus %d", a.selName(), a.focus)
	}
}

// waitFor polls an engine-side condition: transport and slot commands take
// effect on the mixer's tick, so asserting them right after an exec races it
// (reliably under -race); RegisterPattern is mutex-synchronous and needs no
// wait. A loaded run drops ticks, and a verb under the race detector on a busy
// runner takes many seconds, so the deadline is wide.
func waitFor(t testing.TB, cond func() bool, msg string) {
	t.Helper()
	for deadline := time.Now().Add(60 * time.Second); time.Now().Before(deadline); {
		if cond() {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatal(msg)
}

// earSink is a host's speakers in a test: it keeps the stream, so the test reads
// how far its two ears stand apart
type earSink struct {
	mu  sync.Mutex
	pcm []byte
}

func (e *earSink) Write(p []byte) (int, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.pcm = append(e.pcm, p...)
	return len(p), nil
}

func (e *earSink) Close() error { return nil }

// apart is the furthest the two ears stand apart over the last frames written,
// in 16-bit steps; -1 before that many are
func (e *earSink) apart(frames int) int {
	e.mu.Lock()
	defer e.mu.Unlock()
	at := len(e.pcm) - frames*audio.AudioBytesPerFrame
	if at < 0 {
		return -1
	}
	far := 0
	for ; at < len(e.pcm); at += audio.AudioBytesPerFrame {
		l, r := int(int16(binary.LittleEndian.Uint16(e.pcm[at:]))), int(int16(binary.LittleEndian.Uint16(e.pcm[at+2:])))
		far = max(far, l-r, r-l)
	}
	return far
}

// TestBinauralLaysABedUnderTheMusicAndTakesItAway: the verb sets the stream's
// two ears a beat apart while the music plays, says what it laid, refuses a bed
// the engine would not play as asked, and off brings both ears back to one mix.
func TestBinauralLaysABedUnderTheMusicAndTakesItAway(t *testing.T) {
	var out bytes.Buffer
	ears := &earSink{}
	s, err := NewSession(Options{Sink: ears, SfxVolume: 0.5, Out: &out})
	if err != nil || s.startErr != nil {
		t.Fatalf("a session on a host's speakers: %v, %v", err, s.startErr)
	}
	defer teardown(t, s)
	tenth := audio.AudioSampleRate / 10
	runOrFatal(t, s, &out, `
music start
! binaural 30 10 0.1                 # a carrier under the engine's lowest
! binaural 220 50 0.1                # a beat over its highest
! binaural 220 10 0                  # no level: off says that
! binaural nan 10 0.1
! binaural 220 10
binaural 220 10 0.1
`)
	waitFor(t, func() bool { return ears.apart(tenth) > 1000 }, "no bed came: the two ears stayed one channel")
	if !strings.Contains(out.String(), "a beat of 10 Hz on 220, the left ear at 215 Hz and the right at 225") {
		t.Errorf("the verb does not say the bed it laid:\n%s", out.String())
	}
	runOrFatal(t, s, &out, "binaural off\nbinaural")
	waitFor(t, func() bool { return ears.apart(tenth) == 0 }, "the bed never left: the two ears stayed apart")
	if !strings.HasSuffix(out.String(), "binaural bed off\nbinaural bed off\n") {
		t.Errorf("off, and the verb bare after it, do not say the bed is off:\n%s", out.String())
	}
}

// TestEnterPutsAPatternInTheMixAndTakesItOut: Enter on a pattern out of the mix
// auto-applies it, puts it in its slot and starts the transport; Enter on it
// again takes it out, and the transport stops once no slot plays.
func TestEnterPutsAPatternInTheMixAndTakesItOut(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)

	a := newTUIApp(s, NewLogBuffer(50))
	runOrFatal(t, s, &out, "new pattern ap")
	a.cursorTo("ap")

	a.enterSel()
	id := audio.PatternIDByName("ap")
	if id == audio.PatternSilence {
		t.Fatal("enter must auto-apply the dirty pattern (registration is synchronous)")
	}
	waitFor(t, func() bool { return s.eng.SlotPattern(0) == id },
		"the pattern must publish into slot 0")
	waitFor(t, func() bool { return s.eng.IsMusicPlaying() },
		"a pattern put in the mix must start the transport")

	a.enterSel()
	waitFor(t, func() bool { return s.eng.SlotPattern(0) == audio.PatternSilence },
		"enter again must take the pattern out of its slot")
	waitFor(t, func() bool { return !s.eng.IsMusicPlaying() },
		"the transport must stop once no slot plays (stop applies on the mixer tick)")
}

// TestDeleteAsksTwiceForWhatHoldsWork: Delete on a list's row asks and deletes
// nothing, any other key withdraws the question, and Delete on the row again
// deletes it; Backspace is Delete's equal.
func TestDeleteAsksTwiceForWhatHoldsWork(t *testing.T) {
	a := newApp(t, 100, 24)
	if err := RunScript(a.s, strings.NewReader("new pattern dp\nnew pattern dq")); err != nil {
		t.Fatal(err)
	}
	a.cursorTo("dp")
	press(a, terminal.KeyDelete, 0)
	if !a.s.pats.has("dp") || !strings.Contains(screenOf(a), "del again deletes dp") {
		t.Fatalf("the first Delete must ask and delete nothing:\n%s", screenOf(a))
	}
	press(a, terminal.KeyDown, 0)
	press(a, terminal.KeyUp, 0)
	press(a, terminal.KeyDelete, 0)
	if !a.s.pats.has("dp") {
		t.Fatal("a key between must withdraw the question")
	}
	press(a, terminal.KeyDelete, 0)
	if a.s.pats.has("dp") {
		t.Fatalf("Delete twice must delete dp:\n%s", logOf(a))
	}
	a.cursorTo("dq")
	press(a, terminal.KeyBackspace, 0)
	press(a, terminal.KeyBackspace, 0)
	if a.s.pats.has("dq") {
		t.Fatalf("Backspace twice must delete dq as Delete does:\n%s", logOf(a))
	}
}

// TestDeleteInAPatternTakesTheNoteThenTheTrack: in a pattern Delete takes the hit
// under the cursor at once; on a step with none it asks for the track, and in a
// pattern with no track for the pattern, each deleted by the second press.
func TestDeleteInAPatternTakesTheNoteThenTheTrack(t *testing.T) {
	a := newApp(t, 100, 24)
	if err := RunScript(a.s, strings.NewReader("new pattern gd")); err != nil {
		t.Fatal(err)
	}
	a.cursorTo("gd")
	press(a, terminal.KeyRune, 'e')
	press(a, terminal.KeyDelete, 0)
	if got := patternSteps(a.s, "gd"); got != "16: kick " {
		t.Fatalf("Delete on a hit must take it at once, got %q:\n%s", got, logOf(a))
	}
	press(a, terminal.KeyDelete, 0)
	if d, _ := a.s.pats.get("gd"); len(d.Track) != 1 || !strings.Contains(screenOf(a), "del again deletes track 0, kick with 0 hits") {
		t.Fatalf("Delete on an empty step must ask for the track:\n%s", screenOf(a))
	}
	press(a, terminal.KeyDelete, 0)
	if d, _ := a.s.pats.get("gd"); len(d.Track) != 0 {
		t.Fatalf("the second Delete must delete the track:\n%s", logOf(a))
	}
	press(a, terminal.KeyDelete, 0)
	if !a.s.pats.has("gd") || !strings.Contains(screenOf(a), "del again deletes gd · the pattern, out of its slot too") {
		t.Fatalf("Delete with no track must ask for the pattern:\n%s", logOf(a))
	}
	press(a, terminal.KeyDelete, 0)
	if a.s.pats.has("gd") || a.ed != nil || a.view != viewList {
		t.Fatalf("the second Delete must delete gd and go back to the list: view %d\n%s", a.view, logOf(a))
	}
}

// TestDeleteInTheFieldsAsksForATrackOrALayer: over an entry's fields Delete asks
// twice for an element that holds work, a track or a layer, and takes one of
// what those hold, a note, at once.
func TestDeleteInTheFieldsAsksForATrackOrALayer(t *testing.T) {
	a := newApp(t, 100, 30)
	if err := RunScript(a.s, strings.NewReader("new pattern fd\ntake fd lead 0:60 4:62")); err != nil {
		t.Fatal(err)
	}
	a.cursorTo("fd")
	press(a, terminal.KeyRune, 'f')
	at := func(key string) {
		t.Helper()
		press(a, terminal.KeyRune, 'L')
		for i := range a.nodes {
			if a.nodes[i].Key == key {
				a.tree.Cursor = i
				return
			}
		}
		t.Fatalf("no field %s:\n%s", key, screenOf(a))
	}
	at("fd.track.1.event.1")
	press(a, terminal.KeyDelete, 0)
	if got := patternSteps(a.s, "fd"); got != "16: kick 0 lead 0" {
		t.Fatalf("Delete on a note must take it at once, got %q:\n%s", got, logOf(a))
	}
	at("fd.track.1")
	press(a, terminal.KeyDelete, 0)
	if got := patternSteps(a.s, "fd"); got != "16: kick 0 lead 0" || !strings.Contains(screenOf(a), "del again deletes fd.track.1") {
		t.Fatalf("Delete on a track must ask, got %q:\n%s", got, screenOf(a))
	}
	press(a, terminal.KeyDelete, 0)
	if got := patternSteps(a.s, "fd"); got != "16: kick 0" {
		t.Fatalf("the second Delete must delete the track, got %q:\n%s", got, logOf(a))
	}
}

// TestCtrlDDuplicatesARowAndATrack: ^D in the list asks what the copy is called,
// offering the first free name, and in a pattern copies the cursor's track and
// goes to the copy.
func TestCtrlDDuplicatesARowAndATrack(t *testing.T) {
	a := newApp(t, 100, 24)
	if err := RunScript(a.s, strings.NewReader("new pattern dd\nnew pattern dd_2")); err != nil {
		t.Fatal(err)
	}
	a.cursorTo("dd")
	press(a, terminal.KeyCtrlD, 0)
	if a.mode != modePrompt || a.promptLabel != "duplicate dd as: " || a.editField.Value() != "dd_3" {
		t.Fatalf("^D in the list: mode %d asking %q with %q", a.mode, a.promptLabel, a.editField.Value())
	}
	press(a, terminal.KeyEnter, 0)
	if !a.s.pats.has("dd_3") || a.selName() != "dd_3" {
		t.Fatalf("enter: want dd_3 under the cursor, on %q:\n%s", a.selName(), logOf(a))
	}
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyCtrlD, 0)
	if a.editField.Value() != "dd_4" {
		t.Fatalf("^D on dd_3 offers %q, want the name counted on", a.editField.Value())
	}
	press(a, terminal.KeyEscape, 0)
	a.cursorTo("dd")
	press(a, terminal.KeyRune, 'e')
	press(a, terminal.KeyCtrlD, 0)
	if got := patternSteps(a.s, "dd"); got != "16: kick 0 kick 0" || a.ed == nil || a.ed.trk != 1 {
		t.Fatalf("^D in a pattern: want the track copied and the cursor on the copy, got %q:\n%s", got, logOf(a))
	}
	press(a, terminal.KeyCtrlZ, 0)
	if got := patternSteps(a.s, "dd"); got != "16: kick 0" || a.ed.trk != 0 {
		t.Fatalf("^Z: want the copy gone and the cursor on a track, got %q at track %d", got, a.ed.trk)
	}
}

// TestTakeLandsOnTheKeysDegrees: take writes the notes played onto the degrees of
// the key that sound them, a chord's notes kept apart on their step, and a note
// outside the key lands on the nearest degree, the lower on a tie, with an
// accidental for the semitone left.
func TestTakeLandsOnTheKeysDegrees(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	// E2 phrygian is E F G A B C D; the notes are E3, G3 and B3 together, F#3
	runOrFatal(t, s, &out, "key 40 phrygian\nnew pattern tk\ndel tk.track.0\ntake tk piano 0:52 4:55 4:59 8:54")
	d, _ := s.pats.get("tk")
	if len(d.Track) != 1 || d.Track[0].Instr != "piano" {
		t.Fatalf("want one piano track:\n%s", out.String())
	}
	type at struct{ pos, deg, oct, acc int }
	var got []at
	for _, e := range d.Track[0].Event {
		got = append(got, at{e.Pos, e.Deg, e.Oct, e.Acc})
	}
	if want := []at{{0, 0, 1, 0}, {4, 2, 1, 0}, {4, 4, 1, 0}, {8, 1, 1, 1}}; !slices.Equal(got, want) {
		t.Fatalf("take events %v, want %v (F#3 as F sharp)", got, want)
	}
	if !strings.Contains(out.String(), "1 note(s) outside E2 phrygian carry an accidental") {
		t.Fatalf("take must say what carries an accidental:\n%s", out.String())
	}
}

// TestTooSmallTakesNoKeys: on a screen too small for the views a key does nothing
// but quit, and the ticker asks for no frame.
func TestTooSmallTakesNoKeys(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	a := newTUIApp(s, NewLogBuffer(50))
	a.w, a.h, a.dirty = minW-1, minH, false
	lines := len(a.log.lines)
	for _, r := range "ne: m" {
		a.handle(terminal.Event{Type: terminal.EventKey, Key: terminal.KeyRune, Rune: r})
	}
	a.handle(terminal.Event{Type: terminal.EventKey, Key: terminal.KeyNone})
	if a.view != viewList || a.mode != modeNormal || len(a.log.lines) != lines || a.dirty {
		t.Fatalf("a hidden view acted: view %d mode %d dirty %v log %q", a.view, a.mode, a.dirty, a.log.lines)
	}
	a.handle(terminal.Event{Type: terminal.EventKey, Key: terminal.KeyCtrlQ})
	if !a.quit {
		t.Fatal("^Q must still quit")
	}
}

// TestRollPlacesANoteOnItsPitch: the roll puts a note at the cursor's pitch, and
// . moves it a degree up, into the next octave past the scale's last degree.
func TestRollPlacesANoteOnItsPitch(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, "new pattern rl\nset rl.track.0.instr lead\ndel rl.track.0.event.0")
	a := newTUIApp(s, NewLogBuffer(100))
	a.openEditor("rl", focusGrid)
	key := func(r rune) { a.editorKey(terminal.Event{Type: terminal.EventKey, Key: terminal.KeyRune, Rune: r}) }
	key('r') // an empty track opens on the second octave's root
	for range 6 {
		key('k')
	}
	a.editorKey(terminal.Event{Type: terminal.EventKey, Key: terminal.KeyEnter})
	key('.')
	d, _ := s.pats.get("rl")
	if evs := d.Track[0].Event; len(evs) != 1 || evs[0].Pos != 0 || evs[0].Deg != 0 || evs[0].Oct != 3 {
		t.Fatalf("want one note at step 0, degree 0 of octave 3, got %+v", evs)
	}
}

// writeFile writes a file a test lays out, its folders made first
func writeFile(t testing.TB, file, data string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(file), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(file, []byte(data), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestTheRootHoldsSettingsAndTheRip: the stapes root, the user's or -config-dir's
// alone, holds stapes.toml, rip.toml, ripframe.bin and ripnotes.bin, flat; nothing of vif's root
// is read, and a key stapes.toml cannot hold is refused by name.
func TestTheRootHoldsSettingsAndTheRip(t *testing.T) {
	base := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", base)
	user := filepath.Join(base, rootName)
	writeFile(t, filepath.Join(user, settingsFile), "[audio]\nbuffer_ms = 20\n")
	writeFile(t, filepath.Join(user, ripFile), "[rip]\n")
	writeFile(t, filepath.Join(user, frameFile), "weights")
	writeFile(t, filepath.Join(user, notesFile), "weights")
	writeFile(t, filepath.Join(base, "vif", "vif.toml"), "[audio]\nbuffer_ms = 30\n")
	writeFile(t, filepath.Join(base, vifAudio, ripFile), "[rip]\n")
	f, err := ResolveFiles("", "", "")
	if err != nil || f.buffer != 20*time.Millisecond || f.rip != filepath.Join(user, ripFile) || f.frame != filepath.Join(user, frameFile) || f.notes != filepath.Join(user, notesFile) {
		t.Fatalf("the user's root gave %+v, %v; want its buffer, rip.toml, ripframe.bin and ripnotes.bin", f, err)
	}
	dir := t.TempDir()
	if f, err = ResolveFiles(dir, "", ""); err != nil || f.buffer != 0 || f.rip != "" || f.frame != "" || f.notes != "" || f.ripTarget != filepath.Join(dir, ripFile) {
		t.Fatalf("-config-dir gave %+v, %v; want that root alone", f, err)
	}
	writeFile(t, filepath.Join(dir, settingsFile), "[paths]\nroot = \"elsewhere\"\n")
	if _, err = ResolveFiles(dir, "", ""); err == nil || !strings.Contains(err.Error(), `unknown key "paths"`) {
		t.Fatalf("a key stapes.toml cannot hold gave %v; want it refused by name", err)
	}
}

// saveModel writes random weights of cfg to file as the trainer's export writes
// them (exported)
func saveModel(t *testing.T, file string, cfg transformer.Config) {
	t.Helper()
	writeFile(t, file, string(exported(t, cfg, 1)))
}

// exported is random weights of cfg by a seed as the trainer's export writes them: a
// notes model's sure head, frameout's last row, zero, and the checksum written
// again
func exported(tb testing.TB, cfg transformer.Config, seed uint64) []byte {
	tb.Helper()
	m, err := transformer.NewRandom(cfg, seed)
	if err != nil {
		tb.Fatal(err)
	}
	var b bytes.Buffer
	if err := m.Save(&b); err != nil {
		tb.Fatal(err)
	}
	data, le := b.Bytes(), binary.LittleEndian
	if slices.ContainsFunc(cfg.Outputs, func(h transformer.Head) bool { return h.Name == ripmodels.HeadSure }) {
		at := bytes.Index(data, []byte("frameout.weight")) + len("frameout.weight") // then its rank, 2, and its dims
		rows, cols := int(le.Uint32(data[at+1:])), int(le.Uint32(data[at+5:]))
		clear(data[at+9+4*(rows-1)*cols : at+9+4*rows*cols])
		h := fnv.New64a()
		h.Write(data[:len(data)-8])
		le.PutUint64(data[len(data)-8:], h.Sum64())
	}
	return data
}

// TestTheNotesModelLoadsBesideTheFrameModel: ripnotes.bin beside ripframe.bin gives
// rip its notes, and the session and stat name the frame model and the notes
// model with their files; alone, it is named and no model loads.
func TestTheNotesModelLoadsBesideTheFrameModel(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	dir := t.TempDir()
	save := func(name string, cfg transformer.Config) { saveModel(t, filepath.Join(dir, name), cfg) }
	open := func() (*Session, *bytes.Buffer) {
		files, err := ResolveFiles(dir, "", "")
		if err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		s, err := NewSession(Options{Backend: "null", Out: &out, Files: files})
		if err != nil {
			t.Fatal(err)
		}
		return s, &out
	}
	notes := ripmodels.NotesSpec()
	notes.Cells.Reduce, notes.Cells.Wide, notes.Cells.Cell, notes.Cells.Frame = 2, 3, 4, 5
	save(notesFile, notes)
	s, out := open()
	if s.frontEnd != nil || !strings.Contains(out.String(), "no "+frameFile+" beside it") {
		t.Errorf("a notes model alone loaded %v: %s", s.frontEnd != nil, out)
	}
	teardown(t, s)

	frame := ripmodels.FrameSpec()
	frame.Dim, frame.Heads, frame.Layers, frame.FFN = 8, 2, 1, 8
	save(frameFile, frame)
	s, out = open()
	defer teardown(t, s)
	named := "the frame model " + filepath.Join(dir, frameFile) + " ("
	notesNamed := ", the notes model " + filepath.Join(dir, notesFile) + " ("
	if s.frontEnd == nil || len(s.frontEnd.Models) != 2 || !strings.Contains(out.String(), named) || !strings.Contains(out.String(), notesNamed) {
		t.Fatalf("a model and a notes model gave notes %v: %s", s.frontEnd != nil && len(s.frontEnd.Models) == 2, out)
	}
	out.Reset()
	runOrFatal(t, s, out, "stat\n")
	if !strings.Contains(out.String(), named) || !strings.Contains(out.String(), notesNamed) {
		t.Errorf("stat names not each model: %s", out)
	}
}

// TestARootIsLoadedByItsBundle: bundle writes a root's files as one line once they
// load together, the root is then loaded by it, and a file it names swapped or
// gone, or one of the root's rip it does not name, is refused by name, at the
// built-in parameters, and a rip refuses; a judge the models do not read, or
// bars fitted through another notes model, is no bundle.
func TestARootIsLoadedByItsBundle(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	root, table := t.TempDir(), filepath.Join(t.TempDir(), "table.txt")
	frame, notes := ripmodels.FrameSpec(), ripmodels.NotesSpec()
	frame.Dim, frame.Heads, frame.Layers, frame.FFN = 8, 2, 1, 8
	notes.Cells.Reduce, notes.Cells.Wide, notes.Cells.Cell, notes.Cells.Frame = 2, 3, 4, 5
	saveModel(t, filepath.Join(root, frameFile), frame)
	saveModel(t, filepath.Join(root, notesFile), notes)
	fe, _, _, err := loadFrontEnd([]string{filepath.Join(root, frameFile), filepath.Join(root, notesFile)})
	if err != nil {
		t.Fatal(err)
	}
	other := fe.Weights
	other.Notes++
	writeFile(t, filepath.Join(root, judgeFile), string(judgeBytes(other, [2]float64{0.9, 0.1})))
	writeFile(t, filepath.Join(root, ripFile), "[rip]\nstrike = 0.6\n")
	writeFile(t, kindFile(root, soundVoice), "[rip]\nrelease = 0.575\n")
	writeFile(t, table, "kind  set  notes\nguitar  kinds  0.819\n")
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	loops, err := s.corpus(tuneOptions{loops: 1, bars: 2, seed: 7, steady: true})
	if err != nil {
		t.Fatal(err)
	}
	wav := filepath.Join(t.TempDir(), "loop.wav")
	writeWAV(t, wav, loops[0].audio)
	bars := filepath.Join(root, barsFile)
	runOrFatal(t, s, &out, "bars "+bars+"\n")
	line := fmt.Sprintf("bundle %s table %s needs v0.1.0\n", root, table)
	if err := Execute(s, line); err == nil || !strings.Contains(err.Error(), "notes model") {
		t.Errorf("a bundle of a judge fitted through another notes model: %v", err)
	}
	writeFile(t, filepath.Join(root, judgeFile), string(judgeBytes(fe.Weights, [2]float64{0.9, 0.1})))
	if err := Execute(s, line); err == nil || !strings.Contains(err.Error(), barsFile+": fitted through the notes model") {
		t.Errorf("a bundle of bars fitted through another notes model: %v", err)
	}
	sum, _ := fileSum(filepath.Join(root, notesFile))
	data, _ := os.ReadFile(bars)
	writeFile(t, bars, strings.Replace(string(data), builtInBarsNotes, sum, 1))
	runOrFatal(t, s, &out, line)
	open := func() (*Session, string) {
		files, err := ResolveFiles(root, "", "")
		if err != nil {
			t.Fatal(err)
		}
		var said bytes.Buffer
		r, err := NewSession(Options{Backend: "null", Out: &said, Files: files})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { teardown(t, r) })
		return r, said.String()
	}
	r, said := open()
	b, err := readBundle(root)
	if err != nil || r.frontEnd == nil || len(r.frontEnd.Models) != 2 || r.judge == nil || r.rip.Strike != 0.6 || r.kinds[soundVoice].Release != 0.575 || r.bars.file != bars ||
		!strings.Contains(said, "its 6 file(s) as it names them, read under audio v0.1.0") || len(b.Table) != 2 || len(b.Models[1].Heads) != len(notes.Outputs) ||
		b.Judge.NotesDigest != fmt.Sprintf("%016x", fe.Weights.Notes) || b.Bars.Notes != sum {
		t.Fatalf("the root's bundle %+v (%v) loaded models %v, a judge %v, strike %v, %s: %s", b, err, r.frontEnd != nil, r.judge != nil, r.rip.Strike, r.bars, said)
	}
	for _, c := range []struct {
		file, says string
		change     func()
	}{
		{kindFile(root, soundVoice), "rip.voice.toml is not the bundle's: its sha256", func() { writeFile(t, kindFile(root, soundVoice), "[rip]\nrelease = 0.6\n") }},
		{bars, barsFile + " is not the bundle's: its sha256", func() { writeFile(t, bars, strings.Replace(string(data), builtInBarsNotes, sum, 1)+"\n") }},
		{kindFile(root, soundGuitar), "rip.guitar.toml is not the bundle's: it names no such file", func() { writeFile(t, kindFile(root, soundGuitar), "[rip]\n") }},
		{filepath.Join(root, judgeFile), judgeFile + ": open ", func() { os.Remove(filepath.Join(root, judgeFile)) }},
	} {
		was, _ := os.ReadFile(c.file)
		c.change()
		r, said := open()
		if r.frontEnd != nil || r.judge != nil || r.kinds != nil || r.rip.Strike != audio.DefaultRipParams().Strike || !strings.Contains(said, c.says) || !strings.Contains(said, "(no model loads, so a rip refuses") {
			t.Errorf("a root whose %s changed loaded models %v, a judge %v, kinds %v: %s", filepath.Base(c.file), r.frontEnd != nil, r.judge != nil, r.kinds, said)
		}
		if err := Execute(r, "rip "+wav+" loop"); err == nil || !strings.Contains(err.Error(), errNoModels.Error()) {
			t.Errorf("a root whose %s changed rips: %v", filepath.Base(c.file), err)
		}
		if was == nil {
			os.Remove(c.file)
		} else {
			writeFile(t, c.file, string(was))
		}
	}
}

// TestABundleThatNeedsANewerAudioIsRefused: a root's bundle that needs an audio
// newer than the build's, as semantic versions order them, is refused naming both;
// one that needs the build's or an older loads, as does any where the build's or
// the bundle's states no version, as a development build's "(devel)".
func TestABundleThatNeedsANewerAudioIsRefused(t *testing.T) {
	root := t.TempDir()
	frame := ripmodels.FrameSpec()
	frame.Dim, frame.Heads, frame.Layers, frame.FFN = 8, 2, 1, 8
	saveModel(t, filepath.Join(root, frameFile), frame)
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	was := builtAudio
	defer func() { builtAudio = was }()
	before := "v0.51.1-0.20261128000000-0123456789ab" // a commit before v0.51.1
	for _, c := range []struct {
		needs, built string
		refused      bool
	}{
		{"v0.52.0", "v0.51.1", true},
		{"v0.51.1", before, true},
		{"v0.51.1", "v0.51.1", false},
		{"v0.9.0", "v0.51.1", false},
		{"v0.52.0", "(devel)", false},
		{"(devel)", "v0.51.1", false},
	} {
		runOrFatal(t, s, &out, fmt.Sprintf("bundle %s needs %s", root, c.needs))
		builtAudio = c.built
		_, err := readBundle(root)
		refusal := fmt.Sprintf("it needs audio %s, newer than the %s this stapes was built with", c.needs, c.built)
		if c.refused && (err == nil || err.Error() != refusal) || !c.refused && err != nil {
			t.Errorf("a bundle that needs audio %s under a build of %s: %v", c.needs, c.built, err)
		}
	}
}

// TestTheNoticesNameWhatTheBinaryLinks: NOTICES names, on a line of its own, each
// module go list -deps ./... links whose LICENSE is not stapes' own, std for Go's
// standard library, and holds that license word for word.
func TestTheNoticesNameWhatTheBinaryLinks(t *testing.T) {
	var stderr bytes.Buffer
	list := exec.Command("go", "list", "-deps", "-f", "{{if .Standard}}std {{.Root}}{{else}}{{with .Module}}{{.Path}} {{.Dir}}{{end}}{{end}}", "./...")
	list.Stderr = &stderr
	deps, err := list.Output()
	if err != nil {
		t.Fatalf("go list -deps ./...: %v\n%s", err, stderr.String())
	}
	own, err := os.ReadFile("LICENSE")
	if err != nil {
		t.Fatal(err)
	}
	notices, err := os.ReadFile("NOTICES")
	if err != nil {
		t.Fatal(err)
	}
	named := map[string]bool{}
	for line := range strings.Lines(string(notices)) {
		named[strings.TrimSpace(line)] = true
	}
	seen := map[string]bool{}
	for line := range strings.Lines(string(deps)) {
		path, dir, _ := strings.Cut(strings.TrimSuffix(line, "\n"), " ")
		if path == "" || seen[path] {
			continue
		}
		seen[path] = true
		license, err := os.ReadFile(filepath.Join(dir, "LICENSE"))
		if path == "std" && err != nil { // a distribution's Go can keep its LICENSE elsewhere
			t.Logf("std's license is not read: %v", err)
			license, err = nil, nil
		}
		if err != nil {
			t.Errorf("%s: %v", path, err)
		} else if !bytes.Equal(license, own) && (!named[path] || !bytes.Contains(notices, license)) {
			t.Errorf("NOTICES must name %s on a line of its own and hold its license, %s", path, filepath.Join(dir, "LICENSE"))
		}
	}
}

// TestAFrameModelUnderItsOldNameIsNamedNotLoaded: a root that holds ripmodel.bin
// and no ripframe.bin says the file is to be renamed, loads nothing from it and
// a rip refuses.
func TestAFrameModelUnderItsOldNameIsNamedNotLoaded(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	root := t.TempDir()
	cfg := ripmodels.FrameSpec()
	cfg.Dim, cfg.Heads, cfg.Layers, cfg.FFN = 8, 2, 1, 8
	m, err := transformer.NewRandom(cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	var b bytes.Buffer
	if err := m.Save(&b); err != nil {
		t.Fatal(err)
	}
	old := filepath.Join(root, oldFrameFile)
	writeFile(t, old, b.String())
	files, err := ResolveFiles(root, "", "")
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	s, err := NewSession(Options{Backend: "null", Out: &out, Files: files})
	if err != nil {
		t.Fatal(err)
	}
	defer teardown(t, s)
	said := oldFrameFile + " is now " + frameFile + ", so rename " + old + " (no model loads, so a rip refuses)"
	if s.frontEnd != nil || !strings.Contains(out.String(), said) {
		t.Errorf("a root holding %s alone loaded a model %v and said: %s", oldFrameFile, s.frontEnd != nil, out.String())
	}
}

// TestDocumentsFollowTheSearchPath: the documents are found in vif's audio folder,
// whatever the root, and save back there, an untitled one included, where vif reads
// it next run; -config-music and -config-sounds name a document outright.
func TestDocumentsFollowTheSearchPath(t *testing.T) {
	base := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", base)
	music := filepath.Join(base, vifAudio, musicFile)
	writeFile(t, music, "[[pattern]]\nname = \"installed\"\nsteps = 16\n[[pattern.track]]\ninstr = \"kick\"\nevent = [{ pos = 0, vel = 1.0 }]\n")
	named := filepath.Join(t.TempDir(), "mine.toml")
	writeFile(t, named, "")
	if f, err := ResolveFiles("", "", named); err != nil || f.sounds != named || f.soundsTarget != named || f.music != music {
		t.Fatalf("a named sound document gave %+v, %v", f, err)
	}
	f, err := ResolveFiles(t.TempDir(), "", "")
	if err != nil || f.music != music || f.sounds != "" || f.soundsTarget != filepath.Join(base, vifAudio, soundsFile) {
		t.Fatalf("got %+v, %v; want vif's music.toml, and its folder for sounds", f, err)
	}
	var out bytes.Buffer
	s, err := NewSession(Options{Backend: "null", SfxVolume: 0.5, Out: &out, Files: f})
	if err != nil {
		t.Fatal(err)
	}
	defer teardown(t, s)
	runOrFatal(t, s, &out, "new pattern mine\nsave pattern\nsave sound\n")
	if data, _ := os.ReadFile(music); !strings.Contains(string(data), `"installed"`) || !strings.Contains(string(data), `"mine"`) {
		t.Errorf("music.toml did not take its document back:\n%s", data)
	}
	if _, err := os.Stat(f.soundsTarget); err != nil {
		t.Errorf("the untitled sound document did not land in vif's audio folder: %v", err)
	}
}

// TestTheBankIsEachDocumentsFirstFolder: a session with no bank says so and
// starts on the instruments; a bank's document is the first of the root's bank
// folder and the search path's, whole, an entry of an instrument's name left
// out; one that does not load is said, and no save lands in a bank
func TestTheBankIsEachDocumentsFirstFolder(t *testing.T) {
	base, root := t.TempDir(), t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", base)
	mine, installed := filepath.Join(root, bankDir), filepath.Join(base, vifAudio, bankDir)
	open := func() (*Session, *bytes.Buffer) {
		t.Helper()
		files, err := ResolveFiles(root, "", "")
		if err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		s, err := NewSession(Options{Backend: "null", SfxVolume: 0.5, Out: &out, Files: files})
		if err != nil || s.startErr != nil {
			t.Fatalf("no session: %v, %v\n%s", err, s.startErr, out.String())
		}
		return s, &out
	}
	played, err := bank.Sounds()
	if err != nil {
		t.Fatal(err)
	}
	held := func() (sounds, voices, patterns int) {
		return len(audio.RegisteredSounds()), len(audio.RegisteredVoices()), len(audio.RegisteredPatterns())
	}
	tone := func(name, duration string) string {
		return fmt.Sprintf("[[sound]]\nname = %q\nduration = %s\nlayer = [{ source = { kind = \"osc\", wave = \"sine\", freq = 440.0 } }]\n", name, duration)
	}

	s, out := open()
	if want := "no bank found in " + mine + " or " + installed + ": the session has the instruments alone\n"; out.String() != want {
		t.Errorf("a session with no bank said %q, want %q", out.String(), want)
	}
	if sounds, voices, patterns := held(); sounds != len(played.Sound) || voices != len(played.Voice) || patterns != 1 {
		t.Errorf("with no bank: %d sound(s), %d voice(s), %d pattern(s); want the instruments and melody_gen alone", sounds, voices, patterns)
	}
	teardown(t, s)

	music, err := os.ReadFile(testBank.bankMusic)
	if err != nil {
		t.Fatal(err)
	}
	writeFile(t, filepath.Join(installed, musicFile), string(music))
	writeFile(t, filepath.Join(installed, bankSfx), tone("chime", "0.05")+tone("kick", "0.05")+tone("broken", "-1.0"))
	s, out = open()
	if !strings.HasPrefix(out.String(), "bank "+installed+": "+bankSfx+", "+musicFile+"\nbank "+filepath.Join(installed, bankSfx)+": ") {
		t.Errorf("a session on the installed bank said:\n%s", out.String())
	}
	if sounds, _, patterns := held(); sounds != len(played.Sound)+1 || patterns != 6 || audio.SoundDefByName("chime") == nil || audio.SoundDefByName("broken") != nil {
		t.Errorf("on the installed bank: %d sound(s), %d pattern(s); want its chime beside the instruments, its broken entry out, and its six patterns", sounds, patterns)
	}
	if d := audio.SoundDefByName("kick"); d == nil || d.Duration == 0.05 {
		t.Errorf("kick is %+v under a bank entry of its name, want the instrument's", d)
	}
	teardown(t, s)

	writeFile(t, filepath.Join(mine, bankSfx), tone("mine", "0.05"))
	s, out = open()
	defer teardown(t, s)
	if !strings.HasPrefix(out.String(), "bank "+mine+": "+bankSfx+"; "+installed+": "+musicFile+"\n") {
		t.Errorf("a session with the root's sound effects said:\n%s", out.String())
	}
	if audio.SoundDefByName("mine") == nil || audio.SoundDefByName("chime") != nil {
		t.Errorf("with the root's %s: want that document whole, the installed one unread", bankSfx)
	}
	runOrFatal(t, s, out, "builtin pattern\nbuiltin sound\nsave pattern\nsave sound\n")
	for _, saved := range []string{musicFile, soundsFile} {
		if _, err := os.Stat(filepath.Join(base, vifAudio, saved)); err != nil {
			t.Errorf("the seeded %s did not land in the search path's folder: %v", saved, err)
		}
	}
	if got, _ := os.ReadFile(filepath.Join(base, vifAudio, musicFile)); !bytes.Equal(got, music) {
		t.Errorf("the seeded patterns saved as %d bytes, not the bank's %d as written", len(got), len(music))
	}
	for dir, names := range map[string]int{installed: 2, mine: 1} {
		if entries, err := os.ReadDir(dir); err != nil || len(entries) != names {
			t.Errorf("%s holds %d file(s) after the saves, %v; want its %d", dir, len(entries), err, names)
		}
	}
	if got, _ := os.ReadFile(filepath.Join(installed, musicFile)); !bytes.Equal(got, music) {
		t.Errorf("a save wrote over the bank's music")
	}
}

// frameTerm takes the frames a test lays out and shows them nowhere
type frameTerm struct{ terminal.Terminal }

func (frameTerm) Flush([]terminal.Cell, int, int) {}

// TestTabIsTheOtherPlace: Tab goes from Synth to Rip and back, Synth as it was
// left, the pattern in hand still under its keyboard; i brings the keyboard up
// in the grid's place, and Esc backs out a level, the keyboard to the grid and
// the grid to the list.
func TestTabIsTheOtherPlace(t *testing.T) {
	a := newApp(t, 100, 40)
	press(a, terminal.KeyTab, 0)
	if a.view != viewRip || a.ripOpen || !strings.Contains(screenOf(a), "tab synth") {
		t.Fatalf("tab from the list: view %d, a rip open %v; want Rip on its list:\n%s", a.view, a.ripOpen, screenOf(a))
	}
	press(a, terminal.KeyTab, 0)
	if a.view != viewList || a.focus != focusMain || !strings.Contains(screenOf(a), "tab rip") {
		t.Fatalf("tab from Rip: view %d, focus %d; want the list:\n%s", a.view, a.focus, screenOf(a))
	}
	press(a, terminal.KeyRune, 'n')
	press(a, terminal.KeyEnter, 0)
	typeIn(a, "iz")
	if a.view != viewEdit || a.focus != focusKeys || len(a.keys.lit) != 1 {
		t.Fatalf("n and i: view %d, focus %d, %d key(s) lit; want the new pattern under its keyboard, playing", a.view, a.focus, len(a.keys.lit))
	}
	press(a, terminal.KeyTab, 0)
	press(a, terminal.KeyRune, 'x')
	if a.view != viewRip || len(a.keys.lit) != 1 {
		t.Fatalf("in Rip: view %d, %d key(s) lit; want Rip, and a piano key playing nothing there", a.view, len(a.keys.lit))
	}
	press(a, terminal.KeyTab, 0)
	if a.view != viewEdit || a.focus != focusKeys {
		t.Fatalf("back in Synth: view %d, focus %d; want the pattern under its keyboard still", a.view, a.focus)
	}
	press(a, terminal.KeyEscape, 0)
	if a.view != viewEdit || a.focus != focusGrid {
		t.Fatalf("esc on the keyboard: view %d, focus %d; want the grid", a.view, a.focus)
	}
	press(a, terminal.KeyRune, 'i')
	if a.focus != focusKeys {
		t.Fatalf("i in the grid: focus %d; want the keyboard", a.focus)
	}
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyEscape, 0)
	if a.view != viewList || a.focus != focusMain || a.ed != nil {
		t.Fatalf("esc twice: view %d, focus %d; want the list, no pattern in hand", a.view, a.focus)
	}
}

// TestTheMixShowsTheSelectionsSlot: the mix takes no keys, and where its rows do
// not all fit it starts at the slot's title that leaves whole the slot the
// list's selection plays in.
func TestTheMixShowsTheSelectionsSlot(t *testing.T) {
	a := newApp(t, 100, 24)
	if err := RunScript(a.s, strings.NewReader("new pattern one\nnew pattern big\n"+strings.Repeat("mix one big\n", 11)+"apply big\nslot 0 big\nslot 3 one")); err != nil {
		t.Fatal(err)
	}
	big, one := audio.PatternIDByName("big"), audio.PatternIDByName("one")
	waitFor(t, func() bool { return a.s.eng.SlotPattern(0) == big && a.s.eng.SlotPattern(3) == one }, "big and one must reach their slots")
	a.cursorTo("big")
	press(a, terminal.KeyNone, 0)
	kicks := regexp.MustCompile(`\b\d{1,2} kick `)
	if scr := screenOf(a); !strings.Contains(scr, "slot 0 rhythm big") || len(kicks.FindAllString(scr, -1)) != 12 {
		t.Fatalf("on big: want the mix from slot 0, its twelve tracks whole:\n%s", scr)
	}
	a.cursorTo("one")
	a.dirty = true
	press(a, terminal.KeyNone, 0)
	if scr := screenOf(a); strings.Contains(scr, "slot 0 rhythm big") || !strings.Contains(scr, "slot 3 bass   one") || len(kicks.FindAllString(scr, -1)) != 1 {
		t.Fatalf("on one: want the mix from a later slot, slot 3 and its track whole:\n%s", scr)
	}
}

// TestPlaySoundsAVoiceAndAPatternAlone: play of a voice's name plays middle C on
// it; of a pattern's it plays the pattern by itself, a dirty one applied first,
// while the transport waits and the slots keep what they hold, and the transport
// starts again as it ends; a name of nothing is refused.
func TestPlaySoundsAVoiceAndAPatternAlone(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	s.ticked = true
	runOrFatal(t, s, &out, "bpm 999\nnew pattern bg\nnew pattern solo\nslot 0 bg\nmusic start")
	bg := audio.PatternIDByName("bg")
	waitFor(t, func() bool { return s.eng.SlotPattern(0) == bg && s.eng.IsMusicPlaying() }, "bg must play in slot 0")
	out.Reset()
	runOrFatal(t, s, &out, "play bass")
	if !strings.Contains(out.String(), `playing middle C on "bass"`) || s.alone != nil {
		t.Fatalf("play of a voice:\n%s", out.String())
	}
	out.Reset()
	runOrFatal(t, s, &out, "play solo")
	if got := out.String(); s.alone == nil || s.alone.name != "solo" || !strings.Contains(got, `auto-applied dirty pattern "solo"`) ||
		!strings.Contains(got, `playing "solo" alone (`) || !strings.Contains(got, "the transport waits for it; hear stop ends it") {
		t.Fatalf("play of a pattern:\n%s", got)
	}
	waitFor(t, func() bool { return !s.eng.IsMusicPlaying() }, "the transport must wait for the pattern")
	if s.eng.SlotPattern(0) != bg {
		t.Fatal("slot 0 must keep bg while solo plays alone")
	}
	waitFor(t, func() bool { s.conduct(); return s.alone == nil && s.eng.IsMusicPlaying() }, "the transport must start again as the pattern ends")
	if err := Execute(s, "play nothing_here"); err == nil || !strings.Contains(err.Error(), "no such sound, voice or pattern") {
		t.Errorf("play of no name: %v", err)
	}
}

// TestAMusicVerbTakesTheTransportBackFromAPatternAlone: music stop while a
// pattern plays alone ends it, and the transport it held stays stopped.
func TestAMusicVerbTakesTheTransportBackFromAPatternAlone(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	s.ticked = true
	runOrFatal(t, s, &out, "bpm 60\nnew pattern bg\nnew pattern solo\nslot 0 bg\nmusic start")
	waitFor(t, func() bool { return s.eng.IsMusicPlaying() }, "the transport must play")
	runOrFatal(t, s, &out, "play solo")
	if s.alone == nil || !s.alone.resume {
		t.Fatalf("solo must play alone, holding the transport:\n%s", out.String())
	}
	runOrFatal(t, s, &out, "music stop")
	if s.alone != nil {
		t.Fatal("music stop left solo sounding alone")
	}
	waitFor(t, func() bool { s.conduct(); return !s.eng.IsMusicPlaying() }, "the transport must stay stopped (stop applies on the mixer tick)")
}

// TestSpaceHearsAPatternAloneAndChangesNothing: Space on a pattern plays it by
// itself while the mix waits, the slots and the document as they were, and the
// mix says so; Space on it again ends that and the mix plays on.
func TestSpaceHearsAPatternAloneAndChangesNothing(t *testing.T) {
	a := newApp(t, 100, 24)
	if err := RunScript(a.s, strings.NewReader("bpm 60\nnew pattern bg\nnew pattern solo\napply solo\nslot 0 bg\nmusic start")); err != nil {
		t.Fatal(err)
	}
	e, bg := a.s.eng, audio.PatternIDByName("bg")
	waitFor(t, func() bool { return e.SlotPattern(0) == bg && e.IsMusicPlaying() }, "bg must play in slot 0")
	a.cursorTo("solo")
	press(a, terminal.KeyRune, ' ')
	waitFor(t, func() bool { return !e.IsMusicPlaying() }, "the mix must wait for solo")
	press(a, terminal.KeyNone, 0)
	if scr := screenOf(a); a.s.alone == nil || a.s.alone.name != "solo" || e.SlotPattern(0) != bg || a.s.pats.isDirty("solo") ||
		!strings.Contains(scr, "the mix · waits while solo plays alone") {
		t.Fatalf("space on solo: slot 0 holds bg %v\n%s", e.SlotPattern(0) == bg, scr)
	}
	press(a, terminal.KeyRune, ' ')
	if a.s.alone != nil {
		t.Fatal("space again must end solo")
	}
	waitFor(t, func() bool { return e.IsMusicPlaying() && e.SlotPattern(0) == bg }, "space again must let the mix play on")
}

// TestASongIsAGroupInTheList: the patterns no song plays come first, then a song
// as a row of its own; Enter on it shows its patterns under it and folds them
// away, and Space plays the song through the slots.
func TestASongIsAGroupInTheList(t *testing.T) {
	a := newApp(t, 100, 24)
	if err := RunScript(a.s, strings.NewReader("new pattern tune_a\nnew pattern free\nnew pattern tune_b\napply tune_a\napply tune_b")); err != nil {
		t.Fatal(err)
	}
	a.s.songs.put(&audio.SongDef{Name: "tune", BPM: 120, Root: audio.DefaultRootNote, Scale: "phrygian", Bars: [][]string{{"tune_a", "", "", ""}, {"tune_b", "", "", ""}}}, true)
	names := func() (out []string) {
		for _, r := range a.listRows() {
			out = append(out, r.name)
		}
		return out
	}
	if got := names(); !slices.Equal(got, []string{"free", "tune"}) {
		t.Fatalf("the list holds %v, want free and then the song", got)
	}
	press(a, terminal.KeyRune, 'G')
	press(a, terminal.KeyEnter, 0)
	if got, scr := names(), screenOf(a); !slices.Equal(got, []string{"free", "tune", "tune_a", "tune_b"}) || !strings.Contains(scr, "▼ tune") || !strings.Contains(scr, "song · 2 bars") {
		t.Fatalf("enter on the song: %v\n%s", got, scr)
	}
	press(a, terminal.KeyRune, ' ')
	settle(t, a)
	if a.s.song == nil || a.s.song.name != "tune" {
		t.Fatalf("space on the song played no song:\n%s", logOf(a))
	}
	press(a, terminal.KeyRune, ' ')
	press(a, terminal.KeyEnter, 0)
	if got := names(); a.s.song != nil || !slices.Equal(got, []string{"free", "tune"}) || !strings.Contains(screenOf(a), "▶ tune") {
		t.Fatalf("space and enter again: a song plays %v, the list holds %v", a.s.song != nil, got)
	}
}

// TestTheCommandLineStaysOpen: : opens the command line under the log, Enter runs
// a line and leaves the line open for the next, and Esc closes it.
func TestTheCommandLineStaysOpen(t *testing.T) {
	a := newApp(t, 100, 24)
	press(a, terminal.KeyRune, ':')
	typeIn(a, "new pattern typed")
	press(a, terminal.KeyEnter, 0)
	if scr := screenOf(a); a.mode != modeCommand || !a.s.pats.has("typed") || !strings.Contains(scr, "> new pattern typed") || !strings.Contains(scr, "esc close") {
		t.Fatalf("enter on a line: mode %d\n%s", a.mode, scr)
	}
	typeIn(a, "bpm 90")
	press(a, terminal.KeyEnter, 0)
	if a.mode != modeCommand || a.s.bpm != 90 {
		t.Fatalf("a second line: mode %d, bpm %v", a.mode, a.s.bpm)
	}
	press(a, terminal.KeyEscape, 0)
	if scr := screenOf(a); a.mode != modeNormal || !strings.Contains(scr, "the mix · ") || a.selName() != "typed" {
		t.Fatalf("esc: mode %d on %q\n%s", a.mode, a.selName(), scr)
	}
}

// TestFieldsStandBesideTheList: f on a pattern puts the keys in its fields, which
// take the mix's place beside the list until Esc; a sound's stand beside its list
// all along, and Enter puts the keys in them.
func TestFieldsStandBesideTheList(t *testing.T) {
	a := newApp(t, 100, 24)
	if err := RunScript(a.s, strings.NewReader("builtin sound\nnew pattern fp")); err != nil {
		t.Fatal(err)
	}
	a.cursorTo("fp")
	press(a, terminal.KeyRune, 'f')
	if scr := screenOf(a); a.focus != focusFields || !strings.Contains(scr, "fields · pattern fp") || strings.Contains(scr, "the mix · ") ||
		!strings.Contains(scr, "›* fp") || !strings.Contains(scr, "esc list") || strings.ContainsAny(scr, "╔║╚") {
		t.Fatalf("f on a pattern: focus %d\n%s", a.focus, scr)
	}
	press(a, terminal.KeyEscape, 0)
	if scr := screenOf(a); a.focus != focusMain || !strings.Contains(scr, "the mix · ") || strings.Contains(scr, "fields · ") {
		t.Fatalf("esc: focus %d\n%s", a.focus, scr)
	}
	press(a, terminal.KeyRune, 'l')
	if scr := screenOf(a); a.focus != focusMain || a.kind != kindSound || !strings.Contains(scr, "fields · sound "+a.selName()) {
		t.Fatalf("l: focus %d, kind %d\n%s", a.focus, a.kind, scr)
	}
	press(a, terminal.KeyEnter, 0)
	if a.focus != focusFields {
		t.Fatalf("enter on a sound: focus %d", a.focus)
	}
	press(a, terminal.KeyEscape, 0)
	if a.focus != focusMain {
		t.Fatalf("esc: focus %d", a.focus)
	}
}

// TestOnANarrowScreenFieldsHaveTheWidth: under 80 columns the fields take the
// list's place while the keys are in them, and Esc brings the list back.
func TestOnANarrowScreenFieldsHaveTheWidth(t *testing.T) {
	a := newApp(t, minW, minH)
	if err := RunScript(a.s, strings.NewReader("new pattern np")); err != nil {
		t.Fatal(err)
	}
	a.cursorTo("np")
	press(a, terminal.KeyRune, 'f')
	if scr := screenOf(a); !strings.Contains(scr, "fields · pattern np") || strings.Contains(scr, "›* np") {
		t.Fatalf("f at %d columns:\n%s", minW, scr)
	}
	press(a, terminal.KeyEscape, 0)
	if scr := screenOf(a); !strings.Contains(scr, "›* np") || strings.Contains(scr, "fields · ") {
		t.Fatalf("esc:\n%s", scr)
	}
}

// TestUnderEightyColumnsTheListHasTheWidth: on a narrow screen nothing stands
// beside Synth's list, which keeps its last column. The mix is under a list
// short enough to leave it rows and gone under a longer one, and a sound's
// fields wait for Enter.
func TestUnderEightyColumnsTheListHasTheWidth(t *testing.T) {
	a := newApp(t, minW, minH)
	if err := RunScript(a.s, strings.NewReader("builtin sound\nnew pattern np")); err != nil {
		t.Fatal(err)
	}
	screen := func() string {
		a.dirty = true
		press(a, terminal.KeyNone, 0)
		return screenOf(a)
	}
	if scr := screen(); !strings.Contains(scr, "role steps trk\n") || !strings.Contains(scr, "\n the mix · stopped") {
		t.Fatalf("a short list at %d columns:\n%s", minW, scr)
	}
	var more strings.Builder
	for i := range 6 {
		fmt.Fprintf(&more, "new pattern np%d\n", i)
	}
	if err := RunScript(a.s, strings.NewReader(more.String())); err != nil {
		t.Fatal(err)
	}
	if scr := screen(); !strings.Contains(scr, "role steps trk\n") || !strings.Contains(scr, "np5") || strings.Contains(scr, "the mix · ") {
		t.Fatalf("a list with no rows to spare:\n%s", scr)
	}
	press(a, terminal.KeyRune, 'l')
	if scr := screen(); !strings.Contains(scr, "role layer  secs\n") || strings.Contains(scr, "fields · ") {
		t.Fatalf("the sounds:\n%s", scr)
	}
	press(a, terminal.KeyEnter, 0)
	if scr := screen(); !strings.Contains(scr, "fields · sound "+a.selName()) || strings.Contains(scr, "role layer") {
		t.Fatalf("enter on a sound:\n%s", scr)
	}
}

// TestALineOfPartsDropsWholeParts: a line of parts too long for its row loses
// parts from its end and no part is cut short, on the row that says what Enter
// does as anywhere; text that is one part is cut as it was.
func TestALineOfPartsDropsWholeParts(t *testing.T) {
	for _, c := range []struct {
		s    string
		w    int
		want string
	}{
		{"a · bb · ccc", 12, "a · bb · ccc"},
		{"a · bb · ccc", 11, "a · bb"},
		{"a · bb · ccc", 5, "a"},
		{" · a · bb", 3, ""},
	} {
		if got := fitParts(c.s, c.w); got != c.want {
			t.Fatalf("fitParts(%q, %d) = %q, want %q", c.s, c.w, got, c.want)
		}
	}
	if got := fitParts("abcdef", 4); got == "abcdef" || len([]rune(got)) > 4 {
		t.Fatalf("a lone part of six cells in four: %q", got)
	}
	a := newApp(t, minW, minH)
	const name = "a_rather_long_pattern_name"
	if err := RunScript(a.s, strings.NewReader("new pattern "+name)); err != nil {
		t.Fatal(err)
	}
	a.cursorTo(name)
	a.dirty = true
	press(a, terminal.KeyNone, 0)
	if got := strings.TrimSpace(strings.Split(screenOf(a), "\n")[minH-3]); got != "enter puts "+name+" in the mix, slot 0" {
		t.Fatalf("the line over the keys reads %q", got)
	}
}

// TestTheHeaderKeepsTheKeyBeforeTheBackend: a header too narrow for both drops
// the backend's name and keeps the key the session is in; a wider one has both.
func TestTheHeaderKeepsTheKeyBeforeTheBackend(t *testing.T) {
	a := newApp(t, minW, minH)
	for _, w := range []int{minW, wideW} {
		a.w = w
		a.render()
		be := a.sig.backend
		if a.sig.silent || be == "" {
			be = "silent"
		}
		head := strings.SplitN(screenOf(a), "\n", 2)[0]
		if !strings.Contains(head, a.s.keyName()) || strings.HasSuffix(strings.TrimSpace(head), be) != (w == wideW) {
			t.Fatalf("at %d columns the header reads %q", w, head)
		}
	}
}

// TestTheBarsFirstKeysAreWhatAPlaceIsFor: on the smallest screen the two rows of
// keys still name what the place is for: in the list the other lists, hearing,
// writing and a new entry, in a pattern hearing, the keyboard and undo.
func TestTheBarsFirstKeysAreWhatAPlaceIsFor(t *testing.T) {
	a := newApp(t, minW, minH)
	if err := RunScript(a.s, strings.NewReader("new pattern bp")); err != nil {
		t.Fatal(err)
	}
	a.cursorTo("bp")
	bar := func() string {
		a.dirty = true
		press(a, terminal.KeyNone, 0)
		return strings.Join(strings.Split(screenOf(a), "\n")[minH-2:minH], "\n")
	}
	for _, k := range []string{"←→ lists", "space hear", "enter mix", "e write", "n new", "? keys", "^Q quit"} {
		if got := bar(); !strings.Contains(got, k) {
			t.Fatalf("the list's keys lack %q:\n%s", k, got)
		}
	}
	press(a, terminal.KeyRune, 'e')
	for _, k := range []string{"enter remove", "space hear", "i keyboard", "^Z undo", "esc list", "? keys", "^Q quit"} {
		if got := bar(); !strings.Contains(got, k) {
			t.Fatalf("a pattern's keys lack %q:\n%s", k, got)
		}
	}
}

// TestTheFilesAreSynthsLastList: h from the patterns and l from the voices show
// the files where the lists stand, with no box; the keys that work everywhere
// work in them, S saves the sounds into the directory, they are still the list
// after Rip and back, and ^O from a pattern in hand closes it for them.
func TestTheFilesAreSynthsLastList(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "a.toml"), []byte("[[pattern]]\nname = \"x\"\nsteps = 16\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	a := newApp(t, 80, 24)
	if err := RunScript(a.s, strings.NewReader("builtin sound\nnew pattern lp")); err != nil {
		t.Fatal(err)
	}
	a.files.dir = dir
	press(a, terminal.KeyRune, 'h')
	if scr := screenOf(a); !a.files.open || !strings.Contains(scr, "› ../") || !strings.Contains(scr, "a.toml") || !strings.Contains(scr, filepath.Base(dir)) ||
		strings.Contains(scr, "the mix · ") || strings.ContainsAny(scr, "╔║╚") {
		t.Fatalf("h from the patterns: files %v\n%s", a.files.open, scr)
	}
	press(a, terminal.KeyRune, 'l')
	if a.files.open || a.kind != kindPattern {
		t.Fatalf("l from the files: files %v, kind %d", a.files.open, a.kind)
	}
	typeIn(a, "hh")
	if a.files.open || a.kind != kindVoice {
		t.Fatalf("h from the files: files %v, kind %d", a.files.open, a.kind)
	}
	press(a, terminal.KeyRune, 'l')
	press(a, terminal.KeyRune, '?')
	if scr := screenOf(a); !a.files.open || !strings.Contains(scr, "up a directory") {
		t.Fatalf("? in the files: files %v\n%s", a.files.open, scr)
	}
	press(a, terminal.KeyEscape, 0)
	press(a, terminal.KeyRune, 'S')
	if a.mode != modePrompt {
		t.Fatal("S asked no name")
	}
	a.editField.SetValue("snd.toml")
	press(a, terminal.KeyEnter, 0)
	if kind, err := sniffDocument(filepath.Join(dir, "snd.toml")); kind != "sound" || err != nil {
		t.Fatalf("S saved a document that sniffs as %q, %v:\n%s", kind, err, logOf(a))
	}
	press(a, terminal.KeyTab, 0)
	press(a, terminal.KeyTab, 0)
	if a.view != viewList || !a.files.open {
		t.Fatalf("Rip and back: view %d, files %v", a.view, a.files.open)
	}
	press(a, terminal.KeyRune, 'l')
	a.cursorTo("lp")
	press(a, terminal.KeyRune, 'e')
	if a.view != viewEdit {
		t.Fatalf("e: view %d", a.view)
	}
	press(a, terminal.KeyCtrlO, 0)
	if a.view != viewList || a.ed != nil || !a.files.open {
		t.Fatalf("^O from a pattern: view %d, in hand %v, files %v", a.view, a.ed != nil, a.files.open)
	}
}

// TestTheRowsUnderAPlaceSayWhatItsKeysDo: on the smallest screen the row over
// the keys says what Enter does where the cursor is, a pattern by its slot, and
// the keys, shown in the place's stead with no box, leave that row and the bar
// under it in sight, the row saying how many of them are under the last shown.
func TestTheRowsUnderAPlaceSayWhatItsKeysDo(t *testing.T) {
	a := newApp(t, minW, minH)
	if err := RunScript(a.s, strings.NewReader("new pattern ep")); err != nil {
		t.Fatal(err)
	}
	a.cursorTo("ep")
	row := func(y int) string {
		press(a, terminal.KeyNone, 0)
		return strings.TrimSpace(strings.Split(screenOf(a), "\n")[y])
	}
	a.dirty = true
	if got := row(minH - 3); got != "enter puts ep in the mix, slot 0 · space hears it alone" {
		t.Fatalf("out of the mix the line reads %q", got)
	}
	press(a, terminal.KeyEnter, 0)
	waitFor(t, func() bool { return a.s.eng.SlotPattern(0) == audio.PatternIDByName("ep") }, "ep must reach slot 0")
	a.dirty = true
	if got := row(minH - 3); got != "enter takes ep out of the mix · space hears it alone" {
		t.Fatalf("in the mix the line reads %q", got)
	}
	press(a, terminal.KeyRune, '?')
	if got, keys, quit := row(minH-3), row(minH-2), row(minH-1); !strings.HasPrefix(got, "the keys here, then the ones everywhere · ") ||
		!strings.HasSuffix(got, " rows more") || keys != "↑↓ scroll  PgUp PgDn a page  any other key closes" || quit != "^Q quit" || row(1) != "list" ||
		strings.ContainsAny(screenOf(a), "╔║╚═") {
		t.Fatalf("under the keys:\n%s", screenOf(a))
	}
}

// TestNewPatternPlaysAlongAndGoes: n makes an empty pattern, new to the editor's
// grid and playing in a silent slot beside what plays; a take at the keyboard goes
// into it as a track on enter and is applied, and Delete twice at the keyboard
// deletes it and takes it out of its slot.
func TestNewPatternPlaysAlongAndGoes(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, "bpm 999\nnew pattern bg\nslot 0 bg\nmusic start")
	bg := audio.PatternIDByName("bg")
	waitFor(t, func() bool { return s.eng.SlotPattern(0) == bg }, "bg must play in slot 0")
	a := newTUIApp(s, NewLogBuffer(100))
	a.promptNew()
	a.promptKey(terminal.Event{Type: terminal.EventKey, Key: terminal.KeyEnter})
	d, ok := s.pats.get("new_1")
	if !ok || len(d.Track) != 0 || a.view != viewEdit || a.focus != focusGrid || a.fresh != "new_1" {
		t.Fatalf("n: want new_1 empty and new in the editor's grid:\n%s", strings.Join(a.log.lines, "\n"))
	}
	id := audio.PatternIDByName("new_1")
	waitFor(t, func() bool { return s.eng.SlotPattern(1) == id && s.eng.SlotPattern(0) == bg }, "new_1 must play in slot 1, beside bg")

	for _, k := range []terminal.Event{{Type: terminal.EventKey, Key: terminal.KeyRune, Rune: 'i'}, {Type: terminal.EventKey, Key: terminal.KeyEnter}} {
		a.editorKey(k)
	}
	if a.focus != focusKeys || !a.keys.rec {
		t.Fatalf("i and enter: want a take recording at the keyboard:\n%s", strings.Join(a.log.lines, "\n"))
	}
	for _, n := range []takeNote{{pos: 0, midi: 52}, {pos: 4, midi: 55}, {pos: 8, midi: 59}} {
		n.vel, n.dur, n.instr = 0.8, 2, audio.InstrPiano
		a.keys.take = append(a.keys.take, n)
	}
	a.editorKey(terminal.Event{Type: terminal.EventKey, Key: terminal.KeyEnter})
	if d, _ := s.pats.get("new_1"); len(d.Track) != 1 || len(d.Track[0].Event) != 3 || s.pats.isDirty("new_1") || len(a.keys.take) != 0 {
		t.Fatalf("enter at the keyboard: want the take in new_1 as one applied track, the keys clean:\n%s", strings.Join(a.log.lines, "\n"))
	}

	a.editorKey(terminal.Event{Type: terminal.EventKey, Key: terminal.KeyDelete})
	if !s.pats.has("new_1") || a.focus != focusKeys {
		t.Fatal("Delete at the keyboard is the take's, never the pattern's")
	}
	// In the grid, on the track's name, del del deletes the track, and then the
	// pattern, with no track left
	for _, k := range []terminal.Event{{Type: terminal.EventKey, Key: terminal.KeyEscape}, {Type: terminal.EventKey, Key: terminal.KeyLeft},
		{Type: terminal.EventKey, Key: terminal.KeyDelete}, {Type: terminal.EventKey, Key: terminal.KeyDelete}} {
		a.editorKey(k)
	}
	a.editorKey(terminal.Event{Type: terminal.EventKey, Key: terminal.KeyDelete})
	if !s.pats.has("new_1") || a.view != viewEdit || !strings.Contains(a.log.lines[len(a.log.lines)-1], "out of its slot too") {
		t.Fatal("the first Delete on a pattern with no track must ask and leave new_1 open")
	}
	a.editorKey(terminal.Event{Type: terminal.EventKey, Key: terminal.KeyDelete})
	if s.pats.has("new_1") || a.view != viewList {
		t.Fatal("Delete twice must delete new_1 and close the editor")
	}
	waitFor(t, func() bool { return s.eng.SlotPattern(1) == audio.PatternSilence }, "slot 1 must fall silent")
}

// TestEnterPlacesANoteAndRemovesIt: in a pattern Enter adds the first track to
// one with none, places a hit or a note at the cursor and removes the one there,
// and the line above the keys says which; a note goes on from the last one
// before it, at its pitch, length and velocity.
func TestEnterPlacesANoteAndRemovesIt(t *testing.T) {
	a := newApp(t, 100, 24)
	press(a, terminal.KeyRune, 'n')
	press(a, terminal.KeyEnter, 0)
	if scr := screenOf(a); !strings.Contains(scr, "enter adds the first track") {
		t.Fatalf("a pattern with no track:\n%s", scr)
	}
	press(a, terminal.KeyEnter, 0)
	if scr := screenOf(a); patternSteps(a.s, "new_1") != "16: kick " || !strings.Contains(scr, "enter places a hit") {
		t.Fatalf("enter with no track: want a kick track, got %q\n%s", patternSteps(a.s, "new_1"), scr)
	}
	press(a, terminal.KeyEnter, 0)
	if scr := screenOf(a); patternSteps(a.s, "new_1") != "16: kick 0" || !strings.Contains(scr, "enter removes the hit") {
		t.Fatalf("enter on an empty step: want a hit, got %q\n%s", patternSteps(a.s, "new_1"), scr)
	}
	press(a, terminal.KeyEnter, 0)
	if got := patternSteps(a.s, "new_1"); got != "16: kick " {
		t.Fatalf("enter on the hit: want it gone, got %q", got)
	}

	press(a, terminal.KeyRune, 'T') // the track to the tonal voices
	press(a, terminal.KeyEnter, 0)
	typeIn(a, ".]-llll")
	d, _ := a.s.pats.get("new_1")
	first := d.Track[0].Event[0]
	want := fmt.Sprintf("enter places %s, 3 steps", noteName(a.s.pitch(first.Deg, first.Oct)))
	if scr := screenOf(a); first.Dur != 3 || !strings.Contains(scr, want) {
		t.Fatalf("after a note a degree up, a step longer: it holds %d steps, and the line must say %q:\n%s", first.Dur, want, scr)
	}
	press(a, terminal.KeyEnter, 0)
	d, _ = a.s.pats.get("new_1")
	if evs := d.Track[0].Event; len(evs) != 2 || evs[1].Pos != 4 || evs[1].Deg != first.Deg || evs[1].Oct != first.Oct || evs[1].Dur != 3 || evs[1].Vel != first.Vel || first.Vel >= gridDefaultVel {
		t.Fatalf("the next note must go on from the last, its pitch, length and velocity: %+v", evs)
	}
}

// TestTheGridNamesItsNotes: the grid names a note by its pitch, cut to the room
// its step and the ones it holds leave, its octave first and then a sharp to its
// letter small; a track that follows the chord shows degrees, the chord setting
// its pitch.
func TestTheGridNamesItsNotes(t *testing.T) {
	for _, c := range []struct {
		midi, room int
		want       string
	}{{61, 3, "C#4"}, {61, 2, "C#"}, {61, 1, "c"}, {62, 2, "D4"}, {62, 1, "D"}} {
		if got := noteLabel(c.midi, c.room); got != c.want {
			t.Errorf("note %d in %d cell(s) is %q, want %q", c.midi, c.room, got, c.want)
		}
	}
	a := newApp(t, 60, 16)
	if err := RunScript(a.s, strings.NewReader("new pattern w\nset w.steps 32\ntake w lead 0:64 2:67\ntake w piano 4:61:8")); err != nil {
		t.Fatal(err)
	}
	a.cursorTo("w")
	press(a, terminal.KeyRune, 'e')
	if scr := screenOf(a); !strings.Contains(scr, "E·G·") || !strings.Contains(scr, "C#4─") {
		t.Fatalf("two bars at a cell a step: want lead's E and G, and piano's C#4 over the steps it holds:\n%s", scr)
	}
	if err := RunScript(a.s, strings.NewReader("set w.track.1.follow_chord true")); err != nil {
		t.Fatal(err)
	}
	press(a, terminal.KeyRune, 'j')
	if scr := screenOf(a); !strings.Contains(scr, "0·2·") || !strings.Contains(scr, "enter removes degree 0, octave 2") {
		t.Fatalf("a track that follows the chord shows degrees:\n%s", scr)
	}
}

// TestSpaceInAPatternHearsItAndEditsNothing: Space in a pattern places nothing.
// Out of the mix the pattern sounds alone; in the mix an edit is applied and
// heard with the mix, and with none to apply Space stops the mix and starts it.
func TestSpaceInAPatternHearsItAndEditsNothing(t *testing.T) {
	a := newApp(t, 100, 24)
	if err := RunScript(a.s, strings.NewReader("bpm 60\nnew pattern bg\nnew pattern w\napply w\nslot 0 bg\nmusic start")); err != nil {
		t.Fatal(err)
	}
	e, bg, w := a.s.eng, audio.PatternIDByName("bg"), audio.PatternIDByName("w")
	waitFor(t, func() bool { return e.SlotPattern(0) == bg && e.IsMusicPlaying() }, "bg must play in slot 0")
	a.cursorTo("w")
	typeIn(a, "el")
	press(a, terminal.KeyRune, ' ')
	if got := patternSteps(a.s, "w"); got != "16: kick 0" || a.s.alone == nil || a.s.alone.name != "w" {
		t.Fatalf("space out of the mix: want w alone and no hit placed, got %q:\n%s", got, logOf(a))
	}
	press(a, terminal.KeyRune, ' ')
	waitFor(t, func() bool { return e.IsMusicPlaying() }, "space again must let the mix play on")

	if err := RunScript(a.s, strings.NewReader("slot 1 w")); err != nil {
		t.Fatal(err)
	}
	waitFor(t, func() bool { return e.SlotPattern(1) == w }, "w must reach slot 1")
	press(a, terminal.KeyEnter, 0)
	if scr := screenOf(a); !a.s.pats.isDirty("w") || !strings.Contains(scr, "space plays the edit") {
		t.Fatalf("a hit placed in the mix waits to be applied, and the line must say space plays it:\n%s", scr)
	}
	press(a, terminal.KeyRune, ' ')
	if got := patternSteps(a.s, "w"); got != "16: kick 0,1" || a.s.pats.isDirty("w") || !e.IsMusicPlaying() || !strings.Contains(screenOf(a), "space stops the mix") {
		t.Fatalf("space on an edit in the mix: want it applied, the mix playing on and nothing placed, got %q:\n%s", got, screenOf(a))
	}
	press(a, terminal.KeyRune, ' ')
	waitFor(t, func() bool { return !e.IsMusicPlaying() }, "space with nothing to apply must stop the mix")
	press(a, terminal.KeyRune, ' ')
	waitFor(t, func() bool { return e.IsMusicPlaying() }, "space on the stopped mix must start it")
}

// TestTheLineOverAPatternSaysWhereItSounds: the line over a pattern in hand
// names it and its length, says the slot it plays in or that it is out of the
// mix, and marks an edit the registry lacks.
func TestTheLineOverAPatternSaysWhereItSounds(t *testing.T) {
	a := newApp(t, 100, 24)
	if err := RunScript(a.s, strings.NewReader("new pattern w\napply w")); err != nil {
		t.Fatal(err)
	}
	a.cursorTo("w")
	press(a, terminal.KeyRune, 'e')
	if scr := screenOf(a); !strings.Contains(scr, "w · 1 bar · not in the mix") || strings.Contains(scr, "not applied") {
		t.Fatalf("a pattern out of the mix, applied:\n%s", scr)
	}
	if err := RunScript(a.s, strings.NewReader("slot 2 w")); err != nil {
		t.Fatal(err)
	}
	waitFor(t, func() bool { return a.s.eng.SlotPattern(2) == audio.PatternIDByName("w") }, "w must reach slot 2")
	press(a, terminal.KeyRune, 'l')
	press(a, terminal.KeyEnter, 0)
	if scr := screenOf(a); !strings.Contains(scr, "w · 1 bar · in the mix, slot 2") || !strings.Contains(scr, "● not applied") {
		t.Fatalf("a pattern in slot 2 with a hit placed:\n%s", scr)
	}
}

// TestATrackMovesBetweenPatterns: cp and mix take tracks by their paths into a
// new pattern or onto another's tracks, and del of several deletes what each
// path named before any delete; in the editor y and Y yank tracks, p pastes them
// into the pattern open, the list's p makes a new pattern of them, and a
// paste refuses a yanked track that has moved since.
func TestATrackMovesBetweenPatterns(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, `
new pattern src
set src.steps 32
take src lead 0:60 4:64
take src pad 0:48:8
new pattern dst
cp src.track.1 src.track.2 lead_pad
mix src.track.1 src.track.2 dst
! cp src.track.9 nine
! mix src.track.1 nowhere
! mix src.track.1 src.track.1 dst
`)
	instrs := func(name string) string {
		d, _ := s.pats.get(name)
		in := []string{strconv.Itoa(d.Steps)}
		for _, t := range d.Track {
			in = append(in, t.Instr)
		}
		return strings.Join(in, " ")
	}
	if got := instrs("lead_pad"); got != "32 lead pad" {
		t.Fatalf("cp of two tracks: want a 32-step pattern of lead and pad, got %q", got)
	}
	if got := instrs("dst"); got != "32 kick lead pad" || instrs("src") != "32 kick lead pad" {
		t.Fatalf("mix of two tracks: want dst's kick, then src's lead and pad, src untouched; got %q", got)
	}
	a := newTUIApp(s, NewLogBuffer(50))
	key := func(r rune) { a.editorKey(terminal.Event{Type: terminal.EventKey, Key: terminal.KeyRune, Rune: r}) }
	a.openEditor("src", focusGrid)
	a.ed.trk = 1
	key('y')
	a.ed.trk = 2
	key('Y')
	a.openEditor("lead_pad", focusGrid)
	key('p')
	if got := instrs("lead_pad"); got != "32 lead pad lead pad" || a.ed.trk != 3 {
		t.Fatalf("y, Y then p: want src's lead and pad pasted after lead_pad's, got %q:\n%s", got, strings.Join(a.log.lines, "\n"))
	}
	a.closeEditor()
	a.w, a.h = 100, 24
	a.handle(terminal.Event{Type: terminal.EventKey, Key: terminal.KeyRune, Rune: 'p'})
	for _, r := range "two" {
		a.promptKey(terminal.Event{Type: terminal.EventKey, Key: terminal.KeyRune, Rune: r})
	}
	a.promptKey(terminal.Event{Type: terminal.EventKey, Key: terminal.KeyEnter})
	if got := instrs("two"); got != "32 lead pad" {
		t.Fatalf("the list's p: want a new pattern of the yanked lead and pad, got %q", got)
	}
	runOrFatal(t, s, &out, "! del src.track.2 src.track.9\ndel src.track.1 src.track.2\n")
	if got := instrs("src"); got != "32 kick" {
		t.Fatalf("del src.track.1 src.track.2: want src's kick alone, got %q", got)
	}
	a.openEditor("dst", focusGrid)
	key('p')
	if got := instrs("dst"); got != "32 kick lead pad" || !strings.Contains(strings.Join(a.log.lines, "\n"), "changed since it was yanked") {
		t.Fatalf("p after the yanked tracks were deleted: want a refusal and dst as it was, got %q", got)
	}
}

// trackNotes is a track's notes as step:midi under the session's key
func trackNotes(s *Session, name string, n int) string {
	d, _ := s.pats.get(name)
	var notes []string
	for _, e := range d.Track[n].Event {
		notes = append(notes, fmt.Sprintf("%d:%d", e.Pos, audio.StepPitch(s.root, s.scale, e.Deg, e.Oct, e.Acc)))
	}
	return strings.Join(notes, " ")
}

// TestSplitPartsATrackAtAPitch: split keeps a tonal track's notes from the pitch
// up and moves the rest to a new track of its voice right after it; a drum track,
// or a split leaving a side empty, is refused.
func TestSplitPartsATrackAtAPitch(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, `
key 60 major
new pattern p
take p lead 0:72 4:60 8:76 12:55
take p pad 0:48
split p.track.1 64
! split p.track.0 60
! split p.track.1 80
! split p.track.1 40
`)
	if got := patternSteps(s, "p"); got != "16: kick 0 lead 0,8 lead 4,12 pad 0" {
		t.Fatalf("split at E4: want lead's high notes kept and the low after it, before pad; got %q", got)
	}
	if got := trackNotes(s, "p", 2); got != "4:60 12:55" {
		t.Fatalf("the lower line: want 4:60 12:55, got %q", got)
	}
}

// TestShiftMovesEveryNoteOrNone: shift moves the tracks' notes by octave, by
// degree carried into the octave, by semitone spelled on the key, or by step rotated
// around the pattern; a drum track takes only step, and a note past a step's
// bounds refuses the whole shift.
func TestShiftMovesEveryNoteOrNone(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, `
key 60 major
new pattern p
take p lead 0:60 4:64 15:71
shift p.track.1 oct +1
shift p.track.1 deg +3
shift p.track.1 semi -1
shift p.track.0 p.track.1 step 2
! shift p.track.0 oct 1
`)
	// C5 E5 B5 up three degrees, F5 A5 E6, a semitone down E5 G#5 D#6, two steps on
	if got := trackNotes(s, "p", 1); got != "1:87 2:76 6:80" {
		t.Fatalf("lead after oct, deg, semi and step: want 1:87 2:76 6:80, got %q", got)
	}
	d, _ := s.pats.get("p")
	if d.Track[0].Event[0].Pos != 2 || d.Track[1].Event[2].Acc != 1 {
		t.Fatalf("want the kick moved to step 2 and G#5 spelled G with a sharp, got %+v", d.Track)
	}
	runOrFatal(t, s, &out, "new pattern q\ntake q lead 0:60\n! shift q.track.1 p.track.1 oct +7\n")
	if got := trackNotes(s, "q", 1) + " " + trackNotes(s, "p", 1); got != "0:60 1:87 2:76 6:80" {
		t.Fatalf("a shift one note cannot take: want both tracks as they were, got %q", got)
	}
}

// TestMixedTracksLoopAtOneLength: tracks of other lengths join a pattern at the
// least common multiple of the lengths, each track repeated to fill it; past 64
// steps the pattern keeps its length and a longer loop is cut, as the command
// says.
func TestMixedTracksLoopAtOneLength(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, `
new pattern a
new pattern b
set b.steps 24
new pattern c
set c.steps 20
mix b.track.0 a
mix c.track.0 a
`)
	d, _ := s.pats.get("a")
	var got []string
	for _, tr := range d.Track {
		var pos []string
		for _, e := range tr.Event {
			pos = append(pos, strconv.Itoa(e.Pos))
		}
		got = append(got, strings.Join(pos, ","))
	}
	if d.Steps != 48 || strings.Join(got, " ") != "0,16,32 0,24 0,20,40" || !strings.Contains(out.String(), "cut at step 48") {
		t.Fatalf("want 48 steps, a's kick every 16, b's every 24, c's every 20 cut at 48; got %d steps, %v:\n%s", d.Steps, got, out.String())
	}
}

// patternSteps is a pattern's steps, then each track's voice and event steps
func patternSteps(s *Session, name string) string {
	d, _ := s.pats.get(name)
	parts := []string{strconv.Itoa(d.Steps) + ":"}
	for _, tr := range d.Track {
		var pos []string
		for _, e := range tr.Event {
			pos = append(pos, strconv.Itoa(e.Pos))
		}
		parts = append(parts, tr.Instr, strings.Join(pos, ","))
	}
	return strings.Join(parts, " ")
}

// TestTracksMergeIntoOne: mix into a track path joins the tracks' notes into
// that track, which keeps its voice, at a length each loops in; a note already
// at its step is kept once and counted, and a drum track merging into a tonal
// one, the reverse, or into itself is refused before anything changes.
func TestTracksMergeIntoOne(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, `
new pattern m
set m.steps 32
take m lead 0:60 16:64
take m pad 0:60 8:67
new pattern u
take u pad 0:60 4:62
! mix m.track.0 u.track.1
! mix m.track.1 u.track.0
! mix u.track.1 u.track.1
`)
	if got := patternSteps(s, "u"); got != "16: kick 0 pad 0,4" {
		t.Fatalf("refused merges must leave u as it was, got %q", got)
	}
	runOrFatal(t, s, &out, "mix m.track.1 m.track.2 u.track.1")
	if got := patternSteps(s, "u"); got != "32: kick 0,16 pad 0,4,8,16,16,20" || !strings.Contains(out.String(), "2 note(s) already at their step kept once") {
		t.Fatalf("want u at 32 steps, its kick repeated, its pad holding m's lead and pad, two notes kept once; got %q:\n%s", got, out.String())
	}
}

// TestBarsMakeANewPattern: cp of bar paths makes a pattern of one pattern's bars
// in the order named, every track sliced at the bar lines, a short last bar kept
// short and a bar named twice played twice; past 64 steps, a bar past the end or
// bars of two patterns are refused.
func TestBarsMakeANewPattern(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, `
new pattern b
set b.steps 40
take b lead 0:60 17:62 33:64 38:65
new pattern other
cp b.bar.2 b.bar.0 b.bar.2 loop
! cp b.bar.0 b.bar.1 b.bar.0 b.bar.1 b.bar.2 long
! cp b.bar.3 three
! cp b.bar.0 other.bar.0 both
`)
	if got := patternSteps(s, "loop"); got != "32: kick 8 lead 1,6,8,25,30" {
		t.Fatalf("want bar 2's 8 steps, bar 0's 16, then bar 2 again, got %q", got)
	}
	if s.has("long") || s.has("three") || s.has("both") {
		t.Fatal("a refused cp must make no pattern")
	}
}

// TestAPatternsBarsAreItsMeters: a pattern's bars are its meter's, in what cp
// slices and in the editor, which names them on the line over it, numbers them on
// its ruler, dots the beats they are felt in and pages a bar at a time
func TestAPatternsBarsAreItsMeters(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, "new pattern w\nset w.steps 24\nset w.meter 3/4\ntake w lead 0:60 13:62\ncp w.bar.1 second\n")
	if got := patternSteps(s, "second"); got != "12: kick  lead 1" {
		t.Errorf("bar 1 of three quarters is steps 12 to 23, got %q", got)
	}
	a := newTUIApp(s, NewLogBuffer(50))
	a.openEditor("w", focusGrid)
	for _, k := range []terminal.Event{{Type: terminal.EventKey, Key: terminal.KeyPageDown}, {Type: terminal.EventKey, Key: terminal.KeyRune, Rune: 'L'}} {
		a.editorKey(k)
	}
	d, _ := s.pats.get("w")
	g := fitGrid(d.Steps, 200, 0, 0, d.Signature())
	cells := make([]terminal.Cell, 200)
	a.drawRuler(tui.NewRegion(cells, 200, 0, 0, 200, 1), g, -1)
	rule := make([]terminal.Cell, 200)
	a.editRule(tui.NewRegion(rule, 200, 0, 0, 200, 1), d)
	var over strings.Builder
	for _, c := range rule {
		over.WriteRune(c.Rune)
	}
	if title := over.String(); a.ed.step != 16 || !strings.Contains(title, "2 bars of 3/4") || cells[g.x(12)].Rune != '2' || cells[g.x(4)].Rune != '·' || cells[g.x(2)].Rune != ' ' {
		t.Errorf("a bar and a beat on from 0 reached step %d, want 16; title %q; ruler at 12, 4, 2: %q %q %q",
			a.ed.step, title, cells[g.x(12)].Rune, cells[g.x(4)].Rune, cells[g.x(2)].Rune)
	}
	if got := transportPos(0, 8, audio.Meter{Num: 6, Den: 8}); got != "1.2.3" {
		t.Errorf("step 8 of 6/8 at %s, want its second dotted beat's third sixteenth, 1.2.3", got)
	}
}

// TestMAndSMuteAndSoloTheSelectionsSlot: m on a pattern in the mix mutes the slot
// it plays in and m again lets it sound; s leaves that slot sounding alone and s
// again brings the others back; on a pattern in no slot both say so and mute
// nothing.
func TestMAndSMuteAndSoloTheSelectionsSlot(t *testing.T) {
	a := newApp(t, 100, 24)
	if err := RunScript(a.s, strings.NewReader("new pattern one\nnew pattern two\nnew pattern out\nslot 1 one\nslot 2 two")); err != nil {
		t.Fatal(err)
	}
	e := a.s.eng
	one, two := audio.PatternIDByName("one"), audio.PatternIDByName("two")
	waitFor(t, func() bool { return e.SlotPattern(1) == one && e.SlotPattern(2) == two }, "one and two must reach their slots")
	muted := func() (m [audio.MusicSlots]bool) {
		for i := range m {
			m[i] = e.IsSlotMuted(i)
		}
		return m
	}
	a.cursorTo("one")
	press(a, terminal.KeyRune, 'm')
	if got := muted(); got != [audio.MusicSlots]bool{1: true} {
		t.Fatalf("m on one must mute slot 1 alone: %v", got)
	}
	press(a, terminal.KeyRune, 'm')
	if got := muted(); got != [audio.MusicSlots]bool{} {
		t.Fatalf("m again must let slot 1 sound: %v", got)
	}
	press(a, terminal.KeyRune, 's')
	if got := muted(); got != [audio.MusicSlots]bool{0: true, 2: true, 3: true} {
		t.Fatalf("s on one must leave slot 1 sounding alone: %v", got)
	}
	press(a, terminal.KeyRune, 's')
	if got := muted(); got != [audio.MusicSlots]bool{} {
		t.Fatalf("s again must bring the others back: %v", got)
	}
	a.cursorTo("out")
	press(a, terminal.KeyRune, 'm')
	press(a, terminal.KeyRune, 's')
	if got := muted(); got != [audio.MusicSlots]bool{} || !strings.HasSuffix(logOf(a), "out is not in the mix — enter puts it in, then m mutes its slot and s solos it") {
		t.Fatalf("m and s on a pattern in no slot: %v\n%s", got, logOf(a))
	}
}

// trioScript puts a pattern of three tracks, a kick, a snare and a hihat, in slot 1
const trioScript = `
new pattern trio
new pattern part
set part.track.0.instr snare
mix part trio
set part.track.0.instr hihat
mix part trio
slot 1 trio
`

// TestMuteTrackAndSoloShapeTheSlotsMask: a slot's soloed tracks sound alone and its
// muted ones never, and where and stat name them once the slot plays the pattern.
func TestMuteTrackAndSoloShapeTheSlotsMask(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, trioScript+`
mute track 1 2 on
! mute track 1 3 on
! mute track 2 0 on
`)
	if m := s.tracks[1].mask(); m != ^uint32(1<<2) {
		t.Fatalf("muting track 2 left mask %b", m)
	}
	runOrFatal(t, s, &out, "solo track 1 0 on\nsolo track 1 2 on")
	if m := s.tracks[1].mask(); m != 1 {
		t.Fatalf("tracks 0 and 2 soloed, 2 muted, left mask %b", m)
	}
	waitFor(t, func() bool { return s.eng.SlotPattern(1) == audio.PatternIDByName("trio") }, "slot 1 never played trio")
	out.Reset()
	runOrFatal(t, s, &out, "where\nstat")
	for _, want := range []string{"slot1=trio (track 2 muted, tracks 0 2 soloed)", "slot 1 trio: track 2 muted, tracks 0 2 soloed"} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("want %q in:\n%s", want, out.String())
		}
	}
}

// TestTrackMutesGoWithTheSlotsPattern: the tracks muted in a slot sound again, as the
// log says, when an apply moves them or another pattern comes, and a track added
// after them moves none.
func TestTrackMutesGoWithTheSlotsPattern(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, trioScript+`
mute track 1 1 on
add trio.track
set trio.track.3.instr clap
apply trio
`)
	if s.tracks[1].muted != 1<<1 {
		t.Fatal("a track added after the muted one dropped its mute")
	}
	runOrFatal(t, s, &out, "del trio.track.0\napply trio")
	if s.tracks[1] != (trackMutes{}) || !strings.Contains(out.String(), "as the apply moved its tracks") {
		t.Fatalf("deleting a track before the muted one kept the mute:\n%s", out.String())
	}
	runOrFatal(t, s, &out, "mute track 1 0 on\nslot 1 part")
	if s.tracks[1] != (trackMutes{}) || !strings.Contains(out.String(), "as the slot changes pattern") {
		t.Fatalf("another pattern in the slot kept the mute:\n%s", out.String())
	}
}

// TestAResetKeepsTheSlotsAndTheirMutes: music reset brings the transport back to
// its first bar with the patterns the session's slots hold, a slot's mute and its
// pattern's track mutes as they were.
func TestAResetKeepsTheSlotsAndTheirMutes(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, trioScript+"mute track 1 2 on\nmute slot 1 on\nmusic start")
	trio := audio.PatternIDByName("trio")
	waitFor(t, func() bool {
		bar, step, _ := s.eng.Transport()
		return s.eng.SlotPattern(1) == trio && bar+int64(step) > 0
	}, "slot 1 never played trio on a moving transport")
	runOrFatal(t, s, &out, "music reset")
	waitFor(t, func() bool { _, _, running := s.eng.Transport(); return !running }, "the reset never stopped the transport")
	waitFor(t, func() bool { return s.eng.SlotPattern(1) == trio }, "slot 1 never played trio again after the reset")
	out.Reset()
	runOrFatal(t, s, &out, "where")
	if want := "bar 0 step 0 of 4/4 (stopped)  slot0=-  slot1=trio (muted, track 2 muted)  slot2=-"; !strings.Contains(out.String(), want) {
		t.Fatalf("want %q in:\n%s", want, out.String())
	}
}

// TestGridMMutesTheCursorsTrack: the grid's m mutes its cursor's track in the
// slot the pattern plays in, through the command a script runs.
func TestGridMMutesTheCursorsTrack(t *testing.T) {
	a := newApp(t, 100, 24)
	if err := RunScript(a.s, strings.NewReader(trioScript)); err != nil {
		t.Fatal(err)
	}
	waitFor(t, func() bool { return a.s.eng.SlotPattern(1) == audio.PatternIDByName("trio") }, "slot 1 never played trio")
	a.cursorTo("trio")
	press(a, terminal.KeyRune, 'e')
	press(a, terminal.KeyRune, 'j')
	press(a, terminal.KeyRune, 'm')
	if a.s.eng.IsSlotMuted(1) || a.s.tracks[1] != (trackMutes{muted: 1 << 1}) {
		t.Fatalf("m on track 1 in trio's grid left %+v", a.s.tracks[1])
	}
	press(a, terminal.KeyRune, 'm')
	if a.s.tracks[1].muted != 0 {
		t.Fatal("m again must let track 1 sound")
	}
}

// TestRipMakesPatternsOfARecording is the verb's contract: a recording's beat and
// melody come into the document as dirty patterns under the given name, and the
// transport takes the tempo and key heard.
// thumpLoop is eight seconds at 120 bpm: a low thump on every beat and a tone on
// every bar, a recording a rip hears a tempo, a kick and a note in
func thumpLoop() []float64 {
	const rate, bpm = audio.AudioSampleRate, 120
	beat := rate * 60 / bpm
	buf := make([]float64, 16*beat)
	for i := range buf {
		p := i % beat
		if p < rate/10 {
			buf[i] += 0.8 * math.Sin(2*math.Pi*55*float64(i)/rate) * math.Exp(-float64(p)/(rate/40))
		}
		if i%(4*beat) < beat {
			buf[i] += 0.3 * math.Sin(2*math.Pi*440*float64(i)/rate)
		}
	}
	return buf
}

func TestRipMakesPatternsOfARecording(t *testing.T) {
	const bpm = 120
	wav := filepath.Join(t.TempDir(), "loop.wav")
	writeWAV(t, wav, thumpLoop())
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, fmt.Sprintf(`
! rip %s loop                        # not a recording
rip %s quiet 4 bpm 180 nodrums lead soft
! rip %s slow 2 bpm 10
! rip %s slow 2 lead sideways           # not a lead rule
rip %s loop
! rip %s loop                        # the names are taken
ls pattern loop*
! notes nothing
notes loop
compress quiet 5
song quiet score
validate all
`, filepath.Join(t.TempDir(), "missing.wav"), wav, wav, wav, wav, wav))
	if !strings.Contains(out.String(), "note(s) at") || !strings.Contains(out.String(), "bar 1 step") || !strings.Contains(out.String(), "support 0.") || !strings.Contains(out.String(), ", bright ") || !strings.Contains(out.String(), "brightness unmeasured on ") {
		t.Errorf("notes listed no transcript with support and brightness:\n%s", out.String())
	}
	// bpm <n> reads the recording at that tempo, the bar line decoded
	if quiet := s.rips["quiet"]; quiet == nil || quiet.rip.BPM != 180 {
		t.Errorf("rip at 180 bpm: %+v", quiet)
	}
	// a rip without a kit is compared without one, so the render's attacks
	// cannot grade the song on drums it has none of; score prints both grades
	if !strings.Contains(out.String(), "drums 1.00") || !strings.Contains(out.String(), "quiet sounds ") {
		t.Errorf("the kitless song's score:\n%s", out.String())
	}
	if !s.pats.has("loop_beat_1") || !s.pats.isDirty("loop_beat_1") {
		t.Fatalf("no dirty loop_beat_1 in the document:\n%s", out.String())
	}
	if s.pats.has("quiet_beat_1") || !(s.pats.has("quiet_bass_1") || s.pats.has("quiet_melody_1")) {
		t.Errorf("nodrums wrote a beat %v and notes %v:\n%s", s.pats.has("quiet_beat_1"), s.pats.has("quiet_bass_1") || s.pats.has("quiet_melody_1"), out.String())
	}
	if s.bpm < bpm-3 || s.bpm > bpm+3 {
		t.Errorf("tempo %d, want about %d", s.bpm, bpm)
	}
	if !strings.Contains(out.String(), "ripped") {
		t.Errorf("no report:\n%s", out.String())
	}
}

// TestNotesListsWhatPlaysANote: a note told its voice is listed with its wave,
// and with its family where the front end was sure of one; a note told none is
// listed as before.
func TestNotesListsWhatPlaysANote(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	s.rips["heard"] = &ripped{rip: &audio.Rip{BPM: 120, Notes: []audio.RipNote{
		{Start: 0, End: 0.5, MIDI: 60, Vel: 0.8, Bright: audio.RipUnmeasured, Voice: &audio.RipVoice{Wave: "modal", Family: "piano"}},
		{Start: 0.5, End: 1, MIDI: 64, Vel: 0.8, Bright: audio.RipUnmeasured, Voice: &audio.RipVoice{Wave: "saw"}},
		{Start: 1, End: 1.5, MIDI: 40, Vel: 0.8, Bright: audio.RipUnmeasured, Bass: true},
	}}}
	runOrFatal(t, s, &out, "notes heard\n")
	var ends []string
	for _, line := range strings.Split(strings.TrimSpace(out.String()), "\n")[1:] {
		_, end, _ := strings.Cut(line, " at 0.80")
		ends = append(ends, end)
	}
	if want := []string{", wave modal, family piano", ", wave saw", ""}; !slices.Equal(ends, want) {
		t.Errorf("notes listed %q after each note's loudness, want %q:\n%s", ends, want, out.String())
	}
}

// TestLiveKeepsTheRipRipMakes: live feeds a recording to a stream in blocks and
// says each bar as it freezes, some before the recording ends; the rip it keeps
// under its name is the one rip makes of the recording, through the analysis and
// through a model alike, and the stream is measured against it
func TestLiveKeepsTheRipRipMakes(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	loops, err := s.corpus(tuneOptions{loops: 1, bars: 8, seed: 1, tempos: []int{160}, steady: true}) // a loop whose bars the stream freezes in time, as not every seed's does
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	wav := filepath.Join(dir, "loop.wav")
	writeWAV(t, wav, loops[0].audio)
	cfg := ripmodels.FrameSpec()
	cfg.Dim, cfg.Heads, cfg.Layers, cfg.FFN = 8, 2, 1, 8
	m, err := transformer.NewRandom(cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	fe, err := ripmodels.New(m)
	if err != nil {
		t.Fatal(err)
	}
	for _, ear := range []struct {
		name string
		fe   *ripmodels.FrontEnd
	}{{"analysis", nil}, {"model", fe}} {
		s.frontEnd = ear.fe
		out.Reset()
		a, b := ear.name+"_rip", ear.name+"_live"
		runOrFatal(t, s, &out, fmt.Sprintf(`
! live %[2]s %[4]s                    # no such recording
! live %[1]s %[4]s block 0
! live %[1]s %[4]s pace block
rip %[1]s %[3]s
! live %[1]s %[3]s                    # the names are taken
live %[1]s %[4]s block 200
`, wav, filepath.Join(dir, "missing.wav"), a, b))
		said := out.String()
		if got, want := s.rips[b], s.rips[a]; got == nil || !reflect.DeepEqual(got.rip, want.rip) || got.x == nil {
			t.Fatalf("%s: live kept another rip than rip made, or no recording with it:\n%s", ear.name, said)
		}
		// bars freeze while the recording plays, each behind its end, before the rip is said
		froze := regexp.MustCompile(`(?m)^bar (\d+) from \S+ froze at (\S+)s, (\S+)s behind its end: `).FindAllStringSubmatch(said, -1)
		if len(froze) != len(s.rips[b].rip.Bars) && ear.fe == nil {
			t.Errorf("%s: %d bar(s) said to freeze of the stream's:\n%s", ear.name, len(froze), said)
		}
		early := 0
		for i, f := range froze {
			at, _ := strconv.ParseFloat(f[2], 64)
			behind, _ := strconv.ParseFloat(f[3], 64)
			if f[1] != strconv.Itoa(i+1) || behind < 0 {
				t.Errorf("%s: bar %s said %dth, %.2fs behind its end", ear.name, f[1], i+1, behind)
			}
			if at < float64(len(loops[0].audio))/audio.AudioSampleRate-1 {
				early++
			}
		}
		if ear.fe == nil && early == 0 || strings.Index(said, "bar 1 from") > strings.LastIndex(said, "ripped ") {
			t.Errorf("%s: %d bar(s) froze before the recording's last second, or after the rip was said:\n%s", ear.name, early, said)
		}
		for _, row := range []string{"live " + wav + ": the stream, fed blocks of 200 ms, against", "\nnotes  the stream has ", "\nbars   the stream's bar ", "\nread   the stream ", "\nfroze  the first ", "\ncpu    the stream took the process "} {
			if !strings.Contains(said, row) {
				t.Errorf("%s: no %q in the measure:\n%s", ear.name, row, said)
			}
		}
	}
}

// TestRipPinsTheMeterItsSongRipsBackIn: rip ... meter <n/d> reads a recording
// in bars of that meter, which its patterns, its ripped line and the transport
// then carry; more bars than a pattern of the meter holds, and a pin on a score,
// are refused. The song compress makes of it is heard back on its own grid in
// its meter, every bar line the rip's, where in 4/4 it shares one in three.
func TestRipPinsTheMeterItsSongRipsBackIn(t *testing.T) {
	dir := t.TempDir()
	wav := filepath.Join(dir, "loop.wav")
	writeWAV(t, wav, thumpLoop())
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, fmt.Sprintf("! rip %[1]s waltz 6 meter 3/4\n! rip %[2]s score meter 3/4\nrip %[1]s waltz 5 meter 3/4\n", wav, filepath.Join(dir, "score.mid")))
	three := audio.Meter{Num: 3, Den: 4}
	if rp := s.rips["waltz"]; rp == nil || rp.rip.Meter != three || s.meter != three || !strings.Contains(out.String(), " bpm 3/4, ") {
		t.Fatalf("the pinned rip, the transport at %s:\n%s", s.meter, out.String())
	}
	for _, name := range s.pats.order {
		if d, _ := s.pats.get(name); d.Signature() != three || d.Steps%three.Steps() != 0 {
			t.Errorf("%s: %d steps of %q, want whole bars of 3/4", name, d.Steps, d.Meter)
		}
	}
	runOrFatal(t, s, &out, "compress waltz 20\n")
	d, ok := s.songs.get("waltz")
	if !ok {
		t.Fatalf("no song from compress:\n%s", out.String())
	}
	score, err := s.songScore(d, s.rips["waltz"].rip)
	if err != nil {
		t.Fatal(err)
	}
	if score.Bars != 1 {
		t.Errorf("the song rips back with %.2f of the rip's bar lines, want them all:\n%s", score.Bars, out.String())
	}
}

// TestRipReadsAMIDIFileAsAScore: a .mid given to rip is its transcript, nothing
// heard: patterns, the shipped voices under the rip's names and the tempo, and
// compress, song, notes, agree and truth work from it as from a recording's
// rip, its bars on the file's and on a JAMS file's of its beats, while what
// hears a recording refuses a score, which has none.
func TestRipReadsAMIDIFileAsAScore(t *testing.T) {
	const bpm = 100
	step := 60.0 / bpm / audio.StepsPerBeat
	var notes []audio.RipNote
	var hits []audio.RipHit
	for i := range 2 * audio.StepsPerBar / 4 {
		at := float64(4*i) * step
		hits = append(hits, audio.RipHit{Start: at, Drum: audio.InstrKick, Vel: 1})
		notes = append(notes, audio.RipNote{Start: at, End: at + 2*step, MIDI: 64 + 2*(i%4), Vel: 0.8})
		if i%2 == 0 {
			notes = append(notes, audio.RipNote{Start: at, End: at + 6*step, MIDI: 40, Vel: 0.9, Bass: true})
		}
	}
	notes = append(notes, audio.RipNote{Start: 0, End: step, MIDI: 110, Vel: 0.5}) // over the rip's range
	var b bytes.Buffer
	if err := audio.WriteMIDI(&b, notes, nil, hits, bpm, audio.Meter{}); err != nil {
		t.Fatal(err)
	}
	mid := filepath.Join(t.TempDir(), "score.mid")
	os.WriteFile(mid, b.Bytes(), 0o644)
	var beats []string
	for i := range 2 * audio.BeatsPerBar {
		beats = append(beats, fmt.Sprintf(`{"time": %g, "value": {"position": %d}}`, float64(i*audio.StepsPerBeat)*step, i%audio.BeatsPerBar+1))
	}
	jams := filepath.Join(filepath.Dir(mid), "score.jams")
	os.WriteFile(jams, []byte(`{"annotations": [{"namespace": "beat_position", "data": [`+strings.Join(beats, ", ")+`]}]}`), 0o644)
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, fmt.Sprintf(`
! rip %s other bpm 120                 # a score's tempo is its own
rip %s score
notes score
compress score 5
song score
! fit score                            # no recording to fit to
! song score score
agree score score
truth score %s
truth score %s
validate all
`, mid, mid, mid, jams))
	rp := s.rips["score"]
	if rp == nil || rp.x != nil || s.bpm != bpm || !strings.Contains(out.String(), "1 note(s) outside E1 to C7 dropped") {
		t.Fatalf("the score as a rip at %d bpm:\n%s", s.bpm, out.String())
	}
	for _, v := range []string{"score_melody_voice", "score_bass_voice"} {
		if !s.voices.has(v) {
			t.Errorf("no voice %s:\n%s", v, out.String())
		}
	}
	if !s.pats.has("score_beat_1") || !s.songs.has("score") || !strings.Contains(out.String(), "rips back at") || strings.Contains(out.String(), "support") || strings.Contains(out.String(), "heard by level") {
		t.Errorf("patterns, the song, its score, and nothing read in a recording:\n%s", out.String())
	}
	// the file's own notes are all heard but the one dropped
	if n := len(rp.rip.Notes); n != len(notes)-1 || !strings.Contains(out.String(), fmt.Sprintf("against %d note(s) given, transposed +0", n+1)) ||
		strings.Count(out.String(), "only given 0") != 2 || !strings.Contains(out.String(), "melody only given: D8@0.00\n") {
		t.Errorf("the score did not agree with its file:\n%s", out.String())
	}
	if bars := "bars   score's bar 1.00 of the given's, the same length: 1.00 of 2 downbeat(s) given on a bar line, phase +0.00 bar, 1.00 of 8 beat(s) given on a beat; of those before the first downbeat 0 of 0 lost, after the last 0 of 3\n"; strings.Count(out.String(), bars) != 2 {
		t.Errorf("the score's bars against its file's and its beats', want %q twice:\n%s", bars, out.String())
	}
}

// TestCompressMergesScatteredFalseHitsNotNotes: by default the beat's bars merge
// within 40% and the notes' within 5%, so bars of twelve hits, each but the first
// with a false hit of its own, play one beat pattern, while melody bars a note
// apart keep a pattern each
func TestCompressMergesScatteredFalseHitsNotNotes(t *testing.T) {
	const bpm, bars = 100, 4
	step := 60.0 / bpm / audio.StepsPerBeat
	var notes []audio.RipNote
	var hits []audio.RipHit
	hit := func(b, at int, d audio.InstrumentType) {
		hits = append(hits, audio.RipHit{Start: float64(b*audio.StepsPerBar+at) * step, Drum: d, Vel: 1})
	}
	extra := [bars]struct {
		at int
		d  audio.InstrumentType
	}{{}, {6, audio.InstrKick}, {10, audio.InstrSnare}, {7, audio.InstrHihat}}
	for b := range bars {
		for at := 0; at < audio.StepsPerBar; at += 2 {
			hit(b, at, audio.InstrHihat)
			start := float64(b*audio.StepsPerBar+at) * step
			pitch := [...]int{60, 62, 64, 65, 67, 69, 71, 72 + 2*b}[at/2]
			notes = append(notes, audio.RipNote{Start: start, End: start + 2*step, MIDI: pitch, Vel: 0.8})
		}
		hit(b, 0, audio.InstrKick)
		hit(b, 8, audio.InstrKick)
		hit(b, 4, audio.InstrSnare)
		hit(b, 12, audio.InstrSnare)
		if b > 0 {
			hit(b, extra[b].at, extra[b].d)
		}
	}
	var buf bytes.Buffer
	if err := audio.WriteMIDI(&buf, notes, nil, hits, bpm, audio.Meter{}); err != nil {
		t.Fatal(err)
	}
	mid := filepath.Join(t.TempDir(), "score.mid")
	os.WriteFile(mid, buf.Bytes(), 0o644)
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, fmt.Sprintf("rip %s score\ncompress score\n", mid))
	d, ok := s.songs.get("score")
	if !ok || len(d.Bars) != bars {
		t.Fatalf("song %+v after compress:\n%s", d, out.String())
	}
	beat, melody := map[string]bool{}, map[string]bool{}
	for _, bar := range d.Bars {
		beat[bar[audio.RipPartSlots[audio.RipBeat]]] = true
		melody[bar[audio.RipPartSlots[audio.RipMelody]]] = true
	}
	if len(beat) != 1 || len(melody) != bars {
		t.Errorf("%d beat and %d melody pattern(s) over %d bars, want 1 and %d:\n%s", len(beat), len(melody), bars, bars, out.String())
	}
}

// TestCompressPlaysTheRecordingsDrums: compress registers each drum the rip read
// matched to the recording's, the song names them in its kit and plays on them,
// and the sounds and the song saved load into a fresh session that plays the
// same with no apply typed
func TestCompressPlaysTheRecordingsDrums(t *testing.T) {
	dir := t.TempDir()
	doc, wav, sounds, music := filepath.Join(dir, "kit.toml"), filepath.Join(dir, "beat.wav"), filepath.Join(dir, "sounds.toml"), filepath.Join(dir, "music.toml")
	writeFile(t, doc, `[[pattern]]
name = "backbeat"
steps = 16
role = "rhythm"
[[pattern.track]]
instr = "kick"
event = [{pos = 0, vel = 1}, {pos = 8, vel = 1}]
[[pattern.track]]
instr = "snare"
event = [{pos = 4, vel = 0.9}, {pos = 12, vel = 0.9}]
[[pattern.track]]
instr = "hihat"
event = [{pos = 0, vel = 0.6}, {pos = 2, vel = 0.6}, {pos = 4, vel = 0.6}, {pos = 6, vel = 0.6}, {pos = 8, vel = 0.6}, {pos = 10, vel = 0.6}, {pos = 12, vel = 0.6}, {pos = 14, vel = 0.6}]
`)
	var out bytes.Buffer
	s := newTestSession(t, &out)
	s.ticked = true
	runOrFatal(t, s, &out, fmt.Sprintf("load %s\nbpm 120\nslot 0 backbeat\nrender %s 4\nrip %s beat\ncompress beat\nsong beat play\nmusic stop\nsave sound %s\nsave pattern %s\n", doc, wav, wav, sounds, music))
	want := map[string]string{"kick": "beat_kick", "snare": "beat_snare", "hihat": "beat_hihat"}
	d, _ := s.songs.get("beat")
	if d == nil || !reflect.DeepEqual(d.Kit, want) || !reflect.DeepEqual(s.kit, want) {
		t.Fatalf("the song's kit %v, the transport's %v:\n%s", d, s.kit, out.String())
	}
	for _, n := range want {
		if m, ok := s.sounds.get(n); !ok || audio.SoundDefByName(n) == nil || m.Chain[len(m.Chain)-1].Kind != "eq" {
			t.Errorf("%s: not registered with its eq", n)
		}
	}
	teardown(t, s)
	out.Reset()
	s = newTestSession(t, &out)
	defer teardown(t, s)
	s.ticked = true
	runOrFatal(t, s, &out, fmt.Sprintf("load sound %s\nload pattern %s\nsong beat %s\nsong beat play\nmusic stop\n", sounds, music, wav))
	if !reflect.DeepEqual(s.kit, want) {
		t.Errorf("the saved song plays the kit %v:\n%s", s.kit, out.String())
	}
}

// midiDoc is a pattern document of a song of a pluck over a bass, a bar of
// 3/4 in the bass's own pattern
const midiDoc = `
[[pattern]]
name = "hook"
steps = 16
role = "melody"
[[pattern.track]]
instr = "pluck"
event = [{pos = 0, vel = 0.8, deg = 2, oct = 1, dur = 4}, {pos = 8, vel = 0.5, deg = 4, oct = 1, dur = 2}]
[[pattern.track]]
instr = "kick"
event = [{pos = 0, vel = 1}, {pos = 8, vel = 0.9}]
[[pattern]]
name = "low"
steps = 16
role = "bass"
[[pattern.track]]
instr = "bass"
event = [{pos = 0, vel = 1, oct = -1, dur = 6}, {pos = 8, vel = 0.7, deg = 4, oct = -1, dur = 6}]
[[pattern]]
name = "waltz"
steps = 12
meter = "3/4"
role = "bass"
[[pattern.track]]
instr = "bass"
event = [{pos = 0, vel = 1, oct = -1, dur = 4}]
[[song]]
name = "ditty"
bpm = 90
root = 43
scale = "minor"
bars = [["", "hook", "", "low"], ["", "hook", "", "low"]]
`

// TestMeterSetsTheBarTheTransportCounts: meter sets the bar the transport plays
// and render writes, bare names it, where counts in it, and a meter whose bar
// the grid cannot hold is refused
func TestMeterSetsTheBarTheTransportCounts(t *testing.T) {
	wav := filepath.Join(t.TempDir(), "waltz.wav")
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, fmt.Sprintf("meter\nmeter 3/4\n! meter 3/5\n! meter 33/8\nbuiltin pattern\nbpm 120\nslot 0 beat_basic\nrender %s 2\n", wav))
	waitFor(t, func() bool { return s.eng.MusicMeter() == audio.Meter{Num: 3, Den: 4} }, "the transport never took 3/4")
	runOrFatal(t, s, &out, "where\n")
	f, err := os.Open(wav)
	if err != nil {
		t.Fatal(err)
	}
	x, _, err := audio.ReadWAV(f)
	f.Close()
	if err != nil || len(x) != 2*audio.SamplesPerBar(120, audio.Meter{Num: 3, Den: 4}) {
		t.Errorf("render of two bars of 3/4: %v, %d samples", err, len(x))
	}
	for _, want := range []string{"meter 4/4, a bar of 16 steps", "meter 3/4, a bar of 12 steps", "2 bar(s) of 3/4 at 120 bpm", "step 0 of 3/4"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("no %q:\n%s", want, out.String())
		}
	}
}

// TestASongPlaysInItsMeter: a song plays and renders in bars of its meter, the
// transport taking it even from a run in another meter, whose next bar line the
// stop and reset before it would otherwise drop
func TestASongPlaysInItsMeter(t *testing.T) {
	dir := t.TempDir()
	doc, wav := filepath.Join(dir, "waltz.toml"), filepath.Join(dir, "waltz.wav")
	writeFile(t, doc, `[[pattern]]
name = "oom"
steps = 12
meter = "3/4"
role = "rhythm"
[[pattern.track]]
instr = "kick"
event = [{pos = 0, vel = 1}, {pos = 4, vel = 0.5}, {pos = 8, vel = 0.5}]
[[song]]
name = "waltz"
bpm = 150
meter = "3/4"
root = 43
scale = "minor"
bars = [["oom", "", "", ""], ["oom", "", "", ""]]
`)
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	s.ticked = true
	runOrFatal(t, s, &out, fmt.Sprintf("load %s\nmusic start\nsong waltz %s\nsong waltz play\n", doc, wav))
	waitFor(t, func() bool { return s.eng.MusicMeter() == audio.Meter{Num: 3, Den: 4} }, "the song's transport never took 3/4")
	runOrFatal(t, s, &out, "music stop\n")
	f, err := os.Open(wav)
	if err != nil {
		t.Fatal(err)
	}
	x, _, err := audio.ReadWAV(f)
	f.Close()
	if err != nil || len(x) != 2*audio.SamplesPerBar(150, audio.Meter{Num: 3, Den: 4}) || !strings.Contains(out.String(), "playing waltz: 2 bar(s) of 3/4") {
		t.Errorf("the waltz rendered %d samples (%v), want two bars of 3/4:\n%s", len(x), err, out.String())
	}
}

// TestARipsLinesEachPlayOnTheirPlayersInstrument: notes ... sampled plays a line
// on the instrument of who plays it, the melody's where its name is no player's,
// and asks a set for those alone, refusing one that lacks one by its name
func TestARipsLinesEachPlayOnTheirPlayersInstrument(t *testing.T) {
	s := newTestSession(t, &bytes.Buffer{}) // which registers the kit the hits play on
	defer teardown(t, s)
	r := synthRip(1, []string{"voice", "piano", "guitar", "drums"})
	r.Notes = append(r.Notes, audio.RipNote{Start: 1, End: 1.5, MIDI: 40, Vel: 0.7, Bass: true, Program: -1})
	dir := t.TempDir()
	lacks := func(player string) {
		t.Helper()
		set, err := loadSampleSet(dir)
		if err != nil {
			t.Fatal(err)
		}
		want := fmt.Sprintf("no %s, which plays the %s line", sampledPlayers[player][0], player)
		if _, _, err := set.sampledRip(r, 0); err == nil || !strings.HasSuffix(err.Error(), want) {
			t.Errorf("a set without the %s's instrument: %v, want %q", player, err, want)
		}
	}
	sounds := func(player string) {
		t.Helper()
		if err := writeNSynth(dir, sampledPlayers[player][0], 0.5, 36, 72, 6); err != nil {
			t.Fatal(err)
		}
	}
	sounds("strings") // which no line here asks for
	for _, p := range []string{"voice", "piano", "guitar", "bass"} {
		lacks(p)
		sounds(p)
	}
	set, err := loadSampleSet(dir)
	if err != nil {
		t.Fatal(err)
	}
	x, on, err := set.sampledRip(r, 0)
	want := fmt.Sprintf("the voice on %s, the piano on %s, the guitar on %s, the melody on %s, the bass on %s, the hits on the kit",
		sampledPlayers["voice"][0], sampledPlayers["piano"][0], sampledPlayers["guitar"][0], sampledPlayers["melody"][0], sampledPlayers["bass"][0])
	if err != nil || on != want || !slices.ContainsFunc(x, func(v float64) bool { return v != 0 }) {
		t.Errorf("the rip played %q over %d samples (%v), want %q", on, len(x), err, want)
	}
}

// TestAScoresNotePlaysOnItsProgramsInstrument: notes ... sampled plays a
// score's note on the recorded instrument of its program's family, and by its
// line where the file sets no program or the family has none
func TestAScoresNotePlaysOnItsProgramsInstrument(t *testing.T) {
	dir := t.TempDir()
	for _, name := range everyPlayer() {
		if err := writeNSynth(dir, name, 0.5, 36, 84, 6); err != nil {
			t.Fatal(err)
		}
	}
	score := func(programs ...byte) []byte { // a type-0 file: C5 on channel 1, then E4 on channel 2, a beat each
		var ev []byte
		for ch, p := range programs {
			ev = append(ev, 0x00, 0xC0|byte(ch), p)
		}
		ev = append(ev, 0x00, 0x90, 72, 100, 0x83, 0x60, 0x80, 72, 0, 0x00, 0x91, 64, 100, 0x83, 0x60, 0x81, 64, 0, 0x00, 0xFF, 0x2F, 0)
		head := []byte{'M', 'T', 'h', 'd', 0, 0, 0, 6, 0, 0, 0, 1, 0x01, 0xE0, 'M', 'T', 'r', 'k', 0, 0, 0, byte(len(ev))}
		return append(head, ev...)
	}
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	for _, c := range []struct {
		name     string
		programs []byte
		plays    [2]string
	}{
		{"two", []byte{25, 71}, [2]string{"guitar", "winds"}}, // a steel guitar and a clarinet
		{"none", nil, [2]string{"melody", "under"}},
		{"timpani", []byte{47, 71}, [2]string{"melody", "winds"}},
	} {
		mid := filepath.Join(dir, c.name+".mid")
		if err := os.WriteFile(mid, score(c.programs...), 0o644); err != nil {
			t.Fatal(err)
		}
		out.Reset()
		runOrFatal(t, s, &out, fmt.Sprintf("rip %s %s\nnotes %[2]s %s sampled %s\n", mid, c.name, filepath.Join(dir, c.name+".wav"), dir))
		if want := fmt.Sprintf("the %s on %s, the %s on %s, the hits on the kit\n", c.plays[0], sampledPlayers[c.plays[0]][0], c.plays[1], sampledPlayers[c.plays[1]][0]); !strings.Contains(out.String(), want) {
			t.Errorf("a score of programs %v does not say %q:\n%s", c.programs, want, out.String())
		}
	}
}

// TestASampledHitSoundsItsOwnLength: notes ... sampled plays a hit on the
// kit's own sound as long as the rip says it sounds: a cymbal cut to 0.2 s is
// over 40 dB under a whole one past 0.3 s
func TestASampledHitSoundsItsOwnLength(t *testing.T) {
	s := newTestSession(t, &bytes.Buffer{}) // which registers the kit the hits play on
	defer teardown(t, s)
	r := &audio.Rip{BPM: 120, Bars: make([]audio.RipBar, 3)}
	for b := range 3*r.Meter.Beats() + 1 {
		r.Beats = append(r.Beats, float64(b)/2)
	}
	r.Bars[0].Drums[audio.InstrRide] = []audio.Step{{Pos: 0, Vel: 1}}
	r.Bars[2].Drums[audio.InstrRide] = []audio.Step{{Pos: 0, Vel: 1, Length: 0.2}}
	dir := t.TempDir()
	if err := writeNSynth(dir, sampledPlayers["strings"][0], 0.5, 36, 72, 6); err != nil { // a set, which no line here asks for
		t.Fatal(err)
	}
	set, err := loadSampleSet(dir)
	if err != nil {
		t.Fatal(err)
	}
	x, _, err := set.sampledRip(r, 0)
	if err != nil {
		t.Fatal(err)
	}
	var tail []float64
	for _, h := range r.Hits() {
		var e float64
		for _, v := range x[int((h.Start+0.3)*audio.AudioSampleRate):int((h.Start+0.8)*audio.AudioSampleRate)] {
			e += v * v
		}
		tail = append(tail, e)
	}
	if len(tail) != 2 || tail[0] == 0 || tail[1] > 1e-4*tail[0] {
		t.Errorf("past 0.3 s the whole cymbal and the one cut to 0.2 s sound %v, want the cut one over 40 dB under", tail)
	}
}

// TestWriteAndLoadSpeakMIDI: write puts a pattern or a song in a .mid, as song
// does a song; load reads one back as patterns and a song under a name, the
// transport on its tempo, meter and key, and merge into the document, in place
// of an earlier load of the name; save, render, export and a sound's load
// refuse one
func TestWriteAndLoadSpeakMIDI(t *testing.T) {
	dir := t.TempDir()
	doc := filepath.Join(dir, "doc.toml")
	if err := os.WriteFile(doc, []byte(midiDoc), 0o644); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, fmt.Sprintf(`
load %[2]s
bpm 100
key 38 major
write hook %[1]s/hook.mid
write waltz %[1]s/Waltz.mid
write ditty %[1]s/ditty.mid
song ditty %[1]s/song.mid
write ditty %[1]s/ditty.toml
! save pattern %[1]s/all.mid
! render %[1]s/all.mid
! export kick %[1]s/kick.mid
! load sound %[1]s/ditty.mid
! song ditty %[1]s/song.mid kick
load %[1]s/ditty.mid back
merge %[1]s/hook.mid
merge pattern %[1]s/Waltz.mid back
`, dir, doc))
	for _, f := range []string{"hook.mid", "Waltz.mid", "ditty.mid", "song.mid"} {
		if data, err := os.ReadFile(filepath.Join(dir, f)); err != nil || !bytes.HasPrefix(data, []byte("MThd")) {
			t.Errorf("%s: %v, not a MIDI file", f, err)
		}
	}
	if !strings.Contains(out.String(), `(song "ditty", its patterns not with it)`) {
		t.Errorf("no song written as TOML:\n%s", out.String())
	}
	// the ditty's load replaced the document; the hook's merge joined it under its
	// file's name, the waltz's replaced the ditty's under back, and set the transport
	if !strings.Contains(out.String(), "song back plays them in 2 bar(s) of 4/4 at 90 bpm, G2 minor") || s.bpm != 100 || s.root != 38 || s.meter != (audio.Meter{Num: 3, Den: 4}) ||
		!slices.Equal(s.pats.order, []string{"back_bass_a", "hook_beat_a", "hook_melody_a"}) {
		t.Fatalf("%d bpm, root %d, patterns %v:\n%s", s.bpm, s.root, s.pats.order, out.String())
	}
	if p, ok := s.pats.get("back_bass_a"); !ok || p.Steps != 12 || !s.songs.has("back") || !s.songs.has("hook") || !s.pats.isDirty("back_bass_a") {
		t.Errorf("the waltz loaded as %+v, songs %v:\n%s", p, s.songs.order, out.String())
	}
	if song, _ := s.songs.get("back"); len(song.Bars) != 1 || song.Bars[0][audio.RipPartSlots[audio.RipBass]] != "back_bass_a" || song.Meter != "3/4" {
		t.Errorf("the waltz's song %+v", song)
	}
}

// TestRipPlaysAScoreOnItsProgramsVoices: a MIDI file's lines rip onto copies of
// the shipped voices their programs play on, not the lead
func TestRipPlaysAScoreOnItsProgramsVoices(t *testing.T) {
	dir := t.TempDir()
	doc := filepath.Join(dir, "doc.toml")
	if err := os.WriteFile(doc, []byte(midiDoc), 0o644); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, fmt.Sprintf("load %s\nwrite ditty %s/ditty.mid\nrip %[2]s/ditty.mid r\n", doc, dir))
	if !strings.Contains(out.String(), "melody on the pluck, bass on the bass") {
		t.Errorf("not said which voices play the lines:\n%s", out.String())
	}
	for v, from := range map[string]string{"r_melody_voice": "pluck", "r_bass_voice": "bass"} {
		got, ok := s.voices.get(v)
		want := audio.VoiceDefByName(from)
		if !ok || want == nil || got.Wave != want.Wave || !slices.Equal(got.Genes(), want.Genes()) {
			t.Errorf("%s: %+v, want a copy of the %s", v, got, from)
		}
	}
}

// TestFilesOverlayMergesAMIDIFile: m on a .mid asks a name, its file's offered,
// merges its patterns and song under it and lands the list on them
func TestFilesOverlayMergesAMIDIFile(t *testing.T) {
	dir := t.TempDir()
	doc := filepath.Join(dir, "doc.toml")
	if err := os.WriteFile(doc, []byte(midiDoc), 0o644); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, fmt.Sprintf("load %s\nwrite ditty %s/My-Song.mid\n", doc, dir))
	a := newTUIApp(s, NewLogBuffer(100))
	a.term, a.w, a.h = frameTerm{}, 100, 40
	key := func(k terminal.Key, r rune) {
		a.handle(terminal.Event{Type: terminal.EventKey, Key: k, Rune: r})
		a.render()
	}
	a.files.dir = dir
	key(terminal.KeyCtrlO, 0)
	a.files.cur = slices.IndexFunc(a.files.rows, func(r fileRow) bool { return r.name == "My-Song.mid" })
	key(terminal.KeyRune, 'm')
	if a.mode != modePrompt || a.editField.Value() != "my_song" {
		t.Fatalf("m on a MIDI file: mode %d, name %q", a.mode, a.editField.Value())
	}
	key(terminal.KeyEnter, 0)
	if a.files.open || !s.songs.has("my_song") || !s.pats.has("hook") || a.kind != kindPattern || a.selName() != "my_song_beat_a" && a.selName() != "my_song_melody_a" {
		t.Fatalf("merged: open %v, song %v, kept %v, on %q:\n%s", a.files.open, s.songs.has("my_song"), s.pats.has("hook"), a.selName(), out.String())
	}
}

// TestNoFileButATestNamesTheHarness: audio's analysis is the tests' alone, so no
// file of the repository but a test's names audio.RipTestHarness, and a rip a
// person runs hears through its models or refuses.
func TestNoFileButATestNamesTheHarness(t *testing.T) {
	fset := token.NewFileSet()
	files := 0
	err := filepath.WalkDir(".", func(path string, d fs.DirEntry, err error) error {
		switch {
		case err != nil:
			return err
		case d.IsDir() && path != "." && (strings.HasPrefix(d.Name(), ".") || d.Name() == "testdata"):
			return filepath.SkipDir
		case d.IsDir() || !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go"):
			return nil
		}
		f, err := parser.ParseFile(fset, path, nil, 0)
		if err != nil {
			return err
		}
		files++
		ast.Inspect(f, func(n ast.Node) bool {
			if id, ok := n.(*ast.Ident); ok && id.Name == "RipTestHarness" {
				t.Errorf("%s names the tests' harness", fset.Position(id.Pos()))
			}
			return true
		})
		return nil
	})
	if err != nil || files == 0 {
		t.Fatalf("read %d files: %v", files, err)
	}
}

// TestARipWithNoModelsIsRefused: a session no model loaded in, as a person runs
// it, rips nothing: rip, live and fits refuse naming the file a root needs,
// tune without truth refuses, and bench, which grades the models, refuses too.
func TestARipWithNoModelsIsRefused(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	s.harness = nil
	loops, err := s.corpus(tuneOptions{loops: 1, bars: 2, seed: 7, steady: true})
	if err != nil {
		t.Fatal(err)
	}
	wav := filepath.Join(t.TempDir(), "loop.wav")
	writeWAV(t, wav, loops[0].audio)
	for _, c := range []struct{ line, says string }{
		{"rip " + wav + " loop", errNoModels.Error()},
		{"live " + wav + " heard", errNoModels.Error()},
		{"tune 1", "tune needs truth <list>"},
		{"bench 1 2", errNoModels.Error()},
		{"fits " + t.TempDir() + " from " + t.TempDir(), errNoModels.Error()},
	} {
		if err := Execute(s, c.line); err == nil || !strings.Contains(err.Error(), c.says) {
			t.Errorf("%s with no model: %v, want %q", c.line, err, c.says)
		}
	}
	if len(s.rips) != 0 {
		t.Errorf("a rip kept with no model: %v", slices.Collect(maps.Keys(s.rips)))
	}
}

// piecesEar gives the frames it holds, and says it gives every head or none
type piecesEar struct {
	f      *audio.RipFrames
	pieces bool
}

func (e piecesEar) Hear([]float64, int, audio.RipParams) (*audio.RipFrames, error) { return e.f, nil }

func (e piecesEar) Gives(string) bool { return e.pieces }

// TestKeptFramesThatLackThePiecesAreHeardAgain: frames a file keeps with no
// kit's pieces are read for a front end that gives none; for one that gives
// them the recording is heard again and kept whole, and read from then on; so are
// frames that hold the pieces and not which cymbal, or both and no clap
func TestKeptFramesThatLackThePiecesAreHeardAgain(t *testing.T) {
	file := filepath.Join(t.TempDir(), "take-ear.frames")
	kept := &audio.RipFrames{Flux: []float64{0.1, 0.2}}
	if err := writeFrames(file, kept); err != nil {
		t.Fatal(err)
	}
	heard := &audio.RipFrames{Flux: []float64{0.3, 0.4}}
	for k := range heard.Pieces {
		heard.Pieces[k] = []float64{0.5, 0.6}
	}
	for k := range heard.Cymbals {
		heard.Cymbals[k] = []float64{0.7, 0.8}
	}
	heard.Clap = []float64{0.9, 0.1}
	for _, some := range []*audio.RipFrames{{Pieces: heard.Pieces}, {Pieces: heard.Pieces, Cymbals: heard.Cymbals}} {
		if !lacksPieces(some, piecesEar{heard, true}) || lacksPieces(some, piecesEar{heard, false}) || lacksPieces(heard, piecesEar{heard, true}) {
			t.Error("frames that hold the pieces and not which cymbal, or no clap, are read for a front end that gives them all, or whole ones heard again")
		}
	}
	x := make([]float64, 2*audio.RipHop)
	for i := range x {
		x[i] = 0.3 * math.Sin(float64(i)*2*math.Pi*220/audio.RipRate)
	}
	for i, c := range []struct {
		pieces, read bool
		want         *audio.RipFrames
	}{{false, true, kept}, {true, false, heard}, {true, true, heard}} {
		h := &heardOnce{fe: piecesEar{heard, c.pieces}, file: file}
		f, err := h.Hear(x, audio.RipRate, audio.DefaultRipParams())
		if err != nil {
			t.Fatal(err)
		}
		if h.read != c.read || !slices.Equal(f.Flux, c.want.Flux) || !reflect.DeepEqual(f.Pieces, c.want.Pieces) || !reflect.DeepEqual(f.Cymbals, c.want.Cymbals) || !slices.Equal(f.Clap, c.want.Clap) {
			t.Errorf("%d, a front end giving the pieces %v: read from the file %v, frames %+v; want %v, %+v", i, c.pieces, h.read, f, c.read, c.want)
		}
		if err := h.keep(); err != nil {
			t.Fatal(err)
		}
	}
}

// hearCount counts what a front end hears
type hearCount struct {
	audio.RipFrontEnd
	n atomic.Int32
}

func (h *hearCount) Hear(x []float64, rate int, p audio.RipParams) (*audio.RipFrames, error) {
	h.n.Add(1)
	return h.RipFrontEnd.Hear(x, rate, p)
}

// TestTuneTruthSearchesTheModelsThresholds: tune truth refuses with no model
// loaded; with one, it hears each recording its list names once, searches the
// thresholds the model's decoders read, the rest held, from a pool near the
// start, says the F1 before and after of a line that names no condition under
// its recording's name, and writes parameters that score at least the start's.
func TestTuneTruthSearchesTheModelsThresholds(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	dir := t.TempDir()
	list := filepath.Join(dir, "truths.txt")
	runOrFatal(t, s, &out, fmt.Sprintf(`
! tune truth %s
! tune 4 truth
! tune 4 2 2 truth %s
! tune 1 truth %s
! tune truth %s guard 2
! tune truth %s frames
! tune truth %s hold 2000
! tune truth %s weigh ends,tempo
`, list, list, list, list, list, list, list))
	if !strings.Contains(out.String(), "no "+frameFile+" is loaded") || !strings.Contains(out.String(), `weigh "tempo": want readings among ends, loudness, parts, key, chords`) || !strings.Contains(out.String(), `hold "2000": want 0 to 1024`) {
		t.Errorf("no refusal for want of a model, of a reading weigh does not know, or of a hold past its range:\n%s", out.String())
	}
	// an arranged loop, its notes a MIDI truth
	const bars = 2
	loops, err := s.corpus(tuneOptions{loops: 1, bars: bars, seed: 1, steady: true})
	if err != nil {
		t.Fatal(err)
	}
	l := loops[0]
	notes := l.label.notes()
	var mid bytes.Buffer
	if err := audio.WriteMIDI(&mid, notes, nil, nil, l.bpm, l.meter); err != nil {
		t.Fatal(err)
	}
	writeWAV(t, filepath.Join(dir, "loop.wav"), l.audio)
	writeFile(t, filepath.Join(dir, "loop.mid"), mid.String())
	writeFile(t, list, "loop.wav\tloop.mid\n")
	// a model too small to hear well, from a start that takes a strike whose
	// pitch hardly sounds: a pool of eight near it betters it for every seed of
	// sixteen tried, where one of four wrote nothing for four
	cfg := ripmodels.FrameSpec()
	cfg.Dim, cfg.Heads, cfg.Layers, cfg.FFN = 8, 2, 1, 8
	m, err := transformer.NewRandom(cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	fe, err := ripmodels.New(m)
	if err != nil {
		t.Fatal(err)
	}
	ear := &hearCount{RipFrontEnd: fe}
	s.rip.StrikeHold = 0.3
	start, file := s.rip, filepath.Join(dir, "rip.toml")
	if err := s.tuneTruth(tuneOptions{generations: 1, pool: 8, seed: 1, hold: 2}, list, file, ear); err != nil {
		t.Fatalf("tune truth: %v\n%s", err, out.String())
	}
	if n := ear.n.Load(); n != 1 {
		t.Errorf("the recording heard %d times, want once", n)
	}
	if !strings.Contains(out.String(), "generation 1: best") || !strings.Contains(out.String(), "loop.wav: F1 ") {
		t.Errorf("no last generation, or no F1 before and after:\n%s", out.String())
	}
	data, err := os.ReadFile(file)
	if err != nil {
		t.Fatalf("nothing written over a start that takes every strike:\n%s", out.String())
	}
	p, err := audio.LoadRipParams(data)
	if err != nil || p != s.rip {
		t.Fatalf("wrote %+v (%v); the session listens with %+v", p, err, s.rip)
	}
	held := start
	for _, at := range modelGenes {
		*at(&held) = *at(&p)
	}
	if p != held {
		t.Errorf("a parameter the model's decoders do not read moved: %+v, from %+v", p, start)
	}
	takes, _, err := readTruthList(list, fe, "", "")
	if err != nil {
		t.Fatal(err)
	}
	snd, err := takes[0].sound()
	if err != nil {
		t.Fatal(err)
	}
	was, err := takes[0].count(snd, start, s.lead)
	if err != nil {
		t.Fatal(err)
	}
	now, err := takes[0].count(snd, p, s.lead)
	if err != nil {
		t.Fatal(err)
	}
	if now.notes.f1() < was.notes.f1() {
		t.Errorf("the written parameters score %.3f, the start %.3f:\n%s", now.notes.f1(), was.notes.f1(), out.String())
	}
}

// truthFixture is a rendered loop as loop.wav in a new folder and a model too
// small to hear well, with the notes its rip of that file holds under p: the
// corpus's second loop, or with holds the first from it whose file holds, of
// eight at tempos whose two bars a rip reads; none holding is no fixture
func truthFixture(t *testing.T, s *Session, seed uint64, holds func(x []float64, rate int, fe *ripmodels.FrontEnd) bool) (dir string, fe *ripmodels.FrontEnd, heard func(audio.RipParams) []audio.RipNote, write func(name string, notes []audio.RipNote)) {
	t.Helper()
	cfg := ripmodels.FrameSpec()
	cfg.Dim, cfg.Heads, cfg.Layers, cfg.FFN = 8, 2, 1, 8
	m, err := transformer.NewRandom(cfg, seed)
	if err != nil {
		t.Fatal(err)
	}
	if fe, err = ripmodels.New(m); err != nil {
		t.Fatal(err)
	}
	dir = t.TempDir()
	var x []float64
	var rate, bpm int
	found := fmt.Errorf("found")
	err = s.eachLoop(tuneOptions{loops: 8, bars: 2, seed: 2, tempos: []int{112}, steady: true, skip: func(i int) bool { return i == 0 }}, func(_ int, l tuneLoop) error {
		var wav bytes.Buffer
		if werr := audio.WriteWAV(&wav, l.audio); werr != nil {
			return werr
		}
		writeFile(t, filepath.Join(dir, "loop.wav"), wav.String())
		var rerr error
		if x, rate, rerr = audio.ReadWAV(bytes.NewReader(wav.Bytes())); rerr != nil {
			return rerr
		}
		if bpm = l.bpm; holds == nil || holds(x, rate, fe) {
			return found
		}
		return nil
	})
	if err != found {
		t.Fatalf("none of the corpus's loops 1 to 7 holds what the test needs (%v): no fixture", err)
	}
	heard = func(p audio.RipParams) []audio.RipNote {
		t.Helper()
		r, err := audio.Ripper{Params: p, FrontEnd: fe, Lead: s.lead}.Samples(x, rate)
		if err != nil {
			t.Fatal(err)
		}
		return r.Notes
	}
	write = func(name string, notes []audio.RipNote) {
		t.Helper()
		var b bytes.Buffer
		if err := audio.WriteMIDI(&b, notes, nil, nil, bpm, audio.Meter{}); err != nil {
			t.Fatal(err)
		}
		writeFile(t, filepath.Join(dir, name), b.String())
	}
	return dir, fe, heard, write
}

// TestTuneTruthRefusesASetThatCostsACondition: a set that raises the mean of the
// conditions' F1 by taking more than the guard from one of them scores as
// refused, and a search whose every gain costs that condition says the sets it
// refused and writes nothing.
func TestTuneTruthRefusesASetThatCostsACondition(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	dir, fe, heard, write := truthFixture(t, s, 1, nil)
	// sure is what the start hears and soft what a lower bar hears beyond it, so
	// a soft note is gained only as one sure never had
	s.rip.Strike = 0.7
	lower := s.rip
	lower.Strike = 0.6
	sure := heard(s.rip)
	soft := audio.MatchNotes(heard(lower), sure, true).All.OnlyA
	if len(sure) == 0 || len(soft) == 0 {
		t.Fatalf("the start hears %d note(s) and a lower bar %d more: no fixture", len(sure), len(soft))
	}
	write("sure.mid", sure)
	write("soft.mid", soft)
	list, file := filepath.Join(dir, "truths.txt"), filepath.Join(dir, "rip.toml")
	writeFile(t, list, "loop.wav\tsure.mid\tsure\ttimed\nloop.wav\tsoft.mid\tsoft\ttimed\n")
	takes, conds, err := readTruthList(list, fe, "", "")
	if err != nil {
		t.Fatal(err)
	}
	const guard = 0.01
	given, err := conditionCounts(context.Background(), takes, len(conds), s.rip, s.lead)
	if err != nil {
		t.Fatal(err)
	}
	low, err := conditionCounts(context.Background(), takes, len(conds), lower, s.lead)
	if err != nil {
		t.Fatal(err)
	}
	before, costly := scores(given, given, nil), scores(low, given, nil)
	if before[0] != 1 || guarded(costly, before, 1) <= guarded(before, before, 1) || before[0]-costly[0] <= guard {
		t.Fatalf("the lower bar scores %.3f from %.3f: want a gain of the mean that costs sure over %g", costly, before, guard)
	}
	if got := guarded(costly, before, guard); got >= 0 {
		t.Errorf("a set that takes %.3f from sure scores %.3f, want it refused", before[0]-costly[0], got)
	}
	if err := s.tuneTruth(tuneOptions{generations: 1, pool: 4, seed: 1, guard: guard, hold: 2}, list, file, fe); err != nil {
		t.Fatalf("tune truth: %v\n%s", err, out.String())
	}
	for _, want := range []string{" refused\n", "sure: F1 1.000 before, 1.000 after\n", "soft: F1 0.000 before, 0.000 after\n", "nothing beat the current parameters"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("no %q from a search whose gains all cost sure:\n%s", want, out.String())
		}
	}
	if _, err := os.Stat(file); err == nil {
		t.Errorf("a set was written past the guard:\n%s", out.String())
	}
}

// TestAReadingScoresTheCurrentParametersAndWritesNoSet: tune truth over no
// generations searches nothing where a lower bar would score more: it says each
// condition's F1 under the current parameters before and after alike, and their
// score as a search scores its start, and writes no set.
func TestAReadingScoresTheCurrentParametersAndWritesNoSet(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	dir, fe, heard, write := truthFixture(t, s, 1, nil)
	s.rip.Strike = 0.7
	lower := s.rip
	lower.Strike = 0.6
	write("loop.mid", heard(lower))
	list := filepath.Join(dir, "truths.txt")
	writeFile(t, list, "loop.wav\tloop.mid\t\ttimed\n")
	takes, conds, err := readTruthList(list, fe, "", "")
	if err != nil {
		t.Fatal(err)
	}
	given, err := conditionCounts(context.Background(), takes, len(conds), s.rip, s.lead)
	if err != nil {
		t.Fatal(err)
	}
	f1, before := given[0].notes.f1(), scores(given, given, nil)
	if f1 >= 1 {
		t.Fatalf("the current bar hears every note a lower one does (F1 %.3f): no fixture", f1)
	}
	start := s.rip
	s.frontEnd, s.files.ripTarget = fe, filepath.Join(dir, ripFile)
	runOrFatal(t, s, &out, fmt.Sprintf("tune 2 0 truth %s\n", list))
	said := out.String()
	for _, want := range []string{fmt.Sprintf("loop.wav: F1 %.3f before, %.3f after\n", f1, f1), fmt.Sprintf("the current parameters score %.3f; no set is searched or written\n", guarded(before, before, 0.01))} {
		if !strings.Contains(said, want) {
			t.Errorf("no %q:\n%s", want, said)
		}
	}
	if strings.Contains(said, "generation ") || strings.Contains(said, "the genes free") {
		t.Errorf("a reading searched:\n%s", said)
	}
	if _, err := os.Stat(s.files.ripTarget); err == nil || s.rip != start {
		t.Errorf("a reading wrote a set or listens with another: %+v, from %+v", s.rip, start)
	}
}

// TestAReadingJoinsTheScoresOnlyWhenWeighed: a condition's scores are its F1s
// and bars until weigh names a reading, which then joins them where the
// condition's labels state it, and only there, a rip that matched none of
// their notes scoring it nothing
func TestAReadingJoinsTheScoresOnlyWhenWeighed(t *testing.T) {
	said := truthCount{notes: noteCount{8, 10, 9}, ends: audio.EndReading{Given: 8, Right: 6}, parts: audio.PartReading{Given: 8, InPart: 8, OnLine: 4}, stated: statedCount{ends: 10, parts: 10}}
	bare, unheard := truthCount{notes: noteCount{5, 10, 6}}, truthCount{notes: noteCount{0, 10, 0}, stated: statedCount{ends: 10}}
	counts := []truthCount{said, bare, unheard}
	if got, want := scores(counts, counts, nil), []float64{said.notes.f1(), bare.notes.f1(), 0}; !slices.Equal(got, want) {
		t.Errorf("unweighed, the scores are %v, want the F1s %v", got, want)
	}
	got, want := scores(counts, counts, []string{"chords", "parts", "ends"}), []float64{said.notes.f1(), 0.75, 2. / 3, bare.notes.f1(), 0, 0}
	same := len(got) == len(want)
	for i := range got {
		same = same && math.Abs(got[i]-want[i]) < 1e-9
	}
	if !same {
		t.Errorf("weighing chords, parts and ends, the scores are %v, want %v: ends and parts where given, in the table's order", got, want)
	}
}

// analysisEar hears through the package's own analysis, which hears a rendered
// loop's drums and bars where a test's small model hears neither
type analysisEar struct{}

func (analysisEar) Hear(x []float64, rate int, p audio.RipParams) (*audio.RipFrames, error) {
	return audio.Ripper{Params: p, FrontEnd: audio.RipTestHarness()}.Hear(x, rate)
}

// crescendoTruth is loop.wav in a new folder, four bars of a bass line over a
// beat whose strokes grow evenly louder, and a list of it against a label of its
// rip's own notes, hits and beats, which scores one on each; s's onset_min is
// then the range's top, from which every near step down hears more of the hits
func crescendoTruth(t *testing.T, s *Session) (list string, r *audio.Rip, lab corpusLoop) {
	t.Helper()
	// each lane's first stroke at 0.3 of its last: its hits stand at every
	// strength under the loudest, and none rising from the silence before the
	// loop outweighs the rest
	const bars, steps = 4, 16
	beat := &audio.Pattern{Name: "crescendo", Steps: bars * steps, Role: audio.RoleRhythm}
	for _, d := range []struct {
		instr       audio.InstrumentType
		every, from int
		top         float64
	}{{audio.InstrKick, 8, 0, 1}, {audio.InstrSnare, 8, 4, 1}, {audio.InstrHihat, 2, 0, 0.8}} {
		tr, n := audio.Track{Instr: d.instr}, (bars*steps-d.from+d.every-1)/d.every
		for k := range n {
			tr.Events = append(tr.Events, audio.Step{Pos: d.from + k*d.every, Vel: d.top * (0.3 + 0.7*float64(k)/float64(n-1))})
		}
		beat.Tracks = append(beat.Tracks, tr)
	}
	halves := &audio.Pattern{Name: "halves", Steps: bars * steps, Role: audio.RoleBass, Tracks: []audio.Track{{Instr: audio.InstrBass}}}
	for k := range 2 * bars {
		halves.Tracks[0].Events = append(halves.Tracks[0].Events, audio.Step{Pos: 8 * k, Vel: 0.8, Deg: 4 * (k % 2), Dur: 8})
	}
	var slots [audio.MusicSlots]audio.PatternID
	for slot, p := range []*audio.Pattern{beat, nil, nil, halves} {
		if p != nil {
			id, err := s.eng.DefinePattern(p)
			if err != nil {
				t.Fatal(err)
			}
			slots[slot] = id
		}
	}
	x, err := s.eng.RenderMusic(slots, 120, audio.Meter{}, bars, audio.DefaultRootNote, audio.ScalePhrygian, nil, 1)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	var wav bytes.Buffer
	if err := audio.WriteWAV(&wav, x); err != nil {
		t.Fatal(err)
	}
	writeFile(t, filepath.Join(dir, "loop.wav"), wav.String())
	x, rate, err := audio.ReadWAV(bytes.NewReader(wav.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	r, err = audio.Ripper{Params: s.rip, FrontEnd: audio.RipTestHarness(), Lead: s.lead}.Samples(x, rate)
	if err != nil || len(r.Notes) == 0 || len(r.Hits()) == 0 || len(r.Bars) < 2 {
		t.Fatalf("the start's rip: %v, %d notes, %d hits, %d bars: no fixture", err, len(r.Notes), len(r.Hits()), len(r.Bars))
	}
	frame := func(sec float64) int { return int(math.Round(sec / audio.RipFrameSec)) }
	lab = corpusLoop{BPM: r.BPM, Bars: len(r.Bars)}
	for _, n := range r.Notes {
		lab.Events = append(lab.Events, corpusEvent{Frame: frame(n.Start), End: frame(n.End), Drum: -1, MIDI: n.MIDI, Vel: n.Vel})
	}
	for _, h := range r.Hits() {
		lab.Events = append(lab.Events, corpusEvent{Frame: frame(h.Start), Drum: int(h.Drum), Vel: h.Vel})
	}
	for i, b := range r.Beats {
		if lab.Beats = append(lab.Beats, frame(b)); i%r.Meter.Beats() == 0 {
			lab.Downbeats = append(lab.Downbeats, frame(b))
		}
	}
	if err := writeJSON(filepath.Join(dir, "loop.json"), lab); err != nil {
		t.Fatal(err)
	}
	list = filepath.Join(dir, "truths.txt")
	writeFile(t, list, "loop.wav\tloop.json\tloop\ttimed\n")
	takes, _, err := readTruthList(list, analysisEar{}, "", "")
	if err != nil {
		t.Fatal(err)
	}
	snd, err := takes[0].sound()
	if err != nil {
		t.Fatal(err)
	}
	if c, err := takes[0].count(snd, s.rip, s.lead); err != nil || c.notes.f1() != 1 || c.drums.f1() != 1 || c.bars() != 1 {
		t.Fatalf("a label of the rip's own notes, hits and beats counts %+v (%v), want one on each", c, err)
	}
	// a start whose drums' bar is the range's top: every move of it hears more of
	// the hits, as a step of a near search under it does
	s.rip.OnsetMin = 0.9
	start, under := s.rip, s.rip
	under.OnsetMin -= nearStep * (start.OnsetMin - audio.RipGeneRanges()[geneOf(drumGenes[0])][0])
	heard := func(p audio.RipParams) int {
		c, err := takes[0].count(snd, p, s.lead)
		if err != nil {
			t.Fatal(err)
		}
		return c.drums.hits
	}
	if top, below := heard(start), heard(under); below <= top {
		t.Fatalf("onset_min %.2f hears %d of %d hits and %.2f under it %d: no fixture", start.OnsetMin, top, len(r.Hits()), under.OnsetMin, below)
	}
	return list, r, lab
}

// TestTuneTruthScoresDrumsAndBarsWhereATruthGivesThem: a label gives its loop's
// hits and the bars it lists beside its notes; one written from a rip's own
// scores one on each, tune truth says the three apart and searches the drums'
// and the bars' genes, and those no score of so short a loop sees are written
// as the start's
func TestTuneTruthScoresDrumsAndBarsWhereATruthGivesThem(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	list, r, lab := crescendoTruth(t, s)
	start, file := s.rip, filepath.Join(filepath.Dir(list), "rip.toml")
	if err := s.tuneTruth(tuneOptions{generations: 2, pool: 8, seed: 1, hold: 2}, list, file, analysisEar{}); err != nil {
		t.Fatalf("tune truth: %v\n%s", err, out.String())
	}
	for _, want := range []string{"loop: F1 ", "loop: drums F1 ", "loop: bars ", fmt.Sprintf("%d hit(s), %d bar line(s) and %d beat(s) given", len(r.Hits()), len(lab.Downbeats), len(lab.Beats)),
		"loop: ends 1.000 before, ", "loop: loudness 1.000 before, ", "loop: drums' loudness 1.000 before, ", "loop: no parts, key, chords given\n"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("no %q in what tune truth says of a label:\n%s", want, out.String())
		}
	}
	data, err := os.ReadFile(file)
	if err != nil {
		t.Fatalf("nothing written over a start that hears few of the hits:\n%s", out.String())
	}
	p, err := audio.LoadRipParams(data)
	if err != nil || p.OnsetMin >= start.OnsetMin || p.RepeatMargin != start.RepeatMargin || p.NearMargin != start.NearMargin || p.NearRepeat != start.NearRepeat {
		t.Errorf("wrote %+v (%v): want onset_min under the start's, and the margins of how a reading repeats, read of no four bars, the start's %+v", p, err, start)
	}
}

// TestTuneTruthMovesOnlyTheGenesItIsTold: genes names the genes tune truth may
// move, as rip.toml names them or a part for its own, and refuses a name it does
// not know with those it knows; told the notes a search holds the drums' bar that
// one told onset_min moves, and told every part it is the untold search, each
// saying the genes free and then those moved, from and to.
func TestTuneTruthMovesOnlyTheGenesItIsTold(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, "! tune truth truths.txt genes strike,kick_share\n")
	for _, want := range []string{`genes "kick_share": want parts or their genes`, "notes (strike, strike_low, ", "drums (onset_min, struck), bars (tempo_prior, "} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("no %q refusing a gene tune truth does not search:\n%s", want, out.String())
		}
	}
	list, _, _ := crescendoTruth(t, s)
	start, file, all := s.rip, filepath.Join(filepath.Dir(list), "rip.toml"), slices.Concat(modelGenes, drumGenes, barGenes)
	// search is what tune truth told genes says from the start, and the set it
	// ends with, which moved none but the free genes and whose moves end what it said
	search := func(genes string, free ...func(*audio.RipParams) *float64) (string, audio.RipParams) {
		t.Helper()
		s.rip = start
		out.Reset()
		os.Remove(file)
		o := tuneOptions{generations: 1, pool: 4, seed: 1, hold: 2}
		if genes != "" {
			var err error
			if o.genes, err = parseGenes(genes); err != nil {
				t.Fatal(err)
			}
		}
		if err := s.tuneTruth(o, list, file, analysisEar{}); err != nil {
			t.Fatalf("tune truth told %q: %v\n%s", genes, err, out.String())
		}
		held := s.rip
		for _, at := range free {
			*at(&held) = *at(&start)
		}
		if held != start {
			t.Errorf("told %q, the search moved another gene: %+v from %+v", genes, s.rip, start)
		}
		var moved []string
		for _, part := range geneParts {
			for k, g := range part.names() {
				if from, to := fmt.Sprint(*part.genes[k](&start)), fmt.Sprint(*part.genes[k](&s.rip)); from != to {
					moved = append(moved, fmt.Sprintf("%s moved from %s to %s\n", g, from, to))
				}
			}
		}
		if _, last, _ := strings.Cut(out.String(), "rip listens with it from now on\n"); last != strings.Join(moved, "") {
			t.Errorf("told %q, the search ends %q, want %q", genes, last, moved)
		}
		return out.String(), s.rip
	}
	freed := func(said, parts string) bool {
		return strings.Contains(said, "the genes free: "+parts+"; the rest held at the current parameters\n")
	}
	margin := start.JointMargin
	start.JointMargin = 12 // held out of its range, and kept to the bit
	notes, _ := search("notes", modelGenes...)
	drums, p := search("strike,onset_min", modelGenes[0], drumGenes[0])
	start.JointMargin = margin
	if !freed(notes, "notes") || !freed(drums, "strike, onset_min") || p.OnsetMin >= start.OnsetMin {
		t.Errorf("told the notes and then strike and onset_min, want each said free and onset_min moved under the start's %g by the second:\n%s\n%s", start.OnsetMin, notes, drums)
	}
	untold, _ := search("", all...)
	if told, _ := search("bars,drums,notes", all...); told != untold || !freed(untold, "notes, onset_min, bars") {
		t.Errorf("untold, want every part free, the search told them all:\n%s\n%s", untold, told)
	}
}

// builtHeads hears through the analysis with a beat and a downbeat head written
// by hand: each mark on its frame and a frame either side, 0.01 elsewhere
type builtHeads struct{ beat, down map[int]float64 }

func (h builtHeads) Hear(x []float64, rate int, p audio.RipParams) (*audio.RipFrames, error) {
	f, err := audio.Ripper{Params: p, FrontEnd: audio.RipTestHarness()}.Hear(x, rate)
	if err != nil {
		return nil, err
	}
	n := len(f.Flux)
	f.Beat, f.Downbeat = slices.Repeat([]float64{0.01}, n), slices.Repeat([]float64{0.01}, n)
	for head, marks := range map[*[]float64]map[int]float64{&f.Beat: h.beat, &f.Downbeat: h.down} {
		for at, v := range marks {
			for k := max(at-1, 0); k <= at+1 && k < n; k++ {
				(*head)[k] = max((*head)[k], v)
			}
		}
	}
	return f, nil
}

// TestTuneTruthsBarsCountTheBeats: four bars of 12/8 against a label of their
// eighths and lines, heard with every twelfth eighth marked a line, read 12/8 and
// score in full where the beat head marks the eighths; where it marks the dotted
// quarters alone they read 4/4 over them, every line on a downbeat of a bar the
// label's length, and score the beats a third.
func TestTuneTruthsBarsCountTheBeats(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	const bars, bpm = 4, 96
	twelve := audio.Meter{Num: 12, Den: 8}
	tracks := []audio.Track{{Instr: audio.InstrKick, Events: []audio.Step{{Pos: 0, Vel: 1}, {Pos: 12, Vel: 0.8}}},
		{Instr: audio.InstrSnare, Events: []audio.Step{{Pos: 6, Vel: 0.9}, {Pos: 18, Vel: 0.9}}}, {Instr: audio.InstrHihat}}
	for pos := 0; pos < twelve.Steps(); pos += 2 {
		tracks[2].Events = append(tracks[2].Events, audio.Step{Pos: pos, Vel: 0.5})
	}
	id, err := s.eng.DefinePattern(&audio.Pattern{Name: "twelve", Steps: twelve.Steps(), Meter: twelve, Role: audio.RoleRhythm, Tracks: tracks})
	if err != nil {
		t.Fatal(err)
	}
	x, err := s.eng.RenderMusic([audio.MusicSlots]audio.PatternID{id}, bpm, twelve, bars, audio.DefaultRootNote, audio.ScalePhrygian, nil, 1)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	var wav bytes.Buffer
	if err := audio.WriteWAV(&wav, x); err != nil {
		t.Fatal(err)
	}
	writeFile(t, filepath.Join(dir, "loop.wav"), wav.String())
	lab := corpusLoop{BPM: bpm, Bars: bars, Meter: twelve.Doc()}
	eighths, dotted, lines := map[int]float64{}, map[int]float64{}, map[int]float64{}
	for i := 0; i <= 12*bars; i++ {
		f := int(math.Round(float64(i) * 30 / bpm / audio.RipFrameSec))
		lab.Beats, eighths[f] = append(lab.Beats, f), 0.45
		if i%3 == 0 {
			eighths[f], dotted[f] = 0.98, 0.98
		}
		if i%12 == 0 {
			lab.Downbeats, lines[f] = append(lab.Downbeats, f), 0.98
		}
	}
	if err := writeJSON(filepath.Join(dir, "loop.json"), lab); err != nil {
		t.Fatal(err)
	}
	list := filepath.Join(dir, "truths.txt")
	writeFile(t, list, "loop.wav\tloop.json\tloop\ttimed\n")
	x, rate, err := audio.ReadWAV(bytes.NewReader(wav.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name  string
		beat  map[int]float64
		want  audio.Meter
		beats float64
	}{{"the eighths", eighths, twelve, 1}, {"the dotted quarters", dotted, audio.Meter{}, 1. / 3}} {
		ear := builtHeads{c.beat, lines}
		r, err := audio.Ripper{Params: s.rip, FrontEnd: ear, Lead: s.lead}.Samples(x, rate)
		if err != nil {
			t.Fatal(err)
		}
		takes, _, err := readTruthList(list, ear, "", "")
		if err != nil {
			t.Fatal(err)
		}
		snd, err := takes[0].sound()
		if err != nil {
			t.Fatal(err)
		}
		n, err := takes[0].count(snd, s.rip, s.lead)
		l, b := n.shares()
		if err != nil || r.Meter != c.want || l != 1 || math.Abs(b-c.beats) > 0.05 || n.bars() != (l+b)/2 {
			t.Errorf("a beat head on %s: %s at %d, downbeats on a line %.3f, beats on a beat %.3f, bars %.3f (%v); want %s, every line, %.2f of the beats", c.name, r.Meter, r.BPM, l, b, n.bars(), err, c.want, c.beats)
		}
	}
}

// TestATruthNamesAKitsPiecesByTheirKeys: a truth's strikes read by a kit's five
// drums name a tom, a hat and a cymbal by their keys, keep another key's line and
// leave out a strike of neither; a rip read against three lines has its cymbals
// on the hihat's and no tom
func TestATruthNamesAKitsPiecesByTheirKeys(t *testing.T) {
	strikes := []audio.RipHit{{Start: 1, Drum: audio.InstrKick, Key: 36}, {Start: 2, Drum: audio.InstrSnare, Key: 37},
		{Start: 3, Drum: audio.InstrHihat, Key: 51}, {Start: 4, Drum: -1, Key: 43}, {Start: 5, Drum: audio.InstrHihat, Key: 44},
		{Start: 6, Drum: -1, Key: 49}, {Start: 7, Drum: -1, Key: 39}}
	var got []audio.InstrumentType
	for _, h := range byPiece(strikes) {
		got = append(got, h.Drum)
	}
	if want := []audio.InstrumentType{audio.InstrKick, audio.InstrSnare, audio.InstrRide, audio.InstrTom, audio.InstrHihat, audio.InstrRide}; !slices.Equal(got, want) {
		t.Errorf("read by five drums as %v, want %v", got, want)
	}
	got = got[:0]
	for _, h := range onLines([]audio.RipHit{{Drum: audio.InstrTom}, {Drum: audio.InstrRide}, {Drum: audio.InstrKick}}) {
		got = append(got, h.Drum)
	}
	if want := []audio.InstrumentType{audio.InstrHihat, audio.InstrKick}; !slices.Equal(got, want) {
		t.Errorf("on three lines %v, want %v", got, want)
	}
}

// TestACountTellsTheCymbalsApart: against a truth that names its keys a crash heard
// as one is the crash's, one heard as a ride a ride too many and a crash missed, a
// ride's bell heard as a ride a ride found; every one a cymbal found all the same
func TestACountTellsTheCymbalsApart(t *testing.T) {
	given := []audio.RipHit{{Start: 1, Drum: countedCymbal, Key: 49}, {Start: 2, Drum: countedCymbal, Key: 57}, {Start: 3, Drum: countedCymbal, Key: 51}, {Start: 4, Drum: countedCymbal, Key: 53}, {Start: 5, Drum: audio.InstrKick, Key: 36}}
	heard := []audio.RipHit{{Start: 1, Drum: audio.InstrCrash}, {Start: 2, Drum: audio.InstrRide}, {Start: 3, Drum: audio.InstrRide}, {Start: 4, Drum: audio.InstrRide}, {Start: 5, Drum: audio.InstrKick}}
	apart := audio.MatchHits(eachCymbal(heard), eachCymbal(given), 0.05, true)
	var by [audio.DrumCount]noteCount
	for d := range cymbalKeys {
		l := apart.Drums[d]
		by[d] = noteCount{l.Matched, l.B, l.A}
	}
	if got, want := drumFigures(by, audio.InstrumentName), "crash 0.667 of 2 (1 found, 0 false), ride 0.800 of 2 (2 found, 1 false)"; got != want {
		t.Errorf("by cymbal %s, want %s", got, want)
	}
	if given[0].Drum != countedCymbal {
		t.Error("the truth's own hits were changed")
	}
	if l := audio.MatchHits(oneCymbal(heard), given, 0.05, true).Drums[countedCymbal]; l.Matched != 4 {
		t.Errorf("%d cymbals found as cymbals, want 4", l.Matched)
	}
}

// TestACountReadsAClapApart: a clap given and heard as one is found, one heard where
// none is given false, and one heard as a snare, a kick and a snare, or nothing is
// missed and said as what it is written; a snare that answers one given is no clap
// written so, a clap its label leaves open neither found nor false, and the drums'
// own count holds no clap
func TestACountReadsAClapApart(t *testing.T) {
	strike := func(at float64, d audio.InstrumentType, key int) audio.RipHit {
		return audio.RipHit{Start: at, Drum: d, Key: key}
	}
	given := []audio.RipHit{strike(1, -1, 39), strike(2, -1, 39), strike(3, -1, 39), strike(4, -1, 39), strike(5, -1, 39), strike(5, audio.InstrSnare, 38), strike(6, -1, 56)}
	r := &audio.Rip{Drums: []audio.RipHit{strike(1.01, audio.InstrClap, 0), strike(2, audio.InstrSnare, 0), strike(3, audio.InstrKick, 0), strike(3, audio.InstrSnare, 0),
		strike(5, audio.InstrSnare, 0), strike(7, audio.InstrClap, 0), strike(8, audio.InstrClap, 0)}}
	open := &openTruth{strikes: []audio.RipHit{strike(8, -1, 39)}}
	heard := slices.DeleteFunc(oneCymbal(r.Hits()), isClap)
	hg := audio.MatchHits(heard, byPiece(given), 0.05, true)
	c := countClaps(r, given, open, hg, 0.05)
	if got, want := c.plus(c).words(), "clap 0.286 of 10 (2 found, 2 false), written as kick 2, snare 4"; got != want {
		t.Errorf("by clap %q, want %q", got, want)
	}
	if got := countClaps(&audio.Rip{Drums: heard}, []audio.RipHit{strike(5, audio.InstrSnare, 38)}, nil, hg, 0.05).words(); got != "" {
		t.Errorf("no clap given and none heard says %q", got)
	}
	var drums [audio.DrumCount]noteCount
	for d, l := range hg.Drums {
		drums[d] = noteCount{l.Matched, l.B, l.A}
	}
	if got, want := drumFigures(drums, countedName), "kick 0.000 of 0 (0 found, 1 false), snare 0.500 of 1 (1 found, 2 false)"; got != want {
		t.Errorf("by drum %q, want %q", got, want)
	}
}

// TestAKitsPieceKeysAreTheTrainers: the keys a truth names a kit's pieces, each
// cymbal and a clap by are the trainer's PIECES, CYMBALS and CLAPS, name by name
func TestAKitsPieceKeysAreTheTrainers(t *testing.T) {
	src, err := os.ReadFile(filepath.Join("tool", "rip-train", "ripmodels.py"))
	if err != nil {
		t.Fatal(err)
	}
	trainers := func(table string) map[string][]int {
		line := regexp.MustCompile(`(?m)^` + table + ` = \{(.*)\}$`).FindSubmatch(src)
		if line == nil {
			t.Fatalf("no %s in the trainer's ripmodels.py", table)
		}
		keys := map[string][]int{}
		for _, m := range regexp.MustCompile(`"(\w+)": \(([\d, ]+)\)`).FindAllSubmatch(line[1], -1) {
			for _, k := range strings.FieldsFunc(string(m[2]), func(r rune) bool { return r == ',' || r == ' ' }) {
				n, err := strconv.Atoi(k)
				if err != nil {
					t.Fatal(err)
				}
				keys[string(m[1])] = append(keys[string(m[1])], n)
			}
		}
		return keys
	}
	pieces := map[string][]int{ripmodels.HeadTom: pieceKeys[audio.InstrTom], ripmodels.HeadHat: pieceKeys[audio.InstrHihat], ripmodels.HeadCymbal: pieceKeys[countedCymbal]}
	if got := trainers("PIECES"); len(pieces) != len(pieceKeys) || !reflect.DeepEqual(got, pieces) {
		t.Errorf("the trainer's pieces are keys %v, the truth's %v", got, pieces)
	}
	cymbals := map[string][]int{ripmodels.HeadCrash: cymbalKeys[audio.InstrCrash], ripmodels.HeadRide: cymbalKeys[audio.InstrRide], ripmodels.HeadBell: cymbalKeys[audio.InstrRideBell]}
	if got := trainers("CYMBALS"); len(cymbals) != len(cymbalKeys) || !reflect.DeepEqual(got, cymbals) {
		t.Errorf("the trainer's cymbals are keys %v, the truth's %v", got, cymbals)
	}
	if got, want := trainers("CLAPS"), map[string][]int{ripmodels.HeadClap: clapKeys}; !reflect.DeepEqual(got, want) {
		t.Errorf("the trainer's claps are keys %v, the truth's %v", got, want)
	}
}

// TestTuneTruthCountsATimedTruthsHitsWhereTheyStand: a rendered loop played
// twice, against its own label taken timed, counts its hits at no shift, though
// the label shifted by the loop, a whole number of beats, matches as many or more
func TestTuneTruthCountsATimedTruthsHitsWhereTheyStand(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	loops, err := s.corpus(tuneOptions{loops: 1, bars: 4, seed: 7, steady: true}) // a loop whose hits repeat a loop on
	if err != nil {
		t.Fatal(err)
	}
	l, dir := loops[0], t.TempDir()
	writeWAV(t, filepath.Join(dir, "loop.wav"), append(slices.Clone(l.audio), l.audio...))
	if err := writeJSON(filepath.Join(dir, "loop.json"), l.label); err != nil {
		t.Fatal(err)
	}
	list := filepath.Join(dir, "truths.txt")
	writeFile(t, list, "loop.wav\tloop.json\tloop\ttimed\n")
	takes, _, err := readTruthList(list, analysisEar{}, "", "")
	if err != nil {
		t.Fatal(err)
	}
	snd, err := takes[0].sound()
	if err != nil {
		t.Fatal(err)
	}
	c, err := takes[0].count(snd, s.rip, s.lead)
	if err != nil {
		t.Fatal(err)
	}
	r, err := audio.Ripper{Params: s.rip, FrontEnd: analysisEar{}, Lead: s.lead}.Samples(snd.x, audio.RipRate)
	if err != nil {
		t.Fatal(err)
	}
	matched := func(beats int) int {
		var given []audio.RipHit
		for _, h := range l.label.hits() {
			h.Start += float64(beats) * 60 / float64(l.bpm)
			given = append(given, h)
		}
		n := 0
		for _, d := range audio.MatchHits(r.Hits(), given, 30/float64(r.BPM)/audio.StepsPerBeat, true).Drums {
			n += d.Matched
		}
		return n
	}
	here, there := matched(0), matched(l.label.Bars*l.meter.Beats())
	if here == 0 || there < here {
		t.Fatalf("%d hit(s) given match %d where they stand and %d a loop on: no fixture", len(l.label.hits()), here, there)
	}
	if c.drums.hits != here {
		t.Errorf("counted %d of %d hit(s) given, want the %d matched where they stand, not the %d a loop on", c.drums.hits, c.drums.given, here, there)
	}
}

// TestTuneTruthCountsADrumHeardWhereTheTruthKnowsNonePlays: a label and a
// drumless line know that no drum plays, a .mid alone says nothing; a hit heard
// there is heard and not given, its condition scoring one by none heard and
// less by degrees against the hits a minute the list's drums give, and a search
// from a bar that hears hits there ends at one that hears fewer
func TestTuneTruthCountsADrumHeardWhereTheTruthKnowsNonePlays(t *testing.T) {
	// by degrees: what the same hits cost counted with a recording as long heard whole
	given, quiet := truthCount{drums: noteCount{40, 40, 40}, drummed: 0.5}, truthCount{drumless: 0.5}
	score := func(heard int) float64 {
		quiet.drums.heard = heard
		return scores([]truthCount{given, quiet}, []truthCount{given, quiet}, nil)[1]
	}
	if none, few, more, pooled := score(0), score(4), score(8), (noteCount{40, 40, 44}).f1(); none != 1 || few != pooled || more >= few {
		t.Errorf("0, 4 and 8 hits heard where none plays score %.3f, %.3f and %.3f against 40 given in as long, want 1, %.3f and less", none, few, more, pooled)
	}
	if got := scores([]truthCount{quiet}, []truthCount{quiet}, nil); len(got) != 0 {
		t.Errorf("a list that gives no hit scores %v, want no drums' score where nothing weighs a hit", got)
	}
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	// a beat of one velocity alone, which a higher bar drops little of, and a
	// melody and a bass of the test bank's with no drums; each one's truth is
	// what the range's lowest bar hears of its file, the samples tune truth
	// reads, so only fewer hits heard where none plays can better the start
	beat := &audio.Pattern{Name: "steady", Steps: 16, Role: audio.RoleRhythm, Tracks: []audio.Track{
		{Instr: audio.InstrKick, Events: []audio.Step{{Pos: 0, Vel: 1}, {Pos: 8, Vel: 1}}},
		{Instr: audio.InstrSnare, Events: []audio.Step{{Pos: 4, Vel: 1}, {Pos: 12, Vel: 1}}},
		{Instr: audio.InstrHihat},
	}}
	for pos := 0; pos < beat.Steps; pos += 2 {
		beat.Tracks[2].Events = append(beat.Tracks[2].Events, audio.Step{Pos: pos, Vel: 0.8})
	}
	steady, err := s.eng.DefinePattern(beat)
	if err != nil {
		t.Fatal(err)
	}
	const bpm = 96
	tonal, dir := [audio.MusicSlots]audio.PatternID{1: audio.PatternIDByName("melody_pulse_bells"), 3: audio.PatternIDByName("bass_pump_long")}, t.TempDir()
	s.rip.OnsetMin = 0.02
	start := s.rip
	var noteless float64 // the notes a minute the start hears in the beat alone, whose truth gives none
	for name, slots := range map[string][audio.MusicSlots]audio.PatternID{"drums": {steady}, "bare": tonal} {
		x, err := s.eng.RenderMusic(slots, bpm, audio.Meter{}, 4, 36, audio.ScaleID(1), nil, 1)
		if err != nil {
			t.Fatal(err)
		}
		var wav bytes.Buffer
		if err := audio.WriteWAV(&wav, x); err != nil {
			t.Fatal(err)
		}
		writeFile(t, filepath.Join(dir, name+".wav"), wav.String())
		x, rate, err := audio.ReadWAV(bytes.NewReader(wav.Bytes()))
		if err != nil {
			t.Fatal(err)
		}
		r, err := audio.Ripper{Params: start, FrontEnd: audio.RipTestHarness(), Lead: s.lead}.Samples(x, rate)
		if err != nil || len(r.Hits()) == 0 {
			t.Fatalf("the start's rip of %s: %v, %d hits: no fixture", name, err, len(r.Hits()))
		}
		notes, hits := r.Notes, []audio.RipHit(nil)
		if name == "drums" {
			notes, hits, noteless = nil, r.Hits(), float64(len(r.Notes))/(float64(len(x))/float64(rate)/60)
		}
		var mid bytes.Buffer
		if err := audio.WriteMIDI(&mid, notes, nil, hits, r.BPM, r.Meter); err != nil {
			t.Fatal(err)
		}
		writeFile(t, filepath.Join(dir, name+".mid"), mid.String())
	}
	if err := writeJSON(filepath.Join(dir, "bare.json"), corpusLoop{BPM: bpm, Bars: 4}); err != nil {
		t.Fatal(err)
	}
	list, file := filepath.Join(dir, "truths.txt"), filepath.Join(dir, "rip.toml")
	writeFile(t, list, "drums.wav\tdrums.mid\tdrums\ttimed drumless\n")
	if _, _, err := readTruthList(list, analysisEar{}, "", ""); err == nil || !strings.Contains(err.Error(), "drumless, and its truth gives") {
		t.Errorf("a drumless line whose truth gives hits read with %v, want it refused", err)
	}
	writeFile(t, list, "bare.wav\tbare.mid\nbare.wav\tbare.json\n")
	if takes, _, err := readTruthList(list, analysisEar{}, "", ""); err != nil || takes[0].drums || !takes[1].drums {
		t.Fatalf("a .mid without the word and a label without hits read with %v: want the first to say nothing of drums and the second to know them", err)
	}
	writeFile(t, list, "drums.wav\tdrums.mid\tdrums\ttimed\nbare.wav\tbare.mid\tbare\tdrumless timed\n")
	if err := s.tuneTruth(tuneOptions{generations: 2, pool: 8, seed: 1, guard: 1, hold: 2}, list, file, analysisEar{}); err != nil {
		t.Fatalf("tune truth: %v\n%s", err, out.String())
	}
	var was, now, before, after, rate float64
	_, said, _ := strings.Cut(out.String(), "bare: drums ")
	var dropWas, dropNow float64
	n, _ := fmt.Sscanf(said, "%f before, %f after: %f and %f hit(s) a minute heard where none plays, %f and %f more its kind dropped, against %f given elsewhere",
		&was, &now, &before, &after, &dropWas, &dropNow, &rate)
	if n != 7 || !strings.Contains(out.String(), "drums: drums F1 1.000 before, ") || before == 0 || after >= before || now <= was || dropWas != 0 {
		t.Errorf("want the drums' own F1 one at the start, and of the drumless loop a score that rose as the hits a minute heard there fell from over none:\n%s", out.String())
	}
	var notesWas, notesNow float64
	_, said, _ = strings.Cut(out.String(), "drums: notes ")
	if n, _ := fmt.Sscanf(said, "%f a minute before, %f after, heard where none plays", &notesWas, &notesNow); n != 2 || math.Abs(notesWas-noteless) > 0.05 {
		t.Errorf("of the beat alone, whose truth gives no note, want the %.1f notes a minute the start hears there said, before and after, got %.1f and %.1f:\n%s", noteless, notesWas, notesNow, out.String())
	}
	if strings.Contains(out.String(), "bare: notes ") {
		t.Errorf("notes heard where none plays said of a loop whose truth gives notes:\n%s", out.String())
	}
	data, err := os.ReadFile(file)
	if err != nil {
		t.Fatalf("nothing written over a start that hears hits where none plays:\n%s", out.String())
	}
	if p, err := audio.LoadRipParams(data); err != nil || p.OnsetMin <= start.OnsetMin {
		t.Errorf("wrote %+v (%v): want onset_min over the start's %g", p, err, start.OnsetMin)
	}
	// read as a guitar, the hits its kind drops are counted where none plays, and the kind said
	takes, _, err := readTruthList(list, analysisEar{}, "", "")
	if err != nil {
		t.Fatal(err)
	}
	bare, guitar := takes[1], soundGuitar
	bare.kinds, bare.kind, bare.nodrums = map[string]audio.RipParams{soundGuitar: start}, &guitar, true
	snd, err := bare.sound()
	if err != nil {
		t.Fatal(err)
	}
	if c, err := bare.count(snd, start, s.lead); err != nil || c.droppedBy == [audio.DrumCount]int{} || c.drums.heard != 0 || c.kinds[soundGuitar] != 1 {
		t.Errorf("the drumless loop read as a guitar counts %v dropped, %d heard, kinds %v (%v): want its hits dropped and counted, none heard, its kind said", c.droppedBy, c.drums.heard, c.kinds, err)
	}
}

// builtStruck hears through the analysis with what is struck written by hand: how
// sure of a strike at each frame it names
type builtStruck map[int]float64

func (h builtStruck) Hear(x []float64, rate int, p audio.RipParams) (*audio.RipFrames, error) {
	f, err := audio.Ripper{Params: p, FrontEnd: audio.RipTestHarness()}.Hear(x, rate)
	if err != nil {
		return nil, err
	}
	f.Struck, f.StruckVel = make([]float64, len(f.Flux)), make([]float64, len(f.Flux))
	for at, v := range h {
		f.Struck[at] = v
	}
	return f, nil
}

// TestTuneTruthReadsWhatIsStruckByItsTimeAlone: a rip's strikes are counted against
// every one a label gives, of a line or of none, by instant and with its lines' hits
// beside, then each given strike with a hit of its own, which one hit an instant
// cannot reach, and a minute where none is given; their bar is searched where the
// models hear what is struck, its moves scored by instant, and nowhere else
func TestTuneTruthReadsWhatIsStruckByItsTimeAlone(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	list, r, lab := crescendoTruth(t, s)
	s.rip = audio.DefaultRipParams()
	dir, gap, lines := filepath.Dir(list), s.rip.OnsetGap, audio.Instants(lab.hits(), s.rip.OnsetGap)
	frame := func(h audio.RipHit, after int) int { return int(math.Round(h.Start/audio.RipFrameSec)) + after }
	// a tom under a line's first instant and one alone between two others
	for _, f := range []int{frame(lines[4], 2), frame(lines[6], 10)} {
		lab.Events = append(lab.Events, corpusEvent{Frame: f, End: f, Drum: -1})
	}
	given := audio.Instants(lab.strikes(), gap)
	if len(given) != len(lines)+1 || len(lab.strikes()) != len(lab.hits())+2 {
		t.Fatalf("%d instants of %d strikes over %d of %d hits: no fixture", len(given), len(lab.strikes()), len(lines), len(lab.hits()))
	}
	ear := builtStruck{frame(lines[8], 10): 0.51, frame(lines[10], 10): 0.51}
	for _, h := range given[1:] {
		ear[frame(h, 0)] = 0.95
	}
	quiet := corpusLoop{Events: slices.DeleteFunc(slices.Clone(lab.Events), func(e corpusEvent) bool { return e.MIDI == 0 })}
	for name, l := range map[string]corpusLoop{"loop.json": lab, "quiet.json": quiet} {
		if err := writeJSON(filepath.Join(dir, name), l); err != nil {
			t.Fatal(err)
		}
	}
	writeFile(t, list, "loop.wav\tloop.json\tloop\ttimed\nloop.wav\tquiet.json\tquiet\ttimed\n")
	takes, _, err := readTruthList(list, ear, "", "")
	if err != nil {
		t.Fatal(err)
	}
	var got [2]struckCount
	for i, take := range takes {
		snd, err := take.sound()
		if err != nil {
			t.Fatal(err)
		}
		c, err := take.count(snd, s.rip, s.lead)
		if err != nil {
			t.Fatal(err)
		}
		got[i] = c.struck
	}
	n, strikes, minutes := len(given), len(lab.strikes()), got[0].minutes
	want := [2]struckCount{{by: noteCount{n - 1, n, n - 1}, lines: noteCount{n - 1, n, n - 1}, own: noteCount{n - 1, strikes, n - 1}, linesOwn: noteCount{len(r.Hits()), strikes, len(r.Hits())}, read: 1, minutes: minutes},
		{by: noteCount{heard: n - 1}, lines: noteCount{heard: n - 1}, own: noteCount{heard: n - 1}, linesOwn: noteCount{heard: len(r.Hits())}, read: 1, quiet: minutes}}
	if got != want || minutes <= 0 || math.Abs(got[0].most()-2*float64(n)/float64(n+strikes)) > 1e-9 {
		t.Errorf("counted %+v, want %+v over some minutes", got, want)
	}
	s.rip.Struck, s.rips["loop"] = 0.5, &ripped{rip: &audio.Rip{BPM: r.BPM, Meter: r.Meter, Beats: r.Beats, Bars: r.Bars, Params: r.Params, Struck: given[1:]}}
	runOrFatal(t, s, &out, fmt.Sprintf("truth loop %s timed\ntruth loop %s timed\n", filepath.Join(dir, "loop.json"), filepath.Join(dir, "quiet.json")))
	file := filepath.Join(dir, "rip.toml")
	o := tuneOptions{generations: 2, pool: 8, seed: 1, guard: 1, hold: 2, genes: []string{"struck"}}
	if err := s.tuneTruth(o, list, file, ear); err != nil {
		t.Fatalf("tune truth: %v\n%s", err, out.String())
	}
	for _, want := range []string{fmt.Sprintf("struck loop %d, given %d instant(s), %d answered by time alone, F1 ", n-1, n, n-1), fmt.Sprintf("struck loop %d, ", n-1), "a minute where none plays, the lines' hits ",
		"the genes free: struck; ", "loop: struck F1 ", fmt.Sprintf(", by time alone over %d instant(s) given; each of their %d strike(s) its own hit, ", n, strikes), "quiet: struck ", " strike(s) a minute before, "} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("no %q in what truth and tune truth say of strikes:\n%s", want, out.String())
		}
	}
	if s.rip.Struck <= 0.51 {
		t.Errorf("the search left struck at %g, want it over the doubts at 0.51:\n%s", s.rip.Struck, out.String())
	}
	if err := s.tuneTruth(o, list, file, analysisEar{}); err == nil || !strings.Contains(err.Error(), "none named is searched here") {
		t.Errorf("struck searched where nothing hears what is struck: %v", err)
	}
}

// TestKeptFramesAreReadBackInPlaceOfHearing: with frames, tune truth keeps what it
// heard of a recording; a second run reads it back and scores as the first, and rip
// reads it back too, the rip the same as one heard. Another recording and another
// model's are heard anew and kept beside it, one longer than a rip hears is not
// kept, and frames without the ear's mark are refused by name.
func TestKeptFramesAreReadBackInPlaceOfHearing(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	open := func(seed uint64) (*Session, *bytes.Buffer) {
		cfg := ripmodels.FrameSpec()
		cfg.Dim, cfg.Heads, cfg.Layers, cfg.FFN = 8, 2, 1, 8
		m, err := transformer.NewRandom(cfg, seed)
		if err != nil {
			t.Fatal(err)
		}
		var b bytes.Buffer
		if err := m.Save(&b); err != nil {
			t.Fatal(err)
		}
		root := t.TempDir()
		writeFile(t, filepath.Join(root, frameFile), b.String())
		files, err := ResolveFiles(root, "", "")
		if err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		s, err := NewSession(Options{Backend: "null", Out: &out, Files: files})
		if err != nil {
			t.Fatal(err)
		}
		return s, &out
	}
	s, out := open(1)
	// the truth is what the start hears, so nothing beats it and nothing is written
	dir, _, heard, write := truthFixture(t, s, 1, nil)
	write("loop.mid", heard(s.rip))
	list, kept := filepath.Join(dir, "truths.txt"), filepath.Join(dir, "frames")
	writeFile(t, list, "loop.wav\tloop.mid\t\ttimed\n")
	run := func(s *Session, out *bytes.Buffer) (string, string) {
		t.Helper()
		out.Reset()
		runOrFatal(t, s, out, fmt.Sprintf("tune 2 1 truth %s frames %s\n", list, kept))
		ears, search, _ := strings.Cut(out.String(), "\n")
		return ears, search
	}
	first, search := run(s, out)
	again, same := run(s, out)
	rip := func(file, name, words, says string) *ripped {
		t.Helper()
		out.Reset()
		runOrFatal(t, s, out, fmt.Sprintf("rip %s %s %s\n", file, name, words))
		if !strings.Contains(out.String(), says) {
			t.Errorf("rip %s %s said\n%s\nwant %q", name, words, out.String(), says)
		}
		return s.rips[name]
	}
	wav, other := filepath.Join(dir, "loop.wav"), filepath.Join(dir, "other.wav")
	x, _, err := readMono(context.Background(), wav)
	if err != nil {
		t.Fatal(err)
	}
	slices.Reverse(x)
	writeWAV(t, other, x)
	const back, anew = " is not heard again, its frames read back from ", " is heard, its frames kept in "
	heardRip, keptRip := rip(wav, "heard", "", ""), rip(wav, "kept", "frames "+kept, wav+back+kept)
	if len(heardRip.rip.Notes) == 0 || !reflect.DeepEqual(heardRip.rip, keptRip.rip) || heardRip.kind != keptRip.kind {
		t.Errorf("the rip from the frames tune truth kept is not the one heard: %d and %d notes, read as %q and %q", len(keptRip.rip.Notes), len(heardRip.rip.Notes), keptRip.kind, heardRip.kind)
	}
	rip(other, "other", "frames "+kept, other+anew+kept)
	if file, err := s.keptFile(kept, [32]byte{}, ripMostSeconds+1); file != "" || err != nil {
		t.Errorf("a recording longer than a rip hears is kept in %q (%v), want nowhere", file, err)
	}
	teardown(t, s)
	said := func(heard, read int) string {
		return fmt.Sprintf("%d recording(s) heard and their frames kept in %s, %d read back from it", heard, kept, read)
	}
	if first != said(1, 0) || again != said(0, 1) {
		t.Errorf("a first run said %q and a second %q, want one heard and then one read back", first, again)
	}
	if same != search || !strings.Contains(search, "the current parameters score 1.000") {
		t.Errorf("the frames read back score otherwise than the frames heard:\n%s\n%s", search, same)
	}
	s, out = open(2)
	defer teardown(t, s)
	elsewhere, _ := run(s, out)
	rip(other, "other", "frames "+kept, other+anew+kept)
	names, _ := filepath.Glob(filepath.Join(kept, "*-ear.frames"))
	if elsewhere != said(1, 0) || len(names) != 4 {
		t.Errorf("another model said %q over %d file(s) of frames, want each recording heard again and kept beside the first's", elsewhere, len(names))
	}
	for _, name := range names {
		if err := os.Rename(name, strings.TrimSuffix(name, "-ear.frames")+".frames"); err != nil {
			t.Fatal(err)
		}
	}
	for _, line := range []string{"tune 2 1 truth " + list, "rip " + wav + " whole"} {
		if err := Execute(s, line+" frames "+kept); err == nil || !strings.Contains(err.Error(), ".frames: kept by a build that heard a recording whole") {
			t.Errorf("%s with frames kept without the ear's mark: %v", line, err)
		}
	}
}

// TestAHalfOfAPairsFramesIsTaken: where one model of a pair is another's too, half
// takes what that one gave from the frames the other pair kept, says so, and keeps
// the frames the pair hears whole; frames of neither model, of a model by its name
// alone, of this pair itself or that say nothing of their models are refused, and
// so are frames to be kept beside another front end's
func TestAHalfOfAPairsFramesIsTaken(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	shapes := [2]transformer.Config{ripmodels.FrameSpec(), ripmodels.NotesSpec()}
	shapes[0].Dim, shapes[0].Heads, shapes[0].Layers, shapes[0].FFN = 8, 2, 1, 8
	shapes[1].Cells.Reduce, shapes[1].Cells.Wide, shapes[1].Cells.Cell, shapes[1].Cells.Frame = 2, 3, 4, 5
	var files [2][2]string // each model by two seeds
	for i, cfg := range shapes {
		for seed := range files[i] {
			files[i][seed] = string(exported(t, cfg, uint64(1+seed)))
		}
	}
	list, kept := "", t.TempDir()
	run := func(frame, notes int, words string) (string, error) {
		t.Helper()
		var out bytes.Buffer
		root := t.TempDir()
		writeFile(t, filepath.Join(root, frameFile), files[0][frame])
		writeFile(t, filepath.Join(root, notesFile), files[1][notes])
		from, err := ResolveFiles(root, "", "")
		if err != nil {
			t.Fatal(err)
		}
		s, err := NewSession(Options{Backend: "null", Out: &out, Files: from})
		if err != nil {
			t.Fatal(err)
		}
		defer teardown(t, s)
		if list == "" {
			dir, _, heard, write := truthFixture(t, s, 1, nil)
			write("loop.mid", heard(s.rip))
			list = filepath.Join(dir, "truths.txt")
			writeFile(t, list, "loop.wav\tloop.mid\t\ttimed\n")
		}
		err = Execute(s, "tune 2 0 truth "+list+" "+words)
		return out.String(), err
	}
	in := func(name string) string { return filepath.Join(kept, name) }
	frames := func(name string) string {
		t.Helper()
		found, _ := filepath.Glob(filepath.Join(in(name), "*.frames"))
		if len(found) != 1 {
			t.Fatalf("%s holds %d files of frames, want one", name, len(found))
		}
		data, err := os.ReadFile(found[0])
		if err != nil {
			t.Fatal(err)
		}
		return string(data)
	}
	must := func(frame, notes int, words string) string {
		t.Helper()
		said, err := run(frame, notes, words)
		if err != nil {
			t.Fatal(err)
		}
		return said
	}
	must(0, 0, "frames "+in("base"))
	for _, c := range []struct {
		name         string
		frame, notes int
		says         string
	}{
		{"frame-round", 1, 0, "1 of those heard by the frame model alone, the notes model's half taken from " + in("base")},
		{"notes-round", 0, 1, "1 of those heard by the notes model alone, the frame model's half taken from " + in("base")},
	} {
		must(c.frame, c.notes, "frames "+in(c.name+"-whole"))
		if said := must(c.frame, c.notes, "frames "+in(c.name)+" half "+in("base")); !strings.Contains(said, c.says) {
			t.Errorf("%s said\n%s\nwant %q", c.name, said, c.says)
		}
		if frames(c.name) != frames(c.name+"-whole") {
			t.Errorf("%s: a half taken keeps other frames than the pair heard whole", c.name)
		}
	}
	refused := func(frame, notes int, from, want string) {
		t.Helper()
		if _, err := run(frame, notes, "frames "+filepath.Join(t.TempDir(), "f")+" half "+from); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("half %s: %v, want %q", from, err, want)
		}
	}
	refused(1, 1, in("base"), "its frame model ")
	refused(0, 0, in("base"), "both of this pair's models'")
	records, _ := filepath.Glob(filepath.Join(in("base"), "*.json"))
	if len(records) != 1 {
		t.Fatalf("%d records of the models beside the frames, want one", len(records))
	}
	data, err := os.ReadFile(records[0])
	if err != nil {
		t.Fatal(err)
	}
	var said keptPair
	if err := json.Unmarshal(data, &said); err != nil {
		t.Fatal(err)
	}
	said.Prints[1] = strings.Repeat("0", len(said.Prints[1]))
	if err := writeJSON(records[0], said); err != nil {
		t.Fatal(err)
	}
	refused(1, 0, in("base"), "another build's front end heard through it")
	for _, name := range []string{"base", "frame-round"} { // nor are frames kept beside another front end's of this pair
		files, _ := filepath.Glob(filepath.Join(in(name), "*.frames"))
		if err := os.Remove(files[0]); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := run(0, 0, "frames "+in("base")); err == nil || !strings.Contains(err.Error(), "another build's front end heard the frames kept there") {
		t.Errorf("frames kept beside another front end's: %v", err)
	}
	must(1, 0, "frames "+in("frame-round"))
	must(0, 0, "frames "+in("old"))
	olds, _ := filepath.Glob(filepath.Join(in("old"), "*.json"))
	if err := os.Remove(olds[0]); err != nil {
		t.Fatal(err)
	}
	refused(1, 0, in("old"), "does not say which models heard its frames")
	must(0, 0, "frames "+in("old")) // frames a build before the record kept are read back, and stay unnamed
	if olds, _ = filepath.Glob(filepath.Join(in("old"), "*.json")); len(olds) != 0 {
		t.Error("a run named the models of frames it did not hear")
	}
}

// TestTuneTruthHearsARecordingTwoRowsNameOnce: with frames, a recording two
// rows of a list name is heard by the first and read back by the second from
// what it kept, and the reading says the same on 1, 2 and 8 threads
func TestTuneTruthHearsARecordingTwoRowsNameOnce(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	dir, fe, heard, write := truthFixture(t, s, 1, nil)
	write("loop.mid", heard(s.rip))
	list, kept := filepath.Join(dir, "truths.txt"), filepath.Join(dir, "frames")
	writeFile(t, list, "loop.wav\tloop.mid\tone\ttimed\nloop.wav\tloop.mid\ttwo\ttimed\n")
	was := runtime.GOMAXPROCS(0)
	defer runtime.GOMAXPROCS(was)
	var said string
	for _, n := range []int{1, 2, 8} {
		runtime.GOMAXPROCS(n)
		if err := os.RemoveAll(kept); err != nil {
			t.Fatal(err)
		}
		out.Reset()
		if err := s.tuneTruth(tuneOptions{hold: 2, frames: kept}, list, "", fe); err != nil {
			t.Fatalf("on %d thread(s): %v\n%s", n, err, out.String())
		}
		if n == 1 {
			if said = out.String(); !slices.Contains(strings.Split(said, "\n"), fmt.Sprintf("1 recording(s) heard and their frames kept in %s, 1 read back from it", kept)) {
				t.Fatalf("on one thread the reading said\n%s\nwant one heard and one read back", said)
			}
		} else if out.String() != said {
			t.Errorf("on %d thread(s) the reading said\n%s\nwhere on one\n%s", n, out.String(), said)
		}
	}
}

// TestTuneTruthPastItsHoldSearchesAsOneThatHoldsAll: a search that holds none of
// its takes, each read again as it is ripped from its recording, its label and
// the frames it kept, says and writes all one holding them as heard does, and a
// take heard again each rip counts as the one held, field by field: two labels
// and a .mid
func TestTuneTruthPastItsHoldSearchesAsOneThatHoldsAll(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	loops, err := s.corpus(tuneOptions{loops: 1, bars: 2, seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	list, r, _ := crescendoTruth(t, s)
	dir := filepath.Dir(list)
	writeWAV(t, filepath.Join(dir, "gen.wav"), loops[0].audio)
	if err := writeJSON(filepath.Join(dir, "gen.json"), loops[0].label); err != nil {
		t.Fatal(err)
	}
	var mid bytes.Buffer
	if err := audio.WriteMIDI(&mid, r.Notes, nil, r.Hits(), r.BPM, r.Meter); err != nil {
		t.Fatal(err)
	}
	writeFile(t, filepath.Join(dir, "loop.mid"), mid.String())
	writeFile(t, list, "gen.wav\tgen.json\tgen\ttimed\nloop.wav\tloop.json\tloop\ttimed\nloop.wav\tloop.mid\tmid\ttimed\n")
	start, file, kept := s.rip, filepath.Join(dir, "rip.toml"), filepath.Join(dir, "frames")
	// run is what a search holding hold GB says, the lines of what it holds and
	// of the frames it keeps apart, and what it writes
	run := func(hold float64, frames string) (said, holds string, wrote []byte) {
		t.Helper()
		s.rip = start
		out.Reset()
		os.Remove(file)
		if err := s.tuneTruth(tuneOptions{generations: 1, pool: 4, seed: 1, guard: 1, hold: hold, frames: frames}, list, file, audio.RipTestHarness()); err != nil {
			t.Fatalf("tune truth holding %g GB: %v\n%s", hold, err, out.String())
		}
		for _, l := range strings.SplitAfter(out.String(), "\n") {
			switch {
			case strings.Contains(l, " of it held between rips "):
				holds = l
			case !strings.Contains(l, " recording(s) heard and their frames kept in "):
				said += l
			}
		}
		wrote, _ = os.ReadFile(file)
		return said, holds, wrote
	}
	whole, holdsAll, wrote := run(2, "")
	none, holdsNone, again := run(0, kept)
	if !strings.HasSuffix(holdsAll, "; all held\n") || !strings.HasSuffix(holdsNone, " recording(s), 0 s of it held between rips in 0.00 GB of hold's 0; the rest read again as each is ripped from its recording, its frames read back from "+kept+"\n") {
		t.Errorf("holding all, said %q; holding none, %q", holdsAll, holdsNone)
	}
	if none != whole || !bytes.Equal(again, wrote) {
		t.Errorf("a search holding none says and writes otherwise than one holding all:\n%s\n%s\n%s\n%s", whole, wrote, none, again)
	}
	// each condition's count, its takes held as heard and heard again for each
	// rip, under the set written, or the start where none was
	p := start
	if w, err := audio.LoadRipParams(wrote); err == nil {
		p = w
	}
	held, conds, err := readTruthList(list, audio.RipTestHarness(), "", "")
	if err != nil {
		t.Fatal(err)
	}
	gone, _, err := readTruthList(list, audio.RipTestHarness(), "", "")
	if err != nil {
		t.Fatal(err)
	}
	for i := range held {
		if held[i].held, err = held[i].sound(); err != nil {
			t.Fatal(err)
		}
	}
	a, aerr := conditionCounts(context.Background(), held, len(conds), p, s.lead)
	b, berr := conditionCounts(context.Background(), gone, len(conds), p, s.lead)
	if aerr != nil || berr != nil || !reflect.DeepEqual(a, b) {
		t.Errorf("under %+v, held: %+v (%v); heard again: %+v (%v)", p, a, aerr, b, berr)
	}
}

// TestTuneTruthSearchesAsOneOnAnyThreads: on built models, a search over
// recordings heard and counted at once says what it says, and writes the set
// it writes to the byte, on 1, 2, 8 and all the machine's threads
func TestTuneTruthSearchesAsOneOnAnyThreads(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	loops, err := s.corpus(tuneOptions{loops: 3, bars: 2, seed: 3, tempos: []int{96, 112}}) // two bars a rip reads
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	var list strings.Builder
	for i, l := range loops {
		writeWAV(t, filepath.Join(dir, fmt.Sprintf("%d.wav", i)), l.audio)
		if err := writeJSON(filepath.Join(dir, fmt.Sprintf("%d.json", i)), l.label); err != nil {
			t.Fatal(err)
		}
		fmt.Fprintf(&list, "%d.wav\t%d.json\tgen%d\ttimed\n", i, i, i%2)
	}
	file := filepath.Join(dir, "list.tsv")
	writeFile(t, file, list.String())
	cfg := ripmodels.FrameSpec()
	cfg.Dim, cfg.Heads, cfg.Layers, cfg.FFN = 8, 2, 1, 8
	m, err := transformer.NewRandom(cfg, 2)
	if err != nil {
		t.Fatal(err)
	}
	fe, err := ripmodels.New(m)
	if err != nil {
		t.Fatal(err)
	}
	genes, err := parseGenes("notes")
	if err != nil {
		t.Fatal(err)
	}
	start, set, was := s.rip, filepath.Join(dir, "rip.toml"), runtime.GOMAXPROCS(0)
	defer runtime.GOMAXPROCS(was)
	var said, wrote []byte
	for _, n := range []int{1, 2, 8, runtime.NumCPU()} {
		runtime.GOMAXPROCS(n)
		s.rip = start
		out.Reset()
		os.Remove(set)
		if err := s.tuneTruth(tuneOptions{generations: 1, pool: 4, seed: 1, guard: 1, hold: 2, genes: genes}, file, set, fe); err != nil {
			t.Fatalf("on %d thread(s): %v\n%s", n, err, out.String())
		}
		got, _ := os.ReadFile(set)
		if said == nil {
			said, wrote = slices.Clone(out.Bytes()), got
			if len(wrote) == 0 {
				t.Fatalf("no set written to compare:\n%s", said)
			}
			continue
		}
		if !bytes.Equal(out.Bytes(), said) || !bytes.Equal(got, wrote) {
			t.Errorf("on %d thread(s) the search said and wrote\n%s\n%s\nwhere on one\n%s\n%s", n, out.Bytes(), got, said, wrote)
		}
	}
}

// judgeBytes is a judge file, a unit a layer, fitted on the notes weights of
// the checksum given, whose stages give every row the odds named: the reported
// notes' and the dropped strikes'
func judgeBytes(w audio.RipWeights, odds [2]float64) []byte {
	le := binary.LittleEndian
	b := []byte("VIFJ")
	for _, v := range []uint32{2, audio.RipRowVersion, uint32(audio.RipRowSize), 1, 1} {
		b = le.AppendUint32(b, v)
	}
	b = le.AppendUint64(le.AppendUint64(b, w.Notes), w.Frame)
	values := func(n int, v float64) {
		for range n {
			b = le.AppendUint32(b, math.Float32bits(float32(v)))
		}
	}
	for _, o := range odds {
		values(audio.RipRowSize, 0) // the mean
		values(audio.RipRowSize, 1) // the spread
		values(audio.RipRowSize+4, 0)
		values(1, math.Log(o/(1-o))) // the output's bias, over hidden layers that give 0
	}
	h := fnv.New64a()
	h.Write(b)
	return le.AppendUint64(b, h.Sum64())
}

// TestAJudgeBesideTheModelRulesItsRips: ripjudge.bin in the root, fitted on the
// notes weights loaded, rules the strikes of rip, whose ripper live hears
// through, and of tune truth, the session and stat name it, and rows still
// writes the installed verdicts; one fitted on other weights is refused by
// name and the installed scores judge.
func TestAJudgeBesideTheModelRulesItsRips(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	root := t.TempDir()
	cfg := ripmodels.FrameSpec()
	cfg.Dim, cfg.Heads, cfg.Layers, cfg.FFN = 8, 2, 1, 8
	m, err := transformer.NewRandom(cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	var weights bytes.Buffer
	if err := m.Save(&weights); err != nil {
		t.Fatal(err)
	}
	writeFile(t, filepath.Join(root, frameFile), weights.String())
	fe, err := ripmodels.New(m)
	if err != nil {
		t.Fatal(err)
	}
	other := fe.Weights
	other.Frame++
	odds := [2]float64{0.9, 0.1} // a judge that keeps every reported note and returns no dropped strike
	open := func(w audio.RipWeights) (*Session, *bytes.Buffer) {
		writeFile(t, filepath.Join(root, judgeFile), string(judgeBytes(w, odds)))
		files, err := ResolveFiles(root, "", "")
		if err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		s, err := NewSession(Options{Backend: "null", Out: &out, Files: files})
		if err != nil {
			t.Fatal(err)
		}
		s.fit, s.rip.Strike = fitOptions{notes: 2, generations: 1, pool: 4, seed: 1}, 0.7
		return s, &out
	}
	s, out := open(other)
	if s.judge != nil || s.ripper().Judge != nil || !strings.Contains(out.String(), "judge "+filepath.Join(root, judgeFile)+": ") || !strings.Contains(out.String(), "the installed scores judge") {
		t.Errorf("a judge fitted through another frame model loaded %v: %s", s.judge != nil, out)
	}
	// a loop whose rip through these weights the installed scores rule otherwise
	// than that judge does, loaded here for the checksum the fixture's model has
	judge, err := audio.LoadRipJudge(bytes.NewReader(judgeBytes(audio.RipWeights{}, odds)), audio.RipWeights{})
	if err != nil {
		t.Fatal(err)
	}
	dir, _, heard, write := truthFixture(t, s, 1, func(x []float64, rate int, fe *ripmodels.FrontEnd) bool {
		r := audio.Ripper{Params: s.rip, FrontEnd: fe, Lead: s.lead}
		installed, err := r.Samples(x, rate)
		r.Judge = judge
		ruled, rerr := r.Samples(x, rate)
		return err == nil && rerr == nil && len(ruled.Notes) > 0 && len(ruled.Notes) != len(installed.Notes)
	})
	installed := heard(s.rip)
	teardown(t, s)
	s, out = open(fe.Weights)
	defer teardown(t, s)
	named := ", the judge " + filepath.Join(root, judgeFile)
	if s.judge == nil || s.ripper().Judge == nil || !strings.Contains(out.String(), named) {
		t.Fatalf("a judge fitted on the notes weights loaded gave the ripper none: %s", out)
	}
	wav, list, to := filepath.Join(dir, "loop.wav"), filepath.Join(dir, "truths.txt"), filepath.Join(dir, "rows")
	runOrFatal(t, s, out, fmt.Sprintf("rip %s ripped\n", wav))
	ruled := s.rips["ripped"].rip.Notes
	if len(ruled) == 0 || len(ruled) == len(installed) {
		t.Fatalf("rip heard %d note(s) under the judge, the installed scores %d: want the judge's, which differ\n%s", len(ruled), len(installed), out)
	}
	write("ruled.mid", ruled)
	writeFile(t, list, "loop.wav\truled.mid\truled\ttimed\n")
	out.Reset()
	runOrFatal(t, s, out, fmt.Sprintf("tune 2 1 truth %s\nrows %s from %s\nstat\n", list, to, list))
	if !strings.Contains(out.String(), "ruled: F1 1.000 before") || !strings.Contains(out.String(), named) {
		t.Errorf("tune truth did not hear the recording under the judge, or stat names none:\n%s", out)
	}
	recs, _ := readRows(t, to)
	kept := 0
	for _, st := range recs["ruled/loop.wav"].Strikes {
		if st.Kept {
			kept++
		}
	}
	if kept != len(installed) {
		t.Errorf("rows wrote %d strike(s) kept under a judge loaded, the installed scores keep %d", kept, len(installed))
	}
}

// readRows is a rows directory's recordings by condition and source, each
// strike with its row
func readRows(t *testing.T, dir string) (recs map[string]rowsRecording, rows map[string][][]float32) {
	t.Helper()
	recs, rows = map[string]rowsRecording{}, map[string][][]float32{}
	names, _ := filepath.Glob(filepath.Join(dir, "*.rows"))
	for _, name := range names {
		var rec rowsRecording
		data, err := os.ReadFile(strings.TrimSuffix(name, ".rows") + ".json")
		if err != nil || json.Unmarshal(data, &rec) != nil {
			t.Fatalf("%s has no label that reads beside it: %v", name, err)
		}
		raw, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		n, size := int(binary.LittleEndian.Uint32(raw)), int(binary.LittleEndian.Uint32(raw[4:]))
		if len(raw) != 8+4*n*size || n != len(rec.Strikes) || n > 0 && size != audio.RipRowSize {
			t.Fatalf("%s holds %d row(s) of %d in %d bytes beside %d strike(s)", name, n, size, len(raw), len(rec.Strikes))
		}
		at := rec.Condition + "/" + rec.Source
		for k := range n {
			row := make([]float32, size)
			for i := range row {
				row[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[8+4*(k*size+i):]))
			}
			rows[at] = append(rows[at], row)
		}
		recs[at] = rec
	}
	return recs, rows
}

// TestRowsWritesEachStrikesRowAsTheRipReadIt: rows refuses with no model; with
// one it rips a list's recording and writes every strike's row as the rip's
// read gives it, with its stage, start, pitch and installed verdict, a strike
// right where the truth has its note, under the notes weights' checksum; a
// second run keeps the recording, and rows of other weights are refused there.
func TestRowsWritesEachStrikesRowAsTheRipReadIt(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	dir, fe, heard, write := truthFixture(t, s, 1, nil)
	list, to := filepath.Join(dir, "truths.txt"), filepath.Join(dir, "rows")
	runOrFatal(t, s, &out, fmt.Sprintf("! rows %[1]s from %[2]s\n! rows %[1]s %[2]s\n! rows %[1]s from %[2]s part 2/2\n! rows %[1]s from %[2]s frames\n", to, list))
	if !strings.Contains(out.String(), "no "+frameFile+" is loaded") {
		t.Errorf("no refusal for want of a model:\n%s", out.String())
	}
	// the truth is what the rip hears, so the notes it kept are the right ones
	s.rip.Strike = 0.7
	notes := heard(s.rip)
	write("loop.mid", notes)
	writeFile(t, list, "loop.wav\tloop.mid\tloops\ttimed\n")
	s.frontEnd = fe
	out.Reset()
	runOrFatal(t, s, &out, fmt.Sprintf("rows %s from %s\n", to, list))
	f, err := os.Open(filepath.Join(dir, "loop.wav"))
	if err != nil {
		t.Fatal(err)
	}
	x, rate, err := audio.ReadWAV(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	r, err := audio.Ripper{Params: s.rip, FrontEnd: fe, Lead: s.lead, Strikes: true, Rows: true}.Samples(audio.Resample(x, rate, audio.RipRate), audio.RipRate)
	if err != nil {
		t.Fatal(err)
	}
	recs, rows := readRows(t, to)
	rec, got := recs["loops/loop.wav"], rows["loops/loop.wav"]
	dropped := slices.ContainsFunc(r.Strikes, func(st audio.RipStrike) bool { return !st.Reported })
	if len(recs) != 1 || len(r.Strikes) == 0 || len(got) != len(r.Strikes) || !dropped || len(notes) == 0 {
		t.Fatalf("%d recording(s) with %d row(s) for the rip's %d strike(s), a dropped one among them %v, and %d note(s): no fixture\n%s", len(recs), len(got), len(r.Strikes), dropped, len(notes), out.String())
	}
	for k, st := range r.Strikes {
		if want := (rowStrike{st.Frame, st.MIDI, st.Reported, st.Held, st.Kept, st.Kept}); rec.Strikes[k] != want {
			t.Errorf("strike %d is written %+v, the rip read %+v and kept the notes the truth gives", k, rec.Strikes[k], want)
		}
		if !slices.Equal(got[k], st.Row) {
			t.Errorf("strike %d's row is not the row the rip read for it", k)
		}
	}
	if rec.Given != len(notes) || rec.Unanswered != 0 {
		t.Errorf("%d note(s) given and %d no strike answers, want the rip's own %d, each answered", rec.Given, rec.Unanswered, len(notes))
	}
	var m rowsManifest
	data, _ := os.ReadFile(filepath.Join(to, rowsFile))
	if want := (rowsManifest{2, audio.RipRowVersion, audio.RipRowSize, "", fmt.Sprintf("%016x", fe.Weights.Notes), fmt.Sprintf("%016x", fe.Weights.Frame)}); json.Unmarshal(data, &m) != nil || m != want {
		t.Errorf("the manifest reads %+v, want %+v", m, want)
	}
	out.Reset()
	runOrFatal(t, s, &out, fmt.Sprintf("rows %s from %s\n", to, list))
	if !strings.Contains(out.String(), "the rows of 0 recording(s)") || !strings.Contains(out.String(), "1 were there") {
		t.Errorf("a second run did not keep the recording:\n%s", out.String())
	}
	other := fe.Weights
	other.Notes++
	if err := s.rows(to, list, tuneOptions{}, fe, other); err == nil || !strings.Contains(err.Error(), "holds one kind") {
		t.Errorf("rows read through other notes heads went into the directory: %v", err)
	}
}

// TestRowsReadACorpusThatKeptItsAudio: a corpus directory's loops that kept
// their audio are rows' recordings, each against its label's notes on its own
// clock, the corpus one condition under its folder's name; part k/n takes its
// share and the rest are written by a run after; a corpus without audio has none.
func TestRowsReadACorpusThatKeptItsAudio(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	cfg := ripmodels.FrameSpec()
	cfg.Dim, cfg.Heads, cfg.Layers, cfg.FFN = 8, 2, 1, 8
	m, err := transformer.NewRandom(cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	if s.frontEnd, err = ripmodels.New(m); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	corpus, bare, to := filepath.Join(dir, "engine"), filepath.Join(dir, "bare"), filepath.Join(dir, "rows")
	runOrFatal(t, s, &out, fmt.Sprintf("corpus %[1]s 2 2\ncorpus %[2]s 1 2 nowav\n! rows %[3]s from %[2]s\nrows %[3]s from %[1]s part 1/2\n", corpus, bare, to))
	recs, _ := readRows(t, to)
	rec, ok := recs["engine/loop_001.wav"]
	var lab corpusLoop
	data, _ := os.ReadFile(filepath.Join(corpus, "loop_001.json"))
	if err := json.Unmarshal(data, &lab); err != nil {
		t.Fatal(err)
	}
	if given := len(lab.notes()); len(recs) != 1 || !ok || given == 0 || rec.Given != given || len(rec.Strikes) == 0 {
		t.Fatalf("part 1/2 wrote %d recording(s), the second loop among them %v with %d note(s) given for its label's %d and %d strike(s)\n%s", len(recs), ok, rec.Given, given, len(rec.Strikes), out.String())
	}
	out.Reset()
	runOrFatal(t, s, &out, fmt.Sprintf("rows %s from %s\n", to, corpus))
	if recs, _ = readRows(t, to); len(recs) != 2 || !strings.Contains(out.String(), "the rows of 1 recording(s)") || !strings.Contains(out.String(), "1 were there") {
		t.Errorf("a run after the part left %d recording(s):\n%s", len(recs), out.String())
	}
}

// TestFitsReadTheSameRowsWhateverTheCores: fits rips and fits each loop of a
// corpus that kept its audio and writes a row a line, read against its label,
// with each gene's rise from the search's end where a voice was heard; one seed
// gives the same rows with one candidate scored at a time or several, a part
// takes its share, a run after keeps it, and other sizes are refused.
func TestFitsReadTheSameRowsWhateverTheCores(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	dir := t.TempDir()
	corpus, one, many := filepath.Join(dir, "engine"), filepath.Join(dir, "one"), filepath.Join(dir, "many")
	s.fit.cores = 1
	runOrFatal(t, s, &out, fmt.Sprintf("corpus %[1]s 2 2\nfits %[2]s from %[1]s\n", corpus, one))
	s.fit.cores = 3
	runOrFatal(t, s, &out, fmt.Sprintf("fits %s from %s part 1/2\n! fits %[1]s from %[2]s notes 3\n", many, corpus))
	rows := func(dir string) (files map[string]string, rows []fitRow) {
		files = map[string]string{}
		names, _ := filepath.Glob(filepath.Join(dir, "*.json"))
		for _, name := range names {
			data, _ := os.ReadFile(name)
			if files[filepath.Base(name)] = string(data); filepath.Base(name) != fitsFile {
				var loop []fitRow
				if err := json.Unmarshal(data, &loop); err != nil {
					t.Fatalf("%s: %v", name, err)
				}
				rows = append(rows, loop...)
			}
		}
		return files, rows
	}
	whole, all := rows(one)
	part, _ := rows(many)
	for name, data := range part {
		if whole[name] != data {
			t.Errorf("%s differs scored three at a time from one at a time:\n%s\n%s", name, data, whole[name])
		}
	}
	var owned, held int
	for _, r := range all {
		if r.Fit == nil || r.Seed == nil || r.Listened < 1 || r.Listened+r.Held > r.Notes || r.Heard != nil || r.Rises != nil || r.BestWave == "" {
			t.Errorf("a row of the analysis's rip reads %+v", r)
		}
		if r.Own != nil && r.Share > 0 && r.Share <= 1 && r.Voice != "" && r.Wave != "" && len(r.FitGenes) == audio.VoiceGeneCount && r.FitFar != nil {
			owned++
		}
		if r.Held > 0 && r.FitHeld != nil && r.SeedHeld != nil {
			held++
		}
	}
	if len(whole) != 3 || len(part) != 2 || len(all) == 0 || owned == 0 || held == 0 || !strings.Contains(out.String(), "part 1 of 2") {
		t.Fatalf("%d file(s) whole and %d of the part, %d row(s), %d of a labeled voice and %d with notes held out:\n%s", len(whole), len(part), len(all), owned, held, out.String())
	}
	// the run after keeps the part's loop and reads the other through a model,
	// whose front end hears each line's voice
	cfg := ripmodels.FrameSpec()
	cfg.Dim, cfg.Heads, cfg.Layers, cfg.FFN = 8, 2, 1, 8
	m, err := transformer.NewRandom(cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	if s.frontEnd, err = ripmodels.New(m); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	runOrFatal(t, s, &out, fmt.Sprintf("fits %s from %s\n", many, corpus))
	after, all := rows(many)
	heard := 0
	for _, r := range all {
		if r.Heard != nil && r.HeardWave != "" && len(r.Rises) == len(redraws) {
			heard++
		}
	}
	if len(after) != 3 || heard == 0 || !strings.Contains(out.String(), "1 loop(s) were there") || !strings.Contains(out.String(), "one voice") {
		t.Errorf("a run after the part left %d file(s), %d row(s) with a voice heard and each gene's rise:\n%s", len(after), heard, out.String())
	}
}

// TestFitsGivenFitsEachVoiceOnItsOwnNotes: given, fits rips nothing and fits
// each voice a loop's label states on that voice's notes at the label's
// tuning, a row a voice under its name, every note its own and no voice heard;
// a directory of fits through a rip refuses them.
func TestFitsGivenFitsEachVoiceOnItsOwnNotes(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	dir := t.TempDir()
	corpus, given, ripped := filepath.Join(dir, "engine"), filepath.Join(dir, "given"), filepath.Join(dir, "ripped")
	runOrFatal(t, s, &out, fmt.Sprintf("corpus %[1]s 2 2\nfits %[2]s from %[1]s given\nfits %[3]s from %[1]s part 0/2\n! fits %[3]s from %[1]s given\n", corpus, given, ripped))
	var m fitsManifest
	if data, err := os.ReadFile(filepath.Join(given, fitsFile)); err != nil || json.Unmarshal(data, &m) != nil || !m.Given || m.Weights != "" {
		t.Errorf("fits.json of fits given reads %+v (%v)", m, err)
	}
	var cm corpusManifest
	data, _ := os.ReadFile(filepath.Join(corpus, "corpus.json"))
	json.Unmarshal(data, &cm)
	voiced := 0
	labels, _ := filepath.Glob(filepath.Join(corpus, "loop_*.json"))
	for _, label := range labels {
		var lab corpusLoop
		data, _ := os.ReadFile(label)
		if err := json.Unmarshal(data, &lab); err != nil {
			t.Fatal(err)
		}
		for _, v := range labelVoices(lab, cm) {
			if len(fitSamples(v.notes, 1)) > 0 {
				voiced++
			}
		}
	}
	files, _ := filepath.Glob(filepath.Join(given, "*.json"))
	var rows []fitRow
	for _, file := range files {
		if filepath.Base(file) == fitsFile {
			continue
		}
		var loop []fitRow
		data, _ := os.ReadFile(file)
		if err := json.Unmarshal(data, &loop); err != nil {
			t.Fatal(err)
		}
		rows = append(rows, loop...)
	}
	for _, r := range rows {
		if r.Line != r.Voice || r.Matched != r.Notes || r.Heard != nil || r.HeardFar != nil || r.Own == nil || r.SeedFar == nil || r.FitFar == nil {
			t.Errorf("a row of a voice given reads %+v", r)
		}
	}
	if voiced == 0 || len(rows) != voiced || !strings.Contains(out.String(), "each a voice its label states") {
		t.Errorf("%d row(s) for the %d voice(s) the labels state with a note to fit:\n%s", len(rows), voiced, out.String())
	}
}

// TestAFitLeavesAHeardGeneOnlyWhereItsMeasureGains: a fit's gene goes back to
// the voice heard where putting it back costs the measure less than that gene's
// bar, one heard only beside another once that one has; the level and the wave
// stay the fit's, and a ceiling on the measure keeps the dearest of the rest.
func TestAFitLeavesAHeardGeneOnlyWhereItsMeasureGains(t *testing.T) {
	n := audio.VoiceGeneCount
	if len(builtInBars.genes) != n-1 {
		t.Fatalf("%d bars for %d genes but the level", len(builtInBars.genes), n-1)
	}
	fit, heard, bars := make([]float64, n+1), make([]float64, n+1), make([]float64, n-1)
	for i := range fit {
		fit[i], heard[i] = 0.5, 0.2
	}
	for i := range bars {
		bars[i] = 0.01
	}
	bars[2] = 0.5
	// heard: gene 0 loud, gene 1 faint, gene 2 a fifth, gene 3 only while gene 4 is the fit's
	dist := func(_ context.Context, g []float64) float64 {
		d := 1 + 10*math.Pow(g[0]-0.5, 2) + 0.01*math.Pow(g[1]-0.5, 2) + 0.2/0.09*math.Pow(g[2]-0.5, 2)
		if g[4] != heard[4] {
			d += 5 * math.Pow(g[3]-0.5, 2)
		}
		return d
	}
	for _, c := range []struct {
		most float64
		kept []int
	}{{math.Inf(1), []int{0}}, {1.1, []int{0, 2}}} {
		got := holdHeard(genetic.WithWorkers(context.Background(), 3), fit, heard, dist, bars, c.most)
		for i, g := range got {
			want := heard[i]
			if slices.Contains(c.kept, i) || i >= n-1 {
				want = fit[i]
			}
			if g != want {
				t.Errorf("within %v gene %d is %v, want %v: %v", c.most, i, g, want, got)
			}
		}
	}
}

// TestAFitKeepsTheHeardWaveUnlessAnotherGainsPastItsBar: a search's best on
// another wave than the one heard gives way to the best it scored on the heard
// wave within the bar, and stands past it or with a wave held.
func TestAFitKeepsTheHeardWaveUnlessAnotherGainsPastItsBar(t *testing.T) {
	genome := func(wave string) []float64 {
		return voiceGenome(audio.VoiceFromGenes(wave, make([]float64, audio.VoiceGeneCount)))
	}
	saw, modal := genome("saw"), genome("modal")
	fs := &voiceSearch{best: saw, cores: 1, eval: func(_ context.Context, g []float64) float64 {
		return map[int]float64{waveOf(saw): -1, waveOf(modal): -1.02}[waveOf(g)]
	}}
	fs.waves[waveOf(saw)].g, fs.waves[waveOf(saw)].score = saw, -1
	fs.waves[waveOf(modal)].g, fs.waves[waveOf(modal)].score = modal, -1.02
	heard := audio.VoiceFromGenes("modal", make([]float64, audio.VoiceGeneCount))
	for _, c := range []struct {
		held bool
		bar  float64
		want string
	}{{false, 0.03, "modal"}, {false, 0.01, "saw"}, {true, 0.03, "saw"}} {
		if got := audio.VoiceWaves[waveOf(fs.keepHeard(heard, c.held, c.bar, builtInBars.genes))]; got != c.want {
			t.Errorf("held %v at a bar of %v: the %s wave, want %s", c.held, c.bar, got, c.want)
		}
	}
}

// TestTheHoldsBarsAreFittedWhereTheLabelsAreNearest: a gene's bar is the
// middle of those at which a hold's first round brings it nearest the labels
// over the lines whose label's wave reads it, or the least that puts every line
// back where that is nearest; the wave's names the labels' waves right on most.
func TestTheHoldsBarsAreFittedWhereTheLabelsAreNearest(t *testing.T) {
	ring := geneKey("ring")
	row := func(wave, heard, best string, waveRise float64, genes ...[4]float64) fitRow {
		r := fitRow{Wave: wave, HeardWave: heard, BestWave: best, Rises: make([]*float64, len(redraws)),
			HeardGenes: make([]float64, audio.VoiceGeneCount), BestGenes: make([]float64, audio.VoiceGeneCount)}
		if heard != best {
			r.WaveRise = &waveRise
		}
		for _, g := range genes { // gene, its rise, its distance back and kept
			k := int(g[0])
			r.Rises[k], r.HeardGenes[k], r.BestGenes[k] = &g[1], g[2], g[3]
		}
		return r
	}
	rows := []fitRow{
		row("saw", "modal", "saw", 1, [4]float64{0, 0.1, 0, 1}),
		row("saw", "saw", "saw", 0, [4]float64{0, 0.3, 0, 1}, [4]float64{float64(ring), 0.1, 3, 0}), // the saw reads no ring
		row("saw", "saw", "saw", 0, [4]float64{0, 0.5, 1, 0}),
		row("string", "string", "modal", 0.2, [4]float64{0, 0.2, 3, 0}, [4]float64{float64(ring), 0.2, 0, 1}), // nor the string unison
		row("string", "string", "saw", 0.6, [4]float64{float64(ring), 0.6, 0, 1}),
	}
	b := fitBars(io.Discard, rows)
	for _, c := range []struct {
		what      string
		got, want float64
	}{{"unison", b.genes[0], 0.4}, {"ring", b.genes[ring], 0.6}, {"detune, which no line moves", b.genes[1], builtInBars.genes[1]}, {"the wave", b.wave, 0.8}} {
		if math.Abs(c.got-c.want) > 1e-12 {
			t.Errorf("%s's bar %v, want %v", c.what, c.got, c.want)
		}
	}
}

// TestTheHoldsBarsAreARootsFileOfItsNotesModel: bars writes the built-in bars
// as a root's ripbars.toml holds them, each under the key of the field its gene
// sets; a root holds a fit to its bars where they name the notes model it
// loads, and says where it holds to the built-in instead, and why.
func TestTheHoldsBarsAreARootsFileOfItsNotesModel(t *testing.T) {
	none := audio.VoiceFromGenes("modal", make([]float64, audio.VoiceGeneCount))
	for k, r := range redraws {
		genes := make([]float64, audio.VoiceGeneCount)
		genes[k] = 1
		v, moved := audio.VoiceFromGenes("modal", genes), []int{}
		for f := range reflect.TypeFor[audio.VoiceDef]().NumField() {
			if !reflect.ValueOf(*v).Field(f).Equal(reflect.ValueOf(*none).Field(f)) {
				moved = append(moved, f)
			}
		}
		if !slices.Equal(moved, []int{redrawFields()[k]}) {
			t.Errorf("gene %d sets the fields %v, and its bar is named %s, field %d", k, moved, r.key, redrawFields()[k])
		}
	}
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	root := t.TempDir()
	frame, notes := ripmodels.FrameSpec(), ripmodels.NotesSpec()
	frame.Dim, frame.Heads, frame.Layers, frame.FFN = 8, 2, 1, 8
	notes.Cells.Reduce, notes.Cells.Wide, notes.Cells.Cell, notes.Cells.Frame = 2, 3, 4, 5
	saveModel(t, filepath.Join(root, frameFile), frame)
	saveModel(t, filepath.Join(root, notesFile), notes)
	sum, err := fileSum(filepath.Join(root, notesFile))
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	file := filepath.Join(root, barsFile)
	runOrFatal(t, s, &out, "bars "+file+"\n")
	if b, of, err := readBars(file); err != nil || of != builtInBarsNotes || b.wave != builtInBars.wave || !slices.Equal(b.genes, builtInBars.genes) {
		t.Fatalf("the built-in bars read back as %+v of %s (%v)", b, of, err)
	}
	open := func() (holdBars, string) {
		files, err := ResolveFiles(root, "", "")
		if err != nil {
			t.Fatal(err)
		}
		var said bytes.Buffer
		r, err := NewSession(Options{Backend: "null", Out: &said, Files: files})
		if err != nil {
			t.Fatal(err)
		}
		defer teardown(t, r)
		return r.bars, said.String()
	}
	data, _ := os.ReadFile(file)
	ring := geneKey("ring")
	moved := strings.Replace(strings.Replace(string(data), builtInBarsNotes, sum, 1), fmt.Sprintf("ring = %v\n", builtInBars.genes[ring]), "ring = 0.5\n", 1)
	for _, c := range []struct {
		text, says string
		ring       float64
	}{
		{string(data), "not the one loaded, " + sum[:16] + " (built-in used)", builtInBars.genes[ring]},
		{moved, "bars " + file + "\n", 0.5},
		{"", "the root holds no " + barsFile + " (built-in used)", builtInBars.genes[ring]},
	} {
		os.Remove(file)
		if c.text != "" {
			writeFile(t, file, c.text)
		}
		if b, said := open(); b.genes[ring] != c.ring || (b.file == "") != (c.ring != 0.5) || !strings.Contains(said, c.says) {
			t.Errorf("a root holding %q holds to %s, ring %v: %s", c.text, b, b.genes[ring], said)
		}
	}
}

// geneKey is the index of a voice's gene by the key of the field it sets
func geneKey(key string) int {
	for k, r := range redraws {
		if r.key == key {
			return k
		}
	}
	return -1
}

// TestAKindHoldsItsLinesAsItsRowSays: a fit and a round hold each line to the
// voice the models heard on every kind but voice, where none, and to the wave a
// fit names, else to its kind's: a guitar's on the string, every other on none.
func TestAKindHoldsItsLinesAsItsRowSays(t *testing.T) {
	genes := make([]float64, audio.VoiceGeneCount)
	heard := []*audio.VoiceDef{audio.VoiceFromGenes("modal", genes), nil, audio.VoiceFromGenes("saw", genes)}
	for _, c := range []struct {
		kind, wave string
		free       bool
	}{{soundDrums, "", false}, {soundVoice, "", true}, {soundGuitar, "string", false}, {"", "", false}} {
		rp, want := &ripped{kind: c.kind, heard: heard}, heard
		if c.free {
			want = make([]*audio.VoiceDef, len(heard))
		}
		if got := rp.heldTo(); !slices.Equal(got, want) {
			t.Errorf("read as %q: held to %v, want %v", c.kind, got, want)
		}
		if got, named := rp.heldWave(""), rp.heldWave("saw"); got != c.wave || named != "saw" {
			t.Errorf("read as %q: on the %q wave, and %q where the saw is named; want %q", c.kind, got, named, c.wave)
		}
	}
}

// TestAVoiceIsItsOwnLinesNearest: piano chords over a bass line, rendered as a
// corpus renders them and read at their notes as a label states them, hold
// each line's own voice nearer by the fit's measure than any other registered
// voice and than its genes on any other wave: the line alone, and in the loop
// beside the other line at the voice presentVoices hears it play.
func TestAVoiceIsItsOwnLinesNearest(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	const bpm, bars = 110, 2
	chords, bass := audio.Track{Instr: audio.InstrPiano}, audio.Track{Instr: audio.InstrBass}
	for pos := 0; pos < 16*bars; pos += 8 {
		for _, deg := range []int{0, 2, 4} {
			chords.Events = append(chords.Events, audio.Step{Pos: pos, Deg: deg + pos/8, Oct: 3, Dur: 6, Vel: 0.6})
		}
	}
	for pos := 0; pos < 16*bars; pos += 2 {
		bass.Events = append(bass.Events, audio.Step{Pos: pos, Deg: 4 * (pos % 4 / 2), Oct: 1, Dur: 2, Vel: 0.8})
	}
	id, err := s.eng.DefinePattern(&audio.Pattern{Name: "lines", Steps: 16 * bars, Role: audio.RoleMelody, Tracks: []audio.Track{chords, bass}})
	if err != nil {
		t.Fatal(err)
	}
	timeline := make([][audio.MusicSlots]audio.PatternID, bars)
	heads := make([]audio.BarHead, bars)
	for b := range timeline {
		timeline[b][1], heads[b] = id, audio.BarHead{BPM: bpm}
	}
	render := func(only []audio.InstrumentType) []float64 {
		x, err := s.eng.RenderLines(timeline, bpm, audio.Meter{}, audio.DefaultRootNote, audio.ScaleMajor, nil, 1, only)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	frame := func(at int) float64 {
		return math.Round(float64(at)/audio.AudioSampleRate/audio.RipFrameSec) * audio.RipFrameSec
	}
	instrs := []audio.InstrumentType{audio.InstrPiano, audio.InstrBass}
	lines := make([]fitPart, len(instrs))
	for _, e := range audio.ExpectedEvents(timeline, heads, audio.DefaultRootNote, audio.ScaleMajor, nil) {
		i := slices.Index(instrs, e.Instr)
		lines[i].notes = append(lines[i].notes, audio.RipNote{Start: frame(e.At), End: frame(e.At + e.For), MIDI: e.MIDI, Vel: e.Vel})
	}
	mix := &fitScene{x: render(nil), rate: audio.AudioSampleRate, lines: slices.Clone(lines)}
	mix.presentVoices(6)
	for i, in := range instrs {
		name := audio.InstrumentName(in)
		own := voiceFromGenome(voiceGenome(audio.VoiceDefByName(name)))
		others := map[string]*audio.VoiceDef{}
		for _, v := range audio.RegisteredVoices() {
			if v.Name != name {
				others[v.Name] = voiceFromGenome(voiceGenome(v))
			}
		}
		for _, w := range audio.VoiceWaves {
			if w != own.Wave {
				others[w+" wave"] = voiceFromGenome(voiceGenome(audio.VoiceFromGenes(w, own.Genes())))
			}
		}
		alone := &fitScene{x: render([]audio.InstrumentType{in}), rate: audio.AudioSampleRate, lines: []fitPart{{notes: lines[i].notes}}}
		for _, c := range []struct {
			heard string
			sc    *fitScene
			line  int
		}{{"alone", alone, 0}, {"beside the other line", mix, i}} {
			targets := c.sc.targets(c.line, 6)
			d := fitDistance(own, lines[i].notes, targets, 0)
			for other, v := range others {
				if o := fitDistance(v, lines[i].notes, targets, 0); o <= d {
					t.Errorf("the %s line %s reads %.4f from its own voice and %.4f from the %s", name, c.heard, d, o, other)
				}
			}
		}
	}
}

// TestALabelServesReportedNotesFirstAndATruthNoteOnce: a strike is right when
// a truth note of its pitch starts within the matcher's window of it; a truth
// note answers one strike, the nearest, a reported note before a dropped
// strike; and a truth off the recording's clock is placed by the map the rip's
// notes fit.
func TestALabelServesReportedNotesFirstAndATruthNoteOnce(t *testing.T) {
	sec := func(frame int) float64 { return float64(frame) * audio.RipFrameSec }
	r := &audio.Rip{Strikes: []audio.RipStrike{
		{Frame: 100, MIDI: 60},                 // dropped, on the truth's frame
		{Frame: 104, MIDI: 60, Reported: true}, // reported, four frames late: served first
		{Frame: 200, MIDI: 64, Reported: true}, // two reported strikes of one truth note:
		{Frame: 203, MIDI: 64, Reported: true}, // the nearer answers it
		{Frame: 300, MIDI: 67},                 // a dropped strike of a note nothing reported
		{Frame: 400, MIDI: 72, Reported: true}, // a semitone off the truth at its start
		{Frame: 500, MIDI: 55, Reported: true}, // past the window
	}}
	truth := []audio.RipNote{{Start: sec(100), MIDI: 60}, {Start: sec(202), MIDI: 64}, {Start: sec(300), MIDI: 67}, {Start: sec(400), MIDI: 71}, {Start: sec(500) + 0.2, MIDI: 55}}
	want := []bool{false, true, false, true, true, false, false}
	if right, unanswered := rightStrikes(r, truth, true); !slices.Equal(right, want) || unanswered != 2 {
		t.Errorf("labels %v with %d note(s) unanswered, want %v with 2", right, unanswered, want)
	}
	// the truth three seconds late and a tone down, the rip's notes where it was
	late := make([]audio.RipNote, len(truth))
	for i, n := range truth {
		r.Notes = append(r.Notes, audio.RipNote{Start: n.Start, End: n.Start + 0.1, MIDI: n.MIDI})
		late[i] = audio.RipNote{Start: n.Start + 3, End: n.Start + 3.1, MIDI: n.MIDI - 2}
	}
	if right, unanswered := rightStrikes(r, late, false); !slices.Equal(right, want) || unanswered != 2 {
		t.Errorf("a truth off the clock labels %v with %d note(s) unanswered, want %v with 2", right, unanswered, want)
	}
}

// TestATruthCountsNoNoteOutsideTheRipsPitches: a truth's notes at pitches the
// rip's front end does not tell apart are left out of its count, so a rip of
// E1 to C7 is not held to a B0 or an A7 that a rip of the piano's pitches is;
// a truth off the clock and a tone down is judged where the rip would hear it.
func TestATruthCountsNoNoteOutsideTheRipsPitches(t *testing.T) {
	note := func(sec float64, midi int) audio.RipNote {
		return audio.RipNote{Start: sec, End: sec + 0.1, MIDI: midi}
	}
	e1c7 := audio.RipRange{Min: audio.RipMinMIDI, Max: audio.RipMaxMIDI}
	r := &audio.Rip{Range: e1c7, Notes: []audio.RipNote{note(1, 60), note(2, 62), note(3, 64), note(4, 65), note(5, 67)}}
	given := append(slices.Clone(r.Notes), note(1.5, 23), note(2.5, 105))
	for _, c := range []struct {
		pitches audio.RipRange
		want    noteCount
	}{{e1c7, noteCount{5, 5, 5}}, {audio.RipPiano, noteCount{5, 7, 5}}} {
		r.Range = c.pitches
		if ag, heard := matchHeard(r, given, true); everyNote(ag) != c.want || len(heard) != c.want.given {
			t.Errorf("a rip of %v counts %+v of %d note(s), want %+v", c.pitches, everyNote(ag), len(heard), c.want)
		}
	}
	r.Range = e1c7
	late := []audio.RipNote{note(4.5, 25), note(5.5, 27)} // a tone up they are a G0, which the rip cannot report, and an F1, which it missed
	for _, n := range r.Notes {
		late = append(late, note(n.Start+3, n.MIDI-2))
	}
	if ag, heard := matchHeard(r, late, false); ag.Shift != 2 || everyNote(ag) != (noteCount{5, 6, 5}) || len(heard) != 6 {
		t.Errorf("a truth a tone down counts %+v of %d note(s) transposed %+d, want 5 of 6 given", everyNote(ag), len(heard), ag.Shift)
	}
}

// TestATruthAsksNothingWhereItsLabelIsLeftOpen: what a rip has at a note or a hit
// its label leaves out, one a place, or in a stretch that asks nothing of a part is
// neither found nor false; what is given is matched first and stands, a stretch is
// its own part's among what is given, and a row left out that names no pitch is a
// strike's, whatever its key. A label that leaves nothing open is read as before.
func TestATruthAsksNothingWhereItsLabelIsLeftOpen(t *testing.T) {
	sec := func(frame int) float64 { return float64(frame) * audio.RipFrameSec }
	note := func(frame, midi int, instr string) corpusEvent {
		return corpusEvent{Frame: frame, End: frame + 20, Drum: -1, MIDI: midi, Instr: instr}
	}
	at := func(frame int) *int { return &frame }
	bare := corpusLoop{Frames: 900, Events: []corpusEvent{note(100, 60, "guitar"), note(400, 64, "guitar"), note(450, 67, "guitar"), note(460, 40, "bass"), note(600, 62, "guitar"),
		{Frame: 100, Key: 36}, {Frame: 450, Drum: 1, Key: 38}, {Frame: 600, Drum: 2, Key: 42}}}
	left := bare
	left.Left = []leftHit{{Frame: 200, Drum: -1, Key: 60, MIDI: 60}, {Frame: 200, Drum: 1, Key: 38}, {Frame: 300, Drum: -1, Key: 45}}
	both := left
	both.Unasked = []openStretch{{at(400), at(500), "guitar", "two readers differ"}, {at(440), at(500), "kit", "a roll"}}
	r := &audio.Rip{BPM: 120, Params: audio.RipParams{OnsetGap: 0.05}}
	for _, n := range [][2]int{{100, 60}, {203, 60}, {207, 60}, {200, 61}, {300, 45}, {398, 64}, {450, 67}, {460, 40}, {480, 70}, {500, 70}, {399, 71}} {
		r.Notes = append(r.Notes, audio.RipNote{Start: sec(n[0]), End: sec(n[0] + 20), MIDI: n[1], Bass: n[1] < audio.RipBassTop})
	}
	for _, h := range [][2]int{{100, 0}, {200, 0}, {202, 1}, {206, 1}, {300, int(audio.InstrTom)}, {450, 1}, {470, 2}, {500, 2}, {600, 2}} {
		r.Drums = append(r.Drums, audio.RipHit{Start: sec(h[0]), Drum: audio.InstrumentType(h[1])})
		r.Struck = append(r.Struck, audio.RipHit{Start: sec(h[0]), Drum: -1})
	}
	for _, c := range []struct {
		name                          string
		lab                           corpusLoop
		notes, lines, pieces, instant noteCount
	}{
		{"nothing left open", bare, noteCount{4, 5, 11}, noteCount{3, 3, 9}, noteCount{3, 3, 9}, noteCount{3, 3, 8}},
		{"left", left, noteCount{4, 5, 10}, noteCount{3, 3, 8}, noteCount{3, 3, 7}, noteCount{3, 3, 6}},
		{"left and unasked", both, noteCount{2, 3, 7}, noteCount{2, 2, 6}, noteCount{2, 2, 5}, noteCount{2, 2, 4}},
	} {
		lab, open, err := c.lab.open()
		if err != nil || (open == nil) != (c.name == "nothing left open") {
			t.Fatalf("%s: opened as %+v, %v", c.name, open, err)
		}
		ag := audio.MatchNotes(r.Notes, lab.notes(), true)
		asked := open.notes(ag)
		if got := everyNote(asked); got != c.notes || len(asked.All.OnlyA) != got.heard-got.hits || !reflect.DeepEqual(asked.All.Pairs, ag.All.Pairs) {
			t.Errorf("%s: notes %+v with %d false, want %+v", c.name, got, len(asked.All.OnlyA), c.notes)
		}
		if got := agreed(asked); got != c.notes {
			t.Errorf("%s: line by line %+v, want %+v", c.name, got, c.notes)
		}
		for pieces, want := range map[bool]noteCount{false: c.lines, true: c.pieces} {
			var got noteCount
			for _, l := range open.hits(audio.MatchHits(r.Hits(), lab.hits(), 0.05, true), open.left(pieces), 0.05).Drums {
				if got = got.plus(noteCount{l.Matched, l.B, l.A}); len(l.OnlyA) != l.A-l.Matched {
					t.Errorf("%s: %d hits heard, %d matched and %d false", c.name, l.A, l.Matched, len(l.OnlyA))
				}
			}
			if got != want {
				t.Errorf("%s: hits, by piece %v, %+v, want %+v", c.name, pieces, got, want)
			}
		}
		if got := countStruck(r, lab.strikes(), open, 0.05, true, 1).by; got != c.instant {
			t.Errorf("%s: strikes by instant %+v, want %+v", c.name, got, c.instant)
		}
	}
}

// TestTruthAndTuneTruthPassOverWhatALabelLeavesOut: a rip against a label of its own
// notes and hits less one of each has one false note and one false hit, and none
// where the label's left names them, by both verbs, its stages too; a stretch that
// names none is refused by both, by the label's name, its row and why.
func TestTruthAndTuneTruthPassOverWhatALabelLeavesOut(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	list, r, lab := crescendoTruth(t, s)
	s.rip = audio.DefaultRipParams()
	dir := filepath.Dir(list)
	n := slices.IndexFunc(lab.Events, func(e corpusEvent) bool { return e.MIDI > 0 })
	h := slices.IndexFunc(lab.Events, func(e corpusEvent) bool { return e.Drum == int(audio.InstrSnare) })
	closed, open := lab, lab
	closed.Events = nil
	for i, e := range lab.Events {
		if i != n && i != h {
			closed.Events = append(closed.Events, e)
		}
	}
	open.Events = closed.Events
	open.Left = []leftHit{{Frame: lab.Events[n].Frame, Drum: -1, MIDI: lab.Events[n].MIDI}, {Frame: lab.Events[h].Frame, Drum: lab.Events[h].Drum, Key: 38}}
	for name, l := range map[string]corpusLoop{"closed.json": closed, "open.json": open} {
		if err := writeJSON(filepath.Join(dir, name), l); err != nil {
			t.Fatal(err)
		}
	}
	writeFile(t, list, "loop.wav\tclosed.json\tclosed\ttimed\nloop.wav\topen.json\topen\ttimed\n")
	takes, _, err := readTruthList(list, analysisEar{}, "", "")
	if err != nil {
		t.Fatal(err)
	}
	s.rips["loop"] = &ripped{rip: r}
	for i, extra := range []int{1, 0} {
		snd, err := takes[i].sound()
		if err != nil {
			t.Fatal(err)
		}
		c, err := takes[i].count(snd, s.rip, s.lead)
		if err != nil {
			t.Fatal(err)
		}
		notes, hits := len(closed.notes()), len(closed.hits())
		if c.notes != (noteCount{notes, notes, notes + extra}) || c.drums != (noteCount{hits, hits, hits + extra}) || total(c.stages.Added) != extra || total(c.stages.HitsAdded) != extra {
			t.Errorf("%s: notes %+v, hits %+v, by stage %v and %v, want %d and %d found and %d false of each", takes[i].truthFile, c.notes, c.drums, c.stages.Added, c.stages.HitsAdded, notes, hits, extra)
		}
		out.Reset()
		runOrFatal(t, s, &out, fmt.Sprintf("truth loop %s timed\n", filepath.Join(dir, takes[i].truthFile)))
		if want := fmt.Sprintf("notes  %d heard as given, given %d, loop %d, ", notes, notes, notes+extra); !strings.Contains(out.String(), want) || strings.Contains(out.String(), "the label asks nothing at 1 note(s) and 1 strike(s)") != (extra == 0) {
			t.Errorf("no %q, or what the label asks nothing of unsaid, of %s:\n%s", want, takes[i].truthFile, out.String())
		}
	}
	for row, why := range map[string]string{
		`{"from":1,"to":9,"part":"drums","why":""}`:   `unasked row 2: "drums" is no part, want one of guitar, bass, piano, voice, other, kit`,
		`{"from":9,"to":9,"part":"kit","why":""}`:     "unasked row 2: want from and to, two whole frames, the first under the second",
		`{"from":-1,"to":9,"part":"kit","why":""}`:    "unasked row 2: want from and to",
		`{"start":1,"to":9,"part":"kit","why":""}`:    "unasked row 2: want from and to",
		`{"from":1.5,"to":9,"part":"kit","why":""}`:   "cannot unmarshal number 1.5",
		`{"from":"one","to":9,"part":"kit","why":""}`: "cannot unmarshal string",
	} {
		writeFile(t, filepath.Join(dir, "bad.json"), `{"frames":90,"events":[],"unasked":[{"from":0,"to":5,"part":"other","why":""},`+row+`]}`)
		writeFile(t, list, "loop.wav\tbad.json\tbad\ttimed\n")
		if _, _, err := readTruthList(list, analysisEar{}, "", ""); err == nil || !strings.HasPrefix(err.Error(), "bad.json: ") || !strings.Contains(err.Error(), why) {
			t.Errorf("a list's label with %s: %v, want it refused: %s", row, err, why)
		}
		if err := Execute(s, "truth loop "+filepath.Join(dir, "bad.json")+" timed"); err == nil || !strings.Contains(err.Error(), "bad.json: ") || !strings.Contains(err.Error(), why) {
			t.Errorf("truth of a label with %s: %v, want it refused: %s", row, err, why)
		}
	}
}

// TestAFalseNoteIsReadByWhatItSoundsBeside: a note heard that no note given
// answers is read against the notes given sounding as it starts: a harmonic over
// one, one's pitch rung again, a semitone or two beside, at C6 or over, else the rest.
func TestAFalseNoteIsReadByWhatItSoundsBeside(t *testing.T) {
	note := func(sec, end float64, midi int) audio.RipNote { return audio.RipNote{Start: sec, End: end, MIDI: midi} }
	given := []audio.RipNote{note(0, 2, 48), note(4, 4.5, 60)}
	heard := []audio.RipNote{note(0, 0.5, 48), note(1, 1.2, 67), note(1.2, 1.5, 48), note(1.4, 1.6, 50), note(3, 3.2, 86), note(3.5, 3.7, 55), note(4, 4.5, 60)}
	ag := audio.MatchNotes(heard, given, true)
	if got, want := unsaid(ag, given), [len(unsaidKinds)]int{1, 1, 1, 1, 1}; got != want {
		t.Errorf("a twelfth over a held C3, the C3 again, a D3 beside it, a D6 and a G3 alone read %v, want %v", got, want)
	}
}

// TestNotesFoundAreCountedByHowLoudTheyWereGiven: the notes a truth gives a
// velocity are counted by how far each lies under its loudest, in bands of 6 dB,
// found against given; a note given none is in no band.
func TestNotesFoundAreCountedByHowLoudTheyWereGiven(t *testing.T) {
	note := func(sec float64, vel float64) audio.RipNote {
		return audio.RipNote{Start: sec, End: sec + 0.2, MIDI: 60, Vel: vel}
	}
	given := []audio.RipNote{note(0, 1), note(1, 0.9), note(2, 0.4), note(3, 0.2), note(4, 0.05), note(5, -1)}
	ag := audio.MatchNotes([]audio.RipNote{note(0, 1), note(2, 1), note(5, 1)}, given, true)
	if got, want := byLoudness(ag, given), [len(loudBands)]noteCount{{1, 2, 0}, {1, 1, 0}, {0, 1, 0}, {0, 1, 0}}; got != want {
		t.Errorf("notes found by loudness %v, want %v", got, want)
	}
}

// TestASungNoteIsFoundWhereItsCentsPutIt: a label's note whose cents' median lies
// over half a semitone from its cell is read at the semitone they put its sound
// on; a label none of whose notes moves gives no such notes.
func TestASungNoteIsFoundWhereItsCentsPutIt(t *testing.T) {
	sung := func(midi int, cents ...float64) corpusEvent {
		return corpusEvent{Frame: 10, End: 20, Drum: -1, MIDI: midi, Vel: -1, Wave: -1, Family: -1, Cents: cents}
	}
	lab := corpusLoop{Events: []corpusEvent{sung(60, 70, math.NaN(), 80, 60), sung(64, 20, 30), sung(67, -90, -80, -120), {Frame: 5, Drum: 0, Wave: -1}}}
	notes, moved := lab.sounding()
	if pitches := []int{notes[0].MIDI, notes[1].MIDI, notes[2].MIDI}; moved != 2 || len(notes) != 3 || !slices.Equal(pitches, []int{61, 64, 66}) {
		t.Errorf("sounding %v, %d moved, want 61, 64 and 66 with two moved", pitches, moved)
	}
	if notes, moved := (corpusLoop{Events: []corpusEvent{sung(64, 20, 30)}}).sounding(); notes != nil || moved != 0 {
		t.Errorf("a label whose notes all sound on their cells gives %v, %d moved, want none", notes, moved)
	}
}

// TestRenderAndCorpusWriteWhatTheEngineHears: render writes the slots' music to a
// WAV the rip reads back at the transport's tempo, and corpus writes loops with
// their frames and labeled events in the layout the trainer reads.
func TestRenderAndCorpusWriteWhatTheEngineHears(t *testing.T) {
	dir := t.TempDir()
	wav := filepath.Join(dir, "slots.wav")
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, fmt.Sprintf(`
! render %s                           # nothing slotted
builtin pattern
bpm 128
slot 0 beat_basic
render %s 4
corpus %s 2 2
`, wav, wav, filepath.Join(dir, "corpus")))
	f, err := os.Open(wav)
	if err != nil {
		t.Fatal(err)
	}
	r, err := audio.Ripper{Params: s.rip, FrontEnd: audio.RipTestHarness()}.WAV(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	if d := r.BPM - 128; d < -2 || d > 2 {
		t.Errorf("the rendered slots rip at %d bpm, want 128", r.BPM)
	}
	for _, name := range []string{"corpus.json", "loop_000.wav", "loop_000.bands", "loop_001.json"} {
		if _, err := os.Stat(filepath.Join(dir, "corpus", name)); err != nil {
			t.Errorf("corpus lacks %s", name)
		}
	}
	var m corpusManifest
	data, _ := os.ReadFile(filepath.Join(dir, "corpus", "corpus.json"))
	if frames, whole := bandsLength(filepath.Join(dir, "corpus", "loop_000.bands")); json.Unmarshal(data, &m) != nil || m.Layout != audio.RipLayout || !whole || frames == 0 {
		t.Errorf("corpus.json states layout %d, want %d; loop_000.bands holds %d band frames whole %v", m.Layout, audio.RipLayout, frames, whole)
	}
	lab, err := os.ReadFile(filepath.Join(dir, "corpus", "loop_000.json"))
	if err != nil || !strings.Contains(string(lab), "\"events\"") || !strings.Contains(string(lab), "\"voice\"") {
		t.Errorf("loop_000.json: %v\n%.200s", err, lab)
	}
}

// TestCodecsKeepALoopInTime: a loop through any corpus codec at each of its rates comes
// back its own length with its sound where it was, or its labels would be off by the
// codec's delay.
func TestCodecsKeepALoopInTime(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("no ffmpeg")
	}
	x := make([]float64, 4*audio.AudioSampleRate)
	for i := 2 * audio.AudioSampleRate; i < 2*audio.AudioSampleRate+audio.AudioSampleRate/5; i++ {
		x[i] = 0.5 * math.Sin(2*math.Pi*440*float64(i)/audio.AudioSampleRate)
	}
	first := func(y []float64) int { return slices.IndexFunc(y, func(v float64) bool { return math.Abs(v) > 0.1 }) }
	for _, c := range corpusCodecs {
		for _, kbps := range c.kbps {
			y, err := codecPass(x, audio.AudioSampleRate, corpusCodec{c.name, kbps, c.ext})
			if err != nil {
				t.Fatal(err)
			}
			if d := first(y) - first(x); len(y) != len(x) || d < -220 || d > 220 { // 5 ms, under half a frame
				t.Errorf("%s at %d kbps: %d samples of %d, its sound %d samples off", c.name, kbps, len(y), len(x), d)
			}
		}
	}
}

// TestALabelNamesTheCodecItsSoundWentThrough: of a coded corpus's recordings the one
// whose label names a codec holds the frames of its sound through that codec at that
// rate, the other the frames it has uncoded, and a labels pass writes both labels
// again; a rendered loop's frames are the uncoded ones where its label names none.
func TestALabelNamesTheCodecItsSoundWentThrough(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("no ffmpeg")
	}
	dir := t.TempDir()
	list := heardTakes(t, dir)
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	at := func(c string) string { return filepath.Join(dir, c) }
	const rendered = "\ncorpus %[2]s 4 1 nowav seed 4\ncorpus %[3]s 4 1 codec nowav seed 4\n"
	runOrFatal(t, s, &out, fmt.Sprintf("corpus %[1]s from %[4]s codec"+rendered, at("heard"), at("plain"), at("coded"), list))
	read := func(c string, i int, ext string) []byte {
		data, err := os.ReadFile(filepath.Join(at(c), fmt.Sprintf("loop_%03d%s", i, ext)))
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	said := func(c string, i int) corpusLoop {
		var l corpusLoop
		if err := json.Unmarshal(read(c, i, ".json"), &l); err != nil {
			t.Fatal(err)
		}
		return l
	}
	coded := map[string]int{}
	for i := range 2 {
		l := said("heard", i)
		f, err := os.Open(filepath.Join(dir, l.Source))
		if err != nil {
			t.Fatal(err)
		}
		x, rate, err := audio.ReadWAV(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		if l.Codec != nil {
			coded["heard"]++
			for _, c := range corpusCodecs {
				if c.name == l.Codec.Name {
					l.Codec.ext = c.ext
				}
			}
			if x, err = codecPass(x, rate, *l.Codec); err != nil {
				t.Fatal(err)
			}
		}
		if err := writeRows(filepath.Join(dir, "want"), audio.BandFrames(x, rate)); err != nil {
			t.Fatal(err)
		}
		if want, _ := os.ReadFile(filepath.Join(dir, "want")); !bytes.Equal(read("heard", i, ".bands"), want) {
			t.Errorf("%s: its frames are not its sound's through %+v", l.Source, l.Codec)
		}
	}
	for i := range 4 {
		l := said("coded", i)
		if l.Codec != nil {
			coded["rendered"]++
		}
		if same := bytes.Equal(read("coded", i, ".bands"), read("plain", i, ".bands")); same != (l.Codec == nil) {
			t.Errorf("loop %d names the codec %+v, its frames the uncoded ones: %v", i, l.Codec, same)
		}
	}
	if coded["heard"] != 1 || coded["rendered"] == 0 || coded["rendered"] == 4 {
		t.Fatalf("%v of 2 heard and 4 rendered loops coded: the test needs some of each", coded)
	}
	before := [][]byte{read("heard", 0, ".json"), read("heard", 1, ".json"), read("coded", 0, ".json"), read("coded", 1, ".json")}
	runOrFatal(t, s, &out, fmt.Sprintf("corpus %s from %s codec labels\ncorpus %s 4 1 codec nowav seed 4 labels\n", at("heard"), list, at("coded")))
	for k, want := range before {
		if got := read([]string{"heard", "coded"}[k/2], k%2, ".json"); !bytes.Equal(got, want) {
			t.Errorf("a labels pass wrote\n%.300s\nwant\n%.300s", got, want)
		}
	}
}

// TestACorpusGoesOnWhereItStopped: parts rendered apart and an export run again
// over them keep every loop on disk and write the rest, byte for byte, as one
// unbroken export does; only the last, whole export writes corpus.json.
func TestACorpusGoesOnWhereItStopped(t *testing.T) {
	dir := t.TempDir()
	one, parts := filepath.Join(dir, "one"), filepath.Join(dir, "parts")
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, fmt.Sprintf(`
builtin pattern
corpus %[1]s 5 1 aug nowav
corpus %[2]s 5 1 aug nowav part 0/2
corpus %[2]s 5 1 aug nowav part 1/2
`, one, parts))
	if _, err := os.Stat(filepath.Join(parts, "corpus.json")); err == nil {
		t.Error("a part wrote corpus.json")
	}
	kept := filepath.Join(parts, "loop_001.json")
	if err := os.WriteFile(kept, []byte("kept"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(parts, "loop_003.json")); err != nil { // stopped before its label
		t.Fatal(err)
	}
	runOrFatal(t, s, &out, fmt.Sprintf("corpus %s 5 1 aug nowav\n", parts))
	files, err := os.ReadDir(one)
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range files {
		want, _ := os.ReadFile(filepath.Join(one, f.Name()))
		got, _ := os.ReadFile(filepath.Join(parts, f.Name()))
		if f.Name() == "loop_001.json" {
			want = []byte("kept")
		}
		if !bytes.Equal(got, want) {
			t.Errorf("%s differs from one unbroken export's", f.Name())
		}
	}
}

// TestLabelsWritesWhatTheExportWrote: corpus ... labels writes every label and
// the layout as the export of its line did, byte for byte, a loop of two sections
// heard and raised as the export heard it, over labels cut short, changed and
// gone, in parts too, and writes no frames. A loop with no frames on disk is
// labeled all the same, its length the render's, and the layout is left.
func TestLabelsWritesWhatTheExportWrote(t *testing.T) {
	dir := t.TempDir()
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	at := func(name string) string { return filepath.Join(dir, name) }
	line := fmt.Sprintf("corpus %s 6 2 aug meters overlaps glide nowav seed 2", dir)
	runOrFatal(t, s, &out, line+"\n")
	if !strings.Contains(out.String(), "the softer raised") {
		t.Fatalf("no loop of two sections raised: %s", out.String())
	}
	files, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	want, stamps, moving := map[string][]byte{}, map[string]time.Time{}, false
	for _, f := range files {
		want[f.Name()], _ = os.ReadFile(at(f.Name()))
		info, _ := f.Info()
		stamps[f.Name()], moving = info.ModTime(), moving || bytes.Contains(want[f.Name()], []byte(`"cents":[`))
	}
	if len(want) != 13 || !moving {
		t.Fatalf("%d file(s), a note that moves labeled: %v", len(want), moving)
	}
	writeFile(t, at("loop_000.json"), string(want["loop_000.json"][:40]))
	writeFile(t, at("loop_001.json"), strings.ReplaceAll(string(want["loop_001.json"]), `"family":`, `"was":`))
	os.Remove(at("loop_002.json"))
	os.Remove(at("corpus.json"))
	runOrFatal(t, s, &out, line+" labels part 0/2\n"+line+" part 1/2 labels\n")
	if _, err := os.Stat(at("corpus.json")); err == nil {
		t.Error("a part wrote corpus.json")
	}
	runOrFatal(t, s, &out, line+" labels\n")
	for name, data := range want {
		got, _ := os.ReadFile(at(name))
		info, err := os.Stat(at(name))
		if !bytes.Equal(got, data) {
			t.Errorf("%s differs from the export's", name)
		}
		if strings.HasSuffix(name, ".bands") && (err != nil || !info.ModTime().Equal(stamps[name])) {
			t.Errorf("%s was written again", name)
		}
	}
	for _, name := range []string{"loop_004.bands", "loop_004.json", "corpus.json"} {
		os.Remove(at(name))
	}
	out.Reset()
	runOrFatal(t, s, &out, line+" labels\n")
	got, _ := os.ReadFile(at("loop_004.json"))
	_, err = os.Stat(at("corpus.json"))
	if !bytes.Equal(got, want["loop_004.json"]) || err == nil || !strings.Contains(out.String(), "wrote 6 loop(s)") || !strings.Contains(out.String(), "1 with no frames whole on disk") {
		t.Errorf("a loop with no frames: its label as the export's %v, the layout %v:\n%s", bytes.Equal(got, want["loop_004.json"]), err, out.String())
	}
}

// TestACorpusFromTakesABatchAfterItsLoops: a batch joining a corpus of
// recordings numbers its loops after those on disk, which stay; a MIDI file of
// toms alone is skipped, a tom beside a kick an onset of no drum and no pitch;
// the list's family labels a recording's notes, every strike the drums'. Under
// labels its loops are labeled again, frames kept.
func TestACorpusFromTakesABatchAfterItsLoops(t *testing.T) {
	dir := t.TempDir()
	corpus, list := filepath.Join(dir, "corpus"), filepath.Join(dir, "list.csv")
	notes := func(on byte, keys ...byte) []byte { // a type-0 file of the keys, one at each beat, on's channel
		var ev []byte
		for _, k := range keys {
			ev = append(ev, 0x00, on, k, 100, 0x83, 0x60, on-0x10, k, 0)
		}
		ev = append(ev, 0x00, 0xFF, 0x2F, 0)
		head := []byte{'M', 'T', 'h', 'd', 0, 0, 0, 6, 0, 0, 0, 1, 0x01, 0xE0, 'M', 'T', 'r', 'k', 0, 0, 0, byte(len(ev))}
		return append(head, ev...)
	}
	add := func(name string, on byte, keys ...byte) {
		f, err := os.Create(filepath.Join(dir, name+".wav"))
		if err != nil {
			t.Fatal(err)
		}
		audio.WriteWAV(f, make([]float64, 3*audio.AudioSampleRate))
		f.Close()
		if err := os.WriteFile(filepath.Join(dir, name+".mid"), notes(on, keys...), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	csv := "audio_filename,midi_filename,family\n"
	for _, name := range []string{"a", "b", "c", "d"} {
		csv += name + ".wav," + name + ".mid,guitar\n"
	}
	if err := os.WriteFile(list, []byte(csv), 0o644); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	add("a", 0x99, 36, 48)
	add("c", 0x99, 43, 45)
	runOrFatal(t, s, &out, fmt.Sprintf("corpus %s from %s\n", corpus, list))
	if !strings.Contains(out.String(), "skipped 1") {
		t.Errorf("the toms alone were not skipped:\n%s", out.String())
	}
	first, _ := os.ReadFile(filepath.Join(corpus, "loop_000.json"))
	add("b", 0x99, 38)
	add("d", 0x90, 64)
	runOrFatal(t, s, &out, fmt.Sprintf("corpus %s from %s\n", corpus, list))
	var m corpusManifest
	data, _ := os.ReadFile(filepath.Join(corpus, "corpus.json"))
	if json.Unmarshal(data, &m) != nil || m.Loops != 3 || m.Layout != audio.RipLayout {
		t.Fatalf("corpus.json: %s, want 3 loops of layout %d", data, audio.RipLayout)
	}
	var sources []string
	for i := range m.Loops {
		data, _ := os.ReadFile(filepath.Join(corpus, fmt.Sprintf("loop_%03d.json", i)))
		var l corpusLoop
		if err := json.Unmarshal(data, &l); err != nil {
			t.Fatal(err)
		}
		sources = append(sources, l.Source)
		if l.Source == "a.wav" && (len(l.Events) != 2 || l.Events[1].Drum != -1 || l.Events[1].MIDI != 0 || l.Events[0].Family != familyIndex("drums") || l.Events[1].Family != familyIndex("drums") || l.Events[0].Key != 36 || l.Events[1].Key != 48) {
			t.Errorf("a's kick and tom read %+v, want the tom an onset of drum -1, midi 0, both the drums' and each under its key", l.Events)
		}
		if l.Source == "d.wav" && (len(l.Events) != 1 || l.Events[0].MIDI != 64 || l.Events[0].Family != familyIndex("guitar")) {
			t.Errorf("d's note reads %+v, want E4 the guitar's", l.Events)
		}
		if i == 0 && !bytes.Equal(data, first) {
			t.Error("the loop on disk was written again")
		}
	}
	byLoop := slices.Clone(sources)
	if slices.Sort(sources); !slices.Equal(sources, []string{"a.wav", "b.wav", "d.wav"}) {
		t.Errorf("loops of %v, want a, b and d once each", sources)
	}
	frames, _ := filepath.Glob(filepath.Join(corpus, "*.bands"))
	stamps := map[string]time.Time{}
	for _, name := range frames {
		info, _ := os.Stat(name)
		stamps[name] = info.ModTime()
	}
	writeFile(t, list, strings.ReplaceAll(csv, "guitar", "piano"))
	for _, name := range []string{"a", "b", "d"} {
		os.Remove(filepath.Join(dir, name+".wav"))
	}
	runOrFatal(t, s, &out, fmt.Sprintf("corpus %s from %s labels\n", corpus, list))
	for i := range m.Loops {
		data, _ := os.ReadFile(filepath.Join(corpus, fmt.Sprintf("loop_%03d.json", i)))
		var l corpusLoop
		if err := json.Unmarshal(data, &l); err != nil {
			t.Fatal(err)
		}
		if l.Source != byLoop[i] || l.Frames == 0 {
			t.Errorf("loop %d labeled again as %q of %d frame(s), want %q", i, l.Source, l.Frames, byLoop[i])
		}
		if l.Source == "d.wav" && (len(l.Events) != 1 || l.Events[0].Family != familyIndex("piano")) {
			t.Errorf("d's note reads %+v under labels, want the list's piano", l.Events)
		}
	}
	for name, was := range stamps {
		if info, err := os.Stat(name); err != nil || !info.ModTime().Equal(was) {
			t.Errorf("%s was written again under labels", name)
		}
	}
	if !strings.Contains(out.String(), "wrote the labels of 3 recording(s)") {
		t.Errorf("labels did not say what it wrote:\n%s", out.String())
	}
}

// TestACorpusFromListWhoseVelocitiesSayNothingAsksNone: a list's velocity
// column holds a word for each recording: none labels every note and hit of it
// at velocity -1, which asks the velocity head nothing, an empty cell at its
// MIDI's, and a word velocityWords has no row for is refused, naming those it
// has. Under labels the column's word labels a corpus heard before.
func TestACorpusFromListWhoseVelocitiesSayNothingAsksNone(t *testing.T) {
	dir := t.TempDir()
	at := func(name string) string { return filepath.Join(dir, name) }
	notes := []audio.RipNote{{Start: 0.2, End: 0.6, MIDI: 60, Vel: 0.8}, {Start: 0.9, End: 1.3, MIDI: 64, Vel: 0.4}}
	hits := []audio.RipHit{{Start: 0.5, Drum: audio.InstrKick, Vel: 0.6}}
	var mid bytes.Buffer
	if err := audio.WriteMIDI(&mid, notes, nil, hits, 120, audio.Meter{}); err != nil {
		t.Fatal(err)
	}
	score, err := audio.ReadMIDI(bytes.NewReader(mid.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	var midi []float64 // the MIDI's velocities as a label gives them: its notes', then its hits'
	for _, n := range score.Notes {
		midi = append(midi, n.Vel)
	}
	for _, h := range score.Hits {
		midi = append(midi, h.Vel)
	}
	for _, name := range []string{"a", "b"} {
		writeFile(t, at(name+".mid"), mid.String())
		f, err := os.Create(at(name + ".wav"))
		if err != nil {
			t.Fatal(err)
		}
		audio.WriteWAV(f, make([]float64, 2*audio.AudioSampleRate))
		f.Close()
	}
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	corpus := at("corpus")
	velocities := func() map[string][]float64 { // each recording's label's velocities, in its order
		got := map[string][]float64{}
		for i := range 2 {
			var l corpusLoop
			data, _ := os.ReadFile(filepath.Join(corpus, fmt.Sprintf("loop_%03d.json", i)))
			if err := json.Unmarshal(data, &l); err != nil {
				t.Fatal(err)
			}
			for _, e := range l.Events {
				got[l.Source] = append(got[l.Source], e.Vel)
			}
		}
		return got
	}
	none := slices.Repeat([]float64{-1}, len(midi))
	for _, c := range []struct {
		a, b, line, unheard string // the words, the line's last word and the recording whose velocities say nothing
	}{{"none", "", "", "a.wav"}, {"", "none", " labels", "b.wav"}} {
		writeFile(t, at("list.csv"), "audio_filename,midi_filename,velocity\na.wav,a.mid,"+c.a+"\nb.wav,b.mid,"+c.b+"\n")
		runOrFatal(t, s, &out, fmt.Sprintf("corpus %s from %s%s\n", corpus, at("list.csv"), c.line))
		got, want := velocities(), map[string][]float64{"a.wav": midi, "b.wav": midi}
		want[c.unheard] = none
		if len(midi) != 3 || !maps.EqualFunc(got, want, slices.Equal) {
			t.Errorf("a %q and b %q%s label velocities %v, want %v", c.a, c.b, c.line, got, want)
		}
	}
	writeFile(t, at("list.csv"), "audio_filename,midi_filename,velocity\na.wav,a.mid,loud\nb.wav,b.mid,\n")
	err = RunScript(s, strings.NewReader(fmt.Sprintf("corpus %s from %s labels\n", corpus, at("list.csv"))))
	if err == nil || !strings.Contains(err.Error(), `velocity "loud": want measured, none, or an empty cell`) {
		t.Errorf("a word of no row: %v", err)
	}
}

// TestACorpusFromListOfMeasuredVelocitiesLabelsThemAsHeard: under measured a
// recording's notes are labeled at their levels over its unit, which gives the
// loudest tenth of those its unit cell names alike lineTop, and its hits at -1;
// labels opens the recordings again, and one gone or whose sound does not read
// has every note none, the latter named, the last line counting both by reason.
func TestACorpusFromListOfMeasuredVelocitiesLabelsThemAsHeard(t *testing.T) {
	dir := t.TempDir()
	at := func(name string) string { return filepath.Join(dir, name) }
	sr := float64(audio.AudioSampleRate)
	saw := &audio.VoiceDef{Name: "saw", Wave: "saw", Attack: 0.002, Sustain: 1, Release: 0.05, Level: 1}
	played := map[string][]float64{"a.wav": {0.2, 0.3, 0.4, 0.5}, "b.wav": {0.4, 0.6, 0.8, 1}}
	for name, vels := range played {
		var notes []audio.RipNote
		x := make([]float64, int(5*sr))
		for i, v := range vels {
			start := 0.2 + float64(i)
			notes = append(notes, audio.RipNote{Start: start, End: start + 0.5, MIDI: 60 + 2*i, Vel: 0.8})
			for k, y := range audio.RenderNote(saw, 60+2*i, v, 0.5, 0.1) {
				x[int(start*sr)+k] += 0.5 * y
			}
		}
		var mid bytes.Buffer
		if err := audio.WriteMIDI(&mid, notes, nil, []audio.RipHit{{Start: 0.1, Drum: audio.InstrKick, Vel: 0.6}}, 120, audio.Meter{}); err != nil {
			t.Fatal(err)
		}
		writeFile(t, at(strings.TrimSuffix(name, ".wav")+".mid"), mid.String())
		f, err := os.Create(at(name))
		if err != nil {
			t.Fatal(err)
		}
		audio.WriteWAV(f, x)
		f.Close()
	}
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	corpus, top := at("corpus"), lineTop()
	run := func(units, line, said string, want map[string][]float64) {
		t.Helper()
		writeFile(t, at("list.csv"), "audio_filename,midi_filename,velocity,unit\na.wav,a.mid,measured,"+units+"\nb.wav,b.mid,measured,"+units+"\n")
		out.Reset()
		runOrFatal(t, s, &out, fmt.Sprintf("corpus %s from %s%s\n", corpus, at("list.csv"), line))
		if !strings.Contains(out.String(), said) {
			t.Errorf("unit %q%s: the run says %q, want %q", units, line, out.String(), said)
		}
		for i := range 2 {
			var l corpusLoop
			data, _ := os.ReadFile(filepath.Join(corpus, fmt.Sprintf("loop_%03d.json", i)))
			if err := json.Unmarshal(data, &l); err != nil {
				t.Fatal(err)
			}
			var got []float64
			for _, e := range l.Events {
				if e.Drum >= 0 && e.Vel != -1 {
					t.Errorf("unit %q%s: %s's hit at velocity %.2f, want -1", units, line, l.Source, e.Vel)
				} else if e.Drum < 0 {
					got = append(got, e.Vel)
				}
			}
			for k, v := range want[l.Source] {
				if k >= len(got) || (v < 0) != (got[k] < 0) || v > 0 && math.Abs(20*math.Log10(got[k]/v)) > 0.2 {
					t.Errorf("unit %q%s: %s's notes at %.3f, want %.3f", units, line, l.Source, got, want[l.Source])
					break
				}
			}
		}
	}
	scaled := func(name string, by float64) []float64 {
		var v []float64
		for _, p := range played[name] {
			v = append(v, p*by)
		}
		return v
	}
	own := map[string][]float64{"a.wav": scaled("a.wav", top/0.5), "b.wav": scaled("b.wav", top)}
	run("", "", "8 note(s) given the velocity measured and 0 none", own)
	run("singer", " labels", "heard 2, 8 note(s) given the velocity measured and 0 none", map[string][]float64{"a.wav": scaled("a.wav", top), "b.wav": scaled("b.wav", top)})
	if err := os.Remove(at("b.wav")); err != nil {
		t.Fatal(err)
	}
	own["b.wav"] = []float64{-1, -1, -1, -1}
	run("", " labels", "heard 1, 4 note(s) given the velocity measured and 4 none, 4 of those none in recording(s) not measured: 1 gone from disk", own)
	writeFile(t, at("a.wav"), "RIFF, and no sound")
	own["a.wav"] = []float64{-1, -1, -1, -1}
	run("", " labels", "heard none, 0 note(s) given the velocity measured and 8 none, 8 of those none in recording(s) not measured: 1 gone from disk, 1 whose sound does not read", own)
	if !strings.Contains(out.String(), "a.wav: no velocity measured,") || strings.Contains(out.String(), "b.wav: no velocity") {
		t.Errorf("the run names %q, want a.wav alone", out.String())
	}
}

// TestACorpusFromListOfPlacedStartsSaysSo: a list's starts column says placed
// of a recording whose notes' starts an alignment placed, and its label says so,
// which asks a rise within the reach of it; an empty cell's notes are heard
// struck, and a word startsWords has no row for is refused.
func TestACorpusFromListOfPlacedStartsSaysSo(t *testing.T) {
	dir := t.TempDir()
	at := func(name string) string { return filepath.Join(dir, name) }
	var mid bytes.Buffer
	if err := audio.WriteMIDI(&mid, []audio.RipNote{{Start: 0.2, End: 0.6, MIDI: 60, Vel: 0.8}}, nil, nil, 120, audio.Meter{}); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"a", "b"} {
		writeFile(t, at(name+".mid"), mid.String())
		f, err := os.Create(at(name + ".wav"))
		if err != nil {
			t.Fatal(err)
		}
		audio.WriteWAV(f, make([]float64, audio.AudioSampleRate))
		f.Close()
	}
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	corpus := at("corpus")
	writeFile(t, at("list.csv"), "audio_filename,midi_filename,starts\na.wav,a.mid,placed\nb.wav,b.mid,\n")
	runOrFatal(t, s, &out, fmt.Sprintf("corpus %s from %s\n", corpus, at("list.csv")))
	got := map[string]bool{}
	for i := range 2 {
		var l corpusLoop
		data, _ := os.ReadFile(filepath.Join(corpus, fmt.Sprintf("loop_%03d.json", i)))
		if err := json.Unmarshal(data, &l); err != nil {
			t.Fatal(err)
		}
		got[l.Source] = l.Placed
	}
	if want := map[string]bool{"a.wav": true, "b.wav": false}; !maps.Equal(got, want) {
		t.Errorf("labels placed %v, want %v", got, want)
	}
	writeFile(t, at("list.csv"), "audio_filename,midi_filename,starts\na.wav,a.mid,aligned\n")
	err := RunScript(s, strings.NewReader(fmt.Sprintf("corpus %s from %s labels\n", corpus, at("list.csv"))))
	if err == nil || !strings.Contains(err.Error(), `starts "aligned": want placed, or an empty cell for notes heard struck`) {
		t.Errorf("a word of no row: %v", err)
	}
}

// TestACorpusFromListsARecordingsBeats: a list's beats column names the file a
// recording's beats are read from, a JAMS file's beat_position annotation or a
// MIDI file's bars, and its label lists them and its bar lines in frames, those
// past its end left out; a recording that names none is labeled as without the
// column, byte for byte, and labels writes them into a corpus exported before.
func TestACorpusFromListsARecordingsBeats(t *testing.T) {
	dir := t.TempDir()
	at := func(name string) string { return filepath.Join(dir, name) }
	var notes []audio.RipNote
	for b := range 6 { // quarters at 120 bpm, a bar and a half of 4/4, the sixth past the recording's 2.2 s
		notes = append(notes, audio.RipNote{Start: 0.5 * float64(b), End: 0.5*float64(b) + 0.4, MIDI: 60, Vel: 0.8})
	}
	var mid bytes.Buffer
	if err := audio.WriteMIDI(&mid, notes, nil, nil, 120, audio.Meter{}); err != nil {
		t.Fatal(err)
	}
	writeFile(t, at("notes.mid"), mid.String())
	jam := `{"annotations":[{"namespace":"tempo","data":[]},{"namespace":"beat_position","data":[`
	for i, sec := range []float64{0.3, 0.8, 1.3, 1.8, 2.3} {
		jam += fmt.Sprintf(`%s{"time":%g,"duration":0,"value":{"position":%d,"measure":%d,"num_beats":4,"beat_units":4}}`, strings.Repeat(",", min(i, 1)), sec, (i+3)%4+1, (i+3)/4)
	}
	writeFile(t, at("beats.jams"), jam+`]}]}`)
	plain, listed := "audio_filename,midi_filename\n", "audio_filename,midi_filename,beats\n"
	for name, beats := range map[string]string{"jams": "beats.jams", "midi": "notes.mid", "none": ""} {
		writeWAV(t, at(name+".wav"), make([]float64, 22*audio.AudioSampleRate/10))
		plain += name + ".wav,notes.mid\n"
		listed += name + ".wav,notes.mid," + beats + "\n"
	}
	writeFile(t, at("plain.csv"), plain)
	writeFile(t, at("list.csv"), listed)
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, fmt.Sprintf("corpus %s from %s\ncorpus %s from %s\n", at("before"), at("plain.csv"), at("with"), at("list.csv")))
	labels := func(corpus string) map[string][]byte { // each recording's label
		by := map[string][]byte{}
		for i := range 3 {
			data, _ := os.ReadFile(filepath.Join(at(corpus), fmt.Sprintf("loop_%03d.json", i)))
			var l corpusLoop
			if err := json.Unmarshal(data, &l); err != nil {
				t.Fatalf("%s loop %d: %v", corpus, i, err)
			}
			by[l.Source] = data
		}
		return by
	}
	before, with := labels("before"), labels("with")
	for source, want := range map[string][2][]int{"jams.wav": {{26, 69, 112, 155}, {69}}, "midi.wav": {{0, 43, 86, 129, 172}, {0, 172}}, "none.wav": {}} {
		var l corpusLoop
		json.Unmarshal(with[source], &l)
		if !slices.Equal(l.Beats, want[0]) || !slices.Equal(l.Downbeats, want[1]) {
			t.Errorf("%s of %d frame(s): beats %v and bar lines %v, want %v and %v", source, l.Frames, l.Beats, l.Downbeats, want[0], want[1])
		}
		if named := want[0] != nil; bytes.Equal(with[source], before[source]) == named || len(before[source]) == 0 || bytes.Contains(before[source], []byte("beats")) {
			t.Errorf("%s is labeled\n%s\nand without the column\n%s", source, with[source], before[source])
		}
	}
	runOrFatal(t, s, &out, fmt.Sprintf("corpus %s from %s labels\n", at("before"), at("list.csv")))
	for source, got := range labels("before") {
		if !bytes.Equal(got, with[source]) {
			t.Errorf("labels wrote %s as\n%s\nwant the export's\n%s", source, got, with[source])
		}
	}
}

// heardTakes writes two recordings of a plucked tone and a note each, and their
// list, for corpus <dir> from to hear through its words
func heardTakes(t *testing.T, dir string) string {
	t.Helper()
	var mid bytes.Buffer
	if err := audio.WriteMIDI(&mid, []audio.RipNote{{Start: 0.1, End: 1.5, MIDI: 55, Vel: 0.8}}, nil, nil, 120, audio.Meter{}); err != nil {
		t.Fatal(err)
	}
	for k, name := range []string{"a", "b"} {
		x := make([]float64, 2*audio.AudioSampleRate)
		for i := range x {
			sec := float64(i) / audio.AudioSampleRate
			x[i] = 0.4 * math.Sin(2*math.Pi*float64(196+k*55)*sec) * math.Exp(-sec/0.8)
		}
		writeWAV(t, filepath.Join(dir, name+".wav"), x)
		writeFile(t, filepath.Join(dir, name+".mid"), mid.String())
	}
	list := filepath.Join(dir, "list.csv")
	writeFile(t, list, "audio_filename,midi_filename\na.wav,a.mid\nb.wav,b.mid\n")
	return list
}

// TestACorpusFromHearsATakeAsRecordedWithoutTheWords: with no word of a drive
// or a room a recording's frames are its own samples', its label says nothing
// of either and no WAV is written beside them, as before the words were
func TestACorpusFromHearsATakeAsRecordedWithoutTheWords(t *testing.T) {
	dir := t.TempDir()
	list := heardTakes(t, dir)
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, fmt.Sprintf("corpus %s from %s\n", filepath.Join(dir, "c"), list))
	for i := range 2 {
		base := filepath.Join(dir, "c", fmt.Sprintf("loop_%03d", i))
		var l corpusLoop
		data, _ := os.ReadFile(base + ".json")
		if err := json.Unmarshal(data, &l); err != nil {
			t.Fatal(err)
		}
		f, err := os.Open(filepath.Join(dir, l.Source))
		if err != nil {
			t.Fatal(err)
		}
		x, rate, err := audio.ReadWAV(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		if err := writeRows(base+".want", audio.BandFrames(x, rate)); err != nil {
			t.Fatal(err)
		}
		got, _ := os.ReadFile(base + ".bands")
		want, _ := os.ReadFile(base + ".want")
		if !bytes.Equal(got, want) || len(got) == 0 {
			t.Errorf("%s: %d bytes of frames, want its samples' %d", l.Source, len(got), len(want))
		}
		if l.Drive != nil || l.Room != nil || bytes.Contains(data, []byte(`"drive"`)) || bytes.Contains(data, []byte(`"room"`)) {
			t.Errorf("%s's label says what was drawn with no word to draw it: %s", l.Source, data)
		}
		if _, err := os.Stat(base + ".wav"); err == nil {
			t.Errorf("%s: a WAV written with no word to change its sound", l.Source)
		}
	}
}

// TestATakesDriveAndRoomAreDrawnByTheSeed: a recording heard through a drive and
// a room is heard alike at one seed, its frames, its WAV and its label to the
// byte, its notes asking no velocity, and a labels pass writes that label without
// hearing it; each take draws its own, and another seed others
func TestATakesDriveAndRoomAreDrawnByTheSeed(t *testing.T) {
	dir := t.TempDir()
	list := heardTakes(t, dir)
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	at := func(c string) string { return filepath.Join(dir, c) }
	runOrFatal(t, s, &out, fmt.Sprintf("corpus %[1]s from %[4]s drive aug seed 3\ncorpus %[2]s from %[4]s drive aug seed 3\ncorpus %[3]s from %[4]s drive aug seed 4\n", at("one"), at("again"), at("other"), list))
	read := func(c, file string) []byte {
		data, err := os.ReadFile(filepath.Join(at(c), file))
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	labels := map[string]corpusLoop{}
	for _, c := range []string{"one", "other"} {
		for i := range 2 {
			var l corpusLoop
			if err := json.Unmarshal(read(c, fmt.Sprintf("loop_%03d.json", i)), &l); err != nil || l.Drive == nil || l.Room == nil {
				t.Fatalf("%s loop %d: %v, want its drive's and room's draws", c, i, err)
			}
			if slices.ContainsFunc(l.Events, func(e corpusEvent) bool { return e.Vel != -1 }) {
				t.Errorf("%s loop %d: a driven note asks its velocity: %+v", c, i, l.Events)
			}
			labels[fmt.Sprint(c, i)] = l
		}
	}
	for i := range 2 {
		for _, ext := range []string{".bands", ".json", ".wav"} {
			name := fmt.Sprintf("loop_%03d%s", i, ext)
			if !bytes.Equal(read("one", name), read("again", name)) {
				t.Errorf("%s at seed 3 heard otherwise the second time", name)
			}
			if ext != ".json" && bytes.Equal(read("one", name), read("other", name)) {
				t.Errorf("%s at seeds 3 and 4 the same", name)
			}
		}
	}
	if *labels["one0"].Drive == *labels["one1"].Drive || *labels["one0"].Drive == *labels["other0"].Drive || labels["one0"].Room.Reverb == labels["other0"].Room.Reverb {
		t.Errorf("two takes or two seeds drew alike: %+v %+v %+v", labels["one0"], labels["one1"], labels["other0"])
	}
	heard := read("one", "loop_000.json")
	runOrFatal(t, s, &out, fmt.Sprintf("corpus %s from %s drive aug seed 3 labels\n", at("one"), list))
	if got := read("one", "loop_000.json"); !bytes.Equal(got, heard) {
		t.Errorf("labels wrote\n%s\nwant the heard take's\n%s", got, heard)
	}
}

// TestAFittedRipCompressesToASong is the second stage's rule: a rip of the
// engine's own render, its voices fitted by fit, compress matches its bars to a
// dictionary of one-bar patterns and a song that plays them, scored by ripping
// the song back, the song renders, saved with the patterns and sounds it renders
// alike in a fresh session with no apply typed, and play conducts it to its end.
func TestAFittedRipCompressesToASong(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	var slots [audio.MusicSlots]audio.PatternID
	for _, p := range audio.RegisteredPatterns() {
		switch p.Role {
		case audio.RoleRhythm, audio.RoleMelody, audio.RoleBass:
			if slots[p.Role-1] == audio.PatternSilence {
				slots[p.Role-1] = p.ID
			}
		}
	}
	// two bars, little over the four seconds a rip takes at least, since every
	// judge of the refinement renders and hears the whole song, at a tempo the
	// harness reads as two whatever voices ring at their end: 96 to 100 bpm are,
	// where a few faster ones gain a third
	buf, err := s.eng.RenderMusic(slots, 98, audio.Meter{}, 2, audio.DefaultRootNote, audio.ScalePhrygian, nil, 1)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	wav, song, file, sounds := filepath.Join(dir, "loop.wav"), filepath.Join(dir, "song.wav"), filepath.Join(dir, "patterns.toml"), filepath.Join(dir, "sounds.toml")
	writeWAV(t, wav, buf)
	// a rip fits no voice: each line keeps the one its front end heard, and the
	// analysis hears none
	runOrFatal(t, s, &out, fmt.Sprintf("rip %s loop\n", wav))
	if names, _ := s.voices.names("loop_*"); len(names) > 0 || strings.Contains(out.String(), "fitting the ") {
		t.Fatalf("the rip fitted %v:\n%s", names, out.String())
	}
	runOrFatal(t, s, &out, fmt.Sprintf(`
fit loop
! compress nothing                   # nothing ripped under that name
compress loop 20
ls song
song loop
! song loop_x                        # no such song
song loop %s
save pattern %s
save sound %s
`, song, file, sounds))
	rendered, err := os.ReadFile(song)
	if err != nil {
		t.Fatal(err)
	}
	if names, _ := s.voices.names("loop_*"); len(names) == 0 || !strings.Contains(out.String(), "voice:") {
		t.Fatalf("no voice fitted:\n%s", out.String())
	}
	d, ok := s.songs.get("loop")
	if !ok || len(d.Bars) != 2 || d.BPM != s.bpm || !s.songs.isDirty("loop") {
		t.Fatalf("song %+v after compress:\n%s", d, out.String())
	}
	if !strings.Contains(out.String(), "rips back at") {
		t.Errorf("no score of the song against the rip:\n%s", out.String())
	}
	// a song's bars are edited by path like anything in a document, a bar's beat
	// after the words it begins with
	saved, beat := d.Clone(), len(d.Bars[0])-audio.MusicSlots
	runOrFatal(t, s, &out, fmt.Sprintf("unset loop.bars.0.%d\nshow loop\n", beat))
	if d.Bars[0][beat] != "" || !s.songs.isDirty("loop") {
		t.Errorf("unset left bar 1's beat as %q", d.Bars[0][beat])
	}
	dict := 0
	for _, n := range s.pats.order {
		if dictionaryName("loop", n) {
			dict++
		}
	}
	if dict == 0 || dict > 12 {
		t.Errorf("%d dictionary pattern(s) for 2 bars of 3 parts:\n%s", dict, out.String())
	}
	// a rip whose front end heard each line's voice registers those voices as
	// they were heard, kept for a fit to hold to
	heard := *s.rips["loop"]
	hr, held := *heard.rip, audio.RegisteredVoices()[:3]
	hr.Lines = slices.Clone(hr.Lines)
	hr.Lines[0].Voice, hr.Lines[1].Voice, hr.BassVoice, heard.rip = held[0].Clone(), held[1].Clone(), held[2].Clone(), &hr
	out.Reset()
	if err := s.takeRip(wav, "heard", &heard, 4, false); err != nil {
		t.Fatal(err)
	}
	for reg, line := range ripLines(&hr) {
		name := "heard_" + line.word + "_voice"
		if v, ok := s.voices.get(name); !ok || v.Wave != held[reg].Wave || !slices.Equal(v.Genes(), held[reg].Genes()) || !slices.Equal(heard.heard[reg].Genes(), held[reg].Genes()) || strings.Contains(out.String(), "fitting the ") {
			t.Errorf("%s registered as %+v, kept as %+v, from the voice heard %+v:\n%s", name, v, heard.heard[reg], held[reg], out.String())
		}
	}
	// its transcript on recorded notes, the same bytes at every render
	nsynth, onceWAV, twiceWAV := filepath.Join(dir, "nsynth"), filepath.Join(dir, "once.wav"), filepath.Join(dir, "twice.wav")
	os.Mkdir(nsynth, 0o755)
	for _, name := range everyPlayer() {
		if err := writeNSynth(nsynth, name, 0.5, 24, 108, 6); err != nil {
			t.Fatal(err)
		}
	}
	runOrFatal(t, s, &out, fmt.Sprintf("notes loop %[1]s sampled %[2]s\nnotes loop %[3]s sampled %[2]s\n! notes loop %[1]s\n", onceWAV, nsynth, twiceWAV))
	once, oerr := os.ReadFile(onceWAV)
	twice, terr := os.ReadFile(twiceWAV)
	if oerr != nil || terr != nil || !bytes.Equal(once, twice) || len(once) < len(buf)*audio.AudioBytesPerFrame || !slices.ContainsFunc(once[44:], func(v byte) bool { return v != 0 }) {
		t.Errorf("the transcript on recorded notes rendered %d byte(s), then %d, for a recording of %d frame(s):\n%s", len(once), len(twice), len(buf), out.String())
	}
	if fi, err := os.Stat(song); err != nil || fi.Size() < 1000 {
		t.Errorf("the song did not render: %v", err)
	}
	runOrFatal(t, s, &out, "fit loop 1\n")
	if !strings.Contains(out.String(), "registered; the patterns naming it play it") {
		t.Errorf("fit replaced no voice:\n%s", out.String())
	}
	// a wave named holds every line's fit to it
	runOrFatal(t, s, &out, "fit loop 1 wave string\n! fit loop wave reed\n")
	for _, name := range ripVoices("loop") {
		if v, ok := s.voices.get(name); ok && v.Wave != "string" {
			t.Errorf("%s fitted on the %q wave held to the string", name, v.Wave)
		}
	}
	// a fit's sizes are its line's words, each its own, and with none the
	// session's, which start as today's; genes says a fitted voice as a label does
	out.Reset()
	runOrFatal(t, s, &out, "fit loop\nfit loop notes 1 pool 5 generations 2 seed 3\n! fit loop pool 2\n! fit loop tempo 3\ngenes loop_bass_voice\n! genes loop\n")
	sized := s.fit
	for _, w := range [][2]string{{"notes", "1"}, {"pool", "5"}, {"generations", "2"}, {"seed", "3"}} {
		if err := sized.size(w[0], w[1]); err != nil {
			t.Error(err)
		}
	}
	lines := strings.Count(out.String(), "fitting the ") / 2
	if sized != (fitOptions{notes: 1, pool: 5, generations: 2, seed: 3}) || defaultFit != (fitOptions{notes: 6, generations: 8, pool: 16, seed: 1}) ||
		lines == 0 || strings.Count(out.String(), "over 2 note(s), 1 generation(s) of 4...") != lines || strings.Count(out.String(), "over 1 note(s), 2 generation(s) of 5...") != lines {
		t.Errorf("the words sized a fit %+v from %+v, the default %+v:\n%s", sized, s.fit, defaultFit, out.String())
	}
	var said struct {
		Voice, Wave string
		Genes       []float64
	}
	bass, _ := s.voices.get("loop_bass_voice")
	if i := strings.LastIndex(out.String(), "{"); i < 0 || json.Unmarshal([]byte(strings.SplitN(out.String()[i:], "\n", 2)[0]), &said) != nil ||
		said.Voice != "loop_bass_voice" || said.Wave != cmp.Or(bass.Wave, "sine") || !slices.Equal(said.Genes, bass.Genes()) {
		t.Errorf("genes said %+v of a voice of wave %q and genes %v:\n%s", said, bass.Wave, bass.Genes(), out.String())
	}
	// the two witnesses and a truth: a rip agrees with itself on every note,
	// and read back from its own transcript, as text and as MIDI, hears every
	// note given, at every level the recording plays them
	out.Reset()
	runOrFatal(t, s, &out, "notes loop\n")
	truth, mid := filepath.Join(dir, "truth.txt"), filepath.Join(dir, "truth.mid")
	os.WriteFile(truth, out.Bytes(), 0o644)
	out.Reset()
	runOrFatal(t, s, &out, fmt.Sprintf("agree loop loop\n! agree loop nothing\ntruth loop %s\n! truth loop %s\n! notes loop %s\nnotes loop %s\ntruth loop %s\n", truth, wav, truth, mid, mid))
	rp := s.rips["loop"]
	n := len(rp.rip.Notes)
	if strings.Count(out.String(), fmt.Sprintf("against %d note(s) given, transposed +0", n)) != 2 || strings.Contains(out.String(), "only loop:") || strings.Contains(out.String(), "only given:") {
		t.Errorf("the rip did not agree with itself:\n%s", out.String())
	}
	levels := regexp.MustCompile(`(?m)^register .*; alone .*$`).FindAllString(out.String(), -1)
	if len(levels) != 2 {
		t.Errorf("truth gave no count by level for the register:\n%s", out.String())
	}
	for _, l := range levels {
		for _, m := range regexp.MustCompile(`(\d+)/(\d+)`).FindAllStringSubmatch(l, -1) {
			if m[1] != m[2] {
				t.Errorf("a note given went unheard by its level or company (%s): %s", m[0], l)
			}
		}
	}
	// the bass filed with the melody, on the recording's clock: every note is
	// heard by pitch and onset, where the lines miss the bass; the same a tone
	// up is heard under the transposition searched, and not on that clock
	moved, up, part := filepath.Join(dir, "moved.mid"), filepath.Join(dir, "up.mid"), slices.Clone(rp.rip.Notes)
	for _, file := range []string{moved, up} {
		for i := range part {
			part[i].Bass = false
			if file == up {
				part[i].MIDI += 2
			}
		}
		var smf bytes.Buffer
		if err := audio.WriteMIDI(&smf, part, nil, nil, s.bpm, audio.Meter{}); err != nil {
			t.Fatal(err)
		}
		os.WriteFile(file, smf.Bytes(), 0o644)
	}
	out.Reset()
	runOrFatal(t, s, &out, fmt.Sprintf("truth loop %s timed\n! truth loop %s soon\ntruth loop %s\ntruth loop %s timed\n", moved, moved, up, up))
	every := fmt.Sprintf("notes  %d heard as given, given %d, loop %d, F1 1.000: by pitch and onset", n, n, n)
	timed := "given on the recording's own clock: no map fitted, no transposition tried\n"
	if strings.Count(out.String(), timed+every) != 1 || !strings.Contains(out.String(), "bass only loop:") {
		t.Errorf("a truth filed on other lines, want %q once, over lines that miss the bass:\n%s", timed+every, out.String())
	}
	if strings.Count(out.String(), every) != 2 || !strings.Contains(out.String(), "given, transposed -2: ") {
		t.Errorf("a truth a tone up, want every note heard transposed -2 and not on the recording's clock:\n%s", out.String())
	}
	// a label of the rip's own notes, each in its line's part, its hits, key and
	// each bar's chord reads every reading whole and loses no note at any stage,
	// the last to end ringing a second past the recording read at its end; one
	// stating no velocity, part, key or chord says it gives none of them
	label := func(name string, said bool) string {
		frame := func(sec float64) int { return int(math.Round(sec / audio.RipFrameSec)) }
		r, lab := rp.rip, corpusLoop{Frames: frame(rp.rip.Beats[len(rp.rip.Beats)-1])}
		vel := func(v float64) float64 {
			if said {
				return v
			}
			return -1
		}
		for _, n := range r.Notes {
			e := corpusEvent{Frame: frame(n.Start), End: frame(n.End), Drum: -1, MIDI: n.MIDI, Vel: vel(n.Vel)}
			switch {
			case !said:
			case n.Bass:
				e.Part = "bass"
			case n.Second:
				e.Part = "under"
			default:
				e.Part = "melody"
			}
			lab.Events = append(lab.Events, e)
		}
		if last := 0; said {
			for i, e := range lab.Events {
				if e.End > lab.Events[last].End {
					last = i
				}
			}
			lab.Events[last].End += frame(1)
		}
		for _, h := range r.Hits() {
			lab.Events = append(lab.Events, corpusEvent{Frame: frame(h.Start), Drum: int(h.Drum), Vel: vel(h.Vel)})
		}
		if said {
			lab.Root, lab.Scale = r.Root, int(r.Scale)
			iv := audio.ScaleIntervals(r.Scale)
			for b, d := range r.Progression {
				tones := []int{(r.Root + iv[d]) % 12, (r.Root + iv[(d+2)%len(iv)]) % 12, (r.Root + iv[(d+4)%len(iv)]) % 12}
				lab.Chords = append(lab.Chords, corpusChord{Frame: frame(r.Beats[b*r.Meter.Beats()]), Tones: tones})
			}
		}
		file := filepath.Join(dir, name)
		if err := writeJSON(file, lab); err != nil {
			t.Fatal(err)
		}
		return file
	}
	out.Reset()
	runOrFatal(t, s, &out, fmt.Sprintf("truth loop %s timed\ntruth loop %s timed\n", label("said.json", true), label("bare.json", false)))
	for _, want := range []string{every, "ends     1.000 of", "1 given past the recording's end and read at it, 1 of them wrong as given", "loudness 1.000 of", "drums' loudness 1.000 of", "parts    1.000 of", "key      1.000 of", "chords   1.000 of",
		"         0 missed: 0 at the given tonic in a scale holding or held by the given's, 0 at the given's tones under another tonic, 0 else\n",
		"the label gives no loudness, drums' loudness, parts, key, chords\n", "lost     0 of the notes given, by stage: none\n"} {
		if !strings.Contains(out.String(), want) || strings.Count(out.String(), "ends     1.000 of") != 2 {
			t.Errorf("no %q, nor ends read twice, from two labels of the rip's own notes:\n%s", want, out.String())
		}
	}
	// the same less the rip's first note and with one no line plays: the
	// analysis's path neither made the one nor lost the other
	var staged corpusLoop
	if data, err := os.ReadFile(label("staged.json", false)); err != nil || json.Unmarshal(data, &staged) != nil {
		t.Fatal(err)
	}
	first := slices.IndexFunc(staged.Events, func(e corpusEvent) bool { return e.Drum < 0 })
	none := staged.Events[first]
	none.MIDI = 94
	staged.Events = append(slices.Delete(staged.Events, first, first+1), none)
	if err := writeJSON(filepath.Join(dir, "staged.json"), staged); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	runOrFatal(t, s, &out, fmt.Sprintf("truth loop %s timed\n", filepath.Join(dir, "staged.json")))
	for _, want := range []string{"lost     1 of the notes given, by stage: path 1\n", "added    1, by stage: path 1; beside the notes given, "} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("no %q from a label less the rip's first note and with one at no pitch it heard:\n%s", want, out.String())
		}
	}
	// one line of the song on its own: the instruments named after the file
	runOrFatal(t, s, &out, fmt.Sprintf("! song loop %s nothing\nsong loop %s kick\n", song, song))
	if fi, err := os.Stat(song); err != nil || fi.Size() < 1000 {
		t.Errorf("the kick alone did not render: %v", err)
	}
	// a refinement round: the voices kept only when the song sounds more like
	// the recording, judged on the recording's own frames with the rip-back
	// reported beside it, and the song still valid after
	runOrFatal(t, s, &out, "! refine nothing\nrefine loop 1\nvalidate all\n")
	if !strings.Contains(out.String(), "like the recording (pitch") || !strings.Contains(out.String(), "before refining") || !strings.Contains(out.String(), "round 1: voices") {
		t.Errorf("refine reported no round:\n%s", out.String())
	}
	// its first fit is kept where the song's total rises, whatever its timbre does
	if g := regexp.MustCompile(`total ([\d.]+) -> ([\d.]+), (kept|not kept)`).FindStringSubmatch(out.String()); g == nil {
		t.Errorf("refine's first fit said no total:\n%s", out.String())
	} else if before, after := g[1], g[2]; before != after && (after > before) != (g[3] == "kept") {
		t.Errorf("the first fit %s with the total %s -> %s", g[3], before, after)
	}
	if err := audio.ValidateSong(d); err != nil {
		t.Error(err)
	}
	// a tonal floor no candidate can keep to leaves every voice in hand: the
	// refinement picks among voices that sound like the recording's notes
	sc := s.ripScene(rp.x, rp.rate, rp.rip, s.fit)
	floors := make([]tonalFloor, len(sc.lines))
	for reg := range floors {
		floors[reg].notes, floors[reg].targets = sc.lines[reg].notes, sc.targets(reg, 2)
	}
	before := fmt.Sprintf("%p %p %p", rp.rip.Lines[0].Voice, rp.rip.Lines[1].Voice, rp.rip.BassVoice)
	out.Reset()
	if _, err := s.refineVoices("loop", rp, d, 0, s.refineOpt, floors); err != nil {
		t.Fatal(err)
	}
	if after := fmt.Sprintf("%p %p %p", rp.rip.Lines[0].Voice, rp.rip.Lines[1].Voice, rp.rip.BassVoice); after != before || !strings.Contains(out.String(), "voice stays") {
		t.Errorf("a voice left its floor:\n%s", out.String())
	}
	// the same recording read as a guitar: a fit holds every line to the
	// string, and a round its melody, the one line it searches here
	r := *rp.rip
	r.Lines = slices.Clone(r.Lines)
	guitar := &ripped{rip: &r, x: rp.x, rate: rp.rate, file: rp.file, kind: soundGuitar, heard: rp.heard}
	s.fitVoices(guitar, s.fit)
	for _, line := range ripLines(&r) {
		if *line.voice != nil && (*line.voice).Wave != "string" {
			t.Errorf("a guitar's %s fitted on the %s wave", line.word, (*line.voice).Wave)
		}
	}
	r.Lines[1].Voice, r.BassVoice = nil, nil
	if _, err := s.refineVoices("guitar", guitar, d, math.Inf(-1), s.refineOpt, make([]tonalFloor, len(ripLines(&r)))); err != nil {
		t.Fatal(err)
	}
	if r.Lines[0].Voice == nil || r.Lines[0].Voice.Wave != "string" {
		t.Errorf("a guitar's round left its melody on %v", r.Lines[0].Voice)
	}
	// a short song conducted to its end, the way a ticking front end drives it
	short := &audio.SongDef{Name: "short", BPM: 200, Root: audio.DefaultRootNote, Scale: "phrygian",
		Bars: [][]string{{patName(slots[0]), "", "", ""}, {"", patName(slots[1]), "", ""}}}
	s.songs.put(short, true)
	s.ticked = true
	runOrFatal(t, s, &out, "song short play\n")
	if s.song == nil {
		t.Fatalf("play returned with no song conducted:\n%s", out.String())
	}
	for deadline := time.Now().Add(15 * time.Second); s.song != nil; {
		if time.Now().After(deadline) {
			t.Fatalf("the song did not end:\n%s", out.String())
		}
		time.Sleep(20 * time.Millisecond)
		s.conduct()
	}
	// the second bar cleared the beat and placed the melody
	if !strings.Contains(out.String(), "short done") || s.slots[1] != slots[1] || s.slots[0] != audio.PatternSilence {
		t.Errorf("after the song: slots %v\n%s", s.slots, out.String())
	}
	teardown(t, s)

	// the documents carry the song to the next session, which renders it as
	// this one did, the voices and sounds a load leaves unapplied applied
	var out2 bytes.Buffer
	s2 := newTestSession(t, &out2)
	defer teardown(t, s2)
	again := filepath.Join(dir, "again.wav")
	runOrFatal(t, s2, &out2, fmt.Sprintf("load sound %s\nload pattern %s\nsong loop\nls song\nsong loop %s\n", sounds, file, again))
	if d2, ok := s2.songs.get("loop"); !ok || !reflect.DeepEqual(d2.Bars, saved.Bars) || !strings.Contains(out2.String(), "song(s)") {
		t.Fatalf("the song did not load back:\n%s", out2.String())
	}
	if got, err := os.ReadFile(again); err != nil || !bytes.Equal(got, rendered) {
		t.Fatalf("the loaded song renders %d bytes where %d (%v):\n%s", len(got), len(rendered), err, out2.String())
	}
}

// TestSplitArgsKeepsAQuotedPath: a path with a space travels in quotes
func TestSplitArgsKeepsAQuotedPath(t *testing.T) {
	got := splitArgs(`load pattern "my songs/a b.toml"  x`)
	if !slices.Equal(got, []string{"load", "pattern", "my songs/a b.toml", "x"}) {
		t.Errorf("split %q", got)
	}
	if got := splitArgs("set a.desc it's \"fine\""); !slices.Equal(got, []string{"set", "a.desc", "it's", "fine"}) {
		t.Errorf("split %q", got)
	}
}

// TestFilesLoadRipAndSaveHere: ^O lists a directory, its directories first and
// its files newest first; enter on a pattern document loads it by its tables and
// leaves the files for the patterns; enter on a recording asks what to rip it as
// and rips it, tab from the rip the list on its patterns; s asks a name and saves
// the patterns into the directory, which shows the file first.
func TestFilesLoadRipAndSaveHere(t *testing.T) {
	dir := t.TempDir()
	pat := "[[pattern]]\nname = \"from_file\"\nsteps = 16\n[[pattern.track]]\ninstr = \"kick\"\nevent = [{ pos = 0, vel = 1.0 }]\n"
	if err := os.WriteFile(filepath.Join(dir, "pats.toml"), []byte(pat), 0o644); err != nil {
		t.Fatal(err)
	}
	writeWAV(t, filepath.Join(dir, "loop.wav"), thumpLoop())
	if err := os.Mkdir(filepath.Join(dir, "sub"), 0o755); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	a := newTUIApp(s, NewLogBuffer(100))
	a.term, a.w, a.h = frameTerm{}, 100, 40
	key := func(k terminal.Key, r rune) {
		a.handle(terminal.Event{Type: terminal.EventKey, Key: k, Rune: r})
		a.render()
	}
	names := func() []string {
		var ns []string
		for _, r := range a.files.rows {
			ns = append(ns, r.name)
		}
		return ns
	}
	a.files.dir = dir // opens where it last was, so here rather than the working directory
	key(terminal.KeyCtrlO, 0)
	if !a.files.open || a.files.dir != dir {
		t.Fatalf("^O: open %v in %q", a.files.open, a.files.dir)
	}
	if ns := names(); len(ns) != 4 || ns[0] != ".." || ns[1] != "sub" {
		t.Fatalf("rows %v, want the parent, the directory, then the files", ns)
	}
	a.files.cur = slices.Index(names(), "pats.toml")
	key(terminal.KeyEnter, 0)
	if a.files.open || !s.pats.has("from_file") || a.kind != kindPattern {
		t.Fatalf("enter on a pattern document: open %v, loaded %v, tab %d", a.files.open, s.pats.has("from_file"), a.kind)
	}
	// enter on a script runs it behind the screen
	if err := os.WriteFile(filepath.Join(dir, "make.slab"), []byte("new pattern from_script_file\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	key(terminal.KeyCtrlO, 0)
	a.files.cur = slices.Index(names(), "make.slab")
	key(terminal.KeyEnter, 0)
	for deadline := time.Now().Add(20 * time.Second); a.busy != "" && time.Now().Before(deadline); {
		time.Sleep(20 * time.Millisecond)
		key(terminal.KeyNone, 0)
	}
	if a.files.open || !s.pats.has("from_script_file") {
		t.Fatalf("enter on a script: open %v, ran %v", a.files.open, s.pats.has("from_script_file"))
	}
	key(terminal.KeyCtrlO, 0)
	a.files.cur = slices.Index(names(), "loop.wav")
	key(terminal.KeyRune, 'r')
	if a.mode != modePrompt || !strings.HasPrefix(a.promptLabel, "rip loop.wav (") || a.editField.Value() != "loop" {
		t.Fatalf("enter on a recording asked %q on %q", a.promptLabel, a.editField.Value())
	}
	key(terminal.KeyEnter, 0)
	if a.view != viewRip || a.mode != modeNormal || !strings.HasPrefix(a.busy, "rip "+filepath.Join(dir, "loop.wav")+" loop") {
		t.Fatalf("the rip did not start behind the screen: view %d, mode %d, busy %q", a.view, a.mode, a.busy)
	}
	waitFor(t, func() bool { key(terminal.KeyNone, 0); return a.busy == "" }, "the rip never ended")
	if a.files.open || !s.pats.has("loop_beat_1") || a.view != viewRip || a.rv.name != "loop" || a.selName() != "loop_melody_1" && a.selName() != "loop_beat_1" {
		t.Fatalf("the recording was not ripped, or the rip view and the list are not on it (view %d, %q):\n%s", a.view, a.selName(), out.String())
	}
	key(terminal.KeyTab, 0)
	if a.view != viewList {
		t.Fatalf("tab left the rip view on view %d", a.view)
	}
	key(terminal.KeyCtrlO, 0)
	key(terminal.KeyRune, 's')
	if a.mode != modePrompt {
		t.Fatal("s asked no name")
	}
	a.editField.SetValue("saved.toml")
	key(terminal.KeyEnter, 0)
	if _, err := os.Stat(filepath.Join(dir, "saved.toml")); err != nil {
		t.Fatalf("save here: %v\n%s", err, out.String())
	}
	if ns := names(); !a.files.open || ns[2] != "saved.toml" {
		t.Errorf("after the save the files show %v, want the saved file first", ns)
	}
	if kind, err := sniffDocument(filepath.Join(dir, "saved.toml")); kind != "pattern" || err != nil {
		t.Errorf("the saved document sniffs as %q, %v", kind, err)
	}
}

// TestARedrawMovesWhatItsVoicePlays: a redraw sets what its registered voice, or
// a registered voice of another wave that plays the span, sets and its wave
// plays, each within its row's reach, the amp's drive the one added; a corpus
// so augmented labels the voices and families it played, a driven one unknown,
// renders off the clean audio and A440 and puts the registered voices back.
func TestARedrawMovesWhatItsVoicePlays(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	registered := audio.RegisteredVoices()
	fields, row := reflect.VisibleFields(reflect.TypeFor[audio.VoiceDef]()), map[int]int{}
	for i, f := range redrawFields() {
		row[f] = i
	}
	number := func(v reflect.Value) float64 {
		if v.Kind() == reflect.Int {
			return float64(v.Int())
		}
		return v.Float()
	}
	held := func(v audio.VoiceDef, f int, x float64) float64 { // x set as a redraw sets it
		if fv := reflect.ValueOf(&v).Elem().Field(f); fv.Kind() == reflect.Int {
			fv.SetInt(int64(math.Round(x)))
		} else {
			fv.SetFloat(x)
		}
		return number(reflect.ValueOf(audio.VoiceFromGenes(v.Wave, v.Genes())).Elem().Field(f))
	}
	drawn := redrawsOfEach(t, 30)
	moves, moved, amped := map[string]bool{}, map[string]bool{}, 0
	for _, d := range drawn {
		keys := familyKeys(d.from.Name)
		if d.r.Name != d.v.Name || d.from != d.v && (d.from.Wave == d.v.Wave || !slices.Contains(registered, d.from) ||
			d.sp.lo < keys[0] || d.sp.hi > keys[1] || d.from.Wave == "string" && d.sp.lo < stringLowest) {
			t.Fatalf("%s for keys %d to %d drawn as %s from %s on %s", d.v.Name, d.sp.lo, d.sp.hi, d.r.Name, d.from.Name, d.from.Wave)
		}
		from, r := reflect.ValueOf(d.from).Elem(), reflect.ValueOf(d.r).Elem()
		for f, field := range fields {
			key, _, _ := strings.Cut(field.Tag.Get("toml"), ",")
			i, ok := row[f]
			switch {
			case key == "name" || key == "level": // its name's, and rule 3's
				continue
			case key == "drive" && d.driven:
				if g := r.Field(f).Float(); g < 2 || g > 16 {
					t.Errorf("%s driven to %.2f", d.v.Name, g)
				}
				amped++
				continue
			case !ok || redraws[i].by == 0 || redraws[i].kinds&waveKind(d.r.Wave) == 0 || from.Field(f).IsZero():
				if !reflect.DeepEqual(from.Field(f).Interface(), r.Field(f).Interface()) {
					t.Errorf("%s from %s: %s %v drawn %v", d.v.Name, d.from.Name, key, from.Field(f).Interface(), r.Field(f).Interface())
				}
				continue
			}
			m, x, y := redraws[i], number(from.Field(f)), number(r.Field(f))
			lo, hi := held(*d.from, f, x*math.Exp(-m.by)), held(*d.from, f, x*math.Exp(m.by))
			if m.up {
				lo = x
			}
			if y < lo*(1-1e-9) || y > hi*(1+1e-9) {
				t.Errorf("%s from %s: %s %v drawn %v, past %v to %v", d.v.Name, d.from.Name, key, x, y, lo, hi)
			}
			moves[key], moved[key] = true, moved[key] || y != x
		}
	}
	for key := range moves {
		if !moved[key] {
			t.Errorf("no redraw moved %s", key)
		}
	}
	t.Logf("%d redraws of %d registered voices, %d driven", len(drawn), len(registered), amped)
	before := audio.VoiceDefByName("lead").Genes()
	clean, err := s.corpus(tuneOptions{loops: 2, bars: 1, seed: 3, steady: true})
	if err != nil {
		t.Fatal(err)
	}
	aug, err := s.corpus(tuneOptions{loops: 2, bars: 1, seed: 3, aug: true, steady: true})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(audio.VoiceDefByName("lead").Genes(), before) {
		t.Error("the registered lead was not put back")
	}
	changed, differs := 0, 0
	for i := range aug {
		if !slices.EqualFunc(aug[i].label.Events, clean[i].label.Events, func(a, c corpusEvent) bool {
			return a.Frame == c.Frame && a.Drum == c.Drum && a.MIDI == c.MIDI && a.Part == c.Part
		}) {
			t.Fatalf("loop %d was arranged otherwise under aug", i)
		}
		for name, v := range aug[i].voices {
			if !reflect.DeepEqual(v.Genes(), clean[i].voices[name].Genes()) {
				changed++
			}
		}
		var d float64
		for k := range min(len(aug[i].audio), len(clean[i].audio)) {
			d += math.Abs(aug[i].audio[k] - clean[i].audio[k])
		}
		if d > 0 {
			differs++
		}
	}
	if changed == 0 || differs != len(aug) {
		t.Errorf("%d voice(s) changed, %d of %d loop(s) differ from the clean render", changed, differs, len(aug))
	}
	// a registered voice sounds as its name's family, and one driven past the
	// drive its genes reach, 4, as unknown
	for name, f := range clean[0].families {
		if want, ok := voiceFamilies[name]; ok && f != familyIndex(want) {
			t.Errorf("the registered %s labeled family %d, want %s", name, f, want)
		}
	}
	driven := 0
	var instrs []audio.InstrumentType
	for _, name := range slices.Sorted(maps.Keys(clean[0].voices)) {
		i, _ := audio.InstrumentByName(name)
		instrs = append(instrs, i)
	}
	for k := range 40 {
		voices, families, restore := s.loopVoices(instrs, nil, true, rand.New(rand.NewPCG(uint64(k), 1)), nil, true)
		restore()
		for name, v := range voices {
			if v.Drive > 4 {
				driven++
				if families[name] != familyIndex("unknown") {
					t.Errorf("%s driven to %.1f labeled family %d, want unknown", name, v.Drive, families[name])
				}
			}
		}
	}
	if len(clean[0].families) == 0 || driven == 0 {
		t.Errorf("%d voice(s) labeled, %d driven in 40 loops", len(clean[0].families), driven)
	}
	// an augmented loop sounds off A440 by up to a quarter tone, a clean one at it
	tuned := 0
	for i := range aug {
		if aug[i].tuning < -50 || aug[i].tuning > 50 || clean[i].tuning != 0 {
			t.Errorf("loop %d tuned %+.1f cents augmented, %+.1f clean", i, aug[i].tuning, clean[i].tuning)
		}
		if aug[i].tuning != 0 {
			tuned++
		}
	}
	if tuned == 0 || s.eng.Tuning() != 0 {
		t.Errorf("%d loop(s) tuned off A440, the engine left at %+.0f", tuned, s.eng.Tuning())
	}
	// the tempos the loops cycle through are the verb's to set
	if tempos, err := parseTempos("90-100"); err != nil || len(tempos) != 6 || tempos[0] != 90 || tempos[5] != 100 {
		t.Errorf("tempos 90-100: %v %v", tempos, err)
	}
	if _, err := parseTempos("30,100"); err == nil {
		t.Error("a tempo under the sequencer's range was accepted")
	}
	slow, err := s.corpus(tuneOptions{loops: 2, bars: 1, seed: 3, tempos: []int{80}, steady: true})
	if err != nil || len(slow) != 2 || slow[0].bpm != 80 || slow[1].bpm != 80 {
		t.Errorf("a corpus at 80 bpm: %v, %d loop(s)", err, len(slow))
	}
	dir := t.TempDir()
	runOrFatal(t, s, &out, "corpus "+dir+" 1 1 aug tempos 100,120\n")
	data, err := os.ReadFile(filepath.Join(dir, "loop_000.json"))
	if err != nil || !strings.Contains(string(data), "\"voice\":[") || !strings.Contains(string(data), "\"tuning\":") {
		t.Errorf("the labels carry no voice genes or tuning: %v\n%s", err, data)
	}
	var lab corpusLoop
	if err := json.Unmarshal(data, &lab); err != nil {
		t.Fatal(err)
	}
	for _, e := range lab.Events {
		if e.Drum >= 0 && e.Family != familyIndex("drums") || e.Voice != nil && e.Family < 0 {
			t.Errorf("drum %d, midi %d labeled family %d", e.Drum, e.MIDI, e.Family)
		}
	}
	if !strings.Contains(out.String(), "voices redrawn near the registered ones") {
		t.Errorf("corpus did not say it augmented:\n%s", out.String())
	}
}

// redrawn is a redraw a test plays: the registered voice, the voice it was drawn
// from, the voice drawn and whether the amp drives it, for a span of keys
type redrawn struct {
	v, from, r *audio.VoiceDef
	driven     bool
	sp         span
}

// redrawsOfEach is perWave redraws of each registered voice on each wave a
// registered voice plays, by seed, for spans an octave to three wide placed
// within the keys the arranger gives its family; a wave none of 5,000 seeds
// draws fails the test
func redrawsOfEach(t *testing.T, perWave int) []redrawn {
	t.Helper()
	registered, waves := audio.RegisteredVoices(), map[string]bool{}
	for _, v := range registered {
		waves[cmp.Or(v.Wave, "sine")] = true
	}
	var out []redrawn
	for _, v := range registered {
		keys, took := familyKeys(v.Name), map[string]int{}
		full := func() bool {
			return !slices.ContainsFunc(slices.Collect(maps.Keys(waves)), func(w string) bool { return took[w] < perWave })
		}
		for k := 0; !full(); k++ {
			if k == 5000 {
				t.Fatalf("%s drawn on %v in 5,000 seeds", v.Name, took)
			}
			rng := rand.New(rand.NewPCG(uint64(k), 11))
			width := min(12+rng.IntN(25), keys[1]-keys[0])
			lo := keys[0] + rng.IntN(keys[1]-keys[0]-width+1)
			sp := span{lo, lo + width, 0}
			if r, from, driven := redraw(v, registered, sp, rng); took[cmp.Or(r.Wave, "sine")] < perWave {
				took[cmp.Or(r.Wave, "sine")]++
				out = append(out, redrawn{v, from, r, driven, sp})
			}
		}
	}
	return out
}

// TestALabelsPassDrawsTheVoicesItsExportPlayed: a loop not rendered registers
// none of its redrawn voices, where a rendered one registers each before it draws
// the next, and both draw the same voices, families and stream after them: a part
// under a string's lowest key, drawn after a string redrawn on another wave
func TestALabelsPassDrawsTheVoicesItsExportPlayed(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	focusVoices(t, s)
	registered := audio.RegisteredVoices()
	var strung, low []audio.InstrumentType // by family both are given keys under stringLowest
	for _, v := range registered {
		i, _ := audio.InstrumentByName(v.Name)
		if voiceKeys(v.Name, nil)[0] >= stringLowest {
			continue
		}
		if v.Wave == "string" {
			strung = append(strung, i)
		} else {
			low = append(low, i)
		}
	}
	if len(strung) == 0 || len(low) == 0 {
		t.Fatalf("%d string(s) and %d other voice(s) of a low family", len(strung), len(low))
	}
	crossed := 0
	for k := range 60 {
		a, b := strung[k%len(strung)], low[k%len(low)]
		spans := map[audio.InstrumentType]span{a: {40, 52, 0}, b: {stringLowest - 1, stringLowest + 11, 0}}
		draw := func(render bool) (map[string]*audio.VoiceDef, map[string]int, uint64) {
			rng := rand.New(rand.NewPCG(uint64(k), 1))
			voices, families, restore := s.loopVoices([]audio.InstrumentType{a, b}, spans, true, rng, nil, render)
			restore()
			return voices, families, rng.Uint64()
		}
		voices, families, next := draw(true)
		labeled, named, then := draw(false)
		if next != then || !maps.Equal(families, named) || !reflect.DeepEqual(voices, labeled) {
			t.Errorf("seed %d: %s then %s, drawn otherwise where none is rendered", k, audio.InstrumentName(a), audio.InstrumentName(b))
		}
		if voices[audio.InstrumentName(a)].Wave != "string" {
			crossed++
		}
		if !slices.Equal(registered, audio.RegisteredVoices()) {
			t.Fatalf("seed %d left a voice redrawn", k)
		}
	}
	if crossed == 0 {
		t.Error("no string was redrawn on another wave")
	}
}

// played is v's note alone at key, vel and dur, its rise held to dur as a loop
// holds it to the part's shortest note, and tail more seconds of its release
func played(v *audio.VoiceDef, key int, vel, dur, tail float64) []float64 {
	c := *v
	c.Attack = min(c.Attack, dur)
	return audio.RenderNote(&c, key, vel, dur, tail)
}

// The notes a rule plays each voice at: five keys of its span, short and long,
// softest and full
var (
	ruleLengths = []float64{0.07, 0.5}
	ruleVels    = []float64{softest, 1}
)

func ruleKeys(sp span) []int {
	w := sp.hi - sp.lo
	return []int{sp.lo, sp.lo + w/4, sp.lo + w/2, sp.lo + 3*w/4, sp.hi}
}

// onPitch is the share of a note's power under 6.6 times key's frequency, from
// 50 ms on, on key's partials against the half partials': (1+ρ)/2, ρ the note's
// correlation with itself a period on. Of a steady note that is the share by
// the spectrum; a fall in level costs it nothing, where a spectrum's would.
func onPitch(x []float64, key int) float64 {
	sr, f := float64(audio.AudioSampleRate), audio.NoteFreq(key)
	lp := slices.Clone(x)
	if fc := 6.6 * f; fc < 0.45*sr {
		for _, q := range []float64{0.5412, 1.3066} { // a fourth-order Butterworth
			w := 2 * math.Pi * fc / sr
			c, a := math.Cos(w), 1+math.Sin(w)/(2*q)
			b0, b1, a1, a2 := (1-c)/2/a, (1-c)/a, -2*c/a, (2-a)/a
			var x1, x2, y1, y2 float64
			for i, v := range lp {
				y := b0*v + b1*x1 + b0*x2 - a1*y1 - a2*y2
				x2, x1, y2, y1 = x1, v, y1, y
				lp[i] = y
			}
		}
	}
	const taps = 16 // each side of a period's fraction of a sample, by a Hann-windowed sinc
	n0, d := int(sr/f), sr/f-math.Floor(sr/f)
	h := make([]float64, 2*taps)
	for j := range h {
		h[j] = 1
		if u := float64(j-taps+1) - d; u != 0 {
			h[j] = math.Sin(math.Pi*u) / (math.Pi * u) * (0.5 + 0.5*math.Cos(math.Pi*u/taps))
		}
	}
	var xy, xx, yy float64
	for t := int(0.05 * sr); t+n0+taps < len(lp); t++ {
		var y float64
		for j, c := range h {
			y += c * lp[t+n0+j-taps+1]
		}
		xy, xx, yy = xy+lp[t]*y, xx+lp[t]*lp[t], yy+y*y
	}
	return (1 + xy/math.Sqrt(xx*yy+1e-300)) / 2
}

// heldShare is onPitch of a note from 50 ms to its note-off, two periods at least
func heldShare(v *audio.VoiceDef, key int, vel, dur float64) float64 {
	end := max(dur, 0.05+2/audio.NoteFreq(key))
	x := played(v, key, vel, dur, end-dur)
	return onPitch(x[:min(len(x), int(end*audio.AudioSampleRate))], key)
}

// pitchBound is the share a note on its label's pitch holds at least: halfway in
// dB between the registered voices' lowest ratio of the key's partials to the
// half partials, over every other key the arranger gives them, and as much on
// each; that lowest, and the note it is of
func pitchBound() (bound, worst float64, at string) {
	worst = 1.0
	for _, v := range audio.RegisteredVoices() {
		keys := familyKeys(v.Name)
		for k := keys[0]; k <= keys[1]; k += 2 {
			for _, dur := range ruleLengths {
				for _, vel := range ruleVels {
					if sh := heldShare(v, k, vel, dur); sh < worst {
						worst, at = sh, fmt.Sprintf("%s's key %d at %.2f for %.2f s", v.Name, k, vel, dur)
					}
				}
			}
		}
	}
	r := math.Sqrt(worst / (1 - worst))
	return r / (1 + r), worst, at
}

// TestAStringIsGivenNoKeyUnderItsLowest: the plucked focus's strings, its bass's
// among them, are given no key under stringLowest, by an arrangement's parts
// and by an overlap's, and every note of the rule's at each key they are given
// is on its label's pitch by the bank's voices' bound
func TestAStringIsGivenNoKeyUnderItsLowest(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	bound, _, _ := pitchBound()
	isString := map[audio.InstrumentType]bool{}
	for _, v := range focusVoices(t, s) {
		if v.Wave != "string" {
			continue
		}
		i, _ := audio.InstrumentByName(v.Name)
		isString[i] = true
		keys := familyKeys(v.Name)
		if keys[0] < stringLowest {
			t.Errorf("%s is given keys from %d, under %d", v.Name, keys[0], stringLowest)
		}
		for k := keys[0]; k <= keys[1]; k += 3 {
			for _, dur := range ruleLengths {
				for _, vel := range ruleVels {
					if sh := heldShare(audio.VoiceDefByName(v.Name), k, vel, dur); sh < bound {
						t.Errorf("%s's key %d at %.2f for %.2f s holds %.3f on its partials, under %.3f", v.Name, k, vel, dur, sh, bound)
					}
				}
			}
		}
	}
	lowest := map[string]int{}
	low := func(p *part) {
		if name := audio.InstrumentName(p.instr); isString[p.instr] {
			lowest[name] = min(cmp.Or(lowest[name], 128), p.lo)
			for _, n := range p.notes {
				lowest[name] = min(lowest[name], n.midi)
			}
		}
	}
	for i := range 48 {
		a := newArranger(rand.New(rand.NewPCG(uint64(i), 1)), rand.New(rand.NewPCG(uint64(i), 2)), 4, 120, false, false)
		if err := a.compose(nil, nil, nil, nil); err != nil {
			t.Fatal(err)
		}
		for _, p := range a.parts {
			low(p)
		}
		m, err := s.overlap(rand.New(rand.NewPCG(uint64(i), 3)), nil)
		if err != nil {
			t.Fatal(err)
		}
		for _, ps := range m.parts {
			for _, p := range ps {
				low(p)
			}
		}
	}
	for name, k := range lowest {
		if k < stringLowest {
			t.Errorf("%s is given key %d, under %d", name, k, stringLowest)
		}
	}
	if len(lowest) == 0 {
		t.Error("no string of the focus's was drawn")
	}
	t.Logf("the strings' lowest keys drawn: %v", lowest)
}

// TestARedrawnNoteIsOnItsLabelsPitch: each registered voice redrawn eight times
// on each wave, every note of the rule's on its key by onPitch, from 50 ms to
// its note-off and two periods at least, no less than halfway in dB between the
// registered voices' lowest ratio of the key's partials to the half partials,
// over every other key the arranger gives them, and as much on each
func TestARedrawnNoteIsOnItsLabelsPitch(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	bound, worst, at := pitchBound()
	notes, least, why := 0, 1.0, ""
	for _, d := range redrawsOfEach(t, 8) {
		for _, key := range ruleKeys(d.sp) {
			for _, dur := range ruleLengths {
				for _, vel := range ruleVels {
					notes++
					sh := heldShare(d.r, key, vel, dur)
					if sh < bound {
						t.Errorf("%s drawn from %s on %s: key %d at %.2f for %.2f s holds %.3f on its partials, under %.3f", d.v.Name, d.from.Name, d.r.Wave, key, vel, dur, sh, bound)
					}
					if sh < least {
						least, why = sh, fmt.Sprintf("%s drawn from %s on %s, key %d at %.2f for %.2f s", d.v.Name, d.from.Name, d.r.Wave, key, vel, dur)
					}
				}
			}
		}
	}
	t.Logf("registered lowest %.4f (%s), bound %.4f; %d redrawn notes, lowest %.4f (%s)", worst, at, bound, notes, least, why)
}

// TestARedrawnNoteIsAsLoudAsItsVelocitySays: each registered voice redrawn eight
// times on each wave, every note of the rule's is as loud in its loudest window
// of sampledWindow as the registered voices' notes at its velocity are over
// every key the arranger gives them, short and long, within the 3 dB a redraw
// moves a level
func TestARedrawnNoteIsAsLoudAsItsVelocitySays(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	db := func(v *audio.VoiceDef, key int, vel, dur float64) float64 {
		return 20 * math.Log10(loudest(played(v, key, vel, dur, 0.2), sampledWindow))
	}
	lo, hi, by := map[float64]float64{}, map[float64]float64{}, levelBy*20/math.Ln10
	for _, v := range audio.RegisteredVoices() {
		keys := familyKeys(v.Name)
		for k := keys[0]; k <= keys[1]; k++ {
			for _, dur := range ruleLengths {
				for _, vel := range ruleVels {
					l := db(v, k, vel, dur)
					if _, ok := lo[vel]; !ok {
						lo[vel], hi[vel] = l, l
					}
					lo[vel], hi[vel] = min(lo[vel], l), max(hi[vel], l)
				}
			}
		}
	}
	notes, margin, why := 0, math.Inf(1), ""
	for _, d := range redrawsOfEach(t, 8) {
		for _, key := range ruleKeys(d.sp) {
			for _, dur := range ruleLengths {
				for _, vel := range ruleVels {
					notes++
					l := db(d.r, key, vel, dur)
					if l < lo[vel]-by || l > hi[vel]+by {
						t.Errorf("%s drawn from %s on %s: key %d at %.2f for %.2f s at %.1f dBFS, past %.1f to %.1f", d.v.Name, d.from.Name, d.r.Wave, key, vel, dur, l, lo[vel]-by, hi[vel]+by)
					}
					if m := min(l-lo[vel]+by, hi[vel]+by-l); m < margin {
						margin, why = m, fmt.Sprintf("%s drawn from %s on %s, key %d at %.2f for %.2f s", d.v.Name, d.from.Name, d.r.Wave, key, vel, dur)
					}
				}
			}
		}
	}
	for _, vel := range ruleVels {
		t.Logf("at %.2f the registered voices span %.1f to %.1f dBFS", vel, lo[vel], hi[vel])
	}
	t.Logf("%d redrawn notes, the nearest an edge %.2f dB within (%s)", notes, margin, why)
}

// TestANoteRingsNoLongerThanItsVoiceLetsIt: a note sounds past where it is let
// go only by its release. Every engine note of a corpus of 2,000 loops is
// released as a redraw releases a registered voice of its wave, at most its
// row's reach longer, and a recorded note cut at its label's end sounds past it
// only by its recording's release.
func TestANoteRingsNoLongerThanItsVoiceLetsIt(t *testing.T) {
	c := labelCorpus(t)
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	reach := 0.0
	for _, m := range redraws {
		if m.key == "release" {
			reach = math.Exp(m.by)
		}
	}
	releases := map[string][]float64{}
	for _, v := range audio.RegisteredVoices() {
		releases[cmp.Or(v.Wave, "sine")] = append(releases[cmp.Or(v.Wave, "sine")], v.Release)
	}
	notes := 0
	for i, l := range c.loops {
		for _, e := range l.Events {
			if e.Voice == nil {
				continue
			}
			notes++
			w := audio.VoiceWaves[e.Wave]
			if r := audio.VoiceFromGenes(w, e.Voice).Release; !slices.ContainsFunc(releases[w], func(x float64) bool { return r >= x*(1-1e-9) && r <= x*reach*(1+1e-9) }) {
				t.Errorf("loop %d: midi %d on %s released over %.3f s, past what a redraw makes of %v", i, e.MIDI, w, r, releases[w])
			}
		}
	}
	if notes == 0 {
		t.Fatal("no engine note in the corpus")
	}
	// a recorded note, held 3 s and released over 1, cut at 0.3 s
	dir := t.TempDir()
	if err := writeNSynth(dir, "keyboard_acoustic_000", 0.5, 60, 60, 1); err != nil {
		t.Fatal(err)
	}
	set, err := loadSampleSet(dir)
	if err != nil {
		t.Fatal(err)
	}
	sr := float64(audio.AudioSampleRate)
	cut := int(0.3 * sr)
	ends, line, err := set.play(set.other[0], []audio.RipEvent{{For: cut, MIDI: 60, Vel: 1}}, int(4*sr), 0, map[sampleKey][]float64{}, true)
	if err != nil {
		t.Fatal(err)
	}
	rms := func(from, to float64) float64 { return loudest(line[int(from*sr):int(to*sr)], to-from) }
	if held, past := rms(0.1, 0.3), rms(0.3+4-nsynthHold, 4); ends[0] != cut || past > held*1e-3 {
		t.Errorf("a note cut at %d ends at %d, %.1f dB under its held level from its release's end on", cut, ends[0], 20*math.Log10(held/past))
	}
	t.Logf("%d engine notes", notes)
}

// TestAPluckedOrStruckNoteRingsPastItsEnd: in a share of the arranged loops
// under ringShare a string or modal voice's notes, or a recorded piano's,
// guitar's or bass's, ring past the end the label keeps to the frame it states
// (rings): by where the voice rings out (ringFor, 55 dB down and not 45 by half
// of it), its key struck again or, on keys, the chord changing; and they sound
func TestAPluckedOrStruckNoteRingsPastItsEnd(t *testing.T) {
	c := labelCorpus(t)
	fps := 1 / audio.RipFrameSec
	arranged, ringing, notes, strung, again := 0, 0, 0, 0, 0
	var past []float64
	for i, l := range c.loops {
		var changes []int // the frames the chord changes at, where a pedal lifts
		for k := 1; k < len(l.Chords); k++ {
			changes = append(changes, l.Chords[k].Frame)
		}
		rings := false
		for _, e := range l.Events {
			if e.Rings == 0 {
				continue
			}
			rings, notes = true, notes+1
			past = append(past, float64(e.Rings-e.End)/fps)
			if l.Kind != "arranged" || e.Drum >= 0 || e.Piece != nil || e.Rings <= e.End {
				t.Fatalf("loop %d (%s): an event of drum %d from frame %d to %d rings to %d", i, l.Kind, e.Drum, e.Frame, e.End, e.Rings)
			}
			written, most := audio.RipFamilies[max(e.Family, 0)], e.Frame+int(nsynthHold*math.Exp2(float64(sampledReach+1)/12)*fps)+1
			if e.Voice != nil {
				w := audio.VoiceWaves[e.Wave]
				if w != "string" && w != "modal" {
					t.Errorf("loop %d: midi %d on %s, a %s voice, rings", i, e.MIDI, e.Instr, w)
					continue
				}
				written, most = cmp.Or(voiceFamilies[e.Instr], "unknown"), e.Frame+int(ringFor(audio.VoiceFromGenes(w, e.Voice), e.MIDI)*fps)+1
			} else if !slices.Contains([]string{"piano", "guitar", "bass"}, written) {
				t.Errorf("loop %d: midi %d on a recorded %s rings", i, e.MIDI, written)
				continue
			}
			if e.Rings > most {
				t.Errorf("loop %d: midi %d on %s rings from frame %d to %d, past %d where it rings out", i, e.MIDI, e.Instr, e.Frame, e.Rings, most)
			}
			struck := slices.ContainsFunc(l.Events, func(o corpusEvent) bool {
				return o.Frame > e.Frame && o.Frame < e.Rings && o.Part == e.Part && o.Instr == e.Instr && o.MIDI == e.MIDI
			})
			if written == "guitar" || written == "bass" { // a string of its own may strike the key
				strung, again = strung+1, again+b2i(struck)
				continue
			}
			if k := slices.IndexFunc(changes, func(f int) bool { return f > e.End }); struck || k >= 0 && e.Rings > changes[k]+1 {
				t.Errorf("loop %d: midi %d on %s rings to frame %d past its key struck again or the chord's change", i, e.MIDI, e.Instr, e.Rings)
			}
		}
		if l.Kind == "arranged" {
			arranged, ringing = arranged+1, ringing+b2i(rings)
		}
	}
	slices.Sort(past)
	t.Logf("%d of %d arranged loops ring, %d notes past their ends by a median %.2f s, nine in ten under %.2f; %d on strings, %d of them their key struck again on another", ringing, arranged, notes, past[len(past)/2], past[len(past)*9/10], strung, again)
	if share := float64(ringing) / float64(arranged); share < ringShare/2 || share > ringShare+0.03 || again > strung/20 {
		t.Errorf("%.3f of the arranged loops ring, want %.2f at most and half of it at least; %d of %d notes on strings rang on past their key struck again", share, ringShare, again, strung)
	}
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	sr := float64(audio.AudioSampleRate)
	level := func(x []float64, from float64, f float64) float64 { // at f Hz over 0.2 s, a Hann window's
		lo, w := int(from*sr), int(0.2*sr)
		if lo < 0 || lo+w > len(x) {
			return -1
		}
		c := 2 * math.Cos(2*math.Pi*f/sr)
		var a, b float64
		for k, v := range x[lo : lo+w] {
			a, b = v*(0.5-0.5*math.Cos(2*math.Pi*float64(k)/float64(w)))+c*a-b, a
		}
		return math.Sqrt(max(a*a+b*b-c*a*b, 1e-30))
	}
	rms := func(x []float64, from float64) float64 { // over 50 ms
		var e float64
		for _, v := range x[int(from*sr):int((from+0.05)*sr)] {
			e += v * v
		}
		return math.Sqrt(e / (0.05 * sr))
	}
	for _, v := range audio.RegisteredVoices() {
		if ringFor(v, 60) == 0 {
			continue
		}
		for _, key := range []int{40, 52, 64, 76, 88} {
			d, peak := ringFor(v, key), 0.0
			x := audio.RenderNote(v, key, 0.8, d+0.5, 0.5)
			for at := 0.0; at < 0.3; at += 0.01 {
				peak = max(peak, rms(x, at))
			}
			if by, half := 20*math.Log10(peak/rms(x, d)), 20*math.Log10(peak/rms(x, d/2)); by < 55 || half > 45 {
				t.Errorf("%s's key %d falls %.1f dB by %.2f s, where it rings out, and %.1f by half of it", v.Name, key, by, d, half)
			}
		}
	}
	loops, err := s.corpus(tuneOptions{loops: 48, bars: 2, seed: 4})
	if err != nil {
		t.Fatal(err)
	}
	var rung, stopped []float64 // a note's level 0.05 s past its end over its own at its start, in dB
	for _, l := range loops {
		for j, e := range l.label.Events {
			if e.Voice == nil || e.MIDI < 60 || audio.VoiceWaves[e.Wave] != "string" && audio.VoiceWaves[e.Wave] != "modal" {
				continue
			}
			f, end := audio.NoteFreq(e.MIDI)*math.Exp2(l.label.Tuning/1200), float64(e.End)/fps
			from, to := e.End+int(0.05*fps), e.End+int(0.3*fps)
			alone := true // nothing else sounds at its pitch: a key, or a partial, of another note
			for k, o := range l.label.Events {
				d := e.MIDI - o.MIDI
				alone = alone && (k == j || o.Drum >= 0 || !slices.Contains([]int{-1, 0, 1, 11, 12, 13, 19, 24}, d) || o.Frame >= to || max(o.End, o.Rings)+int(0.15*fps) <= from)
			}
			at, then := level(l.audio, float64(e.Frame)/fps+0.02, f), level(l.audio, end+0.05, f)
			if !alone || at < 0 || then < 0 || e.Rings > 0 && float64(e.Rings)/fps < end+0.3 {
				continue
			}
			if db := 20 * math.Log10(then/at); e.Rings > 0 {
				rung = append(rung, db)
			} else {
				stopped = append(stopped, db)
			}
		}
	}
	if len(rung) < 12 || len(stopped) < 12 {
		t.Fatalf("%d notes ringing and %d stopped to hear", len(rung), len(stopped))
	}
	slices.Sort(rung)
	slices.Sort(stopped)
	t.Logf("past their ends %d notes let ring sound a median %.1f dB under their starts, %d stopped %.1f dB", len(rung), rung[len(rung)/2], len(stopped), stopped[len(stopped)/2])
	if rung[len(rung)/2] < stopped[len(stopped)/2]+12 {
		t.Error("a note let ring sounds past its end no more than one stopped there")
	}
}

// TestAGlidingCorpusLabelsWhereEachMovingNoteSits: under glide a share of the
// arranged notes bend or scoop and of the voices sway, each such note labeled
// with its cents from its cell's center at every frame, the tuning in them; a
// note that holds its pitch carries none, and a render leaves the registered
// voices as they were
func TestAGlidingCorpusLabelsWhereEachMovingNoteSits(t *testing.T) {
	gliding := labelCorpus(t)
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	lead := *audio.VoiceDefByName("lead")
	if err := s.exportCorpus(t.TempDir(), tuneOptions{loops: 4, bars: 1, seed: 5, aug: true, glide: true, nowav: true}); err != nil {
		t.Fatal(err)
	}
	if *audio.VoiceDefByName("lead") != lead {
		t.Error("the registered lead was not put back")
	}
	bent, swaying, held := 0, 0, 0
	for i, lab := range gliding.loops {
		for _, e := range lab.Events {
			switch {
			case e.Cents == nil:
				held += min(len(e.Voice), 1)
				continue
			case e.Voice == nil || len(e.Cents) != max(e.End-e.Frame, 1):
				t.Fatalf("loop %d: %d cents over frames %d to %d, %d genes", i, len(e.Cents), e.Frame, e.End, len(e.Voice))
			case math.Abs(e.Cents[len(e.Cents)-1]-e.Cents[0]) > 60:
				bent++
			default:
				swaying++
			}
		}
	}
	if bent == 0 || swaying == 0 || held == 0 {
		t.Errorf("%d note(s) bent, %d swaying, %d held", bent, swaying, held)
	}
	// a second's note bending two semitones from its half: at the loop's tuning
	// until then, and all but the last frame's share of the bend on at its end
	saw := &audio.VoiceDef{Wave: "saw"}
	c := noteCents(saw, audio.RipEvent{Bend: 2, BendAt: 0.5}, 0, 1, -20, 0, 87)
	if len(c) != 87 || c[0] != -20 || c[43] != -20 || math.Abs(c[86]-179.4) > 0.11 {
		t.Errorf("a bent note's cents %v", c)
	}
	if c := noteCents(saw, audio.RipEvent{}, 0, 1, -20, 0, 87); c != nil {
		t.Errorf("a held note labeled %v", c)
	}
}

// TestAPitchTrackPlacesARecordingsNotes: a gliding voice's loop, its cents written
// out as a CSV track and as a JAMS file of two strings, comes back through from to
// a tenth. A frame the track leaves unvoiced or holds a semitone off is null, a
// note it never voices lists none, labels writes the same again, a recording with
// no track is as without the column, and a finer track is read along its line.
func TestAPitchTrackPlacesARecordingsNotes(t *testing.T) {
	dir := t.TempDir()
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	labels, engine := filepath.Join(dir, "labels"), filepath.Join(dir, "engine")
	const drawn = 2000 // a voice alone gliding twice: about 4 loops in 1,000, wherever the draws put them
	o := tuneOptions{loops: drawn, bars: 2, seed: 1, tempos: corpusTempos, glide: true, labels: true, unheard: true}
	if err := s.exportCorpus(labels, o); err != nil {
		t.Fatal(err)
	}
	var eng corpusLoop // the first loop that is a gliding voice alone
	at, hole, cut := -1, -1, -1
	for i := 0; i < drawn && at < 0; i++ {
		data, _ := os.ReadFile(filepath.Join(labels, fmt.Sprintf("loop_%03d.json", i)))
		if eng = (corpusLoop{}); json.Unmarshal(data, &eng) != nil {
			t.Fatalf("loop %d: %s", i, data)
		}
		alone := len(eng.Events) > 0
		for k, e := range eng.Events {
			alone = alone && e.Drum < 0 && e.Voice != nil && (k == 0 || eng.Events[k-1].End <= e.Frame)
		}
		// the tracks leave a frame of one moving note unvoiced and hold another a semitone and a half off, and never voice a second
		hole, cut = -1, -1
		for k, e := range eng.Events {
			if !alone || e.Cents == nil {
				continue
			}
			if hole < 0 && len(e.Cents) > 8 && math.Abs(e.Cents[3]) < 100 && math.Abs(e.Cents[5]) < 100 {
				hole = k
			} else if cut < 0 {
				cut = k
			}
		}
		if hole >= 0 && cut >= 0 {
			at = i
		}
	}
	if at < 0 {
		t.Fatal("no loop of a gliding voice alone")
	}
	o.labels, o.part, o.parts = false, at, drawn
	if err := s.exportCorpus(engine, o); err != nil {
		t.Fatal(err)
	}
	name := fmt.Sprintf("loop_%03d", at)
	wav, _ := os.ReadFile(filepath.Join(engine, name+".wav"))
	rendered, _ := os.ReadFile(filepath.Join(engine, name+".json"))
	if alone, _ := os.ReadFile(filepath.Join(labels, name+".json")); len(wav) == 0 || !bytes.Equal(rendered, alone) {
		t.Fatalf("%s rendered labeled %s, its labels alone %s", name, rendered, alone)
	}
	sits := func(e corpusEvent, i int) float64 { // where the engine's note sits at its frame i
		if e.Cents == nil {
			return eng.Tuning
		}
		return e.Cents[i]
	}
	hz := func(midi int, cents float64) float64 { return 440 * math.Pow(2, (float64(midi)+cents/100-69)/12) }
	type obs = map[string]any
	voice := make([]float64, eng.Frames) // the track of the whole voice, 0 where nothing is voiced, -1 its hole
	var of [2][]float64                  // and of each string, which takes two notes in turn
	var held [2][]obs
	var recorded []audio.RipNote
	for k, e := range eng.Events {
		str := k / 2 % 2
		if of[str] == nil {
			of[str] = make([]float64, eng.Frames)
		}
		held[str] = append(held[str], obs{"time": float64(e.Frame) * audio.RipFrameSec, "duration": float64(e.End-e.Frame) * audio.RipFrameSec, "value": float64(e.MIDI) + 0.2})
		recorded = append(recorded, audio.RipNote{Start: float64(e.Frame) * audio.RipFrameSec, End: float64(e.End) * audio.RipFrameSec, MIDI: e.MIDI, Vel: 0.8})
		for i := range max(e.End-e.Frame, 1) {
			at := hz(e.MIDI, sits(e, i))
			switch {
			case k == cut:
				at = 0
			case k == hole && i == 3:
				at = -1
			case k == hole && i == 5:
				at *= math.Pow(2, 1.5/12)
			}
			voice[e.Frame+i], of[str][e.Frame+i] = at, at
		}
	}
	track := ""
	var contour [2][]obs
	for f, at := range voice {
		sec := float64(f) * audio.RipFrameSec
		track += fmt.Sprintf("%.6f,%.4f\n", sec, max(at, 0))
		for str := range of {
			sample := obs{"time": sec, "duration": 0.0, "value": obs{"index": 0, "frequency": max(of[str][f], 0), "voiced": of[str][f] > 0}}
			if of[str][f] < 0 {
				sample["value"].(obs)["frequency"] = 220.0 // a frequency the string's track calls unvoiced
			}
			if of[str][f] != 0 || str == 1 { // the first string's track holds no sample where it voices nothing
				contour[str] = append(contour[str], sample)
			}
		}
	}
	columns := obs{"time": []any{}, "duration": []any{}, "value": []any{}} // the second string's track a list a field
	for _, o := range contour[1] {
		for name := range columns {
			columns[name] = append(columns[name].([]any), o[name])
		}
	}
	jam, err := json.Marshal(obs{"annotations": []obs{
		{"namespace": "tempo", "data": []obs{{"time": 0.0, "duration": 4.0, "value": 120.0}}},
		{"namespace": "pitch_contour", "annotation_metadata": obs{"data_source": "0"}, "data": contour[0]},
		{"namespace": "pitch_contour", "data": columns},
		{"namespace": "note_midi", "annotation_metadata": obs{"data_source": "0"}, "data": held[0]},
		{"namespace": "note_midi", "data": held[1]},
	}})
	if err != nil {
		t.Fatal(err)
	}
	var mid bytes.Buffer
	if err := audio.WriteMIDI(&mid, recorded, nil, nil, 120, audio.Meter{}); err != nil {
		t.Fatal(err)
	}
	rec := func(name string) string { return filepath.Join(dir, "rec", name) }
	for name, data := range map[string]string{"csv.wav": string(wav), "jams.wav": string(wav), "none.wav": string(wav), "notes.mid": mid.String(),
		"track.csv": track, "strings.jams": string(jam), "plain.csv": "audio_filename,midi_filename\nnone.wav,notes.mid\n",
		"list.csv": "audio_filename,midi_filename,pitch\ncsv.wav,notes.mid,track.csv\njams.wav,notes.mid,strings.jams\nnone.wav,notes.mid,\n"} {
		writeFile(t, rec(name), data)
	}
	out.Reset()
	line := fmt.Sprintf("corpus %s from %s", filepath.Join(dir, "tracked"), rec("list.csv"))
	runOrFatal(t, s, &out, fmt.Sprintf("%s\ncorpus %s from %s\n", line, filepath.Join(dir, "plain"), rec("plain.csv")))
	if want := fmt.Sprintf("%d of %d note(s) placed by a pitch track", 2*len(eng.Events)-2, 2*len(eng.Events)); !strings.Contains(out.String(), want) {
		t.Errorf("want %s:\n%s", want, out.String())
	}
	plain, _ := os.ReadFile(filepath.Join(dir, "plain", "loop_000.json"))
	for i := range 3 {
		file := filepath.Join(dir, "tracked", fmt.Sprintf("loop_%03d.json", i))
		data, _ := os.ReadFile(file)
		var lab struct {
			Source string
			Events []struct {
				Frame, End, MIDI int
				Cents            []*float64
			}
		}
		if err := json.Unmarshal(data, &lab); err != nil || len(lab.Events) != len(eng.Events) {
			t.Fatalf("loop %d: %d event(s), %v, want the voice's %d", i, len(lab.Events), err, len(eng.Events))
		}
		if lab.Source == "none.wav" {
			if !bytes.Equal(data, plain) || len(plain) == 0 || bytes.Contains(data, []byte("cents")) {
				t.Errorf("a recording with no track is labeled\n%s\nand without the column\n%s", data, plain)
			}
			continue
		}
		for k, e := range lab.Events {
			w := eng.Events[k]
			if e.Frame != w.Frame || e.End != w.End || e.MIDI != w.MIDI || len(e.Cents) != max(w.End-w.Frame, 1) && k != cut || e.Cents != nil && k == cut {
				t.Fatalf("%s: note %d over frames %d to %d lists %d cents, the engine's over %d to %d", lab.Source, k, e.Frame, e.End, len(e.Cents), w.Frame, w.End)
			}
			for i, c := range e.Cents {
				want := sits(w, i)
				if asked := math.Abs(want) < 100 && (k != hole || i != 3 && i != 5); asked != (c != nil) || asked && math.Abs(*c-want) > 0.05 {
					t.Fatalf("%s: note %d frame %d reads %v, the engine's at %.1f, asked %v", lab.Source, k, i, c, want, asked)
				}
			}
		}
		if lab.Source == "csv.wav" {
			writeFile(t, file, strings.ReplaceAll(string(data), `"cents":`, `"was":`))
			runOrFatal(t, s, &out, line+" labels\n")
			if again, _ := os.ReadFile(file); !bytes.Equal(again, data) {
				t.Errorf("labels wrote the track's readings as\n%s\nwant\n%s", again, data)
			}
		}
	}
	// a track on its collection's grid, two samples a frame: read along its line, and silent where a sample is missing
	fine := "time,f0\n"
	for j := range 200 {
		if j != 100 {
			fine += fmt.Sprintf("%.4f,%.4f\n", 0.0058*float64(j), hz(60, float64(j)/2))
		}
	}
	writeFile(t, rec("fine.csv"), fine)
	tracks, err := readPitch(rec("fine.csv"))
	if err != nil || len(tracks) != 1 || math.Abs(tracks[0].at(0.0058*44.5)-60.2225) > 1e-4 || !math.IsNaN(tracks[0].at(0.58)) || !math.IsNaN(tracks[0].at(1.17)) {
		t.Errorf("a finer track: %v, %d track(s) reading %v between two samples, %v at a missing one", err, len(tracks), tracks[0].at(0.0058*44.5), tracks[0].at(0.58))
	}
}

// TestAVoiceSoundsAsTheFamilyOfARegisteredVoiceNearIt: a registered voice and one
// redrawn within reach of it are its name's family, a voice of another name near
// one is that one's, and one on another wave or just past the reach is unknown
func TestAVoiceSoundsAsTheFamilyOfARegisteredVoiceNearIt(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	known := familyVoices()
	piano, lead := audio.VoiceDefByName("piano"), audio.VoiceDefByName("lead")
	near, past := piano.Genes(), piano.Genes()
	for i := range near {
		near[i] = min(near[i]+0.2, 1)  // 0.19 from the piano, inside the reach
		past[i] = min(past[i]+0.25, 1) // 0.24 from the piano and 0.35 from the bass, past it
	}
	for _, c := range []struct {
		name string
		v    *audio.VoiceDef
		want string
	}{
		{"piano", piano, "piano"}, {"pluck", audio.VoiceDefByName("pluck"), "guitar"}, {"lead", lead, "synth"},
		{"piano", audio.VoiceFromGenes("modal", near), "piano"},
		{"organ", lead, "synth"},
		{"piano", audio.VoiceFromGenes("saw", piano.Genes()), "unknown"},
		{"piano", audio.VoiceFromGenes("modal", past), "unknown"},
	} {
		if got := voiceFamily(known, c.name, c.v); got != familyIndex(c.want) {
			t.Errorf("%s on %q: family %d, want %s", c.name, c.v.Wave, got, c.want)
		}
	}
}

// TestANoteIsLetGoOnlyAfterItsInstrumentHasSpoken: a part's voice comes within
// sampledSpeak of its loudest by the part's shortest note, and fits passes over
// a recording, here one the engine lays slowly, for a part it would let go
// sooner; a line on recorded notes sounds at each label's pitch and frame, its
// label carrying its family alone, and a silent instrument is passed over
func TestANoteIsLetGoOnlyAfterItsInstrumentHasSpoken(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	sr, spoken := float64(audio.AudioSampleRate), math.Pow(10, -sampledSpeak/20.0)
	var instrs []audio.InstrumentType
	for _, v := range audio.RegisteredVoices() {
		i, _ := audio.InstrumentByName(v.Name)
		instrs = append(instrs, i)
	}
	for k := range 24 {
		rng := rand.New(rand.NewPCG(uint64(k), 5))
		spans := map[audio.InstrumentType]span{}
		for _, i := range instrs {
			keys := familyKeys(audio.InstrumentName(i))
			spans[i] = span{keys[0], keys[1], int((0.05 + 0.45*rng.Float64()) * sr)}
		}
		voices, _, restore := s.loopVoices(instrs, spans, k%2 == 1, rng, nil, false)
		restore()
		for _, i := range instrs {
			v, sp := voices[audio.InstrumentName(i)], spans[i]
			key, shortest := (sp.lo+sp.hi)/2, float64(sp.shortest)/sr
			let := loudest(audio.RenderNote(v, key, 1, shortest, 0.1), sampledWindow)
			held := loudest(audio.RenderNote(v, key, 1, 1, 0), sampledWindow)
			if v.Attack > shortest || let < held*spoken {
				t.Errorf("%s rising over %.3f s for notes of %.3f s: %.1f dB under its held note's loudest", v.Name, v.Attack, shortest, 20*math.Log10(held/let))
			}
		}
	}
	dir, quiet := t.TempDir(), t.TempDir()
	const cents = 30
	for _, in := range []struct {
		dir, name string
		amp       float64
	}{{dir, "bass_synthetic_000", 0.5}, {dir, "synth_lead_synthetic_001", 0.5}, {quiet, "keyboard_acoustic_002", 0},
		{dir, "guitar_acoustic_003", 0.5}, {dir, "keyboard_electronic_004", 0.5}, {dir, "vocal_acoustic_005", 0.5}} {
		if err := writeNSynth(in.dir, in.name, in.amp, 21, 108, 4); err != nil { // a partial set, as a train slice holds, with the families a band plays on
			t.Fatal(err)
		}
	}
	set, err := loadSampleSet(dir)
	if err != nil || len(set.bass) != 1 || len(set.other) != 4 {
		t.Fatalf("index: %v, %d bass and %d other instrument(s)", err, len(set.bass), len(set.other))
	}
	sps := audio.SamplesPerStep(120)
	notes := []audio.RipEvent{{At: 2 * sps, For: 2 * sps, MIDI: 62, Vel: 0.8}, {At: 14*sps + 1234, For: 2 * sps, MIDI: 58, Vel: 0.5}, {At: 26 * sps, For: 2 * sps, MIDI: 71, Vel: 1}}
	lead := set.other[slices.IndexFunc(set.other, func(in *sampleInstr) bool { return in.name == "synth_lead_synthetic_001" })]
	_, line, err := set.play(lead, notes, 32*sps, cents, map[sampleKey][]float64{}, true)
	if err != nil {
		t.Fatal(err)
	}
	sr, frame := float64(audio.AudioSampleRate), audio.RipFrameSec*audio.AudioSampleRate
	power := func(x []float64, f float64) float64 { // Goertzel
		var s1, s2 float64
		c := 2 * math.Cos(2*math.Pi*f/sr)
		for _, v := range x {
			s1, s2 = v+c*s1-s2, s1
		}
		return s1*s1 + s2*s2 - c*s1*s2
	}
	for _, e := range notes {
		onset := e.At - int(frame)
		for math.Abs(line[onset]) < 0.05 {
			onset++
		}
		if d := float64(onset - e.At); d < -frame || d > frame {
			t.Errorf("midi %d sounds %.0f samples from its label, past a frame", e.MIDI, d)
		}
		win, heard := line[e.At+1000:e.At+5000], 0
		for m := 40; m < 90; m++ {
			if power(win, audio.NoteFreq(m)*math.Exp2(cents/1200.0)) > power(win, audio.NoteFreq(heard)*math.Exp2(cents/1200.0)) {
				heard = m
			}
		}
		if heard != e.MIDI {
			t.Errorf("midi %d labeled sounds as %d", e.MIDI, heard)
		}
	}
	set.share = 1
	corpus := filepath.Join(dir, "corpus")
	o := tuneOptions{loops: 3, bars: 2, seed: 2, aug: true, samples: set}
	if err := s.exportCorpus(corpus, o); err != nil {
		t.Fatal(err)
	}
	m := regexp.MustCompile(`(\d+) of (\d+) tonal part\(s\)`).FindStringSubmatch(out.String())
	if m == nil || m[1] != m[2] || m[1] == "0" {
		t.Fatalf("not every tonal part played on the recorded notes:\n%s", out.String())
	}
	var labels [3][]byte
	for i := range 3 {
		var lab corpusLoop
		data, _ := os.ReadFile(filepath.Join(corpus, fmt.Sprintf("loop_%03d.json", i)))
		if err := json.Unmarshal(data, &lab); err != nil {
			t.Fatal(err)
		}
		labels[i] = data
		for _, e := range lab.Events {
			if e.Drum == -1 && (e.Wave != -1 || e.Voice != nil || !slices.ContainsFunc(append(slices.Clip(set.bass), set.other...), func(in *sampleInstr) bool { return in.family == e.Family })) {
				t.Errorf("loop %d: sampled midi %d labeled wave %d, voice %v, family %d", i, e.MIDI, e.Wave, e.Voice, e.Family)
			}
			if e.Drum >= 0 && e.Family != familyIndex("drums") {
				t.Errorf("loop %d: a hit labeled family %d", i, e.Family)
			}
		}
	}
	// a labels pass reads where each recorded note ends and shifts none
	writeFile(t, filepath.Join(corpus, "loop_001.json"), "cut")
	o.labels = true
	if err := s.exportCorpus(corpus, o); err != nil {
		t.Fatal(err)
	}
	for i, want := range labels {
		if got, _ := os.ReadFile(filepath.Join(corpus, fmt.Sprintf("loop_%03d.json", i))); !bytes.Equal(got, want) {
			t.Errorf("loop %d: labels wrote another label than the export", i)
		}
	}
	silent, err := loadSampleSet(quiet)
	if err != nil {
		t.Fatal(err)
	}
	set.other, set.share = silent.other, 1
	loops, err := s.corpus(tuneOptions{loops: 3, bars: 2, seed: 2, samples: set})
	if err != nil {
		t.Fatalf("a silent note ended the corpus: %v", err)
	}
	for i, l := range loops {
		for _, e := range l.label.Events {
			if e.Instr == silent.other[0].name {
				t.Errorf("loop %d played a note on the silent instrument", i)
			}
		}
	}
	// the engine's pad rising over 0.6 s, laid as a recording of strings, speaks
	// where its recording comes within sampledSpeak of its loudest window
	slow := t.TempDir()
	rising := *audio.VoiceDefByName("pad")
	rising.Attack = 0.6
	if err := writeNotes(slow, "string_synthetic_003", 36, 84, 4, func(p int) []float64 {
		return audio.Resample(audio.RenderNote(&rising, p, 0.8, nsynthHold, 4-nsynthHold), audio.AudioSampleRate, nsynthRate)
	}); err != nil {
		t.Fatal(err)
	}
	strings, err := loadSampleSet(slow)
	if err != nil || len(strings.other) != 1 {
		t.Fatalf("the slow set: %v", err)
	}
	in := strings.other[0]
	h, err := strings.heard(in.layer(60, 0.8).file)
	if at := listen(audio.RenderNote(&rising, 60, 0.8, nsynthHold, 0), audio.AudioSampleRate).speak; err != nil ||
		math.Abs(float64(h.speak)/nsynthRate-float64(at)/sr) > sampledWindow/2 || h.speak < nsynthRate/5 {
		t.Fatalf("the slow recording speaks at %.3f s, the engine's note at %.3f s: %v", float64(h.speak)/nsynthRate, float64(at)/sr, err)
	}
	// fits takes it for a note held until it speaks, shifted as play shifts it,
	// and passes over it for one let go a sample sooner, or held as long as the
	// recording speaks unshifted where the shift down slows it
	for _, c := range []struct {
		midi, less int
		shifted    bool
		want       bool
	}{{60, 0, true, true}, {60, 1, true, false}, {61, 0, true, true}, {61, 1, true, false}, {59, 0, true, true}, {59, 1, true, false}, {59, 0, false, false}} {
		pitch := in.nearest(c.midi)
		hp, _ := strings.heard(in.layer(pitch, 0.8).file)
		ratio := 1.0
		if c.shifted {
			ratio = math.Exp2(float64(c.midi-pitch) / 12)
		}
		e := audio.RipEvent{For: shiftedLen(hp.speak, ratio) - c.less, MIDI: c.midi, Vel: 0.8}
		if ok, err := strings.fits(in, []audio.RipEvent{{For: int(sr), MIDI: 64, Vel: 0.8}, e}); ok != c.want || err != nil {
			t.Errorf("midi %d held %d samples: fits %v, want %v (%v)", c.midi, e.For, ok, c.want, err)
		}
	}
	// a corpus plays on it only the parts whose notes it speaks within
	strings.share = 1
	loops, err = s.corpus(tuneOptions{loops: 8, bars: 2, seed: 2, samples: strings, labels: true})
	if err != nil {
		t.Fatal(err)
	}
	tonal, played, slowNotes := 0, 0, 0
	for i, l := range loops {
		tonal, played = tonal+l.tonal, played+l.sampled
		for _, e := range l.label.Events {
			if e.Instr != in.name {
				continue
			}
			slowNotes++
			pitch := in.nearest(e.MIDI)
			hn, _ := strings.heard(in.layer(pitch, e.Vel).file)
			if need := float64(shiftedLen(hn.speak, math.Exp2(float64(e.MIDI-pitch)/12))) / sr; float64(e.End-e.Frame+1)*audio.RipFrameSec < need {
				t.Errorf("loop %d: midi %d on the slow strings let go at frame %d of %d, before %.3f s", i, e.MIDI, e.End, e.Frame, need)
			}
		}
	}
	if played == 0 || played == tonal || slowNotes == 0 {
		t.Errorf("%d of %d tonal parts, %d notes, on the slow strings", played, tonal, slowNotes)
	}
	t.Logf("the slow strings speak at %.3f s and play %d of %d tonal parts, %d notes", float64(h.speak)/nsynthRate, played, tonal, slowNotes)
}

// TestBenchGradesEachMeterAndListsEveryLoop: bench renders fresh loops, clean
// and augmented, and grades the model on both; meters grades each meter's
// loops apart, with the rips that read the meter; verbose lists a line per loop
// with its meter, and then the three worst by total
func TestBenchGradesEachMeterAndListsEveryLoop(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	cfg := ripmodels.FrameSpec()
	cfg.Dim, cfg.Heads, cfg.Layers, cfg.FFN = 8, 2, 1, 8
	m, err := transformer.NewRandom(cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	if s.frontEnd, err = ripmodels.New(m); err != nil {
		t.Fatal(err)
	}
	const loops = 4
	runOrFatal(t, s, &out, fmt.Sprintf("bench %d 4 meters verbose\n", loops)) // the seed's fourth loop is 6/8, four bars of it 5 s
	said := out.String()
	for _, row := range []string{"model on 4 clean loop(s): ", "model on 4 augmented loop(s): ", "  in 6/8, 1 loop(s): ", "  in 4/4, 3 loop(s): ", ", its bar in "} {
		if !strings.Contains(said, row) {
			t.Errorf("no %q in what bench graded:\n%s", row, said)
		}
	}
	if !regexp.MustCompile(`(?m)^loop +3 +140 bpm 6/8 `).MatchString(said) {
		t.Errorf("no loop listed with its meter:\n%s", said)
	}
	var listed, worst int
	for _, l := range strings.Split(said, "\n") {
		switch {
		case strings.HasPrefix(l, "loop "):
			listed++
		case strings.HasPrefix(l, "worst "):
			worst++
		}
	}
	if listed != 2*loops || worst != 3 {
		t.Errorf("%d loop(s) listed and %d worst, want %d and 3:\n%s", listed, worst, 2*loops, said)
	}
}

// TestRunScriptVerb: run executes a script's lines in the session in hand, stops
// at a failing line with its number, and a quit in it ends the script alone
func TestRunScriptVerb(t *testing.T) {
	dir := t.TempDir()
	good := filepath.Join(dir, "good.slab")
	bad := filepath.Join(dir, "bad.slab")
	os.WriteFile(good, []byte("new pattern from_script\nquit\nnew pattern never\n"), 0o644)
	os.WriteFile(bad, []byte("new pattern twice\nnew pattern twice\n"), 0o644)
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, "run "+good+"\n")
	if !s.pats.has("from_script") || s.pats.has("never") {
		t.Errorf("run made %v and %v", s.pats.has("from_script"), s.pats.has("never"))
	}
	if err := Execute(s, "run "+bad); err == nil || !strings.Contains(err.Error(), "line 2") {
		t.Errorf("a failing line gave %v", err)
	}
	// a script's relative paths are its directory's, wherever stapes runs:
	// the recipe writes a document beside itself and a nested run loads it
	beside := filepath.Join(dir, "beside.slab")
	nested := filepath.Join(dir, "nested.slab")
	os.WriteFile(beside, []byte("new pattern kept\nsave pattern kept.toml\nrun nested.slab\n"), 0o644)
	os.WriteFile(nested, []byte("load pattern kept.toml\n"), 0o644)
	runOrFatal(t, s, &out, "run "+beside+"\n")
	if _, err := os.Stat(filepath.Join(dir, "kept.toml")); err != nil || !s.pats.has("kept") || s.base != "" {
		t.Errorf("the recipe's file %v, pattern kept %v, base %q after", err, s.pats.has("kept"), s.base)
	}
}

// TestLongVerbsRunBehindTheScreen: a long verb typed in the TUI, here a script
// that waits, runs on its own goroutine under the frame it found, other keys
// wait for it, and its output and its end reach the log and the screen
func TestLongVerbsRunBehindTheScreen(t *testing.T) {
	slab := filepath.Join(t.TempDir(), "slow.slab")
	writeFile(t, slab, "wait 300\nnew pattern behind\n")
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	lb := NewLogBuffer(50)
	s.SetOut(lb)
	a := newTUIApp(s, lb)
	a.term, a.w, a.h = frameTerm{}, 100, 40
	a.render()
	a.exec("run " + slab)
	if a.busy == "" {
		t.Fatal("the script did not go behind the screen")
	}
	a.handle(terminal.Event{Type: terminal.EventKey, Key: terminal.KeyRune, Rune: 'n'})
	if a.mode != modeNormal {
		t.Error("a key opened a prompt while busy")
	}
	a.render()
	waitFor(t, func() bool {
		a.handle(terminal.Event{Type: terminal.EventKey, Key: terminal.KeyNone})
		return a.busy == ""
	}, "the script never ended")
	lines := strings.Join(lb.Lines(), "\n")
	if !strings.Contains(lines, `created pattern "behind"`) || !strings.Contains(lines, "only the keys below work") {
		t.Errorf("the log after:\n%s", lines)
	}
}

// TestLoadTellsAFileByWhatItIs: load and merge take a file alone and read it
// by its tables, run a .slab, and send a .wav to rip; run refuses a document
// with the same hint; play plays a .wav as it is.
func TestLoadTellsAFileByWhatItIs(t *testing.T) {
	dir := t.TempDir()
	pat := filepath.Join(dir, "pats.toml")
	os.WriteFile(pat, []byte("[[pattern]]\nname = \"by_tables\"\nsteps = 16\n[[pattern.track]]\ninstr = \"kick\"\nevent = [{ pos = 0, vel = 1.0 }]\n"), 0o644)
	slab := filepath.Join(dir, "make.slab")
	os.WriteFile(slab, []byte("new pattern by_script\n"), 0o644)
	wav := filepath.Join(dir, "clip.wav")
	writeWAV(t, wav, thumpLoop())
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, "load "+pat+"\nmerge "+slab+"\n! load "+wav+"\n! run "+pat+"\nplay "+wav+" 0.5\n")
	if !s.pats.has("by_tables") || !s.pats.has("by_script") {
		t.Errorf("by tables %v, by script %v:\n%s", s.pats.has("by_tables"), s.pats.has("by_script"), out.String())
	}
	if err := Execute(s, "load "+wav); err == nil || !strings.Contains(err.Error(), "rip <file>") {
		t.Errorf("load of a recording: %v", err)
	}
	if err := Execute(s, "run "+pat); err == nil || !strings.Contains(err.Error(), "load or merge") {
		t.Errorf("run of a document: %v", err)
	}
	if !strings.Contains(out.String(), "hearing clip.wav's recording from 0.0s") {
		t.Errorf("play of a recording:\n%s", out.String())
	}
}

// TestDocumentsMadeHereSaveAsMarshaled: the drums compress matched and the
// voices fit fitted, then the patterns and the song they leave, a step holding
// a bend, save byte for byte as audio.MarshalSoundsFile and MarshalPatternFile
// write them, to a new file and bare over it once loaded and changed, and load
// back as they were saved.
func TestDocumentsMadeHereSaveAsMarshaled(t *testing.T) {
	dir := t.TempDir()
	wav, sounds, music := filepath.Join(dir, "loop.wav"), filepath.Join(dir, "sounds.toml"), filepath.Join(dir, "music.toml")
	writeWAV(t, wav, thumpLoop())
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	marshaled := func(file, when string) {
		t.Helper()
		want, err := audio.MarshalSoundsFile(&audio.SoundSpecFile{Include: s.sounds.include, Sound: s.sounds.all(), Voice: s.voices.all()})
		if file == music {
			want, err = audio.MarshalPatternFile(&audio.PatternSpecFile{Pattern: s.pats.all(), Song: s.songs.all()})
		}
		if got, rerr := os.ReadFile(file); err != nil || rerr != nil || !bytes.Equal(got, want) {
			t.Fatalf("%s, %s is not the session as marshaled (%v, %v):\n%s", when, filepath.Base(file), err, rerr, got)
		}
	}
	runOrFatal(t, s, &out, fmt.Sprintf("rip %s loop\nfit loop\ncompress loop\nsave sound %s\n", wav, sounds))
	if len(s.sounds.order) == 0 || len(s.voices.order) == 0 {
		t.Fatalf("%d matched drum(s) and %d fitted voice(s) to save, want some of each:\n%s", len(s.sounds.order), len(s.voices.order), out.String())
	}
	marshaled(sounds, "made here")
	runOrFatal(t, s, &out, "load sound "+sounds+"\n")
	marshaled(sounds, "loaded back")
	runOrFatal(t, s, &out, "set "+s.voices.order[0]+".desc kept\nsave sound\n")
	marshaled(sounds, "changed and saved bare")
	note := "loop_bass_1.track.0.event.0" // the first note heard, on either line
	if s.pats.has("loop_melody_1") {
		note = "loop_melody_1.track.0.event.0"
	}
	runOrFatal(t, s, &out, fmt.Sprintf("set %[1]s.bend 2\nset %[1]s.bend_at 0.5\nsave pattern %[2]s\n", note, music))
	marshaled(music, "made here")
	runOrFatal(t, s, &out, "load pattern "+music+"\n")
	marshaled(music, "loaded back")
	runOrFatal(t, s, &out, "set "+note+".vel 0.25\nsave pattern\n")
	marshaled(music, "changed and saved bare")
}

// authoredMusic and authoredSounds stand in for documents a person wrote: a
// comment of the file's, macros, and an entry under a comment that invokes
// one; the sounds include a file beside them.
const authoredMusic = `# A beat as its author wrote it.

[macros.Hit]
params = { pos = "int" }
body = { pos = "${pos}", vel = 1.0 }

# a lane is one drum on every pos
[macros.Lane]
params = { instr = "string", pos = "array" }
body = { instr = "${instr}", event = [{ macro = "Hit", each = { pos = "${pos}" } }] }

# four on the floor
[[pattern]]
name = "floor"
steps = 16
[[pattern.track]]
macro = "Lane"
instr = "kick"
pos = [0, 4, 8, 12]
`

const authoredSounds = `# Sounds as their author wrote them.

include = ["more.toml"] # beside this file

# a blip is one sine
[macros.Blip]
params = { name = "string", freq = "float" }
body = { name = "${name}", duration = 0.1, layer = [{ source = { kind = "osc", wave = "sine", freq = "${freq}" } }] }

# the low one
[[sound]]
macro = "Blip"
name = "low"
freq = 220
`

// TestASavedDocumentIsStillItsAuthors: a document a person wrote, loaded,
// edited and saved bare, keeps its text down to its first entry and the
// comment above that entry byte for byte, writes the edited entry as the
// invocation that still makes it, and loads to what the session holds.
func TestASavedDocumentIsStillItsAuthors(t *testing.T) {
	file := filepath.Join(t.TempDir(), "music.toml")
	writeFile(t, file, authoredMusic)
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	held := func() []byte {
		data, err := audio.MarshalPatternFile(&audio.PatternSpecFile{Pattern: s.pats.all(), Song: s.songs.all()})
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	runOrFatal(t, s, &out, "load pattern "+file+"\nset floor.track.0.event.3.pos 14\nsave pattern\n")
	saved, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	own := authoredMusic[:strings.Index(authoredMusic, "name = \"floor\"\n")] + "name = \"floor\"\n"
	if !strings.HasPrefix(string(saved), own) {
		t.Errorf("the author's text or the comment above the entry moved:\n%s", saved)
	}
	if !strings.Contains(string(saved), "macro = \"Lane\"\ninstr = \"kick\"\npos = [0, 4, 8, 14]\n") {
		t.Errorf("the edited entry is not an invocation of its macro:\n%s", saved)
	}
	want := held()
	runOrFatal(t, s, &out, "load pattern "+file+"\n")
	if !bytes.Equal(held(), want) {
		t.Errorf("the saved document loads to other definitions:\n%s", saved)
	}
}

// TestADocumentSavedElsewhereCarriesItsMacrosAndComments: save to another
// file writes over the text of the file the document came from, its include
// as written, leaves that file as it was and moves the document there.
func TestADocumentSavedElsewhereCarriesItsMacrosAndComments(t *testing.T) {
	dir := t.TempDir()
	file, other := filepath.Join(dir, "sounds.toml"), filepath.Join(dir, "other.toml")
	writeFile(t, file, authoredSounds)
	writeFile(t, filepath.Join(dir, "more.toml"), "[[voice]]\nname = \"reed\"\nwave = \"square\"\n")
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, fmt.Sprintf("load sound %s\nset low.layer.0.source.freq 330\nsave sound %s\n", file, other))
	saved, err := os.ReadFile(other)
	if err != nil {
		t.Fatal(err)
	}
	own := authoredSounds[:strings.Index(authoredSounds, "name = \"low\"\n")] + "freq = 330.0\nname = \"low\"\n"
	if !strings.HasPrefix(string(saved), own) || !strings.Contains(string(saved), "name = \"reed\"\n") {
		t.Errorf("the other file lacks the author's text, the invocation or the included voice:\n%s", saved)
	}
	if left, _ := os.ReadFile(file); string(left) != authoredSounds || s.sounds.src != other {
		t.Errorf("the first file changed, or the document stayed at %s:\n%s", s.sounds.src, left)
	}
}

// linesMoved counts each line a holds more often than b, and below zero each
// it holds less often: what differs between two documents in whatever order
// their entries stand.
func linesMoved(a, b []byte) map[string]int {
	moved := map[string]int{}
	for _, l := range bytes.Split(a, []byte("\n")) {
		moved[string(l)]++
	}
	for _, l := range bytes.Split(b, []byte("\n")) {
		moved[string(l)]--
	}
	for l, n := range moved {
		if n == 0 {
			delete(moved, l)
		}
	}
	return moved
}

// TestASeededPatternDocumentSavesAsTheBanksOwn: the patterns builtin seeds have
// no file behind them, yet they save as the bank's own document: byte for byte
// with nothing edited, in one line alone with one step moved, the file loading
// to what the session holds. Once saved, that file is what a later save writes
// over.
func TestASeededPatternDocumentSavesAsTheBanksOwn(t *testing.T) {
	own, err := os.ReadFile(testBank.bankMusic)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	plain, file := filepath.Join(dir, "plain.toml"), filepath.Join(dir, "music.toml")
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, fmt.Sprintf("builtin pattern\nsave pattern %s\nbuiltin pattern\nset beat_driving.track.1.event.3.pos 7\nsave pattern %s\n", plain, file))
	if got, _ := os.ReadFile(plain); !bytes.Equal(got, own) {
		t.Errorf("seeded and saved with nothing edited: %d bytes, not the bank's %d as written", len(got), len(own))
	}
	saved, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	was, is := strings.Split(string(own), "\n"), strings.Split(string(saved), "\n")
	differ := 0
	for i := range min(len(was), len(is)) {
		if was[i] != is[i] {
			differ++
		}
	}
	if len(is) != len(was) || differ != 1 {
		t.Errorf("one step moved and saved: %d line(s) for the bank's %d, %d of them not the bank's", len(is), len(was), differ)
	}
	want, _ := audio.MarshalPatternFile(&audio.PatternSpecFile{Pattern: s.pats.all(), Song: s.songs.all()})
	f, err := audio.LoadPatternFile(saved)
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := audio.MarshalPatternFile(f); !bytes.Equal(got, want) {
		t.Errorf("the saved document loads to other definitions")
	}
	mine := []byte("# mine now\n")
	writeFile(t, file, string(mine)+string(saved))
	runOrFatal(t, s, &out, "save pattern\n")
	if again, _ := os.ReadFile(file); !bytes.HasPrefix(again, mine) {
		t.Errorf("a later save did not write over the file the first made:\n%.300s", again)
	}
}

// TestTheBanksTextFollowsItsDocumentThroughUndo: a MIDI file read in place of
// a seeded document has neither a file nor the bank behind it and saves as
// audio.MarshalPatternFile writes; undo brings the seeded document back, and
// the bank's text with it to save over.
func TestTheBanksTextFollowsItsDocumentThroughUndo(t *testing.T) {
	own, err := os.ReadFile(testBank.bankMusic)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	mid, read, back := filepath.Join(dir, "beat.mid"), filepath.Join(dir, "read.toml"), filepath.Join(dir, "back.toml")
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, fmt.Sprintf("builtin pattern\nwrite beat_driving %[1]s\nload %[1]s\nsave pattern %[2]s\n", mid, read))
	want, _ := audio.MarshalPatternFile(&audio.PatternSpecFile{Pattern: s.pats.all(), Song: s.songs.all()})
	if got, _ := os.ReadFile(read); !bytes.Equal(got, want) {
		t.Fatalf("what replaced the seeded document saved over the bank's text:\n%.300s", got)
	}
	runOrFatal(t, s, &out, "undo\nsave pattern "+back+"\n")
	got, _ := os.ReadFile(back)
	if moved := linesMoved(own, got); len(got) == 0 || len(moved) != 0 {
		t.Errorf("undo brought the patterns back without the bank's text: %d bytes for its %d, %d line(s) differ", len(got), len(own), len(moved))
	}
}

// everyPlayer is every recorded instrument a line can play on by itself
func everyPlayer() (names []string) {
	for _, of := range sampledPlayers {
		names = append(names, of...)
	}
	return names
}

// writeNSynth writes an instrument's recorded notes as NSynth names them, every
// step semitones from lo to hi: a sine at amp, at the set's rate, held 3 s and
// released over the last
func writeNSynth(dir, name string, amp float64, lo, hi, step int) error {
	return writeNotes(dir, name, lo, hi, step, func(p int) []float64 {
		x := make([]float64, 4*nsynthRate)
		for i := range x {
			x[i] = amp * min(1, 4-float64(i)/nsynthRate) * math.Sin(2*math.Pi*audio.NoteFreq(p)*float64(i)/nsynthRate)
		}
		return x
	})
}

// swelling is a singer's recorded note at pitch p: a sine at 0.5 rising over
// its first 0.8 s, held 3 s and released over the last, at the set's rate
func swelling(p int) []float64 {
	x := make([]float64, 4*nsynthRate)
	for i := range x {
		at := float64(i) / nsynthRate
		x[i] = 0.5 * min(1, at/0.8, 4-at) * math.Sin(2*math.Pi*audio.NoteFreq(p)*at)
	}
	return x
}

// writeNotes writes note's samples at each pitch, every step semitones from lo
// to hi, as NSynth names and writes a recorded note: 16-bit, at the set's rate
func writeNotes(dir, name string, lo, hi, step int, note func(pitch int) []float64) error {
	for p := lo; p <= hi; p += step {
		x := note(p)
		pcm := make([]byte, 44+2*len(x))
		copy(pcm, "RIFF\x00\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00")
		le := binary.LittleEndian
		le.PutUint32(pcm[24:], nsynthRate)
		le.PutUint32(pcm[28:], 2*nsynthRate)
		le.PutUint16(pcm[32:], 2)
		le.PutUint16(pcm[34:], 16)
		copy(pcm[36:], "data")
		le.PutUint32(pcm[40:], uint32(2*len(x)))
		for i, v := range x {
			le.PutUint16(pcm[44+2*i:], uint16(int16(min(max(v, -1), 1)*32767)))
		}
		if err := os.WriteFile(filepath.Join(dir, fmt.Sprintf("%s-%03d-100.wav", name, p)), pcm, 0o644); err != nil {
			return err
		}
	}
	return nil
}

// corpusLabels is a corpus's labels read back, what the export said, and the
// recorded set it played on
type corpusLabels struct {
	loops []corpusLoop
	said  string
	set   *sampleSet
}

// theLabels is what the tests of an arranged corpus read: `corpus <dir> 2000 4`
// under every word, on four recorded instruments of partial ranges, labeled and
// not rendered, its loops of two sections as drawn and unheard, which a raced
// run could not hear (theSections hears its own), made once and its folders gone
var theLabels = sync.OnceValues(func() (corpusLabels, error) {
	dir, err := os.MkdirTemp("", "stapes-labels")
	if err != nil {
		return corpusLabels{}, err
	}
	defer os.RemoveAll(dir)
	set, corpus := filepath.Join(dir, "set"), filepath.Join(dir, "corpus")
	if err := os.MkdirAll(set, 0o755); err != nil {
		return corpusLabels{}, err
	}
	for _, in := range []struct {
		name          string
		lo, hi, every int
	}{{"bass_synthetic_000", 28, 55, 3}, {"keyboard_acoustic_001", 21, 108, 4}, {"guitar_acoustic_002", 40, 84, 2}, {"string_acoustic_003", 36, 96, 3}} {
		if err := writeNSynth(set, in.name, 0.5, in.lo, in.hi, in.every); err != nil {
			return corpusLabels{}, err
		}
	}
	var out bytes.Buffer
	s, err := NewSession(Options{Backend: "null", Out: &out})
	if err != nil {
		return corpusLabels{}, err
	}
	defer func() {
		s.Close()
		for deadline := time.Now().Add(time.Minute); !s.eng.Stopped() && time.Now().Before(deadline); {
			time.Sleep(5 * time.Millisecond)
		}
		audio.ResetRegistries()
	}()
	o := tuneOptions{loops: 2000, bars: 4, seed: 1, tempos: corpusTempos, meters: true, overlaps: overlapShare, aug: true, glide: true, labels: true, unheard: true}
	if o.samples, err = loadSampleSet(set); err != nil {
		return corpusLabels{}, err
	}
	if err := s.exportCorpus(corpus, o); err != nil {
		return corpusLabels{}, err
	}
	c := corpusLabels{loops: make([]corpusLoop, 2000), said: out.String()}
	for i := range c.loops {
		data, err := os.ReadFile(filepath.Join(corpus, fmt.Sprintf("loop_%03d.json", i)))
		if err != nil {
			return corpusLabels{}, err
		}
		if err := json.Unmarshal(data, &c.loops[i]); err != nil {
			return corpusLabels{}, err
		}
	}
	c.set, err = loadSampleSet(set)
	return c, err
})

func labelCorpus(t *testing.T) corpusLabels {
	t.Helper()
	c, err := theLabels()
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// beatOf is where frame f falls in a loop's beats, the share of a beat past the
// beat it is in, between its listed beats and past them at the nearest's spacing
func beatOf(l corpusLoop, f int) float64 {
	k := min(max(sort.SearchInts(l.Beats, f+1)-1, 0), len(l.Beats)-2)
	return float64(k) + float64(f-l.Beats[k])/float64(l.Beats[k+1]-l.Beats[k])
}

// byPart is a loop's events by the part they play in, in onset order
func byPart(l corpusLoop) map[string][]corpusEvent {
	out := map[string][]corpusEvent{}
	for _, e := range l.Events {
		out[e.Part] = append(out[e.Part], e)
	}
	for _, evs := range out {
		slices.SortStableFunc(evs, func(x, y corpusEvent) int { return x.Frame - y.Frame })
	}
	return out
}

// chordAt is the chord a loop sounds at frame f
func chordAt(l corpusLoop, f int) []int {
	k := sort.Search(len(l.Chords), func(k int) bool { return l.Chords[k].Frame > f }) - 1
	return l.Chords[max(k, 0)].Tones
}

// onLine is whether frame f is within two of one of a loop's bar lines
func onLine(l corpusLoop, f int) bool {
	return slices.ContainsFunc(l.Downbeats, func(d int) bool { return abs(d-f) <= 2 })
}

// TestAFewNotesInAHundredLieAtC6OrOver: over 2,000 loops four notes in a
// hundred at most start at C6 or over, and at C♯6 to C8 fewer still; every key
// A0 to C8 starts a note and no other pitch one, bass lines reach the lowest
// octave, C4 to C6 holds the most, and each instrument plays inside its keys, a
// recorded one only within a shift of a note it has
func TestAFewNotesInAHundredLieAtC6OrOver(t *testing.T) {
	c := labelCorpus(t)
	recorded := map[string][]int{}
	for _, in := range append(slices.Clip(c.set.bass), c.set.other...) {
		recorded[in.name] = in.pitches
	}
	var keys [128]int
	low, c6, total := 0, 0, 0
	for _, l := range c.loops {
		for _, e := range l.Events {
			if e.Drum >= 0 || e.Piece != nil {
				continue
			}
			if e.MIDI < 21 || e.MIDI > 108 {
				t.Fatalf("a %s note at midi %d", e.Part, e.MIDI)
			}
			keys[e.MIDI]++
			total++
			low += b2i(e.Part == "bass" && e.MIDI < 33)
			c6 += b2i(e.MIDI >= 84)
			if ps, ok := recorded[e.Instr]; ok {
				if !slices.ContainsFunc(ps, func(p int) bool { return abs(p-e.MIDI) <= sampledReach }) {
					t.Errorf("%s played midi %d, past a shift of the notes it has", e.Instr, e.MIDI)
				}
			} else if r := familyKeys(e.Instr); e.MIDI < r[0] || e.MIDI > r[1] {
				t.Errorf("%s played midi %d, outside its keys %d to %d", e.Instr, e.MIDI, r[0], r[1])
			}
		}
	}
	share := func(lo, hi int) float64 {
		n := 0
		for _, k := range keys[lo : hi+1] {
			n += k
		}
		return float64(n) / float64(total)
	}
	fewest := slices.Min(keys[21:109])
	t.Logf("%d notes, %.3f at C6 or over, the fewest on a key %d at midi %d; A0-G#1 %.3f, A1-B3 %.3f, C4-C6 %.3f, C#6-C8 %.3f", total, float64(c6)/float64(total), fewest, 21+slices.Index(keys[21:109], fewest), share(21, 32), share(33, 59), share(60, 84), share(85, 108))
	if float64(c6) > 0.04*float64(total) || share(85, 108) > 0.03 || fewest == 0 || low < 500 {
		t.Errorf("%d notes of %d at C6 or over, %.3f at C#6 to C8, the fewest on a key %d, bass notes under A1 %d", c6, total, share(85, 108), fewest, low)
	}
	if mid := share(60, 84); mid < share(21, 59) || mid < share(85, 108) {
		t.Errorf("C4 to C6 holds %.3f of the notes, under the keys below or above it", mid)
	}
}

// TestAGuitarPlaysInsideAGuitarsRange: over 2,000 loops no note of the guitar's
// family leaves its range; a recorded guitar's keys stay inside it, one with no
// pitch in reach of it has none, and it plays no note past it; a guitar's voice
// standing in for a recording gives way to the piano where its keys do not hold
// the part's notes, and stays where they do
func TestAGuitarPlaysInsideAGuitarsRange(t *testing.T) {
	c := labelCorpus(t)
	g, r, n := familyIndex("guitar"), familyRanges["guitar"], 0
	for i, l := range c.loops {
		for _, e := range l.Events {
			if e.Drum < 0 && e.MIDI > 0 && e.Family == g {
				if n++; !inGuitar(e.MIDI) {
					t.Errorf("loop %d: a %s note of the guitar's family on %s at midi %d", i, e.Part, e.Instr, e.MIDI)
				}
			}
		}
	}
	if n == 0 {
		t.Fatal("no note of the guitar's family")
	}
	for _, k := range []struct {
		family  string
		pitches []int
		lo, hi  int
	}{{"guitar", []int{9, 60, 120}, r[0], r[1]}, {"piano", []int{9, 60, 120}, 21, 108}, {"guitar", []int{40, 84}, 37, 87}, {"guitar", []int{100, 108}, 97, 93}} {
		if lo, hi := sampledKeys(&sampleInstr{family: familyIndex(k.family), pitches: k.pitches}); lo != k.lo || hi != k.hi {
			t.Errorf("a recorded %s of pitches %v plays keys %d to %d, want %d to %d", k.family, k.pitches, lo, hi, k.lo, k.hi)
		}
	}
	set := &sampleSet{read: map[string]heard{}}
	if ok, err := set.fits(&sampleInstr{family: g, pitches: []int{90, 96}}, []audio.RipEvent{{MIDI: r[1] + 1}}); ok || err != nil {
		t.Errorf("a recorded guitar plays midi %d: %v, %v", r[1]+1, ok, err)
	}
	in := &sampleInstr{family: familyIndex("piano"), pitches: []int{21, 108}}
	a := &arranger{parts: []*part{{instr: audio.InstrPluck, sample: in, notes: []note{{midi: 60}, {midi: r[1] + 1}}},
		{instr: audio.InstrPluck, sample: in, notes: []note{{midi: 60}}}}}
	a.guitarsInRange()
	for k, want := range []audio.InstrumentType{audio.InstrPiano, audio.InstrPluck} {
		if a.parts[k].instr != want {
			t.Errorf("part %d stands in on %s, want %s", k, audio.InstrumentName(a.parts[k].instr), audio.InstrumentName(want))
		}
	}
	t.Logf("%d notes of the guitar's family, every one from midi %d to %d", n, r[0], r[1])
}

// TestAnArrangedLoopsHarmonyMovesUnderItsParts: every arranged loop's chords
// change in its bars, each of its key; its chordal parts sound the chord that
// sounds, its bass the chord's root on each bar line, and its melody or sung
// line one of the chord's tones on more bar lines than notes of the scale alone
// would
func TestAnArrangedLoopsHarmonyMovesUnderItsParts(t *testing.T) {
	c := labelCorpus(t)
	chordal := []string{"chords", "left", "strum", "comp", "pad", "arpeggio"}
	var in, out, roots, lines, melodyIn, melodyLines int
	for i, l := range c.loops {
		if l.Kind != "arranged" {
			continue
		}
		k := slices.IndexFunc(corpusKeys, func(k struct {
			scale, chords audio.ScaleID
			weight        float64
			progs         [][]int
		}) bool {
			return k.scale == audio.ScaleID(l.Scale)
		})
		if k < 0 || len(l.Chords) < 2 {
			t.Fatalf("loop %d: scale %d, %d chord(s)", i, l.Scale, len(l.Chords))
		}
		var scale []int
		for _, iv := range audio.ScaleIntervals(corpusKeys[k].chords) {
			scale = append(scale, (l.Root+iv)%12)
		}
		for _, ch := range l.Chords {
			for _, pc := range ch.Tones {
				if !slices.Contains(scale, pc) {
					t.Errorf("loop %d: chord %v off its key", i, ch.Tones)
				}
			}
		}
		for _, e := range l.Events {
			if e.Drum >= 0 || e.Cents != nil {
				continue
			}
			heard := slices.Contains(chordAt(l, e.Frame), e.MIDI%12) || slices.Contains(chordAt(l, e.Frame+2), e.MIDI%12)
			switch {
			case slices.Contains(chordal, e.Part):
				if heard {
					in++
				} else {
					out++
				}
			case e.Part == "bass" && onLine(l, e.Frame):
				lines++
				if e.MIDI%12 == chordAt(l, e.Frame+2)[0] {
					roots++
				}
			case (e.Part == "melody" || e.Part == "sung") && onLine(l, e.Frame):
				melodyLines++
				if heard {
					melodyIn++
				}
			}
		}
	}
	t.Logf("chordal notes in the chord %d of %d, bass roots on the lines %d of %d, melody notes in the chord on them %d of %d", in, in+out, roots, lines, melodyIn, melodyLines)
	if float64(out) > 0.005*float64(in+out) || float64(roots) < 0.97*float64(lines) || float64(melodyIn) < 0.6*float64(melodyLines) {
		t.Error("a part does not follow the chords")
	}
}

// strikes groups notes, in onset order, struck within d frames of the first
func strikes(evs []corpusEvent, d int) [][]corpusEvent {
	var out [][]corpusEvent
	for _, e := range evs {
		if n := len(out); n > 0 && e.Frame-out[n-1][0].Frame <= d {
			out[n-1] = append(out[n-1], e)
			continue
		}
		out = append(out, []corpusEvent{e})
	}
	return out
}

// TestChordsSoundAsHandsAndStringsPlayThem: a chord is struck three to five
// notes at once, inverted in a share, short or held a bar; a strum's strings
// sound one after another, down the chord or up it; and a keyboard's left hand
// plays under its right on the same instrument
func TestChordsSoundAsHandsAndStringsPlayThem(t *testing.T) {
	c := labelCorpus(t)
	sizes := map[int]int{}
	var struck, inverted, chorded, short, held, strokes, apart, down, up int
	for i, l := range c.loops {
		parts := byPart(l)
		if l.Kind != "arranged" || len(l.Downbeats) < 2 {
			continue
		}
		bar := l.Downbeats[1] - l.Downbeats[0]
		beat := float64(l.Beats[len(l.Beats)-1]-l.Beats[0]) / float64(len(l.Beats)-1)
		for _, g := range strikes(parts["chords"], 3) {
			sizes[len(g)]++
			if len(g) >= 3 {
				struck++
				lowest := slices.MinFunc(g, func(x, y corpusEvent) int { return x.MIDI - y.MIDI })
				if lowest.MIDI%12 != chordAt(l, g[0].Frame+2)[0] {
					inverted++
				}
			}
		}
		if chords := parts["chords"]; len(chords) > 0 {
			var s, h int
			for _, e := range chords {
				d := float64(e.End - e.Frame)
				s, h = s+b2i(d <= 0.6*beat), h+b2i(d >= 0.9*float64(bar))
			}
			chorded, short, held = chorded+1, short+b2i(2*s >= len(chords)), held+b2i(2*h >= len(chords))
		}
		for _, g := range strikes(parts["strum"], 6) {
			if len(g) < 3 {
				continue
			}
			strokes++
			lo := slices.MinFunc(g, func(x, y corpusEvent) int { return x.MIDI - y.MIDI })
			hi := slices.MaxFunc(g, func(x, y corpusEvent) int { return x.MIDI - y.MIDI })
			switch {
			case lo.Frame < hi.Frame:
				apart, down = apart+1, down+1
			case lo.Frame > hi.Frame:
				apart, up = apart+1, up+1
			}
		}
		if left := parts["left"]; len(left) > 0 {
			right := parts["chords"]
			pitch := func(evs []corpusEvent) float64 {
				var m float64
				for _, e := range evs {
					m += float64(e.MIDI) / float64(len(evs))
				}
				return m
			}
			if len(right) == 0 || left[0].Instr != right[0].Instr || pitch(left) >= pitch(right) {
				t.Errorf("loop %d: a left hand on %s about midi %.0f under chords on %v", i, left[0].Instr, pitch(left), right)
			}
		}
	}
	t.Logf("strikes by size %v; %d of %d of three or more inverted; of %d loops of chords %d mostly short and %d mostly held a bar; %d strokes, %d apart, %d down and %d up", sizes, inverted, struck, chorded, short, held, strokes, apart, down, up)
	if sizes[3] == 0 || sizes[4] == 0 || sizes[5] == 0 || sizes[6] > 0 || inverted < struck/5 || inverted > struck*4/5 {
		t.Error("chords are not struck three to five notes at once in their inversions")
	}
	if short < chorded/10 || held < chorded/10 || apart < strokes*7/10 || down < strokes/10 || up < strokes/10 {
		t.Error("chords are not short and held, or strokes not spread down and up")
	}
}

// TestAMelodyGrowsFromItsMotif: the first bar of a melody from a bar line is a
// motif more of its other bars play the rhythm of again than not: as it was,
// moved with the chord or varied; the rest answer it. A bar of 2/4 is half a
// motif, and is not read
func TestAMelodyGrowsFromItsMotif(t *testing.T) {
	c := labelCorpus(t)
	var again, repeated, moved, varied, answered int
	for _, l := range c.loops {
		if l.Kind != "arranged" || l.Meter == "2/4" || len(l.Downbeats) < 3 || l.Downbeats[0] > 0 {
			continue
		}
		n := len(audio.ScaleIntervals(audio.ScaleID(l.Scale)))
		bars := make([][][2]float64, len(l.Downbeats)) // a bar's notes: beats past its line, step of the scale
		for _, e := range byPart(l)["melody"] {
			k := sort.SearchInts(l.Downbeats, e.Frame+3) - 1
			if k < 0 {
				continue
			}
			deg, oct, _ := audio.PitchStep(l.Root, audio.ScaleID(l.Scale), e.MIDI)
			step := float64(oct*n + deg)
			if e.Cents != nil {
				step = math.NaN() // a bent or scooped note's pitch is no step
			}
			bars[k] = append(bars[k], [2]float64{beatOf(l, e.Frame) - beatOf(l, l.Downbeats[k]), step})
		}
		last := len(bars)
		motif := bars[0]
		if len(motif) < 2 {
			continue
		}
		for _, b := range bars[1:last] {
			if len(b) == 0 {
				continue
			}
			same := len(b) == len(motif)
			for j := 0; same && j < len(b); j++ {
				same = math.Abs(b[j][0]-motif[j][0]) <= 0.2
			}
			if !same {
				answered++
				continue
			}
			again++
			d, steady := math.NaN(), true
			for j := range b {
				if x := b[j][1] - motif[j][1]; math.IsNaN(d) {
					d = x
				} else if !math.IsNaN(x) {
					steady = steady && x == d
				}
			}
			switch {
			case math.IsNaN(d):
				again--
			case steady && d == 0:
				repeated++
			case steady:
				moved++
			default:
				varied++
			}
		}
	}
	t.Logf("bars playing the motif's rhythm again %d (%d as it was, %d moved, %d varied), answering it %d", again, repeated, moved, varied, answered)
	if again < answered || repeated == 0 || moved == 0 || varied == 0 || answered == 0 {
		t.Error("melodies do not grow from their motifs")
	}
}

// TestPartsDoubleEnterAndDropOut: a double plays the melody's notes, or a
// band's chords', at the unison or an octave over some or all of a loop; a part
// comes in part-way or drops out in a share of the loops of more than one; and
// a loop is a line alone to six parts, each size in a share
func TestPartsDoubleEnterAndDropOut(t *testing.T) {
	c := labelCorpus(t)
	sizes := map[int]int{}
	var arranged, doubled, unison, octave, partly, several, enters, drops int
	for i, l := range c.loops {
		if l.Kind != "arranged" || len(l.Downbeats) < 2 {
			continue
		}
		arranged++
		parts := byPart(l)
		sizes[len(parts)]++
		if dbl := parts["double"]; len(dbl) > 0 {
			doubled++
			mel := parts["melody"]
			if comp := parts["comp"]; len(comp) > 0 {
				mel = comp
			}
			for _, e := range dbl {
				near := func(m corpusEvent) bool { return abs(m.Frame-e.Frame) <= 6 }
				j := slices.IndexFunc(mel, func(m corpusEvent) bool { return near(m) && (m.MIDI-e.MIDI)%12 == 0 })
				switch {
				case j >= 0 && mel[j].MIDI == e.MIDI:
					unison++
				case j >= 0:
					octave++
				case e.Cents == nil && e.Frame < l.Frames-8 && !slices.ContainsFunc(mel, func(m corpusEvent) bool { return near(m) && m.Cents != nil }):
					t.Errorf("loop %d: the double's midi %d at frame %d, no note of its line there", i, e.MIDI, e.Frame)
				}
			}
			if dbl[len(dbl)-1].Frame-dbl[0].Frame < (mel[len(mel)-1].Frame-mel[0].Frame)*3/4 {
				partly++
			}
		}
		if len(parts) < 2 {
			continue
		}
		several++
		bar := l.Downbeats[1] - l.Downbeats[0]
		first, last := l.Frames, 0
		for _, e := range l.Events {
			first, last = min(first, e.Frame), max(last, e.End)
		}
		in, out := false, false
		for name, evs := range parts {
			if name == "double" {
				continue
			}
			end := 0
			for _, e := range evs {
				end = max(end, e.End)
			}
			in = in || evs[0].Frame >= first+bar-3
			out = out || end <= last-bar+3
		}
		enters += b2i(in)
		drops += b2i(out)
	}
	t.Logf("%d arranged loops by their parts %v; %d doubled, %d notes at the unison and %d an octave apart, %d over part of their line; of %d of more than one part a part enters in %d and drops out in %d", arranged, sizes, doubled, unison, octave, partly, several, enters, drops)
	if unison == 0 || octave == 0 || partly == 0 || partly == doubled || enters < several/8 || drops < several/8 {
		t.Error("doubles, entries or drops are missing")
	}
	for n := 1; n <= 6; n++ {
		if sizes[n] < arranged/25 {
			t.Errorf("%d loop(s) of %d part(s)", sizes[n], n)
		}
	}
	if sizes[7] > 0 {
		t.Errorf("%d loop(s) of seven parts", sizes[7])
	}
}

// TestBandsPlayInTheirShares: an arranged loop plays as each band of the table
// in its share, within four of its binomial deviations, a kit, a bass and the
// band's chords in every one, and each line on a family the set holds sounds
// as its band's: the chords on a guitar or the keys, the bass on a bass, a
// second guitar on a guitar
func TestBandsPlayInTheirShares(t *testing.T) {
	c := labelCorpus(t)
	held := map[int]bool{}
	for _, in := range append(slices.Clip(c.set.bass), c.set.other...) {
		held[in.family] = true
	}
	got := make([]int, len(bands))
	var arranged, lines int
	for i, l := range c.loops {
		if l.Kind != "arranged" {
			continue
		}
		arranged++
		parts := byPart(l)
		if len(parts["comp"]) == 0 {
			continue
		}
		comp := "unlabeled"
		if f := parts["comp"][0].Family; f >= 0 {
			comp = audio.RipFamilies[f]
		}
		second := len(parts["melody"])+len(parts["arpeggio"])+len(parts["double"]) > 0
		k := slices.IndexFunc(bands, func(b band) bool { return b.comp == comp && b.second == second && b.sung == (len(parts["sung"]) > 0) })
		if k < 0 || len(parts["drums"]) == 0 || len(parts["bass"]) == 0 {
			t.Errorf("loop %d: a band of %v, its chords on %s", i, slices.Sorted(maps.Keys(parts)), comp)
			continue
		}
		got[k]++
		for name, evs := range parts {
			if name == "drums" {
				continue
			}
			kind := partKinds[slices.IndexFunc(partKinds, func(p partKind) bool { return p.name == name })]
			if want := familyIndex(cmp.Or(kind.band, bands[k].comp)); held[want] {
				lines++
				if j := slices.IndexFunc(evs, func(e corpusEvent) bool { return e.Family != want }); j >= 0 {
					t.Errorf("loop %d: a band's %s note sounds as family %d on %s", i, name, evs[j].Family, evs[j].Instr)
				}
			}
		}
	}
	t.Logf("%d arranged loops, as each band %v; %d lines of theirs on a family the set holds", arranged, got, lines)
	for k, b := range bands {
		n := float64(arranged)
		if want, sd := b.share*n, math.Sqrt(n*b.share*(1-b.share)); math.Abs(float64(got[k])-want) > 4*sd {
			t.Errorf("%d loops play as band %d (%+v), want %.0f within %.0f", got[k], k, b, want, 4*sd)
		}
	}
}

// TestABandStacksItsLinesAsTheyArePlayed: in about half the bands the bass
// strikes with the band's chords, at each of their strikes and elsewhere on a
// bar line alone, where both play; a second guitar doubles the chords an octave
// apart in a third of the bands with one, and leads in the rest, an arpeggio
// under a sung line and a melody where there is none
func TestABandStacksItsLinesAsTheyArePlayed(t *testing.T) {
	c := labelCorpus(t)
	var played, locked, seconds, doubles, notes, octaves int
	for i, l := range c.loops {
		parts := byPart(l)
		comp, bass := parts["comp"], parts["bass"]
		if l.Kind != "arranged" || len(comp) == 0 || len(bass) == 0 {
			continue
		}
		played++
		step := 15 / (float64(l.BPM) * audio.RipFrameSec) // a sixteenth's frames
		from, to := max(comp[0].Frame, bass[0].Frame)-3, min(comp[len(comp)-1].Frame, bass[len(bass)-1].Frame)+3
		var struck, on []int // the chords' strikes, each onset over three quarters of a step after the one before, and the bass's onsets
		for k, e := range comp {
			if (k == 0 || float64(e.Frame-comp[k-1].Frame) > 0.75*step) && e.Frame >= from && e.Frame <= to {
				struck = append(struck, e.Frame)
			}
		}
		for _, e := range bass {
			if e.Frame >= from && e.Frame <= to {
				on = append(on, e.Frame)
			}
		}
		near := func(at []int) func(int) bool {
			return func(f int) bool { return slices.ContainsFunc(at, func(g int) bool { return abs(g-f) <= 3 }) }
		}
		with, where := 0, 0
		for _, f := range struck {
			with += b2i(near(on)(f))
		}
		for _, f := range on {
			where += b2i(near(struck)(f) || near(l.Downbeats)(f))
		}
		if len(struck) > 1 && float64(with) >= 0.95*float64(len(struck)) && float64(where) >= 0.95*float64(len(on)) {
			locked++
		}
		lead, sung := len(parts["melody"])+len(parts["arpeggio"]) > 0, len(parts["sung"]) > 0
		switch dbl := parts["double"]; {
		case len(dbl) > 0:
			seconds++
			doubles++
			for _, e := range dbl {
				notes++
				octaves += b2i(slices.ContainsFunc(comp, func(m corpusEvent) bool { return abs(m.Frame-e.Frame) <= 6 && abs(m.MIDI-e.MIDI) == 12 }))
			}
		case lead:
			seconds++
			if len(parts["arpeggio"]) > 0 != sung {
				t.Errorf("loop %d: a second guitar's %v beside a sung line: %v", i, slices.Sorted(maps.Keys(parts)), sung)
			}
		}
	}
	t.Logf("%d bands, their bass struck with their chords in %d; %d with a second guitar, doubling the chords in %d, %d of the double's %d notes an octave from theirs", played, locked, seconds, doubles, octaves, notes)
	if share := float64(locked) / float64(played); share < 0.4 || share > 0.65 {
		t.Errorf("the bass struck with the chords in %.2f of the bands", share)
	}
	if n := float64(seconds); math.Abs(float64(doubles)-n/3) > 4*math.Sqrt(n*2/9) || float64(octaves) < 0.95*float64(notes) {
		t.Error("a second guitar doubles the chords otherwise than in a third of its bands, an octave apart")
	}
}

// TestASungLineIsHeldUntilItsSingerSpeaks: over 300 loops on a singer whose
// notes swell for 0.8 s and a synthesizer's vocal, a band's sung line is sung by
// the singer, never by the synthesizer or the engine's voice standing in, each
// note held past the time its recording takes to speak, heard here apart
func TestASungLineIsHeldUntilItsSingerSpeaks(t *testing.T) {
	dir := t.TempDir()
	if err := writeNotes(dir, "vocal_acoustic_000", 48, 72, 2, swelling); err != nil {
		t.Fatal(err)
	}
	if err := writeNSynth(dir, "vocal_synthetic_001", 0.5, 36, 96, 2); err != nil {
		t.Fatal(err)
	}
	set, err := loadSampleSet(dir)
	if err != nil {
		t.Fatal(err)
	}
	singer := set.other[slices.IndexFunc(set.other, func(in *sampleInstr) bool { return !in.synthetic })]
	speaks := func(midi int) float64 { // the seconds the singer's note takes to speak, shifted to midi
		pitch := singer.nearest(midi)
		h := listen(swelling(pitch)[:int(nsynthHold*nsynthRate)], nsynthRate)
		return float64(shiftedLen(h.speak, math.Exp2(float64(midi-pitch)/12))) / audio.AudioSampleRate
	}
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	loops, err := s.corpus(tuneOptions{loops: 300, bars: 4, seed: 5, labels: true, samples: set, unheard: true})
	if err != nil {
		t.Fatal(err)
	}
	var lines, notes, held int
	for i, l := range loops {
		evs := byPart(l.label)["sung"]
		if len(evs) == 0 {
			continue
		}
		lines++
		for _, e := range evs {
			if e.Instr != singer.name {
				t.Errorf("loop %d: a sung note on %s", i, e.Instr)
				continue
			}
			notes++
			held += b2i(float64(e.End-e.Frame+1)*audio.RipFrameSec >= speaks(e.MIDI))
		}
	}
	t.Logf("%d sung lines, %d notes on the singer, %d of them held past its speaking", lines, notes, held)
	if lines == 0 || held < notes {
		t.Error("a sung note is let go before its singer speaks")
	}
}

func mean(xs []float64) float64 {
	var m float64
	for _, x := range xs {
		m += x / float64(len(xs))
	}
	return m
}

func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}

// quarters is whether a loop's beat is a quarter
func quarters(l corpusLoop) bool { return l.Meter == "" || strings.HasSuffix(l.Meter, "/4") }

// offsets are a part's onsets as shares of a beat past the beat, its feel taken
// out: the median share its notes on a beat sit at
func offsets(l corpusLoop, evs []corpusEvent) []float64 {
	var on, out []float64
	for _, e := range evs {
		x := beatOf(l, e.Frame)
		f := x - math.Floor(x+0.15)
		out = append(out, f)
		if math.Abs(f) < 0.15 {
			on = append(on, f)
		}
	}
	if len(on) == 0 {
		return nil
	}
	slices.Sort(on)
	feel := on[len(on)/2]
	for i := range out {
		out[i] -= feel
		out[i] -= math.Floor(out[i])
	}
	return out
}

// TestRhythmsSwingSyncopateRestAndBreak: in a share of the loops in quarters the
// eighths swing; triplets sound in a share; notes struck off the beat hold over
// the next; melodies rest a beat or more; and a share of the loops with drums
// stop them for a beat or two before a bar line: a break
func TestRhythmsSwingSyncopateRestAndBreak(t *testing.T) {
	c := labelCorpus(t)
	var inQuarters, swung, straight, triplets, syncopated, melodies, rests, drummed, breaks, arranged int
	for _, l := range c.loops {
		if l.Kind != "arranged" || len(l.Downbeats) < 2 {
			continue
		}
		arranged++
		parts := byPart(l)
		beatLen := float64(l.Beats[len(l.Beats)-1]-l.Beats[0]) / float64(len(l.Beats)-1)
		swings, threes := false, false
		var straights, all int
		for name, evs := range parts {
			fs := offsets(l, evs)
			var eighths []float64
			for _, f := range fs {
				if f > 0.4 && f < 0.75 {
					eighths = append(eighths, f)
				}
			}
			thirds := slices.ContainsFunc(fs, func(f float64) bool { return f > 0.28 && f < 0.38 })
			if quarters(l) && len(eighths) >= 6 && !thirds {
				slices.Sort(eighths)
				m := eighths[len(eighths)/2]
				swings = swings || m >= 0.54 && m <= 0.72
				straights += b2i(math.Abs(m-0.5) <= 0.03)
				all++
			}
			for b := range len(l.Beats) {
				third := func(at float64) bool {
					return slices.ContainsFunc(evs, func(e corpusEvent) bool { return math.Abs(beatOf(l, e.Frame)-float64(b)-at) <= 0.05 })
				}
				threes = threes || quarters(l) && name != "drums" && third(1.0/3) && third(2.0/3)
			}
		}
		if quarters(l) && all > 0 {
			inQuarters++
			swung += b2i(swings)
			straight += b2i(straights == all)
		}
		triplets += b2i(threes)
		synced := false
		for _, name := range []string{"melody", "bass", "chords", "strum"} {
			for _, e := range parts[name] {
				x := beatOf(l, e.Frame)
				if f := x - math.Floor(x); f > 0.2 && f < 0.8 && beatOf(l, e.End) >= math.Ceil(x)+0.25 {
					synced = true
				}
			}
		}
		syncopated += b2i(synced)
		if mel := parts["melody"]; len(mel) > 1 {
			melodies++
			rested := false
			for j := 1; j < len(mel); j++ {
				rested = rested || float64(mel[j].Frame-mel[j-1].End) >= beatLen
			}
			rests += b2i(rested)
		}
		if drums := parts["drums"]; len(drums) > 0 {
			drummed++
			pulse := beatLen // a pulse of the quarters, or three eighths
			if !quarters(l) {
				pulse *= 3
			}
			broke := false
			for _, d := range l.Downbeats[1:] {
				from := d - int(pulse) - 2
				before := slices.ContainsFunc(drums, func(e corpusEvent) bool { return e.Frame < from-int(pulse) })
				gap := !slices.ContainsFunc(drums, func(e corpusEvent) bool { return e.Frame >= from && e.Frame < d-2 })
				on := slices.ContainsFunc(drums, func(e corpusEvent) bool { return abs(e.Frame-d) <= 2 })
				broke = broke || before && gap && on
			}
			breaks += b2i(broke)
		}
	}
	t.Logf("of %d in quarters %d swing and %d are straight; of %d arranged %d play triplets and %d syncopate; %d of %d melodies rest; %d of %d with drums break", inQuarters, swung, straight, arranged, triplets, syncopated, rests, melodies, breaks, drummed)
	if swung < inQuarters/12 || straight < inQuarters/2 || triplets < arranged/20 || syncopated < arranged/5 || rests < melodies/4 || breaks < drummed/30 || breaks > drummed/3 {
		t.Error("a rhythm is missing")
	}
}

// TestAPerformanceShapesItsLoudnessAndTime: a part's notes on a bar line sound
// louder than its notes off the beat, parts swell and fade over a loop, onsets
// fall off the grid but the kick's, the tempo drifts in a share of the loops,
// and each labeled bar line the drums play over has the kick on it
func TestAPerformanceShapesItsLoudnessAndTime(t *testing.T) {
	c := labelCorpus(t)
	db := func(v float64) float64 { return 20 * math.Log10(v) }
	var accent float64
	var accented, shaped, swells, fades, onsets, off, kicks, kicksOff, arranged, drifting, steady, lines, kicked int
	for _, l := range c.loops {
		if l.Kind != "arranged" || len(l.Downbeats) < 2 {
			continue
		}
		arranged++
		for name, evs := range byPart(l) {
			if name == "drums" {
				continue
			}
			var onLines, offBeat []float64
			for _, e := range evs {
				x := beatOf(l, e.Frame)
				switch f := x - math.Floor(x); {
				case onLine(l, e.Frame):
					onLines = append(onLines, db(e.Vel))
				case f > 0.15 && f < 0.85:
					offBeat = append(offBeat, db(e.Vel))
				}
			}
			if len(onLines) >= 2 && len(offBeat) >= 2 {
				accent += mean(onLines) - mean(offBeat)
				accented++
			}
			if n := len(evs); n >= 12 {
				var head, tail []float64
				for _, e := range evs[:n/3] {
					head = append(head, db(e.Vel))
				}
				for _, e := range evs[n-n/3:] {
					tail = append(tail, db(e.Vel))
				}
				shaped++
				swells += b2i(mean(tail)-mean(head) >= 3)
				fades += b2i(mean(head)-mean(tail) >= 3)
			}
		}
		sixteenth := 4.0
		if !quarters(l) {
			sixteenth = 2
		}
		for _, e := range l.Events {
			x := beatOf(l, e.Frame) * sixteenth
			beatSec := float64(l.Beats[len(l.Beats)-1]-l.Beats[0]) / float64(len(l.Beats)-1) * audio.RipFrameSec
			ms := math.Abs(x-math.Round(x)) / sixteenth * beatSec * 1000
			switch b := beatOf(l, e.Frame); {
			case e.Instr == "kick" && math.Abs(b-math.Round(b)) < 0.15:
				kicks++
				kicksOff += b2i(ms > 1.5*audio.RipFrameSec*1000)
			case e.Drum < 0:
				onsets++
				off += b2i(ms > 15)
			}
		}
		m, _ := audio.ParseMeter(cmp.Or(l.Meter, "4/4"))
		held := float64(m.Beat()*audio.SamplesPerStep(l.BPM)) / audio.AudioSampleRate / audio.RipFrameSec // a beat at the label's tempo
		var off float64
		for k, b := range l.Beats {
			off = max(off, math.Abs(float64(b-l.Beats[0])-float64(k)*held))
		}
		drifting += b2i(off >= 3)
		steady += b2i(off <= 1)
		var kick []int
		for _, e := range l.Events {
			if e.Instr == "kick" {
				kick = append(kick, e.Frame)
			}
		}
		for _, d := range l.Downbeats {
			if len(kick) > 0 && d >= kick[0]-2 && d <= kick[len(kick)-1]+2 {
				lines++
				kicked += b2i(slices.ContainsFunc(kick, func(k int) bool { return abs(k-d) <= 1 }))
			}
		}
	}
	t.Logf("a bar line's notes %.1f dB over the off beat's in %d parts; of %d parts of 12 notes or more %d swell and %d fade; %d of %d onsets past 15 ms off the grid and %d of %d kicks past a frame and a half; of %d loops %d drift and %d hold; %d of %d bar lines under drums have a kick", accent/float64(accented), accented, shaped, swells, fades, off, onsets, kicksOff, kicks, arranged, drifting, steady, kicked, lines)
	if accent/float64(accented) < 2.5 || swells < shaped/12 || fades < shaped/12 || off < onsets/5 || kicksOff > kicks/100 || drifting < arranged*2/5 || steady < arranged/6 || steady > arranged/2 || kicked < lines*98/100 {
		t.Error("the performance is missing an accent, a swell, a fade, its feel, its drift or a bar line's kick")
	}
}

// TestFourFourIsThreeLoopsInFour: three arranged loops in four are in 4/4 and
// the other meters share the rest in the order they had, 3/4, 6/8, 12/8, 2/4,
// 7/8 and 5/4, each loop's within three points of corpusMeters' share; three in
// ten start part-way into a bar; a label names its meter and lists a bar line
// every bar's beats, a part-way start less than a bar's before its first
func TestFourFourIsThreeLoopsInFour(t *testing.T) {
	c := labelCorpus(t)
	counts := map[string]int{}
	arranged, partway := 0, 0
	for i, l := range c.loops {
		if l.Kind != "arranged" {
			continue
		}
		arranged++
		counts[l.Meter]++
		m, err := audio.ParseMeter(cmp.Or(l.Meter, "4/4"))
		if err != nil {
			t.Fatalf("loop %d: meter %q: %v", i, l.Meter, err)
		}
		for k := 1; k < len(l.Downbeats); k++ {
			if n := sort.SearchInts(l.Beats, l.Downbeats[k]) - sort.SearchInts(l.Beats, l.Downbeats[k-1]); n != m.Beats() || !slices.Contains(l.Beats, l.Downbeats[k]) {
				t.Fatalf("loop %d in %s: %d beats from bar line %d to %d", i, l.Meter, n, l.Downbeats[k-1], l.Downbeats[k])
			}
		}
		if l.Downbeats[0] > 0 {
			partway++
			if n := sort.SearchInts(l.Beats, l.Downbeats[0]); n >= m.Beats() {
				t.Errorf("loop %d starts %d beats before its first bar line", i, n)
			}
		}
	}
	order := []string{"", "3/4", "6/8", "12/8", "2/4", "7/8", "5/4"}
	for k, r := range corpusMeters {
		name := ""
		if r.m != (audio.Meter{}) {
			name = fmt.Sprintf("%d/%d", r.m.Num, r.m.Den)
		}
		if name != order[k] || k == 0 && r.share != 0.75 || k > 1 && r.share > corpusMeters[k-1].share {
			t.Errorf("corpusMeters' row %d is %s at %.3f, out of 4/4's three in four or the others' order", k, cmp.Or(name, "4/4"), r.share)
		}
		if got := float64(counts[name]) / float64(arranged); math.Abs(got-r.share) > 0.03 {
			t.Errorf("%s: %.3f of the arranged loops, want %.2f", cmp.Or(name, "4/4"), got, r.share)
		}
	}
	t.Logf("%d arranged loops by meter %v, %d part-way", arranged, counts, partway)
	if got := float64(partway) / float64(arranged); math.Abs(got-0.3) > 0.04 {
		t.Errorf("%.3f of the arranged loops start part-way into a bar, want 0.3", got)
	}
}

// TestLoopsRunAsTwoSectionsAndAt60To200Bpm: a quarter of the arranged loops run
// as two sections of a corpus's bars to twice them each; and the loops cycle
// through twelve tempos from 60 to 200 bpm
func TestLoopsRunAsTwoSectionsAndAt60To200Bpm(t *testing.T) {
	c := labelCorpus(t)
	arranged, two, tempos := 0, 0, map[int]int{}
	for i, l := range c.loops {
		if l.Kind != "arranged" {
			continue
		}
		arranged, tempos[l.BPM] = arranged+1, tempos[l.BPM]+1
		if l.Bars != 4 {
			two++
			if l.Bars < 8 || l.Bars > 16 {
				t.Errorf("loop %d runs %d bars", i, l.Bars)
			}
		}
	}
	t.Logf("%d of %d arranged loops in two sections; by tempo %v", two, arranged, tempos)
	if got := float64(two) / float64(arranged); math.Abs(got-sectionShare) > 0.03 {
		t.Errorf("%.3f of the arranged loops run as two sections, want %.2f", got, sectionShare)
	}
	if got := slices.Sorted(maps.Keys(tempos)); !slices.Equal(got, corpusTempos) || got[0] != 60 || got[len(got)-1] != 200 {
		t.Errorf("the loops run at %v", got)
	}
}

// sectionPair is a loop of two sections as drawn and as heard (drawLoop), the
// dB it was raised by and how far its softer section lies under after it
type sectionPair struct {
	drawn, heard *music
	raised, gap  float64
}

// theSections is what the tests of two sections read: the first dozen loops of
// two sections of a corpus of one bar under aug, glide and meters, each drawn
// as drawn and as heard, then heard again
var theSections = sync.OnceValues(func() ([]sectionPair, error) {
	var out bytes.Buffer
	s, err := NewSession(Options{Backend: "null", Out: &out})
	if err != nil {
		return nil, err
	}
	defer func() {
		s.Close()
		for deadline := time.Now().Add(time.Minute); !s.eng.Stopped() && time.Now().Before(deadline); {
			time.Sleep(5 * time.Millisecond)
		}
		audio.ResetRegistries()
	}()
	o := tuneOptions{bars: 1, seed: 3, tempos: []int{120, 150, 180}, meters: true, aug: true, glide: true}
	drawn := o
	drawn.unheard = true
	var pairs []sectionPair
	for i := 0; len(pairs) < 12; i++ {
		m, _, _, err := s.drawLoop(drawn, i)
		if err != nil {
			return nil, err
		}
		if m.split == 0 {
			continue
		}
		heard, srng, raised, err := s.drawLoop(o, i)
		if err != nil {
			return nil, err
		}
		gap, err := s.heardUnder(o, i, heard, srng)
		if err != nil {
			return nil, err
		}
		pairs = append(pairs, sectionPair{m, heard, raised, gap})
	}
	return pairs, nil
})

func sectionPairs(t *testing.T) []sectionPair {
	t.Helper()
	pairs, err := theSections()
	if err != nil {
		t.Fatal(err)
	}
	return pairs
}

// TestASofterSectionIsHeardWithinItsGapOfTheOther: a loop of two sections whose
// softer section, heard over the parts that play in both, lies past sectionGap
// under the other is raised until it lies within it either side; drawn 6 to 20
// dB apart, most are
func TestASofterSectionIsHeardWithinItsGapOfTheOther(t *testing.T) {
	pairs := sectionPairs(t)
	var raised, gaps []float64
	for i, p := range pairs {
		if gaps = append(gaps, p.gap); p.raised > 0 {
			raised = append(raised, p.raised)
		}
		if p.gap > sectionGap || p.raised > 0 && p.gap < -sectionGap {
			t.Errorf("loop %d of two sections: its softer section %.2f dB under the other, raised %.2f", i, p.gap, p.raised)
		}
	}
	t.Logf("%d of %d loops of two sections raised, by a median %.1f dB; heard after, %.2f to %.2f dB apart", len(raised), len(pairs), median(raised), slices.Min(gaps), slices.Max(gaps))
	if len(raised) < len(pairs)*3/4 {
		t.Errorf("%d of %d loops of two sections raised", len(raised), len(pairs))
	}
}

// TestEveryNoteOfASofterSectionIsRaisedByOneFactor: a loop of two sections is
// heard and drawn again with every note of its softer section played louder by
// the one factor it was raised by, as soft as the softest at the least and as
// loud as the loudest at the most, and every other note as drawn; a part plays
// in one section alone
func TestEveryNoteOfASofterSectionIsRaisedByOneFactor(t *testing.T) {
	for i, p := range sectionPairs(t) {
		f, free, alone := math.Pow(10, p.raised/20), 0, false
		drawn, heard := slices.Concat(p.drawn.parts[:]...), slices.Concat(p.heard.parts[:]...)
		if len(drawn) != len(heard) {
			t.Fatalf("loop %d: %d parts drawn and %d heard", i, len(drawn), len(heard))
		}
		for j, dp := range drawn {
			hp := heard[j]
			alone = alone || len(dp.notes) > 1 && !p.drawn.both(dp)
			if len(dp.notes) != len(hp.notes) {
				t.Fatalf("loop %d: a %s part of %d notes drawn and %d heard", i, dp.kind.name, len(dp.notes), len(hp.notes))
			}
			for k, x := range dp.notes {
				y, want := hp.notes[k], x.vel
				if x.soft {
					want = min(max(x.vel*f, softest), 1)
				}
				if x.soft && x.vel > softest && x.vel < 1 && want < 1 {
					free++
				}
				if x.at != y.at || x.dur != y.dur || x.midi != y.midi || x.soft != y.soft || math.Abs(y.vel-want) > 1e-9*want && !(x.soft && x.vel <= softest) {
					t.Fatalf("loop %d: a %s note at step %.2f, soft %v, drawn at %.4f and heard at %.4f, raised %.2f dB", i, dp.kind.name, x.at, x.soft, x.vel, y.vel, p.raised)
				}
			}
		}
		if free == 0 || !alone {
			t.Errorf("loop %d: %d notes of its softer section off the floor and the ceiling, a part in one section alone: %v", i, free, alone)
		}
	}
}

// TestALoopOfOneSectionSoundsAsDrawn: a loop of one section after a loop of two
// sounds the same, and is labeled the same, whether the loop before is heard
// and raised or kept as drawn
func TestALoopOfOneSectionSoundsAsDrawn(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	o := tuneOptions{loops: 256, bars: 2, seed: 3, tempos: []int{150}, aug: true, glide: true}
	two := func(i int) bool {
		u := o
		u.unheard = true
		m, _, _, err := s.drawLoop(u, i)
		if err != nil {
			t.Fatal(err)
		}
		return m.split > 0
	}
	j := 0
	for !two(j) || two(j+1) {
		j++
	}
	o.skip = func(i int) bool { return i != j && i != j+1 }
	heard, err := s.corpus(o)
	if err != nil {
		t.Fatal(err)
	}
	o.unheard = true
	drawn, err := s.corpus(o)
	if err != nil {
		t.Fatal(err)
	}
	if heard[0].raised == 0 || slices.Equal(heard[0].audio, drawn[0].audio) {
		t.Fatalf("loop %d of two sections: raised %.2f dB, its sound as drawn", j, heard[0].raised)
	}
	a, err := json.Marshal(heard[1].label)
	if err != nil {
		t.Fatal(err)
	}
	b, err := json.Marshal(drawn[1].label)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(heard[1].audio, drawn[1].audio) || !bytes.Equal(a, b) {
		t.Errorf("loop %d of one section after loop %d raised %.2f dB: its sound or its label is not as drawn", j+1, j, heard[0].raised)
	}
}

// TestOverlapsStrikeSingleNotesInNoMeter: a quarter of the loops are single
// notes of one to eight instruments sounding up to eight at once, about the
// middle of each one's keys and a fifth past two deviations (overlapPitch), over
// 30 dB, struck again while they ring, at unisons, octaves, fifths and thirds far
// more than other intervals, and labeled with no beat
func TestOverlapsStrikeSingleNotesInNoMeter(t *testing.T) {
	c := labelCorpus(t)
	byCount, polyphony, related := map[int]int{}, map[int]int{}, map[int]int{}
	recorded, engine, overlaps, restruck, quiet, notes, unisons := 0, 0, 0, 0, 0, 0, 0
	ranges := map[string][]int{}
	for i, l := range c.loops {
		if l.Kind != "overlap" {
			continue
		}
		overlaps++
		if l.BPM != 0 || l.Bars != 0 || l.Meter != "" || len(l.Beats) > 0 || len(l.Downbeats) > 0 || len(l.Chords) > 0 {
			t.Errorf("loop %d: overlapping notes labeled %d bpm, %d bars, meter %q, %d beats", i, l.BPM, l.Bars, l.Meter, len(l.Beats))
		}
		instrs := map[string]bool{}
		most := 0
		for j, e := range l.Events {
			instrs[e.Instr] = true
			ranges[e.Instr] = append(ranges[e.Instr], e.MIDI)
			notes++
			if e.Vel < math.Pow(10, -15.0/20) {
				quiet++
			}
			sounding := 0
			for _, o := range l.Events[:j] {
				if o.Frame <= e.Frame && o.End > e.Frame {
					sounding++
					related[e.MIDI-o.MIDI]++
					if o.Instr == e.Instr && o.MIDI == e.MIDI {
						restruck++
					} else if o.MIDI == e.MIDI && o.Frame == e.Frame {
						unisons++
					}
				}
			}
			most = max(most, sounding+1)
		}
		byCount[len(instrs)]++
		polyphony[min(most, 9)]++
		for name := range instrs {
			if _, ok := recordedInstr(c.set, name); ok {
				recorded++
			} else {
				engine++
			}
		}
	}
	var near, far float64
	for _, d := range []int{0, 12, -12, 7, -7, 3, -3, 4, -4} {
		near += float64(related[d]) / 9
	}
	for _, d := range []int{1, -1, 2, -2, 5, -5, 6, -6, 10} {
		far += float64(related[d]) / 9
	}
	t.Logf("%d of %d loops overlapping, by instruments %v, by most sounding %v; %d recorded and %d engine instruments; %d of %d notes 15 dB down, %d struck again ringing; %.0f a related interval, %.0f another, %d unisons struck at once", overlaps, len(c.loops), byCount, polyphony, recorded, engine, quiet, notes, restruck, near, far, unisons)
	if got := float64(overlaps) / float64(len(c.loops)); math.Abs(got-overlapShare) > 0.03 {
		t.Errorf("%.3f of the loops overlap, want %.2f", got, overlapShare)
	}
	for k := 1; k <= 8; k++ {
		if byCount[k] == 0 || polyphony[k] == 0 {
			t.Errorf("no loop of %d instrument(s), or of %d sounding", k, k)
		}
	}
	if polyphony[9] > 0 || recorded == 0 || engine == 0 || quiet < notes/3 || quiet > notes*2/3 || restruck == 0 || unisons == 0 || near < 3*far {
		t.Error("overlapping notes miss an instrument, a level, a restrike or their intervals")
	}
	for name, ps := range ranges { // its keys as far as its notes reach
		lo, hi := slices.Min(ps), slices.Max(ps)
		if len(ps) < 300 || hi-lo < 24 {
			continue
		}
		mid, sd, past := min(float64(lo+hi)/2, float64(max(72, lo))), min(float64(hi-lo)/6, 10), 0
		for _, p := range ps {
			past += b2i(math.Abs(float64(p)-mid) > 2*sd)
		}
		if got := float64(past) / float64(len(ps)); got < 0.15 || got > 0.3 {
			t.Errorf("%s: %.3f of its pitches over %d to %d past two deviations of %.0f", name, got, lo, hi, mid)
		}
	}
}

// recordedInstr is the set's instrument of that name
func recordedInstr(set *sampleSet, name string) (*sampleInstr, bool) {
	for _, in := range append(slices.Clip(set.bass), set.other...) {
		if in.name == name {
			return in, true
		}
	}
	return nil, false
}

// TestEachWordDrawsWhatItNamesAlone: meters changes only the loops it puts in
// another meter or starts part-way, overlaps only those it gives single notes,
// glide only a moving note's cents and a scoop's pitch, aug only the voices,
// sampled only the instruments and kits only the drums; and corpus refuses a
// word it has not, by name
func TestEachWordDrawsWhatItNamesAlone(t *testing.T) {
	dir := t.TempDir()
	if err := writeNSynth(dir, "keyboard_acoustic_000", 0.5, 21, 108, 2); err != nil {
		t.Fatal(err)
	}
	set, err := loadSampleSet(dir)
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	draw := func(change func(o *tuneOptions)) []corpusLoop {
		o := tuneOptions{loops: 80, bars: 4, seed: 9, labels: true, unheard: true}
		change(&o)
		loops, err := s.corpus(o)
		if err != nil {
			t.Fatal(err)
		}
		var out []corpusLoop
		for _, l := range loops {
			out = append(out, l.label)
		}
		return out
	}
	plain := draw(func(*tuneOptions) {})
	played := func(l corpusLoop) []corpusEvent {
		evs := slices.Clone(l.Events)
		for i := range evs {
			evs[i].Voice, evs[i].Wave, evs[i].Family, evs[i].Cents, evs[i].Rings = nil, 0, 0, nil, 0
		}
		return evs
	}
	for _, w := range []struct {
		word   string
		change func(o *tuneOptions)
		same   func(l, p corpusLoop) bool
	}{
		{"meters", func(o *tuneOptions) { o.meters = true }, func(l, p corpusLoop) bool {
			return l.Meter != "" || l.Downbeats[0] > 0 || reflect.DeepEqual(l, p)
		}},
		{"overlaps", func(o *tuneOptions) { o.overlaps = overlapShare }, func(l, p corpusLoop) bool {
			return l.Kind == "overlap" || reflect.DeepEqual(l, p)
		}},
		{"glide", func(o *tuneOptions) { o.glide = true }, func(l, p corpusLoop) bool {
			evs := slices.Clone(l.Events)
			for i, e := range evs {
				if d := p.Events[min(i, len(p.Events)-1)].MIDI - e.MIDI; e.Cents != nil && d >= 0 && d <= 2 {
					evs[i].MIDI += d
				}
				evs[i].Cents, evs[i].Rings = nil, 0 // a bending note rings no further than its end
			}
			l.Events, p.Events = evs, slices.Clone(p.Events)
			for i := range p.Events {
				p.Events[i].Rings = 0
			}
			return reflect.DeepEqual(l, p)
		}},
		{"aug", func(o *tuneOptions) { o.aug = true }, func(l, p corpusLoop) bool {
			l.Tuning = p.Tuning
			return reflect.DeepEqual(played(l), played(p)) && reflect.DeepEqual(l.Beats, p.Beats) && l.Frames == p.Frames
		}},
		{"sampled", func(o *tuneOptions) { o.samples = set }, func(l, p corpusLoop) bool {
			names := func(l corpusLoop) []string { return slices.Sorted(maps.Keys(byPart(l))) }
			return l.BPM == p.BPM && l.Root == p.Root && l.Meter == p.Meter && reflect.DeepEqual(l.Chords, p.Chords) && reflect.DeepEqual(names(l), names(p))
		}},
		{"kits", func(o *tuneOptions) { o.kits, o.loops = true, 24 }, func(l, p corpusLoop) bool { // the first 24 alone: a piece's band costs a render
			drums := func(e corpusEvent) bool { return e.Part == "drums" }
			l.Events, p.Events, l.Kit = slices.DeleteFunc(slices.Clone(l.Events), drums), slices.DeleteFunc(slices.Clone(p.Events), drums), nil
			return reflect.DeepEqual(l, p)
		}},
	} {
		changed := 0
		for i, l := range draw(w.change) {
			if !w.same(l, plain[i]) {
				t.Errorf("%s: loop %d is drawn otherwise than without it", w.word, i)
			}
			changed += b2i(!reflect.DeepEqual(l, plain[i]))
		}
		if changed == 0 {
			t.Errorf("%s changed no loop", w.word)
		}
	}
	for _, word := range []string{"dense", "midi", "gen"} {
		if err := Execute(s, fmt.Sprintf("corpus %s 4 1 aug %s", dir, word)); err == nil || !strings.Contains(err.Error(), word) {
			t.Errorf("corpus took %q: %v", word, err)
		}
	}
}

// TestAVoiceASessionAddsPlaysInArrangedParts: a voice no family names, as one a
// focus script adds, is drawn for the arranged parts beside the bank's voices
func TestAVoiceASessionAddsPlaysInArrangedParts(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, "new voice glass\nset glass.wave modal\nset glass.partials 16\nset glass.decay_time 1.5\napply all\n")
	loops, err := s.corpus(tuneOptions{loops: 60, bars: 2, seed: 3, labels: true})
	if err != nil {
		t.Fatal(err)
	}
	parts := map[string]int{}
	for _, l := range loops {
		for _, e := range l.label.Events {
			if e.Instr == "glass" {
				parts[e.Part]++
			}
		}
	}
	if len(parts) < 2 {
		t.Errorf("glass played in %v", parts)
	}
}

// TestALoopsLevelIsDrawnWhateverItsParts: a rendered loop's loudest half second
// sits between loopQuiet and loopLoud dBFS and its peak at loopPeak or under,
// spread over the range, whatever it plays: arranged, recorded or single notes
func TestALoopsLevelIsDrawnWhateverItsParts(t *testing.T) {
	dir := t.TempDir()
	if err := writeNSynth(dir, "guitar_acoustic_000", 0.5, 40, 84, 2); err != nil {
		t.Fatal(err)
	}
	set, err := loadSampleSet(dir)
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	loops, err := s.corpus(tuneOptions{loops: 24, bars: 2, seed: 4, meters: true, overlaps: 0.3, aug: true, samples: set})
	if err != nil {
		t.Fatal(err)
	}
	quietest, loudest := 0.0, -100.0
	kinds := map[string]bool{}
	for i, l := range loops {
		kinds[l.label.Kind] = true
		var peak, best float64
		w := int(loopWindow * audio.AudioSampleRate)
		for k := 0; k+w <= len(l.audio); k += w / 4 {
			var e float64
			for _, v := range l.audio[k : k+w] {
				e += v * v
				peak = max(peak, math.Abs(v))
			}
			best = max(best, e/float64(w))
		}
		db := 10 * math.Log10(best)
		quietest, loudest = min(quietest, db), max(loudest, db)
		if db < loopQuiet-0.5 || db > loopLoud+0.5 || 20*math.Log10(peak) > loopPeak+0.01 {
			t.Errorf("loop %d (%s): its loudest half second at %.1f dBFS, its peak at %.1f", i, l.texture, db, 20*math.Log10(peak))
		}
	}
	t.Logf("the loops of %v lie from %.1f to %.1f dBFS", kinds, quietest, loudest)
	if loudest-quietest < 8 || len(kinds) < 2 {
		t.Error("the loops' levels are not spread over the range")
	}
}

// TestALoopOfRecordedNotesAloneCarriesAir: recorded notes hold nothing over
// their 8 kHz, so a loop of them alone gets a noise floor laid over it, which
// reads 45 to 65 dB under its loudest window above 9 kHz
func TestALoopOfRecordedNotesAloneCarriesAir(t *testing.T) {
	dir := t.TempDir()
	if err := writeNSynth(dir, "string_acoustic_000", 0.5, 36, 84, 2); err != nil {
		t.Fatal(err)
	}
	set, err := loadSampleSet(dir)
	if err != nil {
		t.Fatal(err)
	}
	set.share = 1
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	loops, err := s.corpus(tuneOptions{loops: 16, bars: 2, seed: 6, samples: set})
	if err != nil {
		t.Fatal(err)
	}
	alone := 0
	for i, l := range loops {
		recorded := len(l.label.Events) > 0
		for _, e := range l.label.Events {
			recorded = recorded && e.Instr == set.other[0].name
		}
		if !recorded {
			continue
		}
		alone++
		const n = 1 << 15
		seg := slices.Clone(l.audio[(len(l.audio)-n)/2:][:n])
		var ww float64
		for k := range seg {
			w := 0.5 - 0.5*math.Cos(2*math.Pi*float64(k)/n)
			seg[k], ww = seg[k]*w, ww+w*w/n
		}
		x := fft(seg)
		var band float64
		for k := 9000 * n / audio.AudioSampleRate; k < n/2; k++ {
			band += 2 * real(x[k]*cmplx.Conj(x[k])) / n / n / ww
		}
		db := 10*math.Log10(band) - 20*math.Log10(loudest(l.audio, loopWindow))
		t.Logf("loop %d of recorded notes alone: %.1f dB over 9 kHz under its loudest window", i, db)
		if db < -68 || db > -43 {
			t.Errorf("loop %d: its air is %.1f dB under its loudest window", i, db)
		}
	}
	if alone == 0 {
		t.Error("no loop of recorded notes alone")
	}
}

// fft is x's discrete Fourier transform, len(x) a power of two
func fft(x []float64) []complex128 {
	n := len(x)
	if n == 1 {
		return []complex128{complex(x[0], 0)}
	}
	even, odd := make([]float64, n/2), make([]float64, n/2)
	for i := range n / 2 {
		even[i], odd[i] = x[2*i], x[2*i+1]
	}
	e, o := fft(even), fft(odd)
	out := make([]complex128, n)
	for k := range n / 2 {
		t := cmplx.Exp(complex(0, -2*math.Pi*float64(k)/float64(n))) * o[k]
		out[k], out[k+n/2] = e[k]+t, e[k]-t
	}
	return out
}

// A note played just after music start sounds once the audio thread has the
// start, so it is not called silent; one with the transport stopped, or the
// music muted, says which and what to type
func TestANoteJustAfterMusicStartIsNotCalledSilent(t *testing.T) {
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	runOrFatal(t, s, &out, "music start\nnote 52 0.8 4 bass")
	if o := out.String(); strings.Contains(o, "silent") {
		t.Fatalf("a note right after music start was called silent:\n%s", o)
	}
	out.Reset()
	runOrFatal(t, s, &out, "music stop\nnote 52 0.8 4 bass")
	if o := out.String(); !s.eng.IsMusicPlaying() && !strings.Contains(o, "the transport is stopped — `music start`") {
		t.Fatalf("a note with the transport stopped must say so:\n%s", o)
	}
	out.Reset()
	runOrFatal(t, s, &out, "mute music\nmusic start\nnote 52 0.8 4 bass")
	if o := out.String(); !strings.Contains(o, "music is muted — `mute none` to hear it, then start it again") ||
		!strings.Contains(o, "the note is silent: music is muted — `mute none`") {
		t.Fatalf("muted, music start and a note must each say the music is muted:\n%s", o)
	}
}

// The line over the keys shows what the session said last for a few seconds,
// an error for longer, and then clears; : still shows the log
func TestTheLineOverTheKeysClearsItself(t *testing.T) {
	a := newApp(t, 80, 24)
	fmt.Fprintln(a.log, "a passing note")
	a.dirty = true
	a.render()
	if !strings.Contains(screenOf(a), "a passing note") {
		t.Fatalf("a new line must show over the keys:\n%s", screenOf(a))
	}
	age := func(d time.Duration) {
		a.log.mu.Lock()
		at := a.log.at
		a.log.at = at.Add(-d)
		a.log.mu.Unlock()
		if !a.msgUntil.IsZero() { // as d passing would leave it
			a.msgUntil = a.msgUntil.Add(-d)
		}
		a.tick()
		a.render()
	}
	age(noteShows + time.Second)
	if scr := screenOf(a); strings.Contains(scr, "a passing note") || !a.msgUntil.IsZero() {
		t.Fatalf("a note must clear after %v:\n%s", noteShows, scr)
	}
	if !strings.Contains(logOf(a), "a passing note") {
		t.Fatal("a cleared line must stay in the log")
	}
	fmt.Fprintln(a.log, "error: a thing went wrong")
	age(noteShows + time.Second)
	if !strings.Contains(screenOf(a), "error: a thing went wrong") {
		t.Fatalf("an error must outlast a note:\n%s", screenOf(a))
	}
	age(errorShows + time.Second)
	if strings.Contains(screenOf(a), "error: a thing went wrong") {
		t.Fatalf("an error must clear after %v:\n%s", errorShows, screenOf(a))
	}
}

// At the keyboard Delete and Backspace drop the take's last note and say which;
// with no take they say how one starts, and the pattern is never deleted there
func TestDeleteAtTheKeyboardDropsATakesLastNote(t *testing.T) {
	a := newApp(t, 80, 24)
	if err := Execute(a.s, "new pattern kb"); err != nil {
		t.Fatal(err)
	}
	a.openEditor("kb", focusKeys)
	press(a, terminal.KeyDelete, 0)
	if _, ok := a.s.pats.get("kb"); !ok || !strings.Contains(logOf(a), "no take is recorded: enter starts one") {
		t.Fatalf("Delete with no take must keep the pattern and say how a take starts:\n%s", logOf(a))
	}
	a.keys.rec = true
	a.keys.take = []takeNote{{pos: 0, midi: 52, dur: 2, vel: 0.8}, {pos: 4, midi: 55, dur: 2, vel: 0.8}}
	press(a, terminal.KeyBackspace, 0)
	if len(a.keys.take) != 1 || !strings.Contains(logOf(a), "dropped "+noteName(55)+" from the take, 1 note left") {
		t.Fatalf("Backspace must drop the take's last note: %d left\n%s", len(a.keys.take), logOf(a))
	}
	if !strings.Contains(screenOf(a), "del drop last note") {
		t.Fatalf("while a take is recorded the keys must show del:\n%s", screenOf(a))
	}
	press(a, terminal.KeyDelete, 0)
	press(a, terminal.KeyDelete, 0)
	if len(a.keys.take) != 0 || !strings.Contains(logOf(a), "the take holds no note yet") {
		t.Fatalf("Delete must drop the rest, then say the take is empty: %d left\n%s", len(a.keys.take), logOf(a))
	}
	if _, ok := a.s.pats.get("kb"); !ok {
		t.Fatal("Delete at the keyboard deleted the pattern")
	}
}

// Left of a track's first step is its name: del there deletes the track on the
// second press, enter places nothing, and the cursor line says what is there
func TestLeftOfTheFirstStepIsTheTracksName(t *testing.T) {
	a := newApp(t, 80, 24)
	for _, l := range []string{"new pattern tn", "take tn bass 0:40:2 4:43:2"} {
		if err := Execute(a.s, l); err != nil {
			t.Fatal(err)
		}
	}
	a.openEditor("tn", focusGrid)
	press(a, terminal.KeyDown, 0)
	press(a, terminal.KeyLeft, 0)
	scr := screenOf(a)
	if !a.ed.onName || !strings.Contains(scr, "track 1 bass · 2 notes · del deletes it") || !strings.Contains(scr, "del delete track") {
		t.Fatalf("← on the first step must go to the track's name and say so:\n%s", scr)
	}
	press(a, terminal.KeyEnter, 0)
	if d, _ := a.s.pats.get("tn"); len(d.Track[1].Event) != 2 {
		t.Fatalf("enter on a track's name must place nothing: %d events", len(d.Track[1].Event))
	}
	press(a, terminal.KeyDelete, 0)
	if d, _ := a.s.pats.get("tn"); len(d.Track) != 2 || !strings.Contains(logOf(a), "delete track 1, bass with 2 notes? del again deletes it") {
		t.Fatalf("the first del on a track's name must ask:\n%s", logOf(a))
	}
	press(a, terminal.KeyDelete, 0)
	if d, _ := a.s.pats.get("tn"); len(d.Track) != 1 || d.Track[0].Instr != "kick" {
		t.Fatalf("the second del on a track's name must delete the track: %+v", d.Track)
	}
	press(a, terminal.KeyRight, 0)
	if a.ed.onName || a.ed.step != 0 {
		t.Fatalf("→ from the name must go back to step 1: on name %v, step %d", a.ed.onName, a.ed.step)
	}
}

// Every part of the pattern view has one name on screen, the one the help gives
// it and a command's path counts by: the tracks from 0, the mix's slots
func TestThePatternsPartsAreNamedOnScreen(t *testing.T) {
	a := newApp(t, 80, 24)
	for _, l := range []string{"new pattern pn", "take pn bass 0:40:2"} {
		if err := Execute(a.s, l); err != nil {
			t.Fatal(err)
		}
	}
	a.openEditor("pn", focusGrid)
	press(a, terminal.KeyNone, 0)
	a.tick()
	a.dirty = true
	a.render()
	scr := screenOf(a)
	for _, want := range []string{"tracks  1", "› 0 kick", "  1 bass", "track 0 kick · step 1/16", "slot 0 rhythm", "slot 3 bass"} {
		if !strings.Contains(scr, want) {
			t.Fatalf("the screen must name %q:\n%s", want, scr)
		}
	}
	var out bytes.Buffer
	a.s.SetOut(&out)
	if err := Execute(a.s, "help keys"); err != nil {
		t.Fatal(err)
	}
	if o := out.String(); !strings.Contains(o, "the parts, by name") || !strings.Contains(o, "track 2 is new_1.track.2") || strings.ContainsRune(o, '⌫') {
		t.Fatalf("the keys' help must name the parts, and draw no ⌫:\n%s", o)
	}
}

// trainedShapes is a front end of random weights in the trained models'
// shapes: the frame model's blocks with a convolution over 15 frames and a
// GeGLU 682 wide and every head, 4,237,037 weights, and the notes model at its
// line's widths (--dilations 3,9,27 --reduce 16 --span 32 --cell 128), 1,145,038
func trainedShapes(tb testing.TB) *ripmodels.FrontEnd {
	tb.Helper()
	frame := ripmodels.FrameSpec()
	frame.Kernel, frame.Gate, frame.FFN = 15, transformer.GateGELU, 682
	for _, h := range []string{ripmodels.HeadStruck, ripmodels.HeadStruckVel, ripmodels.HeadTom, ripmodels.HeadHat, ripmodels.HeadCymbal, ripmodels.HeadCrash, ripmodels.HeadRide, ripmodels.HeadBell} {
		frame.Outputs = append(frame.Outputs, transformer.Head{Name: h, Size: 1})
	}
	notes := ripmodels.NotesSpec()
	cells := *notes.Cells
	cells.Reduce, cells.Wide, cells.Cell, cells.Long = 16, 32, 128, []int{3, 9, 27}
	notes.Cells = &cells
	var m [2]*transformer.Model
	for i, cfg := range []transformer.Config{frame, notes} {
		var err error
		if m[i], err = transformer.Load(bytes.NewReader(exported(tb, cfg, 1))); err != nil {
			tb.Fatal(err)
		}
	}
	fe, err := ripmodels.New(m[0], m[1])
	if err != nil {
		tb.Fatal(err)
	}
	return fe
}

// BenchmarkTuneTruth is a fit as a round runs one, on the threads -cpu gives:
// the loops a corpus renders heard as recordings through random models of the
// trained shapes, a pool of twelve near the current thresholds over a
// generation, its best settled and the list read back under it
func BenchmarkTuneTruth(b *testing.B) {
	var out bytes.Buffer
	s := newTestSession(b, &out)
	defer teardown(b, s)
	loops, err := s.corpus(tuneOptions{loops: 16, bars: 4, seed: 7, steady: true})
	if err != nil {
		b.Fatal(err)
	}
	dir := b.TempDir()
	var list strings.Builder
	for i, l := range loops {
		name := fmt.Sprintf("loop%02d", i)
		writeWAV(b, filepath.Join(dir, name+".wav"), l.audio)
		if err := writeJSON(filepath.Join(dir, name+".json"), l.label); err != nil {
			b.Fatal(err)
		}
		fmt.Fprintf(&list, "%s.wav\t%s.json\tgen\ttimed\n", name, name)
	}
	file, listFile := filepath.Join(dir, "rip.toml"), filepath.Join(dir, "list.tsv")
	writeFile(b, listFile, list.String())
	fe, start := trainedShapes(b), s.rip
	os.WriteFile("/proc/self/clear_refs", []byte("5"), 0) // the peak from here, where the system keeps one
	var cpu, wall float64
	for b.Loop() {
		s.rip = start
		os.Remove(file)
		out.Reset()
		was, from := rusage(), time.Now()
		if err := s.tuneTruth(tuneOptions{generations: 1, pool: 12, seed: 1, guard: 0.01, hold: 2}, listFile, file, fe); err != nil {
			b.Fatalf("%v\n%s", err, out.String())
		}
		cpu, wall = cpu+rusage()-was, wall+time.Since(from).Seconds()
	}
	b.ReportMetric(cpu/wall, "threads-busy")
	if status, err := os.ReadFile("/proc/self/status"); err == nil {
		for l := range strings.Lines(string(status)) {
			if kb, ok := strings.CutPrefix(l, "VmHWM:"); ok {
				n, _ := strconv.ParseFloat(strings.TrimSuffix(strings.TrimSpace(kb), " kB"), 64)
				b.ReportMetric(n/1e3, "peak-MB")
			}
		}
	}
}

// rusage is the CPU the process has spent, in seconds
func rusage() float64 {
	var ru syscall.Rusage
	syscall.Getrusage(syscall.RUSAGE_SELF, &ru)
	return float64(ru.Utime.Sec+ru.Stime.Sec) + float64(ru.Utime.Usec+ru.Stime.Usec)/1e6
}
