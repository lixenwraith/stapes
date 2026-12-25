package stapes

import (
	"bytes"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/lixenwraith/terminal"
)

// TestARipComesBackFromItsRecord: saving the patterns keeps a record of each
// rip of the session in the root's rips folder, and a later session's reopen
// brings the rip back whole, its passes with it, from the recording read again;
// a rip of this session, no record, a recording changed since and a record of
// another version are refused.
func TestARipComesBackFromItsRecord(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	var out bytes.Buffer
	s := newTestSession(t, &out)
	s.files.ripTarget = filepath.Join(root, ripFile)
	loops, err := s.corpus(tuneOptions{loops: 1, bars: 4, seed: 1, tempos: []int{120}, steady: true})
	if err != nil {
		t.Fatal(err)
	}
	wav := filepath.Join(dir, "loop.wav")
	writeWAV(t, wav, loops[0].audio)
	runOrFatal(t, s, &out, "rip "+wav+" take\n")
	rp := s.rips["take"]
	if rp == nil || len(rp.rip.Bars) < 3 {
		t.Fatalf("the rip: %v\n%s", rp, out.String())
	}
	rp.passes = append(rp.passes, ripPass{what: "beat", from: 2, to: 2, line: "pass take beat 2 2 1 2", says: "the beat as tapped", at: []float64{1, 2}})
	if err := Execute(s, "reopen take"); err == nil || !strings.Contains(err.Error(), "ripped in this session already") {
		t.Fatalf("reopen of a rip in hand: %v", err)
	}
	pats := filepath.Join(dir, "take.toml")
	out.Reset()
	runOrFatal(t, s, &out, "save pattern "+pats+"\n")
	if !strings.Contains(out.String(), "kept the record of take in "+filepath.Join(root, ripRecordDir)) {
		t.Fatalf("save says no record:\n%s", out.String())
	}
	want := *rp.rip
	teardown(t, s)

	out.Reset()
	s = newTestSession(t, &out)
	defer teardown(t, s)
	s.files.ripTarget = filepath.Join(root, ripFile)
	runOrFatal(t, s, &out, "load pattern "+pats+"\n")
	if err := Execute(s, "reopen none"); err == nil || !strings.Contains(err.Error(), "no record of none") {
		t.Fatalf("reopen of no record: %v", err)
	}
	out.Reset()
	runOrFatal(t, s, &out, "reopen take\n")
	back := s.rips["take"]
	if back == nil || !reflect.DeepEqual(*back.rip, want) || len(back.x) == 0 || back.file != wav {
		t.Fatalf("the rip back: %v\n%s", back, out.String())
	}
	if len(back.passes) != 1 || back.passes[0].line != "pass take beat 2 2 1 2" || !strings.Contains(out.String(), "take is back from its record") || !strings.Contains(out.String(), "with its pass") {
		t.Fatalf("its passes: %+v\n%s", back.passes, out.String())
	}
	if len(back.wrote) == 0 {
		t.Fatal("reopened, the rip knows none of the patterns it wrote")
	}
	delete(s.rips, "take")
	writeWAV(t, wav, append(loops[0].audio, 0.5))
	if err := Execute(s, "reopen take"); err == nil || !strings.Contains(err.Error(), "changed since take was ripped") {
		t.Fatalf("reopen of a changed recording: %v", err)
	}
	rec := filepath.Join(root, ripRecordDir, "take.json")
	data, _ := os.ReadFile(rec)
	if err := os.WriteFile(rec, bytes.Replace(data, []byte(`"Version":2`), []byte(`"Later":1,"Version":9`), 1), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := Execute(s, "reopen take"); err == nil || !strings.Contains(err.Error(), "a record of version 9") {
		t.Fatalf("reopen of another version: %v", err)
	}
}

// TestTabBringsARipBackFromItsRecord: after a restart, tab on a rip's pattern
// brings the rip back from its record, and Rip shows it as this session's
func TestTabBringsARipBackFromItsRecord(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	wav, doc := filepath.Join(dir, "loop.wav"), filepath.Join(dir, "music.toml")
	writeWAV(t, wav, thumpLoop())
	a := newApp(t, 100, 30)
	a.s.files.ripTarget = filepath.Join(root, ripFile)
	if err := Execute(a.s, "rip "+wav+" loop"); err != nil {
		t.Fatal(err)
	}
	if err := Execute(a.s, "save pattern "+doc); err != nil {
		t.Fatal(err)
	}
	b := newApp(t, 240, 30)
	b.s.files.ripTarget = a.s.files.ripTarget
	if err := Execute(b.s, "load pattern "+doc); err != nil {
		t.Fatal(err)
	}
	b.kind = kindPattern
	if !b.cursorTo("loop_beat_1") {
		t.Fatal("no loop_beat_1 in the saved document")
	}
	press(b, terminal.KeyTab, 0)
	if scr := screenOf(b); b.view != viewRip || b.s.rips["loop"] == nil || strings.Contains(scr, "ripped in an earlier session") || !strings.Contains(logOf(b), "> reopen loop") {
		t.Fatalf("tab after a restart: view %d\n%s\n%s", b.view, scr, logOf(b))
	}
}
