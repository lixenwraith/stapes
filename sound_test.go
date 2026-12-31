package stapes

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/terminal"
)

// coded writes a file of the test's own through ffmpeg from a WAV, or skips the test
// where there is no ffmpeg or it writes no such file
func coded(t *testing.T, wav, file string, args ...string) {
	t.Helper()
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("no ffmpeg")
	}
	all := append([]string{"-nostdin", "-v", "error", "-y", "-i", wav}, append(args, "file:"+file)...)
	if out, err := exec.Command("ffmpeg", all...).CombinedOutput(); err != nil {
		t.Skipf("ffmpeg writes no %s here: %s", filepath.Ext(file), bytes.TrimSpace(out))
	}
}

// writeStereo writes a WAV of two channels, 16 bits a sample
func writeStereo(t testing.TB, file string, left, right []float64) {
	t.Helper()
	n := min(len(left), len(right))
	b := wavHeader(1, 2, audio.AudioSampleRate, 16, uint32(4*n))
	for i := range n {
		for _, v := range [2]float64{left[i], right[i]} {
			b = binary.LittleEndian.AppendUint16(b, uint16(int16(math.Round(v*32767))))
		}
	}
	if err := os.WriteFile(file, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

// toneIn is the level of a tone in x
func toneIn(x []float64, hz float64, rate int) float64 {
	var re, im float64
	for i, v := range x {
		sin, cos := math.Sincos(2 * math.Pi * hz * float64(i) / float64(rate))
		re, im = re+v*cos, im-v*sin
	}
	return 2 * math.Hypot(re, im) / float64(len(x))
}

// falseTools puts scripts in the place of ffmpeg's programs, and nothing else, on
// the path
func falseTools(t *testing.T, scripts map[string]string) {
	t.Helper()
	dir := t.TempDir()
	for name, body := range scripts {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("#!/bin/sh\n"+body+"\n"), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("PATH", dir)
}

func TestEverySoundOpensAtItsRateAndInItsChannels(t *testing.T) {
	dir := t.TempDir()
	wav := filepath.Join(dir, "tone.wav")
	const rate, secs = 44100, 2
	ears := [2][]float64{make([]float64, secs*rate), make([]float64, secs*rate)}
	for i := range ears[0] {
		ears[0][i] = 0.4 * math.Sin(2*math.Pi*441*float64(i)/rate)
		ears[1][i] = 0.2 * math.Sin(2*math.Pi*882*float64(i)/rate)
	}
	writeStereo(t, wav, ears[0], ears[1])
	video := []string{"-f", "lavfi", "-i", "color=s=64x64:d=2", "-map", "1:v", "-map", "0:a", "-shortest"}
	opened := 0
	for ext, args := range map[string][]string{".mp3": nil, ".ogg": {"-c:a", "libvorbis"}, ".opus": nil, ".flac": nil, ".m4a": nil,
		".aac": nil, ".aiff": nil, ".wma": nil, ".mkv": video, ".mp4": video} {
		t.Run(ext, func(t *testing.T) {
			// a name that is a flag, or an address, to a program that reads one
			for _, name := range []string{"-i", "http:a|b"} {
				file := filepath.Join(dir, name+ext)
				coded(t, wav, file, args...)
				at := rate
				if ext == ".opus" { // which holds no other rate
					at = 48000
				}
				t.Chdir(dir)
				got, channels, sec, _, err := soundForm(t.Context(), name+ext)
				if err != nil || got != at || channels != 2 || math.Abs(sec-secs) > 0.15 {
					t.Fatalf("%s says %d Hz, %d channels, %.2f s: %v", name+ext, got, channels, sec, err)
				}
				data, by, err := soundWAV(t.Context(), name+ext)
				if err != nil || !strings.HasPrefix(by, "ffmpeg ") {
					t.Fatalf("%s through %q: %v", name+ext, by, err)
				}
				x, r, err := audio.ReadWAV(bytes.NewReader(data))
				if err != nil || r != at || math.Abs(float64(len(x))/float64(at)-secs) > 0.15 {
					t.Fatalf("%s: %d samples at %d Hz: %v", name+ext, len(x), r, err)
				}
				for hz, want := range map[float64]float64{441: 0.2, 882: 0.1} { // each ear's half of the mix
					if v := toneIn(x[at/2:at/2+at], hz, at); v < want*0.7 || v > want*1.3 {
						t.Errorf("%s holds %.3f at %.0f Hz, not %.3f", name+ext, v, hz, want)
					}
				}
			}
			opened++
		})
	}
	if opened == 0 {
		t.Skip("ffmpeg writes none of them here")
	}
}

func TestAWAVIsReadToTheBitWithNoFfmpeg(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	file := filepath.Join(t.TempDir(), "take.wav")
	x := thumpLoop()
	writeStereo(t, file, x, x[len(x)/2:])
	data, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	want, rate, err := audio.ReadWAV(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	s := newTestSession(t, &out)
	defer teardown(t, s)
	got, err := s.readRecording(file)
	if err != nil || got.rate != rate || got.channels != 2 || got.by != "" || !slices.Equal(got.x, want) {
		t.Fatalf("a WAV is read as %d samples at %d Hz by %q: %v", len(got.x), got.rate, got.by, err)
	}
}

func TestALosslessCopyRipsAsItsWAVAndItsRecordSaysWhatDecodedIt(t *testing.T) {
	root, dir := t.TempDir(), t.TempDir()
	wav, flac := filepath.Join(dir, "take.wav"), filepath.Join(dir, "take.flac")
	writeWAV(t, wav, thumpLoop())
	coded(t, wav, flac)
	var out bytes.Buffer
	s := newTestSession(t, &out)
	s.files.ripTarget = filepath.Join(root, ripFile)
	runOrFatal(t, s, &out, "rip "+wav+" plain\nrip "+flac+" coded\nsave pattern "+filepath.Join(dir, "music.toml")+"\n")
	if a, b := s.rips["plain"], s.rips["coded"]; !slices.Equal(a.x, b.x) || !slices.Equal(a.rip.Notes, b.rip.Notes) || b.by == "" || a.by != "" {
		t.Fatalf("a lossless copy rips to %d notes and its WAV to %d, decoded by %q and %q", len(b.rip.Notes), len(a.rip.Notes), b.by, a.by)
	}
	want := s.rips["coded"].by
	teardown(t, s)

	out.Reset()
	s = newTestSession(t, &out)
	defer teardown(t, s)
	s.files.ripTarget = filepath.Join(root, ripFile)
	runOrFatal(t, s, &out, "load pattern "+filepath.Join(dir, "music.toml")+"\n")
	rec := filepath.Join(root, ripRecordDir, "coded.json")
	data, err := os.ReadFile(rec)
	if err != nil || !bytes.Contains(data, []byte(want)) {
		t.Fatalf("the record names no %q: %v", want, err)
	}
	if err := os.WriteFile(rec, bytes.Replace(data, []byte(want), []byte("ffmpeg 0.1"), 1), 0o644); err != nil {
		t.Fatal(err)
	}
	runOrFatal(t, s, &out, "reopen coded\n")
	if said := "was decoded by ffmpeg 0.1 when coded was ripped and by " + want + " now"; !strings.Contains(out.String(), said) {
		t.Errorf("reopened, it does not say %q:\n%s", said, out.String())
	}
}

func TestWhatFfmpegCannotDoIsSaidInWords(t *testing.T) {
	const probe = `echo '{"streams":[{"sample_rate":"44100","channels":2,"duration":"10.0"}]}'`
	was := freeMemory
	defer func() { freeMemory = was }()
	file := filepath.Join(t.TempDir(), "take.mp3")
	if err := os.WriteFile(file, []byte("no sound"), 0o644); err != nil {
		t.Fatal(err)
	}
	ran := filepath.Join(t.TempDir(), "ran")
	for _, c := range []struct {
		what  string
		tools map[string]string
		free  uint64
		want  string
	}{
		{"none installed", nil, 1 << 30, "ffprobe is not installed, and it reads every sound but a .wav: install ffmpeg, or make the file a .wav"},
		{"no sound in it", map[string]string{"ffprobe": `echo '{"streams":[]}'`}, 1 << 30, "take.mp3 holds no sound"},
		{"a file it refuses", map[string]string{"ffprobe": "echo first >&2; echo 'Invalid data found' >&2; exit 1"}, 1 << 30, "take.mp3: ffprobe: Invalid data found"},
		{"words for figures", map[string]string{"ffprobe": "echo hello"}, 1 << 30, `ffprobe said "hello\n"`},
		{"a decoder that fails", map[string]string{"ffprobe": probe, "ffmpeg": "echo 'it broke' >&2; exit 3"}, 1 << 30, "take.mp3: ffmpeg: it broke"},
		{"what no memory holds", map[string]string{"ffprobe": probe, "ffmpeg": "echo > " + ran}, 1 << 20, "take.mp3: its 10.0s decoded hold 6.7M, and the system has 1.0M free"},
		{"more than it said", map[string]string{"ffprobe": strings.Replace(probe, "10.0", "0.1", 1), "ffmpeg": "while :; do echo aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa; done"}, 1 << 20, "ffmpeg gives over 512K, more than there is room for"},
	} {
		falseTools(t, c.tools)
		freeMemory = func() (uint64, bool) { return c.free, true }
		if _, _, err := soundWAV(t.Context(), file); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, not %q", c.what, err, c.want)
		}
	}
	if fileThere(ran) {
		t.Error("a sound no memory holds was decoded")
	}
	// a stop ends the decoder with the verb
	freeMemory = was
	falseTools(t, map[string]string{"ffprobe": probe, "ffmpeg": "while :; do :; done"})
	ctx, stop := context.WithCancel(t.Context())
	time.AfterFunc(100*time.Millisecond, stop)
	began := time.Now()
	if _, _, err := soundWAV(ctx, file); !errors.Is(err, errStopped) || time.Since(began) > 5*time.Second {
		t.Errorf("a stop ends the decoder after %v with %v", time.Since(began), err)
	}
}

// TestSpaceInTheFilesPlaysASound: any sound under the files' cursor plays unripped, a
// coded one decoded behind the screen, and Space again stops it.
func TestSpaceInTheFilesPlaysASound(t *testing.T) {
	dir := t.TempDir()
	wav := filepath.Join(dir, "take.wav")
	writeWAV(t, wav, make([]float64, 6*audio.AudioSampleRate))
	a := newApp(t, 100, 30)
	a.files.dir = dir
	press(a, terminal.KeyCtrlO, 0)
	a.files.goTo("take.wav")
	a.render()
	shows(t, a, "on a recording", lineRow, "enter opens take.wav in Rip, to hear it · space plays it here · r rips it")
	press(a, terminal.KeyRune, ' ')
	if !a.s.sounding() || len(a.s.rips) != 0 || !strings.Contains(logOf(a), "hearing take.wav's recording from 0.0s, 6.0s of it") {
		t.Fatalf("space played nothing:\n%s", logOf(a))
	}
	shows(t, a, "as it plays", lineRow, "space stops what sounds")
	if press(a, terminal.KeyRune, ' '); a.s.sounding() {
		t.Error("space again did not stop it")
	}
	coded(t, wav, filepath.Join(dir, "take.flac"))
	a.files.reload()
	a.files.goTo("take.flac")
	press(a, terminal.KeyRune, ' ')
	settle(t, a)
	if !a.s.sounding() {
		t.Errorf("space on a coded sound played nothing:\n%s", logOf(a))
	}
}
