package stapes

import (
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/lixenwraith/audio"
)

// soundFiles are the files a sound is read from, by extension, and what each is; a
// WAV is read here, and any other through ffmpeg
var soundFiles = map[string]string{
	".wav": "recording", ".mp3": "recording", ".opus": "recording", ".ogg": "recording", ".oga": "recording", ".flac": "recording",
	".m4a": "recording", ".aac": "recording", ".aiff": "recording", ".aif": "recording", ".wma": "recording",
	".mp4": "video", ".m4v": "video", ".mkv": "video", ".webm": "video", ".mov": "video", ".avi": "video",
}

// soundWords is what opens, as a refusal says it
const soundWords = "a recording (.wav, or .mp3 .opus .ogg .flac .m4a .aac .aiff .wma and a video's sound where ffmpeg is installed)"

func soundExt(file string) string { return strings.ToLower(filepath.Ext(file)) }

// isSound is whether a file is one a sound is read from, by its name
func isSound(file string) bool { return soundFiles[soundExt(file)] != "" }

// decoded is whether a file's sound comes through ffmpeg
func decoded(file string) bool { return isSound(file) && soundExt(file) != ".wav" }

// soundForm is what a sound's file says of it before it is read: its rate, its
// channels, its seconds and the bytes it is held in as read, a WAV's by its header
// (wavForm) and any other's as ffprobe tells it, 0 seconds where the file does not say
func soundForm(ctx context.Context, path string) (rate, channels int, seconds float64, size int64, err error) {
	if !decoded(path) {
		if rate, channels, seconds, err = wavForm(path); err != nil {
			return 0, 0, 0, 0, err
		}
		info, err := os.Stat(path)
		if err != nil {
			return 0, 0, 0, 0, err
		}
		return rate, channels, seconds, info.Size(), nil
	}
	if info, err := os.Stat(path); err != nil {
		return 0, 0, 0, 0, err
	} else if !info.Mode().IsRegular() {
		return 0, 0, 0, 0, fmt.Errorf("%s: no regular file", filepath.Base(path))
	}
	out, err := runTool(ctx, "ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe", "-select_streams", "a:0",
		"-show_entries", "stream=sample_rate,channels,duration:format=duration", "-of", "json", "-i", "file:"+path)
	if err != nil {
		return 0, 0, 0, 0, fmt.Errorf("%s: %w", filepath.Base(path), err)
	}
	var said struct {
		Streams []struct {
			Rate     string `json:"sample_rate"`
			Channels int
			Duration string
		}
		Format struct{ Duration string }
	}
	if err := json.Unmarshal(out, &said); err != nil {
		return 0, 0, 0, 0, fmt.Errorf("%s: ffprobe said %.60q", filepath.Base(path), out)
	}
	if len(said.Streams) == 0 {
		return 0, 0, 0, 0, fmt.Errorf("%s holds no sound", filepath.Base(path))
	}
	st := said.Streams[0]
	rate, _ = strconv.Atoi(st.Rate)
	channels = min(st.Channels, 2)
	if channels < 1 || rate < 8000 || rate > 192000 { // as a WAV of them is refused
		return 0, 0, 0, 0, fmt.Errorf("%s: %d channels at %d Hz", filepath.Base(path), st.Channels, rate)
	}
	seconds, _ = strconv.ParseFloat(cmp.Or(st.Duration, said.Format.Duration), 64)
	return rate, channels, seconds, int64(seconds * float64(4*rate*channels)), nil
}

// soundWAV is a sound's file as a WAV holds it: a WAV's own bytes, or the first
// sound of any other through ffmpeg, at its own rate, in one channel or two; and
// what decoded it, "" for a WAV, whose bytes are as they are on disk
func soundWAV(ctx context.Context, path string) (wav []byte, by string, err error) {
	if !decoded(path) {
		wav, err = os.ReadFile(path)
		return wav, "", err
	}
	rate, channels, sec, size, err := soundForm(ctx, path)
	if err != nil {
		return nil, "", err
	}
	// the bytes ffmpeg gives, and their samples as floats mixed to one channel
	room, known := freeMemory()
	if need := uint64(size) + uint64(sec*float64(8*rate)); known && need > room {
		return nil, "", fmt.Errorf("%s: its %s decoded hold %s, and the system has %s free", filepath.Base(path), clock(sec), humanSize(int64(need)), humanSize(int64(room)))
	}
	most := int64(1) << 62
	if known { // of a file that says no length, or a wrong one
		most = int64(room / 2)
	}
	wav, err = runToolTo(ctx, most, "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", "file:"+path,
		"-map", "0:a:0", "-map_metadata", "-1", "-fflags", "+bitexact", "-ar", strconv.Itoa(rate), "-ac", strconv.Itoa(channels), "-c:a", "pcm_f32le", "-f", "wav", "pipe:1")
	if err != nil {
		return nil, "", fmt.Errorf("%s: %w", filepath.Base(path), err)
	}
	return wav, toolVersion("ffmpeg"), nil
}

// readMono is a sound's samples mixed to one channel, and its rate
func readMono(ctx context.Context, path string) ([]float64, int, error) {
	wav, _, err := soundWAV(ctx, path)
	if err != nil {
		return nil, 0, err
	}
	return audio.ReadWAV(bytes.NewReader(wav))
}

// recording is a sound as a rip reads it: its channels mixed to one at its own
// rate, how many the file held, the checksum of the file and what decoded it
type recording struct {
	x              []float64
	rate, channels int
	sum            [sha256.Size]byte
	by             string // "" for a WAV
}

// readRecording reads a recording's file whole
func (s *Session) readRecording(file string) (*recording, error) {
	data, by, err := soundWAV(s.stopCtx(), s.path(file))
	if err != nil {
		return nil, err
	}
	r := &recording{by: by}
	if r.x, r.rate, err = audio.ReadWAV(bytes.NewReader(data)); err != nil {
		return nil, err
	}
	r.channels, _ = wavChannels(data)
	r.channels = max(r.channels, 1)
	if by != "" { // the record knows the file, not what a decoder made of it
		if r.sum, err = sumOf(s.path(file)); err != nil {
			return nil, err
		}
		return r, nil
	}
	r.sum = sha256.Sum256(data)
	return r, nil
}

// wavChannels is the channels a WAV's header states, and where it states them, 0 where
// it does not
func wavChannels(data []byte) (n, at int) {
	for off := 12; off+24 <= len(data); {
		if string(data[off:off+4]) == "fmt " {
			return int(binary.LittleEndian.Uint16(data[off+10:])), off + 10
		}
		size := int64(binary.LittleEndian.Uint32(data[off+4:]))
		off += int(min(8+size+size&1, int64(len(data))))
	}
	return 0, 0
}

// sumOf is a file's checksum
func sumOf(path string) (sum [sha256.Size]byte, err error) {
	f, err := os.Open(path)
	if err != nil {
		return sum, err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return sum, err
	}
	return [sha256.Size]byte(h.Sum(nil)), nil
}

// errNoTool is a sound asked for that only ffmpeg reads, where it is not installed
type errNoTool struct{ name string }

func (e errNoTool) Error() string {
	return e.name + " is not installed, and it reads every sound but a .wav: install ffmpeg, or make the file a .wav"
}

// runTool is what a program of ffmpeg's writes, its words given one by one and
// nothing on its input: looked for as it is needed, and ended with ctx
func runTool(ctx context.Context, name string, args ...string) ([]byte, error) {
	return runToolTo(ctx, 1<<20, name, args...)
}

// runToolTo is runTool, refused past most bytes
func runToolTo(ctx context.Context, most int64, name string, args ...string) ([]byte, error) {
	path, err := exec.LookPath(name)
	if err != nil {
		return nil, errNoTool{name}
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	cmd := exec.CommandContext(ctx, path, args...)
	cmd.WaitDelay = time.Second // for a pipe a child of its own holds open
	var said bytes.Buffer
	cmd.Stderr = &capped{&said, 4 << 10}
	pipe, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("%s does not start: %w", name, err)
	}
	var out bytes.Buffer
	n, rerr := out.ReadFrom(io.LimitReader(pipe, most+1))
	if n > most {
		cancel()
	}
	err = cmd.Wait()
	switch {
	case n > most:
		return nil, fmt.Errorf("%s gives over %s, more than there is room for", name, humanSize(most))
	case ctx.Err() != nil:
		return nil, errStopped
	case err != nil:
		last := strings.TrimSpace(said.String())
		last = last[strings.LastIndexByte(last, '\n')+1:]
		return nil, fmt.Errorf("%s: %s", name, cmp.Or(last, err.Error()))
	case rerr != nil:
		return nil, rerr
	}
	return out.Bytes(), nil
}

// capped keeps the first bytes written to it and drops the rest
type capped struct {
	b    *bytes.Buffer
	most int
}

func (c *capped) Write(p []byte) (int, error) {
	c.b.Write(p[:min(len(p), max(c.most-c.b.Len(), 0))])
	return len(p), nil
}

// toolVersions is each program found by its path, with the version it says it is
var toolVersions sync.Map

// toolVersion is a program of ffmpeg's and its version, as "ffmpeg 7.1"
func toolVersion(name string) string {
	path, err := exec.LookPath(name)
	if err != nil {
		return name
	}
	if v, ok := toolVersions.Load(path); ok {
		return v.(string)
	}
	v := name
	if out, err := runTool(context.Background(), name, "-version"); err == nil {
		if f := strings.Fields(string(out)); len(f) > 2 && f[1] == "version" {
			v += " " + f[2]
		}
	}
	toolVersions.Store(path, v)
	return v
}
