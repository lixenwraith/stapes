package stapes

import (
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/toml"
)

// ripBundle is a root's rip.bundle.toml, the rip's files as one line, what a
// client takes in place of a file: the models in the order they load, the frame
// model first, each with its heads; the judge, with the digests of the heads its
// row reads; the hold's bars, with the notes model they were fitted through; the
// sets by kind; the read-back's table they were read with, a line a row; and the
// audio whose decoders they were read under. Each file is named in the root as
// the root names it, with its sha256.
type ripBundle struct {
	Needs  string        `toml:"needs"`
	Table  []string      `toml:"table"`
	Models []bundleModel `toml:"model"`
	Judge  *bundleJudge  `toml:"judge,omitempty"`
	Bars   *bundleBars   `toml:"bars,omitempty"`
	Set    *bundleSet    `toml:"set,omitempty"`
	Kinds  []bundleSet   `toml:"kind,omitempty"`
}

type bundleModel struct {
	File   string   `toml:"file"`
	Sha256 string   `toml:"sha256"`
	Heads  []string `toml:"heads"`
}

type bundleJudge struct {
	File        string `toml:"file"`
	Sha256      string `toml:"sha256"`
	NotesDigest string `toml:"notes_digest"`
	FrameDigest string `toml:"frame_digest"`
}

// bundleBars is the hold's bars' file, with the sha256 of the notes model's
// file they were fitted through
type bundleBars struct {
	File   string `toml:"file"`
	Sha256 string `toml:"sha256"`
	Notes  string `toml:"notes"`
}

// bundleSet is a set's file: the root's own, rip.toml, or a kind's, which Name names
type bundleSet struct {
	Name   string `toml:"name,omitempty"`
	File   string `toml:"file"`
	Sha256 string `toml:"sha256"`
}

// rootRipFiles are the files a root's rip reads by their names
func rootRipFiles() []string {
	files := []string{frameFile, oldFrameFile, notesFile, judgeFile, barsFile, ripFile}
	for _, k := range ripKinds {
		files = append(files, filepath.Base(kindFile("", k.name)))
	}
	return files
}

// count is how many files the bundle names
func (b *ripBundle) count() int {
	n := len(b.Models) + len(b.Kinds)
	if b.Judge != nil {
		n++
	}
	if b.Bars != nil {
		n++
	}
	if b.Set != nil {
		n++
	}
	return n
}

// files is the bundle's model files in root, in the order they load
func (b *ripBundle) files(root string) []string {
	out := make([]string, len(b.Models))
	for i, m := range b.Models {
		out[i] = filepath.Join(root, m.File)
	}
	return out
}

// fileSum is the sha256 of a file, in hex
func fileSum(file string) (string, error) {
	data, err := os.ReadFile(file)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:]), nil
}

// readBundle reads root's bundle and holds the root to it: an audio no newer than
// this build's, each file it names there with its sha256, the frame model first as
// ripframe.bin and each other under the name the root gives it, a kind's set one
// this stapes reads a recording as, and no other of the files a root's rip reads;
// a refusal names both audios or the file.
func readBundle(root string) (*ripBundle, error) {
	data, err := os.ReadFile(filepath.Join(root, bundleFile))
	if err != nil {
		return nil, err
	}
	doc, err := toml.ParseDocument(data)
	if err != nil {
		return nil, err
	}
	var b ripBundle
	if keys := doc.Unmapped(&b); len(keys) > 0 {
		return nil, toml.UnknownKeys(keys)
	}
	if err := doc.Decode(&b); err != nil {
		return nil, err
	}
	if newerAudio(b.Needs, builtAudio) {
		return nil, fmt.Errorf("it needs audio %s, newer than the %s this stapes was built with", b.Needs, builtAudio)
	}
	if len(b.Models) == 0 || b.Models[0].File != frameFile {
		return nil, fmt.Errorf("it names no frame model %s first", frameFile)
	}
	named := map[string]bool{}
	hold := func(file, sum, as string) error {
		if as != "" && file != as {
			return fmt.Errorf("it names %s where the root's is %s", file, as)
		}
		if file == "" || file != filepath.Base(file) || named[file] {
			return fmt.Errorf("it names %q, no file of the root's own or one named twice", file)
		}
		got, err := fileSum(filepath.Join(root, file))
		if err != nil {
			return fmt.Errorf("%s: %w", file, err)
		}
		if got != sum {
			return fmt.Errorf("%s is not the bundle's: its sha256 is %.16s, the bundle's %.16s", file, got, sum)
		}
		named[file] = true
		return nil
	}
	for _, m := range b.Models {
		if err := hold(m.File, m.Sha256, ""); err != nil {
			return nil, err
		}
	}
	if j := b.Judge; j != nil {
		if err := hold(j.File, j.Sha256, judgeFile); err != nil {
			return nil, err
		}
	}
	if h := b.Bars; h != nil {
		if err := hold(h.File, h.Sha256, barsFile); err != nil {
			return nil, err
		}
	}
	if set := b.Set; set != nil {
		if err := hold(set.File, set.Sha256, ripFile); err != nil {
			return nil, err
		}
	}
	for _, k := range b.Kinds {
		if kindNamed(k.Name).name == "" {
			var names []string
			for _, r := range ripKinds {
				names = append(names, r.name)
			}
			return nil, fmt.Errorf("it gives a set for %q, a kind this stapes reads no recording as (%s)", k.Name, strings.Join(names, ", "))
		}
		if err := hold(k.File, k.Sha256, filepath.Base(kindFile("", k.Name))); err != nil {
			return nil, err
		}
	}
	for _, f := range rootRipFiles() {
		if !named[f] && regular(filepath.Join(root, f)) != "" {
			return nil, fmt.Errorf("%s is not the bundle's: it names no such file", f)
		}
	}
	return &b, nil
}

// cmdBundle writes a root's bundle of the files its rip reads (bundleOf)
func cmdBundle(s *Session, a []string) error {
	usage := errors.New("want bundle <dir> [table <file>] [needs <version>]")
	dir, o := s.path(a[0]), bundleOptions{}
	for w := a[1:]; len(w) > 0; w = w[2:] {
		switch {
		case len(w) > 1 && w[0] == "table":
			o.table = s.path(w[1])
		case len(w) > 1 && w[0] == "needs":
			o.needs = w[1]
		default:
			return usage
		}
	}
	b, err := bundleOf(dir, o)
	if err != nil {
		return err
	}
	data, err := toml.Marshal(b)
	if err != nil {
		return err
	}
	file := filepath.Join(dir, bundleFile)
	if err := os.WriteFile(file+".part", data, 0o644); err != nil {
		return err
	}
	if err := os.Rename(file+".part", file); err != nil {
		return err
	}
	fmt.Fprintf(s.out, "wrote %s: %d file(s) as one line, %d model(s), a table of %d line(s), read under audio %s\n", file, b.count(), len(b.Models), len(b.Table), b.Needs)
	return nil
}

// bundleOptions is what the bundle verb is told: the read-back's table the files
// were read with, and the audio they were read under where not this build's
type bundleOptions struct {
	table, needs string
}

// bundleOf is the bundle of the files dir's rip reads, as a root reads them, once
// they load together: its models, each with its heads; its judge, loaded through
// them, with the digests of the heads its row reads; its bars, fitted through its
// notes model; its sets; o's table and the audio o names, or this build's
func bundleOf(dir string, o bundleOptions) (*ripBundle, error) {
	var b ripBundle
	files := []string{filepath.Join(dir, frameFile)}
	if f := regular(filepath.Join(dir, notesFile)); f != "" {
		files = append(files, f)
	}
	fe, _, _, err := loadFrontEnd(files)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", dir, err)
	}
	for i, f := range files {
		sum, err := fileSum(f)
		if err != nil {
			return nil, err
		}
		m := bundleModel{File: filepath.Base(f), Sha256: sum}
		for _, h := range fe.Models[i].Config().Outputs {
			m.Heads = append(m.Heads, h.Name)
		}
		b.Models = append(b.Models, m)
	}
	if f := regular(filepath.Join(dir, judgeFile)); f != "" {
		data, err := os.ReadFile(f)
		if err == nil {
			_, err = audio.LoadRipJudge(strings.NewReader(string(data)), fe.Weights)
		}
		if err != nil {
			return nil, fmt.Errorf("%s: %w", f, err)
		}
		sum := sha256.Sum256(data)
		b.Judge = &bundleJudge{File: judgeFile, Sha256: hex.EncodeToString(sum[:]),
			NotesDigest: fmt.Sprintf("%016x", fe.Weights.Notes), FrameDigest: fmt.Sprintf("%016x", fe.Weights.Frame)}
	}
	if f := regular(filepath.Join(dir, barsFile)); f != "" {
		_, notes, err := readBars(f)
		if err == nil && (len(files) < 2 || notes != b.Models[1].Sha256) {
			err = fmt.Errorf("fitted through the notes model %.16s, which %s does not hold", notes, dir)
		}
		if err != nil {
			return nil, fmt.Errorf("%s: %w", f, err)
		}
		sum, err := fileSum(f)
		if err != nil {
			return nil, err
		}
		b.Bars = &bundleBars{File: barsFile, Sha256: sum, Notes: notes}
	}
	set := func(name, file string) (*bundleSet, error) {
		data, err := os.ReadFile(file)
		if err != nil {
			return nil, err
		}
		if _, err := audio.LoadRipParams(data); err != nil {
			return nil, fmt.Errorf("%s: %w", file, err)
		}
		sum := sha256.Sum256(data)
		return &bundleSet{Name: name, File: filepath.Base(file), Sha256: hex.EncodeToString(sum[:])}, nil
	}
	if f := regular(filepath.Join(dir, ripFile)); f != "" {
		if b.Set, err = set("", f); err != nil {
			return nil, err
		}
	}
	for _, k := range ripKinds {
		if f := regular(kindFile(dir, k.name)); f != "" {
			s, err := set(k.name, f)
			if err != nil {
				return nil, err
			}
			b.Kinds = append(b.Kinds, *s)
		}
	}
	if o.table != "" {
		data, err := os.ReadFile(o.table)
		if err != nil {
			return nil, err
		}
		b.Table = strings.Split(strings.TrimRight(string(data), "\n"), "\n")
	}
	if b.Needs = o.needs; b.Needs == "" {
		b.Needs = builtAudio
	}
	return &b, nil
}

// builtAudio is the version of the audio this stapes was built with, "(devel)"
// where a workspace builds the audio's own tree
var builtAudio = func() string {
	if info, ok := debug.ReadBuildInfo(); ok {
		for _, m := range info.Deps {
			if m.Path == "github.com/lixenwraith/audio" {
				return m.Version
			}
		}
	}
	return "unknown"
}()

// newerAudio says whether needs is a later audio than built, as semantic versions
// are ordered: never where either is none, as a development build's "(devel)"
func newerAudio(needs, built string) bool {
	n, okN := semver(needs)
	b, okB := semver(built)
	if !okN || !okB {
		return false
	}
	if c := slices.Compare(n.release, b.release); c != 0 {
		return c > 0
	}
	if len(n.pre) == 0 || len(b.pre) == 0 { // a release follows its prereleases
		return len(n.pre) < len(b.pre)
	}
	return slices.CompareFunc(n.pre, b.pre, preField) > 0
}

// version is a semantic version's three numbers and its prerelease's fields
type version struct {
	release []uint64
	pre     []string
}

// semver reads v as vMAJOR.MINOR.PATCH, a prerelease after a hyphen and a build,
// which orders nothing, after a plus
func semver(v string) (version, bool) {
	core, ok := strings.CutPrefix(v, "v")
	core, _, _ = strings.Cut(core, "+")
	core, pre, isPre := strings.Cut(core, "-")
	var s version
	for f := range strings.SplitSeq(core, ".") {
		n, err := strconv.ParseUint(f, 10, 64)
		if err != nil {
			return s, false
		}
		s.release = append(s.release, n)
	}
	if isPre {
		s.pre = strings.Split(pre, ".")
	}
	return s, ok && len(s.release) == 3 && !slices.Contains(s.pre, "")
}

// preField orders two fields of a prerelease: numbers by value and before words,
// words by their bytes
func preField(a, b string) int {
	x, errX := strconv.ParseUint(a, 10, 64)
	y, errY := strconv.ParseUint(b, 10, 64)
	switch {
	case errX == nil && errY == nil:
		return cmp.Compare(x, y)
	case errX == nil:
		return -1
	case errY == nil:
		return 1
	}
	return strings.Compare(a, b)
}
