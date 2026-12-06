package stapes

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/lixenwraith/audio"
)

// The kinds of sound a recording is read as, each with a set of its own in the
// root where rip.<kind>.toml holds one: a mix, unless the models hear plainly one
// instrument, singing alone or a guitar alone
const (
	soundMix    = "mix"
	soundVoice  = "voice"
	soundGuitar = "guitar"
)

// ripKind is a kind of sound and how a fit and a round hold its lines: free, to
// no voice the models heard, as a singer's is none of the engine's; wave, each
// line to that wave, as fit <name> wave <wave> does, "" for the wave fitted;
// drumless, a kind no drum plays in, whose hits a sure family overruled; and
// builtIn, ripped under the built-in thresholds where the root holds no set of its
// own, as no set fitted on one instrument alone is a mix's. A kind named for one
// of audio's RipFamilies is that one instrument alone
type ripKind struct {
	name, wave              string
	free, drumless, builtIn bool
}

var ripKinds = []ripKind{{name: soundMix, builtIn: true}, {name: soundVoice, free: true, drumless: true}, {name: soundGuitar, wave: "string", drumless: true}}

// kindNamed is the kind of that name, the zero kind for none
func kindNamed(name string) ripKind {
	for _, k := range ripKinds {
		if k.name == name {
			return k
		}
	}
	return ripKind{}
}

// What kindOf reads a kind by: how sure the pitch head is of a frame for
// something to sound in it, the share of those frames the frame model's family
// head gives a family for the recording to be its own, and the hits a minute
// that are drums under a family that sure: the middle on a log scale of the most
// a recording with no drum gave and the fewest one with drums gave (16.3; 148.1)
const (
	kindSounds = 0.5
	kindShare  = 0.5
	kindDrums  = 49.1
)

// kindOf is the kind of sound a recording is, by what the models already say
// of it: r, its rip at the root's own thresholds, and f, its frames. It is one
// instrument alone where the frame model's family head gives that kind's family
// a share of kindShare of the frames something sounds in and r's hits, a strum's
// or a breath's, stay under kindDrums a minute; a mix otherwise.
func kindOf(r *audio.Rip, f *audio.RipFrames) string {
	share := familyShares(f)
	if r == nil || share == nil {
		return soundMix
	}
	for _, k := range ripKinds {
		if at := slices.Index(audio.RipFamilies[:], k.name); at >= 0 && share[at] >= kindShare {
			if len(r.Hits()) == 0 || hitsAMinute(r, f) < kindDrums {
				return k.name
			}
			break
		}
	}
	return soundMix
}

// readKind is kindOf's kind of r and f, and whether r's hits go with it: those
// a sure family overruled, a strum's or a breath's, not a drum's
func readKind(r *audio.Rip, f *audio.RipFrames) (kind string, nodrums bool) {
	kind = kindOf(r, f)
	return kind, kindNamed(kind).drumless && len(r.Hits()) > 0
}

// dropDrums leaves a rip no drums: no hit in its bars, no tone to match a kit
// to and no strike of no pitch
func dropDrums(r *audio.Rip) {
	for b := range r.Bars {
		r.Bars[b].Drums = [audio.DrumCount][]audio.Step{}
	}
	r.Tone, r.Struck = [audio.InstrClap]audio.RipTone{}, nil
}

// hitsAMinute is the hits r holds a minute of the recording f's frames span, 0
// where it has none
func hitsAMinute(r *audio.Rip, f *audio.RipFrames) float64 {
	if f == nil || len(f.Salience) == 0 {
		return 0
	}
	return float64(len(r.Hits())) / (float64(len(f.Salience)/f.Pitches().Len()) * f.Hop / 60)
}

// familyShares is the mean share the frame model's family head gives each of
// audio's RipFamilies over the frames something sounds in, those whose surest
// pitch reaches kindSounds; nil where no head says or nothing sounds
func familyShares(f *audio.RipFrames) []float64 {
	if f == nil || len(f.Family) == 0 || len(f.Salience) == 0 {
		return nil
	}
	k, pitches := len(audio.RipFamilies), f.Pitches().Len()
	share, n := make([]float64, k), 0
	for t := 0; (t+1)*k <= len(f.Family) && (t+1)*pitches <= len(f.Salience); t++ {
		if slices.Max(f.Salience[t*pitches:(t+1)*pitches]) < kindSounds {
			continue
		}
		n++
		for j, v := range f.Family[t*k : (t+1)*k] {
			share[j] += float64(v)
		}
	}
	if n == 0 {
		return nil
	}
	for j := range share {
		share[j] /= float64(n)
	}
	return share
}

// kindFile is where a root keeps kind's set, beside its rip.toml
func kindFile(root, kind string) string {
	return filepath.Join(root, strings.TrimSuffix(ripFile, ".toml")+"."+kind+".toml")
}

// kindSet is the set a recording read as kind is ripped under, and the words that
// name it: the root's rip.<kind>.toml, or where the root holds none the built-in
// thresholds for a kind that takes them; none where the root's own stays, as in a
// session that has no root
func (s *Session) kindSet(kind string) (p audio.RipParams, named string, ok bool) {
	file := filepath.Base(kindFile("", kind))
	if p, ok := s.kinds[kind]; ok {
		return p, file, true
	}
	if kindNamed(kind).builtIn && s.files.ripTarget != "" {
		return audio.DefaultRipParams(), "the built-in thresholds, as the root holds no " + file, true
	}
	return p, "", false
}

// loadKinds reads the sets a root holds for a kind of sound, each a document as
// rip.toml is; a file that does not load is named and left out
func loadKinds(root string, say func(string)) map[string]audio.RipParams {
	if root == "" {
		return nil
	}
	var kinds map[string]audio.RipParams
	for _, k := range ripKinds {
		f := kindFile(root, k.name)
		data, err := os.ReadFile(f)
		if err != nil {
			continue
		}
		p, err := audio.LoadRipParams(data)
		if err != nil {
			used := "the root's own"
			if k.builtIn {
				used = "the built-in thresholds"
			}
			say(fmt.Sprintf("rip params %s: %v (%s used for %s)", f, err, used, k.name))
			continue
		}
		if kinds == nil {
			kinds = map[string]audio.RipParams{}
		}
		kinds[k.name] = p
		say(fmt.Sprintf("rip params %s, for a recording read as %s", f, k.name))
	}
	return kinds
}
