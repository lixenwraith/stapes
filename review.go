package stapes

import (
	"encoding/json"
	"errors"

	"github.com/lixenwraith/audio"
)

// reviewSet is a set of cuts, the review.json of a folder that holds their sounds: what
// is read of it, the rest let be
type reviewSet struct {
	Clips []reviewClip `json:"clips"`
}

// reviewClip is a cut: its sounds, one take of it each way, and its notes in its seconds
type reviewClip struct {
	Key    string        `json:"key"`
	Sounds []reviewSound `json:"sounds"`
	reviewNotes
}

// reviewSound is a sound of a cut, a file by each speed made ahead, "1" its own
type reviewSound struct {
	Src map[string]string `json:"src"`
}

// reviewNotes are a cut's notes a lane and its hits a drum
type reviewNotes struct {
	Lanes []struct {
		Name  string       `json:"name"`
		Notes []reviewNote `json:"notes"`
	} `json:"lanes"`
	Hits []struct {
		Name  string      `json:"name"`
		Marks []reviewHit `json:"marks"`
	} `json:"hits"`
}

// reviewNote is a note as a set writes it, a list: its start and end in seconds, its
// MIDI key, its strength of 100, and words
type reviewNote struct {
	start, end, strength float64
	key                  int
}

func (n *reviewNote) UnmarshalJSON(data []byte) error {
	v, err := numbersOf(data, 3)
	if err == nil {
		n.start, n.end, n.key, n.strength = v[0], v[1], int(v[2]), v[3]
	}
	return err
}

// reviewHit is a hit as a set writes it: its second, its strength of 100, and words
type reviewHit struct{ at, strength float64 }

func (h *reviewHit) UnmarshalJSON(data []byte) error {
	v, err := numbersOf(data, 1)
	if err == nil {
		h.at, h.strength = v[0], v[1]
	}
	return err
}

// numbersOf are the numbers a list opens with, least of them at the least, and a 0 for
// each it lacks after
func numbersOf(data []byte, least int) (v [4]float64, err error) {
	var list []json.RawMessage
	if err := json.Unmarshal(data, &list); err != nil {
		return v, err
	}
	n := 0
	for ; n < min(len(list), len(v)) && json.Unmarshal(list[n], &v[n]) == nil; n++ {
	}
	if n < least {
		return v, errors.New("a note is [start, end, key, strength, words], a hit [second, strength, words]")
	}
	return v, nil
}

// given is a cut's notes and hits as a file's are
func (r *reviewNotes) given() *given {
	g := &given{}
	for _, l := range r.Lanes {
		for _, n := range l.Notes {
			g.note(l.Name, n.start, n.end, n.key, n.strength/100)
		}
	}
	for _, d := range r.Hits {
		for _, h := range d.Marks {
			g.hit(d.Name, audio.RipHit{Start: h.at, Vel: h.strength / 100})
		}
	}
	return g
}
