package stapes

// The sound's row as a spectrogram: a lane a band of what is heard, high over low, each
// cell as dark as the band is loud there, and any of them heard alone.

import (
	"fmt"
	"math"
	"slices"
	"strconv"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/terminal"
	"github.com/lixenwraith/terminal/tui"
)

// The bands lie evenly in pitch between these, in hertz, as many as the screen has rows
// for between a least and a most
const (
	lowBand, highBand     = 40.0, 16000.0
	leastBands, mostBands = 8, 36
)

// shades are what a band is drawn with, each from so many dB under the loudest of the
// sound on
var shades = [...]struct {
	db float64
	r  rune
}{{-14, '█'}, {-28, '▓'}, {-42, '▒'}, {-56, '░'}}

// spectra are the bands of what is heard at one zoom, a cell's read as it is first drawn
type spectra struct {
	of    string // what they are of: each sound heard as it was made, and how loud its lines are
	parts []spectrumPart
	loud  float64 // its loudest
	bands int
	cells map[int][]float64
}

// spectrumPart is a track of what is heard
type spectrumPart struct {
	clips []audio.Clip
	gain  float64
}

// bandEdges are the edges in hertz of band k of n, the highest first
func bandEdges(k, n int) (low, high float64) {
	at := func(i int) float64 { return lowBand * math.Pow(highBand/lowBand, float64(i)/float64(n)) }
	return at(n - 1 - k), at(n - k)
}

func hertz(f float64) string {
	if f < 1000 {
		return strconv.FormatFloat(f, 'f', 0, 64) + " Hz"
	}
	return strconv.FormatFloat(f/1000, 'f', 1, 64) + " kHz"
}

// heardKinds are the sounds of a rip the deck has made of what is heard, or would be;
// its base alone where none is
func (a *tuiApp) heardKinds(rp *ripped) []string {
	what, beside := a.ripSource(a.rv.name, a.rv.src), a.s.heard.beside
	switch {
	case rp.mixes(what) && rp.made[beside].tracks != nil:
		return []string{rp.base(), beside}
	case !rp.mixes(what) && rp.made[what].tracks != nil:
		return []string{what}
	}
	return []string{rp.base()}
}

// spectrumOf is the spectra of what is heard now, those in hand while it is the same
func (a *tuiApp) spectrumOf(rp *ripped, bands int) *spectra {
	rv := &a.rv
	of := fmt.Sprintf("%p %d %d", rp.rip, rv.zoom, bands) // whose steps the cells are of
	kinds := a.heardKinds(rp)
	for _, k := range kinds {
		m := rp.made[k]
		of += " " + k + " " + m.of
		for _, t := range m.tracks {
			if t != "" {
				of += fmt.Sprintf(" %.3g", rp.gain(t))
			}
		}
	}
	if sp := rv.bands; sp != nil && sp.of == of {
		return sp
	}
	sp := &spectra{of: of, bands: bands, cells: map[int][]float64{}, loud: 1e-3}
	for _, k := range kinds {
		m, made := rp.made[k]
		if !made { // not heard yet
			sp.parts = append(sp.parts, spectrumPart{[]audio.Clip{{Left: atDeckRate(rp.x, rp.rate), Gain: 1}}, 1})
			continue
		}
		for i, t := range m.sound.Tracks {
			gain := 1.0
			if m.tracks[i] != "" {
				gain = rp.gain(m.tracks[i])
			}
			if gain > 0 {
				sp.parts = append(sp.parts, spectrumPart{t.Clips, gain})
			}
		}
	}
	for _, l := range a.waveLanes(rp) {
		sp.loud = max(sp.loud, l.loudest())
	}
	rv.bands = sp
	return sp
}

// read is n samples of what is heard about a second, its ears as one
func (sp *spectra) read(at float64, n int) []float64 {
	out := make([]float64, n)
	from := frameAt(at) - n/2
	for _, p := range sp.parts {
		for _, c := range p.clips {
			lo, hi := max(c.At, from), min(c.At+len(c.Left), from+n)
			for i := lo; i < hi; i++ {
				v := float64(c.Left[i-c.At])
				if c.Right != nil {
					v = (v + float64(c.Right[i-c.At])) / 2
				}
				out[i-from] += v * p.gain * float64(c.Gain)
			}
		}
	}
	return out
}

// cell is each band's loudest between two seconds, over the loudest of the sound: read
// through a window no longer than it need be, so that a strike stays as short as it is
func (sp *spectra) cell(i int, t0, t1 float64) []float64 {
	if c := sp.cells[i]; c != nil {
		return c
	}
	n := 4096
	for ; n > 1024 && float64(n)/audio.AudioSampleRate > 4*(t1-t0); n /= 2 {
	}
	out := make([]float64, sp.bands)
	times := min(max(int(math.Ceil((t1-t0)*audio.AudioSampleRate/float64(n))), 1), 4)
	for k := range times {
		s := audio.Spectrum(sp.read(t0+(t1-t0)*(float64(k)+0.5)/float64(times), n))
		bin := float64(audio.AudioSampleRate) / float64(n)
		for b := range out {
			low, high := bandEdges(b, sp.bands)
			from, to := int(math.Ceil(low/bin)), int(math.Ceil(high/bin))
			if to <= from { // narrower than a bin: the one it lies in
				from = int(math.Round(math.Sqrt(low*high) / bin))
				to = from + 1
			}
			for _, v := range s[min(from, len(s)):min(to, len(s))] {
				out[b] = max(out[b], v/sp.loud)
			}
		}
	}
	if len(sp.cells) > 4096 { // of cells long gone from the screen
		clear(sp.cells)
	}
	sp.cells[i] = out
	return out
}

// bandLanes are the lanes of the spectrogram, as many as rows are left
func (a *tuiApp) bandLanes(rp *ripped, rows int) []ripLane {
	n := min(max(rows, leastBands), mostBands)
	sp := a.spectrumOf(rp, n)
	lanes := make([]ripLane, n)
	for k := range lanes {
		low, high := bandEdges(k, n)
		lanes[k] = ripLane{name: hertz(math.Sqrt(low * high)), level: true, band: [2]float64{low, high}, at: k, heat: sp}
	}
	return lanes
}

// drawBand draws a band's lane, a cell as dark as the band is loud there
func (a *tuiApp) drawBand(r tui.Region, lane *ripLane, x ripAxis, cs float64, cc int, cur bool) {
	th := &a.theme
	for i := range r.W {
		s := float64(a.rv.left+i) * cs
		ch := ' '
		if s < float64(a.rv.hi) && s+cs > float64(a.rv.lo) {
			ch = shade(lane.heat.cell(a.rv.left+i, x.at(s), x.at(s+cs))[lane.at])
		}
		bg := th.Bg
		switch {
		case a.rv.left+i == cc:
			bg = th.CursorBg
		case cur:
			bg = th.FocusBg
		}
		r.Cell(i, 0, ch, th.HintFg, bg, terminal.AttrNone)
	}
}

func shade(v float64) rune {
	db := 20 * math.Log10(max(v, 1e-6))
	for _, s := range shades {
		if db >= s.db {
			return s.r
		}
	}
	return ' '
}

// bandAt says a band and how loud it is in a cell, under the loudest of the sound
func (l *ripLane) bandAt(x ripAxis, cs float64, cell int) string {
	s := float64(cell) * cs
	v := l.heat.cell(cell, x.at(s), x.at(s+cs))[l.at]
	level := "silent"
	if v > 1e-4 {
		level = fmt.Sprintf("%.0f dB under the loudest", max(-20*math.Log10(v), 0))
	}
	return hertz(l.band[0]) + " to " + hertz(l.band[1]) + ", " + level
}

// bandKey takes z, the sound's row as a spectrogram and back, and Z, which hears the band
// the keys are on alone, another with those heard, or, on one heard, the whole again
func (a *tuiApp) bandKey(rp *ripped, r rune) {
	rv := &a.rv
	i := slices.IndexFunc(rv.rows, func(r ripRow) bool { return r.name == rowSound })
	if i < 0 {
		fmt.Fprintf(a.log, "%s is a score: it has no sound to draw\n", recordingWord(rv.name))
		return
	}
	lanes, h := rv.curLanes(), &a.s.heard
	on := rv.rowAt() == i && rv.open && rv.spectrum
	switch {
	case r == 'z':
		if rv.spectrum = !on; rv.spectrum {
			rv.row, rv.open, rv.lane, rv.midway = rowSound, true, 0, true
		} else {
			rv.lane = 0
		}
	case h.band[1] > 0 && !on:
		a.execQ("hear band off")
	case !on || rv.lane >= len(lanes):
		fmt.Fprintln(a.log, "Z hears a band of the sound alone: z draws them, and up and down go to one")
	default:
		b := lanes[rv.lane].band
		if h.band[1] > 0 && b[0] >= h.band[0]-1 && b[1] <= h.band[1]+1 {
			a.execQ("hear band off")
			return
		}
		if h.band[1] > 0 {
			b = [2]float64{min(b[0], h.band[0]), max(b[1], h.band[1])}
		}
		a.execQ(fmt.Sprintf("hear band %.0f %.0f", b[0], b[1]))
	}
}
