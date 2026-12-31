package stapes

import (
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/lixenwraith/audio"
	"github.com/lixenwraith/terminal"
)

// TestASoundIsDrawnByItsBandsAndOneIsHeardAlone: z draws the sound's row as bands, dark
// where each sounds and when, and Z hears the one under the keys alone, a second with it,
// and then the whole again.
func TestASoundIsDrawnByItsBandsAndOneIsHeardAlone(t *testing.T) {
	a := newApp(t, 150, 34)
	x := make([]float64, 6*audio.AudioSampleRate)
	for i := range x { // a low note and then a high one
		hz := 110.0
		if i >= len(x)/2 {
			hz = 3520
		}
		x[i] = 0.3 * math.Sin(2*math.Pi*hz*float64(i)/audio.AudioSampleRate)
	}
	rp := &ripped{rip: synthRip(2, []string{"melody"}), x: x, rate: audio.AudioSampleRate, channels: 1, file: "two.wav"}
	a.s.rips["two"] = rp
	a.openRip("two")
	a.render()
	typeIn(a, "z")
	lanes := a.rv.curLanes()
	if len(lanes) < leastBands || a.rv.lane != len(lanes)/2 {
		t.Fatalf("z opens %d bands on the %dth", len(lanes), a.rv.lane+1)
	}
	holds := func(hz float64) int {
		return slices.IndexFunc(lanes, func(l ripLane) bool { return hz >= l.band[0] && hz < l.band[1] })
	}
	low, high := holds(110), holds(3520)
	x0 := axisOf(rp.rip)
	cs := a.rv.cellSteps(rp.rip.Meter)
	d := a.rv.drawn
	drawn := func(lane int, sec float64) rune {
		for i, l := range d.lines {
			if l.lane == lane {
				return a.cells[(d.y+i)*a.w+d.x+cellOf(x0.step(sec), cs)-a.rv.left].Rune
			}
		}
		return 0
	}
	for _, c := range []struct {
		lane int
		sec  float64
		want rune
	}{{low, 1.5, '█'}, {high, 1.5, ' '}, {low, 4.5, ' '}, {high, 4.5, '█'}} {
		if got := drawn(c.lane, c.sec); got != c.want {
			t.Errorf("%s at %.1f s is drawn %q, not %q:\n%s", lanes[c.lane].name, c.sec, got, c.want, screenOf(a))
		}
	}
	a.rv.lane, a.rv.at = high, x0.step(4.5)
	a.render()
	if u := a.rv.under(x0, cs); !strings.HasPrefix(u, hertz(lanes[high].band[0])+" to "+hertz(lanes[high].band[1])+", ") || !strings.HasSuffix(u, " dB under the loudest") {
		t.Errorf("under the cursor is %q", u)
	}
	typeIn(a, "Z")
	if b := a.s.heard.band; math.Abs(b[0]-lanes[high].band[0]) > 1 || math.Abs(b[1]-lanes[high].band[1]) > 1 {
		t.Errorf("Z hears %v, and the band is %v", b, lanes[high].band)
	}
	press(a, terminal.KeyDown, 0)
	typeIn(a, "Z")
	if b := a.s.heard.band; math.Abs(b[0]-lanes[high+1].band[0]) > 1 || math.Abs(b[1]-lanes[high].band[1]) > 1 {
		t.Errorf("and with the one under it %v", b)
	}
	if n := strings.Count(screenOf(a), "●"); n != 3 { // the row of rips has one
		t.Errorf("%d bands are marked as heard", n-1)
	}
	typeIn(a, "Z")
	if a.s.heard.band != ([2]float64{}) {
		t.Errorf("Z on one of them leaves %v", a.s.heard.band)
	}
	typeIn(a, "z")
	if l := a.rv.curLanes(); len(l) != 1 || l[0].wave == nil {
		t.Errorf("z again draws %d lanes", len(l))
	}
	for _, bad := range []string{"hear band 200", "hear band 400 200", "hear band 20 99999", "hear band low high"} {
		if err := Execute(a.s, bad); err == nil {
			t.Errorf("%q is taken", bad)
		}
	}
}
