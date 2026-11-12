# Rip design

Decision record and working design for the rip: the engine's estimate of a
recording in its own vocabulary, voices, patterns, a key and a tempo, that a
player can edit and the sequencer can play. [Audio library
§9](https://github.com/lixenwraith/audio/blob/main/doc/audio.md#9-ripping-a-recording) describes what runs today;
this document is where it is going and why.

## 1. Purpose

A recording comes in; what comes out is what stapes could have authored: the
tonal voices the notes were played with, the drum hits and the notes as patterns
on the sixteenth grid, the key, the chord each bar leans on, and the tempo. The
engine is the ground truth of its own vocabulary, so a rip is good when the engine
playing its output sounds like the recording, and that is the loop everything
below closes.

## 2. Stages

Stages 1 to 3, and the renders, distances and grouping the later stages call,
are the audio library's ([library §9](https://github.com/lixenwraith/audio/blob/main/doc/audio.md#9-ripping-a-recording)); stapes
joins them in its searches: the voice fit, the dictionary's matching and the
refinement.

```mermaid
flowchart LR
    A["recording"] --> B["features: log-mel frames"]
    B --> C["front end: analysis or ripmodels"]
    C --> D["decoders: tempo, beats, bars, key, hits, notes"]
    D --> E["voices: genes per note, clustered, fitted"]
    E --> F["patterns: dictionary, matching, compression"]
    F --> G["engine render"]
    G --> H["compare with the recording"]
    H --> E
```

1. **Features** ([library §9](https://github.com/lixenwraith/audio/blob/main/doc/audio.md#9-ripping-a-recording)). `MelFrames` makes the log-mel frames a model hears: the rip's own
   grid, 22.05 kHz, 93 ms windows every 11.6 ms, 229 bands from 30 Hz up, under a
   semitone apart from A3, the
   recording's peak at one. The frame model reads each band on a true logarithm, in dB
   over a floor 80 dB down less the frame's mean, and the mean as one more input:
   a frame's loudness apart from a level-free shape, the cepstrum's amplitude
   normalization, so a phrase 20 dB softer reaches it as clearly (`log1p(100 ×
   energy)`, the frames' stored form, kept 0.3% of a loud note's contrast for
   notes 18 dB down, the log 59%). The built-in analysis works from the same
   spectrogram, split into a harmonic and a percussive part by medians. Features
   are computed in Go on both sides of training, so the models see in stapes
   exactly what they saw in the trainer.
2. **Front end** (`RipFrontEnd`, [library §9](https://github.com/lixenwraith/audio/blob/main/doc/audio.md#9-ripping-a-recording)). It hears a recording into `RipFrames`: the
   strength of any onset, of each drum's, each pitch's salience, each register's
   chroma, and, from a model, the wave and voice genes the note under each frame
   is played with and how surely each pitch is struck there. Two front ends fill it: `analysis`, the package's signal
   processing, and `ripmodels`: a transformer over the mel frames for the onsets,
   the drums, the wave and voice genes and, since audio v0.11.0, the family
   playing the highest note (`RipFrames.Family`, nine families with unknown,
   which no decoder reads yet), and beside it the notes model, a cell net over
   the harmonic stack (`NotesSpec`, the trainer's PitchNet) that gives the
   pitch, voicing, strike, release and velocity heads when the root holds
   `ripnotes.bin`. The seam is the frames, so the decoders never know which
   heard.
3. **Decoders** ([library §9](https://github.com/lixenwraith/audio/blob/main/doc/audio.md#9-ripping-a-recording)). Classical, shared, cheap and explainable: tempo by
   autocorrelation under a prior, beats by dynamic programming, the bar line by
   the kick, the snare on two and four, the key's root in the bass and the
   chroma's change, the key and chords by chroma, hits by peak picking, notes by a
   Viterbi path through the salience, cut and quantized to the grid with the
   notes' median lag against the beats taken out, the recording's tuning read
   first so the pitch table sits where its notes do, a pickup bar opened before
   the first full bar when sound leads into it, the bass
   register's salience from a window four times the rip's and the rip's own
   together (the long one's semitones at 110 Hz, the short one's onsets), the
   melody register as two lines at once, a hidden path over pairs of pitches
   where each line pays its own costs of moving and of starting or ending, no
   pair a unison, a semitone or a harmonic interval apart, and the first line
   paying `cross` a frame to be the quieter, so it is the line the ear follows
   and the second the one under it, through a crossing or a rest shorter than
   changing places would cost; the second line's notes are kept above a share
   of the register's strength. The decoder follows the louder line, and the
   lead is often the softer, so the notes are parted again into two lines by
   what a line keeps, its pitch from note to note, the length of its notes,
   their strength and no two at once, and the lead is the line a rule names,
   the busier by default (`Ripper.Lead`). From a front end that hears
   each pitch struck, the melody register's notes are read from the strikes
   instead: a note starts where its pitch's strike peaks over `strike`, as hard
   as the models heard it struck, and lasts while its salience holds, until the
   models hear it let go over `release` or until it is struck again over
   `strike_again`, any number at once, so the notes a pedal leaves ringing do
   not hide the next one struck, which a path through the salience, preferring
   what sounds strongest, stays on; the lines are parted from them as before.
   A pitch let go rings on as far as this goes: while its salience holds only
   the higher bar starts it again. A new note's attack sets off strikes on the
   pitches still ringing, weaker
   ones across the register and as sure as its own a semitone or a tone away,
   so a ringing pitch is renewed only over the higher bar and by the surest
   strike within a tone. A strike starts no note when its pitch
   never sounds strongly (`strike_hold` of the reference within the shortest
   note), when a stronger strike in the register within two frames sits an
   octave, a twelfth or two octaves under it (a partial of that note), or when
   it follows the pitch's last within `strike_gap`. The bass is decoded up to A3, over
   the melody's lowest rows, which count for three quarters against the bass
   rows' own reference; a reached note the bass line does not continue, its
   nearest other bass note more than an octave away, is not the bass's, and a
   note both registers hear goes to the line it continues, the one whose
   nearest other note is nearer in pitch, the bass when they tie. The notes
   are then held to the recording (the library's accounting, [library
   §9](https://github.com/lixenwraith/audio/blob/main/doc/audio.md#9-ripping-a-recording)):
   each note's harmonics read off the frames and fitted together, one
   template a pitch and one activation a note, and the sound at its first
   partials remembered through its start, so a note whose sound the
   others account for goes, a pitch struck again under its own ring told
   from the ring by the step its memory reads, and a strike the rules
   dropped comes back where the kept notes leave its sound unexplained, by
   a score set on graded recordings. `RipParams`
   holds their thresholds as data a search tunes (`tune`).
4. **Voices.** Each note carries the genes the front end heard it played with
   (`VoiceDef.Genes`, thirty-two parameters in [0, 1] on perceptual scales, and a
   wave class); a register's notes average into one voice. A register the front
   end heard no voice for, every register under the built-in analysis, gets one
   fitted by analysis-by-synthesis (stapes' `rip`, and `fit` again with more
   generations): the rip's transcript (`Rip.Notes`) gives the register's longest
   and loudest notes, the engine renders a candidate voice at each note's pitch,
   loudness and length at the recording's tuning (`RenderNoteAt`), the render's
   mel frames are compared with the recording's around the note (`MelDistance`), and a search over the
   thirty-two genes and the wave, seeded with every registered voice and run
   under an adaptive step with its evaluations cached, closes the distance. The
   recording around a note holds the other voices too, so the fit is to the mix
   there; a trained front end narrows that. The melody register's second line
   gets a voice of its own (`Rip.UnderVoice`), fitted to its notes alone, so a
   violin under a pluck is not played through the pluck's voice. Next, notes
   cluster by their genes into as many voices as a line has. The models
   propose; the engine disposes.
5. **Patterns and the dictionary.** Notes and hits fall into bars. `rip` writes
   windows of up to four bars as patterns, the estimate heard first; `compress`
   writes the dictionary: per part (beat, melody, bass) the bars that stand for
   the others, each a pattern of one bar (`<name>_<part>_a`, `_b`, ...), and the
   song, which bar plays which at the recording's tempo, key and tuning
   (`SongDef`, a `[[song]]` in the pattern document). Matching assigns each bar to a member: today by `BarDistance`, the
   steps two bars do not share over the steps either has, a hit by drum and step
   and a note by step and pitch, an accidental keeping a note off the key; next by reconstruction, the rip of the
   member's render against the bar's.
6. **Compression.** Bars within a threshold of one another merge into one
   member: a few per cent of their steps in the notes, 40 in the beat, where a
   rip's errors are scattered hits and a drummer's change is many at once. The
   mechanical pass runs first (`Cluster`: each bar its own group, the two
   nearest groups merged by their mean distance while it holds within the
   threshold, the medoid standing for each), then a search over the assignment
   refines it: a genome of each bar's representative under
   `CategoricalPerturbator`, scored by the representatives in use, heavily by
   any bar farther from its own than the threshold and lightly by the mean
   distance, seeded with the mechanical answer and taken only when better. On
   a test recording the search rarely beats the greedy pass under this
   distance; it earns its place when the distance is reconstruction, which is
   why it is there.
7. **The loop.** The song is rendered (`RenderTimeline`) and ripped back on its
   own grid (`Ripper.Grid`: the tempo and the downbeat pinned, the decoders of
   both skipped, `Ripper.Meter` the song's), since the tempo decoder hears a
   clean render of sixteenth-dense patterns a metrical level away as readily as
   the recording (a recording's 86 bpm came back as 115) and the bar-line
   decoder a beat late when the render's downbeat carries no kick; that rip is
   compared with the recording's (`CompareRips`), and the score `compress`
   prints is how much of the rip survives as the song, drums, melody and bass
   apart: a grade of the fitted voices and the dictionary, with those decoders
   graded by `tune`.
   `refine` then moves the voices and the steps in turn, judged not by that
   rip-back, which cannot see the rip's own mistakes (a note misheard in the
   recording is misheard the same way in the render), but by `Fidelity`: the
   render and the recording heard through one front end (`Ripper.Sound`), their
   pitch salience, log-mel bands and onset strength compared bar by bar on each
   one's own beats. The voices are searched by the genetic engine; the steps
   are swept, each tried a semitone and an octave either way, the recording's
   strongest pitch at its step, a step earlier and later, longer and shorter,
   and silent, judged on the bars that play its pattern, the best move kept
   when it gains, since a move touches one note's frames in a thousand and a
   search over every step's genes at once saw nothing of it in its budget;
   then a step a line leaves empty tries that strongest pitch, the one way in
   for a note the rip missed; a round is one search and one sweep, until a
   round gains nothing. Next, the models hearing the render too, so
   its voice estimate of the render against its estimate of the recording is a
   second, cheaper distance for the voice search.

The output is a sound document of voices, a pattern document of patterns and the
song, which bar plays which at what tempo and in what key. The song is the form
the engine lacked, the conductor placing patterns by tier, not by bar; stapes
plays one through the live sequencer (`song <name> play`), each bar's patterns
scheduled to land on its bar line while the one before plays, and renders one
offline (`song <name> <file.wav>`).

## 3. Learning

- **Corpus.** The engine renders it (`corpus`): loops of the registered rhythm,
  melody and bass patterns across tempos and keys, each with its WAV, its mel
  frames and its events in frames, with the wave and genes of the voice each note
  was played with. Labels cost nothing and are exact. What it lacks, in order of
  need: a mix, a room and a codec between the render and the frames (impulse
  convolution, noise, equalisation, a low-pass), voices beyond the shipped five
  (random genes), chance steps as optional targets, and real recordings with
  hand-checked notes held out for validation, so neither a model nor a tuned set
  learns the synthesizer. The generative lead is left out: the sequencer writes
  its notes bar by bar as it plays, so no label read off the pattern holds them.
  Every event carries the family it sounds as (`families` in the manifest):
  the engine's voices by one table, a voice redrawn far from every bank voice
  unknown, NSynth's instruments by name (`sampled`), and a recording's notes
  by its list's `family` cell or, without one, each note's MIDI program, every
  part of the file included (`corpus <dir> from`).
- **Augmentation.** `corpus ... aug` puts a room and a mix behind each loop,
  drawn per loop: a gain and a swell of up to 6 dB, for half the loops a
  one-pole low-pass at 4 to 11 kHz, two equaliser bands within 6 dB from 80 Hz
  to 8 kHz, for a third a soft clip (drive 1.5 to 3.5), the saturation a mix is
  thickened with, which piles harmonics on every note and sum and difference
  tones between notes, for half a compressor, a booth's Schroeder reverb or for
  a third a hall's, and for half a noise floor 40 to 65 dB down, a loop past
  full scale turned down rather than clipped. It redraws each tonal track's
  voice near the registered one, a third of the time on another wave, in a
  third of the loops with every release but the bass's three to ten times as
  long, a pedal's ringing, all labelled as played, and renders the loop off
  A440 by up to a quarter tone either way (`SetTuning`), since recordings are;
  `gen` draws beats, melodies and bass lines from the key for three loops in
  five per part, since the bank alone repeats its few melodies and a model
  trained on it learns them, not pitch, and for three loops in five an
  accompaniment in the free slot, a broken chord in eighths or sixteenths
  changing pitch from note to note under a melody that is a slow line of longer
  notes in half the loops: a lead over an arpeggio, which the rip has to part.
  A third of the generated melodies and accompaniments play half their length
  6 to 18 dB softer, as a phrase played softly, and `codec` sends a third of
  the loops through Opus, MP3 or AAC and back. Some voices are driven hard, as a
  guitar through an amp. A generated loop leaves out its drums three times
  in ten and its bass once in seven, so a line is heard bare too. `glide`
  moves pitch as a singer or a string player does: a fifth of the generated
  notes bend into the note that follows at once, over their last 60 to 250
  ms, a seventh scoop into their pitch from a semitone or two under, and three
  in ten of a loop's oscillator voices sway with a vibrato; every note that
  moves is labelled with its cents at each frame. Each draws
  from streams of their own, so a loop's bank patterns and key are the same
  with and without them. The trainer changes a share of the windows as it
  draws them: `--channel` hears them through a small speaker, a room and a
  phone, and `--over` lays real drums under loops that have none, labelling a
  hit only where it can be heard ([Rip training
  §6](rip-training.md#6-what-may-change-a-windows-frames)).
- **Harness.** `tool/rip-train/pipeline.sh` runs the corpus, the training, the
  bench and the install with every knob an environment variable, the corpus in
  `PARTS` exports at once, each keeping the loops already on disk, and a focus
  script run before the corpus turns a run toward a kind of music (`focus/`:
  vocals as lines, plucked instruments); a training round spreads a run over
  several machines, shards from one start averaged into the next (`shard`,
  `merge`); `tool/rip-train/README.md` is the guide. A voice carries a vibrato and a vowel's formants for the vocal focus,
  neither a gene, kept by the augmentation when it draws voices near a
  registered one. The step exported is the best by `--validate`, a corpus of
  recordings none of the tests hold (`~/ripcorpus-val`: GuitarSet's player 04
  and 19 MusicNet pieces), a notes model's by its strikes' F1 there, since the
  rendered loops' held-out loss stopped predicting recordings at round 32; `--family-holdout` leaves a family out
  for the run that sets unknown's bar; and `tune ... truth <list>` searches
  the decoders' thresholds against real recordings' truths through the loaded
  model, each heard once, writing the `rip.toml` that ships beside the weights.
- **The frame model** ([library §9](https://github.com/lixenwraith/audio/blob/main/doc/audio.md#9-ripping-a-recording)). `ripmodels.FrameSpec`: 230 inputs (229 bands and the level), width 256, eight heads of 32,
  four layers, feed-forward 1024, a window of 64 frames either side, 3.3
  million weights (13.2 MB), four times the first five runs' width 128 and four
  heads, and 3.7 million (14.9 MB) with the three convolutions the rounds since
  11a put before the input layer; heads for the onset, the three drums, the
  sixty-nine pitches, voicing, the five waves, the thirty-two genes, the
  sixty-nine pitches struck, let go, and how hard each was struck, the family
  of the highest note, and whether a beat and a bar line fall on the frame,
  from which a rip reads its tempo, meter and bars where a file has both. Attention
  carries ALiBi biases, a
  slope per head on the frame distance, so the frame model has no positions to learn
  and generalises past the training window. A file may put convolutions over
  frames and bands before the input layer, each pooled over the bands
  (`transformer.Conv`), and split the layers into towers over the shared input
  layer, each computing a run of the heads (`transformer.Tower`), so the drums
  need not share the pitch's layers, and give the frame model a second input
  channel (`transformer.Config.Channels`): each band's PCEN and their mean,
  in which what a room or a microphone holds steady fades and a strike stands
  out at any level. `tool/rip-train` is its PyTorch
  twin and writes the weight file `lixenwraith/transformer` loads
  ([format](https://github.com/lixenwraith/transformer/blob/main/doc/format.md));
  the instructions are its README, and [Rip training](rip-training.md) follows
  the data byte by byte from a loop's frames to the weight file.
- **Inference** is pure Go, float32, no CGO, the same on every host to float32
  rounding. A three-minute song is 15500 frames, 26 GFLOP a layer at the
  default width: 70 seconds on one core of a 2017 laptop's i7-7700HQ, against
  20 at width 128, and the width and depth are the file's to choose. The analysis stays the
  default front end: stapes hears with the frame model when its root holds
  `ripframe.bin`.

## 4. Layout

- `lixenwraith/audio`: the rip, its parameters, the decoders, the built-in
  analysis, the features, the truth (`ExpectedRip`, `ExpectedEvents`) and the
  score (`CompareRips`), the offline renders (`RenderMusic`, `RenderTimeline`,
  `RenderNote`), the distances (`MelDistance`, `BarDistance`), the mechanical
  clustering (`Cluster`), the song (`SongDef`), a step's glide (`bend`), the
  bar phase against a score's or an annotation's downbeats (`MatchBars`,
  `ReadJAMSBeats`), `ReadMIDI` with every part's notes and programs, and the
  rip that follows a recording as it plays (`RipStream`). Imports only `toml`.
  The searches stay out of it, so it stands alone, a module of its own.
- `lixenwraith/audio/ripmodels`: the learned front end, `FrameSpec`, `NotesSpec`
  and `Hear`. Imports `audio` and `transformer`.
- `lixenwraith/transformer`: inference over frames and the weight file, a
  module of its own. Standard library only.
- `lixenwraith/genetic`: the searches, over `RipParams`, over voice genes and
  over bar-to-pattern assignments, with seeds, a schedule, a checkpoint, a
  cache and a categorical operator for them. Standard library only.
- `lixenwraith/stapes`, this module: the verbs that drive it all (`rip`, `fit`,
  `compress`, `song`, `render`, `corpus`, `tune`, `truth` with its bars and
  every-part rows), the documents the results land in, and the files overlay
  (`^O`) that loads, rips and saves them. `live` drives the live rip over a
  file; its host to come is vif's Android app, which takes `RipStream` from
  the library (vif's todo).
- `tool/rip-train`: the trainer, Python, beside the Go module.

## 5. Budgets and determinism

The analysis runs about forty-five times real time on one desktop core, the models
add seconds per minute of audio at the default width, and memory is a few floats
per frame per pitch: tens of megabytes for a song. Every render and draw is
seeded, the searches run on fixed streams, and the models are float32 arithmetic in
a fixed order, so a rip of one recording with one weight file and one parameter
set is the same rip on every host.

## 6. What `lixenwraith/genetic` gave the searches

The voice fit and the dictionary matching asked for what the parameter search
did not, and the generational engine now has it:

- assignment genomes: a `[]int` of each bar's representative under
  `CategoricalPerturbator`, which moves an element to another of its categories,
  and `UniformCombiner` over ints; a move, a swap, a split and a merge are all
  reachable by it, and the size term in the score does the merging, so the
  dedicated operators waited and were not missed;
- the fitness with a size term and a constraint is a scalarization in stapes'
  `compress`, not a `fitness` bundle: three terms, one line, and a search that
  changes its distance changes that line;
- an adaptive step: `SetSchedule` with `AdaptiveStrength`, the one-fifth rule,
  so the voice fit widens its step while it improves and narrows while it stalls;
- evaluation caching: `Memoize` wraps an evaluator with a cache by genome key,
  safe under parallel scoring, so a render is paid once per candidate;
- a checkpoint for the batch engine: `Checkpoint` and `Restore` carry the pool,
  the history, the knobs in force and the random stream's position, and a
  restored run ends where an unbroken one ends;
- seeding from several candidates: `SetSeeds` opens the first generation with
  them, every registered voice for the fit, the mechanical grouping for the
  matching.

What it does not have and may yet need: a covariance step (CMA-ES) if the voice
fit stalls on correlated genes once its distance is a model's, and a
reconstruction-scored matching that renders per candidate, where `Memoize`
and the checkpoint earn their keep.

## 7. Plan

1. Done: the analysis and the decoders; parameters as data and their search; the
   offline render, the truth and the score; the transformer, `ripmodels`, the
   corpus, the trainer and training in rounds across machines; the voice fit by
   analysis-by-synthesis; the dictionary, matching and compression; the song
   document, rendered offline, a line at a time, and conducted live; the
   augmented, detuned, saturated corpus with generated parts, a lead over an
   arpeggio; `bench`, loop by loop; the refinement loop judged by `Fidelity`
   with the voices held to the fit; the recording's tuning, a pickup bar, the
   notes' lag, accidentals; the two melody lines decoded together and parted by
   their character under a lead rule; the bass decoded to A3; a note's
   brightness; the truths: transcripts corrected by hand, rhythms
   tapped out, MIDI files, and two rips of one piece as witnesses; and the frame
   model at four times the size, its sixth run passing the engine's loops and
   losing the recordings.
2. Landed from the audit of 9 November (its measurements are in the audit
   doc, its tools under vif's `tmp/audit`): the bar line's cue that counts the
   silence before a recording (audio v0.8.9, GuitarSet's downbeats within an
   eighth of a bar 63% to 72%); the bar phase scored against a score's or a
   JAMS annotation's downbeats (`MatchBars`, `truth`'s bars row); a step's
   `bend`, played by every voice and written and read as MIDI pitch bend; the
   family of every corpus event and the frame model's family head with
   `--family-holdout`; every part of a recording's MIDI in its labels and its
   truth, each note with its program; `--validate` and the validation corpus;
   `tune ... truth`; and `RipStream`, bars frozen two behind the sound from the
   sixth bar on, `Final` the whole rip afterwards.
3. Landed from the second audit, of 10 November (its doc holds the
   measurements, vif's `tmp/audit2` its tools, the agent notes what it
   learned): `--validate` picks a notes model's step by its strikes' F1 at the
   decoder's bars; `rip` fits every line's voice, the voice a model heard its
   first seed; and `corpus` takes every word its usage names.
4. Next, from that audit and the answers to it. Five rules hold for all of
   it:
   - A number that picks anything counts a note right by its pitch and onset,
     whatever line holds it. Within lines strummed guitar read .58 for .79 and
     rounds were ranked by where they filed a note.
   - No constant is turned by hand until a set scores well. It is fitted from
     data by a stated procedure and checked on a condition left out of the
     fit, or it is read from the recording itself, which the rip may loop
     over: live the bars behind it, and the whole once it has ended.
   - A line is a voice heard, as many as the recording holds and for as long
     as each plays, never a register or a count assumed; and a voice is genes
     the engine plays, with a family's name only where one is sure.
   - What is decided of a part of a song, its tempo, meter and key, its
     voices, holds within that part and is never carried across a boundary
     into a part it has nothing to do with.
   - A corpus or a fit takes recorded sets, renders and the engine's own
     mixes, and a round's notes name every collection it took, for the
     credits. Code alone, a thread each, in parallel:
   - **Notes by pitch and onset, and the search under a guard**, landed.
     `Agreement` counts every note as one line (`All`) and `MatchNotes`
     matches a truth on the recording's own clock without a map (`timed`);
     `truth` leads with that row; `tune ... truth` scores by it as the mean
     over the conditions its list names, refuses a set that costs any
     condition more than its guard, keeps the frames it heard (`frames
     <dir>`) and starts its pool at the thresholds it is improving. It has
     not run on recordings since: the validation list wants its conditions
     first ([todo](todo.md#tune-the-rip)). Nothing it writes is installed
     before every condition has decoded under it: tuned on guitar alone it
     gave solo guitar .06 and took .02 to .04 from the pianos and
     MusicNet.
   - **Glides.** Landed: the corpus labels a moving note's cents at every
     frame and `glide` bends, scoops and sways generated notes; a cents head
     on the notes model gives each pitch's offset and the error it states for
     it; the decoder joins two cells where they name one frequency within
     those errors and keeps a step that lands. Through a small model (360
     loops, 3,000 steps) a rendered bend, scoop and short slide each came out
     as one note carrying its motion, stubs without the head, and a fall of
     three semitones was cut by a strike the notes model was sure of. A full round
     is not trained: vocadito stands at .69 under a ceiling of .77 to .90,
     and its truth holds 241 legato steps a merger by adjacency would eat.
   - **The stream read from outside, and `live`.** Landed: `RipStream` gives
     the frames heard since a frame with the spectrum they were read from
     (`Frames`) and its open bars as last laid out (`Open`); `live` drives it
     over a file and measures it against the offline rip.
   - **Each frame once.** Landed: a stream in `transformer` runs each frame
     through each layer once and gives the pass over the whole when it waits
     a model's reach, which the ear does (2.97 s for the frame model), and
     the GELU runs over a row in the kernels. Through 12a and 32a on twelve
     recordings a second of audio costs the offline rip 0.17 s of a core
     where it cost 0.46, and the stream 0.24 where it cost 1.37, the offline
     rip's note count unchanged on each. Waiting half a second instead leaves
     the pitched heads as they are and moves the frame model's, the drums by
     three tenths of their rms. So the reach is the default.
   - **The beat and the bar line heard.** The cues' rules read the bars of 37
     of 120 GuitarSet clips no round met, and of 58 with the truth's beats
     given: a guitar alone has no kick, no snare and no bass. Landed: a beat
     and a downbeat head on the frame model, which audio's decoders read in
     the cues' place where a file has both (v0.24.0), by their ranks since
     v0.24.1, which leave a clip the heads give no reading of to the cues,
     and their trainer: a rendered loop's targets from its own grid, a
     recording's from its list's `beats` column, a loss with no weight on a
     beat, and each head's F1 on the lines ([Rip training §5 and
     §8](rip-training.md#the-two-heads-on-a-small-run)). A small model on
     rendered loops hears the beat where a drum marks it and the line less:
     through v0.24.0 its heads read the bars of 56 of 160 held-out loops right
     and the same weights' cues 124. No round is trained, and no file is
     installed on its heads' word before they read more bars right than its
     cues ([todo](todo.md#teach-the-frame-model-the-beat-and-the-bar-line)).
   Then, each waiting on recordings, on a thread above or on a design agreed:
   - **The voice of every note.** Heard per pitch cell on the notes model, not
     per frame: a family, a wave and the genes of what plays that pitch,
     taught on the engine's own voices and on real notes the fit has labelled,
     so a note of an instrument with no name still has a voice the engine
     plays. `unknown` is no class: a note has no name where no family's
     posterior reaches what a family held out of training reaches. The frame
     model keeps the drums, the onsets and the beat, and is judged by what its
     raw planes add to a note's voice: its attack, its noise, the room.
     Landed: the three heads a cell, taught where one note alone sounds in
     it; `--family-holdout` a note, whose reach the weight file carries as
     the measure; audio's reading of them at each frame's twelve most salient
     pitches into every note's voice, and a line's voice as its notes' mean
     ([Rip training §5 to §10](rip-training.md#5-the-targets)). Not yet: real
     notes the fit has labelled, the frame model's planes as context, and a
     round ([todo](todo.md#the-instrument-model)).
   - **Lines by voice.** Notes gather into lines by their voices and their
     continuity, a line opening when a voice enters and closing when it
     stops: first inside the three lines a rip holds today, then the rip, the
     song and the game with as many as were heard. Interleaved lines, a solo
     cello filed on two and a guitar's notes on a bass line wait on it.
   - **The judge.** Nearly a quarter of the truth's notes are strikes over a
     half that the decoder drops; a right verdict on each of them and on each
     reported note would score .96 by pitch and onset where the rip scores .74
     (427 recordings of five collections; 32a had met thirty, vocadito's first
     clips, in its singing corpus). The accounting's evidence does not reach
     that: its logistics fitted again on those recordings, every strike over a
     half judged, score .739 on the mean of conditions against .744. A small
     network on the heads around a strike, beside that evidence, takes guitar
     from .73 to .84 with the player left out of its fit, and on a collection
     it never met is level to +.05, bar singing (up to .04 down) and a bass
     line under drums, which it keeps only when its fit is the engine's own
     mixes. So the judge is a small trained stage whose reach is its fit's
     breadth: fitted first on the notes model in use, which needs no round,
     from every recorded set with truths, renders and the engine's mixes;
     refitted after each round, reading the note's voice once notes
     carry one; and installed only when no collection left out of the fit
     scores under the installed rip by more than its spread, singing apart,
     which is reported and holds no stage back. A recording is judged in one
     pass. The decoder then says what it kept and dropped, the live view's
     last read. The stage stands since audio v0.22.0 and stapes v0.19.0, with
     no fit installed: the row and the judge's file (library §9), `rows`,
     `judge.py` and the root's `ripjudge.bin`
     ([a judge](../tool/rip-train/README.md#a-judge)).
   - **Sections.** A recording is read in parts, a boundary where tempo,
     density, level or harmony change by more than they vary inside a part;
     tempo, meter, phase and key are decided a part at a time, in the stream
     again at every bar until two decisions agree, the bars after the last
     agreed one provisional.
   - **The live rip in the hands.** stapes in vif's Android app over the
     microphone, the stack shown as it works: the spectrum, the planes the
     models are given, the heads, the judge's verdicts, the grid, and the
     bars in a compact lane that a line or a part filters.
   Put off: a second piece of music under the first, which wants the judge to
   follow instruments as it follows notes. How a round is judged from here:
   each set by pitch and onset against its own spread (.01 on the renders, the
   clean take, MusicNet and the mean, .02 on guitar, .03 on
   vocadito), a pair sharing all but the one change; the bars row; the
   strikes' F1 on a validation corpus with a condition a kind; vocadito's
   fragments, wrong cells and repeats with the legato steps kept; each
   family's recall on NSynth's held-out instruments and the rip's voice over
   the fit's distance there (2.3 now); the band recording's bass and kicks;
   and `bench`. Dropped by measurement: padding or mirroring a recording's
   edges (the strike head at a loop's first frame scores as mid-song; silence
   before it and the mirror both cost); more width (34a); soups of rounds;
   rounds of one recipe plus one augmentation judged by the mean; a step
   picked by the validation loss, most of which is a head Go never reads; a
   `rip.toml` tuned on one instrument; `strike_again` or `strike_low` moved by
   hand for a set, each measured to trade one set for another; a recording's
   thresholds searched against `Fidelity`, which puts no price on a wrong
   note (a third of a right one's worth to it) and so ranks a recording's
   decodes at chance against their truth: 54 in a hundred of the pairs .02
   apart in F1, over 91 recordings under eleven threshold sets; the
   accounting's logistics refitted on more recordings; and a second pass
   over a recording, its evidence read against its own notes, its fit bent
   to its sure verdicts or its bar set by its own odds, each within .006 of
   the single pass on the mean of conditions and trading one family for
   another.
5. Then: the weights shipped as data with the `rip.toml` they were judged
   under.

## 8. Decisions

- **The decoders stay classical.** Tempo, beats and note cutting are solved
  problems with cheap, inspectable solutions; a model earns its place at the
  perceptual front end, where hand-made features fail on real instruments.
- **Features are computed in Go for training too.** A second implementation of
  the mel frames would have to match bit for bit; the corpus carries the frames
  Go made instead.
- **Relative positions by ALiBi, windows by a band.** No learned positions, no
  limit from the training length, attention cost linear in the recording.
- **Voices as genes.** One vector serves the models' regression heads, the
  search's genome and the document, on the scales the ear hears.
- **The engine labels its own corpus.** Exact labels for free, with the
  synthesizer's domain as the cost to pay down with augmentation and held-out
  recordings.
- **The models are optional.** The analysis ships and works everywhere; a weight
  file in the root upgrades the hearing without a build.
- **Pure Go inference.** No CGO, no runtime to ship, the same path on the
  desktop, the browser and the phone.
- **The searches live in stapes.** `lixenwraith/audio` holds the primitives,
  a render, a distance, a mechanical grouping, and `lixenwraith/genetic` the
  engine; stapes joins them, so `audio` is a module of its own without
  `genetic`.
- **The song is a document.** `[[song]]` beside the patterns, names not ids, a
  tempo and a key of its own, so a ripped song is edited, saved and played like
  anything else authored, and the conductor's tiers stay the game's.
- **The score is the rip of the render.** A song is as good as the rip it rips
  back to; the same `CompareRips` grades a parameter set, a model and a
  compression, so their numbers compare.
- **The judge is the recording itself.** The rip-back is blind to the rip's
  own errors, so a search on it polishes a wrong transcript; `refine` judges a
  render by `Fidelity`, its frames against the recording's through one front
  end, so a wrong note costs what the ear hears, and the rip-back stays the
  number that compares across passes.
- **Accidentals, not a chromatic scale.** A step keeps its degree in the key
  and carries the semitones left as `acc`, so the harmony, the chord following
  and the editor's rows keep their meaning while a transcript loses no note.
- **The front end reads the tuning.** A440 is an assumption a recording need
  not share: forty cents off put every pitch between two salience rows, and no
  decoder downstream could have repaired the wobble that made.
  And the engine renders at it: a song played at A440 beside a recording forty
  cents flat sounds sharpened, a stretched string, before any note is judged.
- **Two lines are one decoder, not the louder and the rest.** The louder
  pitch of each frame is not a line: a lead and a counter line a few notes
  apart trade places wherever one is momentarily louder, and a second pass
  over what the first left finds fragments; the ninth pass assigned concurrent
  notes by pitch order, which only holds while the lead stays the upper.
  Decoded together, each line keeps its own continuity, and which is the lead
  is a cost, not a rule: the first line pays a little each frame to be the
  quieter, so it follows the louder line through a crossing and gives it up
  only over a rest or an inversion that lasts. A stream assignment after the
  fact, by pitch, timbre and level over the notes both passes had cut, was
  tried first and made the two recordings of the piece agree less: the notes
  were already cut wrong.
- **The lead is a line's character, named by a rule.** Decoded together, the
  two lines are continuous, but the decoder's first line is the louder, and
  the lead a listener hears may be the softer: a steady line of short notes
  under a counter line of held notes. So the notes are parted again by what
  each line keeps, pitch, length, strength and no two at once, which the
  decoder's loudness tie-break cannot see, and which line is
  the melody is a rule the listener can set, the busier by default, since no
  one cue holds for all music: loudness failed here, pitch order failed in
  the ninth pass. A note's strength is weighed against the register's
  reference, not raw: raw, it outweighed every other cue by a hundred times
  and the first parting followed loudness alone.
- **What plays is said a pitch, and named only where a name is sure.** A head
  a frame names one note of it, the highest, so the bass was asked on 2.6% of
  a corpus's frames and a line under the melody never; and `unknown` taught as
  a class was a third of the labels, every engine voice far from the bank. A
  head a pitch says what plays each note, a line under another as the one
  over it, and a voice of genes is what every note gets, a name being extra:
  given where its share over the note passes what the notes of a family the
  model was told no name of reach, a number a run reads off held-out notes
  and no hand sets. `unknown` is then what is left, the absence of a name.
- **Ground truth is a transcript corrected by hand; two rips are two
  witnesses.** The numbers so far grade the mix, not the melody; what the
  user hears as the lead has no number. `truth` scores a rip against notes
  given in the `notes` verb's own text, which a listener corrects by hand, by
  a time map from the longest common subsequence of the pitches in time order
  under the transposition that matches most, a note right within 0.1 s of its
  place, so a tempo that drifts or a phrase played freer, a live take against
  a studio one, does not break the match and a note far off does not count;
  `agree` holds two rips of one piece to each other the same way where no
  score is to hand, by line and with the melody register as one, since the
  two may part its lines differently.
- **A rhythm tapped out is a truth.** A listener can write a piece's
  structure down by ear, the lead's note lengths and that the second line
  runs in eighths, but not the pitches of a fast line under others. A truth
  without pitches, `unit eighth` and `(1-2-3---4-56---)x3 a-a-a-a-a-a-a`,
  is matched by when its notes start, and it answers the questions the
  renders left open: which line is the lead, how many of its notes the rip
  cuts or merges, and how far the lead rule's default is from the ear. It is
  the number to chase while the pitches stay the ear's.
- **A refined voice stays near the fit.** The song's score is of the whole
  mix, and a bright voice fills a mix better than the voice that sounds like
  the line, so `refine` drifted every voice toward a driven saw while the
  number rose: the renders sounded electronic where the fit's had sounded like
  the recording. Each voice now has a tonal floor, its distance from the
  recording's notes as the fit measures it, and the search hears no candidate
  past the floor by more than a tenth; the score picks among voices that sound
  like the notes. The sweep's proposals keep within a fifth of their track's
  nearest note for the same reason: a pitch the mix is strongest at is not
  thereby the line's.
