# rip-lab

What stands between a recorded set and the trainer: the tools that fetch a set
and look at it, write its labels and its `corpus ... from` list, and check both.
They are kept here so that every thread reads one copy. Python 3 with numpy
(the trainer's `.venv` has it), outside the Go module but for `labels/lines`,
the engine's line renderer; `make test-py` runs their tests with the trainer's.
[Rip training](../../doc/rip-training.md) says what a list and its labels are to
`corpus`; [the sets' issues](../../doc/set-issues.md) is what these tools found
wrong in the sets' own files.

- `datasets/`: a set fetched and looked at.
- `labels/`: a set's labels and list, a loose label's starts put on their sound,
  and the known lines a label procedure is fitted and checked on.
- `audit/`: checks written apart from `labels/`, sharing no code with it, and
  the counts and the listening pages of a corpus
  ([its README](audit/README.md)).
- `readings/`: a mixes list's readings set beside each other, by the table's
  rows (`tool/rip-train/table.py`), whatever company the list holds.

## The order

1. A set lands under one folder (`datasets/fetch.sh` fetches NSynth and E-GMD, its audio by
   `datasets/egmd/batches.tsv`, which the tree does not hold) and is looked at before anything is read from it:
   `datasets/wavscan.py <set> datasets/logs/<set>-wavscan.tsv`, that folder made first.
2. GuitarSet: `labels/guitar.py <out dir>`, then `audit/guitarcount.py <out
   dir>/guitar-list.csv`. Its pickup, for a list of takes and their labels:
   `labels/pickup.py sum <out dir> <takes list>`, then `corpus <dir> from <out
   dir>/pickup-list.csv`, with `drive` for its pickup driven, and `labels/pickup.py
   takes <dir> <out dir>` for a corpus that wrote its WAVs, as mixes' takes.
3. VocalSet:
   - the known takes, three draws, each read by `audit/linescheck.py`: `go
     build -o <bin> ./tool/rip-lab/labels/lines`, then with `ENGINELINES=<bin>`,
     `labels/lines.py <truth root>/engine-shapes-fit 5 480 fit`,
     `.../engine-shapes-check 6 240 fit` and `.../engine-shapes-out 7 240 out`;
   - `labels/placefit.py <truth root> write`, which writes `labels/place.json`;
   - `labels/label.py <out dir>`, then `labels/placed.py <out dir>` and
     `audit/vocalcheck.py <out dir>/vocal-list.csv`;
   - once its corpora are made, and again after any `corpus ... from` into
     one, which writes its `corpus.json` afresh, `labels/placefit.py <truth
     root> reach <corpus dir>...`, which writes each one's reach: the trainer
     refuses a corpus of placed starts without one.
4. E-GMD: `datasets/egmd.py list <e-gmd-v1.0.0> train <hours>
   <e-gmd-v1.0.0>/egmd-train.csv`, and `... test all <e-gmd-v1.0.0>/egmd-test.csv`
   for the split held out, a corpus each.
5. NSynth: `datasets/nsynth_families.py <nsynth-train>/audio <notes dir> 1
   bass=all ... vocal=all`, every family, the folder a generated corpus's
   `sampled` names ([the round's corpora](../rip-train/README.md#the-rounds-corpora)).
6. MusicNet's test split and vocadito, which only measure:
   `labels/measured.py <out dir>` writes their truth lists and labels
   (`MUSICNET`, `VOCADITO`), read by `tune ... truth` and by `mixes.py lists`
   as a voice; no fit or training names them.
7. A corpus, from a list or from the generator, is counted before it trains
   (`audit/corpuscount.py`), a rendered one read against its sound
   (`audit/corpusheard.py`), and heard on `audit/loop_sheet.py`'s page, or
   `audit/from_sheet.py`'s where it is made from recordings.

A set whose labels name the right notes loosely in time, as an aligned score's do, has each note's start put on its
sound by `labels/starts.py`, called by the script that reads the set, before its list is written.

A tool writes only where its arguments say. The sets' folders come from the environment, each with the default of the
machine the labels were made on: `VOCALSET`, `GUITARSET`, `MUSICNET` and `VOCADITO`. A rendered take's sound follows
the engine the renderer is built on, so a fit is run on the draws its own build rendered.

## What a label is refused for

A label that is doubtful is left out and counted by its reason, never mended by
hand: a first training wants few wrong labels more than it wants hours.

- GuitarSet: a note outside the piano's 88 keys.
- VocalSet: the excerpts and five techniques, which have no sheet to place; a
  recording that holds another's bytes; a take the placing's test refuses. Two
  of the test's bounds are ruled stricter than the fit took them, in
  `place.RULED`: a silence over 0.3 s inside a note, and a note under a third
  of the take's median note.
- E-GMD: nothing by the list; `corpus <dir> from` leaves out a recording whose
  hits it cannot put on their sound, by its reason, in the corpus's `skip.txt`
  ([Rip training §3](../../doc/rip-training.md#a-recordings-lag)), and a hit
  that draws no sound out of its label, by its reason and key, in the label's
  `left` and the corpus's `left.tsv`
  ([§3](../../doc/rip-training.md#a-hit-that-draws-no-sound)).
- As ruled, of 2,978 takes tried 2,532 are listed, 26,142 notes in 5.73 hours:
  241 are refused for a note off its key, 111 for a squeezed note, 50 for a
  note under three frames and 44 for a silence inside a note.

A placed start is an aligned score's, not a label to the frame, and the list says so
(`starts` `placed`): on the check draws about 0.82 to 0.84 of starts lie within 50
ms of the truth and 0.97 within 100 ms. A semitone sung narrow and a wide vibrato
are where the starts are loosest. The trainer asks the onset head for a rise within
a start's reach, which `placefit.py ... reach` measures, and the strike head for one
at its pitch.

## The tools

Each file's own header is five lines; what it does at length is here, but for `datasets/fetch.sh` and
`labels/measured.py`, whose headers hold it.

### labels/label.py

```
label.py <out dir>: VocalSet's singing as MIDI files, pitch tracks and a list for `corpus <dir> from <out
dir>/vocal-list.csv`, its test singers held out. A take's notes are its exercise's, as the set's sheet writes them
(an arpeggio's seven, a scale's seventeen, three long tones), placed on its sound by place.py: the key the singer
took, and where each note begins and ends. A take the placing refuses (it is not its exercise, or cannot be told to
be) is left out and counted by what it was refused for; so are the excerpts, which have no shape here yet, the
techniques in SKIP, and a recording that holds another's bytes (the set has a few twice; the copy of the longer name
goes). Each listed take's pitch, frame by frame, is written as a CSV of seconds and Hz (0 where nothing is voiced)
that the list names in `pitch`, so `corpus ... from` gives every note its cents and a slide or a vibrato is a note's
bend and no note. It is the pitch as the placing holds it: where place.py's `fold` is on, a frame the period's
measure read an octave from its note is written at the note's octave, which the sheet gives.
Writes only under <out dir>: the list's paths are relative to it, as `corpus ... from` reads them.
Every recording of the set is a voice, so the list gives each `voice` as its family: with none, a note whose MIDI
file sets no program is asked no name. The set states no velocity: every note is written at 80, which says nothing,
so the list's `velocity` cell is `measured` (stapes v0.37.0, doc/rip-training.md, "A recording's velocities"): a
corpus made from it gives each note the velocity heard in its take, -1 where it cannot be told, against a unit its
singer's takes share, the singer named in `unit`. A take's starts are placed, not heard struck, and its `starts` cell
says `placed`, so its notes ask the onset head, and the strike head at their pitch, a rise within the corpus's reach.
A recording's duration is its WAV header's. The placing's bounds are place.py's, printed first; vocal-placed.tsv has
a row a take: its exercise, technique, tonic, standard in cents, whether it is listed or why not, and the voiced
frames the fold moved an octave. vocadito is not here: it measures at most (stapes' AGENTS, Data), from its own
annotations.
```

### labels/place.py

```
place.py: the notes of a take of one of VocalSet's exercises, placed on its sound; imported by label.py and fitted
by placefit.py. The set's sheet says what an arpeggio, a scale and a long-tones take sing (shapes.py holds the steps),
so a take's notes are not read from its pitch: the sound gives the key the singer took, where each note begins and
ends, and whether the take is its exercise at all, chosen after labels cut from the pitch alone were heard.
  The placing. Each frame's pitch (vocal.frames) and whether it is voiced; the pitch's center, the median of the
  voiced frames within `smooth` seconds about each one in its own run of sound (half the take's mean note at most),
  which is a vibrato's middle and leaves a slide a slide; the take's own grid, the circular mean of its voiced
  frames' distance from A440's keys; a path over the voiced frames through the exercise's notes in order, each
  frame's center paying its distance from its note's key, 3 semitones at most, for every tonic, the cheapest kept.
  Then the take's standard is read again as the median distance of its frames from the keys they were given and
  brought within half a semitone by moving the tonic, so a label's key is the take's own grid's, within 50 cents
  of A440's as a rendered loop's is. A note runs from its first to its last voiced frame within `reach` of its
  key, so a breath beside it is no part of it; nor, with `stub`, is sound at its edge of under `stub` seconds that
  a silence longer than itself parts from the rest (a frame or two of a breath read as a pitch, which would
  otherwise have the take refused for a silence inside a note; the silence is frames with no pitch, and sound off
  the note's key is none). A note that follows another starts where the center arrives within
  `arrive` of where the note settles, or within `arrive_share` of the step into it where that is nearer, so a
  slide is the note before's; where it settles is its key, or with `settle` where its own frames do (`settled`:
  the median of the half of them that moves least), since a singer's note sits a little off its key and a start
  that waits for the key may wait too long. A note after silence starts with its first sound.
  With `split`, a step of `split` semitones or fewer is cut another way: where
  the two notes' joint span parts into two levels with the least spread, the second level on the side the step
  says (`cut`), with a straight slide of up to `ramp` seconds between the levels, the second note starting where
  the slide ends (two bare levels part in the middle of a slide, which is early by half of it). A semitone sung
  narrow never arrives within a share of the step from its key, and the path, which
  measures from the keys, then gives one note of the pair twice its length and the other a sliver: on VocalSet's
  slow scales the longer note of a semitone pair is twice the shorter or more in 14.5% of pairs, of a tone pair
  in 5.5%.
  With `fold`, a frame read one octave over or under its note's key is that note's frame all the same, paying
  `fold` of a semitone more than one read on it, and is moved onto its key in the pitch as placed: on a loud low
  note whose second harmonic stands 11 to 17 dB over its first a period's measure reads the octave over, a whole
  note long (289 such notes in the takes of VocalSet first refused for a note off its key, nearly all of them
  men's, measured 15 November 2026), and the sheet says which octave is sung. One octave and no more: a breath
  after a take's end is read two and three octaves up, and is no part of its last note.
  The test, what a take is refused for: a note under three frames; a note that settles more than `near` semitones
  from its key (`settled`, so that the slide a short note ends in does not count against it); a silence longer
  than `gap` seconds inside a note (a restart, a bar sung twice); more than
  `stray` of its voiced frames further than `far` from their note's key (sound that is not its notes); a note
  shorter than `even` of the take's median note, each taken against the length the sheet gives it (a note that was
  not sung, made of a slide's frames).
Every bound is in TRIED as it was first tried; place.json beside this file, when placefit.py has written it,
replaces them, and RULED, the bounds settled by hand, is laid over that. A note sung most of a semitone off is still the note meant and has to pass; a take with a note
missing, a wrong note, a bar sung twice or a restart has not.
```

### labels/placefit.py

```
placefit.py <truth root> [write]: place.py's bounds fitted on known takes of VocalSet's exercises and checked on
takes the fit did not see. <truth root> holds lines.py's three draws: engine-shapes-fit (the fit's),
engine-shapes-check (the same voices under another seed) and engine-shapes-out (a wave no fit take has). Six in ten
takes are right, some with one note sung most of a semitone off; the rest have a note missing, a wrong note, the bar
sung twice or a restart. Two fits, each from the bounds as first tried (place.TRIED), a bound at a time over its
grid, the best value taken only if its gain's 2.5th percentile over a thousand redraws of the takes is above
nothing (of values that score alike the middle one, which sits furthest from where the score falls off on either
side), passes, three at most, until one takes nothing:
  1. the placing (the low-pass, the periodicity bound, the seconds the pitch's center is taken over, what a frame
     read an octave from its note pays, how far from its key a note's own sound reaches, whether a note's start
     waits for its key or for where the note settles, how near the pitch has to have come, and the steps cut
     where two notes' own levels part instead), on the right
     takes: the mean of the sounding time given the right key (50 ms from a note's ends left out) and of the notes
     whose start is within 50 ms of the true one;
  2. the test (how far from its key a note may settle, the scrap of sound a silence may part from a note without
     being its own, then the silence inside a note, which is judged on notes with their scraps off; the stray
     frames, the shortest note against the others), on every take: the mean of the right takes that pass and the
     wrong takes refused.
A take tuned within 5 cents of half a semitone off is either key's, no standard being read from a take's sound more
nearly than that, so its notes may come out a key over or under as one.
Then both sets of bounds on the check seed and on the voices left out: the right takes that pass, those with a
note sung off among them, the wrong takes refused by kind, and on the takes that pass the keys and the starts a
label would hold; and of every two joined neighbors of those takes, by the step between them, how often one is
placed at twice the other's length or more, which the truth never is (a note of a slow take is a step in four
longer or shorter at most). With `write` the fitted bounds go to place.json beside place.py, which then reads them.

placefit.py <truth root> reach <corpus dir>...: a placed start's reach, how far its known start may lie from it: the
REACH (0.95) quantile of how far each start of the right takes that pass, on the three draws, placed under place.py's
bounds as a label is, sits from its known start, in frames rounded up. Each corpus.json named gets it as `reach`, and
the line says how many placed starts the corpus holds and how many stretches they make, those that touch being one.
```

### labels/placed.py

```
placed.py <labels dir>: VocalSet's placed labels read back from what label.py wrote there (vocal-placed.tsv, the
list, each listed take's MIDI file and pitch track); no sound is read. Run after every run of label.py: it says what
the placing's own test cannot, since it holds every take at once.
  1. By exercise and technique: the takes tried, listed, and refused by what for.
  2. The tonic against the take's name. The set names the key of its fast and slow takes (`_c_` or `_f_`), and a
     singer may be a little off it, so: the takes whose tonic is the named key, a semitone from it, and elsewhere,
     listed and refused apart. `elsewhere` in a listed take is a placing on the wrong notes or a singer who moved the
     bar; either way it is named below the table.
  3. Every note of a listed take against the take's own pitch track: the share that settles within a quarter and
     within half a semitone of its key (the take's standard taken off; where a note settles is the median of the
     half of its frames, one after another, that moves least, as place.py's test reads it), the mean share of a
     note's voiced frames within half a semitone of its key, and the share of notes under half and under a quarter
     of the take's median note (a note the singer left out is placed in a slide, and is short).
  4. By the note's place in the bar, fast and slow takes apart: the median of the notes' median pitch less their
     key, in cents. A note holds the slide out of it, the next starting where the pitch arrives (the engine's
     notes do the same, and a label made here has to mean what a rendered loop's means), so a note's median leans
     to the next note: sharp on the way up, flat on the way down, most on a fast take, where a note is mostly
     slide. A lean well past a third of a semitone is starts placed late.
  5. By singer: the takes listed of those tried.
  6. The fold: the listed takes that hold frames moved an octave onto their note, women's and men's, and those in
     which a tenth of the voiced frames or more were (a whole note or more read an octave off).
  7. Of every two neighbors of a listed take with no silence between, by the step between them: how often one is
     twice the other's length or more (a scale's last note taken at half its length, the sheet writing it a
     quarter). A boundary lost between two notes a semitone apart shows here before it squeezes a note to a sliver.
```

### labels/starts.py

```
starts.py: each labeled note's start put on the sound of its own key, or left where it is and said so, for a set whose
labels name the right notes loosely in time. It reads the recording and the labels and no model: place(x, notes, fam)
takes the recording as one channel at 22,050 Hz, the notes as rows (line, start s, end s, key, velocity) and a name a
line (piano, guitar, bass, strings, winds, voice, ...), and gives a Placed: each note's start, what was done with it
(`moved`; `kept`, its sound agrees with the label; `left`, it cannot be told), why it was left, and the figures it went
by. ends(start, notes, fam) gives the ends that go with them. No note is added or taken away, no key is changed, and a
note not moved keeps its label.
  What is read. A note's first 16 partials every 5.8 ms, each in the shortest of three windows (23, 46 and 93 ms) that
  keeps it from every other labeled note's: its level over the 24 dB under its own top, over the 8 dB under it, and how
  far it stands over the spectrum right beside it (a drum lifts both, a note its partial alone). A partial shared with
  another note is not read where that note starts, and counts less while it sounds. The same is read at up to five keys
  nearby that nobody plays then: the control.
  What it makes of it. A short filter over time a reading turns them into a log chance that the note starts there, by
  whether it is bowed, blown or sung or else struck, and whether its key is struck afresh or while it still sounds:
  starts.json, set on 12,900 notes of recordings whose labels are exact.
  How it decides.
  1. The lag all notes share is followed through the recording (`lagpath`): a label late as a whole, or at another speed.
  2. How far about that lag this recording's notes stray, and each line's, is learned from the notes (`stray`).
  3. Notes of one key keep their order (`chains`), and notes that start together speak for each other (`together`).
  4. A line may mark its starts some 20 ms before or after its sound rises, all alike: its own way is read from its
     surely placed notes and kept (`ownway`).
  5. A note moves where nearly all the chance lies about one place (`SURE`, `NEAR`) over 20 ms from its label (`DEAD`),
     its own sound says so (`OWN`), and its partials stand clear there where the control's do not (`STAND`, `CONTROL`).
  6. Far strays are rare, so the chance of one is low even where its sound is plain: a note left so moves too where its
     own sound denies its label and points, with the others' help and without, to one other place (`second`). It may
     pass its neighbor in the line, and no note comes onto a strike of its own key (`orderly`).
What it brings, on labels known exact put out of place, 11,677 notes of eleven kinds of music, none a recording the
filters were set on: loose by 40 ms each, 0.53 lie within 29 ms as written and 0.71 as placed, and of those it moves
0.88 do; of labels left right it moves 9 in 100, 1 by over 58 ms. Of MusicNet's own labels of 15 string quartets it
moved 7,859 starts, and 0.88 of them came within 29 ms of where MusicNetEM's makers, by another way, have them: 0.18
before. What it does not: it leaves half to two thirds of the notes among several players and four in five under a
band; it calls 6 in 100 right that are written on a neighbor's start; it finds no end and no missing note. So what it
mended is heard before it trains.
Its matrices are small: OMP_NUM_THREADS=1, and recordings side by side.
```

### labels/shapes.py

```
The notes VocalSet's sheet gives each exercise (SHAPE, the steps in semitones from one to the next), which place.py
places on a take's sound and lines.py sings. The set's own sheet (DataSetVocalises.pdf, in its archive) gives what every
take sings: an arpeggio is a bar of seven notes (the tonic, third, fifth, octave and back down), a scale a bar of
seventeen (a major scale up a ninth and back), each on C or on F as the take's name says, and a long-tones take three
whole notes (C4, C5, F5). A singer may move the key, so what is placed is the steps between the notes. An excerpt is no
exercise and has no shape.
```

### labels/vocal.py

```
A solo voice's frames, which place.py places notes on, placefit.py fits by and datasets/vocalsing.py measures: each
one's pitch by YIN, its periodicity (the difference function at the lag taken) and its level, at its window's center.
`frames` takes the corner in Hz of a low-pass before the periodicity measure (place.py's `lp`), 0 for none; the level
is read unfiltered. A frame is voiced where its periodicity is under place.py's `ap_max` and its level within `top`.
HAND holds the two bounds set by hand:
  dip       how low the difference function has to dip for a lag to be taken as the period
  top       the level gate: a frame is voiced within this many dB of the recording's loudest
```

### labels/lines.py

```
lines.py <out dir> <seed> <count> <fit|out> | lines.py <out dir> verify: takes sung by one voice whose notes are known,
laid so that a label procedure can be scored where the answer is known (placefit.py). Each is a take of one of VocalSet's
exercises as its sheet writes them (an arpeggio's seven notes, a scale's seventeen, three long tones; fast takes 0.12 to
0.24 s a note and half of them detached, slow ones 0.35 to 1.2 s, long tones 2 to 5 s with breaths between), on a
sixteenth-step grid at a drawn tempo, each note's velocity drawn over 6 dB, at a tuning of its own: up to 50 cents either
way of A440 and one in eight at exactly 50, as a singer with no accompaniment keeps a pitch standard of their own. A
take's keys are its written ones, as a rendered loop's label keeps them (rip training, `tuning`).
The voice is the engine's, drawn by the seed (a saw or a square through a vowel's formants or none, with or without
vibrato, its envelope and a low-pass drawn) and rendered by labels/lines (ENGINELINES names its binary), with a slide into
the next note at the end of seven in ten of the notes another follows (0.03 to 0.25 s long) and a scoop from below into
half of the notes that follow silence, since a slide between two held notes is no note, as heard on VocalSet's labels.
Known: every note's start, end and key, its bend, the voice's vibrato. Half the takes get a ring, the
band from 1.5 to 4 kHz raised by 10 to 35 dB: the takes of VocalSet a period's measure loses hold 0.75 to 0.83 of their
energy there under a vibrato of 80 to 146 cents either way on low notes, and a take needs both for that measure to break
on it (measured 15 November 2026; the engine's vibrato stops at 100 cents). `fit` voices are saws, `out` voices squares, a
wave no fit hears. A voice sings one note at a time, so these voices let go in 0.01 to 0.04 s and slide into short notes
too.
Six in ten are right, and of those three in ten have one note sung 0.5 to 0.9 of a semitone off its key, which
is still the note meant by ear; one in ten each has a note missing, the bar sung twice, a restart after
two to four notes, or a wrong note two to four semitones from the one written. A wrong take's truth is what is
sung; lines.tsv says its exercise and what is wrong.
A take is sung as a singer sings, which the engine's notes are not: each note sits its own distance off its
key, a draw about nothing whose spread is the take's own, from 0.07 to 0.40 of a semitone (what the takes of
VocalSet hold between their twentieth and their last twentieth, measured 15 November 2026 on the settled
middle of the notes of its slow takes), and a slide ends on the pitch the next note is sung at; three in
twenty takes carry a vibrato of 100 to 170 cents either way at 4.3 to 7.7 Hz in place of the engine's, which
stops at 100 (a tenth of VocalSet's takes are wider than that, the widest 170 to 180); the notes of a slow take are
not all one length (a boundary a step early or late); and a quarter of the takes have a chest's resonance, a
peak of 14 to 28 dB a tenth to a quarter of an octave wide somewhere from 330 to 1050 Hz, so that a note whose
second harmonic falls on it holds that harmonic far over its first, as the loud low notes of VocalSet do that a
period's measure reads an octave over (their second harmonic 11 to 17 dB over the first and 13 to 23 over the
third, twice their pitch from 330 to 1050 Hz). The sound is the engine's line played a little faster
or slower sample by sample (`warp`), so one render holds all of it; a truth row gives each note's start and end
in the sound as written and `off`, the semitones it is sung off its key. A take's standard is the tuning
drawn: its notes' offsets are centered on nothing by their lengths.
A take gets what a recording has beside its notes: a breath of noise in half the longer rests, a burst of high noise
before three in ten of the notes that start from silence, and a peak drawn from VocalSet's own peaks
(datasets/logs/vocalset-wavscan.tsv), written as 16 bits. It is <name>.wav (44.1 kHz mono) and <name>.tsv, its truth: a
row a note (start, end, key, velocity, scoop, bend, where the bend starts, the semitones it is sung off its key) and a row
a noise. lines.tsv lists the takes. A take is no singer's phrase: the engine has no consonants, breaths or words but the
noise laid here.
```

### labels/guitar.py

```
guitar.py <out dir>: GuitarSet's notes as MIDI files and a list for `corpus <dir> from <out dir>/guitar-list.csv`, read
from the set's own JAMS files alone (GUITARSET's annotation) beside its microphone recordings (audio).
A note is one `note_midi` observation of one of the six strings. It starts at the observation's time and ends at its time
plus its duration, in the recording's own seconds; where the same string's next note of the same key starts before that,
it ends there, since a MIDI note-off names no note. Its key is its pitch rounded to the nearest semitone, a half up.
Notes kept are the piano's 88 keys (MIDI 21 to 108); one outside is left out and counted. The set states no velocity:
every note is written at 80, which says nothing, so the list's `velocity` cell is `measured` (stapes v0.37.0,
doc/rip-training.md, "A recording's velocities"): a corpus made from it gives each note the velocity heard in its
recording, against the recording's own unit, -1 where the strings sounding with it hide it.
A MIDI file is one track at 120 bpm with 22,050 ticks a quarter, a tick a sample at 44,100 Hz, a string a channel, so
two strings on one pitch stay two notes. The list gives each recording its JAMS file as `pitch` and as `beats` (stapes
reads each string's pitch_contour and the beat_position from it), `guitar` as its family, its split by its player,
the first two characters of its name: 00 to 03 train, 04 val, 05 test, and as `strings` its debleeded hexaphonic file,
`audio/hex/<name>_hex_cln.wav` from the set's audio_hex-pickup_debleeded.zip, where it is unpacked and a pitch track is
named: stapes ends each note where its string stops sounding it (doc/rip-training.md, "A recording's strings").
Writes only under <out dir>: the list's paths are relative to it, as `corpus ... from` reads them.
```

### labels/pickup.py

```
pickup.py sum <out dir> <takes list> | pickup.py takes <corpus dir> <out dir>: GuitarSet's hexaphonic pickup as a second
recording of each microphone take (GUITARSET's audio_hex-pickup_debleeded.zip, read as it is, nothing unpacked).
  sum    for each take of the list (a line `wav<TAB>label[<TAB>...]` as mixes.py reads it, the wav one of the set's
         <name>_mic.wav): its six strings summed, cut to the microphone's samples (the archive holds them or one fewer,
         the one missing a zero), written at a peak of 0.9 since six strings at once pass full scale, as
         <name>_pickup.wav; the take's label as a MIDI file and a JAMS file, as mixes.py writes a mix's, so `corpus <dir>
         from <out dir>/pickup-list.csv` labels the pickup as the take: its notes' starts, ends, keys and cents over
         their own frames, its beats, and no velocity, the microphone's level not being the pickup's; takes.tsv, the
         list's lines with the pickup in the microphone's place and the take's own label, for mixes.py's `--sound
         pickup=`; pickup.tsv, each take's samples and the gain it was written at.
  takes  a corpus made from <out dir>/pickup-list.csv through a word that writes its WAVs (drive, aug) as takes, in
         <out dir>/takes.tsv's order, each its loop's WAV and label beside the take's columns, for `--sound driven=`:
         <corpus dir>/takes.tsv. A take with no loop or no WAV stops it.
The microphone hears a take a median 1.6 ms after its pickup, on the same clock (doc/rip-training.md, "A recording's drive
and room"). Writes only under <out dir>, and takes only <corpus dir>/takes.tsv.
```

### readings/

A reading is the folder `pipeline.sh readback` leaves for a mixes list (its
`fit/lists/mixes.tsv` and `fit/logs/mixes-*.log`), beside its list's other
readings. Each tool reads the table's rows from `tool/rip-train/table.py` of the
checkout it is in, or of `STAPES=<checkout>`; `python3 -m unittest discover
tool/rip-lab/readings` runs them on readings their test makes.

- **`paired.py <reading A> <reading B>`**: each row's figure under both, their
  difference and half the 95% range of it over the same recordings drawn again
  together 2,000 times, said `rose` or `fell` where over twice that. Two
  readings of the same takes share most of a figure's spread, so their
  difference is known far closer than either figure. A row whose kind of line
  one reading's log prints nowhere (a count by drum, the notes found by
  loudness) has no figure under it and is said `NOT PAIRED` at the end. Its
  columns are read by position (title 34, row 28, figure 22), so they stay as
  they are, and a band whose name is longer stands there by its condition's
  letters (`nobk`, `under nob`): `g` a guitar, `p` its pickup, `d` it driven, `e`
  it through effects, `n` a piano, `o` another player, `b` a bass, `k` a kit, `v` a
  singer, a letter that stands twice two of a kind.
- **`stages.py <reading>...`**: for each row of notes, read on its part's own
  label, then for every other company the list holds, a band's or two of a kind,
  the notes lost by the stage that lost them, those lost at the strikes by their
  cause, and the notes added by stage. A mix read against one part's label counts
  the other parts' notes as added.
- **`item4.py <start's reading> <pick's reading>...`**, a pair a list: a pass
  against its start, over a guitar's and a piano's rows under a kit. Its first
  word is `START` where a row's notes found or ends right fell, or its false
  notes a minute rose by more than the true notes it gained, each cause named;
  else `ROSE` where a row's notes found rose; else `HELD`.

### datasets/egmd.py

```
egmd.py list <root> <split> <hours|all> <out.csv> [seed]: a list for `corpus <dir> from <out.csv>` of the recordings
of one of E-GMD's splits (train, validation, test) that <root> holds, the folder of e-gmd-v1.0.0.csv: a row of the set's
metadata whose WAV and MIDI file are both there. A split is named, so a recording of the test split is in no list
drawn for training; a performance the metadata puts in two splits stops it. Each row gives the recording, its MIDI
file as its hits' and again as its `beats`, its split and duration, `none` as its `velocity` (a kit's law is not the
engine's, so a hit is labeled at -1), and the set's own columns (drummer, session, id, style, bpm, beat_type,
time_signature, kit_name), which `corpus` does not read and a count can. Paths are relative to <out.csv>'s folder:
written into <root>, a label's `source` starts with its drummer and session.
  The draw, the same for a seed (1), measured in hours of audio since a recording runs from under a second to ten
  minutes. A performance is one take of a drummer, which the set holds on up to 43 kits, a recording each (the
  metadata's `id`). The performances are laid in an order that goes round their strata, a drummer, a style (its
  name before the slash) and a quarter of the performances' tempos, one performance of each stratum in turn, the
  strata and the performances of each shuffled; a pass over that order takes from each performance one recording
  more, the one on the kit the draw holds the fewest seconds of. So no performance is on two kits before every
  other is on one, no kit runs ahead of the others, and a draw that ends inside a pass is spread over drummers,
  styles and tempos as the performances are. A recording that would pass the hours asked is not taken, and the
  pass it is met in is the last: the draw ends within one recording of the hours, under them. `all` takes every
  recording. A drummer, a style or a tempo holds what its performances do: three drummers play three quarters of
  the set's hours.
  Its last lines are the spread: the recordings and hours drawn of those held, then the hours drawn of those held by
  drummer, by style and by quarter of tempo, the kits drawn with the least and the most hours a kit holds, and the
  performances drawn by how many kits each is on.
egmd.py extract and status are fetch.sh's: one zip member inflated and checked, and the files on disk a batch.
```

### datasets/nsynth_families.py

```
nsynth_families.py <audio dir> <out dir> <seed> <family>=<count|all>...: the folder `corpus ... sampled` reads, of
NSynth's notes by hard link, so on the set's own filesystem. <audio dir> is the `audio` folder of one of NSynth's
splits, which hold their instruments apart: the training split's for a corpus that trains. A note is named
family_source_NNN-pitch-velocity.wav, as stapes' sampler reads it, and a family is an instrument's name up to its
source (bass, brass, flute, guitar, keyboard, mallet, organ, reed, string, synth_lead, vocal). Each family named takes
all its instruments, or a draw of <count> of them by the seed, one stream over the families in the order named, each
instrument with every note it has. A family <audio dir> does not hold is refused, naming those it does, before
anything is linked; a note already in <out dir> is kept. A line a family, then what <out dir> holds. Every family
`all` of the training split is 953 instruments in 11 families, 289,205 notes: the notes folder of the round's sampled
corpora (tool/rip-train/README.md, "The round's corpora").
```

### datasets/vocalsing.py

```
vocalsing.py frames <labels dir> <cache.pkl> | vocalsing.py <standard|spread|octave|vibrato> <labels dir> [<cache.pkl>]:
how VocalSet's arpeggios, scales and long tones are sung, measured for doc/set-issues.md. It reads the takes
labels/label.py tried (<labels dir>/vocal-placed.tsv), the labels it wrote and the set's own recordings; it writes
nothing but the cache.
  frames    every tried take's frames (labels/vocal.py's pitch, periodicity and level under the placing's low-pass)
            kept in <cache.pkl>, so that `octave` and `vibrato` take seconds; about three minutes of a core.
  standard  each singer's pitch standard. The first note of every listed take, on the middle half of the note as the
            label places it, read by the pitch whose harmonics hold the most of the spectrum (labels/lines.py,
            sound_pitch: no period's measure, so no part of the placing), against the key the take's name gives (C
            where it gives none), folded to the nearest octave: by singer, the median, the middle half, and the takes
            more than a semitone and a half over the named key.
  spread    how far a singer's notes sit from their keys. On every listed take that is not a fast one, each note of
            twelve voiced frames or more: the median of the middle half of its frames, by the take's own pitch track,
            less its key and the take's standard. Over all notes, the share within 10, 20, 30 and 50 cents; and a
            take's own spread (the standard deviation of its notes), from the lowest twentieth to the highest.
  octave    the notes a period's measure reads an octave from the key their exercise gives them: every tried take
            placed without the placing's fold; a take counts when it is refused for a note off its key and its worst
            note's median sits 9 semitones or more out. Men's and women's takes, over and under; and on those notes
            (0.12 s or more) the level of the second harmonic against the first, the third and the fourth, beside
            the notes of the same takes read within half a semitone. A harmonic's level is the largest bin within 4%
            of its place in the spectrum of the note's middle half; the note's pitch is its key on the take's standard.
            And of those notes: the ones inside which the measure holds both octaves, a tenth of the frames or more
            each (a voice does not leap an octave ten times a second: the reader does), and what a reading by
            harmonics (lines.sound_pitch) says of them.
  vibrato   the vibrato of the held notes: on every note of 0.4 s or more of a listed take, the middle three fifths
            of its voiced frames less their median: the extent (half the spread between the tenth and the ninetieth
            percentile, over 0.951, a sinusoid's) and the rate (zero crossings). A take's extent is its notes' median;
            by technique and over all takes.
```

### datasets/wavscan.py

```
wavscan.py <folder> <out.tsv>: every WAV under a folder as its own header and samples say it. A line a file goes to
<out.tsv>: its path under the folder, rate, channels, bytes a sample, int or float, seconds, peak and RMS in dB of
full scale, its mean (a DC offset), how many samples sit at full scale and the longest run of them (a run of three or
more is a clipped peak). It prints the totals: the formats, the peaks' spread, the quiet files, the clipped ones and
the files that do not read. A set's level and format are looked at with it before anything is read from the set, and
what it finds wrong in a set goes into doc/set-issues.md. Reads only.
```
