# rip-train

The trainer of the rip's models, the frame model and the notes model: PyTorch,
outside the Go module, the twin of the two Go modules that run them. The audio
module's `ripmodels`
([`lixenwraith/audio/ripmodels`](https://github.com/lixenwraith/audio/tree/main/ripmodels))
is each model's shape, the features it hears and the heads the rip's decoders
read; [`lixenwraith/transformer`](https://github.com/lixenwraith/transformer) is
the forward pass it runs on and the weight file this writes
([format](https://github.com/lixenwraith/transformer/blob/main/doc/format.md)).
Where the frame model stands in the pipeline, and why its features are made in Go, is
in [Rip design](../../doc/rip-design.md) §2 and §3. [Rip
training](../../doc/rip-training.md) follows the data byte by byte, from a loop's
frames and labels through the inputs and targets to the weight file. This file is
the hands-on guide:
setup, the pipeline end to end, and how to turn a run toward the music you care
about.

## What a run is

1. **A corpus.** Stapes arranges loops on the voices registered in its
   session and labels every event in them exactly, because the engine
   played them: the frames a model hears (`loop_NNN.bands`), the events
   (`loop_NNN.json`: frame, end, drum or MIDI note, the wave and genes of the
   voice, the family it sounds as), and `corpus.json` naming the layout.
   Nothing is hand-labeled; the synthesizer is the ground truth, and the
   augmentation is what keeps the models from learning the synthesizer.
2. **A frame model.** `train.py` trains `ripmodels.FrameSpec` on random windows of the loops,
   holds some loops out, scores them every so often and exports the step whose
   heads the rip's decoders read score best on them, the `decoders` its lines
   give.
3. **A grade.** Stapes' `bench` rips fresh loops, clean and augmented, through
   the models loaded, and scores each rip against the loop's expected rip; a
   recording is judged by ear, with `rip`, `notes` and `song score`.
4. **Data.** The weight file goes to the stapes root as `ripframe.bin`, beside
   `rip.toml`; `rip` hears with it, and refuses a recording when it is not there.
   A notes model's, `--pitchnet`'s, goes beside it as `ripnotes.bin`
   and gives the notes.

## Setup

- Go, as `go.mod` names it; a CPU is enough.
- Python 3 with PyTorch:

```bash
cd tool/rip-train
python3 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # a CPU PyTorch, first, or requirements.txt pulls PyPI's
pip install -r requirements.txt
```

`make venv` makes the same `.venv` from the checkout's root, and `PYTHON=` names
another interpreter to `pipeline.sh` and `make smoke`.

A GPU trains much faster: `whl/cu130` for a recent
NVIDIA card, and `torch==2.14.* --index-url https://download.pytorch.org/whl/cu126`
for a GTX 10-series (Pascal), whose last build that is; `train.py` picks the
GPU by itself. The CUDA build is 6 GB installed.

Everything below runs from the stapes checkout's root.

## The pipeline

`pipeline.sh` runs a stage a word, several in a row, with every knob an
environment variable: the four that make a frame model, `notes` for the notes
model, the seven that fit a pair and say where the rip stands ([the fit of a
pair](#the-fit-of-a-pair)), and `shard` and `merge`, which spread a run over
several machines ([Training in parallel](#training-in-parallel)):

```bash
tool/rip-train/pipeline.sh all            # corpus, train, bench, install, with the defaults below
tool/rip-train/pipeline.sh corpus         # one stage at a time
tool/rip-train/pipeline.sh train
tool/rip-train/pipeline.sh notes          # the notes model, into NOTES
tool/rip-train/pipeline.sh bench
tool/rip-train/pipeline.sh install
tool/rip-train/pipeline.sh line           # the corpus's script, printed: nothing renders
tool/rip-train/pipeline.sh rows judge hold fit readback table keep   # the fit of a pair
```

| Knob | Default | What it does |
|---|---|---|
| `CORPUS` | `~/.local/state/stapes/corpus` | where the loops go, under `$XDG_STATE_HOME` when that is set |
| `LOOPS`, `BARS` | 20000, 4 | loops rendered, bars a loop; 200 loops is a smoke test |
| `PARTS` | 1 | exports at once, each rendering every `PARTS`-th loop on a core of its own; a last export renders any loop they left and writes `corpus.json` |
| `AUG` | `aug` | a room, a mix, voices redrawn near the registered ones in sound and no pedal, a soft clip in a third, a compressor and a noise floor in half, each loop rendered off A440 by up to a quarter tone; empty for clean renders |
| `METERS` | `meters` | the arranged loops in 4/4, 3/4, 6/8, 12/8, 2/4, 7/8 and 5/4 by share, three in ten starting part-way into a bar; empty for 4/4 from a bar line |
| `OVERLAPS` | `overlaps` | a quarter of the loops single notes of one to eight instruments overlapping in no meter and labeled with no beat; `overlaps <share>` for another share, empty for none |
| `GLIDE` | empty | `glide`: a fifth of an arranged loop's melody, double, counter-line and bass notes bend into the note that follows, a seventh scoop into their pitch and three in ten of a loop's oscillator voices sway, each such note labeled with its cents at every frame, which is what teaches the notes model's cents head a glide |
| `WAV` | `nowav` | frames and labels only; empty keeps each loop's WAV too (420 MB per 200 loops) |
| `CODEC` | empty | `codec`: a third of the loops through Opus, MP3 or AAC at 48 to 128 kbps and back, by ffmpeg, which the export then needs |
| `SAMPLED` | empty | a directory of NSynth notes (`family_source_NNN-pitch-velocity.wav`, a partial set too): each tonal part plays on one of its instruments in half the loops, a band's wherever the set holds its family, and an overlap draws among them and the engine's voices alike, labeled with no voice and by its instrument's family; empty for the engine's voices alone |
| `TEMPOS` | the default spread | `80-120` for six tempos over a range, `96,128,160` for a list; the sequencer's range is 40 to 200 |
| `SEED` | empty | `seed n`: every loop drawn from seed `n`; empty for the verb's own, 1 |
| `FOCUS` | none | a stapes script run before the corpus renders: the voices the loops draw from, see below |
| `STAPES` | empty | a stapes binary every stage runs, such as the build a corpus was rendered by ([the round's corpora](#the-rounds-corpora)); empty for the checkout's |
| `STEPS`, `BATCH` | 20000, 8 | training steps and windows a step |
| `DIM`, `HEADS`, `LAYERS`, `FFN` | 256, 8, 4, 1024 | the frame model's width, attention heads, layers and feed-forward width, `train.py`'s `--dim`, `--heads`, `--layers` and `--ffn`, which `notes` passes none of; a `CHECKPOINT` or `INIT` of another shape is refused |
| `CONVS`, `TOWERS` | none | convolutions before the input layer, and towers of layers over it, each computing a run of the heads, `train.py`'s `--convs` and `--towers`, which `notes` passes neither of |
| `BLOCK_CONV`, `GATE` | none | a convolution over that many frames, odd, in each block after its attention, and the feed-forward's gate, `gelu` for GeGLU, `train.py`'s `--block-conv` and `--gate`; the frame models train at `BLOCK_CONV=15 GATE=gelu FFN=682`, `notes` passes neither, and a `CHECKPOINT` or `INIT` of other blocks is refused |
| `MIX` | empty | another corpus and the share of windows drawn from it, `dir:share`, such as recordings with their MIDI files (`corpus <dir> from`) |
| `OVER` | empty | a corpus of drums alone and the share of windows that lay it over a loop where nothing is struck, `dir:share`, at -12 to +6 dB of the loop's power, a strike labeled only where it can be heard, `train.py`'s `--over` |
| `CHANNEL` | empty | a noise bank and the share of windows heard through a small speaker, a room and a phone, `file.npz:share`, `train.py`'s `--channel`; `make_noise.py` builds the bank ([Phones](#turning-a-run-toward-your-music)) |
| `PCEN` | empty | `pcen`: two more input planes after the two in dB, the fine bands' PCEN and the sharp ones', each with its mean, `train.py`'s `--pcen`; a `CHECKPOINT` or `INIT` of the other plane count is refused |
| `HOLDOUT`, `EVERY` | 200, 1000 | loops held out, and how often they are scored and a checkpoint written |
| `VALIDATE` | empty | a corpus of recordings, `corpus <dir> from`'s, cut into fixed windows and scored every `EVERY` steps beside the held-out loops: its best score picks the step `OUT` gets, the decoders' loss or, for a notes model, its strikes' F1 at the decoder's bars, the held-out loss printed beside it, `train.py`'s `--validate`; empty for the held-out loops' pick |
| `OUT`, `CHECKPOINT` | `$CORPUS/ripframe.bin`, `$CORPUS/ripframe.pt` | the weight file, and the checkpoint a stopped run resumes from |
| `ROOT` | `~/.config/stapes` | the stapes root, under `$XDG_CONFIG_HOME` when that is set: `install` copies the weights into it as `ripframe.bin`, and `bench` hears with its `rip.toml` |
| `NOTES` | empty | a notes model's weight file: `notes` trains it by `train`'s knobs but the frame model's shape, with `--pitchnet`, its checkpoint beside it as `.pt`, and `bench`, `install` and the fit put it beside `OUT` as `ripnotes.bin` |
| `DILATIONS` | empty | `notes`: the notes model's long convolutions, their frames apart, `train.py`'s `--dilations` (3,9,27) |
| `CELL`, `REDUCE`, `SPAN` | empty | `notes`: the notes model's widths, its channels at each cell, after its 1x1 over the stack's and of its convolution over thirteen semitones, `train.py`'s `--cell`, `--reduce` and `--span` (128, 16 and 32); the weight file carries them, a `CHECKPOINT` of other widths is refused, and an `INIT` of narrower ones is made wider ([a start made wider](#a-start-made-wider)), as a frame model's is under a larger `DIM` or `FFN` |
| `LR`, `EXTRA`, `CARRY`, `PROBE` | empty | `train.py`'s `--lr`; `--extra`, more corpora and the share of windows each draws, `dir:share` by commas, such as the recorded sets; `carry` for `--carry`, a pass that carries on from `INIT`; and the heads `--probe` trains alone, by commas, `pieces` for a kit's pieces and its cymbals, six ([a kit's pieces](#a-kits-pieces)) |
| `RIP_CHECK` | empty | a command `train.py`, and [`mixes.py`](#mixes) by hand, runs on every corpus or list it is given, side by side, before it opens one: where it exits other than 0 the tool stops with its words and writes nothing, so a sample known to be wrong is refused whatever script calls; empty asks nothing |
| `BLACKLIST` | empty | a list of recordings known to be wrong or doubtful, `train.py`'s `--blacklist`, [`mixes.py`](#mixes)'s by hand: a corpus or a list of takes that plays one, or does not say in its `plays.tsv` what it plays, stops the tool before it reads anything ([Rip training](../../doc/rip-training.md#what-a-corpus-plays) §3); empty for none, which the run says |
| `JUDGE`, `SET`, `HOLD_BARS` | empty | `install`: a judge's file, a `rip.toml`, one of the fit's sets, and the hold's bars, `$FIT/ripbars.toml`, put in the root as `ripjudge.bin`, `rip.toml` and `ripbars.toml`; `keep` keeps `SET` |
| `KINDS` | empty | `install`, `keep`, `readback`: the sets a kind of sound is ripped under, `kind=file` blank-separated (`voice=$FIT/sets/voice.toml`), put in the root as `rip.<kind>.toml` |
| `BENCH_LOOPS`, `BENCH_BARS` | 12, 4 | the fresh loops `bench` grades on |
| `INIT`, `SHARD` | none, 0 | the `.pt` a training starts from, `train.py`'s `--init`: a shard's round, or a pass's, the pass before it; and `shard`'s stream of windows, which writes `$CORPUS/shard$SHARD.pt` and `.bin` |
| `MERGE_FILES`, `TRIM` | none, 0 | `merge`: the round's shard checkpoints, blank-separated or a glob, and the share of them dropped at each end of each weight before the mean |
| `MERGED` | `$CORPUS/merged.pt` | `merge`: the mean as a `.pt`, the next round's `INIT`; its weight file goes to `OUT` |

`corpus` keeps its script in `$CORPUS/corpus.slab`, its line the words the knobs
set a blank apart, and each part's beside it, the line ending `part k/n`; `line`
prints the script. The exports run on an empty root and config folder, so no
model loads and no bank or override is read: the loops are arranged on the
audio module's instruments, and a corpus is its line's and its build's alone.

A smoke test of the whole path, under ten minutes on a laptop, with a root of
its own so that the weights stapes hears with stay as they are:

```bash
LOOPS=200 STEPS=300 HOLDOUT=20 EVERY=100 BENCH_LOOPS=4 CORPUS=/tmp/smoke ROOT=/tmp/smoke/root tool/rip-train/pipeline.sh all
```

`make smoke` runs the round whole in a fresh temporary folder, which it names
and keeps: the two models, then 24 loops rendered with their audio and heard,
their rows and judge, a search, the read-back, its table, the files kept and
the pair installed with its judge.

Each stage shares the cores with anything else the machine does, a run most
of all: its batches are
built on the cores beside the device, a core a builder (`--builders`, [by
hand](#by-hand)), and its steps a second follow what they get.

## The fit of a pair

A pair of weights is fitted and read by seven stages, each going on from what
it left, in `FIT`: a judge of its strikes, the bars its fits are held to the
voice heard by, its thresholds a kind of sound at a time, and one table of
every set on recordings no fit saw, which is where the rip stands. Nothing here
trains a model.

```bash
export OUT=ripframe.bin NOTES=ripnotes.bin FIT=fit WEIGHTS=weights    # the pair, where its fit goes and where it is kept
export ROWS="judge-guitar.tsv judge-voice.tsv corpus-kept-with-audio"  # what the judge is fitted on
export VOICES=voices-kept-with-audio                                  # what the hold's bars are fitted on
export TRUTH=search.tsv READBACK=readback.tsv START=rip.toml           # the search's list, the read-back's, the set in use
tool/rip-train/pipeline.sh rows judge hold fit readback table keep
```

- `rows` writes each of `ROWS` through the pair as `rows <dir> from` does,
  into `$FIT/rows`, and `judge` fits [a judge](#a-judge) on them, into
  `$FIT/root`; one that stands there is kept.
- `hold` fits the bars a fit is held to the voice the models heard by, which
  are the notes model's: `fits` rips each loop of `VOICES` through `$FIT/root`,
  judge and all, into `$FIT/voices`, a loop already there kept, and `bars`
  fits them on those rows, into `$FIT/ripbars.toml`, beside the root and not
  in it, so the stages after read what they read before. `VOICES` is a corpus
  whose labels state every voice and that kept its audio, such as `corpus
  <dir> 400 4 meters overlaps` (no `aug`, `glide` or `sampled`, whose lines
  a fit hears otherwise or that state no voice), 400 loops or more; at the fit's
  sizes a loop takes 1.6 to 2.2 minutes on one core (11 to 14 hours for 400),
  its candidates scored on as many cores as a generation holds (16). The bars
  the stage writes go into a root only where, on loops none was fitted on, they
  bring no gene further from the labels than two halves of the loops differ.
- `fit` searches each kind apart: a kind is a condition of `TRUTH`'s lines
  (`wav<TAB>truth<TAB>condition<TAB>words`, `tune ... truth`'s), and its search
  is `tune POOL GENERATIONS truth` over its lines from `START`, weighing `WEIGH`
  (the ends, so a search of the notes cannot move them blind). The set it
  leaves is `$FIT/sets/<kind>.toml`, empty where nothing beat the built-in
  thresholds. A set stands while what it was searched from does (the root,
  the start, the kind's lines, the search's words), and is searched again
  when one of them changes.
- `readback` reads `READBACK` under the models alone, under their judge,
  under `START`, under each kind's set that is not the start's own, and under
  `KINDS`, each recording under the set of the kind stapes reads it as, which
  is what `rip` does with that root:
  `tune 2 0 truth`, which searches nothing and writes no set: its figures are the set's.
  `MIXES`, a list of [mixes](#mixes), is read once, as `rip` rips: under
  `KINDS`, else `START`, else the judge. A reading stands while its root and
  the list do, and one whose set is gone leaves the logs.
- `table` writes `$FIT/table.txt` from those logs (`table.py`): the mixes' rows first,
  every figure with its interval, then the read-back's, a kind a block and a set a
  row, notes (a minute, where a kind's truths give none: what a rip writes over drums
  alone), ends (their share and the notes whose end is right), loudness, drums, what
  is struck by instant and beside it the lines' hits counted so (`by line`), either a
  minute where none plays, bars, the rips whose grid the joint path decoded (`joint
  grids`), parts, key and chords, and before the rows each fitted set's falls of more
  than 0.005 against the start, else the judge, else the models, or `BASE`, and with
  them such notes where they rose by over 0.5 a minute; with none of those, no row is
  set beside another.
- `keep` copies the pair, its checkpoints, the judge, the hold's bars, the
  sets and `TABLE` under `$WEIGHTS/$NAME`, a file not there yet or changed,
  each with its line in `$WEIGHTS/MANIFEST.txt`, `SET` and `KINDS` as a root
  names them. `install` takes `JUDGE`, `SET`, `KINDS` and `HOLD_BARS` by name:
  which sets a root hears with is a decision, not a stage's. Both then write
  `rip.bundle.toml` beside the files (stapes' `bundle`, `TABLE` the table it
  states), which the root is loaded by: each file with its sha256, each
  model's heads, the judge's digests, the bars' notes model, the sets by
  kind, the table and the audio the build ran on.

A list's paths are absolute, since `fit` cuts it a kind into `FIT`. `TRUTH`
and `READBACK` may name a corpus directory that kept its audio: its loops of
four seconds or more are listed against their labels under the folder's name.
A new pair takes a new `FIT`: a judge and the kept frames are their pair's.
Kept frames are their build's too: a build that reads a head an older one
did not keep decodes them as if the head were not there, but for a kit's
pieces, whose frames it hears again itself, so `FRAMES` kept before any other
such change are heard again.

| Knob | Default | What it does |
|---|---|---|
| `FIT` | `$CORPUS/fit` | where a pair's fit goes: its root, rows, lists, sets, logs and table |
| `ROWS` | empty | `rows`: truth lists and corpus directories that kept their audio, blank-separated |
| `LEAVE_OUT` | empty | `judge`: conditions its fit leaves out and counts, `judge.py`'s `--leave-out` |
| `VOICES` | empty | `hold`: a corpus directory whose labels state every voice, its audio kept, the hold's bars are fitted on |
| `TRUTH`, `READBACK` | empty | the list `fit` searches on, a kind of sound a condition, and the list `readback` reads every set on |
| `MIXES` | empty | a [mixes](#mixes) list `readback` reads as `rip` rips, its rows the table's first |
| `BASE` | empty | the row `table` sets the others beside: a log's name, or `name=path` of another fit's log; empty for the start, the judge or the models |
| `FRAMES` | `$FIT/frames` | what the models heard of each recording, kept between runs |
| `HALF` | | frames kept through a pair that shares one model with this one, whose half `rows` and `readback` take from there, the other model alone hearing |
| `START` | empty | the `rip.toml` every search starts from and the read-back reads beside the sets; empty for the built-in thresholds |
| `POOL`, `GENERATIONS` | 12, 5 | a search's sets a generation and its generations |
| `GUARD` | the verb's | the score a set may take from a condition |
| `HOLD` | the verb's, 0.2 for `readback` | the GB of recordings held between rips |
| `WEIGH` | `ends` | the readings a search weighs beside the notes, by commas; empty for the notes alone |
| `GENES` | empty | the genes a search moves, by commas; empty for all the list can score |
| `WEIGHTS`, `NAME` | empty, `CORPUS`'s name | `keep`: the folder the round's files go under, and the round's folder in it |
| `TABLE` | `$FIT/table.txt` | `keep`, `install`: the read-back's table the files were read with, which their bundle states |

## Mixes

Takes of the recorded sets laid over each other, as music is: `mixes.py` draws
a guitar, a piano, a kit and a singer by a seed from lists of takes (a line a
recording and its label, `wav<TAB>label<TAB>set|who|take`, as `tune ... truth`
reads them, `who` the singer whose takes one voice strings one after another),
cuts them to 20 to 40 s, no longer than any take laid free, so that each part
but the singer's is a window of its take over the whole cut (a take under 20 s
refuses the draw), sets each part at a level drawn 6 dB either side of equal
sounding loudness (its power over the blocks within 30 dB of its loudest;
`--spread`), every level drawn again while a part but a kit lies 8 dB or more
under the loudest as its label states them (`--under`, 0 for never), and
lays under the guitar a kit that fits it, downbeat on downbeat, every beat and
bar line within three frames and, of the places a frame or two apart that
beats rounded to frames give, the one whose beats lie nearest the guitar's
(`laid`, `fits`): one whose label's meter is the guitar's
and whose tempo agrees with it within 0.2%, as recorded, else one of that meter
within 2% of its tempo (`--bring`, 0 for none) run slower or faster to it, its
sound read between its samples, so a drum's pitch moves as a tape's, and its
hits, beats and bar lines moved with it (`Take.brought`); a guitar no kit fits
has one laid free, and a piano, whose label holds no beats, always is. Each
part's cut but the singer's
begins on a frame that none of its take's notes sounds across, by its label's
ends (a pedaled piano's where the damper falls), and that no hit of it was
struck within four frames before (`STRUCK`, `Take.starts`). A label can end
a note before its string, its room or a pad's release has, so a take with a
pitched note, each of its recordings, is also read by its sound, once
(`Take.died`): over the nine frames from the cut it stands within 6 dB of its
floor, the 5th percentile of its windows of nine frames, and 25 dB or more
under its loudness (`HEARD`, `QUIET`, `FLOOR`, `BELOW`), so a take that never
falls silent begins at its first frame; a kit is read by its label alone. So
nothing rings or strikes into the cut unlabeled; a take's first frame always
is one. A kit
laid in time begins on a frame that is one for the guitar too, and a draw with
none in reach is refused (`Sounding`). Every place is in whole band frames, so
a label moves with its sound to the frame.

```bash
python3 tool/rip-train/mixes.py lists <out> --name <list> --guitar <list> | --piano <list> --kit <list> [--voice <list>] [--sound <name>=<list>] [--apart <takes.tsv>] [--bring 0.02] --seed <n>
```

- **`lists`** draws one list, a draw a guitar take, else a piano take, each
  used once, a guitar's beside a piano's where both lists are given: the least
  used kit that fits the guitar, as recorded before brought, whose cut can
  begin where neither still sounds, else the least used of the others laid
  free, a kit laid again only once every kit is, and a singer's takes in turn,
  each used once;
  `--apart` leaves out every take of another list, so no take is in both. A
  draw is a recording for each part alone on the cut (`g`, `n` for a piano,
  `k`, `v`) and for each mix of them (`gk`, `nk`, `gv`, `nv`, `gkv`, `nkv`, and
  a piano beside a guitar in each, `gn` to `gnkv`), each with its label as a
  corpus loop's; a label holds its parts' events, each named by its part
  (`instr`), the beats of the guitar where it plays, else the kit's, none where
  both play laid free or a piano plays, and `mix`, each part's level and its
  takes, where each lies and the share a kit was brought by (`brought`).
  `list.tsv` lists each recording as its own condition,
  `<recording>|<draw>|time` or `free`, and a mix again against one part's label
  (`gkv:g`, `gkv:v`, `nkv:n`, `gnk:g`, `gnk:n`); `takes.tsv` names each draw's
  takes. With no `--voice` a draw holds no singer.
- **A guitar's sounds.** `--sound <name>=<list>` names a guitar take's other
  recordings, a list line by line with `--guitar`'s, each take's label holding
  its guitar take's frames, notes and beats or the list is refused: `pickup`,
  its six strings summed (`tool/rip-lab`'s `labels/pickup.py`), `driven`, a
  take heard through `corpus <dir> from`'s `drive`, and `effects`, one played
  through a board of effects. A list writes each draw again
  with the guitar heard so, on the same cut at the same level, the sound's
  letter (`p`, `d`, `e`) in its conditions in the guitar's place (`p`, `pk`); a
  corpus hears a mix's guitar as its own recording or one of its sounds, drawn
  from a stream of its own. A part's label names its `sound` and keeps what its
  take's label says it was heard through (`drive`, `room`, `codec`).
- **The table's rows.** `MIXES=<list.tsv> pipeline.sh readback table` reads it
  and puts its rows first: a guitar's notes found, false notes a minute and
  ends right, alone, under a kit and under a kit and a singer, the same notes
  each time, beside a piano under a kit, and as each of its sounds, alone and
  under a kit; a piano's alike, alone, under a kit, under a kit and a singer
  and beside a guitar under a kit, its ends counted against the label's, a
  pedaled note's where its damper falls; sung notes found, alone and over both; a kit's hits found and
  false a minute, alone, under a guitar and under both, and by drum, and its
  crashes and rides (a ride's bell with it) found as what they are, with the
  share right of what is named each; a
  guitar's false notes a minute by what each sounds beside (a harmonic over a
  note given, its pitch rung again, a semitone or two beside, at C6 or over,
  the rest); sung notes found where their cents put the sound, and by how far
  under the take's loudest each was given; a guitar's notes and sung notes
  on a line of their own, alone and in each mix (the parts of a recording
  dealt a line each so most notes sit on their part's), and how often the
  next note on a line is the other player's; hits a minute where no kit plays,
  written and heard (with those a kind no drum plays in dropped), by drum, and
  the share read as drums; bars where the kit is laid in time. Any other company
  the list holds, a band's or two of a kind, has rows named in words from its
  letters (`gbk`: a guitar, a bass and a kit): its notes found, false a minute and
  ended right, and each player's on a line of their own, in two blocks before
  these, and its kit's rows, under the rest of it, behind the kit's. Its first line
  names the sets and the judge the reading stood under.
  A figure is a sum over a sum across its row's recordings, given with half
  the 95% range of it over the recordings drawn again 1000 times and what it is
  over; a row against its block's first, and with `BASE` each figure against
  the base's, what fell first, is said only where it moves over twice the
  wider interval. Each count is the log's F1 again to the third place or the
  table refuses the log.
- **`corpus`** writes mixes of training takes into a corpus through `corpus
  <dir> from`, a batch at a time without end (`--mixes` to stop), a mix's
  parts drawn from `--combos` (by default every mix of two or more whose lists
  are given, a combo listed twice drawn twice as often, a letter that stands
  twice two of a kind: `gkvv` holds a second singer, another than the first with
  takes of their own, `ggk` a second guitar, another recording laid free; in the
  mix's own label the second's notes say `nth` 2 beside their part), each
  mix drawn from the seed and its number, so a run stopped goes on where it
  stopped, and with `--codec` a third of them through a lossy codec and back
  (the verb's `codec`). Each part but the singer's is drawn from the takes of
  20 s or more, the run saying how many of each part's it leaves out, and a mix
  is kept only where every part plays throughout its cut (`absent`): its first
  note within 2.5 s of the start (`EDGE`), its last ended within 2.5 s of the
  end, no rest over 8 s (`REST`), each player apart where a take's label names
  who plays each note (an event's `voice`). A guitar's kit is drawn among
  those that fit it, as recorded before brought, from a stream of its own, and
  where a take still sounds wherever the cut could begin the next of them is
  laid. A mix none of them can begin, or with a part that does not play
  throughout, is drawn again from its own streams, its combo kept, and after
  20 draws (`TRIES`) refused, its `mixes.tsv` row `none`
  and the reason; each batch's line counts the draws refused, those where a
  take still sounds among them, and the mixes drawn again and refused. A mix is a WAV, gone once stapes has written its
  frames, a MIDI file of its notes, each part on its own channel and program
  (its family by `programFamilies`: a guitar 25, a piano 0, a singer 52), a
  note that starts under another of its key on a spare channel of its
  program, one struck on the same frame a tick after it, and its hits at
  their keys, so a key a guitar and a piano strike together is two notes, each
  of its part's family, a JAMS
  file of its beats and of its parts' pitch over each note's own frames, tracks
  that hold one note at a time so each note's cents come back as its label gave
  them, and its own label; the list's row
  says `velocity` none, and `starts` placed where a take whose starts are placed
  is in it, the widest `reach` of those takes' corpora copied into the manifest.
  Once stapes has written a batch, each note of a loop's label is given its own
  take's `cents`, or none where its take has none, since stapes finds a pitch
  track by a note's key and start alone, whichever player holds the key; and it
  is marked `placed` where its take's starts are and not where they were struck,
  a guitar's beside a singer's ([Rip training §3](../../doc/rip-training.md#3-the-labels-loop_nnnjson-and-corpusjson)).
  `mixes.tsv` keeps each mix's parts, levels and takes, a kit brought as
  `<wav>*<share>`. `train.py` takes the
  corpus by `--extra`.
- **Another player and a bass.** `corpus` takes two more parts, `--other`
  (`o` in a combo) and `--bass` (`b`), lists of takes whose labels give each
  note its family, which the note keeps, on a program of that family. Each
  is drawn from a stream of its own, so every other part of a mix is as
  without it, and laid free.

```bash
python3 tool/rip-train/mixes.py corpus <dir> --guitar <list> --kit <list> --voice <list> [--piano <list>] [--other <list>] [--bass <list>] --stapes <binary> [--codec] [--bring 0.02] --mixes 1000
```

## Reading a run

- A corpus, before a round trains on it: `python3 tool/rip-train/datacheck.py
  <dir>...` reads a sample of its loops and prints a row a corpus (a row a
  source with `GROUP=1`): files whole and finite, labels inside their loop,
  notes outside the piano's keys, doubled notes, notes and hits in their loop's
  own quiet (a frame's energy in dB near the loop's quietest), and the lag in
  frames from labeled starts, hits and beats to where the sharp plane rises.
  It refuses a corpus whose manifest states another layout than the band
  frames'. Hand labels read 0 or 1; a tool's labels read its offset
  ([agent notes](../../doc/agent-notes.md#corpus-and-bench)).
- The training lines name each head's loss; the line that matters is the
  held-out one every `EVERY` steps: `step N held-out X, decoders Y (onset ...
  drums ... pitch ... voicing ...)`, with `(best)` on the step `OUT` will get.
  With `VALIDATE` a `validation` line of the same form follows it and picks
  instead: its `(best)` is the step `OUT` gets, the held-out line's its own.
  A frame model's lines give `beats' F1` and `bar lines'` after the decoders'
  loss, each head's peaks over a half against the labeled beats within four
  frames, or `no beat or bar line asked` over a corpus that lists none.
  They then give `struck's F1`, the struck head's peaks at 8/9 or over against
  every strike of no pitch within four frames, a line's hit, one of no line or a
  kit's, or over a corpus where nothing is struck `nothing struck, struck's peaks
  N a minute`, which should read near 0 ([what is struck](#what-is-struck)).
  Over loops of placed starts either model's lines then give `placed starts' F1
  ... within R frames`, the onset head's peaks over a half against those starts
  within the corpus's reach, and `their strikes'`, the strike head's at the
  strikes' bars against them at their pitch.
  A frame model with a kit's pieces then gives `hits, found, named right, names'
  F1:` and for each of the drums' three lines, the three pieces and the three cymbals
  asked a hit its name, its hits, the share of them the struck head finds, the share
  its own head names, a peak at 8/9 or over within four frames as above, and its own
  head's F1 ([a kit's pieces](#a-kits-pieces)).
  A pass that carries on (`--carry`) reads its start before a step; each held-out
  line then says, before its parts, the rate since the last reading and what the
  rule did (`; rate 1.0e-04 fine: gained, -0.012 on the reading kept at step 3000,
  noise 0.008`), the validation line the rate, and the pass's last line what it
  carries on. Its `decoders` is the sum of the heads audio reads from its model in
  a pair, which a line before its start names: a notes model's pitch, strike and
  release, a frame model's onset, drums, beat, downbeat, struck and struckvel.
  A training loss that keeps falling after the held-out loss turns is a
  model learning the corpus by heart; more loops, not more steps, is the cure.
- `bench` prints the models' lines on clean and on augmented loops, each the
  mean score with its parts (tempo, bars, drums, melody, bass).
- A recording: `rip`, then `notes <name>` for the transcript with each note's
  support, `compress`, `refine`, and `song <name> score` for how the song
  sounds against the recording's own frames and how it rips back. The ear
  is the verifier.

## A round on a development machine

What a training round needs, as a hand-off to whoever or whatever runs it,
and what to bring back.

**The machine.** A stapes checkout; Go as `go.mod` names it; Python 3.11 or later with
PyTorch (the [setup](#setup) above); 106 GB of free disk for a corpus of 40000 loops
of four bars at the default tempos (2.6 MB of frames and 31 KB of labels a loop;
`WAV=` to keep each loop's audio adds about 85 GB) and 50 MB for the checkpoint;
memory for the labels' events, each window's frames and targets being read and built
as the training draws them; four cores or more.

**The run**, from the checkout's root, in a corpus directory of its own (a
checkpoint of another shape there is refused) and every knob at its default
unless named:

```bash
. tool/rip-train/.venv/bin/activate   # the setup's PyTorch
export CORPUS=$HOME/corpus LOOPS=40000 STEPS=40000 HOLDOUT=400 EVERY=1000 PARTS=4
tool/rip-train/round.sh               # corpus, the models, the bench and the fit, logging to $CORPUS/round.log, resumable
```

`round.sh` renders the corpus unless its `corpus.json`, which the export
writes last, is there, then trains and benches, the notes model too where
`NOTES` names one, and runs [the fit](#the-fit-of-a-pair)'s stages whose lists
are named (`ROWS`, `VOICES`, `TRUTH`, `READBACK`, `WEIGHTS`), every line appended to
`$CORPUS/round.log`. Run it again after a stop and it goes on: the corpus from
the loops on disk, each loop drawing from streams of its own, and the
training from `CHECKPOINT`, which carries the best held-out step, drawing from
its step the batches the unbroken run drew; either way the result is an
unbroken run's.

`install` copies the weights into the stapes root (`ROOT`) as `ripframe.bin`;
do it when the read-back's table by kind says the model gains, and judge it by
ear on the recordings. For another shape set `DIM`,
`HEADS`, `LAYERS`
and `FFN`, with `LOOPS` and `STEPS` raised together, since a bigger model
overfits a small corpus sooner; the held-out line every `EVERY` steps is the
guide, and the run is done when it stops falling.

**What to bring back.** `$CORPUS/ripframe.bin` (the weights), `$CORPUS/ripframe.pt`
(the checkpoint, to resume or to start a round from), the training log with
its held-out lines, the bench's two summary lines and the fit's `table.txt` where
its lists were named.

## Training in parallel

A run trains on one machine; a round spreads one over several. Every worker
starts from the same weights, trains on a stream of windows of its own, and the
round's checkpoints are averaged into the next round's start:

1. **The start.** The first round's `INIT` is an ordinary run's checkpoint, a
   few hundred steps on one machine, so the workers part from weights past the
   first steps, which move them most; each later round's is the last merge.
2. **The shards.** Each worker runs `shard` from `INIT` with a `SHARD` no worker
   has had in this round or an earlier one (worker k of W in round r takes
   r·W + k), so no two draw the same windows and no round resumes an earlier
   one's checkpoint. A shard writes `$CORPUS/shard$SHARD.pt`, the checkpoint the
   merge reads and a stopped shard resumes from, and `shard$SHARD.bin`, its best
   held-out step.
3. **The merge.** On one machine, with the shards' `.pt` files gathered, `merge`
   averages them weight by weight into `MERGED`, the next round's `INIT`, and
   writes the mean's weight file to `OUT`, which `bench` and `install` take as
   they take a run's.

A smoke round on one machine, two shards from one start, in a minute or two:

```bash
export CORPUS=/tmp/round HOLDOUT=4 EVERY=20
LOOPS=24 tool/rip-train/pipeline.sh corpus
STEPS=20 CHECKPOINT=/tmp/round/start.pt tool/rip-train/pipeline.sh train
INIT=/tmp/round/start.pt SHARD=0 STEPS=40 tool/rip-train/pipeline.sh shard
INIT=/tmp/round/start.pt SHARD=1 STEPS=40 tool/rip-train/pipeline.sh shard
MERGE_FILES='/tmp/round/shard*.pt' tool/rip-train/pipeline.sh merge   # /tmp/round/merged.pt, the next INIT
```

Every worker trains on the same corpus and holds out the same loops, so their
held-out lines compare: copy it, or render it on each from the same checkout
with the same knobs, since `corpus` draws from a fixed seed. A shard starts with
a fresh optimizer and a cosine schedule of its own, so each round is a warm
restart, and the merge takes each shard's last step, not its best held-out one.
`TRIM=0.1` drops each weight's highest and lowest tenth of the files before the
mean, so a worker that diverged does not drag the rest; it counts whole files,
rounded down, so under ten files it drops none. A notes model's files carry the
measure of where a family's name is sure ([below](#parity)), and the merge
carries their mean when every file has one and none when none has. A file that
never measured holds zero, which is no measure to average with one: a merge
whose files disagree on having a measure is refused, the files named, unless
`average.py --sure` gives it one.

**Why independent seeds cannot be averaged.** A network's hidden units can be
permuted, with the weights that read them, without changing what it computes,
and two runs from different random starts settle on different orders: what one
run's unit 7 does, the other's unit 31 does. Their mean, weight by weight,
blends units that mean different things and lands on the ridge of the loss
between the two, worse than either. Runs from one start, trained apart for a
while, keep its order and stay in one basin, where the mean of their weights is
about as good as each: hence one `INIT` a round, and rounds short enough that
the shards stay close. `average.py` refuses files of different shapes, but two
runs of one shape from different starts look alike to it; only the protocol
keeps them apart.

## The round's corpora

A corpus is its line, the build that ran it and, under `sampled`, the notes
folder it names: rendered again from the three, whole or in parts, it is the same
bytes, so a corpus no pass reads may go once its line is here. The refresh's
round, `<c>` the folder of its corpora and `<n>` the notes folder:

- `gen-dad4f44`, passes 2 and 3: deleted, its loops 19800 to 19999 kept apart as
  the round's 200 held-out loops; by v0.36.0 (b960a1f), whose bytes v0.37.0 renders.
  - `corpus <c>/gen-dad4f44 20000 4 aug gen meters overlaps sampled <n> seed 1`
- `gen-feaef3e-s<k>`, k from 14 to 31, pass k - 10's own (pass 21 the notes
  model's alone): deleted; by v0.37.0 (d36fb92).
  - `corpus <c>/gen-feaef3e-s<k> 10000 4 aug gen meters overlaps sampled <n> seed <k>`
- `clean-feaef3e`, pass 1 alone, then a fifth of every pass's windows: kept; by v0.37.0.
  - `corpus <c>/clean-feaef3e 8000 4 gen meters overlaps 0.75 sampled <n> seed 3`
- `engine-dad4f44`, no pass of the chain: deleted; by v0.36.0.
  - `corpus <c>/engine-dad4f44 6000 4 aug gen meters overlaps seed 2`
- `fit-gen-s1001`, the judge's rows, and `fit-gen-s1002`, the thresholds' search,
  training nothing: kept; by v0.37.0.
  - `corpus <c>/fit-gen-s1001 300 4 aug gen meters overlaps sampled <n> seed 1001`
  - `corpus <c>/fit-gen-s1002 100 4 aug gen meters overlaps sampled <n> seed 1002`

One is rendered again from this checkout:

1. **The notes folder**, for a line with `sampled`: every note of NSynth's training
   split, 953 instruments in 11 families, 289,205 notes, by
   [`datasets/nsynth_families.py`](../rip-lab/README.md#datasetsnsynth_familiespy),
   `<audio>` the split's `audio` folder:
   `tool/rip-lab/datasets/nsynth_families.py <audio> <n> 1 bass=all brass=all flute=all guitar=all keyboard=all mallet=all organ=all reed=all string=all synth_lead=all vocal=all`.
2. **The build of its commit**: `git worktree add <tree> <commit>`, then
   `go -C <tree> build -o <build> ./cmd/stapes`.
3. **The line in parts**, by that tree's `pipeline.sh`, which writes the word `gen`
   that this one's `corpus` refuses: `STAPES=<build>`, `PARTS=3` and the knobs that
   write the line, which `line` prints for a look first: `CORPUS`, `LOOPS` and `SEED`
   as it says, `WAV=`, `SAMPLED=<n>` but for `engine-dad4f44`, and `AUG=` and
   `OVERLAPS='overlaps 0.75'` for `clean-feaef3e`, the other corpus knobs unset.

```bash
STAPES=<build> PARTS=3 CORPUS=<c>/gen-feaef3e-s30 LOOPS=10000 WAV= SAMPLED=<n> SEED=30 <tree>/tool/rip-train/pipeline.sh corpus
```

A corpus on disk is shown to be its build's bytes in minutes, without its render
whole: its line naming an empty folder, with `labels` after it, run by the build on
an empty root and config folder, writes every label, each of which must `cmp` with
the corpus's; then the line with `part k/40` after it renders one loop in forty
whole into another, each of its files the corpus's.

## Turning a run toward your music

The corpus is arranged on whatever voices stapes' session holds when `corpus`
runs, so a focus is a script that loads and applies voices first, named by
`FOCUS` and run by the pipeline before the export (and before `bench`, so the
grade draws from the same voices). Two are in `focus/`:

- **`focus/vocal.slab`: music with vocals.** A vocal is a line to the rip, pitch
  and onsets per frame, never words; nothing here transcribes lyrics, and the
  models have no notion of them. What the models need is lines that sound like
  voices among its loops, so the focus adds a sung-line voice and a choir pad
  (`focus/vocal.toml`) beside the shipped lead and bass; the arranged parts
  draw their instruments by family, these among them, and the augmentation redraws
  each voice's genes near the registered one, keeping its vowel and vibrato,
  so the loops hold many voices like them. A voice has a `vowel` (a, e, i, o
  or u: three formants the oscillator passes through) and a vibrato (a rate,
  a depth in cents, a delay before it is full); neither is a gene, so the
  model's voice head and the fit do not search them, and a real vocal
  recording in the held-out set is the check that matters.
- **`focus/plucked.slab`: guitars and keys.** Nylon and steel strings and a
  plucked bass (`focus/plucked.toml`) beside the modal piano.

To write your own:

- **Instruments.** A `[[voice]]` is data ([audio §7](https://github.com/lixenwraith/audio/blob/main/doc/audio.md#7-music-sequencer)): wave, oscillator
  stack, filter, envelopes, or a string or modal bank. Write a sound document
  with the voices and `merge sound file.toml` then `apply name` for each, or
  make them in the REPL with `new voice`, `set` and `apply`; `fit` and `refine`
  find voices for a recording's lines, and `write` exports any voice as a
  document to start from. Every registered tonal voice plays the arranged
  parts: by its family where `voiceFamilies` in `tune.go` names one, else as
  any part's but a band's.
- **Music.** The generator writes every loop: no pattern a session holds, a
  bank's or yours, plays in a corpus.
- **Tempos and keys.** `TEMPOS` sets the spread; the keys are drawn among
  the roots and scales the engine knows. A piece whose tempo the sequencer's
  range does not hold reads at a multiple.
- **Rooms, mixes, saturation, tuning.** `AUG` is on by default and is what
  stands between the synthesizer and a recording: leave it on for anything a
  recording will be ripped with; turn it off only to measure the clean case.
- **Real recordings.** One with the MIDI file it was played from is a loop of
  its own: `corpus <dir> from <list.csv> [split <name>] [hours <h>] [drive]
  [aug] [codec] [nowav] [seed n] [labels]` reads a CSV with `audio_filename` and `midi_filename` columns (and `split`
  and `duration`, as E-GMD's metadata has them, `family`, the family a
  recording's notes are played by: GuitarSet's guitar, a singer's voice,
  MusicNet's by its instrument labels, empty for a mix of families, and
  `pitch`, the recording's pitch track where its collection has one, a CSV of
  seconds and Hz as vocadito's or GuitarSet's JAMS file, which places its notes
  for the cents head, and `beats`, the file its beats and bar lines are read
  from, GuitarSet's JAMS file or a MIDI file whose bars are the recording's
  as E-GMD's, for the beat and downbeat heads, and `velocity`, a word for what
  the MIDI's velocities say, `none` where they say nothing, as GuitarSet's
  and the singing set's one constant does, which asks the velocity heads
  nothing there, or `measured`, each note's velocity heard in the recording
  instead, none where the notes with it hide its level, with `unit`, the
  recordings measured together, and `starts`, `placed` where an alignment
  placed the notes' starts, which asks the onset head, and the strike head at
  their pitch, a rise within the corpus's `reach`, which `placefit.py ... reach`
  writes: [Rip training](../../doc/rip-training.md) §3; `drive` and `aug`
  hear each recording through a guitar amplifier's drive and a rendered loop's
  room, drawn by `seed`, §3's drive and room), and
  `train.py --mix <dir>:<share>` draws that share of the windows from it,
  labeled by the MIDI's notes, velocities and hits, a tom's or a crash's an
  onset of no drum, every hit the drums', the voices unknown, and `--over
  <dir>:<share>` lays a corpus of drums alone over loops where nothing is struck
  in that share of the windows, a strike labeled only where it stands out of
  the rest.
  Both draw a recording by its length, so a minutes-long one
  counts for its minutes, and a corpus's `skip.txt`, a loop's name
  (`loop_123`) a line, lists those the trainer leaves out, such as recordings
  whose MIDI sits off their audio. A corpus's `unasked.tsv` names the stretches
  of a loop's frames that ask no head anything, a row each under `loop`, `from
  frame`, `to frame` and `why`, such as a note whose start two readers put apart
  ([Rip training](../../doc/rip-training.md#what-a-label-cannot-tell) §3). A
  batch run into the same directory joins it, numbered after the loops there,
  so a batch's recordings can be deleted once it is in.
  Weights trained on a corpus carry its credits ([CREDITS](../../CREDITS.md)).
  A recording without its MIDI is held out, judged by ear and by the
  two-witness check (two recordings of one piece, their transcripts compared).
- **Phones.** A phone that hears a laptop's speaker cuts the lows and the highs
  and holds a room's noise far nearer the music than a corpus's, which sits 40
  to 65 dB down. `CHANNEL=noise.npz:0.5` hears half the windows through a
  speaker, a room and a phone drawn per window ([Rip
  training §6](../../doc/rip-training.md#6-what-may-change-a-windows-frames)).
  The noise bank is two minutes of white noise as band frames, both planes, and
  the band shape of a real room, which `python3 tool/rip-train/make_noise.py <quiet.wav>
  <out.npz>` builds from a 16-bit mono WAV of a room with no music, as a phone
  hears it; keep it beside the corpus, out of the checkout.
- **The frame model's shape.** `--dim`, `--layers`, `--heads`, `--ffn`,
  `--block-conv`, `--gate` and `--attention-window` on `train.py` reshape it; the
  weight file carries the shape, so `ripmodels` loads any of them as long as the
  inputs and heads are its. `pipeline.sh` passes all but the window (`DIM`,
  `HEADS`, `LAYERS`, `FFN`, `BLOCK_CONV`, `GATE`), and the notes model none; keep a
  head 32 wide (`DIM=384 HEADS=12 FFN=1024 BLOCK_CONV=15 GATE=gelu` on the blocks in
  use). A checkpoint records its shape, and `train.py` refuses to resume or start
  from one of another, naming both.

## By hand

The stages are three commands; the script only strings them together.

```bash
dir=$HOME/.local/state/stapes/byhand   # outside the checkout: the corpus, the weights, a root to bench in
mkdir -p "$dir/root" "$dir/bare"
printf 'corpus corpus 20000 4 aug meters overlaps nowav\n' > "$dir/corpus.slab"   # read from the script's folder
go build -o "$dir/stapes" ./cmd/stapes
XDG_CONFIG_HOME="$dir/bare" "$dir/stapes" -headless -config-dir "$dir/bare" -s "$dir/corpus.slab"   # no model, no bank or override: the instruments alone
python3 tool/rip-train/train.py --corpus "$dir/corpus" --out "$dir/ripframe.bin" --steps 20000 --batch 8 --every 1000 --holdout 200 --checkpoint "$dir/ripframe.pt"
printf 'bench 12 4\n' > "$dir/bench.slab"
cp "$dir/ripframe.bin" "$dir/root/ripframe.bin"
go run ./cmd/stapes -headless -config-dir "$dir/root" -s "$dir/bench.slab"
mkdir -p ~/.config/stapes && cp "$dir/ripframe.bin" ~/.config/stapes/ripframe.bin   # then, where it holds a bundle, fit its judge again and bundle ~/.config/stapes
```

`train.py` trains on `--batch` windows of `--window` frames (512, six seconds)
cropped at random from the loops, built beside the device by `--builders`
processes forked from the run, one by default, each up to two batches ahead.
Batch k draws from a stream of `--seed`, `--shard-seed` and k alone, so it is
the same whatever builds it ([Rip training §8](../../doc/rip-training.md#8-a-training-step)).
`--checkpoint` saves every `--every` steps, with the best held-out step's
weights, and resumes from the file when it exists, drawing from its step the
batches the unbroken run drew; `--stop-at <step>` ends a run there, its
checkpoint written and nothing exported, so a pass is trained in pieces, each
run with the pass's `--steps`; `--init` starts from a `.pt`'s weights alone (no
optimizer state, step 0), and with `--carry` carries on from it, the optimizer's
state and the rate's too, the rate following the held-out readings in place of
the cosine and `--wide` making a pass swing wide ([Rip training
§8](../../doc/rip-training.md#a-pass-that-carries-on)); `--shard-seed` moves the
streams while `--seed` keeps the starting weights; `average.py --pt next.pt --out
next.bin [--trim 0.1] a.pt b.pt ...` is the merge. A builder holds memory of its own
and, once it has drawn from every loop, a copy of the run's objects its reads
write to, so each builder adds to a run's memory with the corpus's loops; it
forks before a window of the validation is made and holds none. After a scoring
of a notes model's 1,315 windows the run and one builder hold 6.1 GB between
them, 1.0 of it the builder's, where they held 11.8 with the validation in both.
The defaults are `ripmodels.FrameSpec`:
two planes of 316 inputs, the fine plane's 315 bands in dB over the plane's
mean and the mean itself, then the sharp plane's (`ripmodels.features`, derived
from the stored frames), width 256, eight heads, four layers, feed-forward
1024, a window of 64 frames either side, 3.4 million weights. `--convs
16x3x3/1,32x3x3/2` puts convolutions before the input layer, each its
channels, frames by bands kernel and the pooling over bands; `--towers 2:2,4:15`
splits the layers into towers over the shared input layer, each its layers and
the run of heads it computes in `ripmodels.HEADS` order: the onset and the drums
on two layers, the rest on four. `--block-conv 15` puts a Conformer's convolution
over 15 frames in each block after its attention, 809,984 weights more, and
`--gate gelu` makes the feed-forward GeGLU, at `--ffn 682` 688 weights fewer,
each a model trained from no weights; the frame models train with both, 4,237,294
weights, 4,236,266 without a clap's head and a kit's cymbals and 4,235,495 without its pieces either
([Rip training §11](../../doc/rip-training.md#a-blocks-convolution-and-gate)).
`--pcen` gives the frame model two more planes of
316 inputs: each band's PCEN, its energy over its own average of the last 0.4
s, and their mean, the fine plane's and then the sharp one's ([audio §9](https://github.com/lixenwraith/audio/blob/main/doc/audio.md#9-ripping-a-recording)),
the first convolution taking the four as its channels. Since the average looks
back, `train.py` computes a window's from 128 frames before it (`WARM`, three
of its time constants), so a window starts as settled as it would in a rip.
The losses: onsets, drums, pitches and each pitch's strikes and releases (within a frame of a
note's start, and of its end where no other note holds the key on, a placed start's onset and
strike, at its pitch, anywhere within its reach) as weighted binary cross-entropy, voicing
likewise, the wave as cross-entropy and the voice genes as squared error over frames a note
sounds in, each strike's velocity as squared error where the corpus gives one,
and the family of the highest note or hit sounding as cross-entropy where the
corpus gives one, at half weight and outside the score that picks the step;
whether a beat of the meter and a bar line fall within a frame, as binary
cross-entropy with no weight, in the score that picks the step
([the beat and the bar line](#the-beat-and-the-bar-line)); and whether something of
no pitch is struck within a frame, as weighted binary cross-entropy, and how hard, as
squared error, both in that score ([what is struck](#what-is-struck)); and which of a
recorded kit's pieces is struck, as weighted binary cross-entropy where a label names its
hits' keys, their mean one term and outside that score ([a kit's pieces](#a-kits-pieces)).
A loop whose label holds a kit drawn from the genome asks the drums head nothing,
since such a kit's pieces name no line.

## The beat and the bar line

A frame model has a beat and a downbeat head: whether a beat of the meter, its own
note, and a bar line fall within a frame. Where a weight file has both, audio reads
them by their level as a plain tracker does, the tempo and the beats from the beat
head and the bar lines from the downbeat head beside the cues' rules ([audio §9](https://github.com/lixenwraith/audio/blob/main/doc/audio.md#9-ripping-a-recording));
[Rip training](../../doc/rip-training.md) §3, §5 and §8 follow the labels, the
targets and the loss.

- **A rendered loop** is asked the beats and bar lines its label lists, where its
  tempos put them, over all its frames but the last two; `corpus ... labels`
  writes them into a corpus already on disk. `corpus ... meters` draws the loops
  in seven meters, and an overlap lists none and is asked none.
- **A recording** is asked where its list's `beats` column names the file its
  beats are read from, a JAMS file's `beat_position` annotation or a MIDI file
  whose bars are the recording's; the line with `labels` after it writes them into
  a corpus already exported. It is asked from its first listed beat to its last. A
  recording that names none is asked nothing, nor is a shuffled window or one
  `--over` lays drums under.
- **The loss carries no positive weight**: audio reads each head's level as a
  posterior, which a weight on the marks would lift most where the head is unsure.
- **A head added later** grows through `--init` onto weights trained since the
  refresh but before it: every weight both have carries over, each head's rows
  of the output layer by its name wherever each model lays them, the new
  head's rows start fresh, and a head the run's model has no more is left
  behind; the run's first line names both. A frame model in towers grows only
  by the heads after its last. That is what growing is for, since no file from
  before the refresh starts a run ([below](#parity)). Audio reads a frame model's heads by
  name wherever its file lays them, `FrameSpec`'s twelve refused by name when
  missing and every head added since optional, so the start's file still loads
  in an audio that reads the new head. With `--probe` a run trains the
  beat and downbeat heads' rows of the output layer alone, or those of the heads
  it names (`--probe struck,struckvel`): every other weight
  stays the start's bit for bit, as a notes model's probe holds it
  ([below](#parity)), so the file's other heads say what the start's did and its
  rip with the two left out is the start's, and the last step is exported. A fine-tune without it moves the heads the decoders already
  read. `--family-unasked` asks the family head nothing: no term in the loss and
  its rows of the output layer zero from the first step to the last, so every
  frame's shares are even and the file says nothing there.
- **The lines** give `beats' F1` and `bar lines'`, or `no beat or bar line asked`.

The path at a small size, which shows that it holds together and nothing of
recordings:

```bash
printf 'corpus corpus 1600 12 meters\n' > "$dir/corpus.slab"   # with its audio: the held-out loops are ripped
go run ./cmd/stapes -headless -s "$dir/corpus.slab"
python3 tool/rip-train/train.py --corpus "$dir/corpus" --out "$dir/ripframe.bin" --checkpoint "$dir/ripframe.pt" \
    --steps 5000 --dim 128 --heads 4 --layers 4 --ffn 512 --pcen --holdout 160 --every 500
```

Read a round's bars with the heads and without before its file is installed,
since a weak head can cost the bars. The heads are left out of a rip by a
`RipFrontEnd` that sets the frames' `Beat` and `Downbeat` nil, in a scratch
program over audio's `Ripper` and `MatchBars`: a frame model's file without
the two is refused, both being of `FrameSpec`'s twelve, so stapes benches none.

## What is struck

A frame model's two heads after the downbeat say whether something of no pitch is
struck within a frame (`struck`: a drum line's hit, a strike of no line or a kit's
piece) and how hard (`struckvel`, a velocity). Audio from v0.49.0 reads them into
the rip's strikes ([audio §9](https://github.com/lixenwraith/audio/blob/main/doc/audio.md#9-ripping-a-recording));
[Rip training](../../doc/rip-training.md) §5 and §8 follow the targets and the
losses.

- **`struck` is asked at every frame of every window**, a recording's too, a
  guitar's and a voice's where nothing is struck, the frame of a strike and one
  either side marked as a hit's are. A strike laid by `--over` or spliced into a
  shuffled window counts where it stands out of what else sounds, of no line as of
  a line, and is an onset there too.
- **`struckvel` is asked on a strike's frames where its label gives a velocity**, of
  two strikes there the louder's; E-GMD's list gives none, so a rendered loop's
  strikes teach it.
- **A hit its label leaves out asks nothing.** A corpus's `left.tsv` lists the hits
  its labels leave out as drawing no sound, a row each: on that frame and one either
  side the onset, drums, `struck` and `struckvel` heads are asked neither a strike
  nor silence. A run says how many it read and how many frames they cover.
- **They join the loss, the score that picks the step and the heads a pass that
  carries on reads**, `struck` at 1 and `struckvel` at 2, as a velocity's is. They
  grow onto a pass's weights as any head added later does: `--init` from the
  checkpoint that holds them, with the pass's own shape, starts their rows of the
  output layer fresh and carries every other weight, so every other output is the
  pass's to the bit. A notes model has neither. `--probe struck,struckvel`
  (`pipeline.sh`'s `PROBE`) trains the two alone and holds the rest of the model as
  it was, so its file's rip is the start's but for the strikes.
- **The lines** give `struck's F1`, or `nothing struck, struck's peaks N a minute`
  ([reading a run](#reading-a-run)).

## A kit's pieces

A frame model's three heads after `struckvel` name a recorded kit's pieces beside the
drums head's three lines, a head each: whether a tom, a hihat or a cymbal is struck
within a frame. Audio from v0.58.1 reads them by name, all three or none
(`ripmodels.HeadTom`, `HeadHat`, `HeadCymbal`), and a rip names strikes with them: a
tom, or a cymbal off the hihat's line, where the struck head strikes, and a hihat's
hit a cymbal where the cymbal's head is surer of it than the hat's; the hat's head
alone writes nothing. A file without them rips as before. A judge's digest covers only what the onset head reads (transformer's `Digest`),
so the judge fitted on a probe's start holds for the probe's file. [Rip
training](../../doc/rip-training.md) §5 and §8 follow the targets and the losses.

- **A hit's key names its piece**, by one table, `PIECES` in `ripmodels.py`, of the
  General MIDI keys E-GMD's kit strikes:
  - `tom`: 48 50 45 47 43 58, each of three toms at its head or its rim
  - `hat`: 42 22 44 46 26, the hihat closed, pedaled or open, at its bow or its edge
  - `cymbal`: 51 59 53 49 55 57 52, the ride at its bow, edge or bell, or either crash

  A hit of any other key, a kick's, a snare's head, rim or cross-stick or a cowbell's, is
  of none, a clap's is a table's own (`CLAPS`, below), and asks each head silence. Three and not six, as fewer pieces
  told apart beat more that are not: the pass below, named right then F1 on E-GMD's
  test takes at step 6,000:
  - six heads: tom 0.697 0.797, closedhat 0.788 0.764, ride 0.731 0.775, openhat 0.183 0.307 (taken for the closed hat on 66% of its frames), crash 0.250 0.392 (named nothing on 69%), crossstick 0.204 0.340 (its key on the snare's line in every label)
  - three heads: tom 0.699 0.798, hat 0.822 0.809, cymbal 0.729 0.788, the three lines and the struck head the start's to the last place
- **A cymbal's key names which cymbal too**, by a second table, `CYMBALS`: `crash` (49 55
  57 52, the pads that ring), `ride` (51 59) and `bell` (53, the ride's), a head each
  beside its piece's, asked and scored as the pieces are. That pass's model had never been
  taught a cymbal; one that has tells them apart (`PIECES` and `CYMBALS` together, in that
  order, are `KIT`).
- **A clap is a piece apart**, by a third table, `CLAPS`: `clap` (39), a head of its own
  after the cymbals', asked and scored as they are. Its stroke is a strike of no line on
  every label, so a model without the head is taught that it is none of the others. What
  trains it is E-GMD's five kits that play one, every one an electronic kit's: some 1,100
  strokes in its train split, in a hundred playings of more than three thousand, so a run
  that trains it alone draws those loops by a share of their own (`--extra`).
- **A label must name its hits' keys**: each of a recorded kit's hits carries `key`,
  its key in its MIDI file, as `corpus <dir> from` writes it from v0.81.0 and the same
  line with `labels` after it writes into a corpus already exported, frames kept. A
  loop whose label names none, a rendered loop's or one written before, asks them
  nothing, so a corpus on disk trains as it did. A shuffled chunk asks them where both
  its clips name their keys, a window `--over` lays drums under asks them nothing, and a
  hit its label leaves out asks nothing where it falls, as for `struck`.
- **They join the loss as three heads**, the pieces' mean, the cymbals' and the clap's,
  beside the drums' three lines in one, a hit weighing 8 against a frame without one, as for
  `struck`. They stay out of `decoders`, so they neither pick the step nor steer a pass
  that carries on.
- **They grow onto a model without them**: `--init` from its checkpoint starts their
  rows of the output layer fresh and carries every other weight, the run's first line
  saying `its heads but tom, hat, cymbal, crash, ride, bell, clap, which start fresh`, or
  those alone that a later model lacks. Three heads of one value are 771 weights:
  4,235,495 become 4,236,266 with the pieces and 4,237,037 with the cymbals; a clap's
  head is 257 more. `--probe pieces` (`PROBE=pieces`) trains all seven alone, `--probe
  crash,ride,bell` the cymbals and `--probe clap` the clap's, every other weight held to the bit, so its file's other heads say what the
  start's did, and exports its last step. A notes model has none of them.
- **The lines** give `hits, found, named right, names' F1:` and, for each of the three
  lines, the three pieces, the three cymbals and the clap asked a hit, its hits, the share of them
  the struck head finds, the share its own head names and its own head's F1: a line on
  every loop but a drawn kit's, the others where a label names its keys ([reading a
  run](#reading-a-run)).

A pass that trains them alone on E-GMD, from the installed frame model's checkpoint,
over its train split and read on its test split, each relabeled with the keys:

```bash
PROBE=pieces INIT=<the installed frame model's .pt> DIM=256 HEADS=8 LAYERS=4 FFN=682 BLOCK_CONV=15 GATE=gelu \
    CORPUS=<E-GMD's train split, relabeled> HOLDOUT=200 VALIDATE=<its test split, relabeled> \
    STEPS=6000 EVERY=1000 LR=1e-3 BATCH=8 OUT=<dir>/ripframe.bin CHECKPOINT=<dir>/ripframe.pt \
    tool/rip-train/pipeline.sh train
```

A split is relabeled, frames kept, by the line that exported it with `labels` after
it, `corpus <dir> from <list.csv> split train labels`: on a copy of its folder, the
corpus other rounds read stays as it was.

## A judge

Which strikes of the notes model are notes is the accounting's verdict, two
installed scores. A judge rules in their place: a small network a stage, the
notes the decoder reported and the strikes it dropped, over a strike's row
([audio §9](https://github.com/lixenwraith/audio/blob/main/doc/audio.md#9-ripping-a-recording)).
It is fitted on the rows the models give, needs no round, and audio refuses
it, naming the model, beside models whose heads its row reads, the notes
model's and the frame model's, are not those. Every pair installed comes with
one, installed on its readings with a collection left out ([Rip
design](../../doc/rip-design.md) §7).

`pipeline.sh rows judge` runs the two for a pair ([the fit of a
pair](#the-fit-of-a-pair)); by hand:

```bash
printf 'rows rows from truths.txt frames frames\nrows rows from corpus\n' > "$dir/rows.slab"   # read from the script's folder
go run ./cmd/stapes -headless -config-dir "$dir/root" -s "$dir/rows.slab"                      # the root's models, never its judge
python3 tool/rip-train/judge.py --rows "$dir/rows" --leave-out guitar --out "$dir/root/ripjudge.bin"
```

- **What a fit may take.** The collections with truths that train
  ([CREDITS](../../CREDITS.md): E-GMD, VocalSet, GuitarSet and those after
  them), the engine's renders of public-domain scores, and its own mixes (a
  corpus written with its audio, `WAV=` empty). Never a set that only
  measures (vocadito, AAM, MDS, MusicNet's test recordings): it is read
  under a judge with `rip` and `truth`, or listed under a condition every
  fit leaves out.
- **Rows.** `rows <dir> from <list>` rips each recording of a truth list, the
  lines `tune ... truth` reads, and `rows <dir> from <corpus dir>` each loop
  of a corpus that kept its audio, against its label, the corpus one condition
  under its folder's name. Each strike over a half is a row, as the decoder
  reads it:
  - `<checksum>.rows`, a recording's rows, laid out as a loop's frames are:
    the count, the row's size, then `float32` rows, little-endian;
  - `<checksum>.json`, its `source`, `condition`, `given` (the truth's notes),
    `unanswered` (those no strike answers) and `strikes`, a row each: `frame`,
    `midi`, `reported` (its stage), `held` (a note the accounting keeps
    unjudged, one the fit cannot see), `right` (a truth note of its pitch starts within the
    matcher's window of it; a truth note answers one strike, the nearest, a
    reported note before a dropped strike) and `kept` (the installed verdict);
  - `rows.json`, the row's version and size and the digests of the heads the
    row reads, of the notes model and of the frame model (a directory of
    version 1 names the notes weights' checksum instead). A directory holds one
    kind, and `judge.py` refuses directories of two.

  A recording already written is kept, `part k/n` takes every `n`-th from the
  `k`-th so parts run side by side, and `frames <dir>` keeps what the models
  heard between runs, as `tune ... truth` does.
- **The fit**, one stated procedure, nothing picked by a held-out score. A
  stage's rows are standardized by their mean and spread (a value that never
  varies is only centered); the network is two hidden layers of 256 and 64
  with ReLU, dropout of .2 after the first, and one output; the loss is binary
  cross-entropy against `right`; AdamW at 1e-3 with weight decay 1e-4 under
  PyTorch's `OneCycleLR` to a peak of 2e-3, which sets the rate at every step
  (from a twenty-fifth of the peak up, then down); batches of 2048, twelve
  passes, seed 0, on four threads whatever the shell gives, so the same rows give
  the same file. The held notes are left out of the reported stage.
- **Left out.** `--leave-out <condition>...` keeps conditions out of the fit
  and counts each by pitch and onset, as `truth`'s `notes` row counts, under
  the installed verdicts, under the judge's, and under a right verdict on
  every row, which is what the rows could give at best. A count from rows is
  near `truth`'s decode of the same recordings, and `truth` is the reading.
  Under the installed scores a strike listed is the strongest of its
  pitch within `strike_gap`, and carries the verdict of the candidates near
  it: two the scores returned around one stronger strike are one row, and a
  returned note may start up to the gap from the strike its row is labeled
  at. Under a judge a dropped strike is measured against the notes the judge
  kept, where its row was written against those the installed scores kept.
- **The file.** `--out` writes `ripjudge.bin`, which stapes loads from the
  root beside `ripnotes.bin`: `rip`, `truth`, `tune ... truth` and `live` then
  run under it, and the session and `stat` name it. It names the row's version
  and the digests `rows.json` names (version 2; of a directory of version 1, the
  notes weights' checksum, version 1): a pass that trains other heads alone on
  either model leaves it, a model made wider takes it written again for it
  ([a start made wider](#a-start-made-wider)), and another trunk or a new row
  refuses it by name, the installed scores judging until it is fitted again; remove the file, and write
  the root's bundle again where it holds one, to go back to them.

## Parity

The Go forward pass and the frame model agree to `float32` rounding: exact GELU,
layer norm with eps 1e-5, ALiBi slopes of 2^(-8h/H) per head on the frame
distance, attention banded to the window, and the output layer's slices as the
heads, in `ripmodels.HEADS` order. `export` writes the tensors by the names and in
the order `lixenwraith/transformer` reads them, with an FNV-1a 64 trailer the
loader checks ([format](https://github.com/lixenwraith/transformer/blob/main/doc/format.md)).
`--pitchnet` builds the convolutions-only model of [Rip training](../../doc/rip-training.md)
§7, and `--out` gets its weight file, `ripnotes.bin` in the stapes root, beside the
`ripframe.bin` it gives the notes for. `average.py --out ripnotes.bin a.pt` turns one `.pt`
of either model into its file. `--shuffle <share>` is a `train.py` flag with no
`pipeline.sh` setting, as are `--builders <n>` (by hand, above)
and `--dip <share>`, the share of the channel's
windows given a dip of 6 to 20 dB centered 100 to 500 Hz, as a phone across a room
hears. `--family-holdout <family>` tells no head a family's name: its notes stay
in the run as sound, and a notes model's lines say what their surest name reaches,
the measure a name must pass to be given (below). A checkpoint states
the band frames' layout, and `--init`, `--checkpoint` and `average.py` refuse one
of another layout or of none before they read its shape, so no file from before
the refresh starts a run. One from before a setting existed loads with that
setting's default, and `--init` takes one of other heads, weights trained before
a head added later or with one the run's model has no more: every weight both
have carries over, each head's rows by its name, a new head's rows start fresh
and one the run lacks is left behind ([Rip training
§7](../../doc/rip-training.md#7-the-models)), though resuming one is refused. A
notes model's long convolutions grow so under `--dilations` from a model of none
or of the first of them, each new one started to hand its cells on as near as the
GELU after it lets, and the run's line says how near (`handing its cells on, 0.031
off them`, the root-mean-square miss).

A notes model has a cents head: for each pitch, how far its sound sits from the
cell's center and the error it states for that, taught where a sound the labels
place lies within a semitone of the cell: an engine voice's note, from the loop's
`tuning` and a moving note's `cents`, or a recorded note that lists its `cents`,
which one does where its list's `pitch` column names the recording's pitch track
([Rip training](../../doc/rip-training.md) §3, §5 and §8). `corpus ...
glide` is the word that makes notes move: bends into the next note, scoops and
vibratos. A corpus without it still teaches the head each loop's tuning; its labels
written before `cents` take a voice that sways, the vocal focus's, or a MIDI file's
bent note for a steady one, so write that corpus's labels again: its line, which
`pipeline.sh` keeps in `$CORPUS/corpus.slab`, with `labels` after it, which renders
nothing and takes seconds. The held-out line and
`--validate`'s say what the head reads, in cents, all the placed readings first,
then those of a cell a glide is in, of a cell a pitch holds in, and of the cell
beside a sound; of a sounding cell the labels do not place, only the error it
states (`unplaced ... stated`). A recording with no pitch track is unplaced
throughout, and shows how sure the head is of real sound and not how right. One
whose list names its track prints the three rows as an engine loop does, a frame
its track does not voice left unplaced; since no track holds a note still, a
recorded note's readings are gliding where its track spans half a cell, 50 cents,
over the note, and steady under that. `off` is the median miss, `stated` the median error the head states, and `within`
the share of readings whose miss is within the error stated for them: 63% for a
head that states its mean miss of misses spread as a Laplace's. A share well under
that on the gliding readings is a head too sure of itself where the decoder leans on
it, since audio joins two cells only where their readings agree within the stated
errors, with no margin on top. A head that knows nothing of a sound reads a median
25 cents off.
`--even-glides` gives a batch's gliding readings half the cents loss and half the stated
error's wherever it holds them beside steady ones, which outnumber them many times over.

A notes model says what plays each pitch: three more heads a cell, the family of
the eight names, the wave and the 32 genes, taught at the cells one note alone
sounds in ([Rip training](../../doc/rip-training.md) §5, §7 and §8). Audio reads
them into each note's voice, and names a note's family only where its share over
the note passes the measure the weight file carries. A run measures it by holding
a family out and ships it with none held out:

```bash
python3 tool/rip-train/train.py --pitchnet ... --family-holdout guitar --out held.bin   # its held-out line: guitar's notes reach R
python3 tool/rip-train/train.py --pitchnet ... --sure R --out ripnotes.bin              # every name taught, the measure carried
```

`--probe` trains those three heads alone on the notes model `--init` gives: every
other weight stays the start's bit for bit (the gradient is masked to the heads' rows
of the cells' output layer, which holds every cell head, and the rest are put back
after each step against AdamW's decay), the probed notes model carries no cents head,
and the last step is exported, since no score that picks a step moves. Its file rips as its start's
does, so only the new heads need reading. A frame model's probe trains its beat and
downbeat heads, or those it names, the same way, the rows of its one output layer ([the
beat and the bar line](#the-beat-and-the-bar-line)); a frame model in towers, whose heads
lie over several output layers, is refused, as are named heads that do.

The held-out run's last lines give the reach; the shipped run prints what its file
carries (`a family naming a note past a share of R`), and a file with no measure
says so and names no note. `average.py --sure` gives a merge its measure; without
it the merge carries the mean of its files' when each carries one, and refuses
files of which only some do, since a file with none holds zero and would pull the
mean under anything a run measured. On a held-out or validation line,
after the cents:

```
families F of N notes (piano F of N, ...), F of the N under another, waves F, genes G off; guitar's N notes, held out, reach R, M at the median: P% of the others' notes pass it, Q% of them right; names L a cell, S by their shares alone, F of the notes with the shares divided out (piano F, ...)
```

The share named their family is over the notes with a family to ask, read as
audio reads a note: its cells' say over its frames, weighed by salience, at the
cells among the frame's twelve most salient. `under another` is that share over
the notes a higher note sounds over, where the frame's family head never looked;
`waves` the share of the engine's notes given their wave; `genes` the RMS miss
over a note's 32 genes. The held-out family's part gives the share its notes'
surest name reaches at the 95th percentile of them, which is the measure, the
median, how many of the other families' notes pass the measure and how many of
those are named right: a measure most named notes fall under is a model that
tells too little apart yet, and its file names few notes rather than wrong ones.
`names` is the family head's loss as a mean over the cells asked a name, beside
the loss of the names' shares alone there, each family's share of the cells the
held-out loops ask: a head at or over it has learned no sound, and the notes
named right with each name's say taken over its share show one the commonest
name outvotes.

The trainer's rules for the band frames and their layout, for what plays each
pitch, for the beat and the bar line, for what is struck, for a list's velocities, for the batches,
for growing the long convolutions, for a start made wider or narrower, for a teacher and for `datacheck.py` are tests of their own, with no corpus, on
the CPU whatever the machine has: `python3 -m unittest discover tool/rip-train`,
a minute and a half on four cores, half of it the passes that carry on;
`make test-py` runs them with the lab's, as CI does under Python 3.14. Three hear
a file through the transformer module stapes' `go.mod` names, which `go` must have
(`go mod download`), and hold it to the forward in float64: a grown notes model's,
a wider start's, and a frame model's with a block's convolution or a gate. One has
audio load the judge of a pair made wider.

It writes the file's version 6, which states the band frames' layout as a constant after
the heads (`layout`, `ripmodels.LAYOUT`) and, for `--pitchnet`'s cell net, no bins for
its regions to pool, and needs audio v0.30.0 (transformer v0.7.0), and a frame model
with a block's convolution or a gate version 7, which needs transformer v0.9.0; audio
from v0.34.0 loads a file with a head after its specs' and reads nothing of it, from
v0.49.0 but the struck heads, from v0.58.1 a kit's pieces, from v0.71.0 its cymbals and from v0.76.0 its clap.
Audio refuses a file of another layout or of none, naming its own, and a file without a
head its specs name but a notes model's cents head, which a probe's file lacks; the
measure is a frame head of one value whose weights are zero and whose bias is the
measure. A change to either side is a change to both: check a random model's outputs on
a corpus loop from the two before trusting a trained file, as the module's [agent
notes](https://github.com/lixenwraith/transformer/blob/main/doc/agent-notes.md)
describe.

### A start made wider

`--init` of a model of narrower layers than the run's makes it wider before a step, and it
says what it said: a notes model's `--reduce`, `--span` and `--cell` and a frame model's
`--ffn` to any width over its own, a frame model's `--dim` to a whole multiple with its
`--heads` kept, in towers too ([Rip training §7](../../doc/rip-training.md#a-start-made-wider)
says how). It grows by heads and long convolutions in the same run. The run says what grew
and how far each head moved, as audio reads it, over the first loops' windows, and refuses
by name a shape it cannot grow to and a start that moved over 0.0001:

```
started from notes.pt, made wider: reduce 16 to 32, wide 32 to 64, cell 128 to 256
before a step each head is off the start's, as audio reads it, by onset 4.0e-06 drums 4.5e-06 ..., of 0.0001 a wider start may be
```

`--steps 0` trains nothing and writes the start as the run grew it. Audio takes a judge only
beside the weights its file names, so `--judge` writes the pair's again for the wider model,
`ripjudge.bin` beside `--out`: a root of the two, the pair's other model and its sets rips as
the pair did. The two models of a pair are made wider one after the other, the second run
taking the judge the first wrote. A pass that trains either wants a judge fitted anew, as any
pass does.

```bash
python3 tool/rip-train/train.py --corpus corpus --holdout 0 --steps 0 --init notes.pt --pitchnet --cell 256 --reduce 32 --span 64 --judge root/ripjudge.bin --out wide/ripnotes.bin
python3 tool/rip-train/train.py --corpus corpus --holdout 0 --steps 0 --init frame.pt --dim 512 --ffn 1364 --block-conv 15 --gate gelu --judge wide/ripjudge.bin --out wide/ripframe.bin
```

The bars a fit is held to (`ripbars.toml`) name the notes model by its file's sha256, their
`notes`: give it the wider file's. Write the root's bundle again where it holds one.

### A smaller model from a larger

A model of fewer weights is made from a trained larger one two ways, which one run may take
together ([Rip training §7](../../doc/rip-training.md#a-start-made-narrower) and
[§8](../../doc/rip-training.md#a-teacher) say how). Neither has trained a model in use yet
([todo](../../doc/todo.md#teach-a-smaller-model-by-a-larger-ones-answers-or-delete-the-teacher)).

**From its answers alone.** `--teacher big.pt` names a trained model of the run's kind, of any
shape: read once and never moved, it hears each batch, and the run's model, of whatever shape
its flags give, is pulled toward its answer on every head both have, where a label asks nothing
too. `--teach` is the teacher's share of the loss against the labels' own, 0.75 by default, 0
the run without a teacher and 1 the labels left out. The training lines give
`teacher` after the heads; the held-out lines are the labels' alone.

**From its weights.** `--init big.pt` at narrower `--reduce`, `--span` or `--cell` makes a
notes model narrower before a step, with no training: of each width the channels that carry
most to their readers stay, and each layer after them is solved again over the windows of the
run's first eight batches. The run says how far each head is off the start's, and its
checkpoint keeps which of the start's channels its own are:

```
started from big.pt, made narrower: reduce 16 to 12, wide 32 to 24, cell 128 to 96, the channels that stay ranked and each layer solved again over 64 windows of its first batches
before a step each head is off the start's, as audio reads it, by onset 5.5e-02 drums 4.9e-02 pitch 6.6e-02 ... strike 2.3e-02 release 3.9e-02 ..., in the root mean square
```

With `--teacher big.pt` as well, the model it was made from teaches it by its answers, and
`--teach-inner` adds a pull of what each layer is fed toward what the teacher's is on the
channels kept: none by default. A frame model is not made narrower, and a start is made wider
or narrower, one a run.

```bash
python3 tool/rip-train/train.py --corpus corpus --pitchnet --cell 64 --reduce 8 --span 16 --teacher big.pt --out small/ripnotes.bin                 # any shape, from nothing
python3 tool/rip-train/train.py --corpus corpus --pitchnet --cell 96 --reduce 12 --span 24 --init big.pt --teacher big.pt --out small/ripnotes.bin   # narrower, then taught
```

What small models said of the two (a teacher of 199,925 weights; models of three quarters, a
half and a quarter of its widths, 1,200 steps of four windows, two seeds; the loss of pitch,
strike and release summed over held-out mixes, the teacher's own 0.44):

- **From its answers alone:** 0.54, 0.58 and 0.68 where the labels alone read 0.61, 0.66 and
  0.72, the share 0.75 as good as any and the labels left out no worse.
- **From its weights:** 0.47, 0.64 and 0.91 with no training and 0.45, 0.49 and 0.60 after the
  same steps taught. From nothing a half-size model needed four times the steps to come within
  0.01, and the pull on the layers added nothing to the answers.

A smaller pair wants a judge and sets of its own, fitted after its round as any candidate's.
