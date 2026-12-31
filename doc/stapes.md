# Stapes

Stapes is the authoring environment over
[`lixenwraith/audio`](https://github.com/lixenwraith/audio), the engine and
instruments vif plays. The engine's own design, from its stream contract to the
rip,
is the [audio library's document](https://github.com/lixenwraith/audio/blob/main/doc/audio.md)
(cited below as "library §n"); the [README](../README.md) is the command and key
reference, and [Rip design](rip-design.md) is where the rip is going.

## 1. What it offers

The package `stapes` holds the session, its documents, the verb table and the
TUI, which runs over any `terminal.Terminal`; `cmd/stapes` is its terminal
command, the flags and the REPL, and a host with its own screen and speakers
runs the package in-process, handing `NewSession` the speakers. It offers:

- a command REPL;
- a full-screen TUI of two places, a Tab apart. Synth is a list of patterns,
  sounds and voices beside the mix, every slot on one timeline: Enter puts a
  pattern in the mix or takes it out, Space hears a row alone, and the list's
  keys mute a slot and leave it sounding alone; a row's fields stand beside the
  list, the files are its last list, and the pattern in hand takes the list's
  place: a step grid that names its notes, with a piano roll, and a drawn
  keyboard that records takes onto the key's degrees. Rip is where a recording
  becomes a song (§5). The keys are an editor's in both: the arrows move, Space
  plays and stops, Delete deletes, asking first over what holds work, and in
  Synth ^Z undoes an edit and ^Y makes it again;
- headless `.slab` script execution;
- validation, live registry apply/revert, audition, sequencer slot assignment,
  TOML save, WAV export, and MIDI both ways: a pattern or a song written as a
  Standard MIDI File, and a MIDI file loaded as patterns and a song.

It registers the instruments vif plays, from the audio module's `bank`, vif's
own bank, read from the files a vif install lays on disk, and the overrides its
search path holds (§2), so its registry and that of a game run on the same user
root hold identical specs while the installed bank is that game's own: vif lays
a root's bank over the one it embeds, by name, and stapes has the files alone.
It does not apply vif's sfx levels and sound shapes, so its auditions and
exports play a spec as authored.

The working document and live registry are separate: edits do not affect audio
until `apply`; `revert` restores the document from the canonical registry. Its
dotted path grammar follows TOML tags and Go types, while domain validation
runs at `validate`/`apply`.

## 2. Its files

The root is `-config-dir`, or else `os.UserConfigDir()` plus `stapes`
(`~/.config/stapes` on Linux and FreeBSD), and holds stapes' own files, flat:

- `stapes.toml`, the settings: `[audio] buffer_ms`, the mixer period, the
  engine's 50 ms when unset; a key it has no field for is refused by name;
- `rip.toml`, the rip's parameters: what `rip` listens with when it is there,
  and where `tune` writes;
- `rip.<kind>.toml`, a set for a kind of sound, `drums`, `voice` or `guitar`:
  what `rip` listens with on a recording it reads as that kind; a guitar's
  names the highest key a note is written at (`highest_key`, A6, a high A
  string's twenty-fourth fret, the top of the range the generator gives a
  guitar), past which a note is out of its range;
- `ripframe.bin`, the frame model, the rip's learned front end: what `rip`
  hears with, a rip refused without it
  ([rip-train](../tool/rip-train/README.md)); under its old name,
  `ripmodel.bin`, it is named at the start to be renamed and never loaded;
- `ripnotes.bin`, the notes model: beside `ripframe.bin` it gives the notes, the
  pitches and their strikes, releases and velocities, and alone it is unused;
- `ripjudge.bin`, a judge of the strikes: beside the weights it was fitted
  through it rules which strikes are notes, in the installed scores' place, and
  beside models whose heads its row reads are others' it is refused, naming the
  model, and they judge ([a judge](../tool/rip-train/README.md#a-judge));
- `ripbars.toml`, the hold's bars (`bars`): beside the notes model whose file's
  sha256 it names they are what a fit is held to the voice the models heard by,
  and beside another, or where the root holds none, the built-in ones are, and
  the session says which;
- `rip.bundle.toml`, the bundle: these files as one line, each with its sha256,
  each model's heads, the judge's digests, the notes model the bars were fitted
  through, the sets by kind, the read-back's
  table they were read with and `needs`, the audio whose decoders they were read
  under (the `bundle` verb writes it). A root that holds one is loaded by it:
  one that needs an audio newer than this stapes was built with is refused
  naming both, a development build's `(devel)` reading any, and a file it names
  that is not its bytes, or one of these it does not name, is refused by name;
  refused, no model loads and a rip refuses, at the built-in parameters. A set
  that names a key only audio's analysis reads (audio's `RipHarnessKeys`) loads
  silently, and no rip with models reads the key;
- `sampled/`, a folder of NSynth's recorded notes: what `hear <name> notes` plays
  a transcript on where no `sampled <dir>` names another; without it, stapes' own
  voices;
- `heard/`, what a listener set and said of a recording, its rips' channels, marks and
  words, a file each by the recording's checksum (`listened`, channels.go), written
  whole beside its place and renamed there as each thing is said. Of a set of cuts it
  holds which was looked at last, by the set file's checksum.

The documents, `music.toml` and `sounds.toml`, are found along a search path,
whose one folder is vif's audio folder, `os.UserConfigDir()` plus `vif/audio`:
the overrides vif reads from its user root, opened as the working documents. A
document saves back to the file it came from, and an untitled save lands in the
search path's first folder, where vif reads it next run. `-config-music` and
`-config-sounds` name a document's file outright, read and saved there.
`ResolveFiles` reads nothing of vif's code and never probes the working
directory; `-config-dir` names the root alone, so the search path holds vif's
folder whatever it names.

The bank is what vif ships to play: its sound effects and its music,
`sfx.toml` and `music.toml`, in a folder `bank`. A session reads each from the
first folder holding it, the root's `bank/` then the search path's, vif's
`audio/bank`, where vif's `make install-config` lays it, and starts its engine
on them and on the instruments, the audio module's drum kit and tonal voices
(its `bank` package), which register after the sound effects: a bank document's
entry of an instrument's name is not read, and `sounds.toml` alone retunes one.
The bank is vif's and shaped by hand: stapes embeds none of it, imports nothing
of vif, and only reads it, no save landing in a bank folder. A session's first
line names the folder and the documents found, or says that none was: it then
has the instruments alone, and no pattern but the sequencer's own `melody_gen`.

A corpus loop is arranged on the instruments ([Rip training
§3](rip-training.md#arranged-loops)), which no bank folder reaches, so a corpus
rendered with no override, as `pipeline.sh corpus` renders it, is its commit's,
by the audio version `go.mod` names.

A save writes the document over the text of the file it came from, read when
the save runs (`SavePatternFile`, `SaveSoundsFile`, the library's
[Documents](https://github.com/lixenwraith/audio#documents)): the file's
`[macros]`, its own comments and the comment above each entry stay, every entry
is written anew, an invocation of those macros where one expands to it, and a
save to another file carries them there. A comment inside an entry is lost.
Patterns seeded by `builtin`, as the TUI seeds an empty document at its start,
stand in the bank's own order, have no file behind them and are saved over the
bank's own `music.toml`, read when the save runs, until a save gives them a
file: the first save is the bank's document byte for byte but for the
session's edits.
Any other document with no file behind it, made in the session, read from a
MIDI file or sounds seeded by `builtin`, is written out in full, as `write`'s
one entry is ([todo](todo.md#keep-what-a-save-still-loses)).

A user `sounds.toml` may `include` files inside its own directory, which vif,
its `-check` and stapes resolve alike, so a file stapes saves with its includes
is what play loads.

### Paths on every host

Stapes names its files by path on every host, each verb alike: `load`, `merge`
and `save` of a document, `write` of an entry (TOML, or a `.mid` for a pattern or
a song), `rip` and `play` of a sound, `rip` and `truth` of a `.mid`, and `render`, `export` and
`song` to a WAV or a `.mid`. A relative path reads from the working directory, or
from a running script's own, and a bare `save` writes back to the document's file
or the search path's first folder, so a terminal, over ssh too, needs no dialog;
the TUI's files (`^O`) browse the same paths. Stapes has no browser host,
though the audio library writes and reads MIDI there too, from any reader or
writer.

On Android, where stapes mobile, an app of stapes' own, is to run it in-process
([todo](todo.md#build-stapes-mobile)), the root and the search path are in the
app's own storage, which these paths reach as they are and vif's app does not.
A MIDI file or a recording another app holds, a download or a shared file, is
a content URI behind the Storage Access Framework, with no path. There the app
opens the system's picker (`ACTION_OPEN_DOCUMENT`), copies what
was picked into the search path's first folder and runs the verb on the copy; a
file to hand back is written there and offered through `ACTION_CREATE_DOCUMENT`
or a share. The verbs stay as they are, and so does every other host.

### Any sound

A sound is opened one way for every verb and list that reads a recording
(`sound.go`, a row of `soundFiles` an extension). A WAV is read by the audio module
and never by anything else, so its samples are the bits they always were and it
needs nothing installed. Any other goes through `ffmpeg` to a WAV of floats and is
then read as one:

- `ffmpeg` is a program run, never linked, looked for on the path as a file needs
  it. Where it is missing the refusal says so and what opens without it.
- `ffprobe` is asked first for the rate, the channels and the length, from which
  `roomFor` and the decoder refuse what the system has no memory for before a
  sample is decoded; a file that says no length stops at half of what is free.
- Each word is an argument of its own, no shell between; the path is given as
  `file:<path>` under `-protocol_whitelist file,pipe`, so a name that begins with a
  dash or looks like an address is a file's name. The first sound stream comes at
  the file's rate, in one channel or two, through a pipe: no file is left behind.
- `Esc` ends the program with the verb.
- A rip's record keeps the file's own checksum and names what decoded it (`By`).
  Reopened under another `ffmpeg`, which may decode a lossy file otherwise by a
  hair, the rip comes back and that is said.

### A set of cuts

A set is a folder with a `review.json` and its sounds beside it, made by another
program for a listener to judge (`review`, review.go). Stapes reads it as it is and
never writes it; a key it does not know is passed over.

- `title`, `question` and `info` (lines) say what it is and what is asked.
- `choices` are the answers a cut takes: a `key`, a `name`, a `mood` (`ok`, `no`,
  `unsure`, `other`, `same`) that gives it its key and color, a row of `moods`, and
  `tell` where words are wanted. Without them `ok`, `no` and `unsure` stand.
- `faults` are the kinds a mark takes, each its key, its short name, its whole name and
  its group; one of the group `old` is shown where it was given and offered no more.
  Without them stapes' own stand (`ownFaults`), and three are always there: `sound`,
  `other` and `right`.
- `asks` are questions of the whole set, or of the cuts `of` names.
- `clips` are the cuts: `key`, `title`, `facts`, `secs`, `group`, `groupWords`, `made`,
  and
  - `sounds`, whole files of one length in the set's folder, each a `name`, a `what`
    and its files by speed in `src`, `"1"` its own and any other made ahead;
  - `lanes`, a line each, a note `[start, end, key, strength, words]`, and `hits`, a
    drum each, a hit `[second, strength, words]`, in the cut's seconds, a strength 0
    to 100;
  - `by`, the notes and hits that are a sound's own, by its place in `sounds` from 0,
    on the same rows; a sound not in it shows the cut's.

What is said goes to `stapes-notes.json` beside it (`saidSet`, marks.go) at once, a
file beside its place and a rename, times in UTC: the `page` (`note`, `answers`,
`done`), and of each cut spoken of its `verdict`, the key of a choice, its `note`, when
each was `updated`, and its `marks`. A mark is a stretch, `t0` to `t1`, a `fault` or
none, `text`, and how it came: `by` a `note`, whose `notes` say which, a hit's with no
`key` and a length of 0; `drag`, drawn; or `key`, made as it played. A stretch may hold
notes too, or say which line it is `about`. A file of it that does not read is refused
and stays. A `notes.json` there is another program's, and never written.

## 3. MIDI

MIDI goes through the library's one table, `midiInstruments` (library
[§8](https://github.com/lixenwraith/audio/blob/main/doc/audio.md#8-midi-files)): `write <pattern|song> <file.mid>`
writes a pattern or a song (`WriteSongMIDI`, `WritePatternMIDI`), and `load` and
`merge <file.mid> [name]` read a file as patterns and a song (`MIDIScore.Song`)
in its first meter, which the transport takes as a song played does (`meter`,
`SetMusicMeter`), a bar of another meter or tempo naming it at its head
(`"2/8"`, `"72bpm"`), which `song` lists and `song play` sets at the bar line. `truth` and `corpus <dir> from` read `ReadMIDI`'s transcript. Stapes turns the
phrase fill off (`SetAutoFill(false)`), and its mixer mutes slots and tracks and
solos tracks (library
[§6](https://github.com/lixenwraith/audio/blob/main/doc/audio.md#6-mixer-buses-mute-and-pause)).
`binaural` lays the library's binaural bed under what the transport plays
(`SetBinaural`, the same section), by a carrier, a beat and a level, and takes
it away: the one thing the stream's two channels differ by, and in no offline
render, so a corpus and a bench are the bytes they are without it.

## 4. The rip's verbs

Over the library's rip (library
[§9](https://github.com/lixenwraith/audio/blob/main/doc/audio.md#9-ripping-a-recording)), stapes' verbs:

- `rip` adds a rip's patterns to the document, dirty, and sets the transport's
  tempo, meter and key, so a slot plays the estimate at once, and says the
  tempo a player reads where the meter's beat is not the quarter (a 3/8 at 73
  is eighth 146, `Meter.FeltTempo`); `rip ... bpm <n>`
  pins the tempo alone, `rip ... meter <n/d>` the meter (`Ripper.Meter`),
  `rip ... lead` names the rule that picks the melody (`Ripper.Lead`), and
  `rip <file.mid> <name>` reads a MIDI file as a rip (`MIDIScore.Rip`). A
  recording's rip leaves each line on the voice the front end heard
  (`takeRip`), and `fit` searches each line's genes and wave for the nearest,
  seeded with that voice and every registered one: around each note it
  listens to, the recording against the line's notes there on the
  candidate beside the other lines' on their voices and the drums' hits on
  the kit, each part at a gain of its own (`fitDistance`, `mixDistance`,
  [Rip design §2](rip-design.md#2-stages)), then holds what it found to the
  voice heard (`keepHeard`): on the heard wave where the best the search
  scored there lies within the wave's bar of its best, then each gene put back
  to the heard one where that costs the measure less than the gene's bar,
  in rounds until none goes back (`holdHeard`), the bars the root's
  `ripbars.toml`'s or the built-in (`holdBars`), which `fit` and `refine`
  name, every bar fitted on generated loops by their labels' genes
  (`bars`, [agent notes](agent-notes.md#the-rip-and-its-truths)),
  a recording read as voice fitted free and every line of one read as a guitar
  held to the string, as `fit ... wave string` holds it (`ripKinds`,
  `heldWave`), at the sizes its words name (`fitWords`: `notes`, `pool`,
  `generations`, `seed`), on the wave `wave` names its genes alone; and
  `genes` says a voice's wave and genes as a label states them
  (`VoiceDef.Genes`).
- `fits` reads that search against voices that are known: each loop of a corpus
  directory that kept its audio is ripped and fitted as `rip` and `fit` do it,
  its kind unread (`Session.ripper`, `fitVoice`), or with `given` each voice the
  label states is a line fitted on its own notes at the label's tuning, nothing
  ripped, so the measure is read apart from the rip. A row a line (`fitRow`)
  says whose line it is, the label's voice that plays most of the line's notes
  that match a labeled note (`lineOwner`, `MatchNotes` timed, a voice a wave and
  its genes), its share of those notes and of the notes listened to (`windows`),
  and four distances by the fit's measure (`fitDistance`) on the notes the fit
  listened to and on the line's other notes: the voice the front end heard, the
  best seed, the fit, and the label's own voice, rebuilt from its genes
  (`VoiceFromGenes`), played at the same notes. The label's own voice nearer
  than the fit is a search that stopped short; the fit nearer than it is a
  measure that prefers another voice. A loop is a file under its audio's
  checksum, so a run keeps what is there and `part k/n` needs no numbering;
  `fits.json` names the sizes, the wave held, the bars and the weights, or
  `given`, and a row the wave the front end heard and, where it heard one, the
  search's end before the hold: its best's wave and genes, and the measure's
  rise with each gene put back alone to the voice heard's and on the heard
  wave's best. The search draws its candidates from one seeded stream and scores
  them side by side, so a seed's rows are the same on any number of cores
  ([todo](todo.md#close-the-rips-loop), item 9, for the one way they may not
  be).
- `bars <file> from <fits dir>...` fits the hold's bars on those rows, ripped
  through the root's models with no wave held, and writes them as a root's
  `ripbars.toml` holds them, with the sha256 of the notes model's file they
  were fitted through (`fitBars`): each gene's bar the middle of those at which
  the hold's first round, from the search's best, brings the gene nearest the
  labels' over the lines whose label's wave reads it, or the least that puts
  every line back where that is nearest; the wave's where the labels' waves
  are named right on the most of the lines whose search ended off the heard
  wave. `bars <file>` writes the built-in ones.
- `agree` compares two rips of one piece (`MatchNotes`); `truth` scores a rip
  against notes given as text or a tapped rhythm (`ParseTranscript`), a MIDI
  file (`truth <name> <file.mid>`) or a corpus loop's label (`truth <name>
  <loop.json>`, read as `tune ... truth` reads one), first every note as one
  line by pitch and onset (`Agreement.All`, the `notes` row), then by line,
  counting the notes heard by level as well (`NoteLevels`); `timed` matches a
  truth on the recording's own clock, its notes and its hits (`MatchNotes`' and
  `MatchHits`' `timed`: no map, no transposition); a
  MIDI file's parts past its melody, under and bass count in the melody
  register as one line, or the bass under E3, in an `every part` row. It prints a
  `bars` row for a MIDI file's bars, placed as its notes matched
  (`MIDIScore.Beats`), or a JAMS file's beats, a truth of beats
  alone (`truth <name> <file.jams>`, `ReadJAMSBeats`): the rip's bar lines
  against the downbeats and beats given (`MatchBars`), with the beats before the
  first downbeat and after the last it lacks (`truthCount.edges`). A label is read past
  them too, a row a reading it gives (`readings`, `reportReadings`), audio's
  over the notes and hits matched, an end past the recording read at its end
  (`Agreement.Until`, `Ends`, `Levels`, `Parts`,
  `HitsAgreement.Levels`) and against its key and chords (`MatchKey`,
  `MatchChords`), a key's miss by its kind on a line beside (`keyMissed`): its
  notes filed under their track, `part` and `instr` joined,
  as a slot's tracks share their part's name and an overlap's instruments
  theirs (`corpusLoop.notes`), its key where its root is over MIDI 0, as no
  recording's or overlap's is, and its chords each to the next one's frame, the
  last to the loop's end (`corpusLoop.said`); a velocity of -1 and a note in no
  part give none, and a last line names what the label gives none of. What it leaves
  open, a note or a hit in its `left` and a part's stretch in its `unasked`, is parted
  from what it asks (`corpusLoop.open`), and once what it asks is matched, the rip's
  notes and hits left over there are taken out of the agreement (`openTruth`); `tune
  ... truth` counts by the same. Every truth ends with
  the rip's stages read against it (audio's `ReadStages` over `Rip.Stages`,
  which the session's rips keep, `stageLines`): the notes lost by stage, why the
  strikes refused those they lost, the notes added, the ends wrong and the hits
  lost and added. `notes` lists a transcript, each note's brightness with the
  unmeasured counted, `notes <name> <file.mid>` writes one (`WriteMIDI`) to
  correct in a sequencer, and `notes <name> <file.wav> sampled <dir>` plays one
  on NSynth's notes in `dir` (`sampledRip`), so an ear judges its notes and not
  a voice: each line on the instrument of who plays it (`sampledPlayers`,
  `playLines`), a score's note on its program's family's where that table
  holds one (`programFamily`), each note shifted from the nearest recorded
  pitch and cut into its release as `corpus ... sampled` plays a part, the hits
  on the kit's own sounds, each as long as the rip says it sounds
  (`RipHit.Length`), no room or effect after.
  `corpus <dir> from` labels a file's other drum strikes (`MIDIScore.Struck`)
  as onsets alone.
- `live` drives the library's stream over a file (`RipStream`): `Write` a
  block at a time, as fast as they go or paced by the clock, the bars `Bars`
  gains said as they freeze against the samples fed, or paced against the
  clock; `Close` ends the stream's rip and `Final` is the offline rip, which
  `rip`'s registration takes (`takeRip`). The measure is the stream's rip
  against it: `MatchNotes` counted every note once, `MatchBars` with the
  offline rip's bar lines and beats as the truth, and the process's CPU over
  each (`getrusage`, so the mixer's and a screen's are in it).
- `rip` listens with the root's `rip.toml` when one is there; where the root
  holds a set for a kind of sound (`rip.<kind>.toml`, `loadKinds`), a recording
  is ripped once, its kind read from that rip and its frames (`kindOf`: `voice`
  or `guitar` where the frame model's family head gives that family half or more
  of the frames something sounds in, `familyShares`; `drums` where the rip holds
  hits, but under such a family only at 49.1 hits a minute or more, `kindDrums`),
  and ripped again under its kind's set, with no drums where the family
  overruled the hits (`readKind`, `dropDrums`, as `rip ... nodrums`), the model
  hearing it once (`Session.hear`), or not at all where `rip ... frames <dir>`
  finds its frames kept in the folder: `tune ... truth`'s and `rows`' own, by the
  same name (`framesFile`), so the rip is the one a hearing gives, and a recording
  or models the folder does not hold are heard and kept there: 300 recordings of
  20 s took 43 minutes of a core heard and 3.6 read back, their transcripts the
  same files. One longer than the twenty minutes a rip hears is heard each time
  (`keptFile`), as `rip` cuts it before its rate is changed and a list's take
  after. It hears with
  the root's `ripframe.bin`, and the notes from its `ripnotes.bin` when that is
  there, which `tool/rip-train` trains on loops stapes exports (`corpus`); `render` writes what the slots hold to a WAV through
  `RenderMusic`, so an estimate is heard without a device. The root's
  `ripjudge.bin` is the rip's judge (`Ripper.Judge`, loaded with
  `LoadRipJudge` under the front end's `Weights`): `Session.ripper` carries
  it, so `rip`, `live` and what `truth` scores run under it, and `tune ...
  truth` rips its recordings under it; `bench` and `rows` do not.
- `rows` writes what a judge is fitted on: each recording of a truth list, or
  each loop of a corpus directory that kept its audio against its label
  (`truthSources`), ripped with no judge and the strikes read with their rows
  (`Ripper.Strikes`, `Rows`), each strike labeled by `rightStrikes`: the
  library's matcher run over the reported strikes and then over the dropped
  against the truth notes left, the truth placed by the map the rip's notes
  fit (`Agreement.At`). A recording is a `.rows` file, laid out as a loop's
  frames, and a `.json` of its strikes, named by the recording's checksum, so
  a run keeps what is there and parts need no numbering; `rows.json` names
  the row and the digests of the heads it reads, of the notes model and of the
  frame model, and a directory of another kind is refused.
- `tune ... truth <list>` searches with `lixenwraith/genetic`'s generational
  engine, the current set seeding the pool, the thresholds the loaded models'
  decoders read (`modelGenes`), the rest held, against recordings, a line
  `wav<TAB>truth[<TAB>condition[<TAB>[timed] [drumless] [pieces]]]` each, from a
  pool drawn near the current thresholds (`search`'s `near`); over no
  generations it searches nothing, a reading: each condition's figures under the
  current set, before and after alike, and no set written. A truth gives
  notes, and may give drum hits (a `.mid`'s drum channel, a corpus label's, by a
  kit's five drums where its line says `pieces`, `byPiece`) and bars (a label's
  alone, its `beats` and `downbeats`, `corpusLoop.grid`, a recording's from
  its list's beats, GuitarSet's its JAMS files' `beat_position`; a
  transcription's `.mid` holds its writer's default signature). Each
  condition then carries up to four scores (`truthCount`, `scores`): its
  notes' F1 by pitch and onset, its drums' F1 (`MatchHits`, as `truth` counts
  them), its strikes' F1 by instant (`countStruck`) and its bars, the mean of
  two shares (`MatchBars`): the downbeats
  given on a bar line of a rip whose bar is the given's length, and the beats
  given with a beat of the rip's on them, so a bar of the given's length over
  beats not its own, a 12/8 read over its dotted quarters, scores two thirds.
  A truth knows the drums
  (`truthTake.drums`) when it is a label, gives hits or its line says
  `drumless`: a hit heard that it does not give is heard and not given, so a
  recording without drums takes from its condition's F1. A condition that
  gives no hit scores by `drumScore`, the F1 of a rip that heard those hits
  beside every hit as many minutes hold at the list's own rate, the hits a
  minute its recordings with drums give (`hitRate`): 2g/(2g+h) for h heard
  against g, one with none heard, and what the same hits cost pooled with a
  recording as long heard whole. A list that gives no hit has no rate and no
  drums' score. Where the models hear what is struck, a rip's strikes
  (`Rip.Struck`) are counted against every one a truth gives, a `.mid`'s drum
  channel's or a label's events at `midi` 0, on a line or on none
  (`corpusLoop.strikes`), by their time alone within the hits' tolerance
  (`MatchStruck`): over instants (`Instants`, at the rip's `onset_gap`), which
  is the score, and each given strike asking a hit of its own, which one hit an
  instant cannot reach and whose most is said; the lines' hits are counted the
  same two ways beside them, and where none is given the strikes score as the
  drums do. A set scores their mean:
  each is a share of one capability, none converts into another, and the
  guard holds each, so a set that takes more than `guard` from any one at the
  start scores under zero (`guarded`) and is never written. `weigh` adds the
  readings it names (a word a row of `readings`, `loudness` the notes' and the
  hits') to a condition's scores where its labels give them, none unless asked,
  and each condition's readings are said before and after, weighed or not, and
  those its labels give none of. Of the genes the search moves, `release` is
  read by nothing but where a note ends, in the strikes' `until` and the glide
  follower: no F1, drums' or bars' score sees it, save where the installed
  scores' rows read a kept note's ends, and the ends reading does, as the parts
  reading does where a note's length moves the parting, which holds no two notes
  at once on a line. The key moves with its own genes (audio's `key_bars`,
  `key_bar`), which no search here moves, and with the
  bars it is read over, the chords with the bars' genes and the key, which the
  bars' score sees, and the hits'
  loudness with `onset_min` and the bars, which the drums' F1 sees.
  With strikes given `onset_min` is searched too (`drumGenes`), and `struck`
  where the models hear them, with bars the tempo's
  prior, combs, cuts, `tightness`, the bars' weights, the meter's margins, the
  joint path's costs and levels and the grid's choice (`barGenes`). Each
  condition's `grids` line counts its rips by the path that decoded their grid,
  the tracked, the joint or the cues'. `genes` frees of these those
  it names alone (`parseGenes`), a gene by its key in `rip.toml` or a part,
  `notes`, `drums` or `bars`, by its genes (`geneParts`), every other held at
  the current set, so a part is searched apart; a name it does not know is
  refused with those it knows, and a word that leaves none free. A search that
  names every part draws what one without the word draws. It says the genes
  free before it starts, a whole part by its name, and last, once it writes a
  set, each gene that moved, from and to as `rip.toml` writes them. Each
  condition's stages follow its readings (`truthCount.stages`); a take of a
  kind the root holds a set for is ripped under that set, as `rip` rips it
  (`truthTake.kinds`), so a root with such a file reads as the app does and a
  search leaves that kind's takes where the file puts them;
  and the search's best has each gene whose move the score does not see,
  put back alone, back at the start's (`settled`), since a pool moves genes by
  chance and a model without the heads or loops under six bars sees only some
  of them. `tune` without `truth` refuses: nothing tunes audio's analysis, the
  tests' harness alone. The front end's `Hear` ignores the
  parameters searched, so each recording is heard once (`heardOnce`) and a
  candidate pays the decoders alone; `frames <dir>` keeps what was heard
  between runs, a gob of the `RipFrames` named by the checksums of the
  recording and of the weight files (`Session.earSum`) and `-ear`, the mark of
  the ear audio hears a recording in hand with; one kept by a build that heard
  it whole, without the mark, is refused by name, and one that lacks the kit's
  pieces the models give (audio's `RipFrames.Pieces`), kept before they were
  read, is heard again and kept whole (`lacksPieces`). A recording whose passage the
  ear lifts to its own level (audio's `RipLift`) keeps its frames under the lift's
  checksum too, so none an ear that lifted it otherwise, or not at all, kept is
  read for it. Beside the frames lies a record of the pair that heard them
  (`keptPair`): each weight file's checksum, and what the front end says through
  it of a fixed sound (audio's `FrontEnd.Print`). `half <dir>` takes from such a
  folder what a model the two pairs share gave, the other alone hearing (audio's
  `HearHalf`), the frames kept the same to the bit as the pair's heard whole: a
  round trains one model of two, and the notes model is over four fifths of a
  hearing. It says how many it took so, which model's and where, and refuses one
  whose models are neither of the pair's, whose shared model another front end
  heard through, or that says nothing of them. 54 recordings, 17 minutes of sound,
  read on six cores took 12.5 s so and 54.5 heard whole. What a rip reads of a
  take (`takeSound`), its samples at the rip's rate and its frames, some 450 kB
  a second of sound, is held after its first rip in the list's order while
  `hold` has room (`truthTake.held`); every other take is read again as each
  candidate rips it (`truthTake.sound`), its recording resampled and its frames
  read back from `frames <dir>` or heard again without it, the bits held, so
  every candidate scores the same. That costs some 1 ms of a core a second of
  sound where a rip takes some 20, and a model's hearing again many times that;
  a take that cannot be read again ends the search with its error, writing
  nothing. The collector lets the heap grow to twice what is live, so a run
  under a memory cap sets `GOMEMLIMIT` under the cap. A run takes the threads
  the process is given (`GOMAXPROCS`) as one budget of genetic's workers
  (`WithWorkers`) that every phase shares: the recordings are heard as many at
  once, each held in the list's order once those before it are, none heard
  more than the workers ahead of them, and one that several rows name heard by
  the first, the rest waiting to read back the frames it keeps in
  `frames <dir>`, so what it holds and says is the same on any number; a
  candidate counts its takes at once (`conditionCounts`) and sums them in the
  list's order, a score the same to the bit; and the engine's candidates,
  `settled`'s genes and the read-back run on the same workers. Its
  memory follows the threads and the hold, a recording in hand a worker beside
  those held. `BenchmarkTuneTruth` fits over 16 rendered loops, 122 s, heard
  through random models of the trained shapes, a pool of 12 over a generation,
  before and after on a machine of four threads (`-cpu`), the median of seven
  runs at one thread, whose spread is 13%, of three at four and one at eight:

  ```
  threads   seconds         threads busy    peak MB
            before  after   before  after   before  after
  1         68.4    69.1    1.00    1.00    352     359
  4         29.8    19.0    2.80    3.88    362     644
  8         33.8    21.6    2.50    3.88    395     871
  ```

  Before, the recordings were heard one at a time, 75% of a fit on four
  threads. Its CPU is the models' layers, the notes model's cells about half
  of it, and audio's decoders; stapes' own code is a sliver of it.
- `compress` gives a first bar that starts partway the beat of the bar most
  like it (`Rip.MendPickup`), runs the grouping (`Rip.Cluster`) at each part's
  threshold (`compressPercent`), refines the assignment with
  `lixenwraith/genetic` under a term for the patterns in use, registers the
  drums matched to the recording's (`Rip.Kit`, `<name>_kick` ...) that the song's
  `kit` names, rips the song's render back on the song's own grid
  (`Ripper.Grid`) and scores it against the rip; `song` shows, renders or
  conducts a song through the live sequencer on its kit (`SetKit`), the
  transport keeping a played song's, or renders one line of it alone, the
  instruments named after the file.
- `refine` closes the loop: the voices fitted again at four times the fit's
  size from those the models heard, kept where the song's total rises, then in
  rounds searched by the song, with `Fidelity` as the fitness and no note
  moved, each voice held within a tenth of its tonal floor, the fit's own
  distance from the recording's notes, so the score of the mix does not drift a
  voice into one that fills the mix, and to the voice heard and its kind's wave
  as the fit holds it.
- `bench` grades the loaded models, refused with none, on fresh loops arranged as
  `corpus` arranges them, each at a steady tempo from a bar line, clean
  and augmented (`corpus ... aug`), and with `meters` each meter apart, the loops
  in the corpus's seven meters by its shares, so the bars of a loop match its
  meter (`ExpectedRip`'s). With `sampled <dir>`, both play half of a loop's
  tonal lines on NSynth's recorded notes in place of the voices: an instrument
  whose pitches reach the line's notes within three semitones, each note shifted
  from the nearest, cut into its recording's release at the note-off, mixed
  against the rest of the loop, and labeled with no voice.

[Rip design](rip-design.md) is where the rip is going from here.

## 5. The rip view

Rip, the TUI's place where a recording becomes a song (`tui_rip.go`, the
[README](../README.md#tui) its keys): Tab from Synth lands on the rip the list's
selection is of, else on Rip as it was left, at first the row of rips
(`ripNames`), this session's and an earlier one's whose patterns the documents
hold, and Tab from Rip on Synth as it was left. The row's cursor is no state of
its own: it is on the rip the view shows, or on the plus (`ripSel`), so a rip
that goes takes it along. Every key is a command line through `Execute`, so a
script does what a key does: `hear` for Space and `r s n`, `rip` for the line a
rip is asked for on, `rip ... again` for a correction, `compress`, `fit`,
`refine`, `song` and `notes` for the rest.

- The view lays a rip of the session out (`ripLanes`): `Rip.Notes` a lane a
  line, the bass under the lines, and the bars' hits a lane a drum, on steps of
  the rip's own beats (`axisOf`: a beat's sixteenths between `Rip.Beats`, the
  nearest beat's length outside them), so the cursor's step is a time
  (`ripAxis.at`) the keys hear from.
- A rip is drawn as a stack of rows (`ripRows`) in the order a rip runs: the
  sound, the grid, each stage of `Rip.Stages` that did something
  (`stageLanes`, a lane a kind of change, a cell counting them), the lines, the
  bars, the patterns and the song. A row has three depths: what it holds of the
  whole rip (`ripRow.whole`), what it holds at the cursor's cell (`ripHere`,
  `t`), and its lanes under it with the keys in them (`ripView.open`, `Enter`),
  one row opened at a time. The session asks every rip for its stages
  (`Ripper.Stages`). A finished rip keeps no frames, so the bands and what the
  models heard have no row, and a live one draws none of the stream's own reads
  (`Frames`, `Open`), only how many bars are still open.
- A rip says how sure it is of nothing, so stapes measures its doubt
  (`ripDoubts`, doubt.go), a span of bars at a time (`ripDoubt`), of a recording
  and never of a score: the player, in a bar where two or more of its notes
  over the bass, and a quarter of them or more, were heard by a front end that
  named no family of them surely (`unsurePlayer`, `RipVoice.Family` "", each
  given the line of the family it said most of or of the note told nearest
  it), where the rip has two lines or more (`playerDoubts`), and the beat,
  over two bars at a time, by the rip's strong onsets: its strikes of no
  pitch as the front end timed them, and the starts of its notes at its
  median velocity or over that do not glide, each a phase on the steps of
  its beats (`onsetPhase`). A front end reads onsets early or late alike
  throughout, so a span is held to the rip's own phase, and is in doubt where
  its onsets hold to one three tenths of a step or more off it, as a beat
  misplaced there would, or to none, as onsets on no grid would; a rip
  whose onsets hold to no phase on the whole doubts no beat (`beatDoubts`).
  Rips of steady loops through the tests' analysis, whose onsets are loose,
  doubted 2 spans of 18 loops. The lines row and the grid's end in a `?` and the span the
  cursor is in or comes to next, a `+` counting the rest (`doubtMark`), and on
  such a row the line over the keys says what the rip is unsure of. A row with
  no doubt marks nothing. `doubts` (`cmdDoubts`) prints the same spans for a
  script, or every span it measures. `y` on the grid's row in doubt starts a
  beat's pass (`tapPass`, tui_pass.go): the recording heard from the bar before
  the span, `b` reading a tap, one each beat the bar is felt in (`feltBeats`),
  by the clock from the hearing's start (`tuiNow`), `space`
  hearing it again, `Enter` running `pass ... beat` with the taps and `Esc`
  dropping them. The span is heard from the bar before to the beat after it,
  however long (`hear ... to`), and a tap is read as it is pressed less a
  mixer period (`tapLate`, `buffer_ms` or the engine's 50 ms), the wait a
  buffer has before it sounds; the device's own wait after that is in it.
  `y` on the lines row in doubt asks on the line which line plays those notes
  (`playerPass`), and `Enter` runs `pass ... player` with the answer. A pass
  settles its bars' doubt of its kind. The passes kept are the `you` row over
  the grid (`rowYou`, `youLine`), its lane a mark at each tap or note given a
  player (`youLane`, `ripPass.at`), and a row a pass changed ends in `‹ you`
  and its span where no `?` stands (`ripRow.passed`, `passedMark`).
- A rip's change is an edit undo steps back over with the patterns it wrote:
  `takeRip` keeps the rip it replaces (`noteRip`), and the edit puts it back
  (`ripsEdit`), so `^Z` takes back a pass or a rip again, and the first rip of
  a name goes with its patterns; `^Y` makes it again. The rips kept so of one
  recording hold its samples once (`dropRips`). Undo gives the documents back
  and no more, so the TUI reads whose a song is from what they then hold, and
  how a rip stood with those voices, kept by the rip (`madeState`, tui_made.go),
  and puts a transport that stood at the rip taken back at the one that stands
  again (`followRips`).
- A load whose patterns are another rip's of the name in hand, or another state
  of it, as its record says, gives that one up (`letGo`), a merge where the
  other's record made more of what is then in hand (`letGoMerged`), and undo
  gives it back (`undoGives`), as it takes back the one its record brought
  (`ofItsLoad`). A script goes by what its edits did (`editsSince`), and a rip
  it brought back is as one a typed `reopen` did (`scriptBack`). A rip ahead of
  its own document's record, by a fit, a song or a pass that moved no note,
  stays as that document comes back; loaded over itself, the document gives up
  the pass. A song is made on the fitted voices the sounds' document still holds
  (`voicesThere`).
- A live rip's stack fills as it is heard. Where a screen asked
  (`Session.liveWanted`), `live` lays the rip out on its own goroutine each time
  a bar freezes (`liveShow.lay`), reading the level only of the sound after the
  frozen bars, and hands the screen a copy without the notes the stream still
  revises (`Session.live`, loaded each tick). The screen draws it with a rip's
  rows (`drawStack`) and moves about it with a rip's keys (`liveKey`,
  `ripView.move`); the patterns and the song wait for the whole recording. The
  cursor follows the newest frozen bar's end, or in the sound's row the sound
  heard last, until a key moves it (`ripView.follow`), and `G` follows again.
- `hear` plays on the engine's deck (`player.go`, library
  [§6](https://github.com/lixenwraith/audio/blob/main/doc/audio.md#the-deck)),
  which keeps the time: `Session.heard` holds what is set, which sound, the
  balance, the level, the speed and the loop, and `heardAt` reads the moment. A
  rip's sounds are made once each, a row of `heardSounds`, and kept on the rip
  (`ripped.made`) with what they were made of, so an edited song or another folder
  of notes is made again and nothing else is; those made are all on the deck, so a
  switch is a change of levels. A recording is its file's two channels, read again
  while its checksum is the one ripped, else the one channel in hand; the song's
  first bar lies on the rip's, and its bars stay within 30 ms of the rip's own
  over a take whose beat moves. Two rips of one recording share its clock
  (`sameRecording`).
- A rip's lines and drums are channels (`ripped.mix`, channels.go), by the names its
  lanes have. Its notes are made a track each (`noteTracks`): a line on what its
  channel names, else its player's recorded instrument (`sampledPlayers`), else a
  voice of stapes' own (`ownPlayers`), so a root with no recorded notes, or a set
  that lacks an instrument, is heard all the same and says on what. Its song is
  rendered once a line and a drum (`songTracks`), by the instruments its patterns
  name for each, and the tracks add up to the song. So a mute, a solo and a level
  are a track's level on the deck in both, set once and held (`setChannels`).
- A recording opened with no rip (`openSound`, `Session.opened`, by its whole path)
  is a rip of no note on a beat a second (`ripped.plain`), so one view shows both:
  its stack is the sound's row, its ruler the seconds.
- The notes a file gives of a recording (`cmdLabel`, label.go, a row of `noteForms` a
  kind of file) are a rip too (`ripped.given`, `givenRip`), of the recording's
  samples, on the bars of the rip they are laid beside, else on the seconds. No verb
  that works on a rip of the session finds them: they are heard, drawn and given
  channels under their file's path. A drum keeps the file's name for it and plays on
  the sound nearest that name (`drumsLike`).
- A cut of a set is notes on a recording too (`openCut`, review.go), its sounds the
  deck's by their names (`ripped.takes`) in the place of a rip's recording and song, and
  the notes of each its picture (`ripped.pictures`), shown as that sound is heard. One
  cut is held at a time, its sounds read side by side as it is taken in hand; the rest
  of the row of rips is names. The cut's own pictures stand beside it as rips do
  (`pictureNamed`), so one model's notes are drawn against another's.
- What is said of a cut, a rip or a recording is one kind of record (`told`, marks.go),
  a mark made whole and kept before its kind and words are asked for, so that leaving
  the line loses nothing. A mark on nothing chosen is the 0.3 s just heard, in the
  recording's time and so shorter when slowed. The `marks` row has a lane more for each
  mark another lies over, so that each can be gone to.
- What follows a line that runs behind the screen, as the cut's sound does `review`, is
  a line of its own run once that has ended (`tuiApp.next`, `goOn`).
- What is of one recording stands beside what is shown (`besideOf`, tui_beside.go).
  Going there (`flip`) keeps the second under the cursor and at the screen's left, and
  the zoom whose cell holds nearest as long, whatever bars the other has; the deck's
  clock is the recording's, so the sound goes on. What differs is read by the matching
  `truth` and `agree` use (`MatchNotes`, `MatchHits`, both timed), which `layBeside`
  only words and draws: a pair starts apart from 30 ms on (`movedBy`), and is as long
  within the bounds the `ends` reading has. A pair is another player's only where one of
  the two lines is named in both, as a melody and a guitar are two names and not two
  players.
- A cell holds as many steps as the zoom says, a fraction of one under a step
  (`cellSteps`, tui_wave.go), and the cursor is a step and its share, so the same
  axis serves a bar a cell and 2 ms. From a step a cell up a note is drawn on the
  steps it is rounded to, and under that where it was heard (`ripMark.ends`).
- The sound's row draws the wave of what is heard (`waveLanes`): peaks kept over 64
  frames, 1.5 ms, of the recording's channels and of each line's track, added up as
  the lines are heard, so a mute shows. The wave is as high as each cell's peak is of
  the loudest.
- The sound's row is a spectrogram instead while `ripView.spectrum` holds (`bandLanes`,
  tui_band.go): bands of one width in pitch from 40 Hz to 16 kHz, as many as the
  screen has rows left for, a lane each, so the keys that go from lane to lane go from
  band to band. A cell is the loudest its band is over it, read through a window of 93
  ms, or as short as 23 where a cell is shorter than a quarter of that, and drawn from
  56 dB under the loudest of the sound on. A band heard alone is the deck's filter
  (`SetBand`), kept until it is lifted, whatever is heard next.
- The mouse is asked of the terminal while Rip shows a rip and given back elsewhere
  (`mouseMode`, tui_mouse.go), for a terminal that reports it takes its own selection
  away. An event is read against where the last frame drew its lines (`ripDrawn`),
  and does what a key does.
- The cursor is the deck's place while the deck holds what is shown
  (`followSound`, tui_hear.go), read at each frame drawn, and a key that moves the
  cursor seeks (`hear at`). A tick comes three times as often while the deck plays,
  so the line moves; a frame that changes nothing sends nothing.
- Space plays what was heard last (`ripView.src`), the recording before any, stops
  what sounds, and goes on from there (`hear on`).
- `rip ... again` rips in the place of its name's rip (`takeRip`): the new
  rip's voices validated before the earlier patterns, voices and rip give way,
  so one that fails or hears nothing leaves the earlier standing and says so.
  What a stray key could start for minutes asks on the line first and Enter starts
  it (`askLong`): a correction of a recording, `c`, `f` and `F`. Over what a hand
  edited since, a difference from what a verb wrote (`ripEdited`), the line says
  that instead (`overLost`).
- The line a rip is asked for on (`promptRip`) reads what a sound's file says of
  itself alone (`ripAbout`, `soundForm`), before it opens and again at Enter, and what is
  typed as `rip` reads it (`ripLineOf`, `readRipWords`), so what `rip` would
  refuse after minutes is refused over the line at once, the line open again on
  what was typed. `rip` refuses a word that is none of its own, where a rip of
  minutes would else run without it, and refuses before reading a recording
  whose rip would hold more memory than the system has free (`roomFor`: 4 MB a
  second heard, twice the heap's peak measured, beside the file and its
  samples); a long verb that panics says so in words while the session goes
  on.
- After a restart, a rip's patterns and song are in the documents. Saving the
  patterns keeps a record of each rip of the session (`keepRipRecords`,
  riprecord.go) in the root's `rips` folder, a JSON file a rip: its file and the
  recording's checksum, its words, the rip, each line's voice as heard, its
  passes, and the checksum of each entry it made (`Made`), empty for one a hand
  edited or made beside them. One of another recording, or saved with another
  document (`Doc`), under a name taken stands beside it (`recordPlace`), a
  document the TUI saves under another name takes along the records of its rips
  not in hand (`carryRecords`), and a record that cannot be kept is said and
  stops no save. A rip whose patterns the documents hold and whose record lacks
  a correction, a pass, its song or its voices is owed one (`recordsOwed`): `^Q`
  asks over it and `^S` writes it. `reopen <name>` (`cmdReopen`), and Rip when
  it opens the rip, bring it back whole from the record whose entries the
  documents hold, of several the one they hold most of (`ripRecordOf`), the
  recording read again, with no rip run and the documents as they are; a
  recording gone or changed since, known by its checksum, or a record of a later
  version (`ripRecordVersion`), is refused and the rip stays an earlier
  session's. A record holds no undo: it starts from the reopen, as the line then
  says. Only `records del` removes a record. With no record the view says the
  transcript and recording went with the session, and `0` asks the line for the
  recording `compress` named in the song's `desc` (`ripDesc`, `ripFrom`).
- `pass` gives a rip of this session a listener's pass over a span of its bars
  (`cmdPass`, pass.go), each kind a row of `passKinds`, the rip and its patterns
  written again as `rip ... again` writes them (`takeRip`) and the pass kept on
  the rip (`ripped.passes`), the line that gave it among it, so a script replays
  it after the rip. A rip again under other words is given the passes of the rip
  in its place (`passAgain`), each over the new rip's bars that hold the seconds
  it acted at, its taps, each of the beat it is nearest to, or the notes it
  moved: a beat's whose taps fall a quarter or more off the new rip's beats
  there, or a player's with no note of no sure player left, is said and dropped.
  `beat` rips the recording's samples again (`hearSamples`) on the beats given
  (`Ripper.Grid`, `RipGrid.Beats`): the span's as tapped (`tappedBeats`: a tap
  each, a gap of a beat and a half or more filled in evenly, each bar's taps put
  on the line that fits them best, since the library reads a bar's beats from
  its bar lines alone), and the rip's own around them, each given
  `ripOnsetLeadSec` later, as the library gives a grid's beats back that much
  before the sound it read them from. `player` (`passPlayer`) gives the notes of
  no sure player the span holds to the line named, in a copy of the rip: each
  note's line in the transcript, and its step on the bars where they kept it,
  found at its start's step and its pitch, moved to that line's. The rip's lines
  are its players where the front end names families, the lead picking only
  which is first over the whole rip (audio's `players`), so which line leads is
  no pass: `rip ... lead` sets it.

### Hosts

What a host forces, the verbs and keys the same on each:

- `Esc` over a long verb that can stop (`stopVerbs`, and `hear ... notes`)
  asks, and `Enter` stops it at its next step through the session's stop: a
  search hands it to the genetic module's `Run`, which checks it once a
  generation, a loop checks it between its steps, and a rip's hearing or a
  render runs apart from the verb, so the verb returns at once and the work runs
  out unseen, its result dropped. The verb puts back what it changed (the lead,
  a line's voice) and says what stands. `corpus`, `bench`, `rows`, `truth`,
  `agree` and `wait` run to their end.
- One long verb runs at a time, behind the screen. The screen closes at once
  on `^Q` twice, a host's `EventClosed` or input that ends (`EventError`: a
  hung-up terminal over ssh or on a tty reads EOF), and a verb still running
  goes on on its goroutine, the session its alone: `Session.Running` names it,
  `Session.Wait` waits for it, and `Session.Unkept` says until it ends what was
  unwritten as it started. `cmd/stapes` posts a signal, SIGHUP among them, as
  `EventClosed`, says on stderr what it cut short and left unwritten, and
  exits; a host that keeps the session, stapes mobile among them, waits.
- `hear` and `song ... play` sound on the machine stapes runs on, so over ssh
  on the remote one; with no device there (no backend took the stream) they
  refuse, a song naming the verb that renders it to a WAV instead.
- The memory check reads what the system says is free (`systemFree`):
  MemAvailable on Linux and Android, the free, inactive and laundry pages on
  FreeBSD; elsewhere a rip runs unchecked. A build with cgo off differs in
  nothing here.
- On a raw tty the marks are glyphs a console's font holds: box drawing,
  `▲ ▶ ▼ ↑ ↓ › ‹ · • ○ ● × … —`, the shades `░ ▒ ▓ █` and a running verb's `-\|/`;
  hits are velocity blocks. A terminal of 16 colors, or of none, shows in reverse video what a
  background alone would mark (`unlit`, tui_cells.go).
