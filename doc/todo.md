# TODO

Where stapes may grow. Each item states what remains and the smallest thing that
would close it. Delete an item when it lands; this file is not a changelog.
Source files do not carry TODO comments.

Priorities: P1 is wanted next, P2 is convenient follow-up, and P3 is an idea.

The audio library's own items are in [its todo](https://github.com/lixenwraith/audio/blob/main/doc/todo.md);
the items here change stapes, and the library with it where they name its
files. Stapes imports nothing of vif, on [Android](#android) too: an item here
that meets one of [vif's](https://github.com/lixenwraith/vif/blob/main/doc/todo.md#audio)
links there.

## The rip

### Tune the rip

- Priority: P1
- Affected files: `lixenwraith/audio` (`rip.go`, `rip_test.go`), the root
  package

Audio's `Ripper` ([Audio library
§9](https://github.com/lixenwraith/audio/blob/main/doc/audio.md#9-ripping-a-recording)) reads tempo, bars, key,
drums, melody and bass off a recording under `RipParams`, through
`ripmodels`; [Rip design](rip-design.md) is the whole plan.
The search over the parameters is in place (`tune`), as are the corpus the
engine exports (`corpus`), the frame model and the notes model, their trainer
(`tool/rip-train`) and the front-end seam. What remains, in the design's order:

1. A corpus beyond a bank's patterns: `corpus ... aug codec meters overlaps`
   arranges every loop over the 88 keys in seven meters or lays single notes
   in none ([Rip training §3](rip-training.md#arranged-loops)), and puts a
   room, a mix, saturation, a codec and a tuning off A440 behind it; what it
   still lacks is chance steps graded as optional rather than as misses, the
   generative lead (left out since an offline render plays its first bar as
   the last render left it and labels every bar with its last: regenerate it
   at bar 0 and label it as played), and a few recordings the user plays from
   public-domain scores, with the scores, in the corpus through `corpus <dir>
   from` and held out, so neither a model nor a tuned set learns the
   synthesizer.
2. The frame model's pitch: next for it, real recorded notes as voices of the
   corpus, from the sets the [data rule](../AGENTS.md#data) lets train; the
   constants tuned by `tune` against the truths rather than swept by hand.
   Towers are tried once the heads compete with the strike head. For a rip of
   live music: a bench of the loops through a phone mic, a room and crowd noise
   at 20 to 0 dB, the same chain in the corpus, and the live rip in the hands
   ([Rip live on Android](#rip-live-on-android)). Then: real recordings with
   their notes in the corpus (item 1: `corpus <dir> from` writes E-GMD's, its
   hits moved onto their sound or the recording left out and a hit that draws no
   sound left out of its label, `train.py --mix` mixes them in; still lacking
   drum velocity in the labels, its list saying `none` till a kit's law is
   decided, the lag's and the silent hit's constants read back on E-GMD itself
   (by drummer and session, whether a performance's kits agree, `left.tsv`'s
   hits by key and kit; the fit's rise lies at its rounding edge, -3.51 steps, so
   a drum's norm moved alone by 2 dB moves it or the bound a step, and a kit's
   balance drawn as its level is moves the reach to the whole gap and `lagClear`
   to 1), a lag past half the usual gap between strikes, which reads as a
   nearer one, and a check that drops a render whose hits draw no onset; NSynth's notes play in `corpus ... sampled`, lacking the tempo-synced
   and multiphonic filters `examples.json` allows and a pipeline bench on the 53
   held-out instruments), then more loops, or width 384 (`DIM=384 HEADS=12
   FFN=1024` with the blocks in use, `BLOCK_CONV=15 GATE=gelu`, its weights
   not counted yet), each measured by `bench` on clean and
   augmented loops and by the truths on the recordings, and shipped only when it
   beats the models on both; a hundredfold or more needs a GPU to train and
   would not run in the engine's budget. A vocal line is a line like any other
   to the rip; a voice has a vibrato and a vowel's formants now
   (`tool/rip-train/focus/vocal.toml` draws them), neither a gene, so the fit
   and the models' voice heads do not search them: genes for both once a corpus
   with them has trained, and a real vocal recording held out. Then the
   weights and a tuned parameter set shipped as data, `DefaultRipParams` kept
   for a recording nothing tuned for.
3. Key changes within a recording are outside the rip: a key per phrase (a
   chromatic note is an accidental on its step now). From a model's strikes
   any number of notes sound at once, a line a player where the notes model says
   who plays (audio's `players`), so a chord's inner notes lie on their player's
   line rather than a line of their own.
4. A sustained note with a wide vibrato can still read as two: a model's front
   end reads no tuning, and a vibrato wider than a quarter tone would still
   cross rows. A pitch prior that holds a semitone wobble (a
   higher cost for a one-semitone move than per semitone of a leap, or the
   salience smoothed across the neighbors before the path), measured on a
   rendered vibrato voice, which the voices have now. Through a notes model
   with the cents head the decoder follows the sound across the cells and
   writes one note ([Rip design §7](rip-design.md#7-plan)); left there:
   - A round trained on a `glide` corpus, judged on vocadito by its fragments,
     wrong cells, repeats and how many of its legato steps still read as two
     notes. If a round's head learns little of a glide inside a mix, the
     glides' share of a corpus or a loss that weighs the moving frames is
     next.
   - The stated error is fitted to the offset's miss with the miss's gradient
     stopped, and its own gradient still reaches the features the heads
     share. If a full round shows a cost, the channel reads the features with
     their gradient stopped too: no cost by construction, and an error that
     can only say what the other heads' features hold.
   - One error from validation carried in the weight file, the same margin at
     every reading, was the other rule with no number set by hand. Not taken:
     the miss differs by place, steady or gliding, so one number joins legato
     steps on a steady voice or nothing on a glide. It is the fallback if
     `within` reads well under 63% on real singing.
   - A corpus scoop rises over its note's whole length, since a step's bend
     ends with its note: a scoop that settles early, as a singer's does, needs
     audio's step to glide to a share of its length (audio's todo).
   - A notes model's note heads hear 80 ms either way, in which a sung pitch
     that leaves its semitone and comes back and a new note that stays are one
     picture, the likely cause of singing's wrong strikes. `--init` grows the
     long convolutions, half a second, onto a pass's checkpoint ([Rip training
     §7](rip-training.md#7-the-models)). Left: that pass, read on VocalSet's
     held-out singers against the pass before it, the strikes' F1 at placed
     starts, the strikes over a long tone and the notes with none, and the
     guitar's reading held.
   - A recorded note is placed where its list's `pitch` column names the
     recording's pitch track
     ([Rip training §3](rip-training.md#a-recordings-pitch-track)), and
     `--validate` then prints its gliding, steady and beside rows; left:
     - The runs: GuitarSet's and vocadito's tracks into their corpora and the
       cents head read on that playing, then trained on GuitarSet's (`--mix`),
       since vocadito only measures.
     - A collection with no pitch annotation (MusicNet) stays unplaced. A
       track measured from the audio is taken only by a procedure stated,
       fitted on sound whose answer is known and checked on what it was not
       fitted on, as VocalSet's is; an unchecked estimate (pYIN on a solo
       line) is not: its errors would be taught as the label.
     - `sampled` lines still ask the head nothing: where an NSynth note sits
       in its cell after its shift is not in its label.
     - A recorded note's readings are gliding when its track spans half a
       cell over the note. Not taken: the engine's rule, a frame unlike its
       neighbor, which a tracker's jitter meets at every frame, so the steady
       row would be empty; and a frame moving faster than a rate, which would
       leave a scoop's settled frames steady, where the span calls the whole
       note gliding, but needs a rate and a smoothing set by hand. The rate is
       next if settled frames fill the gliding row on real singing.
     - Two strings holding one pitch at one onset, a unison, give both of the
       score's notes the first string's contour.
5. The decoder's and the parting's constants tuned against truths: the
   stream costs (`streamJump`, `streamLength`, `streamLevel`, `streamSwitch`)
   and the lead rule's default would be tuned on music rather than set by
   hand. The models' thresholds (`strike`, `strike_low`, `strike_again`,
   `release`, `voicing`) are searched by `tune ... truth <list>` through the
   loaded models by pitch and onset, as the mean over its list's conditions
   under a guard, the frames kept between runs ([Rip design
   §7](rip-design.md#7-plan)), a kind of sound at a time (`pipeline.sh fit`).
   Left of it: kept frames outlive a change to the models' code, which
   their names do not hold. It scores the drums and the bars
   beside the notes where a truth gives them, a hit heard where a truth
   knows no drum plays against the drums, and then searches `onset_min` and
   the tempo's, the beats' and the bars' parameters (`drumGenes`, `barGenes`); bars come from
   a corpus label alone, so a recording's want its list's beats in a label
   (`corpus <dir> from`), and a `.jams` truth, beats and no notes, is not read
   yet. It has run on no generated truth of every meter: that run sets the
   bars' weights audio still holds at the values they were written with. Its
   bars score is the mean of the downbeats on a line, given only where the bar
   is the truth's length, and the beats on a beat (`MatchBars`), so the tempo's
   prior, combs and cuts move it on truths of every meter, the guitar's where
   they are the sheets' labels and not their MIDI files. A beat finer than the
   truth's falls on all its beats: a 3/4 read over its eighths as 6/8 scores in
   full, its meter's name alone wrong. Nor
   on loops cut off the bar line: some fit loops are to start a quarter to
   three quarters of a bar in, their beats and lines given as a recording's
   are, so the bars' weights do not learn a rendered loop's start ([agent
   notes](agent-notes.md#the-rip-and-its-truths)); the table reads bars on
   such loops beside the whole ones. What a label says past pitch and onset,
   its notes' ends and loudness, its hits' loudness, its parts, key and chords,
   `truth` reads and `tune ... truth` says by condition, weighing it only under
   `weigh`; `release`, which nothing else sees, is searched so alone. Left:
   GuitarSet's JAMS files hold each take's key (`key_mode`) and its chords,
   instructed and performed, which its labels do not carry; a `.mid` or a
   transcript gives no reading, its velocities and lengths its writer's;
   E-GMD's hits state no velocity (its list's `none`); and a `release` a
   weighed search writes is read on recordings before it ships. A take past
   `hold` is read again for each rip, 4.7 ms of a core a second of sound, 4.1
   of them its resample: samples kept at the rip's rate beside its frames, or
   a resample at 2:1 that low-passes only the samples it keeps (audio's), would
   spare most of it.
6. The pedal: a piano arpeggio under pedal rings three or four notes at once,
   and a model's strikes start every note struck however many ring; what the
   arrangement still lacks is a chord read per beat as the set of ringing
   pitches, rendered as a pad under the lines. The corpus plays a pedal and its
   labels say where each ring ends (`rings`), which no trainer reads yet
   ([below](#the-rings-a-label-states)).
7. The judge as a trained stage ([Rip design](rip-design.md) §7) is built, and
   every pair installed comes with a judge fitted on its rows: `rows`,
   `tool/rip-train`'s `judge.py` and the root's `ripjudge.bin`
   ([a judge](../tool/rip-train/README.md#a-judge)). Left:
   - The fit: a bass line under drums, as recordings are in it, and the row's
     next version, with the note's voice.
   - `bench` grades the loaded models under the installed scores whatever the root
     holds, as a round is benched before a judge is fitted on its weights.
     Where the root's judge is the loaded models' it should grade what
     `rip` hears.
   - `rows` knows a recording by its audio's checksum, so a truth corrected
     after its rows were written is not read again: remove the recording's
     `.json`. The smallest close: the truth's checksum beside the rows.
   - `rows`, `truth` and `tune ... truth` count a note within audio's
     `matchWindow`, 0.1 s, which knows no reach: on the frame grid it holds 8
     frames, the reach measured today, so a placed truth's right strike counts
     wrong only past it, where the lab's check draws hold 3% of starts; a reach
     measured over 8 counts more of singing's right strikes wrong.
   - A count from rows reads apart from `truth`'s decode (the trainer's README
     says why); audio's own open items are in
     [its todo](https://github.com/lixenwraith/audio/blob/main/doc/todo.md#close-what-a-judge-leaves-open).
8. A performance's character, generated: `corpus` draws one by hand,
   accents, swells and fades, a feel and a jitter a part and a tempo's drift
   ([Rip training §3](rip-training.md#arranged-loops)). Left: how loudness
   and timing move in the performances of a set that trains (GuitarSet's
   annotations against a steady grid), measured there and the draws set from
   it, judged as any corpus change, a pair. No round may learn it from a track.
9. A recorded note's velocity is measured from its recording under the
    `measured` word ([Rip training §3](rip-training.md#a-recordings-velocities)).
    Left:
    - The bent voices: the bank's piano and bass, whose hammer's filter and
      knock move with the velocity, and its pluck, whose burst's filter does,
      rise under a dB a dB of velocity, and a filter envelope lifts the pad
      and the lead a little over (`TestAVoicesLevelIsStraightInItsVelocityWhereItsToneIsNot`
      logs each). Their labels keep the velocity they were played at, while a
      measured one is the straight law's, the sampler's: one law across the
      corpus needs those voices' curves, or their tone's move taken out of
      their level.
    - The measure's limits: a detuned unison of saws drifts apart within a
      window and reads under; a ringing note's partial in opposite phase to
      the note's cancels where the high bound cannot see it; a vibrato wider
      than a bin moves a partial within its window. A note another note
      sounds with gets none: on NSynth's overlaps such notes held the bound
      fitted on the fit's instruments and missed it on the others and the
      test split, so a chord's notes and a let-ring line's go without until
      a measure holds there. A ring in doubt rings on (`heardRing`): a note
      sounded again with no gap, or under a ring an octave over it, gets
      none, as does a plucked note struck into a ring loud enough to move
      it; a ring's hidden partial is bounded by the told ones under it,
      which a partial dying slower than those under it would defeat.
    - The measure's cost on a guitar's chords and lines: for each note it
      measures, every earlier ring is walked window by window, and where
      pitches recur an old ring stays in doubt up to that note. GuitarSet's
      00_BN1-129-Eb comp took 39 s of CPU and 326 MB at its peak, giving none
      of its 133 notes a velocity; with its solo, 14m51s on half a core, 442 s
      of CPU, 470 MB and 3 of 204 given: some 44 hours for the set's 360. A
      recording with a by-string file is measured by its strings' ends instead
      ([Rip training §3](rip-training.md#a-recordings-strings)), which walk no
      ring.
    - A chord's notes on the microphone's scale. A string's channel holds each
      of its notes apart, but on GuitarSet's 7,713 notes alone the microphone's
      level over the channel's strays a median 0.5 dB and nine in ten within
      2.1 dB for the same note played again in a recording, every other string
      silent, and 1.6 and 5.1 dB over a string's keys; a ratio by player,
      string and frequency, partial by partial, read on recordings it was not
      fitted on, strays 1.5 and 4.9 dB, past `measuredBound`, so a note with
      others gets none. A measure on the microphone that fits a chord's notes
      with the strings' partials, ends and levels as their shape is the way left;
      the set's original, not debleeded, by-string archive would say whether the
      debleeding adds to the stray.
    - A placed end still lights the release head's target where the alignment
      puts it, and a placed note's velocity is asked about its placed start;
      its onset and its strike ask a rise within its reach. On the
      engine-shapes takes placed as a label is, the release head learns the
      alignment's miss if its peaks agree better with the placed ends than
      with the known ones, the velocity head if it reads a note's velocity
      nearer at the placed start than at the known one, where the strike
      rises and the decoder reads it, each more so pass on pass; then an end's
      own reach, measured as a start's is, asks the release one rise within
      it, and a velocity is asked where the strike rises.
    - E-GMD's list says `none`, so its hits are labeled at -1: a kit's law
      is not the engine's. An empty cell would label each hit at its file's
      n/127, the engine's kits' measure; whether the lab's list says so waits
      on the trainer's reading of whether a kit's stated strengths follow the
      levels its hits sound at, and where they do not a hit's strength
      measured from its sound is the way left. `struckvel` asks a hit's velocity,
      which rendered loops alone give it till then.
    - A hit that draws no sound is told by its own rise alone: a silent hit
      within two frames of a sounding one reads that one's and stays, and a
      room's tails lift silence's rise, so through `degrade` 15% of lone silent
      hits stay. `left.tsv` keeps each hit left out, with the rise it read,
      for a measure that tells them apart.

### Teach the frame model the beat and the bar line

- Priority: P1
- Affected files: `tool/rip-train` (`train.py`, README), `tune.go` (`corpus`),
  `doc/rip-training.md`, the weights in the root

The trainer's half is built on audio v0.24.0, which reads the two heads: the
heads, a rendered loop's targets from its label and a recording's from its
list's `beats` column, the mask, the loss with no weight, each head's F1 on the
lines ([Rip training §3, §5 and §8](rip-training.md#a-recordings-beats),
[rip-train](../tool/rip-train/README.md#the-beat-and-the-bar-line)). Since
v0.25.2 audio reads the heads by level, as a plain tracker does, the downbeat
head beside the cues. What is left is the reading of trained heads:

- **The heads left out**: GuitarSet's clips no round met, each with the heads
  and with the same weights' heads left out, and what [audio's
  todo](https://github.com/lixenwraith/audio/blob/main/doc/todo.md#hear-the-beat-and-the-bar-line-on-trained-weights)
  leaves to them, read by [the rule](rip-training.md#11-reading-a-candidate).
- **What a round must change**, in the order of what is left:
  - Which note is the beat: no decoder reads a level the head does not state,
    so the meter is to be heard before the beat is, and a model's reach is
    3.3 s either side, a bar or two.
  - Every beat alike. The decoder reads the head's heights (audio's `finest`),
    and the first round's head drops them where the decoder needs them: on a
    solo line with no chord under it, its marks fall on a fifth to a third of
    the beats, at two thirds or four thirds of their spacing; on the guitar
    it marks strong beats far above weak ones; in 6/8 and 12/8 the eighths
    between the dotted quarters stand at a fifth to a third of them. Its F1
    counts a mark right whatever its height, so it hides all three. A round
    asks the same marks with more of what lacks them, loops of a line alone
    in every meter and GuitarSet's solos at the comps' share, and is read by
    the head's mean at each beat of the bar on the held-out loops beside its F1.
  - A quiet downbeat head is no longer a round's to mend: v0.25.2 weighs its
    sum at a place against its own mean beat, which no scale moves. What the
    drumless loops still want is the first point, and recordings with their
    beats.
- Left open by what landed, each with the option not taken:
  - The two losses count once each in the total, beside the other heads'
    losses, and a bar line's mark is under 2 frames in a hundred.
    Not taken: a weight on the two losses whole, which leaves a posterior a
    posterior and hands them more of the shared layers; it is the first
    thing to try, as a pair of runs. Never a weight on the positive class.
  - A recording is asked from its first listed beat's mark to its last's.
    Not taken: the mask run on to where the next beat would fall, as a
    rendered loop's runs to its end's line: a played tempo's next beat is a
    guess, and a zero there could teach silence on a beat nobody listed. If
    a round's heads fire in a recording's tail, the decay after its last
    beat is the place to ask.
  - A window `--over` lays drums under is asked nothing, though the drums'
    own beats are known where their list names them. Not taken: asking the
    drums' grid there, since the loop under them keeps another and which a
    listener counts is not the label's to say.
  - A corpus cycles twelve tempos from 60 to 200 bpm, which its held-out loops
    share: a round wants `tempos` over a list before its held-out F1 says
    anything of a tempo it never met.
  - The F1 counts a peak right within four frames, the strikes' reach, 46 ms;
    beat trackers are scored at 70 ms. Not taken: a reach of its own, a
    number set by hand for a line audio does not read.

### The instrument model

- Priority: P1
- Affected files: `tune.go` (`corpus`), `tool/rip-train`, `lixenwraith/audio`
  (`ripmodels`, `rip.go`)

What plays is heard per pitch, on the notes model, from the first round ([Rip
design §7](rip-design.md#7-plan)): a family, a wave and the genes of each pitch
cell's note, so that every note has a voice the engine plays and a name only
where one is sure. `corpus` labels each event's family and, for the engine's
notes, its wave and genes; the frame model has a family head a frame, which
names the highest note alone, so never a lower line, and is asked nothing
where the engine renders it. Landed: the heads a cell, their
targets and their reading into a note's voice ([Rip training §5, §7 and
§8](rip-training.md#5-the-targets)), a family asked only of a note an instrument
played (one the engine rendered asks its wave and genes alone), and no name
where no family's share passes what a family held out reaches
(`--family-holdout`, the measure the weight file carries). What
remains: real notes labeled by the fit, an instrument of NSynth's at a time;
the frame model's planes as context to those heads, measured as a pair; and the
round, judged on NSynth's held-out instruments by each family's recall a note
and the rip's voice over the fit's distance, with E-GMD's kits unmoved. Then
lines by voice, landed: each note on its player's line, a family a player, as
many lines as were heard, through the song; then a player told by more than its
family.

Left open by what landed, each with the option not taken:

- The measure is one family's reach at one quantile (`SURE`, 0.95), and the
  file that ships takes it from another run of its recipe (`--sure`), since a
  run that teaches every name has no family left to measure with. It bounds
  how often a family never taught is named, a note in twenty, and not how
  often a name given is right. Not taken: each family held out in turn and the
  highest reach carried, a run a family; and the reach of notes outside the
  eight families on a validation corpus, NSynth's mallets and organs, which
  would measure the shipped run itself and wants those notes in
  `--validate`'s list first.
- A note the engine rendered is asked no family: named by the registered voice
  it was drawn under (`voiceFamily`), or `synth` far from the bank, one modal
  or string sound was asked two names. Not taken: an engine voice named by
  what it sounds nearest, its wave and genes against the families'.
- `Label.name` reads a note's genes as "the engine rendered it", which holds
  while nothing else gives a note genes. A fit's wave and genes written into a
  sampled note's label would cost that note its family: before that lands, a
  label says whether its voice was rendered or fitted.
- A cell two events sound in is asked nothing. Not taken: asking it where the
  two are one voice, a second rule; and asking it both names, which a softmax
  over the names cannot hold. The frame model's `family` is still asked the
  first listed name of a doubled top note ([Rip training
  §5](rip-training.md#5-the-targets)): it is to ask none there, as a cell
  does, a line in `Label.window` riding with a frame round.
- An embedding with linear readouts in place of the heads, whose readouts need
  a place in the weight file ([Rip training §7](rip-training.md#7-the-models)),
  is the way if audio must tell every pitch of a frame its voice, not twelve.
- The measure rides in the weight file as a frame head of no weights, and a
  measure a family would fit the same head at eight values. Not taken: a named
  constant, which a file states since transformer's version 6, as it states
  its frames' layout (`ripmodels.Layout`), until the trainer's export writes
  it ([audio's
  todo](https://github.com/lixenwraith/audio/blob/main/doc/todo.md#carry-a-notes-voice-further)).
- What plays a cell is taught at a quarter of the frame's like weights
  (`PLAYS`), since its heads teach the channels the decoders read ([Rip
  training §8](rip-training.md#8-a-training-step)). Not taken: the heads read
  with the gradient stopped at the cells, which costs the decoders nothing and
  teaches the heads nothing; channels of the cells kept for what plays, or a
  layer between the cells and those heads, which the weight file has no tensor
  for; and a smaller weight still. A real round reads the strikes against a
  run without the heads at equal steps before any of them.
- Generated loops teach the names little past register: they want recorded
  families (NSynth's) and a round's length. Not taken: weighing a name by its
  rarity, which moves the shares the measure reads.
- The names' prior a line reads against is the held-out loops' shares. A corpus
  mixed in (`--extra`, `--mix`) moves the shares a head is taught and not that
  prior. Not taken: the shares of the batches drawn, a count the checkpoint
  would carry.
- The lines count a note told on any frame: one never among a frame's twelve
  most salient pitches is in no share, so the count of notes moves a little
  with the notes model's salience from step to step.

### A set a kind of sound

- Priority: P1
- Affected files: `kinds.go`, `tune.go`, `fit.go`, `cmd_doc.go` (`live`), `arrange.go`
  (`familyRanges`), `tool/rip-train/pipeline.sh`, `tool/rip-lab/audit/corpuscount.py`,
  `lixenwraith/audio` (the decoders)

A recording read as singing is ripped under singing's own set (`rip.voice.toml`), one
read as drums under the drums', one read as a guitar under the guitar's (the built-in
thresholds and `highest_key` at A6) with its lines held to the string, the others under
the root's ([Stapes §4](stapes.md#4-the-rips-verbs)). Left:

- **The grid's margin by kind.** The joint path is run, and its grid taken where the
  heads agree with it by `grid_margin` more than with the tracked path's, only under a
  kind's set that names a margin under 2: drums 0.19, the highest pooled bars of the
  fit side's E-GMD validation takes and generated loops of a seed no round drew. A
  guitar has none, the joint path reading no guitar right that the tracked path
  misses, nor a recording of no kind, whose curve rises along no stretch; a root with
  no set rips as before. Drums alone and drums under music are one kind to `kindOf`,
  and a guitar read as drums takes the drums' margin. No real mix with its bars given
  has been read. Close: such a list, read under the sets.
- **Drums alone are not told from drums under music**: over a kit the pitch head finds
  pitches and the family head a bass, and the pair writes a median of 40 notes a minute
  on E-GMD's test takes, where none plays, which `tune ... truth` and the table say a
  minute.
- **The notes model states no measure** (`sure` 0), so no note is named a family and
  the kind is read from the frame model's family head
  ([below](#read-the-trainers-switches-no-pass-passes-or-delete-them)).
- **Drums at a rate under a sure family, a stopgap.** Where the family head is sure of
  a guitar or a voice, `kindOf` reads drums only at 49.1 first-rip hits a minute or more
  (`kindDrums`), the middle on a log scale of the lab's fit rows' most with no drum
  labeled (16.3, a guitar's comp) and fewest with (148.1, a loop), and a recording it
  so reads by its family is ripped with no drums; before it a hit or two read two guitar
  comps of 17 as drums. A count against a constant is not the answer: it breaks where a
  kit plays in a part only, where the percussion is sparse or unusual, and on music of
  neither of the lists' kinds (on the read-back's generated loops the groups already
  meet: no drum labeled up to 297.5 a minute, drums labeled down to 22.4). An answer
  reads what the models hear of a kit over the recording, by part and by line, not a
  rate over the whole.
- `fits` and a live stream rip under the root's own set and read no kind, so a sung
  line's fit there is held to the voice heard and a guitar played live keeps notes
  over its highest key with no line held to the string, until both read the kind as
  `rip` does, the stream from what it has heard.
- The kind is the recording's, so a sung line in a recording read as drums or as none
  (a song with a kit and a singer) is still held to a guessed voice: it wants the line's
  own family.
- A generated loop read as a guitar takes the guitar's whole recipe, the string wave
  among it, on every line whatever plays it, until a guitar's highest key and string
  hold only the lines a guitar plays, by each line's own family.
- `tune ... truth`'s log names no set by recording, so a table by kind cannot say which
  set a recording was ripped under, until the log names each recording's kind and its
  set.
- A guitar's range is one number in three places, `familyRanges`, a root's
  `rip.guitar.toml` (`highest_key`) and `tool/rip-lab/audit/corpuscount.py` (`GUITAR`),
  that nothing compares at run time, until `loadKinds` says where the guitar's set names
  a highest key other than `familyRanges`' top and a test holds `corpuscount.py`'s range
  to it.

### Read the rip on real mixes

- Priority: P1
- Affected files: `tool/rip-train/pipeline.sh` (`readback`), `lixenwraith/audio`
  (`rip.go`)

The read-back's mixes are recorded takes laid over each other (`MIXES`), none a real
mix, so what an ear test found on real mixes is counted on laid ones alone: a quiet
passage of a loud recording written faint, notes far over a line and
octave doubles written, and drums written where none play (the lab's
`rounds/ear-twin/RECORD.md`, 2026-12-04; the first is mended in audio's rip, the others
open), until the read-back holds real mixes, which only measure, and counts each.

### Keep a piano in the corpus's mixes only if a piano under a kit gains

- Priority: P1
- Affected files: `tool/rip-train/mixes.py` (`corpus`'s `--piano`, the piano's combos)

`mixes.py corpus --piano` lays a recorded piano in a mix, alone with a kit or a singer
and beside a guitar. Read by the notes pass on a draw with pianos among its players,
three seeds from the line's head: a piano's notes found under a kit must rise on two
seeds of three by `paired.py` (over twice the difference's interval) and no row of a
guitar fall. Where it does not by 2026-12-26, the corpus's piano and its combos go; a
list's piano and the table's piano rows stay, as they measure.

### Hold each stand-in to its family's keys

- Priority: P2
- Affected files: `arrange.go` (`sampledKeys`, `guitarsInRange`)

Another family's stand-in, the engine's instrument that plays a recorded part where the
recording cannot, plays the recording's keys and not its family's (`familyKeys`), until
each is held to its family's keys as the guitar's is (`guitarsInRange`).

### The rings a label states

- Priority: P2
- Affected files: `tune.go` (`corpusEvent.Rings`), `tool/rip-train/train.py`,
  `tool/rip-lab/audit/corpuscount.py`, `doc/rip-training.md` (§3, §5)

A note let ring past its written end keeps that end in its label and states the
frame its sound stops at (`rings`); no trainer reads it, so a ringing note's
heads learn its written end while its sound rings on. Read by the round the
corpus of v0.90.0 waits for: the notes model one pass on that corpus and one on
the last, read on held-out take mixes by false notes a minute at C6 and over and
by notes of a ringing pitch written again. Where the reading asks for a ring's
frames (sounding past the end, its release at `rings`), the trainer reads the
field; unread by 2027-02-28, it goes, its count in `corpuscount.py` with it.

### Hear a loop beside its label in the app

- Priority: P2
- Affected files: `tui.go`, `cmd_doc.go`, a GUI when there is one

A loop is put to the ear beside its label on a page outside the app: the loop and the
label's own sound by turns on one timeline, a zoom and a pan in time, a stretch looped,
a half to an eighth of the speed with each hit kept crisp, and a time marked. stapes
plays a pattern and a song with none of these, so a generated loop, the engine's own
patterns and voices, is judged in a browser and carried to the bank by hand, until the
TUI plays a loop and its label so with those controls, and a GUI beside it does the
same, as vif has both.

### Keep a rip's and a song's notes on recorded ones only if the ear judges by them

- Priority: P1
- Affected files: `sampler.go` (`sampledRip`, `sampledPlayers`, `playLines`),
  `fit.go` (`cmdNotes`), `dictionary.go` (`sampledSong`, `cmdSong`)

`notes <name> <file.wav> sampled <dir>` plays a transcript on recorded
instruments, each line on its player's, so an ear page asks about notes and not
about the engine's voices, and `song <name> <file.wav> sampled <dir>` plays the
song on the same, so the page parts the song's notes from its voices. The ear on
the page that plays them beside the song decides each: where the transcript's
does not let a listener judge a rip's notes better than the song does, its word and
`sampledRip` go, by 2026-12-26; where the song's does not help a listener tell
wrong notes from a wrong sound, its word and `sampledSong` go, by 2026-12-28;
`playLines` and `sampledPlayers` go with the last, and with `hear ... notes` and Rip's
`n`, which play the transcript through them (`sampledSpan`).

### Hear what is struck

- Priority: P1
- Affected files: `kit.go`, `tune.go`, `tool/rip-train`, `tool/rip-lab/audit`,
  `lixenwraith/audio` (`ripmodels`, the decoder, the engine)

A hit is to be described by what it sounds like, not named. Landed: `corpus ...
kits` plays an arranged loop's drums on a kit of two to ten struck sounds drawn over
audio's struck genome, each strike labeled with its piece and the loop with each
piece's genes and band ([Rip training §3](rip-training.md#a-loops-kit)); a loop
whose label holds such a kit asks the drums head nothing ([Rip training
§5](rip-training.md#5-the-targets)); and the frame model's struck heads, the rip's
strikes off them and their reading by time alone
([rip-train](../tool/rip-train/README.md#what-is-struck)). They stay where the
read-back of the frame model in use, the two trained alone on it
(`--probe struck,struckvel`), gives, on E-GMD's test takes, more of the instants than its
lines' hits do, no more strikes a minute than those hold hits on a guitar's and on
singing, and every reading it had as it was; else they go. A recorded kit's hits are
labeled with their keys, which name a piece to three heads of the frame model, tom, hat
and cymbal, by which a rip writes a tom and a cymbal
([rip-train](../tool/rip-train/README.md#a-kits-pieces)). Heads of a strike's place and
genes were built and are in no tree now. What remains, each read before the next:

- A kit from the recording's own strikes: grouped into pieces by the sound the recording
  holds at each, and by the genes such heads state, the two read against each
  other on E-GMD's takes by the pairs of strikes told alike or apart as their keys are. An
  instant's strikes are one hit to a rip: 39% of the strikes of E-GMD's train labels
  (92,762 in 142 takes) lie within `onset_gap` of the one before, 11% on its very frame.
- A kit of pieces the engine plays ([audio
  todo](https://github.com/lixenwraith/audio/blob/main/doc/todo.md#play-what-is-struck)):
  a song plays the three lines' hits still, a tom's and a cymbal's where a model names
  them, and no strike.
- How hard a recorded strike was: no label in use states one, so no reading counts it,
  and `struckvel` is taught on rendered loops alone.
- A strike heard where a label leaves a hit out counts false in the reading, where the
  trainer asks nothing: a truth that knows the hit would count it neither way.
- The count of 200 loops with the word, by `corpuscount.py` and `corpusheard.py`,
  and a listening sample of kits of two, five and ten pieces.
- The places: a grouping of the bands, which the count's share of same-frame strikes
  that share a place, for each count of places, decides.
- The heads that say a strike's place and genes, and the trainer that reads `piece`
  for them, with the decoder and `tune` reading strikes so in the same change: a head
  lands with what reads it.

Left open by what landed:

- A piece's level is drawn and not labeled: a strike says its velocity, not where
  its piece sits in the mix.
- A strike its loop hides is labeled all the same. `corpusheard.py` names the
  pieces never heard; whether such a strike leaves its label, as a recording's
  silent hit does (`left.tsv`), waits on the count.
- A piece costs 0.4 s of a loop's render, most of it the engine rendering all 18
  of its takes, whichever the loop plays.
- A sound's takes are seeded by its name, so the pieces numbered alike share their
  noise and their takes' spread from loop to loop: a seed of the loop's wants audio
  to take one.
- Until the trainer reads a piece, a kit's strikes teach the onset and the struck heads
  alone: its loop asks the three-line drums head nothing, so a pass on it teaches that
  head neither a hit nor silence there, `--over` lays no drums on it, something being
  struck there, and `datacheck.py` reads no lag of its strikes.

### Train both models again

- Priority: P1
- Affected files: `tool/rip-train` (the rounds' recipes), `CREDITS.md`

The frame and notes models train again from nothing, on what the [data
rule](../AGENTS.md#data) lets train: the engine's generated parts and mixes,
and the sets the [credits](../CREDITS.md) say train, while vocadito, AAM, MDS
and MusicNet's test recordings only measure. The generator writes every key A0 to C8
([Rip training §3](rip-training.md#arranged-loops)). What closes it: both models trained from nothing and installed, their
rounds naming every collection they took, and CREDITS.md crediting exactly
those. Before the round: under `aug` a loop meets `degrade` at the level the
bank's mix renders it at and is laid at its drawn level only after, and the room
soft-clips every take, at drive one `tanh(y)/tanh(1)` taking 2.4 dB off a
full-scale peak where its comment says a third clip, so the bank's levels move
the corpus's bytes; decide whether a loop meets its room at a drawn level, as the
lag's fit does.

### Teach the notes model a pitch that rings on under a strum or a hit

- Priority: P1
- Affected files: `tool/rip-train` (a notes pass's recipe); read through the audio
  library's accounting (`account.go`), which writes these notes

Under a kit half of a guitar's false notes in a mix are written by the accounting, and
most of those are a note still ringing written again: another string's onset or a
kit's hit sets off a strike on its pitch, the decoders refuse it, and the judge brings
it back, cutting the right note short and writing its tail as a second note. The stage
brings back about four right notes for each false one and nothing it reads tells the
two apart: under a kit the notes model's heads, far more than the accounting's fit,
move the judge's verdict (the lab's `rounds/cx/RECORD.md`, 2026-12-12). Most of those
strikes are proposed only under the kit, so neither a weight on the strike loss's
ringing cells nor more values in the judge's row mends it ([agent
notes](agent-notes.md#training-rounds)). What closes it: a notes pass, by what it
hears of a kit over a ringing guitar, after which a guitar's false notes a minute under
a kit fall on the mixes list on two seeds of three and no row of notes found falls
(258 of a guitar's 711 false notes under a kit were written again on the line
installed 2026-12-12).

### Carry a pass's rate further

- Priority: P2
- Affected files: `tool/rip-train/train.py` (`Rate`)

A pass that carries on follows its readings by a rule whose gaps wait on what the
lab's chain shows ([Rip training §8](rip-training.md#a-pass-that-carries-on)):

- The rule is read on drawn readings alone (`Replay`), no chain's checkpoints
  through it yet. Read a chain's fine rate and what each raise did, pass by pass,
  first.
- A raise's height is `--lr` whatever its raises did: a model that rate hurts is
  raised, undone and raised again at each stall, its fine rate an octave down
  each time. Not taken: a height carried beside the fine rate, halved where a
  raise is undone.
- A gain kept at a fine rate too small to move a weight is still one: it holds
  off the stall and the wide pass, and the fine rate rises only where a raise
  pays.
- A raise kept without a gain leaves the fine rate where it was, so a model at
  its rate's floor is not taken down by the raises that do not pay. Not taken:
  the fall kept where a stall's readings showed no gain at all.
- A stall's count is read once, at its third reading; the readings after it move
  no count.
- A frame model that gives the notes itself, no notes model beside it, carries
  on under the pair's sum, its pitched heads unread: the smallest close is a
  word that says it stands alone.
- A head at its floor, nothing left to learn, still stalls and is raised, which
  costs its rows a raise and a fall back, as the velocity head's over the tests'
  notes. Its floor could be read from its noise against its loss.
- A raised head moves its rows of the layer that outputs it alone; what it shares
  with the other heads moves at fine.
- `better` reads each head of the sum at its own noise: past it by chance alone,
  one of three to six refuses up to one good raise in eight, and a head at its
  floor drifts past a noise near zero.
- A pass that carries on, resumed, has no test.

### Read the trainer's switches no pass passes, or delete them

- Priority: P2
- Affected files: `tool/rip-train/train.py`, `tool/rip-train/README.md`,
  `doc/rip-training.md` (§6)

Eleven of `train.py`'s flags leave a path off by default and no script passes
them but `--channel`, by a knob of `pipeline.sh` (`CHANNEL`) empty by default;
five change what a window holds and no pass of the lines in use has passed
those ([Rip training §6](rip-training.md#6-what-may-change-a-windows-frames)). Each is read
once by a twin of a pass with trained models: one start, one corpus, one seed,
the switch the one thing more, its control the pass itself, by kind on the
read-back's recordings. Kept where the kind it is aimed at reads better past the
spread of two runs and no other kind falls without a remedy; else its flag, its
code and its paragraph go.

- **`--ring`**, **`--shuffle`** with **`--sung`**, **`--channel`** with
  **`--dip`**: unread. Unread by 2027-01-31, each goes.
- **`--family-holdout`** and **`--sure`**: no notes model in use was trained with
  either, so its file carries a measure of 0 and no note is named a family
  ([A set a kind of sound](#a-set-a-kind-of-sound)). Read by one held-out run, the
  measure carried into the notes model in use, and the notes named their
  recording's family counted by kind. Unread by 2027-01-31, they go with the
  names on a note.
- **`--family-unasked`**, **`--even-glides`**, **`--wide`**, **`--again-weight`**:
  passed by no script and no pass of the lines in use. Each named by the pass
  that reads it, or gone by 2027-01-31.

### Train a start made wider, or delete it

- Priority: P2
- Affected files: `tool/rip-train` (`ripmodels.py`'s `wider`, `widened`, `moved` and
  `WIDENED` in `train.py`, its `--judge`, `judge.py`'s `carry`, `TheWidths`), its README,
  `doc/rip-training.md` (§7)

`--init` makes a start of either model wider ([Rip training
§7](rip-training.md#a-start-made-wider)), and no round has used it: the owner, on
2026-12-22, wanted it in place months before its use. A grown pair rips as the pair it
grew from; what no reading says is whether it learns on without loss.

- **What decides it:** each model in use grown and trained beside the model it grew from,
  the same steps on the same windows, each under a judge fitted for it, read on the
  labeled mixes. Where the grown one reads better by over twice the difference's interval,
  a round may start so.
- Where it reads worse, the way its new channels start changes, or `wider`,
  `widened`, `--judge` and their tests go.
- Used by no round by 2027-03-31, it goes back to the owner, to keep or to delete.

### Teach a smaller model by a larger one's answers, or delete the teacher

- Priority: P2
- Affected files: `tool/rip-train/train.py` (`--teacher`, `--teach`, `taught`, `total`, `HEARS`,
  `TheTeacher`), its README, `doc/rip-training.md` (§8)

A run's model may be pulled toward a trained model's answers ([Rip training
§8](rip-training.md#a-teacher)), whatever the shapes of the two, and no round has used it. The
owner, on 2026-12-22: the line of weights goes on growing, "and at the same time, we want users
to use the smaller model based on their device"; and of this way and [the
next](#train-a-start-made-narrower-or-delete-it), "the black-box approach allows us to do any
size to smaller size, but the adapter/tranmution/divide approach with fit is alternative. the
importance is to figure out which one's better quality for the time and process spent." On
small models a run from nothing read 0.54 with a teacher's answers where the labels alone
read 0.61 (three quarters of the teacher's widths, 1,200 steps; pitch, strike and release on
held-out mixes), and stood behind a start made narrower (0.45) at every size until it had four
times the steps.

- **What decides it:** the notes model in use made smaller both ways at half its widths, the
  owner's pick, each given the same minutes of the card; a judge and sets fitted for each pair;
  both read on the labeled mixes beside the line in use, each figure with its interval, and
  what a second of sound costs each to hear.
- That reading is a test, and no smaller model is put in use by it. The owner, the same day:
  "we are not actually shrinking our model or deploy the shrunk model. it's to help understand
  our options for future potentially mobile deployment or other uses."
- The way that reads no better on mixed music than the other for the same minutes goes: its
  flags, its code, its tests and its paragraphs.
- Used by no round by 2027-03-31, both items go back to the owner, to keep or to delete.

### Train a start made narrower, or delete it

- Priority: P2
- Affected files: `tool/rip-train` (`ripmodels.py`'s `narrower`, `narrowed`, `ranked`, `cut`,
  `patches`, `drawn` and `fed`, `train.py`'s `--teach-inner`, `pulled`, `NARROW_BATCHES` and a
  checkpoint's `narrowed`, `TheNarrowerStart`), its README, `doc/rip-training.md` (§7, §8)

`--init` makes a notes model of wider layers narrower with no training, and the model it was
made from can then teach it inside as well ([Rip training
§7](rip-training.md#a-start-made-narrower)); no round has used it. It is the second of the two
ways [above](#teach-a-smaller-model-by-a-larger-ones-answers-or-delete-the-teacher), in the
owner's words there. On small models it read 0.47 with no training and 0.45 after 1,200
taught steps where a run from nothing, taught as long, read 0.54 (three quarters; the teacher
0.44); the pull on the layers added nothing to the teacher's answers, and is off unless asked.

- **What decides it:** the reading above, the two ways side by side.
- `--teach-inner` and `pulled` go unless the pull on the layers adds to the teacher's answers in
  that reading: on small models it added nothing.
- A frame model is not made narrower: a layer norm runs over its width ([Rip training
  §7](rip-training.md#a-start-made-narrower) says what it would take), and a rip's time is the
  notes model's.
- Used by no round by 2027-03-31, it goes back to the owner, to keep or to delete.

### Delete the word `gen`

- Priority: P3
- Affected files: `tune.go` (`cmdCorpus`), `tool/rip-train/pipeline.sh` (`GEN`),
  `tool/rip-train/README.md`, `README.md`, `command.go`

Every loop is arranged, so `corpus` reads `gen` and it says nothing;
`pipeline.sh` still writes it from its `GEN` knob, whose comment speaks of a
bank's loops as `FOCUS`'s does of patterns, and the lab's kept lines carry it.
What closes it: the knob and its row in the trainer's README deleted, then the
word refused, a kept line that carries it still run by the build that wrote it.

### Bring the rest of the lab in

- Priority: P2
- Affected files: `tool/rip-lab`

The tools that fetch a set, write its labels and its list and check them are in
[`tool/rip-lab`](../tool/rip-lab/README.md). What remains:

- A round's fit and read-back are `pipeline.sh`'s stages. The lists they read
  (a judge's, a search's and a read-back's sides that share no recording) are
  still drawn by a script of the lab's, not in the tree.
- `audit/corpuscount.py` and `audit/sheetkit.py`, `labels/pickup.py` and the three of
  `readings/` have a test: a smoke test each for the others.
- `datasets/fetch.sh egmd` reads `datasets/egmd/batches.tsv`, each file's byte
  range in the set's archive, which the tree does not hold: the batches fetch
  only beside the lab's copy of it.

### Train the piano's pitches

- Priority: P1
- Affected files: `tool/rip-train` (a round's recipe)

The models are built for MIDI 21 to 108 on band frames whose low bands part
each key from the next (v0.34.0, audio v0.30.0), and every line trains from
nothing on them; a corpus's arranged loops play every key of the 88 ([Rip
training §3](rip-training.md#arranged-loops)). What is left:

- `truth` counts a note given outside the rip's pitches as only given, where
  `tune ... truth` and `rows` leave it out (`matchHeard`): a score read
  against its own file shows the note it dropped that way
  (`TestRipReadsAMIDIFileAsAScore`). Decide whether the verb follows, with a
  line saying how many it left out.

### A live rip

- Priority: P2
- Affected files: `cmd_doc.go`

`live` drives the library's stream (`RipStream`) over a file in blocks and
measures it against the offline rip of the same recording, the measurement a
[live rip on Android](#rip-live-on-android) is judged by ([Rip design
§7](rip-design.md#7-plan)). What is left:
- Tempo, meter and phase are held from the first six bars, so the stream's
  bar grid is not the offline rip's. Not measured since the refresh: how many
  of the offline rip's notes and bar lines the stream finds, `pace`, and a
  phone.
- The wait. The ear waits the frame model's reach, 3.3 s, so the stream's
  frames are the offline rip's; audio's `FrontEnd.Ahead` waits less and no
  verb sets it. Half a second leaves the notes where they are and moves the
  drums ([Rip design §7](rip-design.md#7-plan)). A pitched note needs the
  notes model's 0.53 s alone: each model's frames at its own reach is audio's
  todo.
- The lines. The stream deals its notes to their players, or where none is told
  parts the melody register's two lines, over the window it holds when a bar
  freezes (`players`, `streams`), the offline rip over the whole recording, so a
  note can land on another line. A view that colors a line shows it.
- The clock. The stream and the offline rip share the recording's, and `live`
  still matches them untimed, through a fitted map and the transposition that
  matches most (`MatchNotes`): timed, as `truth ... timed` matches, a stream
  that hears late or a semitone off counts as wrong.
- The stream's own reads (`Frames`, `Open`) are for the view; `live` asks only
  how many bars are open, on a screen, so a recording does not yet check them
  through a trained model.
- Next, since the bar grid waits on it and not on the ear: a recording is
  read in sections, tempo, meter, phase and key decided a part at a time and
  again at every bar until two decisions agree, nothing carried across a
  boundary between two different parts of a song.

### Show a live rip as it is made

- Priority: P2
- Affected files: `session.go` (`Options`), `tui.go`, `tui_rip.go`,
  `cmd_doc.go` (`live`)
- Guide: [Rip design §7](rip-design.md#7-plan)

Stapes is to rip a song as a microphone hears it, a phone's first ([Rip live
on Android](#rip-live-on-android)). The library's stream and the reads a view
takes from it are in place (`Bars`, `Frames`, `Open`, `Strikes`, `Final`, [audio
§9](https://github.com/lixenwraith/audio/blob/main/doc/audio.md#9-ripping-a-recording)).
What remains here:

- The source: the session takes the host's microphone as it takes its speakers
  (`Options.Sink`), its blocks written into the stream off the audio thread.
- The view: a scrollable stack with the recording's spectrum on top, each stage
  under it (the planes the models are given, the pitches, strikes and drums
  they hear, the instrument, what the decoder keeps and drops, the open bars)
  and the note lines at the bottom; the frozen bars a few seconds behind the
  music, the open ones revised until they freeze. A file through `live` fills
  Rip's stack on a terminal, where it is checked without a phone: the sound's
  level, the grid, the lines and the frozen bars. What it lacks is a row for
  each of the stream's own reads (`Frames`, `Strikes`, `Open`).
- The end: a `Final` the player asks for, and the song saved into the search
  path's first folder as a rip of a file is.

### Close the rip's loop

- Priority: P1
- Affected files: `lixenwraith/audio` (`rip.go`, `song.go`), the root package

[Rip design](rip-design.md) §2 stage 7. The voice fit (`fit`), the
dictionary and the song (`compress`, `song`) and the song's score against the
rip are in place; what remains:

1. The refinement loop (`refine`) fits the voices again and searches them,
   judged by `Fidelity` against the recording's own frames; it moves no note
   and no hit ([agent notes](agent-notes.md#the-rip-and-its-truths)). What
   brings a note's move back:
   - a price fitted on the fit side that rests on many moves and that the sets'
     notes and ends bear out, for a pitch, a start, a silence or an added note;
   - a length's price read from the release plane (`RipFrames.Release`), its
     bar fitted on the fit side by the labels' ends.
2. Matching by reconstruction: a bar's distance to a member as the rip of the
   member's render against the bar, in place of `BarDistance`, with `Memoize`
   paying for each render once; measure it against the mechanical grouping.
3. Several voices in a register: where no note is told who plays it, the melody
   register's notes are parted into two lines by pitch, length and strength, the
   lead the busier line or the one the listener names (`rip ... lead`); a color
   per note as one more thing a line keeps in `streams`, from `RipNote.Bright`,
   an unmeasured note (`RipUnmeasured`, its fundamental under a concurrent
   note's partial throughout) costing a neutral amount; if the unmeasured share
   matters there, subtract the covering partial, estimated from its own note's
   spectrum, and measure it against the rhythm truth; a third line, and a
   chord's inner notes, are then not heard. The bass register's rows end at E3
   and the bass decoder reaches A3 over the melody's rows; a line that lives
   around the join is still heard on two scales.
4. The fit hears a note's window as the mix of what plays in it, each part at a
   gain of its own (`mixDistance`): fit on the frames a trained front end
   attributes to the note.
5. `refine` takes minutes a round, every judge a render and a hearing of the
   song: candidates judged in parallel through private engines (the registry
   is the one shared thing).
6. Listening as data: an A/B of two renders where the listener picks the
   nearer, and a line named as the lead, kept as files beside the truths; a
   few dozen such pairs would set the weights of `Fidelity`'s three terms and
   the lead rule's default by what ears prefer rather than by hand.

7. A rip's voice from what was heard: `fit` fits every line, and the heard
   voice is its first seed. A real lead that sounds like a plucked string (a
   harp or a santur) or a flute is fitted modal; read through trained models
   ([agent notes](agent-notes.md#the-rip-and-its-truths)), a string alone reads
   modal as often as a string under `aug`, and a line two voices share loses
   its string and its modal wave to a saw. What remains: the voice of every
   note (the instrument model, above); a plucked voice (`string`) with a
   doubled, beating course; a take for `RenderNoteAt`, so a unison stack's or a
   string's measure averages the phases and bursts its notes are seeded with
   and parts no voice from its own note by where its oscillators start; and
   onsets off the frame grid.
8. Put off: a second piece of music under the first, which the rip
   transcribes with it; it wants the judge to follow instruments as it
   follows notes.
9. The fit's memo names a genome to three decimals (`genomeKey`): two new
   candidates of one generation within it take whichever was scored first,
   which the cores decide. Key it by the genome's bits and read `fits` before
   and after.
10. The yardstick of a line two voices share: `fits` counts it right when the
    wave fitted is that of the label's voice that plays most of its notes
    (`lineOwner`), but where the other voice's notes are the long and loud
    ones the sound names a voice that plays them, and no one voice plays
    both ([agent notes](agent-notes.md#the-rip-and-its-truths)). Whether the
    line's voice is the one that plays most of its notes or the one its sound
    is nearest is open: listening settles it, the line rendered on each and
    the nearer picked (item 6), as does the song's score against the
    recording (`song ... score`) on each.

## The session

### Keep a waiting tempo or meter through `music reset`

- Priority: P3
- Affected files: `cmd_audio.go` (`cmdMusic`)

A running transport holds a new tempo for the next beat and a new meter for the
next bar line, and `music reset` drops what it holds while the session keeps
the new values: after `meter 3/4` and a reset within the bar the music plays
the old meter, and `render` and `note` use the new. What closes it: the reset
sets the session's tempo and meter again, as `playSong` sets a song's after its
own.

### Leave a muted slot or track out of `render`

- Priority: P3
- Affected files: `cmd_doc.go` (`cmdRender`), audio's `RenderMusic`

`render` passes the slots' patterns to `RenderMusic` and nothing of their
mutes: a slot or a track muted in the session is in the file. What remains: the
choice between a render of what is heard and one of what is slotted, and for
the first `RenderMusic` taking each slot's mute and each pattern's track mask.

## The TUI

### Finish Synth

- Priority: P1
- Affected files: `tui.go`, `tui_panes.go`, `tui_editor.go`, `tui_keys.go`,
  `tui_files.go`, `command.go`

Synth's list, the mix, the pattern in hand and the four rows under a place
stand. What remains:

- The keyboard takes the grid's place. It is to stand under the grid where both
  fit, and no key in a pattern puts it in the mix or takes it out.
- Under 80 columns the mix shows only beneath a list of patterns that leaves
  it three rows, or beneath the pattern in hand. No key brings it up there.
- On 60 columns the two rows of keys hold the first of the list's, and `?` the
  rest.
- From the list no key stops the whole mix, and none resets the transport
  (`music stop`, `music reset`), mutes a track from the list or solos one
  (`mute track`, `solo track`), or edits what a slot plays and makes a pattern
  in a chosen one.

### Finish Rip

- Priority: P1
- Affected files: `tui_rip.go`, `tui_files.go`, `tui.go`, `cmd_doc.go`, and
  audio where a rip is to say how far each stage has come

Rip is a row of rips over the rip its cursor is on, a stack of rows from its
sound to its song, on an editor's keys as Synth is, and a rip is asked for on
the line over the keys. What remains: rows for what a finished rip does not
keep, the bands and what the frame and notes models heard, which wait on the
library keeping them or on a live rip drawing the stream's reads; a rip of a
file filling its rows as it runs, as `live` does, which waits on the library
saying how far each stage has come. The listener's passes stand, the beat
tapped and who plays the notes, with their undo; what is owed of them: a tap
is read as it is pressed, so the output's latency is in it, which the engine
could say and the pass take off; a span heard for more than the 30 s `hear`
plays cannot be tapped whole; the player's doubt is measured on the front
end's word that it is unsure, checked here on made-up rips alone, and wants a
listen on a real rip with the models; and a pass ends with any rip again
under other words, which is given none of them.

### Stop every long verb

- Priority: P2
- Affected files: `cmd_doc.go`, `cmd_audio.go`, `fit.go`, `tune.go`,
  `dictionary.go`, and audio for a rip's hearing

`Esc` stops `rip`, `live`, `run`, `fit`, `refine` and `tune`. `render`, `song`,
`notes`, `hear ... notes`, `compress`, `fits`, `corpus` and `bench` run to their
end: each would check the session's stop between its steps and put back what
it wrote. A stopped rip's hearing runs out unseen, on its cores until it ends,
and a rip started meanwhile shares them: the library's hearing would take a
context to end with the verb.

## Files and banks

### Search more than one folder

- Priority: P2
- Affected files: `session.go`, `tui_files.go`, `tui.go`, `cmd/stapes/main.go`

The search path is one folder, vif's audio folder, and `stapes.toml` holds the
mixer period alone ([Stapes §2](stapes.md#2-its-files)). What remains: flags and
`stapes.toml` keys that set the search path's folders in order and remember the
last folder the TUI's files showed; every document listed across the path's
folders, not only the first that holds a name; and the UI to show them, the
TUI's files naming each file and a line under them giving the full path of the
one selected, as a file manager or a browser shows a link.

### Keep a bundle for each older build

- Priority: P2
- Affected files: `bundle.go`

A build refuses a bundle that needs an audio newer than its own (`readBundle`),
naming both. What remains: a site that keeps, for each older build, the last
bundle it can read.

### Refuse a `needs` that states no version

- Priority: P3
- Affected files: `bundle.go` (`cmdBundle`, `semver`)

`bundle <dir> needs <word>` writes any word, and a `needs` that is no semantic
version orders nothing: `0.52.0` without its `v` loads under every build, as a
development build's `(devel)` is meant to. What closes it: `bundle` refuses a
word that is neither a version nor `(devel)`.

### Give stapes a bank of its own

- Priority: P3
- Affected files: `session.go`, a new `bank/`, `AGENTS.md` (Data)

Stapes registers `audio/bank`'s instruments and, where its files are found,
vif's bank, its sound effects and music; with none a session has the
instruments alone and no pattern but `melody_gen`
([Stapes §2](stapes.md#2-its-files)). A generic set of its own, rarely updated
and filled mostly by rips, would give such a session sounds and patterns to
open on and share only the high-quality tonals with `audio/bank`; the rule that
stapes embeds no files then names that folder.

### Keep what a save still loses

- Priority: P3
- Affected files: `session.go`, the library's `bank` and `sound_load.go`

`save` writes a document over the file it came from, and patterns seeded by
`builtin` over the bank's music as the session found it, so the macros and
comments there stay
([Stapes §2](stapes.md#2-its-files)). What it does not keep:

- A sound document seeded by `builtin`, as the TUI seeds an empty one at its
  start, has no file behind it, so its save writes every sound out and no
  comment: 17 KB in 1321 lines for the 19 KB in 964 of the bank's three files,
  which one source does not span.
- A sound document's root gains every entry its includes hold, written out
  among its own, since the root shadows them by name (`saveSounds`). The
  smallest close: the save leaves out an entry its includes load the same.
- A comment inside an entry is lost, which is the library's to keep ([its
  todo](https://github.com/lixenwraith/audio/blob/main/doc/todo.md#keep-a-comment-inside-an-entry-through-a-save)).

## Android

### Build stapes mobile

- Priority: P1
- Affected files: a new `android/` module (`go.mod`, the bound package, the
  Java app, its Gradle build), `Makefile`, `doc/stapes.md`

Stapes mobile is an Android app of stapes' own: the package run in-process
over the terminal module's Android view, as vif's app runs the game, and
nothing of vif imported. `NewSession` takes the speaker as `Options.Sink` and
`RunTUI` any `terminal.Terminal`, the host posting `EventClosed` to end it.
What remains:

1. The bound entry, a module of its own as vif's `android/` is, so `go build
   ./...` never sees gomobile: a `Start` that points `HOME` and
   `XDG_CONFIG_HOME` into the app's files directory, where `ResolveFiles` finds
   the root and the search path, opens the session on the speaker and runs
   `RunTUI` over `NewWithHost` of the view; and the view's calls from the UI
   thread and the drawer's (size, taps, drags, keys, text, zoom, the keyboard's
   cover, the frames and the strike's texture).
2. The Java side, which the terminal module leaves to the application: copied
   from vif's app, the activity, the view with its taps, keys and pinch, the
   cell drawer, the speaker on an `AudioTrack` and the Gradle build with its
   toolchain check.
3. The system keyboard serves `:` and the prompts, raised from the touch
   strip ([below](#play-the-screen-by-touch)).
4. Files: the root and the search path in the app's own storage, which the
   verbs' paths reach; a `.mid`, a `.wav` or a weight file another app holds
   comes through the system's picker, copied into the search path's first
   folder or, a `.bin`, the root, and a written file goes back out through it
   ([Stapes §2](stapes.md#paths-on-every-host)). vif's app keeps its own
   storage, so a document reaches the phone's game only as a file handed over
   until vif's app bundles stapes, long after stapes mobile works ([vif's
   todo](https://github.com/lixenwraith/vif/blob/main/doc/todo.md#audio)).

What closes it: the APK opens the TUI with sound, a pattern edited is saved and
played again, and a picked `.wav` is ripped. Not known until it is built: how
the TUI's ticker and long verbs fare when Android pauses or ends the process,
the APK's size with the engine, the banks and the transformer, and whether a
phone's cores carry a rip through the models.

### Play the screen by touch

- Priority: P1
- Affected files: `tui.go`, `tui_panes.go`, `tui_editor.go`, `tui_keys.go`,
  `tui_files.go`, `doc/stapes.md`

On [stapes mobile](#build-stapes-mobile) the view turns taps and drags into
`terminal.Event`s, but the TUI reads keys alone (`handle`). What remains here:

- Touch: a tap hit-tests what was drawn: a key of the keyboard plays its note, a
  step toggles, a place's name on the first row takes the keys, a row of the
  list selects. A strip of buttons stands for the keys a phone lacks
  (record, play, delete, save, new, edit, tempo, Tab, Esc, the keyboard).
- Size: the views need 60×16 cells. A phone held landscape fits at the default
  cell; held portrait it needs the pinch zoom out, or a keyboard of fewer keys.

### Rip live on Android

- Priority: P2
- Affected files: the bound package and the Java app under `android/`
- Prerequisite: [Build stapes mobile](#build-stapes-mobile), and the session's
  source and view ([Show a live rip as it is
  made](#show-a-live-rip-as-it-is-made))

The app reads the microphone (`AudioRecord`, behind the `RECORD_AUDIO`
permission asked at first use) and hands its blocks to the session as its
source, as the speaker is its sink. What closes it: a song ripped as the phone
hears it, shown as it is made and saved, measured as `live` measures a file
([A live rip](#a-live-rip)). Not known until it is built: how far behind the
sound a phone's rip runs, beside the ear's 3.3 s wait.

## Lab

### Keep a corpus's frames in less disk, losslessly

- Priority: P3
- Affected files: `tune.go` (`writeRows`, `bandsLength`), `lag.go` (`bandsRows`),
  `tool/rip-train/train.py` (`FrameFile`), `tool/rip-train/datacheck.py`,
  `tool/rip-lab/audit/corpuscount.py`, their tests

A corpus is its `.bands` but for its labels ([Rip
training §2](rip-training.md#2-the-frames-loop_nnnbands)). Each value's four
bytes laid out as planes and deflated keep the frames to the bit in 0.61 of the
space, on eight loops of `corpus <dir> 24 4 aug gen nowav` and on recorded sets
alike. A disk made to compress the files as they stand keeps 0.72 with no change
here ([Agent notes](agent-notes.md#corpus-and-bench)), so the format is owed for
the 0.11 between. Close: blocks of frames each so stored, under an index the
trainer seeks a window's blocks by, read by every reader above, and the
trainer's builders' windows a second before and after.

### Keep a corpus's frames in half precision

- Priority: P3
- Affected files: as the item above, and the corpus manifest

Frames as float16, laid out and deflated as in the item above, keep 0.25 of the
space, but every value moves, a model's dB planes by up to 0.16 dB, so a corpus
so kept is another corpus. Close: a round trained on each, read as a change to
the corpus is ([AGENTS.md](../AGENTS.md#training)).

### Keep a mix's placed marks through a labels pass

- Priority: P3
- Affected files: `tool/rip-train/mixes.py` (`marked`, `corpus`)

`corpus <dir> from <list> labels` writes each label from its list's row, where
`placed` is the loop's word, and `mixes.py` marks each note after (`marked`), so
the pass drops every note's mark over a corpus `mixes.py` drew (12,182 over 50
mixes). Close: `mixes.py` marks a corpus that stands from the mixes' own labels
its `mixes/` folder keeps, run after any labels pass over one.

### Name a loop's voices once in its label

- Priority: P3
- Affected files: `tune.go` (`corpusEvent`, `corpusLoop`), `tool/rip-train`
  (`train.py`'s `Label`, `mixes.py`, `table.py`), `tool/rip-lab`'s label readers

An event carries its voice's genes whole, so a label repeats a voice at every
note: 916 of 1,474 KB over 24 loops, where the distinct voices are 18. Labels
are a small share of a corpus, so the gain is the trainer's reading of them.
Close: a table of the loop's voices, each event naming its row.

## The tests

### Take the race suite's time down

- Priority: P2
- Affected files: `stapes_test.go`, `.github/workflows/test.yml`,
  `.github/race-seconds.txt`

The suite takes over an hour under the race detector on four cores by the weights of
`.github/race-seconds.txt`, which the workflow splits over seven jobs of some ten
minutes each ([agent notes](agent-notes.md#the-race-suite-and-ci)). What is left:

- Beside the lag's and the silent hit's fits below, the heaviest set the
  shortest a job can be: the judge 269 s, a kit's passes 207 s, `fits` 177 s,
  `live` 162 s, the fitted and refined song 152 s. Each runs what its rule takes
  at the least. The refinement's every judge renders and hears the whole song;
  the judge test's time is the rip's accounting (`RipFrames.account`), which
  only audio shortens, a third of it plain the walk for a loop the judge and the
  installed scores rule apart (`truthFixture`'s `holds`); `live` hears twelve
  seconds through two ears, each a stream and two rips.
- Two splits were weighed and not taken, since each takes tests from the
  detector. Racing the light tests alone and running every test plain: the 27
  tests that render or hear audio for half a second skip under `-short`, and
  the raced run is 113 s on four cores with the lightest test of each
  goroutine stapes starts kept in it (the fit's and `tune`'s searches,
  `corpus from`'s workers, the screen's long verbs), but a race only a heavy
  test reaches goes unseen. Or that on a pull request and the whole raced
  suite on main, which shows such a race after its merge.
- The lag's fit and readback, `TestARecordedKitsHitsAreMovedOntoTheirSound`,
  takes 212 s raced, fourteen times its plain 15.1: two thirds of it are
  eighteen kits' renders, each drum rendered three times as its eq, its shape
  and its binding are set. The silent hit's,
  `TestAHitThatDrawsNoSoundIsToldByItsRise`, at 384 s, fifteen times its plain
  25.6, is the heaviest until the list is measured again: 36 kits' renders, and
  the band frames of their 48 takes, a quarter second each. A fit on 12
  recordings in place of 24 reads 2.5e-3, a silent hit's rise having a long tail.
- A push to a branch with a pull request open runs the workflow twice, for the
  push and for the pull request; `claude/*` in the push trigger is what tests
  a branch before its pull request opens.
- A job uses one core of four: tests run one at a time while a session
  registers in the audio module's process-wide registries.

## The repository

### Carry Go's notice with stapes mobile

- Priority: P1
- Affected files: stapes mobile's `android/` module and its APK,
  `stapes_test.go` (`TestTheNoticesNameWhatTheBinaryLinks`)

`NOTICES` holds the license of Go's standard library and of golang.org/x/sys and
x/term, which a desktop binary links; `make install` puts it beside `LICENSE`,
and a test holds it to what `go list -deps ./...` links. What remains: [stapes
mobile](#build-stapes-mobile) packages both in its APK, and the test reads its
module's `go list -deps` too.
