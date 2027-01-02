# Agent Notes

What agents working on stapes learned that no rule in [AGENTS.md](../AGENTS.md)
and nothing in the [README](../README.md), [stapes.md](stapes.md) or
[rip-design.md](rip-design.md) states: facts that cost a session an hour to
rediscover, and how to check them. Read it before starting. When a task teaches
you one, add it in the same PR, one bullet under its topic; delete a note that
proves wrong or that a document now states, and link the document instead.

## Toolchain

- The `gofmt` on a container's `PATH` can be older than the module's Go and reject
  generic methods ("method must have no type parameters"); run
  `"$(go env GOROOT)/bin/gofmt" -l`.
- `lixenwraith/transformer` and `tool/rip-train` agree to float32 rounding: redo
  the check its [agent notes](https://github.com/lixenwraith/transformer/blob/main/doc/agent-notes.md#the-float32-check)
  give before trusting a trained file after any change to either side. A corpus
  loop's frames come from `stapes -s` over a script of `corpus <dir> 2 4`,
  about a minute; `corpus 8 4` plus sixty training steps of a width-32 model
  also take under a minute, enough to exercise the whole training path. A grown
  notes model's file is held so by a test (`TheLongConvolutions`), Go's float32
  against PyTorch's forward in float64 at the cell net test's bound, 1e-5 and
  as much again of each value: against PyTorch's float32 forward the two sides'
  roundings add, and on frames of noise passed that bound by 4.5e-6.
- The trainer's tests that hear a file in Go (`transformer_go`) find the
  transformer module by `go list -m` from the root: a version not yet tagged is
  heard through the builds' `go.work`, `GOWORK=` on the `unittest` command, and
  a commit whose trainer writes a layout a later commit of the dependency
  changes is heard against that commit's tree (`git archive`), not the branch.
- Build the binary from `./cmd/stapes`: `go build -o bin/stapes .` writes the
  library's archive under that name, which then refuses to run.
- A script fed as `-s /dev/stdin` reads its relative paths from `/dev`: write
  the script to a file in the folder its paths are meant from.
- An untyped integer constant divides as an integer: with `sampledSpeak = 6`,
  `math.Pow(10, -sampledSpeak/20)` is `math.Pow(10, 0)`. Write `20.0`, as
  `sampledFloor/20.0` does; nothing warns.
- A phrase in the docs wraps, so count one over the whole file, `\s+` between
  its words: `perl -0777 -ne 'print scalar(() = /\b[Tt]he\s+model\b/g)'` over
  v0.24.0's tree counts 26 where `git grep` by line found 20.
- A change that needs an audio not yet tagged names the tag in `go.mod` and
  builds through a workspace kept outside both trees: a `go.work` of `use
  <stapes>` and `replace github.com/lixenwraith/audio vX => <audio>`, named by
  `GOWORK=` on each stapes command. A `replace` in `go.mod` cannot be
  committed, `use` of both trees still reads the tag's `go.mod`, and a
  `go.work` in a parent directory breaks the builds inside the audio tree.
  `go.sum`'s two lines for the version are a hash of the module's files, so
  they can be computed from the audio branch's tree before the tag and are
  the tag's while a squash merge leaves that tree as it is; compute them
  again when the audio branch changes. `golang.org/x/mod`'s
  `zip.CreateFromVCS` of the branch's commit into `dirhash.HashZip`, and
  `dirhash.Hash1` over its `go.mod`, give them; run on a tag already in
  `go.sum`, the same tool gives its lines back.
- A test that needs a property of a loop writes the loop or walks a bounded draw
  for one, failing as no fixture: the bank's voices and mix move every render,
  and a loop that held one held it by chance (`truthFixture`'s `holds`, the
  crescendo of `TestTuneTruthScoresDrumsAndBarsWhereATruthGivesThem`). A fixture
  loop is an arranged, steady one named by its seed: when a change to the
  generator or an audio version fails such a test, read the seed from the
  environment in a scratch copy of the test, walk a dozen for those every test
  of the fixture passes, and write one in. To tell the bank from the engine
  when a test moves with an audio version, lay the last version's `bank/*.toml`
  over a copy of the new tree (`git archive`, `git show <tag>:bank/<file>`), a
  file or a field at a time, and run it through a workspace on that copy.
- A cloud container holds no PyTorch: `make venv` installs the CPU build in
  two minutes, and `tool/rip-train/.venv/bin/python3` runs the trainer and
  `judge.py` from then on. Where the container cannot resolve
  `download-r2.pytorch.org`, which the CPU index's links name, `make venv`
  stops at the wheel: the index page lists each file with its sha256, the same
  file is at `https://download.pytorch.org/whl/cpu/<file>`, and `pip install`
  takes it from disk once `sha256sum` agrees, then `requirements.txt`.
- A task names main's commit as it was written, and main can be rewritten before
  it runs, a docs commit replaced by its amended self, the one named then on no
  branch: `git fetch origin main` and branch from that. A cloud clone's `main`
  and `origin/main` can be days older still.

## Tests that flake

- A test waiting on mixer state gives it seconds, since the mixer drops ticks
  under load ([audio notes](https://github.com/lixenwraith/audio/blob/main/doc/agent-notes.md#tests)): load
  the root package with ~24 race processes pinned to one CPU (`taskset -c 0`)
  to see one time out.

## The race suite and CI

- By the weights of `.github/race-seconds.txt` the suite takes 68 minutes under
  the race detector on four cores; a CI runner takes from 0.7 to 1.6 times that.
  A test that renders or hears audio runs 9 to 20 times slower raced, and 85% of
  that CPU is the detector watching one goroutine's arithmetic; a light test
  costs 0.65 s raced, a session's start and stop.
- CI races the suite as seven jobs (`.github/workflows/test.yml`): each lists
  the tests, deals them heaviest first to the lightest of seven shares, and runs
  its own. `.github/race-seconds.txt` weighs the tests of five seconds and over and
  any other weighs a second, so the list only balances: a test it does not name
  runs all the same, and a name no test has is ignored. A new test that renders
  or hears audio for a third of a second plain goes in at fifteen times its
  plain seconds, until the list is measured again.
- To measure it: `go test -race -timeout 3h -count=1 -v . > raced.log`, over an hour,
  then under the file's comment lines
  `awk '/^--- PASS/ { gsub(/[()s]/, "", $4); if ($4 + 0 >= 5) printf "%.0f %s\n", $4, $3 }' raced.log | sort -k1,1nr -k2,2`.
  More jobs than the suite's time over its heaviest test's gain nothing: by the list,
  4,695 s over 514 is nine, where the seven jobs take shares of 671 s.
- A cloud container's four cores race the suite slower than the list's machine:
  `TestAFittedRipCompressesToASong` took 398 s there on main against the list's
  152. Weigh a new test raced there by a listed test raced beside it.
- What a test costs raced is the seconds of audio it renders and hears, so a
  fixture is sized by its seconds: a rip refuses under four, which two bars at
  110 bpm clear, and `live` hears twelve, since of ten no bar freezes ahead of
  the recording's last second. A test that needs a rip, a bench or a save
  another test makes of the same recording goes into that test, not beside it.
- Tests cannot run side by side in one process, so `t.Parallel` is out and a
  job uses one of its runner's four cores: a session registers its sounds,
  voices and patterns in the audio module's process-wide registries, which
  `teardown` resets.
- CI's Python job caches pip's downloads under a key that names the PyTorch the
  index gives (`pip index versions`). `setup-python`'s own cache is keyed by
  `requirements.txt`, which no release changes, and a cache found is not saved
  again, so from the next release on every run would fetch PyTorch. A hash of the
  index's page is no key either: the page ends in a timestamp that moves without
  a release.
- That job's Python is 3.14 because rounds run under it: every test passes under
  3.15 too.
- PyTorch's threads buy the Python tests little. On a container's four cores
  `make test-py`, one process, takes 115 s and 335 s of processor; four processes
  of one thread each (`OMP_NUM_THREADS=1`), the tests dealt by class with
  `unittest discover -k`, take 63 and 146. Where the shell sets
  `MKL_NUM_THREADS`, set that to 1 too: PyTorch reads it first, and six processes
  of thirteen threads each had not ended in ten minutes.

## Verbs, words and documents

- `slot` is asynchronous: the mixer applies the pattern a tick later and
  `SlotPattern` reads silence until then, so a verb that acts on what was just
  slotted reads the session's own `slots`, as `render` does; a test that checks
  the engine's readout waits a tick.
- A test that hears what the session plays hands `NewSession` its speakers
  (`Options.Sink`, `earSink`): the mixer writes them a period at a time in real
  time, so the test waits on what it reads (`waitFor`), never on a count of
  ticks. The binaural bed is the one thing the stream's two channels differ by.
- The searches stapes runs are sized by fields a test shrinks
  (`Session.fit`, `Session.compressOpt`), not by constants: the rip test fits two
  notes over one generation of four and still walks every path. Seeds past the
  pool size are dropped by the engine without a word, so a pool smaller than the
  registered voices fits from the first few only.
- A command line splits on blanks (`splitArgs`); a path with a space travels in
  double quotes, which the TUI's files add. Quotes at an argument's start are
  grammar now, so a `set` value in quotes loses them.
- `-config-dir` names the root alone: the search path still holds vif's audio
  folder under `os.UserConfigDir()`, and the bank vif installed under it, so a
  run that must play the instruments alone, a corpus or a bench to compare,
  points `XDG_CONFIG_HOME` at an empty directory too, as `pipeline.sh corpus`
  does; its `bench` does not, so a `sounds.toml` there retunes the loops it
  grades on. Build stapes first: `go run` under that
  folder reads its `go env` from it (`GOENV`) and writes its telemetry there.
- **A word is a path by its dot, never by its digits.** `badName` refuses
  dots, so a dotted word is always a path; a bare number is a valid entry name
  (`cp p.track.0 5` makes the pattern `5`). An index argument goes only where no
  name can stand: `mv`'s second word after a dotted first, `add`'s and `dup`'s
  optional second, never a last word `cp` reads as a new name.
- **A test's `ffmpeg` is the machine's or a false one.** A test of a coded sound
  makes its file with `ffmpeg` and skips by name where that is not there (`coded`);
  the failures are tested by scripts put alone on the path (`falseTools`), whose
  shell then finds no program but its own words, so a script of one loops and
  echoes and never sleeps. A FLAC of a 16-bit WAV decodes to the WAV's samples,
  which holds a decoded rip to the WAV's own.
- **A document changes only through its methods.** `put`, `del`, `rename`,
  `markDirty` and `replaceAll` record an entry for undo from the document's
  shadow before they change it, since a command mutates an entry in place and
  marks it after. A write to `byName` or `order` that skips them is one undo
  cannot see, and it then restores a stale order.
- **An undo records its own inverse.** `docEdit.undo` opens an edit on its
  document, touches what it restores and settles it before it returns: the edit
  it gives back is the one `redo` undoes, and `closeEdit` finds nothing open to
  push. An edit `closeEdit` pushes clears `redos`; `cmdRedo` pushes through
  `history.push`, which does not.
- **One arm asks for every delete in the TUI.** `armDelete` holds one thing, by
  a name its kind prefixes (`entry:`, `field:`, `track:`, `pattern:`), and
  `handle` withdraws it on any key but Delete or Backspace (`isDelete`), so a
  second press deletes only what the first asked for.
- **A save's source is the file at the document's provenance, read at the
  save** (`authored`): never the target, so `save <kind> <other>` carries the
  macros and comments there, and never kept from the load, so undo restores a
  path and no bytes. With none to read, or over a file `Marshal` wrote, the
  library's save gives `Marshal`'s bytes, so a document stapes made is written
  out in full through any load and save, as before. The sound save passes the
  root's `include` too: left out, the author's line is deleted.
- **Patterns seeded from the built-ins carry `doc.bank`**, the bank's music the
  session found, provenance that is no `src`: `seedBuiltinPatterns` sets it
  after `replaceAll`, which clears it for anything else, and an edit records
  and restores it beside `src`, so undoing a load brings it back. `src` cannot
  say it: the TUI reads `src` as a path or
  none (`saveModified`, `openFiles`, `promptSaveHere`), and a seeded
  document's first `^S` must still ask where, and no save may land in vif's
  bank. While `src` is empty the save writes over that file's text, read again
  (`authored`), never to it; once a save names a file, the file wins. The
  seed parses the bank's document for its order, 9.6 ms once: the registry
  holds the code-owned `melody_gen` first, by its fixed ID, where the bank
  writes it 31st, and only in the bank's order is a seeded document saved
  with no edit the bank's bytes.
- Nothing checks a doc's links or its verbs. A short script slugs each heading
  as GitHub does (lowercase, punctuation and `§` dropped, spaces to hyphens)
  over every `*.md`, the other modules' from a `git clone --depth 1` of their
  main, which a cloud container reads though they are not its repositories;
  another looks each usage of `command.go`'s table up in the README, the
  alternatives split at ` | `.
- A test of a document stapes made passes with no source at all, so each
  save's source is held by an authored document alone: the patterns' by
  `TestASavedDocumentIsStillItsAuthors`, the sounds' and their `include` by
  `TestADocumentSavedElsewhereCarriesItsMacrosAndComments`. To see that what
  stapes made saves as it did before a change, run one `.slab` (render, rip,
  compress, save, load, edit, save) through a binary of each tree, headless with
  an empty `XDG_CONFIG_HOME` and a `-config-dir` holding `ripframe.bin`: the rip
  repeats, so the files `cmp` equal, ten seconds a run.
- The test bank is cut again as audio's stand-in is
  ([audio notes](https://github.com/lixenwraith/audio/blob/main/doc/agent-notes.md#the-snapshot)):
  vif's `music.toml` loaded, the patterns no test names dropped, saved over
  vif's bytes, and the test bank's own head comment put back. It then saves to
  its own bytes and each pattern decodes as it did.

## Songs and the TUI

- A song plays through the live sequencer by scheduling each bar's patterns
  quantized while the bar before plays (`conduct`), never by setting them on the
  tick that sees the bar line, which lands them a tick late and loses the
  downbeat's hits. The melody slot's boundary is its pattern's cycle, so a
  four-bar pattern there holds the change for up to four bars; the dictionary's
  one-bar patterns change every bar. A front end that ticks sets `Session.ticked`
  and calls `conduct`; without one `song play` conducts itself until the song
  ends, with a deadline past its length in case the transport never moves.
- A running transport holds a new tempo for the next beat and a new meter for
  the next bar line, and `ResetMusic` drops what it holds: `playSong` stops and
  resets before it sets the song's, or a song played over a running transport
  kept the old tempo and meter. The reset empties the slots too and keeps each
  slot's mute and the track mask held for a pattern, which comes back with it:
  `music reset` slots the session's patterns again.
- A verb that takes seconds freezes the TUI if it runs in the event loop: the
  first rip from the TUI's files read as a crash. `longVerbs` run on a
  goroutine; while one runs the screen draws the frame it found (`busyFrame`),
  the log and the rows under the body only (`drawBusy`), so nothing reads the
  session the goroutine owns, and `LogBuffer` takes a lock because both sides
  write and read it. A test of such a verb ticks (`KeyNone`) until `busy`
  clears; a test that reads the frame a rip found reads it right after `exec`,
  which draws it before the verb starts.
- A verb stops through the session's stop (`armStop`, `askStop`, `stopped`,
  `stopCtx`): a search passes it to `Run`, a loop checks it between its steps,
  and a call into another module that takes minutes runs `apart`, so a stop
  returns at once and the call runs out unseen. A stopped verb wraps
  `errStopped` with what stands (`stoppedAs`), and puts back what it changed.
- A live rip reaches the screen as layouts the verb makes on its goroutine
  (`liveShow`), each a copy no one writes again, through an atomic pointer
  (`Session.live`), so the screen still reads nothing the verb owns; a layout's
  level reuses the last one's marks up to the frozen bars' end, whose beats are
  frozen too. Only a screen sets `liveWanted`, so a script's `live` lays nothing
  out. A test of it ticks and loads the pointer until a layout it wants comes
  (`liveUntil`), on `TestLiveKeepsTheRipRipMakes`'s loop, whose bars freeze
  before it ends: some 2.4 s each plain and 30 s raced.
- **A song's track tells its line by the voice it names, not by its place.**
  `compress` lays a bar's melody pattern as a track a line over the bass, each
  only where the bar has notes of it, so a bar of the second line's notes alone
  holds that line first. A track names `<name>_<line>_voice` (audio's
  `Rip.LineVoice`: the line's family, or melody and under) wherever the models
  heard a voice, and the shipped `lead` and `bass` where none was (the tests'
  analysis before a `fit`), every line over the bass then on one voice.
- **A ripped song's bar often begins with a tempo word**, since a bar names one
  wherever the song would stray from the recording's time, a steady loop's too where
  the rip lays a bar line three frames off. A path counts the words
  (`loop.bars.0.0` can be `112bpm`, and unset it leaves a bar of five patterns, which
  no song may hold): a slot is found from the bar's end, or by `SongDef.Patterns`.
- **A hit's length plays only where it is passed on.** The engine reads a
  step's `length` (a song), and the sampled transcript hands `RipHit.Length` to
  `RenderHit`; a new place that plays hits by hand passes it too, or a rip's
  short cymbal rings whole there
  (`TestASampledHitSoundsItsOwnLength`).
- **A note's program is 0, a grand piano, unless it is set.** Audio gives a
  heard note and one given as text `Program` -1, and the sampler plays a note
  of any other on its program's family (`sampledSpan`): a rip a test builds by
  hand sets -1 on each note (`synthRip`), or every line plays as a piano.
- A song's `kit` names sounds `SetKit` finds in the registry, and its
  patterns' tracks voices `DefinePattern` does: `load sound` leaves what it
  brings unregistered until `apply`, so `songTimeline` applies the dirty ones a
  song plays before its render or play. The engine keeps one drum's takes for
  offline renders, so a render on a kit other than the transport's renders both
  kits' takes again.
- The terminal package sends one `EventError` when its read or a write fails, a
  hung-up terminal's EOF among them, and `EventClosed` at every poll after:
  `RunTUI` closes on either. It takes SIGTERM and SIGHUP itself too, a second
  one unread ending the program with no word, unless `SetSignalMode(false)` says
  they are the program's, as `cmd/stapes` does, which says what one cut short.
  `PostEvent` drops what finds its 16-slot queue full of ticks, so `cmd/stapes`
  posts a signal's `EventClosed` until the loop ends.
- A test of the rip view rips for real only where the rip is the rule: a rip of
  eight seconds costs some 5 s raced. Others register a `ripped` of their own
  (`synthRip`, a header-only WAV for a rip's line, `sparseWAV`), and a test of the
  long-verb machinery registers a verb it releases (`holdVerb`). A TUI test sets
  `Session.ticked`, or `s` holds the key until the song ends.
- Rip's stack has a row for a decoder's stage only where `Rip.Stages` holds a
  change of it, so a test of such a row sets `Stages` on a `synthRip`
  (`stagedRip`). A hit the bars laid is a `RipMoved` whose `End` is where it was
  laid: the bars' row leaves those to its lanes and says only what it dropped.
  A rip comes up with its bars opened, so a test presses `Esc` twice to reach
  the row of rips.
- While a long verb runs the session is its alone: the screen draws the frame
  it found, the tick conducts only a song that played as it started, on a copy
  of what a song needs (`aside`), a second `^Q` reads nothing, and a
  close says what was unwritten as the verb started (`busyUnkept`), since
  `Unkept` ranges over `rips` as a rip writes them. A test reads the session
  before the key or after `settle`: CI's race run fails it otherwise.
- A rip's heap at its peak, through the tests' harness, is 1.7 to 1.8 MB a
  second of a 44.1 kHz stereo recording (64 s ripped in 2.75 s): `roomFor`
  asks 4 MB a second heard of what the system says is free.
- A pattern alone (`playAlone`) is a buffer over a stopped transport, which
  `conduct` starts again as the buffer ends: a host that does not tick waits
  inside `play`, and a TUI test sets `Session.ticked`. `stopHearing` and the
  `music` verbs clear `alone`, or the stop they made is undone as the pattern
  ends.
- The TUI's four rows under a place are drawn after the place (`draw`): the
  line that says what Enter does reads the fields' nodes and how many rows of
  the keys page are left, which each sets as it draws.
- The row over a prompt is the log's last line, or what the prompt takes
  (`promptHint`), which `openPrompt` clears: a caller sets it after the prompt
  opens. A refusal opens the prompt again with no hint, so its line shows. A
  test that opens a prompt itself draws (`render`) before it reads the screen,
  as `press` does.
- A TUI line joined of parts by ` · ` is fitted with `fitParts`, which drops
  whole parts from its end: the part a reader can least lose goes first. The row
  of what was last said cuts a path to its file (`shortPaths`), so a verb's
  words stay as they are.
- Every frame goes to the terminal through `flush`, which lays wide runes in two
  cells and drops what takes none; a test of a name's columns reads `a.cells`. A
  row is measured by `columns` and cut by `fitEnd`, `fitStart` or `fitName`,
  never by the terminal module's own, which count letters.
- **What `hear` plays is read off the deck, never the clock on the wall**
  (`heardAt`, `eng.Deck().State()`): under the `null` backend the mixer runs in real
  time, so a test waits for the place it wants and compares within what a period and
  a slow machine take. A test that puts a rip in `Session.rips` by hand gives it
  samples at 44.1 kHz and one channel, or `hear` looks for its file.
- **The sampler lays a note in pieces of its recording** (`laidNote.pieces`), which
  `play` adds into a corpus's part and a deck's track takes as clips of one shared
  buffer. A change there is read over a `sampled` corpus before and after, and a
  container has no NSynth: 16 kHz tones written under its names, a key every six
  semitones and 4 s each, give one that takes seconds.
- A test of the mouse sends an `EventMouse` at a cell the last frame drew
  (`ripView.drawn`, `pointer`), so it draws before each. Reports typed into a pty are
  SGR's, `ESC [ < button ; column ; row M`, counted from 1.
- A test of a set of cuts opens it as the screen does, `a.exec` and `settle`
  (`inSet`), not by `runs`: what the screen does after a line, and the line that
  follows it (`goOn`), come only that way.
- To see the screen as it is, run the binary in a pty, `-headless -T`, and read it
  with `pyte`: a test's `screenOf` shows the cells and not what a key's bytes are read
  as. `Esc` waits some ms for the rest of a sequence, so a key typed at once after it
  is read with Alt.
- `Session.slots` is what each slot was last asked for, `Engine.SlotPattern` what
  sounds there: they part until the next bar line, and a song asks its next bar
  ahead. A key that shows, gives back or stops one reads both (`waits`, `vacate`,
  `settleSlots`). A start or a stop is taken a buffer later, so a key asks
  `musicOn`, not `IsMusicPlaying`.
- A flag that says how a rip stands (`ripped.compress`, `voices`) is not undone
  with the documents: the TUI keeps by checksum what each verb wrote
  (`noteMade`) and reads the flag back from what undo left. A verb new to
  writing a rip's entries goes into `makeVerbs`, and what it writes in `writes`.
- The command line stays open after Enter, so a key test that runs a line and
  goes on presses Esc first; `song` is a long verb, so a test settles after
  Space on a song's row.
- No test sends a frame through the terminal's output: `frameTerm` drops it. A
  terminal version that changes what is sent is read by running `stapes -T
  -headless` in a pty over the same keys on each build, under
  `TERM=xterm-256color`, `TERM=linux` and `COLORTERM=truecolor`, the screens a
  terminal emulator (`pyte`) reads compared cell by cell, and the bytes sent.
- A grid given to a rip (`RipGrid.Beats`) is read as the times of the sound,
  every bar's first beat kept and the beats between laid evenly, and the rip
  gives its beats two frames (23 ms, audio's `ripOnsetLead`) before the sound
  it read them from: a rip's own `Beats` given back as a grid move 23 ms each
  time unless given that much later (`ripOnsetLeadSec`), which
  `TestAPassOfTheBeatRipsAgainOnTheTaps` holds.

## The rip and its truths

- **A stage's loss is read off the rip's own record**: `truth` ends with its
  stages and `tune ... truth` says them a condition (audio's `ReadStages` over
  `Rip.Stages`, which the session's rips and every take keep). A reading is
  `tune 2 0 truth <list>`: no generation, so nothing searched and no set written,
  each figure under the root's set said before and after alike. Over 480 mixes
  from kept frames it took 220 s of one core where `tune 2 1 truth` took 2,352 s,
  whose search found a set, put each gene it moved back alone over every
  recording and read the list again under it. It rips each recording once, so
  `readback` has it hold 0.2 GB of them (`HOLD`) and not the verb's 2: over 40
  mixes a run's peak is 0.6 GB for 2.1, as fast, the table the same to the byte.
  Each reading still takes a root of
  its own (`tool/rip-train/pipeline.sh readback`), which holds the set and the
  judge it is read under. A condition's `grids` line counts its rips by the path
  that decoded their grid (audio's `Rip.Path`), which a set's `grid_margin`
  chooses.
- **A condition line a search moved says its figures twice**: `<A> before; <B>
  after`, where one it left says `<A>, before and after`. A pattern that reads a
  line to its end takes the written set's figures: `table.py`'s stop at the
  first (`OWN`, `UNSAID`).
- **Beside the heads the decoders read the recording**: the bass's own-pitch
  and steady-rise rules, `dynamics`, the accounting, `bright` and the drums'
  tones, and a model's front end states no tuning, so the accounting measures
  at A440. A corpus and its `aug`, which renders the same music, part what the
  room, the mix and the tuning cost those stages.
- **A label's ends can lie past its loop**: an overlap's notes ring on past
  its last frame (an event's `end` past the label's `frames`), which the trainer
  clamps; `truth` reads such an end at the recording's (audio's
  `Agreement.Until`) and says how many there were and were wrong as given.
- **A new count's before is the change put back beside the count.** The beats a
  grid lacks at its edges are counted by a verb that came with the change, so
  main cannot say them: a scratch build of the branch with `pickup`, `closing`
  and `at` as main has them, which matched main's figures on 24 loops line for
  line, gave the before.
- **Four bars of a short meter can be under four seconds**: a 2/4 loop of
  `corpus ... 4 ... meters` at 128 or more, and a 3/4 or 6/8 at 176 that
  quickens, gives no rip, 26 of 600 loops.
- **A test's session hears through audio's analysis, by name**: `newTestSession`
  sets `harness` to `audio.RipTestHarness()`, and a test of a session as a person
  runs it sets it nil, so a rip refuses. A front end a test hands a verb is the
  harness, never nil, which audio refuses; no file but a test's names the
  harness (`TestNoFileButATestNamesTheHarness`).
- **A test of what the heads decide writes them over the analysis's frames.**
  The analysis carries no head and a test's small random model marks no beat,
  so a rule the heads settle (a 12/8 read over its eighths or over its dotted
  quarters) is tested through a front end that hears through the analysis and
  writes `Beat` and `Downbeat` by hand (`builtHeads`).
- **A truth of two sections is read as one.** A rip's downbeats count only
  where its one bar is within a tenth of the truth's median bar, which over two
  loops of other bars is one loop's or the joint's: of recordings of two loops
  laid end to end (`tool/rip-lab/audit/joinloops.py`), 22 of 40 whose tempo
  changes and 22 of 40 whose meter does read no downbeat at all. A label's
  `sections` is read by nothing yet.
- **The held-out loops hold few pairs alike in tempo, meter and key**: 12
  ordered pairs among the 126 arranged loops of `heldout-dad4f44`'s read-back
  185, the tempos six and the keys 72; a control of 40 took 480 more loops of
  their line on their build under another seed.
- **`live` keeps the offline rip, and its test compares that, not the
  stream.** `RipStream.Final` rips the samples the stream kept as float32,
  which a 16-bit WAV's are exactly (a 32-bit integer or 64-bit float one's
  are rounded), so the rip `live` registers is `rip`'s to the last field,
  voices included (`TestLiveKeepsTheRipRipMakes`), but in a root with a set for a
  kind of sound, which `live` does not read. The stream's own
  rip differs by design:
  through the test's random model it reads another tempo than the offline
  rip, so nothing in a test should pin the measure's numbers.
- **A bar's delay is from its end, and paced it is the clock's.** Unpaced,
  where the sound is means the samples fed, as if the stream took no time;
  with `pace` it is the time since the first block, which counts what the
  stream took. The first bars freeze together once six are tracked, seconds
  behind, so the worst bar is taken after them.
- **`live`'s CPU is the process's** (`syscall.Getrusage`): the transformer
  runs a model across the cores, so the time a call takes is not what it
  cost. The mixer's and a screen's are in it; measure with the music stopped.
- **The ear's short wait shows in the drums, not the notes.** Audio's
  `FrontEnd.Ahead` at half a second leaves every pitched head as the whole
  recording's (they are the notes model's, whose reach it still waits) and moves
  the frame model's, the drums among them: count the stream's kicks and snares a
  bar, not its notes.
- **A thread's evidence is random weights.** A cloud container holds no
  trained weights and no recordings. After threads merge, `live` over a few
  recordings through the installed pair, the offline rip's note counts against
  the last reading and the two `corpus` digests take minutes and say whether
  the merge holds on what the rip is for.
- A truth holds one note a frame and pitch, since a rip reports one, and none
  outside the pitches the rip's front end tells apart, or notes no rip can give
  cap its recall. `tune ... truth` and `rows` leave the second kind out
  themselves (`matchHeard`, by `Rip.Range`, under the transposition the match
  finds). `truth` still lists such a note as only given
  ([todo](todo.md#say-what-truth-does-with-a-note-outside-the-rips-pitches)).
  A doubled note's name is right when it is any family sounding there, and its
  names are printed apart ([Rip training §5](rip-training.md#5-the-targets)).
- A scorer is code nobody trained: a new scorer gets a test or a count made
  apart before a figure from it is used. A table is one decode's: when audio
  moves, rebuild the reading tools between rounds and read the baseline again.
- **Which genes a score sees is read by a sweep, not by a search.** A scratch
  test in audio's package rips rendered loops through `strikes` at five points
  of each gene's range, and says which scores and which of the rip's fields
  moved: over two loops of eight bars, 160 s, `release` moved the ends alone, no
  gene the key or the chords, and F1's counts held while `strike_low` and
  `voicing` moved onsets within the window. Rerun it before calling a gene seen
  or blind.
- Every loop `bench` draws starts on a bar line, which rewards a
  decoder that leans on a recording's start; only `corpus ... meters` starts
  loops part-way. Read bars on loops cut a quarter to three quarters of a bar
  in, the truth's lines moved by the cut, beside whole ones: a search fitted on
  whole loops alone can learn the lean. Read a key so too, on loops cut a bar or
  two in from each side: the arranger's progressions open on their tonic chord 78
  times in 100, cut 18, so a rule leaning on the opening gains on whole loops alone.
- Write a truth from a score or a MIDI file, never from memory.
- Score recordings pooled (every note once) beside their mean: a few notes move
  a short recording's F1 far.
- Two transcripts of one piece are a check no single rip gives: two recordings
  of it, compared by `agree` (the transposition that matches most, a fitted time
  map), show how far the pitch content agrees and what the ear misses. Ask for
  the melody as notes and for a solo take of the lead; they are the ground truth
  the numbers lack.
- **A score of the mix drifts the parts.** Fidelity grades the whole render,
  so a voice that fills the spectrum scores above the voice that sounds like
  its line, and `refine` turned every voice electronic while the number rose.
  Where a part has a measure of its own, the fit's distance from the
  recording's notes, hold the part to it and let the whole's score choose
  among what passes.
- The dictionary search (`dictionary.go`) rarely beats the greedy grouping it
  is seeded with under a Jaccard distance, which is expected, not a bug: the
  size term and the greedy pass apply the same pressure.
- **A truth's lines are its file's, not the rip's.** `MatchNotes` pairs a note
  only within its line, and a MIDI truth files notes by `ReadMIDI`'s rule: a
  guitar's has no bass line, so the low strings a rip not told who plays puts on
  its own count as an extra and a miss each. `truth`'s `notes` row and `tune ...
  truth` count by pitch and onset (`Agreement.All`); `truth`'s rows by line and
  its `every part` row still count within lines.
- A truth on the recording's own clock (a label's, GuitarSet's) needs no time
  map, and the matcher's, fitted from the notes and moved as they change, costs
  it. Say `timed`, to `truth` or as a list line's fourth field; its hits too: a
  groove matches as well a whole number of beats off, and a search put a drum
  take's hits two beats off.
- The voice a model hears for a line is the fit's first seed, what the fit's end
  is held to (`keepHeard`) and the voice `rip` leaves the line on. A front end
  with no voice head, the tests' analysis, leaves every line on the shipped lead
  and bass, so the rip's own patterns name those and a `fit` after registers
  voices they do not name: a test that wants a song on fitted voices runs `fit`
  before `compress`, which names the voices in hand. A change to the fit's
  measure is read apart from the rip first, `fits ... given` on loops whose
  lines are each rendered alone and on their whole loops, then on ripped notes.
- **`fits` holds a line to its label's voice by the genes, at the rip's notes.**
  A bank voice rebuilt from its genes (`VoiceFromGenes`) renders 0.0000 in mel
  distance from itself, so `own` is the voice that played; but it plays the
  notes the rip heard, and a line whose `matched` is far under its `notes`
  reads the label's voice at notes it never played, which `given` does not.
  A container holds no models, so `fits` rips nothing there, and the tests'
  harness hears no voice, so its rows carry no `heard`: a test fills them with
  a random frame model, whose rips hold a note or two a line.
- **A window is heard as the mix of what plays in it.** Set against one note
  rendered alone at its peak, the recording around it holds the line's other
  notes, the other lines and the drums, and a voice whose attack or ring fills
  them wins: on 40 clean loops at the labels' own notes, a ceiling on labels, the
  label's voice was nearest on 0 of 86 lines, a string or modal wave on 57. The
  line's notes in the window, the others' and the hits beside them, each at a gain
  of its own, put it nearest on 40, most of the rest losing to a voice near its genes.
- Read so (`fits ... given`, the labels' notes and so a ceiling: 50 loops of seed
  23, 113 lines a reading, the default sizes), the fitted wave is the label's on
  109 lines alone, 98 in their loops and 82 with lengths and velocities moved as
  the analysis's rip moves them, and 104, 90 and 83 under `aug`, where one note at
  its peak got 82, 48, 45 and 78, 56, 47. The best seed is now the label's voice,
  or the bank voice it was redrawn from, and a fit that beats it does so by a
  twentieth of its distance, wandering 0.1 to 0.25 from its genes where the
  measure hears little: the fits nearer the genes than their seed fell.
- Read on ripped notes through trained models (`fits`, the default sizes, 196
  generated loops of a seed no round drew), the lines whose fitted wave is the
  label's, one note at its peak and then the mix:

  ```
                       aug                   clean
                  peak       mix        peak       mix
  alone   all    120/234   169/234     135/238   218/238
          saw     21/94     72/94       19/87     80/87
          string  13/35     14/35       28/45     39/45
          modal   86/105    83/105      88/106    99/106
  shared  all    107/280   143/280      85/280   161/280
          saw     18/122    86/122      18/128   115/128
          string  17/67      9/67       10/68      4/68
          modal   72/91     48/91       57/84     42/84
  ```

  What fell is a shared line's string and modal wave, a saw now named on 29 and 37
  of them under `aug`, 35 and 35 without; a string alone reads modal on 15 and 4.
  The measure still prefers another voice: on notes held out the fit is nearer than
  the label's own on 115 of 152 lines alone and 189 of 240 shared under `aug` (146
  and 235 at the peak), 117 of 162 and 193 of 250 without (158 and 240). It ends
  nearer the label's genes than the voice heard on 60 and 32 lines under `aug`, 101
  and 52 without.
- **A line two voices share is named by its other voice's loud, long notes.**
  The fit puts one voice on a line and plays every note in a window on it,
  the other voice's too: a decaying wave (a string, a modal bank) cannot
  sustain one, a saw's envelope passes for a decaying note, and on the
  owner's own soft notes, where little of the window is the line, the owner
  and a fitted saw stand within a hundredth. A window's longest and loudest
  notes are listened to first, so the owner holds fewer of them than of the
  notes. `given` cannot show it, as its shared lines are voices doubled by
  another, each line its own notes. A median of the windows, each over its
  nearest seed's, is flat: most windows hold too little of the line to tell
  voices apart.
- **The search stops short within the right wave.** Two thirds of its first
  pool are drawn across the whole genome and crossed into the seeds, and a
  move changes a sixth of the genes by a tenth, so it never refines near a
  point, where the label's voice, a redraw, lies a few hundredths from a
  seed. Each gene moved alone either way by 0.1, then 0.05, kept when
  nearer, finds it: of ten lines `given` stopped short on, all named right,
  seven no longer were, for as many evaluations as the search again.
- **On recordings the fit's measure does not say which voice the song wants.**
  With each line on the heard voice, the nearest bank voice, the fit and the fit
  at four times its notes and generations, the measure and the song's timbre put
  a different one nearest on 8 of 22 read-back guitar lines and about half the
  fit side's lines of every kind; the larger fit raised all four guitars it was
  read on (by 0.02 to 0.16) and lowered a sung take by 0.44, and four times the
  notes or the generations alone raised none of three other guitars. Hence
  `refit` keeps a larger fit only where the song rises: kept by its timbre, it
  lowered the total of the sung takes and the walk's guitar it was kept on
  (singing 0.432 as compress leaves it to 0.427), and kept by its total no kind
  fell in total or timbre (singing 0.449, guitars 0.631 where the timbre's rule
  read 0.620, at 0.003 to 0.016 of timbre), so its total keeps it.
- **A fit's genes are read against the labels over the lines whose wave uses
  them.** A wave reads only some genes (audio's `voice.go`): every wave the
  filter, attack, release, drive, sub and level; the oscillators unison,
  detune, FM, decay and sustain; the string ring, decay_track, bright,
  strike_pos and hammer_hz; the modal wave decay_time, its body genes, bright,
  strike_pos and hammer_hz. The heard voice's ring and decay_time are raised to
  the line's long notes on every wave (audio's `lasting`), so a table over
  every line counts genes no sound uses: over every line the heard ring stood
  0.88 from the label's, over the string lines 0.15.
- **The measure's small gains are right on some genes and wrong on others.** On
  the fit half of `clean-fit-s3401-dry`, putting decay_time back to the heard
  voice cost a modal line's measure 5% at the median and the search's was the
  nearer the label on 76 of 87 lines, while drive cost 0.06% and the search's,
  far on a few lines, held its RMS at 0.25 against the heard voice's 0.10. No
  one bar keeps both, so each gene has its own (`builtInBars`): the middle of
  the bars whose first round brings that gene nearest the labels (its squared
  distance summed over the lines whose wave uses it), or where every line goes
  back the least of those. Where the fit names another wave than the models
  heard (68 of 267 lines), the label's was the heard on 44 and the fit's on 14,
  hence the wave's bar. Both were fitted through the notes model installed then
  (937c16dc), whose heard voices the fit is held to: another notes model's
  heard voices want them fitted again, which `bars` does on `fits` rows
  (`hold` in `tool/rip-train`) into the root's `ripbars.toml`.
- **The hold serves the engine's voices.** Held on every kind, BQ's eight sung
  takes fell after a round of refine (0.466 to 0.437, one 0.409 to 0.285): a
  singer's heard voice is none of the engine's, and the walk took the fit back
  to it whole, so a recording read as voice is fitted free.
- **Drums under a sure family are a rate, counted on recordings.** Read on the
  first rip at the root's own thresholds, a hit or two read two GuitarSet comps of
  17 as drums under a family head giving a guitar 0.999; over `rounds/bq/list.tsv`'s
  fit rows the most hits a minute with no drum labeled was 16.3 and the fewest with
  148.1, so `kindDrums` is the middle on a log scale. On the read-back's generated
  loops the groups meet (297.5 with none, 22.4 with drums), so the rate is asked
  only under a sure family. A new model or first-rip threshold: count them again.
- **A guitar's lines are held to the string by ear, not by the song's score.**
  On three GuitarSet recordings the song's total preferred the waves the fit
  kept (modal, saw, modal) by 0.04 to 0.09, and the listener heard each nearer
  a guitar with every line on the string; the notes model named none of them
  string. A kind's row holds its lines (`ripKinds`), and a change to a guitar's
  is judged on a guitar's page by ear, the total beside it deciding nothing.
- **A unison stack or a string is never its own note again.** Audio seeds a
  stack's start phases and drift and a string's burst by the note's pitch and
  its voice's last trigger (`noteSeed`), and `RenderNoteAt` triggers at 0: at
  the render's own onsets, alone, a modal voice reads 0.0000 from its own
  voice, the lead 0.005 to 0.025, the pad up to 0.020, the pluck 0.003 to
  0.019, and a voice within 0.02 of its genes is as near as often as not.
- A label's and a rip's onsets sit on the frame grid, up to 5.8 ms off the
  sound: alone at the labels' frames a modal voice reads up to 0.003 from its
  own where at its render's own onsets it reads 0.0000.
- A loop's line alone, as the corpus plays it, is `RenderBars` with that
  instrument alone, carried through the loop's room by `room`'s second return
  and laid at the loop's gain: with the drums' the lines sum to the loop.
- **A fit is its seed's on any number of cores, but for its memo's key.** The
  engine draws every candidate from one stream and scores them side by side;
  `genomeKey` names a genome to three decimals, so two new candidates of one
  generation that differ past the third take whichever began first. A part
  read on one core matched the same loops read on four, byte for byte.
- A miss can be a note the notes model heard, with a strike over `strike` at its
  pitch within four frames: print the strike head at the missed notes before
  training for a miss, and try a rule on every condition before moving it.
- **`Fidelity` puts no price on a wrong note**, so it cannot set a decode's
  thresholds: a wrong note on a partial, a ring or a glide the recording has
  earns it part of what a right one does, so a decode laid again without its
  wrong notes gains F1 and loses `Fidelity`.
- **`refine` judged by `Fidelity` alone moved notes off the recording's.** Of the
  moves a round kept on 64 recordings by kind, the sets' notes bore out a pitch
  in 14 of 173 bars (nearly all octaves), a start in 21 of 128, a silence in 7
  of 40 and an added note in 121 of 312, and the song's notes fell on guitars
  and loops. A bar was fitted for each kind of move on the half of those
  recordings no reading decides: a feature from the frames' strike plane (an
  added note's strike at its step, a moved pitch's or start's over the note's
  own, a silenced note's), and the bar keeping the most moves the notes bear
  out less those they do not, counted a bar of the song at a time. A pitch's, a
  start's and a silence's bar each kept one move, and a length moved the notes'
  ends away on every kind. Notes added alone at their bar (0.698, a sixteenth
  long, one line a note) raised no kind by notes and ends: guitars 0.826 to
  0.824 on the song's own clock, 66 added for 25 right, loops 0.623 to 0.619,
  singing one note a side, the share of right ends falling wherever they were
  added. So a round moves no note: a move returns with a price the sets' notes
  and ends bear out.
- Two renders compared by `Fidelity` are rendered under the same names, each in
  a fresh session: a sound's noise is seeded by its name.
- A judge's fit is read with a collection left out, never a recording.
- A truth that holds one line alone counts every chord the rip hears as wrong:
  read it by that line's notes right.
- **A truth list reads a loop its corpus skips.** A label whose lag could not be
  told (`skip`, no `lag`) keeps its file's times, and a list that names it counts
  the rip against them within 50 ms: 6 of 20 E-GMD train takes drawn by hand were
  such, and one struck head read F1 0.912 by instant over the 20 and 0.941 over the
  14. Leave `skip.txt`'s loops out of a list.
- **A place a label leaves open takes from what is false, never from what is found.**
  Over those 14 takes 184 of a struck head's 6,625 peaks had no strike given within 50
  ms, and 154 of the 184 had a hit in the label's `left`. `truth` and `tune ... truth`
  match first and take what is left over there out of the agreement (`openTruth`), so
  no pair moves; `rows` still labels a strike at one wrong.
- **A row of `left` of no line is a drum's unless it names a `midi`.** A tom's and a
  crash's keys are pitches too (45, 49), so a note told by its `key` alone would
  forgive a false note at every tom left out.
- **A label's `source` does not say what its loop plays.** Of the 41,616 loops of one
  round 3,228 name only a line made of a sampler's notes and 10,399 no recording at all,
  so a search of the sources for a recording known to be wrong finds none there and
  looks clean. What each plays is its corpus's `plays.tsv`'s to say, and a loop it does
  not name stops the run ([Rip training §3](rip-training.md#what-a-corpus-plays)).
- **A ride's bell counts as a ride's stroke in `by cymbal`, a truth's and a rip's
  (`eachCymbal`)**: a rip writes no bell, so a kind of its own would find none and call
  each one written a false ride.
- **A clap has a count of its own, outside the drums' F1** (`countClaps`, the log's `by
  clap`): a truth gives it as a strike of no line, which the drums' count leaves out, so
  counted there it would move every older figure. What a clap is written as is a hit of
  another drum that answers none given, so each such one is a false hit of that drum too.
- **A MIDI file's seconds hang on its tempo events wherever they stand.** A count of
  claps read 204 of 996 playings at 120 a minute, as a file without one, and called 176
  of 1,030 right labels wrong: look one up by a label's own `lag` and frame first.
- Hold-outs are by source, never by file: GuitarSet's players (00 to 03 train,
  04 validates, 05 tests), VocalSet's singers (f2, f8, m3, m5 and m10 held out),
  E-GMD's split, NSynth's instruments, a generated set's seed. Check every
  label's `source` against every validation, fit and test list before calling a
  set unmet, and take a set a round trains on out of every held-out reading, a
  judge's fit included. Music is shared too: an evaluation's loop can share a
  stretch of a score with a training loop, so after a round read whether such
  loops pull ahead, naming every corpus trained on.
- **E-GMD's test split is a few performances on many kits**: a take's name ends
  in its kit (`5_funk-groove5_84_beat_4-4_<kit>`), so a fit on some test takes
  heard the rest's performances on other kits. Of its takes free of every
  training, validation and fit list, few share a GuitarSet song's tempo, so few
  mixes lay a kit in time with a guitar.
- **What trains** is the [data rule](../AGENTS.md#data)'s to say, and of the sets
  [CREDITS](../CREDITS.md)'. At a fresh start, list every input with where it came
  from.
- A set a round adds joins [CREDITS](../CREDITS.md) with some later change, no
  round waiting for it: its title, creators, link, license and what stapes changed
  in it.
- **`rows` knows a recording by its audio alone**: its files are named by
  the first eight bytes of the WAV's SHA-256, the name `frames <dir>` starts
  with. Two list lines over one WAV write one recording, under the first
  line's truth and condition, and a truth corrected later is not read again
  until the recording's `.json` is removed. A corpus directory is one
  condition, so a share of loops left out is a second corpus under another
  `seed`, or a list of the loops with their labels written as transcripts.
- **A test's judge is `judgeBytes`**, a unit a layer whose hidden layers give
  0 and whose output's bias is the logit of the odds named, so a stage rules
  every row alike. It names what its row is read through, the front end's
  `Weights`, whose digests `ripmodels.New` sets from the models, so a front end
  built in a test names them as one loaded from files does.
- **The trainer's judge and audio's are held together by their odds.**
  `judge.py` repeats byte for byte on CPU, a directory's fits writing one file
  on the four threads it takes, and on audio's own rows of left-out loops the two
  sides' odds differ by rounding alone, with no verdict apart. A scratch program
  rips a WAV under the root's judge with `Ripper.Strikes` and `Rows` and dumps
  each strike's stage, odds and row; the file's layers applied to those rows in
  NumPy give the other side. Redo it after any change to the file, the row or
  either forward pass.
- **PyTorch takes its threads from `MKL_NUM_THREADS` before `OMP_NUM_THREADS`.**
  A shell that sets both and then `OMP_NUM_THREADS=1` alone still runs on the
  first's: `torch.get_num_threads()` says what a process took. Products shared
  among another number of threads round apart in their last digits, and a fit
  carries them on: the same rows on 1, 4 and 12 threads gave three judges, each
  the same file again on its own number, however few cores it ran on. Hence
  `judge.py` fixes its own.
- **A count from rows is near `truth`'s decode, not it.** The installed scores
  weigh the candidates that stand in time order, and the read lists the
  strongest strike of a pitch within `strike_gap`, which carries the verdict of
  the candidates near it and is labeled at its own frame: two candidates
  returned around one stronger strike are one row, and a candidate returned a
  few frames after a stronger strike can be a right note whose row is labeled
  wrong. Under a judge a dropped strike is measured against the notes the judge
  kept, where its row was written against those the installed scores kept, so
  some verdicts differ. Read a fit by `truth` over the conditions left out, and
  use the rows' count to see that a fit is sane.
- Singing is the last to come: little truth, many kinds of voice. Report it
  beside every reading and hold no stage back on it.
- The order of work: fix what is already known to help, train a little,
  then measure with focus. Do not measure further ahead of a round to pin
  every open piece first. A reading where little is trained is not a verdict:
  a line only moves forward, and what it cannot do yet is read again after
  the next round.

## Corpus and bench

- The corpus is judged by ear, as music: measure what is heard before changing
  the generator. Over half the energy of the middle loop of 120 lies under 250
  Hz (56%, over 73% in one of four), the drums' and the bass's, a white floor a
  recording's mix would cover sits bare over a synthesizer's empty treble, and a
  reverb after the clip passes full scale.
- Loops under four seconds give `bench` no rip and stop `tune` (a two-bar loop
  at 176 bpm is 2.7 s): size a test's loops by bars, not loops, and read the
  count `bench` prints; `bench ... verbose` names each loop that gave none.
- An augmented corpus draws its room, mix and voices from a stream seeded apart
  from the loop's patterns and key, so `corpus` with and without `aug` renders
  the same music; a test comparing the two relies on it. Arranged parts register
  under `corpus_*` names replaced in place each loop.
- `corpus ... meters` draws a loop's meter and its start from a stream of its
  own, and a loop it leaves in 4/4 from a bar line is drawn as without the word,
  which a test compares. The rip tells a meter by how it repeats only
  over more than six bars of beats, so
  `bench 24 16 meters`: a rip can find a loop's bar and miss its label (a 6/8
  tracked in quarters reads 3/4, a 3/4 in dotted quarters 6/8), which is why the
  bench counts both.
- `bench` grades the models loaded, so a run's numbers compare only with the
  same models benched beside them.
- `corpus ... glide` draws its bends and scoops from one stream and its
  vibratos from another, each seeded apart from the loop's own, so a loop's
  patterns, key, voices and tuning are those the line draws without the word,
  which a test compares. A label's `cents` is written only on a note that
  moves, so a corpus without the word is byte for byte what it was: a new label
  field stays out of the file where it is unset. A voice with a vibrato of its
  own (the vocal focus's) moves without the word, and its labels gain the list.
- `corpus ... labels` plays nothing, so nothing a label holds may wait on the
  mixer: `DefineVoice` queues a command and fails once 256 wait unplayed. The
  pass checks a voice with `ValidateVoice` and registers none, so the registered
  voices stay as they are and need no restoring. A render registers each redrawn
  voice before it draws the loop's next, so a draw asks of the voices as they were
  read before the first (`voiceKeys`), never of the registry: one that asked it
  gave 1 loop in 120 another tuning and other families in the pass. A label takes
  nothing from the render: its length is counted from the loop's samples
  (`loopFrames`), which a render checks against the frames it heard, and a
  `.bands` header of another width (`bandsLength`) counts as no frames on disk. A
  field a label gains must be drawn before the render, or the pass cannot write it.
- A disk that compresses only what looks worth it writes a `.bands` as it is:
  three of a value's four bytes are noise, and a btrfs mounted `compress=zstd`
  takes the file for that. Made to (`compress-force`, or `btrfs filesystem
  defragment -czstd` over a corpus that stands) it keeps 0.72 of the space, the
  bytes unchanged, most of it the quarter of a frame held twice ([Rip training
  §2](rip-training.md#2-the-frames-loop_nnnbands)). `filefrag -v` shows a
  compressed file's extents as `encoded`.
- A `from` corpus's labels pass knows a recording by its label's `source`, so
  a label that does not read stops it. It reads the list again, its `velocity`
  column with it, so a list changed to `none` is relabeled in seconds; under
  `measured` it opens every recording and hears each note, VocalSet's two
  splits in an hour and a half on half a core but GuitarSet's chords some 220 s
  of a core a recording, their old rings in doubt and walked window by window:
  four at once on one thread held 3.2 GB of rings and, under a memory cap,
  crawled. Read by their strings, GuitarSet's 360 took 2.3 s of a core each and
  446 MB at the most, the set in under half an hour on half a core. Hence it
  takes as many at once as the process runs threads while what they hold, a
  recording's seconds at those rates, fits half of what the system says is free.
  A recording gone from disk, whose sound does not read or with a level not
  finite keeps its label with every note at -1, which the run's last line
  counts by reason: a recording's labels are never lost to its measure.
- **A labels pass over a corpus `mixes.py` drew drops each note's `placed`
  mark and gives a note another player's cents.** `corpus <dir> from <list>
  labels` writes a label from its list's row, where `placed` is the loop's word
  and a note's pitch track is found by its key and start alone (`trackOf`), and
  `mixes.py` lays each note's own after (`marked`): over 50 mixes the pass
  dropped 12,182 marks, and the trainer then places by the loop's word alone
  (`Label.laid`). Run none over such a corpus until they can be laid again
  ([todo](todo.md#keep-a-mixs-marks-through-a-labels-pass)).
- A pitch track at 44.1 kHz and a hop of 256 has two samples a frame, one on
  the frame's own time, so a missing sample lies a whole step from its
  neighbors. A reach of a step read a neighbor's pitch there by a rounding's
  luck; the reach is three quarters of a step (`pitchTrackReach`).
- A tracker's jitter makes every frame unlike its neighbor, which is how the
  trainer knows an engine note's glide, so by that rule a jittered track glides
  throughout. A recorded note glides when its track spans half a cell
  (`GLIDE_SPAN`). A change to how `train.py` reads a label is checked by
  `Label.window` before and after over a `glide` corpus: its targets from engine
  labels must not move. A rewrite of `window` for speed is checked so over every
  target, byte for byte, of fixed windows of generated, `glide` and drum loops
  and of recordings' labels made up with nulls in their cents, a 50-cent tuning
  and notes outside the pitches. NumPy 2 compares a bare float with a float32
  array in float32, where an array of float64 offsets compared in float64: keep
  `np.float64`, which the pinned digest's labels cannot tell apart.
- A `corpus <dir> from` loop is known by its `source`, the CSV's
  `audio_filename`: the set may move, but an entry renamed joins as new. A clap
  in a test file is a hit for a song, not for `truth`.
- NSynth's notes are each normalized: on the test set a pitch's velocity layer
  peaks a median 0.1 to 0.6 dB from its 127's, nine in ten within -1 to +4 dB,
  so a layer is timbre, not loudness. `corpus ... sampled` takes each note's level
  out and plays it at its step's velocity, as the engine's voices do. A release
  (from 3 s) falls 20 dB in a median 108 ms, an organ's 40 and a plucked or
  struck one's 65 to 82, which the cut's crossfade follows.
- NSynth's family is an instrument's name up to its source: `synth_lead` holds an
  underscore, and a name's first word, `synth`, is no family of the set's. A
  container holds no NSynth, but the training split's names stream out of its
  archive in minutes, nothing stored (`curl ... | tar -tvz`): 289,205 notes of
  128,044 bytes, enough to check a folder `nsynth_families.py` makes by name.
- A string's greatest rise near a note's annotated start does not say the note
  starts late: 14% of GuitarSet's notes with a clear rise have it over 100 ms
  after the annotation, and for all but 0.8% the string was already sounding (a
  swell, a second strike). Ask whether the string was silent at the annotated
  start, as `tool/rip-lab/audit/stringrise.py` does.
- A listening page plays in a hidden tab, where `requestAnimationFrame` never
  fires: what must run while a clip plays, such as the check that it moves, is
  on a timer.
- The bench's loops are arranged, the piano among the instruments drawn: a
  piano change can move a bench number, as a bass change does.
- `corpus <dir> from` writes a MIDI file's velocities as labels. GuitarSet's and
  the singing set's are one constant, which the velocity head would learn as a
  fact about recordings: their list's `velocity` cell says `none`, and each note
  and hit is labeled at -1, which the trainer asks nothing of, or `measured`,
  and each note is labeled at the velocity heard in its recording, -1 where the
  measure cannot tell it from the notes with it. A cell is a word, a row of
  `velocityWords` in `tune.go`; another kind of velocity is a row more, and a
  word the table lacks is refused, naming those it has. A `starts` cell is the
  same kind of table, `startsWords`.
- A score aligned to a recording is not a label to the frame: a strike target a
  frame wide on an aligned score teaches its jitter, and a loss there measures
  it.
- A note's level is read from its partials, each at the note's own stiffness:
  a piano's and a plucked string's run sharp of k f0, the more the higher the
  note, and fitted at k f0 they miss its energy by decibels, so `stiffnesses`
  searches each note's in its first window. A note sounds on past its label's
  end, and unfitted its partials pass for the next note's. No one time holds for
  every ring: at a quarter second soft notes after louder ones read over within
  their bound, and at NSynth's second of release a soft note after one held past
  its label read a median 20 dB over, so a ring is read from the sound
  (`heardRing`). Past a label's end a voice's or a string's pitch track is the
  next note's: a ring keeps the pitch it was let go at, or a semitone's sits on
  the next note's partials.
- A ring's partials that the next note's hide are bounded by those told apart
  under them, never over: a piano's high partials die first, and bounded by them
  a unison's low partials passed for gone and the next note read 1.1 dB over. A
  ring as loud as the note it rings into misleads the fit as a note sounding with
  it does, by a dB within tight bounds, so a window where a ring is found and its
  partials told apart could move the level past the bound bounds it from above
  only. Held for its partials in doubt too, every window after a man's tone or
  semitone was, his fundamental under a bin from the note before's, and held for
  a gone ring's background a soft note's were: VocalSet lost a tenth of its
  velocities so, where the fit's own doubt costs the one partial.
- Partials closer than a window's bins are nearly one column to least squares.
  Dropping one leaks its sinusoid into its neighbors' estimates, and several
  can blow the solve up together, through partials beyond a pair's reach: a
  partial is its own by its variance inflation over its whole chain, the
  inverse's diagonal, which caught a lone partial fitted at twenty times a
  mix's whole power that the inflation by its neighbors alone passed. Each
  chain of partials within `measuredNear` bins of the next is factored with
  every pair in its Gram: a partial that stops inside the window is wider
  than three bins, and banded the matrix was no Gram, its factor's pivots
  negative and its levels NaN.
- A level read from a note's partials alone misses what it holds between them,
  which the sampler's level counts: NSynth's high keys and some instruments
  hold most of their sound off their partials and read 3 to 47 dB under within
  a bound under 1.5 dB, so the window's power no fitted partial explains goes
  into the high bound. A dump of one note's windows (`lo`, `hi`, its own
  partials' energies) finds a tail note's cause in minutes.
- A note's truth in a room is the note alone carried through that room: `room`
  returns, beside the mix, what carries one sound through the gains, the clip's
  share, the compressor's turn and the reverb the mix met, the noise left out,
  where its caller asks (`carry`): an 8 s loop's room took 51.9 ms and 5.7 MB
  with it, and takes 45.8 and 2.9 without. Carry a stem cut to its span: one the
  loop's length runs the filters on subnormal numbers after its sound has died,
  many times slower.
- A lone low note is measured up to 0.2 dB from its RMS: the RMS is a plain
  window's, in which a low note's partials, a few bins apart, beat, and the
  fit's Hann does not see that beat. The sampler lays the note at its velocity;
  the gap is the window's.
- `measuredBound` is fitted on recorded notes: after a change to the measure,
  run `TestAMeasuredLevelIsKnownWithinItsFittedBound` with `-v` and `NSYNTH`
  naming the folder of NSynth's `nsynth-train` and `nsynth-test`, set the bound
  it fits and write the documents' figures from its log; on a container, which
  holds no NSynth, it reads the engine's voices alone. A fit that checks only
  the groups knowing twenty notes passes by refusing a hard group below twenty,
  so the four families are a group too, which always knows enough. A bound
  that holds on the fit's instruments can miss on the others: NSynth's notes
  sounding with others read 1.13 dB at nine in ten on the fit, 1.84 left out
  and 1.44 on the test split at a bound of 1.2, and a least bound at the fit's
  edge, 0.7 for notes alone, missed for guitar, so the fit is sure to one in
  twenty and the readbacks gate it. A ring is let go by what the bound leaves,
  so a bound the fit moves is fitted again until the fit gives it back: a ring
  given the whole bound fed it (0.8 fitted 1.1, and 1.1 fitted 1.2), so it gets
  what the note's own bound leaves. With the fit's lines a readback's 150, 0.9
  missed by 0.002 dB and 1.0 fitted 1.5, a group's two or three worst notes of
  some 70 known deciding it: tripled after that near miss, 0.9 fitted 0.8 and 0.8
  gave itself back. A line kept on one instrument piled one instrument's bias into
  a family's tail; the lines draw an instrument a note. The test runs about two
  and a half hours on one core at half a core's quota beside a training. The
  measure's time is its projections, which `project` runs as Goertzel's
  recurrence four partials side by side.
- **A by-string file's channel k is its pitch track's k-th string.** GuitarSet's
  JAMS files name `data_source` 0 to 5 in that order in all 360, and its notes
  alone hold the most on their own string's channel nine in ten times or more a
  string (`TestAByStringChannelIsItsString`). A vote by notes a recording named
  the wrong channel for a string in 41 recordings: in a comp few notes sound
  alone, and another string ringing on holds more at a note's partials than the
  note's own rise. audio's `ReadWAV` mixes channels to one, so `readChannels`
  patches the header's count to one and deals the samples out by the file's.
- **A pickup is not the microphone**, by several dB a note
  ([todo](todo.md#tune-the-rip), item 9): a map from a string's
  level to the microphone's, fitted any way, missed the bound on notes left out.
  Look at the same note played again with every other string silent before
  fitting a finer one.
- **GuitarSet's pickup lines up with its microphone by onsets, not waveforms**: the
  debleeded strings summed and the microphone correlate 0.1 to 0.4 at lags that wander
  with the band; a spectral onset curve each, cross-correlated, puts the microphone a
  median 72 samples after the pickup (tenth 37, ninetieth 89). Each debleeded file is
  normalized to its peak, and six strings summed pass full scale in four takes in five.
- **A label carried through a MIDI file and a JAMS file** (`mixes.py`, `pickup.py`)
  keeps two notes of one key apart by channel and start alone: audio's reader ends the
  oldest note of a channel and key first, and `trackOf` takes the nearest start, the
  first track on a tie. A note that starts under another of its key goes on a spare
  channel, one struck on its frame a tick after it, and a contour is written over its
  note's own frames: the guitar's labels in use hold cents past their notes' ends.
- A JAMS track places a MIDI note by its pitch sounding at the note's onset alone
  (`trackOf`), whatever its channel or program: a piano's note struck while a guitar or
  a singer sounds its key takes that part's cents, and a note's cents a semitone or more
  off its key are dropped. In a mix `marked` lays the note's own over them.
- Every part's cut but a singer's begins on a frame none of its take's notes sounds
  across and no hit of it was struck within `STRUCK` frames before (`Take.starts`): a
  note or a hit rung into a cut's first frame unlabeled teaches a model to hold back
  what it hears. A pedaled piano's note rings for seconds (67.8% of MAESTRO 2004's are
  held past their key's release); a guitar's or a kit's cut begun at any frame began
  so in 1,057 of 2,000 frame mixes. A take's first frame is always such a frame, so
  only a kit laid in time, whose cut lies where both takes overlap, can find none:
  the guitar's next kit that fits is laid, and where none can begin `corpus` draws
  the mix again and `lists`, whose guitar take is fixed, lays another kit free.
  `Take.audio` reads the cut alone: a recording of half an hour read whole
  is over a gigabyte of samples.
- A take's floor, the 5th percentile of its windows, is silence only where the take
  rests: a GuitarSet take plays throughout and its floor, 15 to 20 dB under its
  loudness, is its strings' ring; a made solo's or bass's is its room's noise, about
  27 dB under; a synth pad has none. So `Take.died` asks both, near the floor and
  `BELOW` under the loudness (30 dB would refuse the made takes' own silence), and a
  GuitarSet take mostly begins at its first frame.
- **NumPy pays by the call and by the cache.** A mean over a last axis of two, a
  stereo take's channels, is a call a frame: the channels added up ran a take's
  frames several times as fast. A cut of a million samples run through a pass a tap
  leaves the cache at each: by blocks of 4,096 a kit brought to tempo ran four times
  as fast. `json.dump` to a file runs Python's encoder, `json.dumps` C's, the same
  text. With a kit's places under a guitar asked of all of them at once and its grid
  kept, 50 mixes of a guitar, a piano, a kit and a singer, three such draws side by
  side, took 61 s where they had taken 133, every file the same to the byte.
- `TheMixes`' `TODAYS_MIXES` is the digest of what v0.109.5's `mixes.py` drew over
  its fixture with no piano, a list and a corpus whose guitars' and kits' cuts begin
  where nothing of them still sounds, by their labels and a guitar's own sound; a
  kit chosen for its guitar left it as it was, the fixture's one mix of the guitar
  that has a kit having drawn that kit. A take a corpus test lays sounds from its first
  2.5 s to its last with no rest over 8 s, each player of it, or its draws are drawn
  again and move. To take the digest again from another version, load that file
  under the module name `mixes` before importing `test_train`, and run the test's
  two `run_main` calls and `digest`.
- **How many mixes are laid in time is the lists' to bound.** A kit list holds beats
  in few of its takes (in the lab's band list 90 of the 322 of 20 s or more), and a
  guitar at a tempo none of them is within `BRING` of is laid free: count `fits` over
  the guitar takes before reading a draw's share in time as the tool's. Beats are
  whole frames, so one alignment of two grids is several places a frame apart, and
  the one that lasts most can ride a frame and a half off the beat, a kit brought
  above all, its beats rounded twice: `laid` moves to the nearest. A kit brought
  is `<wav>*<share>@...` in `mixes.tsv` and holds `brought` in the mix's label: a
  reader that takes a take's own file or label by that field reads the label's frames
  times the share and the sound at its place over the share, as `Take.brought` does.
- **Two of a kind share their part's name in a mix's own label** (`--combos gkvv`): its
  `parts` list them in order and the second's notes say `nth` 2, so a check that pools a
  mix's notes by `instr` alone sees one player where two play and misses the one who
  stops. Two takes are told apart by their recording (`Take.wav`), never by their line: a
  list can weigh a take by a line more.
- An end read over exact silence comes late: a window that holds the last few
  samples of a cut note at its edge is found. GuitarSet's channels have a floor
  37 to 59 dB under their loudest windows, and the strings' truth lays one
  (`stringFloor`); a test's fixture with none allows a window.
- A label a tool made carries the tool's offset. VocalSet states no notes:
  its labels are the notes its exercise sheet writes for each take, placed on
  the take by an alignment the lab fitted on sound whose notes are known, so
  its list says `placed` in its `starts` column and its notes ask the onset
  head, and the strike head at their pitch, a rise within the corpus's `reach`. A
  `corpus ... from` run writes `corpus.json` afresh, without it: run
  `placefit.py ... reach` again, as the trainer's refusal says. The engine-shapes
  draws the reach is measured on are rendered at VocalSet's levels
  (`datasets/logs/vocalset-wavscan.tsv`), so a container renders none. Before a corpus trains,
  `tool/rip-train/datacheck.py` with `GROUP=1` reads each source's lag from a
  labeled start to the sound's rise: 0 or 1 frame is a label on its sound.
- A recording's scale says nothing of its labels: `BandFrames` reads it with
  its peak at one, so a float WAV divided by 32,768 gives the frames it gives
  whole (`datacheck.py`'s test pins its report at that scale). What tells a
  label from its sound is the share of its notes and hits in their loop's own
  quiet and the lag at which the sharp plane rises after them, which
  `datacheck.py` prints a source apart with `GROUP=1`.
- `datacheck.py` reads the sharp plane alone: the fine plane hears its low bands
  through windows up to 2.97 s, so a low strike rises there over seconds and
  its rise says nothing of the frame a label puts it on. A frame's loudness, by
  which a note or hit is in its loop's quiet, is its energy over that plane in
  dB: the mean of the plane's 315 values would count each band a sound leaves
  empty, two thirds of them under 1 kHz, and read a note alone as quiet.
- A real set repeated is not more sound: a small set at a large share of a run's
  windows is heard many times over. `--extra`'s shares are drawn in order, each
  of the windows the ones before it left, not of all of them. Before a round,
  count the hours of windows it draws from each corpus against the hours each
  holds.
- `part k/n` counts k from 0: `part 4/4` is refused, and the pass with no part
  then renders that quarter's loops itself, on one core.
- A drum change is benched piece by piece without editing the tree: `stapes
  -config-sounds piece.toml -s bench.slab` overrides one sound of the built-in
  kit. The analysis hears a kick still ringing at 50 to 60 Hz as the bass line,
  and a snare's fixed modes move the melody's key.

- A frame model's heads are read by name wherever its file lays them, as a
  notes model's are, and one no decoder reads is ignored: audio from v0.50.0
  refuses a file without one of `FrameSpec`'s twelve, or with one of another
  size, by the head's name, and a head added since is optional, so weights
  trained before it load. An audio before v0.50.0 wants the twelve first and in
  order, and one before v0.34.0 the heads exactly; `--init` grows a head onto
  the weights from before it.
- **A rendered loop's beats are in its label**, where audio's `BeatStarts`
  puts them under the bars' tempos (`music.label`), and the trainer reads them
  as it reads a recording's, asking every frame of a rendered loop but its last
  two (`train.Label`). A swing, a drift or a pickup moves the label with the
  notes; what the label cannot see is a render that sounds a note off its
  expected event, which audio's `TestALateStepSoundsWhereItsEventSays` holds for
  late steps under drifting tempos and stapes' performance test for the kick
  on every bar line under drums.
- **A softer section's level is read over the parts both sections play**
  (`heardUnder`), never over the whole sound: a part that comes in with the louder
  section is arrangement. A kit entering put one loop's whole sound 16 dB under
  while its shared parts stepped 5 dB, and it was heard as right; another, its band
  playing on, read 4.5 dB under whole and was heard as too low. No measure of the
  whole sound (RMS, a K-weighted loudness, an envelope cut into level stretches)
  told the two apart. One raise falls short where notes sat at `softest` or a
  recorded note changed its layer (over 38 loops, a median 0.1 dB short of its aim
  and up to 2.6), so a raised section is heard again until it holds; and a drum's
  louder layer steps its sound past its factor, so a raise can land past level (by
  6.4 dB in one loop of 8,000), taken back by the next hearing.
- **A labels pass renders the loops of two sections' shared parts**, two or three
  hearings each: `theLabels` would take some five minutes on a core and pass a race
  job's twenty, so it keeps its sections as drawn (`unheard`), and the section tests
  hear a dozen loops of their own (`theSections`).
- **The arrangement's tests share one label corpus** (`theLabels`, 2,000 loops
  drawn once): drawing it closes a session of its own and resets audio's
  registries, so a test calls `labelCorpus` before it opens its own session. The
  figures [Rip training §3](rip-training.md#arranged-loops) quotes are those
  tests' logs: after a change to the arranger, run them with `-v` and write the
  figures again from what they print.
- A part on a recorded instrument keeps to that instrument's pitches, so a
  sampled guitar's chords can sit over a left hand drawn from a keyboard's
  floor: the left hand folds under the chords' lowest, and chords with a left
  hand keep two octaves over their instrument's lowest key. A note is cut to the
  loop's span before the performance moves it, and one played early then starts
  the loop, or a pickup's first note vanishes at frame 0.
- The sampler judges each part apart (`fits`): a recording too slow to speak in
  one part's shortest notes leaves that part to the engine's voice and still
  plays the next part, so a left hand can sound on another instrument than its
  chords. A singer's held tones are such a recording: put into `theLabels`' set,
  they failed `TestChordsSoundAsHandsAndStringsPlayThem` and
  `TestOverlapsStrikeSingleNotesInNoMeter`, so a band's sung line is
  tested on a corpus of its own (`TestASungLineIsHeldUntilItsSingerSpeaks`). A
  band's parts play their family alone, so a set a test gives them holds a
  guitar, keys and a singer, or its lines fall to the engine's voices.
- A corpus's loop draws its band where it is arranged (`arrange`), and a loop
  composed alone draws a texture: `lineTop`, the measured velocity's unit,
  composes 64 loops so, and an extra draw from the arranger's stream there moves
  it and with it every recorded set's measured velocities at their next labels.
- A test that takes the first drawn loop of a kind (a voice alone gliding, in
  `TestAPitchTrackPlacesARecordingsNotes`) draws enough for any draw: one more
  value from the arranger's stream redraws every loop, and the bands' put the
  first such loop of the 200 it once drew at 1,200.
- **A guitar's range is one number in three places**: `familyRanges`' guitar row
  (C♯1 to A6), read by the generator for a recorded guitar and the engine's; the
  guitar's set's `highest_key` in a root (A6), which takes out what a guitar
  cannot play; and `tool/rip-lab/audit/corpuscount.py`'s, which refuses a
  labeled note of the family outside it. Move one and the others go with it, or
  a loop read as a guitar loses real notes between them. A guitar's voice stands
  in for a recording only where its keys hold the part's notes, the piano
  elsewhere (`guitarsInRange`): the recording's keys are the part's, not its.
- An overlap's notes last whole steps of its 120 bpm: a label's `end` is the
  step's, so a ring of notes the generator counts must use the step's length, or
  the label shows more sounding at once than the generator allowed.
- A corpus cycles twelve tempos from 60 to 200 (`corpusTempos`), a bench six
  (`tuneTempos`), and a corpus's last loops are the ones held out, so a held-out
  loop's tempo was always trained on: a beat head's held-out F1 says nothing of
  a tempo it never met. `tempos a,b,c` takes a list of any length.
- `corpusMeters`' shares reach past the corpus: the bench's `meters` draws, a
  test naming a seed's loop by its meter, and the lag tests' takes
  (`drawDrums`), which keep the shares lag.go's constants were fitted on
  (`lagShares`): on the new ones a 2/4 take of eight beats reads its halves
  9 ms apart and the fit holds at no share. Move the shares, run all three.
- A ring's gate in whole steps rounds down: rounded up, a note cut by its key
  struck again sounds up to a step past the strike, and 3,848 of 6,184 ringing
  notes in 400 loops did. A voice's ring is read by its RMS over 50 ms: at its
  fundamental through 0.2 s, a modal voice's string pair beats to a null 100 dB
  down.
- A change that must not move the corpus or the bench is read before and after
  with an empty `XDG_CONFIG_HOME` and one root holding the models: the hash of
  `corpus <dir> 24 4 aug meters overlaps nowav`'s files, `bench 12 4` and
  `bench 24 16 meters`.
- A corpus is its architecture's as well as its commit's: rendered on arm64
  (`qemu-aarch64-static` runs one in a container, 15 s a loop) its bands and the
  last digits of its labels' floats differ from amd64's, as Go fuses a multiply
  and an add there. Compare a corpus before and after on one architecture.
- A gene at its range's floor is not near the voice: an unset parameter reads
  as gene 0, so a draw about it held to 0..1 can only raise it, and turned a
  sub, a filter or FM on in half the redraws. `VoiceFromGenes(w, v.Genes())`
  builds an unset field back at its range's floor (`cutoff` 50 Hz, `ring` 0.05 s,
  a bank of a few partials), so a voice moved to another wave by its genes is a
  click. `redraw` moves a set field by its row of `redraws` and takes back from
  the round trip only the fields it moved; a new wave's fields are a registered
  voice's of it.
- A redraw sets its level by two notes of 0.06 s it renders (`loudness`), and a
  labels pass draws every loop's voices: the 2,000 loops of `corpus <dir> 2000 4
  meters overlaps aug glide labels` take 3.6 s, half of it those notes.
- `onPitch` reads A0 played 70 ms as two periods through the damper, its share
  moving from 0.88 to 0.98 as its window's start moves 20 ms. The lowest of
  thousands of redraws scattered around five voices falls under the lowest of
  the five (33 of 36,400 did, all A0 at 70 ms, down to 0.940), so the rule's
  bound sits halfway in dB between their lowest and an even split.
- A recorded kit's hits are put on its sound by the frames' own rise
  (`placeHits`, [Rip training §3](rip-training.md#a-recordings-lag)). A hit
  train laid against a steady pattern meets nearly as much rise a pulse off as
  on it: over every lag of a four-bar loop a bar's shift scored within 1% of
  the truth and beat it where the lag laid dropped hits off the start, so a
  lag is looked for within half the usual gap between strikes, and a rise at
  the reach's edge is no peak. A kit's own rise sits up to a frame from its
  hit by its length and its tone, which is most of `lagBound`. After a change
  to the measure or the engine's drums run
  `TestARecordedKitsHitsAreMovedOntoTheirSound` with `-v` and write the documents'
  figures from its log; set the constants it fits only where it fails, a step or
  more off, since every recorded kit's labels move with them;
  two thirds of its seconds are the kits' renders, three a kit. Its takes are
  laid at a drawn level before their room: the frames read a take's peak at
  one, but `degrade`'s soft clip is driven by the level it comes at, and at the
  bank's own level a cut of every drum's norm to 0.62 moved the rise a step.
- **No offline render passes the limiter**: `RenderBars` and `RenderMusic`, and
  so every corpus, bench and test loop, sum the sequencer's slots alone; the
  mixer's limiter is the live stream's. On the parent bank's levels 85 of 500
  generated loops of four bars peaked at its 0.9 or over, 34 at full scale; on
  audio v0.35's none, the loudest at -1.07 dBFS.
- **The analysis hears a recording's scale.** Its percussive flux is
  `log1p(100·magnitude)` of the samples as they come, so a gain moves its
  marginal hits (a steady beat's 60 read 58 at half its level), and so does the
  16-bit truncation of a WAV written from a float render: a test whose truth is
  a rip rips the file the count reads, its bytes read back.
- A hit that draws no sound is told by the rise its own onset reads
  (`onsetRise`, [Rip training §3](rip-training.md#a-hit-that-draws-no-sound)).
  The sharp plane's window is 93 ms, so a hit's rise spreads over about two
  frames either way: a silent hit nearer a sounding one reads that one's, and
  a loud snare's tail reads up to 6e-4 seven frames on. A measure over the
  recording (its median strike, its loudest) parted silence from soft hits no
  better than the rise in the frames' own units. The fit's silent side has a
  long tail: 12 recordings read 2.5e-3, 16 and 24 read 1e-3. After a change to
  the rise or the lag run `TestAHitThatDrawsNoSoundIsToldByItsRise` with `-v`.
- **A kit's pieces register under `corpus_piece_<n>`**, each loop's piece n
  over the last's: a name new to the process through `DefineSound`, which
  renders it and sends it to the mixer, a known one through
  `audio.RegisterSound`, which puts the new definition's pointer in the
  registry. The engine keeps a drum's offline takes by that pointer
  (`offlineTakes`), so a piece never plays on the last one's takes. Binding a
  piece (`SetKit`) renders its 18 takes, 0.3 s, most of a kit loop's render;
  its band renders one hit more, 20 ms, which a labels pass pays too.
- Passes of a kit sum to the loop whole because no arranged step draws: the
  engine's `Prob` and `Humanize` draw from one stream for every track, so a
  pass that empties a track would move the others'. The arranger sets neither.
- A set's labels and list are made and checked by `tool/rip-lab`
  ([its README](../tool/rip-lab/README.md)); what its tools found wrong in the
  sets' own files is in [set-issues.md](set-issues.md).
- A voice's notes cut from its pitch alone are no labels: a slide and a
  vibrato's swing come out as notes. Where a set's sheet says what is sung,
  the sheet's notes are placed on the take's sound, and a take that does not
  fit is left out and counted.
- A period's measure reads a loud low sung note the octave over, a whole note
  long, where its second harmonic stands 11 dB or more over its first: the
  sheet says which octave is sung.

## Training rounds

- The bench draws its loops from the tree's code, so rounds whose trees generate
  or augment otherwise bench on different loops: bench one round's weights
  through the other's stapes (`STAPES`).
- A model's decoder thresholds belong to its weights: a new head's scale moves
  them, so tune them (`tune ... truth <list>`) before judging a round, and pin
  them in the root's `rip.toml` beside the weights. Compare rounds on one tree's
  bench loops. The drums' `onset_min` is one: a level the drums head itself must
  pass, so a surer drums head wants a higher bar. The search sets it, and the
  bars' weights, only where its list's truths give hits and bars: give it
  rendered loops' labels beside the recordings, at a seed no training corpus or
  evaluation set uses. Never read a new model through the old one's `rip.toml`.
- With strikes the melody register never reaches the pair decoder, so
  `second_voice` and `cross` move no note on the models' path, while the bass
  line's own path reads `jump`, `switch` and `retrigger`: `modelGenes` is what
  audio's strike decoder reads; check it against a new decoder. A candidate of
  `tune ... truth` pays the decoders alone.
- A round that gains on the bench may still lose on the recordings: the bench's
  loops are the corpus's own kind. Judge by the recordings.
- Towers (`transformer.Tower`, `TOWERS=` in `tool/rip-train`) are not dead code:
  they are to be tried once new heads (offset, velocity, pedal) compete with the
  strike head for the shared layers. Keep them, their loader and their
  round-trip test.
- A notes model's per-pitch heads are rows of two tables, `CELL_HEADS` in
  `ripmodels.py` and audio's `heads`: a new head adds a row to each, with
  the values it reads at a pitch, and goes after the others in
  `PITCHNET_HEADS`. `--init` carries each head's rows by its name
  (`ripmodels.carried`), so a start one head short or with one this code has
  no more opens; a head the code has no row for is taken to lie after its
  layer's others, as each new head was laid. The file's version holds while its
  header does; an older audio reads the heads it knows by name.
- What plays each pitch is three more of those rows, and the trainer reads a
  note from them as audio does (`said`, `noted` against `RipFrames.tell`):
  the cells' say weighed by salience, over the cells among a frame's twelve
  most salient (`VOICE_CELLS`, audio's `RipVoiceCells`). Change one side and
  the held-out line no longer says what a rip will. The rules are tests with
  no corpus: `python3 -m unittest discover tool/rip-train`.
- Two runs of `train.main()` in one process number their voices' genes on
  from each other, as `GENES` grows with every `Label`, so a cell's
  `pitchvoice`, a row of it, differs between them though the genes are the
  same: a test that compares two runs' batches gives each a fresh `GENES`
  (`handed`), as a process of its own starts.
- A head no window asks still moves, as the shared layers under it move: a term
  that takes a head's output through an exponent takes it only where the head is
  asked (the cents head's stated error, `torch.where(asked > 0, spread, 0.0)`),
  or a head drifting where nothing asks it overflows, and inf times a zero mask
  is NaN in the whole loss. A head that moves the shared layers' path shows it
  first in the test that teaches a note at either end of the keys.
- `evaluate`'s keys are printed as the line's parts unless `scored` leaves them
  out by name: a reading that is no head's loss takes a key no head has
  (`strikes`, `hits`, `beats`) and joins that list, as a head named alike would
  overwrite it.
- **A line's `strike` and `decoders` are read under the run's own weights**
  (`--strike-weight`, `--again-weight`, `--sung-weight`): of two passes under other
  weights set the strikes' F1 side by side, never those losses.
- A family's name is learned long after its sound, the wave and the genes moving
  from the start. Read a family's own share, never the total.
- The heads of what plays a pitch teach the cells the decoders read. With the
  gradient stopped at the cells they learn only the commonest name, and at the
  whole weight of the frame's like heads they cost the strikes, so they weigh a
  quarter (`PLAYS`). Before changing that weight or those heads, run the same
  steps without them and read the strikes, beside a second run taught alike: the
  starting draw alone parts two runs.
- Loops of the engine's voices cannot judge a family's name: a note the engine
  rendered is asked none. Read names on recorded families; a container run shows
  that the heads, the measure and the file work, not how well they hear.
- A notes model of a few thousand steps rips few notes at the shipped strike
  thresholds. To see what a rip says of such a model's notes, set `strike`,
  `strike_low` and `strike_again` in the root's `rip.toml` and say so beside the
  numbers.
- A weight file's constant can ride as a frame head of no weights (`sure`:
  `export` appends a zero row to `frameout.weight` and the constant to its
  bias), which no version of the file needs to know; `--init` and `average.py`
  carry the notes model's buffer, and a run again on a finished checkpoint exports
  its pick with a new `--sure`.
- The cents head states its own error, and audio joins two cells where their
  readings agree within the errors stated (`oneFrequency`), with no factor on
  them: a head too sure of itself merges steps, and nothing downstream corrects
  it. The stated error is fitted to the offset's miss with the miss held fixed
  (`losses`), so read the held-out line's `within` before a round's notes: near
  63% is a head that states its mean miss, and the gliding readings are the
  ones the decoder leans on. Weighting the miss by the stated error, or a
  margin in the decoder, would put a number set by hand back in the rule.
- A fine-tune reads as a loss under the installed scores, which were set with
  the start's heads in hand: read each model under a judge fitted on its own
  rows.
- A probe of a model's heads reads what its frozen cells already hold, and what
  the heads are asked bounds it as it bounds a free run.
- A name the corpus gives by a voice's genes is not one its sound says: named by
  the voice they were drawn under, or `synth` far from the bank, modal and
  string sounds were asked two names, so a note the engine rendered asks no
  family. Count a name's cells by family and source before training for it.
- A training loss that keeps falling says nothing about fresh loops. `train.py`
  holds a tenth of the loops out, scores them every `--every` steps and exports
  the best step; judge a run by its held-out line and by `bench` on the file,
  never by the last training loss, and prefer more loops to more steps.
- A `.pt`'s held-out loss, a merge's or any checkpoint's, is read without
  training: `train.load_corpus`, `train.validation` over the last `--holdout`
  loops and `train.evaluate` in a scratch script, the network built from the
  file's `cfg`. `--steps 0` scores nothing, since the score runs in the loop. A
  `pip install --user` torch is not seen under `python3 -I`, which drops the
  user's site directory.
- `train.py` reads each window's frames from its `.bands` as it draws it
  (`FrameFile`) and builds the window's targets from the loop's events then
  (`Label.window`): rows per frame held up front came to 207 bytes a frame, 5.2
  GB for 40000 loops. A `np.memmap` a loop would keep a file descriptor open
  each, 40000 of them, past a 1024 limit or macOS's 256.
- **A label's ends are not all releases**: count them by `Label.window`, not by the
  events' `end`. An end is none where another note sounds in its cell at that frame,
  the one after the note's last, unless a strike of the cell, the note's own among
  them, lies within three frames of it (`RESTRUCK`): under a held note, a note three
  frames long is let go and one four long is not. `Label.let_go` settles it as a label
  loads, off the loop whole: the frame an end is judged at and the strikes about it can
  lie past a window's cut, where the window's own planes say nothing. A shuffled
  window's two clips are each let go by their own loop, so one's release stands though
  the other holds the key.
- A training run shares the cores with everything else the session does, and its
  steps a second follow what its builders get. A batch is Python holding the
  interpreter's lock, so two threads build less than one, and `--builders` forks
  processes, a core each, each paying to hand its batch over. Size a waiter by
  the run alone and expect to re-arm it, or follow the run by a reminder
  instead.
- **A builder shares the run's pages until a write copies one, and a read writes
  an object's reference count.** Once it has drawn from every loop a builder
  holds its own copy of each loop's `Label`, arrays' and `FrameFile`'s headers,
  the arrays' data still shared. A full collection would copy every object's
  page, so the run freezes the collector while they fork. Read a builder by
  `Private_Clean` and `Private_Dirty` in `/proc/<pid>/smaps_rollup`, its worst
  case by touching every loop in it and collecting. Where memory is short the two
  part without a write: a page swapped out while both held it comes back for the
  one that reads it and stays in swap for the other, so whatever the run alone
  reads is made after the fork, and `SwapPss` beside `Swap` says how much the two
  still share.
- A run's noise differs by set, so a difference on one set is read against that
  set's own spread. Two runs that differ in anything else are not a repeat.
- `--validate` picks a notes model by its strike head's peaks at the decoder's
  bars, not by its loss on recordings, which holds its onset head's, a head no
  decoder reads from it. One instrument's score can trade against another's, so
  validate on every kind of recording at once. A frame model is still picked by
  the decoders' loss there, in a pass that carries on the sum of the heads audio
  reads from it, which can rise as its onset head grows surer while
  its beats' F1 rises. Read a line at its last step, each head by its own score
  on the recordings, not by one sum. A round's `.bin` is its pick's export: a
  line's file is its checkpoint's `.pt` through `average.py --out`.
- `ripmodels.features` over a whole long recording overflows: its PCEN average
  is one running sum over growing weights, past float64 near 24,000 frames
  (284 s), and every frame after is NaN under a RuntimeWarning alone. Hear a
  long recording in chunks with the trainer's 128 frames before each; a
  training window never reaches it.
- A model run over a whole recording in Python takes memory to match. Chunk it
  (3,584 frames with 284 of context, a frame model's reach) and run any long job
  as a capped unit (`systemd-run --user -p MemoryMax=...`), where running out
  stops the unit and not the session.
- `tune ... truth` hears every recording of its list before it weighs a
  candidate: give it `frames <dir>`, and a later run reads them back, as each
  rip of a take past `hold` does, where without it a model hears the take
  again. A file's name holds the recording's and the weight files' checksums,
  not the models' code: clear the folder after a change to `ripmodels` or the
  transformer.
- **A run's memory is its peak resident set beside its live heap.** A
  container has no `/usr/bin/time`: poll `VmHWM` in `/proc/<pid>/status` while
  the run lives, and read the heap live after each collection off
  `GODEBUG=gctrace=1`, the third of its `a->b->c MB`. Holding its whole list,
  `tune 2 1 truth <list>` over 419, 1,667 and 4,994 s of loops
  peaked at 1.15, 1.02 and 1.02 MB a second resident and 0.49, 0.46 and 0.45
  MB live: the collector lets the heap reach twice what is live, and a
  recording read at 44.1 kHz is garbage beside it. At `hold 2` the 4,994 s
  reading peaked at 4.92 GB resident, under `GOMEMLIMIT=3GiB` at 3.14 in as
  many seconds; at `hold 0` it held 0.17 GB live and 0.32 resident.
- **A take read again costs little beside its rip.** A second of sound read again
  takes 0.5 ms of a core (0.2 `ReadWAV`, 0.2 the resample from 44.1 kHz to the
  rip's rate, which sums only the samples it keeps) and 0.7 for a full-size pair's
  frames read back from their gob, where its rip takes some 20.
  A pair hears it again in 58 ms on four cores, the analysis in 35 on one.
- A fit over a list of one kind can gain on it at every other's cost: scored
  within lines over a list of guitar alone, a search can silence the bass line
  (`strike_low` near 1). The guard refuses that only for conditions its list
  names: list every kind a fit may hold, and decode a tuned `rip.toml` over
  every condition before it ships.
- `tune ... truth` weighs a condition, not a recording: a set scores the plain
  mean of every score its conditions carry (`scores`, `guarded`), a condition's
  notes pooled over its recordings. Give a condition recordings enough to stand
  for its kind, and read a searched file on recordings its list left out.
- **A search writes back what it moved by chance unless each gene is put back.**
  A near pool moves one gene in four, and a score sees only some of the genes it
  is given: a model without the two heads reads no `beat_comb_2`, heard beats no
  `bar_beat` or `bar_move`, a loop under six bars no margin of how a reading
  repeats. `search` puts each moved gene of its best back alone and keeps it
  back unless the score falls (`settled`); a new gene needs no rule of its own.
- A MIDI truth gives the search notes and drum hits, never bars: a
  transcription's file holds its writer's default signature and tempo
  (GuitarSet's, MusicNet's), and the search would fit the bars to it. Bars
  come from a corpus label: a rendered loop's listed beats, or a recording's from
  its list's `beats` column (`corpus <dir> from`).
- A test's small random model hears no drum hit and a bar at most of a
  two-bar loop: a test of the drums' or the bars' score hears through the
  analysis (`analysisEar`), which reads a rendered loop's.
- The analysis hears drums where none play and drops played ones as fast: a bank
  loop without its rhythm slot reads its bass as kicks, so a search rightly
  holds the bar there: a hit heard where none plays weighs what a false hit does
  in as long a recording with drums. A test that wants the bar to rise takes a
  beat of one velocity alone as its recording with drums.
- A pool drawn near its start suits `tune ... truth`, `search`'s one caller, so
  it always sets `near`: no search draws across the ranges.
- A test of `tune ... truth` cannot count on the pool: a near draw moves a
  gene one time in four, a rip of the tiny model's 4.3 s loop costs 0.1 s, and
  a recording under four seconds is refused. Force the outcome in the fixture
  and read it over seeds: a truth the start hears exactly leaves nothing to
  beat; from `strike_hold` 0.3 the tiny model's loop is bettered by `strike`,
  `strike_low`, `strike_again` or `voicing` lowered, its `strike_hold` moving
  nothing, and a pool of four wrote nothing for four seeds of sixteen, one of
  eight for none. A gene added to the list, however idle, moves every draw.
  Fewer genes free make a gain surer: from `onset_min` 0.9 on the crescendo
  (`crescendoTruth`) a pool of four over one generation at guard 0 moved it
  for sixteen seeds of sixteen told `genes strike,onset_min` and for eight
  untold, a draw moving each free gene one time in four and the guard refusing
  one whose other moves cost a score.
- A drum's loudest onset is often its first stroke, rising from the render's
  silence: in a bank loop each drum's first alone stood over 0.75 of its
  loudest, so from `onset_min` at its range's top no near step heard another.
  A beat whose strokes grow evenly louder holds hits under every step from it.
- The live rip's notes are the offline rip's and its bars are not: tempo, meter
  and phase hold from the first six bars, whatever the ear waits, and each frame
  runs through each model once, however the ear's half-second steps overlap.
- A tool that names its corpus in its source dies with the corpus: take the
  corpus, the checkpoint and the first loop as arguments.
- **A judge's whole path runs in ninety minutes on four cores**, nearly all of
  it the notes model: `corpus fit 360 4 aug` and `corpus held 40 4 aug
  seed 2`, both with their audio; a frame model of width 64, two layers, 2000
  steps; a notes model (`--pitchnet`), 2500 steps; `rows` of the 400 loops; the
  fit; `rip` and `truth ... timed` over the 40 left out, against their labels
  written as transcripts. It shows that the path holds and nothing of a judge's
  worth: the loops left out are the fit's own kind under another seed, and so
  short a notes model reports few of the truth's notes.
- **A weak beat or downbeat head costs the bars where audio takes its word.**
  Since v0.25.2 audio reads the heads by level as a plain tracker does, the
  downbeat head beside the cues. Read a round's bars with its heads and without
  them before its file is installed.
- The lines' F1 does not say which beats a head misses. Print what each head
  says within a frame of the loops' own beats by their place in the bar
  (`train.Label.beats`, the frame model over a whole loop).
- A model's heads are left out of a rip through the same weights by a
  `RipFrontEnd` that wraps `ripmodels`' and sets the frames' `Beat` and
  `Downbeat` nil, in a scratch module on audio's tag over `Ripper` and
  `MatchBars`, the truth the bar lines the loop's label lists; the same step
  exported with those heads' rows cut is refused, as is any frame model
  without one of `FrameSpec`'s heads. `BarScore.Phase` is a median folded
  into a bar, so half a bar off reads as anything between: count `Downbeats`.
- **A checkpoint states its layout, and one of another or of none is no
  start.** `train.py` and `average.py` refuse it before reading its shape,
  naming the band frames' layout (`ripmodels.refused`), so no run grows or
  resumes a model that heard other frames.
- A notes model of width 8 taught one loop, an A0 and a C8 twice each, for 150
  steps of one 64-frame window: at a rate of 0.01 both keys read 1.00 over
  their notes, struck at 0.97, and no other pitch over 0.001; at 0.03 the A0
  read 0.43. By another build of PyTorch and two threads the A0 read 0.81 so, and
  0.98 or over at 200 steps from three seeds: the trainer's test of the piano's two
  ends runs 200 at 0.01.
- A frame model's probe (`--probe` from a model without the beat and downbeat
  heads, or without those it names) is checked on real weights by its file, its
  held-out line and a rip: the file holds the start's every tensor to the bit, its
  output layer's rows but the new ones too, the other heads' losses print to the
  digit as the start's, and its file ripped with the new heads left out is the
  start's row for row.
- **A level set against the sharp plane's summed energy is set against a low
  note many times over**: its bands share bins under about 270 Hz and count a
  tone about twenty times at A0 ([audio notes](https://github.com/lixenwraith/audio/blob/main/doc/agent-notes.md#front-ends-and-fidelity)).
  Against the plain sum a ring stood 13.6 dB over its stated level under a low
  attack and on it under a treble one; each band over `ripmodels.sharp_counts()`
  reads a steady tone from A0 to C8 within 0.6 dB of its energy, noise within 3.
  Energy read back from stored frames (`np.expm1`) is already a hundred times
  the energy, so what is laid from it takes no other hundred.
- **A pass that carries on is judged by readings of a few loops, which a toy
  corpus starves.** `TheRate` renders 40 loops of notes over a kick and a hat, 8
  held out, at batch 8: with 12 loops or batch 2 the readings' own noise hid
  carrying on from a restart, and over loops without drums the drums head sits at
  its floor, where a loss near zero drifts past a noise near zero, which is why a
  gain at the fine rate is the decoders' sum alone.
- Two runs alike up to a step read alike there, so their paired noise is near
  zero: a test that a head moved alone leaves the others where they were reads
  each head's difference between the runs against that head's own noise since the
  raise began.
- A reading line's parts end it, `(onset ...)` and then `(best)`, and the lab's
  readers anchor on that: what a line adds goes before its parts, as the rate's
  say does.
- `torch.load` reads with `weights_only`, which refuses a NumPy array: the rate's
  readings ride in the checkpoint as tensors. `Optimizer.load_state_dict` keeps the
  tensors it is handed and AdamW steps them in place, so a state kept to go back to
  is a deep copy, and so is the one loaded from it.
- A pass that carries on, resumed, reads its rate back whole, and its weights and
  lines match the unbroken run's: checked by raising `KeyboardInterrupt` from a
  patched `train.losses` between readings and running the same words again. No
  test holds it.
- Two trainers' batches are set beside each other without training: each one's
  `main()` with the run's words and `torch.utils.data.DataLoader` stood in for by
  one that builds `dataset[k]` over the sampler's first indices, as a builder does,
  `validation` handed no loops so no held-out window is built, and a digest of
  each window's tensors. The corpora still load in the run's order, which numbers
  a voice's row of `GENES`; over thirty thousand loops a trainer's first 200
  batches took about a minute and 2 GB.
- From a checkpoint of today's schedule, its rate near zero at the end, a pass that
  carries on at half `--lr` can read worse at its first reading on a toy corpus:
  the fall back halves the fine rate until readings hold, and the next pass carries
  the rate found.
- **A reading's paired noise is how far the weights moved.** Two readings a raise
  apart differ by the raise's whole way, so a reading kept left behind a kept
  raise registers no later gain: the reading kept moves with the weights.
- **The rate's rule is read with no model first** (`test_train.Replay`): each
  loop's loss a head, moved by the rate, down by a gain and about by a jitter,
  or laid by a test to a level and a noise. Chains of passes on it say what the
  rule does with such readings in a second, and nothing of what a chain's
  readings are: replay the lab's checkpoints before trusting a change.
- **A line's masked losses are means over windows, an empty window a zero.**
  `pitchfamily`, `pitchwave`, `wave`, `velocity`, `family`, `cents`, `beat`: a
  window that asks nothing of a head reads 0 and counts, so the line's figure
  sits under the loss a cell by the share of such windows. The names' is printed
  a cell apart (`names`); pool any other the same way before holding it to a
  bound.
- **A ringing note written again is not mended after the notes model.** A weight
  on the strike loss's cells where a pitch rings beside another start or a hit
  cut the false strikes proposed under a kit by a quarter, and the judge fitted
  to that pass brought as many back. No value added to the judge's row parts ring
  from strike: the pitch's level further back, the frame model's hits, strikes on
  other pitches, the cents plane, the recording's own harmonics. Most such
  strikes are proposed only under the kit. The class's count lay 224 and 158 on
  two seeds of one recipe: read it on one notes model, never across seeds.
- **No decoder reads the voicing head**, from either model: audio's `readInto`
  fills no plane from it, and `RipParams.Voicing` is a bar on the salience. It
  weighs a half in `DECODERS` all the same, and is in no pass's sum that
  carries on.
- **A grown long convolution is read by how far each head moves before a step**,
  through the start and the grown model over a batch of engine windows, each head
  as audio reads it; the frame's heads stay to the bit, hearing the wide layer
  and never the cells. On a checkpoint of 2,000 steps zero weights moved the
  cells 0.198 in the mean square and the strike head 0.169 at the most, the fit
  0.031 and 0.054; every weight of the three fitted to the same cells by LBFGS
  reached 0.029 in 150 evaluations, so the taps across channels and frames buy
  little. The held-out reading before a step barely parts them: decoders 0.661
  the checkpoint's, 0.662 fitted, 0.666 at zero.
- **`start_long` fits a channel at a time.** One LBFGS over every channel's
  scales and shifts stalled at 0.039 after 200 iterations, one line search for
  curvatures that differ by channel; each channel's own reached 0.032 within 50
  and 0.031 within 200, 13 s for 65,536 cells a channel on four CPU cores.
- **A copied channel read as its twin is read is no new channel**: the two take the
  same gradient to the bit, so a model widened by copies at even shares trains as
  the narrower one. Copies moved apart by a hundredth trained so too, and no longer
  said what the start said. `ripmodels.widened` draws new channels fresh, read at
  zero, and copies only under a layer norm, laying each weight that reads a copied
  channel whole on one of its copies: of the ways tried on small models, none
  learned more past its noise.
- **On a card a convolution rounds to 0.001**: cuDNN's run in TF32 unless told not
  to, so one notes model at two widths read 0.002 apart there, 0.0000006 on one
  processor and 0 on GitHub's. A grown start is read beside its own on the
  processor, as audio reads it (`moved`), and so is any difference that small; no
  test takes it to be over zero.
- **`--steps 0` writes no checkpoint**: a pass that trains a start made wider makes
  it wider again itself, from the narrower `.pt`, its new channels drawn from
  `--seed`: it steps from the file `--steps 0` wrote only under the same seed.
- **What a judge's row reads is named in three places**: audio's `rowHeads`,
  transformer's `Digest` and the trainer's `ROW_HEADS` and `digest`, which writes a
  judge for a model made wider. A head added to the row, or a size to a digest,
  is added to each: until then audio refuses the judge the trainer carried, which
  a test asks of it.
- A full-shape notes model trains on four CPU cores at 3.5 s a step of 8 windows
  of 512 frames, 4.2 s with `--dilations 3,9,27`, and at 0.75 s on windows of
  128: a container's checkpoint to measure against trains on the short windows,
  2,000 steps in 25 minutes. A run beside it on the same cores slows both many
  times over: the trainer's tests took 646 s so where they take 80 alone.
- **A count with the labels as the heads does not carry to trained heads.**
  The joint path read every bar of 574 generated loops so; with trained heads
  on 737 recordings it read every line and beat right on 132 of 264 generated
  loops where the present path reads 94, and on 29 of 298 GuitarSet
  recordings where 118. Of the changes of v0.57.0 to v0.66.0, none counted
  with a trained model before it merged, three moved a rip under one: the
  grid's two ends (383 of the 737 right where 266, no group falling; E-GMD's
  hits 0.51 to 0.53), the key over the bars (233 of 399 generated loops where
  186) and the notes begun at a heard start, gone since audio v0.47.0, which took unheard singers from
  0.457 to 0.424 under a judge fitted before them. Read a change to the
  decoders with trained models, by kind of sound, before building on its count.
- **A search that scores pitch and start moves a note's end blind.** Under the
  thresholds such a search found (`release` 0.38) and its judge, a matched
  note's end read right for 0.26 of an unheard guitarist's notes, 0.22 of
  unheard singers' and 0.39 of held-out loops'; under the built-in thresholds
  with no judge 0.40, 0.47 and 0.53. `tune 2 0 truth` over kept frames prints
  the ends beside the notes: `weigh ends` in any search that may move
  `release`.
- **A list that names each recording gives the choice a pooled score hides.**
  Where a truth list's condition is the recording (`set|group|name`),
  `tune 2 0 truth` scores every recording apart, and two such logs give the
  better of two decoders a recording and a count by kind in minutes. For the
  two tempo paths: 357 of 737 by recording and 323 by kind alone (a lone
  guitar the present path, all else the joint), where either alone reads 266
  and 234.
- **The notes model's family names tell a recording of one kind, not a line in
  a mix.** On singers and a guitarist it never trained on it names `voice` for
  0.99 of the notes and `guitar` for 0.98; on held-out generated mixes 0.55 of
  the notes, a sung one 0.08. The lines are dealt by it all the same: a note's
  player is the family it names highest, but where that one holds few of the
  notes about it and is named unsurely (audio's `players`, `foldThin`).
- **A root that holds a bundle is loaded by it alone**: `tune` writes the root's
  `rip.toml`, and at the next start the bundle refuses the root by that file's
  name and a rip refuses. A reading or a search runs in a copy of the
  fit's root, which holds none (`pipeline.sh`'s `reading`, `fit`), and
  `install` writes the bundle again over what it put there.
- **A mix trains through `corpus <dir> from` as one recording.** A list's
  columns state one thing a recording (`family`, `velocity`, `starts`,
  `pitch`), so `mixes.py corpus` carries a mix's parts in its files: each part's
  family as its MIDI program, its cents as a JAMS of tracks that hold one note at
  a time, `velocity` none and `starts` placed where a sung take is in it, its
  corpus's `reach` copied; `placeHits` moves only a take of hits alone, so the
  kit's hits go in at its label's frames, already on their sound.
- **A mix's takes are its parts.** Its label names each note's take by `instr`
  and no `part`, so `parts` reads a mix by instrument: beside BCubed's F1, each
  part's notes on a line of its own, the parts dealt a line each (audio's
  `PartReading.Parts`), which the mixes table reads for a guitar and a singer apart.
- **A truth list refuses a loop under four seconds**, as `rip` does
  (`audio`'s `Samples`); `rows ... from <corpus dir>` passes such loops by
  itself. `pipeline.sh` leaves them out where it lists a corpus directory
  (`listed`), by the WAV's own byte rate.
- **A ranking of channels is judged after the layers are solved again, never by the
  cut alone.** On the notes model in use made narrower to half its widths, with no
  training, over stretches kept aside: the channels whose first-order loss moves the
  run's loss least (each one's gate's gradient) left the bare cut nearest the start
  and, once every layer was solved again, 17 of 288 strikes found; ranked by their
  weights' size times their sound's, 100; by what their readers cannot make up for
  without them (`ripmodels.ranked`), 161. The start itself found 239. All three left
  the notes' own layer 0.16 of its size off: that figure does not tell them apart.
- **A narrower start is made after the corpora load, a wider one before.** It hears
  the run's first batches, which take the run's whole recipe (`--extra`, `--over`,
  the channel), so its two lines print after the corpora's and before the first
  step, and `--probe`, which holds weights the narrowing replaces, is refused with
  it. A check that looks for `started from` before the corpora's lines misses it.
- **`--steps 0` writes a narrower start's weight file and no checkpoint**, as with
  any start: the channels kept are written at the first checkpoint, so a model made
  narrower with no step can be ripped, and not started from or taught inside.
- **`ripmodels.fed`'s hooks go with a copy of the model**: `copy.deepcopy` keeps the
  same closures, so the copy's forward writes into the original's signals. The run
  hooks its model and its teacher last, after the start's copy is read.
- **A teacher's pull weighs a mark as the labels' loss does, or it teaches silence.**
  A strike is one cell in hundreds, and the labels' loss weighs it twenty times a
  silent one. Pulled by a divergence that weighed every cell alike, a notes model
  taught by its teacher's answers alone had found four strikes in a thousand at a
  bar of a half after 900 steps, where the labels alone had found two in three.
  `taught` weighs a cell by 1 + (w - 1) of the teacher's level there, whose least
  is still at the teacher's answer; the labels' own weighted form, given a soft
  target, is least elsewhere.
- **A teacher's pull reads zero where the model says what the teacher says**: each
  head's cross-entropy is less the teacher's own, so `teacher` in a training line
  is a distance, comparable from head to head, and no floor of its own hides a
  model that has arrived. At `--teach 1` the labels' losses are still worked out
  and printed, at no weight.
- **A random model is a weak fixture for a narrowing.** Its scores move 0.02 to
  0.05 with the sound, so solved again one head can tie with the bare cut: the
  test reads the heads audio reads in the mean square over them. A start made
  wider and narrowed back is the exact one: its new channels are read at zero,
  so they go first and every head lands within a ten-millionth.
