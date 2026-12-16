This is a contract, not a suggestion.

This file holds what agents need to know of stapes alone. The rules every
lixenwraith repository shares are in [AGENTS-COMMON.md](AGENTS-COMMON.md), and
they bind every repository in the task: read them before this file. Line 1 of each
copy is its version; `head -n1 ../*/AGENTS-COMMON.md` lists the copies in the
task's checkouts, and where another lixenwraith repository's copy is higher than
this one's, read that copy first. Where this file and AGENTS-COMMON.md disagree,
this file holds for stapes.

# stapes

A terminal-based audio authoring environment and sequencer on the
`lixenwraith/audio` engine: a command-driven REPL, TUI and script runner over the
TOML audio documents, with the rip, which hears a recording into them, and the
trainer of the rip's models. [doc/stapes.md](doc/stapes.md) is its design,
[doc/rip-design.md](doc/rip-design.md) the rip's, and [doc/todo.md](doc/todo.md)
says what is owed.

## Platforms

- One vocabulary on every host: a verb, key, message or path reads and works the
  same in the REPL, the TUI, a script and a host that runs the package
  in-process; a difference a host forces is documented in `doc/stapes.md`.
- Terminal hosts: over ssh and on a raw tty, on Ubuntu, Arch and FreeBSD, with
  cgo off. Windows is not a target.
- Android is to come, as stapes mobile, an app of stapes' own that runs the
  package in-process on its screen and speakers: the package takes its sink and
  its terminal from the host, and only `cmd/stapes` reads flags, signals and the
  process's terminal.

## Data

- No embedded files of its own: the instruments, the drum kit and the tonal
  voices a session and a corpus loop play, are the audio module's `bank`
  (`lixenwraith/audio/bank`), so a corpus rendered with no override is its
  commit's, by the audio version `go.mod` names.
- vif's bank, its sound effects and its music, is vif's, shaped by hand. Its two
  documents are read from disk, each in the first `bank/` holding it, the root's
  then the search path's, where a vif install lays them. It is never embedded,
  imported or written: no save lands in a bank folder, and nothing trained or
  fitted reaches it. A session that finds none says so and starts on the
  instruments alone.
- Files resolve through the root and the search path (`ResolveFiles`), or a path
  a verb or a flag names. Never add a working-directory probe.
- A script's relative paths are read from the script's own folder, a nested
  `run`'s from its own.
- What trains or fits the rip: the engine's generated parts and mixes, its
  patterns generated and never taken from other parties' files, public-domain
  scores it renders, and the recorded sets [CREDITS.md](CREDITS.md) lists as
  training; those it lists as measuring only measure. A round's notes name the
  collections it took, for the credits.
- A set is credited in [CREDITS.md](CREDITS.md) before it is used.

## Scope

- Per-kind data lives in one table indexed by its kind (`commands`, a row a verb);
  a new kind adds a row, never a switch or a parallel field.
- The module imports nothing of vif: it stands on `lixenwraith/audio` (the
  engine, `bank` and `ripmodels`), `lixenwraith/genetic`, `lixenwraith/terminal`,
  `lixenwraith/color` and `lixenwraith/toml`. A change the engine or the searches
  need lands in that module, under its own rules, and stapes takes its tag. No
  file carries a build tag.
- A lixenwraith library is imported at a tagged version only: never at `@latest`,
  a branch, a commit or a pseudo-version, and never through a `replace` in
  `go.mod`. Naming a version whose tag is still to come is fine, and so are other
  people's untagged modules.
- The module is at v0: a change may break the API, a verb or a document's keys,
  and takes the next minor version; never hold or narrow a fix for backward
  compatibility.

## Tests

- A test session opens on the test data's bank alone (`testBank`,
  `testdata/bank`: the six patterns the tests name or play, cut whole from
  vif's), so it reads no root and no search path; a test of resolution points
  `XDG_CONFIG_HOME` at a temporary directory.

## Training

- A round runs from its own copy of the tree: `tool/rip-train/pipeline.sh` builds
  `./cmd/stapes` from the checkout at every stage, so an edit to the checkout under
  a round changes its corpus or its bench.
- A change to the corpus or the bench keeps the `bench` lines before and after,
  on the same weights, in the round's record, and says whether the corpus bytes
  change (`corpus <dir> 24 4 aug gen nowav` before and after, `diff -r`), and so
  whether a new round is needed: the PR body says only whether the bytes change.
- Weights live in the main checkout's `weights/`, which git ignores and Lixen
  backs up: when a round ends, `pipeline.sh keep` copies there each model's
  `.bin` and its checkpoint's `.pt` (the step a later round starts from), the
  judge, the hold's bars, the sets, the table and its log, each with its line
  in `MANIFEST.txt`, and their bundle; and the installed root's files whenever
  they change. A weight file held only in a round's own folder is one disk from
  lost.
- A change to what a rip decodes, to a model's heads or to a fit is read with
  trained models before it merges: first on mixes of held-out recorded takes
  (`tool/rip-train/mixes.py`, the table's mixes rows), each figure with its
  interval and its list's size, a fall or a gain said only over twice the
  interval; then by kind of sound (a guitar, singing, recorded drums,
  generated loops), said as recordings of one kind, each kind before and after
  and what fell among them. The reading's tables are kept in the round's own
  record, outside the repository, and the PR body says in one line what the
  reading decided. A thread with no trained model opens its PR as a draft and
  names the reading it waits for.
- A count with the labels in the models' place, or on built heads, is the
  decoders' ceiling: it is given as that, never as a benefit, and nothing is
  changed or merged on it alone.
- Nothing lands unused: a parameter whose default leaves its path off, a head
  no decoder reads or a verb's word no script runs has an item in
  `doc/todo.md` naming the reading with trained models that decides it and
  the date it is deleted by.
- What a round repeats (the judge's rows and fit, the thresholds' search, the
  read-back by kind) is a stage of `tool/rip-train`'s scripts, never a copy of
  the last round's commands.

## Commits and PRs

- Verification is the two words `gates passed`: never the commands, their output or
  the tests run. A figure a rule here asks for (a measurement, a count) is one
  figure, before and after, on one line at most. A table, a count of many rows or
  a log is never in a body: it lives in `doc/` where it documents the code, or in
  the round's record outside the repository, which can be edited and survives the
  repository.
- On a laptop, `gh pr create` and `gh pr edit` add nothing. Read the PR back once
  after opening it (`gh pr view <n> --json body -q .body`); a tool's line found
  there goes with one `gh pr edit <n> --body-file <file>`. The session that reads
  or measures a cloud session's PR on a laptop does this for that PR before it
  calls it ready: the footer out, the body in this file's form, nothing else.

## Gates

`go build ./...`, `gofmt -l` on changed files by the toolchain's own gofmt,
`go test` on the packages the change touches (the root package's suite takes
minutes), and the FreeBSD and Android builds: `CGO_ENABLED=0` with `GOOS=freebsd
GOARCH=amd64` and `GOOS=android GOARCH=arm64` `go build ./...`. `make verify` is
the sweep CI runs.
- A change under `tool/rip-train` runs the trainer's own tests, `python3 -m
  unittest discover tool/rip-train` in its venv (`make venv`): CI has no
  PyTorch and does not run them.
- CI runs the `-race` tests, with the cross builds.
