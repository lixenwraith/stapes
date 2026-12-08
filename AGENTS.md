# Working rules

It is the contract, not a suggestion.

Read [doc/agent-notes.md](doc/agent-notes.md) before starting: it holds what earlier
agents learned that neither these rules nor the [README](README.md),
[doc/stapes.md](doc/stapes.md) and [doc/rip-design.md](doc/rip-design.md) state.
When a task teaches you something the next agent would otherwise rediscover, add
it there in the same PR.

## Comments

- A comment block is **at most 5 lines**. If the explanation needs more, the code
  is wrong or the explanation belongs in the README or `doc/`.
- One line is the default. Comment *why*, never *what* — the code says what.
- No narrative, no history ("this used to…", "the plan proposed…"), no restating
  the diff, no essays on design philosophy. Git log and `doc/` hold those.
- No dates, commit or PR references, or plan/phase labels in comments. Multi-step
  work is tracked in a working doc under `doc/` (e.g. `doc/rip-design.md`) or an
  item in `doc/todo.md`, never in code.
- No comment on a self-evident function. `// Lookup returns the address` above
  `func Lookup` is noise.
- Package doc blocks: 5 lines. Files do not get their own prologue.

## Files

- Do not create a file for one or a few helpers. Put them next to what uses them,
  or, if shared, in the package's main or type file.
- A new file needs a new concept, not a new function.
- Prefer editing an existing file over adding one.
- When you edit a file, bring its comments up to these rules; older files predate
  them.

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
  scores it renders, and recorded sets taken as their licensors publish them,
  under their licences. A non-commercial licence does not bar a set: weights
  that heard one are given away free, apart from the app, those that heard a
  share-alike one under CC BY-NC-SA 4.0, and their release names every set they
  heard. A recording under a copyleft licence (CC BY-SA, the EFF Open Audio
  License) only measures for now: its terms and a non-commercial release do not
  go together. The last weights that heard only freely licensed sets are kept.
  Never a set under research-only terms or a
  no-derivatives licence (FiloBass, IDMT-SMT-Guitar), nor what a sampler or a
  plugin renders when its maker bars training on it (Native Instruments'), nor
  a song's recording, bought or not, or anything taken from one (a take of it
  through a room or a phone, a noise bank shaped by its quiet), nor other
  parties' transcriptions of songs gathered into a collection, as Lakh's MIDI
  files and Slakh's renders of them are: the collection's licence is not their
  makers', so they only measure the rip. Every corpus made from Lakh and every
  weight trained before it went were deleted on 2026-11-14, and the models
  train again from nothing without it. A round's notes name the collections it
  took, for the [credits](CREDITS.md).
- A licence is not enough: a recorded set trains or fits only where its
  recordings and its labels were made for the set by those who license it, and
  a recording a collection gathered from elsewhere under the licence its own
  source gave it, read on that source's page or, where that page cannot be
  read, on mirrors naming that source. What is played does not bar it
  (Lixen, 2026-12-08): the models learn an instrument's sound, not a song, and
  too little is recorded of some instruments to refuse a set whose players play
  known songs; its credit says that they do. A gathered recording whose source
  states no licence, and other parties' transcriptions gathered into a
  collection, measure at most, whatever licence the collection states. Read
  where a set's recordings, scores and labels came from, on its own page and in
  its metadata, before proposing it, and credit it in [CREDITS.md](CREDITS.md)
  before it is used.

## Scope

- Implement what was asked. Do not add tables, indirection, telemetry, tests or
  abstraction that nothing asked for.
  Exception: a task that explicitly invites additions gets the obvious ones, each
  named in the PR body; ask before any that is not obvious.
- One mechanism per problem. Two mechanisms doing one job is a bug or a refactor
  opportunity.
- Delete before adding. If a change is net-positive lines for a fix, justify it.
- Reverting an existing API to "improve" it is not a fix. Leave working code alone.
- Per-kind data lives in one table indexed by its kind (`commands`, a row a verb);
  a new kind adds a row, never a switch or a parallel field.
- The module imports nothing of vif: it stands on `lixenwraith/audio` (the
  engine, `bank` and `ripmodels`), `lixenwraith/genetic`, `lixenwraith/terminal`,
  `lixenwraith/color` and `lixenwraith/toml`. A change the engine or the searches
  need lands in that module, under its own rules, and stapes takes its tag. No
  file carries a build tag.
- The module is at v0: a change may break the API, a verb or a document's keys,
  and takes the next minor version; never hold or narrow a fix for backward
  compatibility.

## Tests

- One test per rule, named for the rule. No test that restates another.
- Test comments follow the 5-line limit.
- Do not pin lists that a human has to hand-maintain unless the pin prevents a
  real regression.
- Collapse tests: when a broader test covers a narrower one, delete the narrower
  one or do not add it. No test for simple behaviour that is unlikely to fail or
  is already exercised elsewhere.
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

## Docs

- Docs are short. Condense when you touch them; append only for a new concept or
  scope.
- Docs are read in terminals, where a Markdown table renders as its source. Lay
  tabular content out as a nested list; a matrix of figures goes in a fenced code
  block with its columns aligned by spaces, which the terminal keeps. A table that
  neither fits, or that converting would only lengthen, stays a table.
- `doc/term-index.md` cites identifiers and section anchors: a rename of either, or
  a new term of art, updates its entry.
- A gap you are deferring goes in `doc/todo.md`: extend the item it belongs to, or
  add a concise one in the file's pattern.
- The repository describes the architecture, never a machine: docs, scripts and
  examples use placeholders for addresses, node names and credentials.

## Commits and PRs

- A commit message is its subject alone, at most 72 characters: no body, no
  trailer. A PR's title is a subject too.
- Commits are versions: a subject starts with the version it makes
  (`v0.1.1 rip: ...`), the next minor for a break or a new feature and the next
  patch otherwise, and Lixen tags it. Lixen squash-merges: a PR of one commit lands
  under that commit's subject and a PR of several under its title, so the title and
  every commit's subject start with the version.
- A change to documents alone makes no version and no tag: its subject starts
  `docs:` and its PR body with `doc only`.
- A PR body is a summary, never documentation: a list of what changed, half a line
  an item at most, with the why only where the diff does not show it. The code and
  the docs hold the detail: the body repeats neither and is shorter than the
  change. A large or unclear scope opens with a few lines of summary.
- Verification is the two words `gates passed`: never the commands, their output or
  the tests run. A figure a rule here asks for (a measurement, a count) is one
  figure, before and after, on one line at most. A table, a count of many rows or
  a log is never in a body: it lives in `doc/` where it documents the code, or in
  the round's record outside the repository, which can be edited and survives the
  repository.
- A body says nothing a reader can infer, no reasoning and no caveat: `doc only`,
  never `doc only, so no new tag`.
- A commit message and a PR's title, body and comments carry no URL and nothing of
  where or by whom the work was done: no session, conversation, project, workspace,
  account or organisation id, no person's name or email, no agent, model or tool
  name, no "generated with" line, no attribution trailer. This holds whatever a
  tool's template or instructions add, now or later.
- What a tool adds that a session cannot take out is not the session's to mend.
  The process, the same every time, so that no session works it out again:
  - A commit's author, committer and co-author do not matter: whose name a commit
    carries (a cloud session's own, Lixen's on his laptop) and the `Co-authored-by`
    line GitHub adds at a squash stay as they fall. No amend, rebase, re-commit or
    config change for their sake, no line about them in a report or a review. A
    session writes what it controls: the subject, with no body and no trailer.
  - In the cloud, the tool that opens or edits a PR appends its own footer (a
    "generated" line with a link) on every write, and it cannot be edited out from
    there. Write the body once in this file's form, read it back once, and leave
    the footer: no second edit to remove it, since each edit adds it back, and no
    word of it in a report. Lixen knows, and sees it when he merges.
  - On a laptop, `gh pr create` and `gh pr edit` add nothing. Read the PR back once
    after opening it (`gh pr view <n> --json body -q .body`); a tool's line found
    there goes with one `gh pr edit <n> --body-file <file>`. The session that reads
    or measures a cloud session's PR on a laptop does this for that PR before it
    calls it ready: the footer out, the body in this file's form, nothing else.
  - A body's edit history and a commit's author field keep what they held. That is
    accepted and said nowhere.
- Open the PR at the first push, its title final and its body as far as it is,
  saying what is still owed: Lixen merges a pushed branch he is waiting on. A
  PR another session must measure before it merges opens as a draft and says so
  in its first line. Before calling a PR ready, check that its head is the
  commit pushed (`gh api repos/<owner>/<repo>/pulls/<n> -q .head.sha`).
- A change made for performance keeps its measurement, before and after, in
  `doc/` beside what it measures: the benchmark or the reading, and the shape it
  was taken in. The PR body gives the one figure of its benefit in the unit the
  user feels (CPU, bytes, allocations, latency). A projection is not a result; a
  change whose measured benefit is nil says so.
- A change that needs another of these modules' new version names it in `go.mod` in
  the same PR, before the tag exists, as if it were merged and tagged; a bump is
  never a PR of its own. Until the tag exists the gates run locally against the
  dependency's branch, and again whenever that branch moves: a `go.work` kept
  outside both trees (`use <this>`, `replace <module> vX => <its checkout>`), named
  by `GOWORK=` on each command, never a `replace` in `go.mod`.
- Lixen merges and tags the chain from the lowest dependency up and reruns its CI
  himself; from then on everything a PR said was owed is taken as done. A PR red
  only because a version it needs is not tagged yet says so nowhere, and names
  neither the chain nor its order: no line in its body, no comment, no message, no
  line in a report, no rerun. While the chain merges nothing lands on its PRs,
  however small: no push, comment or body edit. What turns up after waits for one
  patch PR once they have merged.
- One task, one branch, one PR. Divide the work into commits on that branch; do not
  split it across stacked PRs or multiple branches.
- Work that continues after its PR merged starts again from the latest main; never
  stack new commits on merged history.
- Finish and push one commit before starting the next.
- Once a PR is merged or closed unmerged, delete its branch on GitHub and locally
  if this session can. A session that cannot, because it has no remote access or
  works in a copy, says so once in its report and leaves the branch; it never
  retries.

## Agents

- Spin off few agents, and only for work one context cannot hold. The account
  quota may run out, which stops every agent in flight at once.
- Agents run in parallel only on finely defined scopes that cannot conflict in
  commits: each brief names the files its agent owns, disjoint from every other
  agent's, and the agent touches nothing else. Shared docs (the README,
  `doc/stapes.md`, `doc/term-index.md`, `doc/todo.md`) stay with the parent,
  which commits each agent's work in turn on the task's one branch.
- An agent writes what it finds to a file as it goes, one section per step, under
  the scratchpad or `doc/`, so an interrupt costs a step and not the task; the
  parent reads those files rather than waiting for a final report, and resumes
  from them instead of running the agent again.

## Gates

`go build ./...`, `gofmt -l` on changed files by the toolchain's own gofmt,
`go test` on the packages the change touches (the root package's suite takes
minutes), and the FreeBSD and Android builds: `CGO_ENABLED=0` with `GOOS=freebsd
GOARCH=amd64` and `GOOS=android GOARCH=arm64` `go build ./...`. `make verify` is
the sweep CI runs.
- A mechanical edit across files is checked by a count before and after, with a
  search that reads its pattern as the file holds it (`grep -P` for a tab, or a
  literal tab); a search that matches nothing proves nothing, and the PR body
  states the count.
- A change under `tool/rip-train` runs the trainer's own tests, `python3 -m
  unittest discover tool/rip-train` in its venv (`make venv`): CI has no
  PyTorch and does not run them.
- Do not run `-race` tests unless investigating a known/suspected race issue; CI
  runs them, with the cross builds.
