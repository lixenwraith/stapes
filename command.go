package stapes

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// ErrQuit is what the quit verb returns; a front end ends its loop on it
var ErrQuit = errors.New("quit")

type command struct {
	usage    string
	help     string
	min, max int // arg count; max -1 = unlimited
	fn       func(*Session, []string) error
}

// commands is the verb table, the whole API: the REPL, the script runner and the
// TUI dispatch through Execute, so nothing one front end can do is invisible to
// another, which is what keeps the scripted end-to-end test authoritative.
var commands map[string]*command

// init, not a var literal: cmdHelp closes over the table.
func init() {
	commands = map[string]*command{
		"help": {"help [verb|keys]", "list commands or describe one", 0, 1, cmdHelp},
		"quit": {"quit", "stop the engine and exit", 0, 0,
			func(*Session, []string) error { return ErrQuit }},

		"load":     {"load [sound|pattern] <file> [name]", "replace document from file (sound includes resolve within the file's dir; voices come with the sounds, songs with the patterns); the kind alone names the file, which is read by its tables, a .slab run as a script; a .mid is read as patterns, a bar of a part each in its meter's steps, and the song <name> (the file's name) that plays them, the transport set to its tempo and key, with what it could not keep said", 1, 3, cmdLoad},
		"merge":    {"merge [sound|pattern] <file> [name]", "overlay file onto document by name; the kind alone names the file, which is read by its tables, a .slab run as a script; a .mid's patterns and song join the document, in place of an earlier load's of the name", 1, 3, cmdMerge},
		"builtin":  {"builtin sound|pattern|voice", "seed document from built-ins (patterns: current registry snapshot; sound seeds the voices too)", 1, 1, cmdBuiltin},
		"save":     {"save sound|pattern [file]", "write document; bare = provenance path (the sound document carries the voices); the macros and comments of the file it came from stay, the bank's own for patterns builtin seeded, each entry written anew as an invocation of them where one makes it, a comment inside an entry lost; a document is TOML, write <pattern|song> <file.mid> writes one as MIDI", 1, 2, cmdSave},
		"write":    {"write <name> <file>", "save one entry as standalone TOML (export: dirty/modified untouched); to a .mid, a pattern or song as a Standard MIDI File: a track a pattern track on its voice's General MIDI program, the drums on channel 10, a pattern once through at the transport's tempo and key, a song at its own", 2, 2, cmdWrite},
		"export":   {"export <name> <file.wav> [variant]", "render to WAV; no variant = canonical take", 2, 3, cmdExport},
		"rip":      {"rip <sound|file.mid> <name> [bars] [nodrums] [bpm <n>] [meter <n/d>] [lead sung|busy|high|low|loud|soft|long|short] [frames <dir>] [again]", "hear the beat, melody and bass of a recording, a WAV or, through ffmpeg where it is installed, an .mp3 .opus .ogg .flac .m4a .aac .aiff .wma or a video's sound, as patterns of up to bars (4) bars each, <name>_beat_1 ..., each line on the voice the models heard for it, which fit fits to the recording, and take its tempo, meter and key; nodrums leaves the drum part out, as a recording read as a guitar or a voice leaves the hits its family overruled; bpm <n> reads it at that tempo, meter <n/d> in that meter, the bar lines still decoded (a bar of 6 or 8 beats is named at half the tempo, 3/4 or 4/4; one of 3, 5 or 7 beats with no drum part and no note on a sixteenth in eighths at half the tempo, 3/8, 5/8 or 7/8, the tempo a player reads then being the eighth's); the song it compresses into names each bar's tempo where the take's bars move; each line holds one player as far as the models say who plays (a bass on the bass line, the two others over it), else the notes under E3 are the bass and the rest two lines by pitch; lead names which line over the bass is the melody, by default the singer's where one is heard, else the one of the most notes (of the register's two, the busier), or the busier, higher, lower, louder, softer, longer or shorter in its notes; a .mid is read as a score, its notes the transcript, at its first tempo and in its first meter, each line on the shipped voice its program plays on; it says each stage as it goes; frames reads what the models hear of a recording back from dir where tune truth, rows or an earlier rip kept it, the rip the same, and else hears it and keeps it there; again rips under a name an earlier rip took, whose patterns and voices go for the new one's once it stands, the earlier kept whole where it fails", 2, 13, cmdRip},
		"pass":     {"pass <name> beat <from> <to> <seconds> ... | pass <name> player <from> <to> <line>", "give a rip of this session a listener's pass over its bars from to to, counted from 1, in the place of what it heard there, the rip and its patterns written again as rip ... again writes them: beat, the beat tapped at those seconds of the recording, a tap each beat from the first bar's downbeat to the last bar's last beat, a gap of a beat and a half or more filled in evenly, each bar's line read from the line that fits its taps best, the rip's own beats kept around them; player, the notes over the bass there whose player the front end named not surely given to the line named, a player's or melody and under, the rest left where the rip put them; a score is given, not heard, and takes none, and a rip again under other words is given the passes before it over its own bars that hold their seconds, one it cannot take said and dropped", 4, -1, cmdPass},
		"doubts":   {"doubts <name> [all]", "say where a rip of this session could as well have heard its recording another way, a line a span of bars, as the TUI marks them with a ?: player, who plays its notes over the bass, or beat, where the beat falls; its bars from 1, its seconds, how sure the rip is there, from 0 to 1 (the share of the notes whose player the front end named surely, or how far the strong onsets hold to the rip's own phase on the steps of its beats), and what was counted; the first line says what was measured over the whole rip; the bars a listener's pass settled are out; all says every span measured, a bar for the player and two for the beat, those in doubt ending in a ?", 1, 2, cmdDoubts},
		"reopen":   {"reopen <name>", "bring back a rip of an earlier session whole, its stack, its passes and its keys, from the record the root's rips folder keeps of it, written as the patterns are saved: the recording read again, and refused where it is gone or changed since, known by its checksum; no rip runs, and the documents stay as they are", 1, 1, cmdReopen},
		"records":  {"records [del <name> ...]", "list the rips' records the root's rips folder keeps, a line each: its name, the bars and the recording it is of and whether that is there, the passes given it, the day it was kept and the document it was saved with, and whether that in hand holds what it made; del removes the ones named, as the list names them, and nothing else does: a save replaces the record of a rip it saves and leaves every other", 0, 100, cmdRecords},
		"hear":     {"hear <name|sound> [recording|song|notes|both] [from <seconds>] [to <seconds>] [sampled <dir>] | hear stop | on | at <seconds> | speed <x> | loop <from> <to>|off | band <low> <high>|off | level <x> | balance <x>", "hear a rip, or a recording's file with no rip of it, on one clock: the recording, in two channels where it has two, the song compress made of it, its transcript on the recorded notes in dir (the root's sampled/, or stapes' own voices where that is not there), or both, the recording with the last of those beside it, and of a cut of a set its sounds by their names; asked for as another sounds, one goes on at the moment that one had reached, and with from at that time, to the end or to the time to names; stop stops it and on goes on from there, at moves it; speed plays it at 0.125 to 1 of its speed, every pitch kept and each strike as it was; loop goes round a stretch until off; band hears it from low to high in hertz alone, until off; level is its loudness, 1 as recorded and up to 4, and balance the two of both, from -1, the recording alone, to 1; it stops the transport as it starts", 1, 8, cmdHear},
		"channel":  {"channel <name> [<line|drum> [mute on|off] [solo on|off] [level <dB>] [plays [<sound>|own]]]", "how each line and each drum of a rip is heard, in its notes and in its song: muted, alone with any other solo, louder or softer, and what its notes play on, a recorded instrument of the root's sampled/, a voice, heard for the voice the rip has for the line, or for a drum a sound, own for the one it plays on by itself; plays alone lists what it can; with no line, each as it is; kept in the root's heard/ by the recording's checksum", 1, 10, cmdChannel},
		"label":    {"label <file> of <name|sound> [cut <key>]", "lay the notes a file gives on a recording, a rip's or a file's, in its own seconds, to be heard, drawn and compared as a rip's are: a .mid, the note_midi of a .jams, a corpus loop's label or a cut of a set in a .json, the one that sounds the recording or the one cut names, or text as notes prints it; hear and channel then take the file's path, a cut's after its set's, and close lets go of them", 3, 5, cmdLabel},
		"review":   {"review <folder|file> [<cut>] | review [next|back|go <cut>|note [<words>]|answer <question> <said> [<words>]|done|close]", "open a set of cuts to judge by ear, a folder with a review.json that names them and their sounds beside it, at the cut named or where it was left; next, back and go take another in hand, heard by hear, its sounds by their names; note writes words on the whole set, answer to a question it asks, done says it is judged; alone, each cut and what was said of it. What is said is written at once to stapes-notes.json beside the set, which is never changed", 0, 64, cmdReview},
		"verdict":  {"verdict <choice|none> [<words>]", "give the cut in hand one of its set's answers, by its key, or ok, no or unsure where the set names none, with words on the whole of it; none takes it back", 1, 64, cmdVerdict},
		"mark":     {"mark <name|sound> [<from> <to>] [note <line> [<pitch>@]<second>]... [by drag|key|note] [kind <fault>] [about <line>] [says <words>] | mark <name|sound> [<id> kind <fault>|about <line>|says <words>|del]", "mark a stretch of the cut in hand, of a rip or of a recording opened, or notes and hits of its lines, with a kind of fault and words; change a mark by its id, or take it away; with a name alone, list them. A cut's are kept beside its set, any other's in the root's heard/ by the recording's checksum", 1, 64, cmdMark},
		"say":      {"say <name|sound> [<words>]", "write words on the whole of a cut, a rip or a recording opened, kept as its marks are; with none, take them back", 1, 64, cmdSay},
		"close":    {"close <sound|file>", "let go of a recording hear or play opened with no rip of it, or of the notes label laid on one", 1, 1, cmdClose},
		"live":     {"live <sound> <name> [block <ms>] [pace]", "hear a recording as it would play: a stream is fed blocks of ms (50) milliseconds, as fast as it takes them, or with pace each when its last sample would have sounded, and each bar is said as it freezes, with where the sound was and how far that is behind the bar's end; then the offline rip of the recording comes under <name> as rip <sound> <name> brings it, and the stream is measured against it: the offline rip's notes the stream has, counted as agree counts them, its downbeats and beats on the stream's, the tempo and meter each read, when the first bars froze and the worst bar after them, and the process's CPU each spent a second of audio", 2, 5, cmdLive},
		"render":   {"render <file.wav> [bars]", "write what the slots hold, bars (4) bars at the transport's tempo, meter and key, to a WAV through the engine's offline render", 1, 2, cmdRender},
		"corpus":   {"corpus <dir> [loops] [bars] [aug] [glide] [meters] [overlaps [share]] [kits] [codec] [nowav] [seed n] [tempos lo-hi|a,b,c] [sampled <dir>] [part k/n] [labels] | corpus <dir> from <list.csv> [split <name>] [hours <h>] [drive] [aug] [codec] [nowav] [seed n] [labels]", "render loops (24) of bars (4) bars, each arranged, into dir, each a WAV, its band frames and the events that sound in it: what tool/rip-train trains the rip's model on; from writes the recordings and MIDI files a CSV lists instead, a new batch numbered after the loops on disk, and where its pitch column names a recording's pitch track, a CSV of seconds and Hz or a JAMS file's pitch_contour annotations, each note lists its cents at every frame as a moving note does, null where the track is unvoiced or a semitone off, and where its beats column names a recording's beats, a JAMS file's beat_position annotation or a MIDI file whose bars are the recording's, the label lists its beats and bar lines in frames, and where its velocity column says none, the recording's MIDI velocities say nothing and each note and hit is labeled at -1, asking the velocity heads nothing; a from line's drive hears each recording through a guitar amplifier's drive, from a light break-up to a full distortion, its notes asking no velocity, and its aug through a rendered loop's room, each drawn by seed n and the loop, the label saying what was drawn and the sound heard written as its WAV unless nowav; aug puts a room, a mix and voices redrawn near the registered ones behind each; every loop is arranged, a line alone to six parts over the whole keyboard, its chords moving by a progression of the key, its melody grown from a motif, played off the grid under a tempo that drifts; glide bends a fifth of the arranged melody, double, counter-line and bass notes into the note that follows, scoops a seventh into their pitch from a semitone or two under and gives three in ten of the oscillator voices a vibrato, each such note labeled with its cents at every frame; meters puts the arranged loops in 4/4, 3/4, 6/8, 12/8, 2/4, 7/8 and 5/4, three in ten starting part-way into a bar, the label naming each meter, a loop in 4/4 from a bar line as without it; overlaps makes a quarter of the loops, or share of them, single notes of one to eight instruments overlapping in no meter, labeled with no beat; kits plays the arranged drums on a kit of two to ten struck sounds drawn from audio's struck genome, each strike labeled with its piece and the loop with each piece's genes and band; codec sends a third through Opus, MP3 or AAC and back, its label naming which and its rate; nowav keeps the frames and the labels only, which is all the trainer reads; tempos lo-hi or a,b,c sets the tempos the loops cycle through; a loop already in dir is kept, so a stopped export run again goes on where it stopped; sampled <dir> plays half the tonal parts on the NSynth notes in dir, each on an instrument whose recordings reach its notes and speak before each is let go, labeled as they sound with no voice; seed n draws every loop from seed n (1); part k/n renders every n-th loop from the k-th, for n exports at once, and leaves corpus.json to a last run without it; labels renders no loop, hearing only the parts a loop of two sections plays in both, and writes each loop's label over the one on disk as the line's export writes it, and corpus.json when every loop's frames are whole on disk; a from line's recordings are labeled again from the list", 1, 21, cmdCorpus},
		"rows":     {"rows <dir> from <list|corpus dir> [part k/n] [frames <dir> [half <dir>]]", "write the rows a judge of the rip's strikes is fitted on (tool/rip-train's judge.py): each recording a list names, a line wav<TAB>truth[<TAB>condition[<TAB>[timed] [drumless]]] each as tune truth reads them, or each loop of a corpus directory that kept its audio, against its label, the corpus a condition of its own under its folder's name, is ripped through the loaded models with no judge, and every strike over a half gets its row, as the accounting builds it, in <the recording's checksum>.rows, and beside it in .json its stage (a note the decoder reported or a strike it dropped), start, pitch, the installed verdict and its label: right when a truth note of its pitch starts within the matcher's window of it, each truth note answering one strike, the nearest, a reported note before a dropped strike, and a truth off the recording's clock placed by the map the rip's notes fit; with the recording's condition, its truth's count and how many of its notes no strike answers; rows.json names the row's version and the notes weights' checksum, and a directory holds one kind; a recording already written is kept, part k/n takes the recordings i%n == k, so parts run side by side, and frames keeps each recording's frames in dir as tune truth does", 3, 7, cmdRows},
		"bars":     {"bars <file> [from <fits dir>...]", "write the bars a fit is held to the voice the models heard by, as a root's ripbars.toml holds them, beside the sha256 of the notes model's file they were fitted through: from the rows of fits directories ripped through the models loaded, no wave held, the wave's bar where the labels' waves are named right on the most of the lines whose search ended off the heard wave, and each gene's where a hold's first round from the search's best brings it nearest the labels' over the lines whose label's wave reads it, printed by gene beside the built-in; with no directory, the built-in bars and the notes model they were fitted through. A root's ripbars.toml of the notes model it loads is what rip, fit and refine hold a fit to, and they name it; another, or none, leaves the built-in", 1, -1, cmdBars},
		"bundle":   {"bundle <dir> [table <file>] [needs <version>]", "write dir's rip.bundle.toml, the files a rip reads there as one line, once they load together: each model's file, ripframe.bin then ripnotes.bin, with its sha256 and heads; the judge's with its sha256 and the digests of the heads its row reads of the notes model and of the frame model; the hold's bars', ripbars.toml, with its sha256 and that of the notes model they were fitted through; the sets', rip.toml and each kind's, with their sha256; the read-back's table in file, a line a row; and needs, the audio version whose decoders they were read under, this build's unless given. A root that holds one is loaded by it: a file it names that is not its bytes, or a file the root's rip reads that it does not name, is refused by name, no model loads and a rip refuses", 1, 5, cmdBundle},
		"tune":     {"tune [pool] [generations] truth <list> [guard <x>] [frames <dir> [half <dir>]] [hold <GB>] [weigh <reading,...>] [genes <gene,...>]", "search the thresholds the model's decoders read (strike, strike_low, strike_hold, strike_gap, strike_again, release, voicing, min_note, min_piano, min_sung, jump, switch, retrigger), the rest held, against the recordings list names, a line wav<TAB>truth[<TAB>condition[<TAB>[timed] [drumless]]] each, the truth a .mid or a transcript as truth reads them or a corpus loop's label (.json), timed when its seconds are the recording's, drumless when no drum plays in it: each recording heard once through the loaded model, a pool (16) of candidates near the current thresholds over generations (8; 0 reads the list under the current thresholds alone and searches and writes nothing), each scored by the mean of every score the conditions carry, a condition's F1 by pitch and onset, its drums' F1 where a truth gives hits (a .mid's drum channel, a label's), a hit heard where a truth knows none plays (a label without hits, a drumless line) heard and not given, or where a condition's truths give none the F1 of a rip that heard its hits beside every hit as many minutes hold at the hits a minute the list's recordings with drums give, its strikes' F1 by their time alone, by instant, where the models hear what is struck, or where none is given as the drums' is, and its bars, the downbeats given on a bar line, where a label gives them, a line that names no condition one of its own; with strikes given onset_min is searched too, and struck where the models hear them, with bars the tempo's prior, combs and cuts, tightness, the bars' weights and margins and the joint path's costs and levels; genes moves those it names alone, by commas, each as rip.toml names it or a part, notes, drums or bars, for its own, every other held at the current, and refuses a name it does not know with those it knows; weigh adds the readings it names (ends, loudness, parts, key, chords: what truth reads of a label past pitch and onset) to those scores where a label gives them, none unless asked; a set that takes more than guard (0.01) from any of those scores under the current thresholds is refused; frames keeps each recording's frames in dir, named by the checksums of the recording and of the weight files, and reads them back on a later run, a recording whose passage the ear lifts to its own level under the lift's checksum too; hold keeps at the most that many GB (2, 0 to 1024) of what a rip reads of the recordings, each one's samples and frames, held between rips in the list's order while it fits, and reads every other again as each candidate rips it, its samples from the recording, its frames from frames or heard again without it, so a candidate scores the same, saying the list's seconds of sound, those held and where the rest is read from; the genes free are said before a search, a part whole by its name, each condition's scores before and after are said apart, its readings beside them whether weighed or not, and those its labels give none of, and its notes lost and added, ends wrong and hits lost and added by stage as truth says them, the notes added by what each sounds beside, the notes found by the pitch their label's cents sound at and by how far under its loudest each was given, each drum's hits found and false, and the kind each recording is read as with the hits a kind no drum plays in dropped, a parameter no score saw move stays the current, and the best is written to the root's rip.toml when it beats the current, then each gene that moved, from what it was to what it is", 0, 16, cmdTune},
		"notes":    {"notes <name> [file.mid|file.wav sampled <dir>]", "list the transcript of a recording ripped as <name>: each note's time, bar and step, pitch as the key's degree with any accidental, length, loudness and support (how much of the recording's salience over its frames is its pitch's; a low one is a note to doubt), a melody-register note's bright (its fundamental's share of its first six partials, 1 for a pure tone), a gliding note's bend (the semitones it ends from its pitch, from the share of its length it holds before moving) and, where a notes model says what plays each pitch, the note's wave and the family it is surely of, by line, a line named by the family that plays it, after the tuning, the first bar and how many melody-register notes a concurrent note left unmeasured; with a file, write it as a MIDI file at the rip's tempo instead, a track a line on its family's program, and the drums on the drum channel; with a .wav and sampled <dir>, play it there on the NSynth notes in dir, each note at its own time, pitch, length and loudness, each line on its player's instrument, and a score's note on its program's family's where one of these is (a piano keyboard_acoustic_007, a guitar guitar_acoustic_018, a bass bass_electronic_030, a singer vocal_synthetic_015, strings string_acoustic_067, winds reed_acoustic_053 and a synth synth_lead_synthetic_010; the melody and the line under it, where nothing says who plays, as a piano and a guitar), and the hits on the kit's own sounds, with no room", 1, 4, cmdNotes},
		"agree":    {"agree <a> <b>", "compare the transcripts of two rips of one piece, two witnesses: each line's notes aligned in order under the transposition that matches most, the notes only one hears listed, and the time map between them", 2, 2, cmdAgree},
		"truth":    {"truth <name> <file> [timed]", "score the transcript of a recording ripped as <name> against notes given in a file in the notes verb's own form (a header 'at N bpm' sets the step; each line '<line> <start>s ... <pitch> ... <length> step(s)' or '<line> <start>s <pitch> <length>s'), corrected by hand, or in a .mid file (tracks named melody, under and bass, else the lowest centered under E3 the bass and the rest melody then under, any further part scored in an every part row): first by pitch and onset, whatever line holds a note, how many of the notes given it heard, how many were given and heard, and their F1, then line by line how many of the notes given it heard, and how many it heard that were not given; timed says the file's seconds are the recording's, as a truth annotated on the recording, so no time map is fitted and no transposition tried; a .mid file's drum channel scores the kicks, snares and hats the same way, each hit within half a step under the map that matches most, or timed where it stands, and every strike it gives, on a line or on none, what the rip heard struck by its time alone, what is struck together one instant, beside the lines' hits counted alike and each strike's own hit; a .mid file's bars, placed as its notes matched, and a .jams file's beat_position beats, a truth of beats alone, score the rip's bar lines: its bar's length over the given's, the downbeats with a line within an eighth of a bar when the two are the same length, the phase of its lines in bars, and the beats with one of its beats within a quarter of a beat, with how many of those before the first downbeat and after the last it lacks; a corpus loop's label (.json) is read as tune truth reads it, its notes, hits and bars, and then for what it says past them: how many of the notes matched end within a fifth of the given's length or 50 ms, an end given past the recording's read at it and counted with those wrong as given, how many lie within 3 dB of the given's velocity once the recording's level is out, and the hits within 3 dB once each drum's is, how the rip's lines part the notes against the parts it names (a track's part and instrument, a mix's take its instrument) whatever either is called or however many there are (BCubed), with each part's notes on a line of its own, the parts dealt a line each so the most sit on their part's, and of two notes in a row on a line those of another part, whether the rip names its key's tonic and scale, and a miss's kind: the tonic in a scale holding or held by the label's, the label's tones under another tonic, or else, and the seconds of its chords whose root a bar of the rip's names, and which of those it gives none of; then the notes given the rip lacks by the stage of its decoders after which none of their pitch starts near them, a twin where one stood there to the end, why the strikes refused those lost there, the notes it adds by the stage that made them and by what each sounds beside among the notes given sounding (a harmonic over one, its pitch rung again, a semitone or two beside, at C6 or over, else the rest), the ends it puts wrong by the first stage that left them so, and the hits lost and added by what became of the hit picked nearest each", 2, 5, cmdTruth},
		"fit":      {"fit <name> [generations] [notes <n>] [pool <n>] [generations <n>] [seed <n>] [wave <wave>]", "fit the voices of a recording ripped as <name>, each line's over its notes (6) longest and loudest notes, generations (8) of a pool (16) of candidates the engine plays at them, drawn from seed (1); a number alone is the generations; wave (sine, saw, square, string or modal) holds every line to it, its genes alone searched, and a recording read as a guitar is held to the string where no wave is named; each line of a recording not read as voice is held to the voice the models heard for it, their wave unless another gains past a bar and each gene theirs where the fit's measure gains less than that gene's bar by leaving it, the bars of the root's ripbars.toml or the built-in (bars), which it names; they replace each line's <name>_<line>_voice", 1, 12, cmdFit},
		"genes":    {"genes <voice>...", "say each voice as a corpus label states one, a line of JSON a voice: its name, its wave and its genes, in the label's order (a rip's lines are <name>_<line>_voice, a line named by the family the models heard play it, or melody and under, and bass)", 1, -1, cmdGenes},
		"fits":     {"fits <dir> from <corpus dir> [given] [part k/n] [notes <n>] [pool <n>] [generations <n>] [seed <n>] [wave <wave>]", "read the voice fit against the voices a corpus's labels state: each loop of a corpus directory that kept its audio is ripped and each line's voice fitted as fit does it, at the sizes and the wave fit's words name, or with given nothing is ripped and each voice the label states is a line fitted on its own notes at the label's tuning, and <dir>/<the loop's checksum>.json holds a row a line fitted: the loop, the line, how many notes it holds, how many the fit listened to and how many more it could have (held); whose line it is, the label's voice that plays most of the line's notes that match a labeled note (matched), with that voice's share of the labeled notes they match, 1 for a line of one voice alone, and of the notes the fit listened to (windows), its family and its wave, the wave the front end heard (heard_wave) and the wave fitted; the fit's own distance from the recording on the notes listened to for the voice the front end heard (heard), the best seed (seed), the fit (fit) and the label's own voice played at those notes (own), and the same four on the notes held out (heard_held ...); and how far the genes of the voice heard, the best seed and the fit lie from the label's, a gene at a time (heard_genes, seed_genes, fit_genes: the voice's less the label's) and as their RMS (heard_far, seed_far, fit_far); the search's end before the fit was held to the voice heard, its best's wave and genes (best_wave, best_genes), the measure's rise over the best, less 1, with each gene put back alone to the voice heard's (rises) and on the heard wave's best where the best is on another (wave_rise), which bars fits the hold's bars on; null where the label states no genes, the front end heard no voice or the line holds no other note; fits.json names the sizes, the bars and the weights, and a directory holds one kind; a loop already written is kept, part k/n takes the loops i%n == k, and the last lines count the rows of every loop the run takes, the lines of one voice alone and the rest apart, each whole and by its label's wave: how often the fitted wave is the label's, the owner's mean share of the line's notes and of those listened to, how often the label's own voice is nearer the recording than the fit (the search stopped short) and how often the fit is nearer than it (the measure prefers another voice), on the notes listened to and on those held out, each distance's median, and how often the fit ends nearer the label's genes than the voice the front end heard and the best seed began", 3, 16, cmdFits},
		"compress": {"compress <name> [percent] [beat percent]", "match the bars of a recording ripped as <name> to as few one-bar patterns as a difference of percent (5) allows in the notes and of beat percent (40) in the beat, where a rip's errors are scattered hits: the dictionary <name>_<part>_a..., and the song <name> that plays them in order, rendered and ripped back for a score", 1, 3, cmdCompress},
		"refine":   {"refine <name> [rounds]", "close the loop over a song compress made of a recording ripped as <name>: the voices fitted again at four times the fit, then each round (3) searches them, a voice held to the one the models heard and to its kind's wave as the fit holds it and kept when the song sounds more like the recording; no note moved; half a core-minute a second of a guitar a round", 1, 2, cmdRefine},
		"bench":    {"bench [loops] [bars] [verbose] [meters] [sampled <dir>]", "grade the loaded models, refused with none, on fresh loops (8) of bars (4) bars arranged as corpus arranges them, each at a steady tempo from a bar line, clean and augmented: the mean score of each rip against the loop's expected rip; meters draws the loops' meters as corpus does and grades each meter apart with the rips that read it and its bar (a meter other than 4/4 is read over more than eight bars of beats: bench 24 16 meters); verbose then lists each loop, its tempo, meter, key, kind, parts and score, and the three worst by total; sampled <dir> plays some tonal lines on the NSynth notes in dir, as corpus does", 0, 6, cmdBench},
		"run":      {"run <file.slab>", "run a script's lines in this session, its relative paths read from its own directory, strict as -s is: a line that fails stops it with its number; quit in it ends the script, not the session", 1, 1, cmdRun},
		"song":     {"song <name> [file.wav [<instrument>...]|file.mid|play|score]", "show a song's bars, each with the meter or tempo word it names (a bar's list may begin with a meter, 2/8, and a tempo, 72bpm, each holding until another bar names one: a recording's time kept, or a bar cut short); render it to a WAV, only the instruments named sounding when any are, a line on its own; write it to a .mid as write does, a signature and a tempo event where a bar names them; play it through the sequencer in its meter, the slots, meter and tempo changed at the bar lines (music stop ends it); or score it, how it sounds against the recording ripped as <name> and how it rips back", 1, 8, cmdSong},

		"ls":    {"ls sound|pattern|voice|song [glob]", "list document entries (* marks dirty)", 1, 2, cmdLs},
		"show":  {"show <name>[.path]", "bare name = full TOML; deeper = leaf value or keys", 1, 1, cmdShow},
		"where": {"where", "transport bar and step in its meter, and per-slot sounding pattern", 0, 0, cmdWhere},
		"stat":  {"stat", "backend, silent mode, play stats, dirty entries", 0, 0, cmdStat},

		"new":   {"new sound|pattern|voice <name>", "create an entry seeded with a minimal valid spec", 2, 2, cmdNew},
		"cp":    {"cp <src> <dst> | cp <pattern>.track.<n>... <dst> | cp <pattern>.bar.<k>... <dst>", "duplicate an entry, or make a new pattern of the tracks named, from one pattern or several, the first's role kept: a length every one loops in, each repeated to fill it; or of one pattern's bars, in the order named, every track sliced at the bar lines (a bar named twice plays twice; at most 64 steps)", 2, -1, cmdCp},
		"mv":    {"mv <src> <dst> | mv <name.path.i> <j>", "rename (sound noise variants re-roll: rng seeds from name), or move a list element to index j, those between shifting by one", 2, 2, cmdMv},
		"mix":   {"mix <src> <dst> | mix <pattern>.track.<n>... <dst> | mix <pattern>.track.<n>... <pattern>.track.<m>", "append src's tracks/layers into dst (same kind; src unchanged; validate dst after), or the tracks named into the pattern dst, at a length every one loops in, dst's own tracks and each repeated to fill it (a cut beyond 64 steps is said), or their notes into track m, which keeps its voice, a note already at its step kept once (drum and tonal tracks never merge); with del, a track moves", 2, -1, cmdMix},
		"take":  {"take <pattern> <voice> <pos>:<midi>[:<steps>[:<vel>]]...", "add a track of a tonal voice playing the notes at their steps, each on the key's nearest degree", 3, -1, cmdTake},
		"split": {"split <pattern>.track.<n> <midi>", "part a tonal track at a pitch under the transport's key: its notes from midi up stay, the rest go to a new track of its voice after it; refused when either side would be empty", 2, 2, cmdSplit},
		"shift": {"shift <pattern>.track.<n>... oct|deg|semi|step <±k>", "move every note of the tracks: by octaves; by degrees of the key, carried into the octave; by semitones, spelled again on the key's nearest degree; or by steps, rotated around the pattern's length (a drum track only by step); a note past a step's bounds refuses the whole shift", 3, -1, cmdShift},
		"set":   {"set <name.path> <value...>", "set a leaf field; value may contain spaces", 2, -1, cmdSet},
		"add":   {"add <name.path> [at]", "insert a zero element into a list field at index at; bare appends", 1, 2, cmdAdd},
		"dup":   {"dup <name.path.i> [j]", "insert a copy of a list element at index j; bare puts it right after", 1, 2, cmdDup},
		"del":   {"del <name>|<name.path.idx>...", "delete document entries or list elements, each as the path reads before any is deleted", 1, -1, cmdDel},
		"unset": {"unset <name.path>", "reset a field to its zero value (nil for optional tables/lists)", 1, 1, cmdUnset},

		"validate": {"validate [name|all]", "check one entry or all (all fails if any is invalid)", 0, 1, cmdValidate},
		"apply":    {"apply [name|all]", "register into the engine; bare/all = dirty entries only", 0, 1, cmdApply},
		"revert":   {"revert [name|all]", "restore from registry; bare/all = dirty entries only", 0, 1, cmdRevert},
		"undo":     {"undo [n]", "step back over the last n (1) edits, a command that changed a document each (a TUI key's commands one): the entries it changed as they were, their marks and order; not the registry or the transport", 0, 1, cmdUndo},
		"redo":     {"redo [n]", "make again the last n (1) edits undo took, the last taken first, until an edit is made, which drops them", 0, 1, cmdRedo},

		"play": {"play <name|sound> [vol]", "audition document state, falling back to the registry: a sound's canonical take, middle C on a voice, or a pattern alone, once through at the transport's tempo and key while the transport waits for it (a dirty pattern auto-applies; hear stop ends it); a recording's file, any rip opens, plays from its start as hear plays it, at vol for a level", 1, 2, cmdPlay},
		"hit":  {"hit kick|snare|hihat|clap [vol]", "audition a drum", 1, 2, cmdHit},
		"note": {"note <midi> [vel] [steps] [voice]", "tonal audition via the melody slot (needs music running); a dirty voice auto-applies", 1, 4, cmdNote},
		"slot": {"slot <0|1|2|3> <pattern|-> [fade_ms] [q]", "assign a pattern (0 rhythm, 1 melody, 2 fill, 3 bass); dirty patterns auto-apply; - = silence", 2, 4, cmdSlot},

		"music":    {"music start|stop|reset", "transport control", 1, 1, cmdMusic},
		"bpm":      {"bpm <n>", "tempo, beat-quantized", 1, 1, cmdBPM},
		"meter":    {"meter [n/d]", "the bar the transport counts, n beats of a 1/d note, 4/4 to start: a step stays a sixteenth and the tempo counts quarters, so 3/4 and 6/8 are 12 steps and 3/8 six; set while the music runs, it starts on the next bar line; a rip, a song and load <file.mid> set it; bare shows it, with the tempo in the beat the meter is felt in when that is not the quarter (a 3/8 at 73 is eighth 147, a 6/8 at 140 dotted quarter 93)", 0, 1, cmdMeter},
		"swing":    {"swing <f>", "shuffle 0..0.5", 1, 1, cmdSwing},
		"tuning":   {"tuning [cents]", "the cents the transport plays off A440, a semitone either way: a rip sets the recording's, a song its own; bare shows it", 0, 1, cmdTuning},
		"fill":     {"fill on|off", "slot-2 phrase auto-fill; stapes starts with it off", 1, 1, cmdFill},
		"binaural": {"binaural [<carrier> <beat> <level> | off]", "lay a binaural bed under the music, or take it away: a tone in each ear, the left at carrier less half beat and the right at carrier plus half, in Hz (a carrier of 60 to 1000, a beat up to 40), each at level of full scale (over 0, to 1), which headphones give as a beat; it sounds while the music plays, fading in with it and to a new level and gliding to a new carrier or beat, and is in no render, song file, export or corpus; bare shows it", 0, 3, cmdBinaural},
		"key":      {"key <root> <scale> [deg...]", "harmony: MIDI root, scale name, chord degrees", 2, -1, cmdKey},
		"mute":     {"mute music|sfx|all|none | mute slot <0-3> on|off | mute track <0-3> <n> on|off", "absolute channel mute state, or one slot's, or one track's of the pattern a slot plays, dropped when the slot changes pattern (it plays on in time)", 1, 4, cmdMute},
		"solo":     {"solo track <0-3> <n> on|off", "sound a slot's soloed tracks alone, its pattern playing on in time; dropped when the slot changes pattern", 4, 4, cmdSolo},
		"vol":      {"vol <f>", "sfx volume 0..1; music keeps its own level", 1, 1, cmdVol},
		"wait":     {"wait <ms>", "sleep (scripted audition pacing)", 1, 1, cmdWait},
	}
}

// cmdRun runs a script in the session in hand, as -s does from the start, so a
// recipe of verbs is one word in the REPL or the TUI's command line
func cmdRun(s *Session, a []string) error {
	switch {
	case soundExt(a[0]) == ".toml":
		return fmt.Errorf("%s: a document; load or merge it", a[0])
	case isSound(a[0]):
		return fmt.Errorf("%s: a recording; rip <file> <name> hears it", a[0])
	case isMIDI(a[0]):
		return fmt.Errorf("%s: a score; load <file.mid> [name] reads it as patterns and a song, rip <file.mid> <name> as a rip", a[0])
	}
	return RunScriptFile(s, s.path(a[0]))
}

// RunScriptFile runs the script at path as RunScript does, the script's relative
// paths read from its own directory while it runs, a nested run from its own.
func RunScriptFile(s *Session, path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	abs, err := filepath.Abs(path)
	if err != nil {
		return err
	}
	prev := s.base
	s.base = filepath.Dir(abs)
	defer func() { s.base = prev }()
	return RunScript(s, f)
}

// Execute runs one line. '#' starts a comment; a leading '-' tolerates
// failure, '!' requires it — the test harness needs both directions.
func Execute(s *Session, raw string) error {
	_, end := scanArgs(raw)
	line := strings.TrimSpace(raw[:end])
	if line == "" {
		return nil
	}
	tolerate, mustFail := false, false
	switch line[0] {
	case '-':
		tolerate, line = true, strings.TrimSpace(line[1:])
	case '!':
		mustFail, line = true, strings.TrimSpace(line[1:])
	}
	if line == "" {
		return nil
	}

	s.beginLine(strings.Fields(line)[0])
	err := dispatch(s, line)
	s.endLine()
	switch {
	case errors.Is(err, ErrQuit):
		return err
	case mustFail && err == nil:
		return fmt.Errorf("expected failure: %s", line)
	case mustFail:
		fmt.Fprintf(s.out, "expected error: %v\n", err)
		return nil
	case tolerate && err != nil:
		fmt.Fprintf(s.out, "ignored: %v\n", err)
		return nil
	}
	return err
}

// RunScript runs lines until the end or a quit, strict: any outcome the line did
// not ask for with - or ! aborts with its line number, since an unprefixed failure
// in a script is a bug in the script or the editor.
func RunScript(s *Session, in io.Reader) error {
	sc := bufio.NewScanner(in)
	sc.Buffer(make([]byte, 0, 64*1024), 1<<20)
	ln := 0
	for sc.Scan() {
		ln++
		if err := s.stopped(); err != nil {
			return stoppedAs("run", err, fmt.Sprintf("line %d and after not run, the lines before it stand", ln))
		}
		err := Execute(s, sc.Text())
		if errors.Is(err, ErrQuit) {
			return nil
		}
		if err != nil {
			return fmt.Errorf("line %d: %w", ln, err)
		}
	}
	return sc.Err()
}

func dispatch(s *Session, line string) error {
	fields := splitArgs(line)
	if len(fields) == 0 {
		return nil
	}
	c, ok := commands[fields[0]]
	if !ok {
		return fmt.Errorf("unknown command %q (try help)", fields[0])
	}
	args := fields[1:]
	if len(args) < c.min || (c.max >= 0 && len(args) > c.max) {
		return fmt.Errorf("usage: %s", c.usage)
	}
	return c.fn(s, args)
}

// splitArgs splits a line on blanks, an argument that opens with a double quote
// running to the closing one, so a path with a space or a '#' can be named; the
// quotes go, and two inside an argument's are a quote of its own
func splitArgs(line string) []string {
	out, _ := scanArgs(line)
	return out
}

// scanArgs is splitArgs' arguments, and where the line's comment starts: the
// first '#' outside an argument's quotes, the line's length for none
func scanArgs(line string) (out []string, end int) {
	var cur strings.Builder
	in, open := false, false
	flush := func() {
		if open {
			out = append(out, cur.String())
			cur.Reset()
			open = false
		}
	}
	for i := 0; i < len(line); i++ {
		switch c := line[i]; {
		case c == '"' && in && i+1 < len(line) && line[i+1] == '"':
			cur.WriteByte('"')
			i++
		case c == '"' && (in || !open):
			in, open = !in, true
		case !in && c == '#':
			flush()
			return out, i
		case !in && (c == ' ' || c == '\t' || c == '\r' || c == '\n'):
			flush()
		default:
			cur.WriteByte(c) // a rune's later bytes are never a quote, a blank or a '#'
			open = true
		}
	}
	flush()
	return out, len(line)
}

// keyHelp is one line of the TUI's key reference: the keys and what they do
type keyHelp struct{ keys, what string }

// helpSection is the key reference of one screen; ? shows the one the keys are
// in and the keys that work everywhere, `help keys` all of them
type helpSection struct {
	title string
	lines []keyHelp
}

var (
	helpList = helpSection{"list", []keyHelp{
		{"↑ ↓ PgUp PgDn", "move; Home End the ends; / or ^F finds the next name containing a term"},
		{"← →", "the list before, after: patterns, sounds, voices, files"},
		{"space", "hear the row: a pattern alone, once through, while the mix waits for it; a song, which takes the slots, the tempo and the key; again stops either. A sound, middle C on a voice, as edited; a pattern's edit is applied first"},
		{"enter", "the row's main thing, said on the line above the keys: a pattern into the mix, in its slot, or out of it; into a sound's or a voice's fields, which stand beside the list; a song's patterns, shown under it or folded away"},
		{"0-3", "put the pattern in that slot, from the next bar line where the mix plays, which starts where it does not; or take it out, at once"},
		{"m s", "mute the slot the pattern plays in, or let it sound / solo it, the other slots muted, and back as they were"},
		{"x", "into the mix, which has the width under 80 columns: its slots and tracks to mute, solo and open, the whole of it to stop and start"},
		{"e", "write: a pattern as its grid, in the list's place; a sound in its fields"},
		{"n", "new: a pattern opens as its grid, empty, in the mix in a free slot, or with none in slot 2; a sound in its fields"},
		{"f", "into the row's fields, beside the list; esc back"},
		{"*, a v r", "an edit not applied: in the document, and not in what sounds. Apply it / validate it / revert it to what was applied last"},
		{"^Z ^Y", "undo the last edit / redo the last one undone, until an edit is made"},
		{"^D w", "duplicate under a name asked for, the next free one offered, the keys then in the copy's fields / write one to a file"},
		{"+ / del del", "mix into another, = as + / delete, on the second press"},
		{"p", "a new pattern of the tracks yanked in the grid"},
	}}
	helpMix = helpSection{"the mix", []keyHelp{
		{"↑ ↓", "a slot or one of its tracks; PgUp PgDn a slot, 0-3 to that one, Home End the ends"},
		{"space", "stop the whole mix, or start it"},
		{"enter", "open the slot's pattern to edit, on the track the cursor is on; in an empty slot make a new one"},
		{"m s", "mute the slot, or on a track's row the track, or let it sound / solo it, and back"},
		{"r", "start over from bar 1"},
		{"del", "take the pattern out of the slot, at once; it stays in the list; under a song, which fills the slots, space first"},
		{"esc x", "back to the list, on the slot's pattern"},
	}}
	helpFields = helpSection{"fields", []keyHelp{
		{"↑ ↓ PgUp PgDn", "move; Home End the ends"},
		{"← →", "fold, unfold; H L all"},
		{"enter", "edit the value on the line; fold or unfold a table or a list; add the first to an empty list"},
		{"a", "add one to the list the cursor is on or in"},
		{"del", "delete the list's entry the cursor is on, a track or a layer on the second press; :unset clears a value"},
		{"space", "hear the entry as edited, a pattern's edit applied first"},
		{"^Z ^Y", "undo the last edit / redo the last one undone, until an edit is made"},
		{"esc", "back to the list"},
	}}
	helpEditor = helpSection{"pattern", []keyHelp{
		{"space", "hear it, and change no note: in the mix, with the mix, an edit applied first, and again stops the mix; out of it, alone"},
		{"^Z ^Y", "undo the last edit / redo the last one undone, until an edit is made"},
		{"esc", "back a level, the keyboard to the grid and the grid to the list; the pattern stays, ^S saves it"},
	}}
	helpNames = helpSection{"the parts, by name", []keyHelp{
		{"pattern", "what a slot plays: its tracks over its steps, named on the top line"},
		{"track", "a row of the pattern, one voice, counted from 0 as a command's path counts it: track 2 is new_1.track.2"},
		{"track's name", "the start of a row, the number and the voice; ← on the first step goes there, and del there deletes the track"},
		{"step", "a column, a sixteenth note; the ruler numbers the bars and dots the beats, counted from 1 as music is"},
		{"hit, note", "what a step of a drum's track holds, and of a voice's"},
		{"take", "notes played on the keyboard while recording, written in as a new track"},
		{"mix", "the four slots playing together, under the pattern"},
		{"slot", "one place in the mix, 0 to 3, named for the part it plays: rhythm, melody, fill, bass"},
	}}
	helpKeys = helpSection{"keyboard", []keyHelp{
		{"enter", "record a take over the pattern's length, played in its slot, which is lent for the take where the mix does not play it, or against the song that plays; again writes it in, a track a voice"},
		{"z s x … m", "play the first octave from C, q 2 w … u the second; a note starts the mix where it stands stopped, as it sounds through it"},
		{"i 9 o 0 p", "the third's C to E; , l . ; / the second's again"},
		{"• ●", "a note of the key, its root"},
		{"↑ ↓", "previous, next voice"},
		{"← → { }", "octave"},
		{"- = +", "velocity"},
		{"[ ]", "note length"},
		{"\\", "the pattern's length: 1, 2 or 4 bars"},
		{"del", "drop the take's last note while one is recorded; Backspace does the same"},
	}}
	helpGrid = helpSection{"grid", []keyHelp{
		{"enter", "place a note or a hit at the cursor, or remove what starts there, a chord whole; the line above the keys says which"},
		{"← →", "step; H L a beat, PgUp PgDn a bar, Home End the ends; ← on the first step goes to the track's name, → back"},
		{"↑ ↓", "track; in the roll, pitch (PgUp PgDn an octave)"},
		{"i", "the keyboard, under the grid where both fit: the letters are notes and enter records a take; esc puts it away"},
		{"del", "remove the note or the hit at the cursor, one held through it too. On the track's name, or a step with none, delete the track, and in a pattern with no track the pattern, out of its slot too, each on the second press; Backspace does the same"},
		{"E4 C# c", "a note's name: whole, without its octave, or a sharp as its letter small, as its room allows; a track that follows the chord shows degrees"},
		{"E4+ * ~ ×", "a chord, its lowest note named; a note with no room for its name; a track that follows the chord; one that is silent, muted or another soloed"},
		{"- = 1-9 0", "velocity: nudge it; .1 to 1"},
		{"c", "chance: 1, .75, .5, .25"},
		{"[ ] , . { }", "a note's length, its pitch a degree down or up, an octave"},
		{"t T", "the next voice of the family, drums or tonal; the other family's first: from a drum to a voice with notes, and back"},
		{"f", "follow the chord"},
		{"m", "mute the track in the slot the pattern plays in, or let it sound"},
		{"a / ^D", "add a track of the voice in hand / duplicate the track, the cursor on the copy"},
		{"J K", "move the track down, up, the cursor with it: a build-up brings the tracks in in this order"},
		{"y Y / p", "yank the track, add it to the yank or take it out / paste the yank into this pattern"},
		{"s", "steps: the pattern's length; a shorter one deletes the notes past its end"},
		{"r", "piano roll of a tonal track, and back; # and b mark a note off the key's own pitch"},
	}}
	helpGlobal = helpSection{"everywhere", []keyHelp{
		{"tab", "the other place: Synth, where patterns, sounds and voices are written and mixed, and Rip, where a recording becomes patterns"},
		{"esc", "back a level; while a verb runs, asks to stop it where it can stop, and enter stops it at its next step"},
		{"< >", "tempo down, up by 5 bpm, but in Rip, where they are what is heard's speed; :bpm 96 sets one"},
		{":", "the command line, the log over it; it stays open, line after line, until esc, and PgUp PgDn move the log; help lists the commands; while a verb runs, the log alone, until : or esc"},
		{"^O", "the files, Synth's last list: load or merge a document, merge a MIDI file, rip a recording or a score, run a script, save a document into a directory"},
		{"? / ^Q", "these keys, ↑ ↓ PgUp PgDn moving through them / quit, as ^C does"},
		{"^S", "save what is unsaved, the patterns and the sounds; the tempo and what the slots play are not kept, and a script run brings them back"},
		{"on a line", "enter takes it, esc leaves it; ^U clears it, ^W takes the word before the cursor, ^K all after it; ← →, Home End or ^A ^E move in it"},
		{"h j k l g G", "the arrows, Home and End, wherever those move; backspace is del, wherever that deletes"},
	}}
	helpRips = helpSection{"rips", []keyHelp{
		{"← →", "move along the row of rips, the rip under it the cursor's; Home End the ends, the last the plus"},
		{"cut.mp3", "a recording opened to be heard, with no rip of it: enter goes into it, 0 asks for its rip, del closes it"},
		{"●", "a rip of this session: what it heard is in hand, for its keys to work on. Of an earlier session's the patterns and the song stay, and enter brings it back whole where its record was kept"},
		{"enter", "go into the rip: what it heard, on its bars; on the plus, to the files, to pick a recording or a score"},
		{"space", "play the rip from its start, a recording as it is and a score as its song, or its notes until it has one; again stops it"},
		{"^O", "the files, in Synth: enter on a recording there opens it here, r asks for its rip"},
	}}
	helpHear = helpSection{"hear", []keyHelp{
		{"space", "play, and again stop where it is and go on from there: what was heard last, and before any the recording, or a score's song or its notes; the right end of the title says which, and how"},
		{"r n s", "hear the recording, the notes, the song: as another sounds, at the moment that one had reached. The cursor is the sound's place, and what sounds is lit"},
		{"b { }", "hear the recording with the last of the others beside it / more of the recording, more of the other"},
		{"← →", "move, the sound with it: a cell; [ ] a bar, PgUp PgDn a screen, Home End the ends"},
		{"a", "hear again from where the last hearing began"},
		{"< >", "slower, faster: 1/8, 1/4, 1/2 of its speed and its own, every pitch kept"},
		{"= - w", "zoom in, + as =, or out: a cell from the whole on one screen, over bars, a beat and a step, down to some 2 ms / the whole, and back; the wheel zooms about the pointer"},
		{"i o", "choose a stretch: it begins at the cursor / ends there, or a drag of the mouse; esc drops it"},
		{"u", "loop the stretch chosen, or with none what is in view; again play on"},
		{", .", "quieter, louder by 3 dB"},
		{"z", "the sound's row as its bands, high over low, as dark as each is loud, a lane a band; again as its wave"},
		{"Z", "hear the band the keys are on alone, ●, another with those heard, and on one of them the whole again; the title says from where to where"},
		{"( )", "in the lanes of the lines or the bars, to the line's note or the drum's hit before, after"},
		{"v", "choose the note or the hit under the cursor, beside any chosen; again, or esc, lets it go. A click chooses one, with ctrl beside the others"},
		{"mouse", "a click puts the cursor there, the sound with it, on a row's name opens or closes it; in Rip alone, so shift selects text there"},
		{"m S", "in the lanes of the lines or the bars, mute the line or the drum, × beside it, or hear it alone, ●, with any other solo; it holds in the notes and in the song"},
		{"J K", "the line's level, down or up by 3 dB"},
		{"T", "the sound the line's notes play on, asked for on the line: a recorded instrument of the root's sampled/, a voice, heard for the voice the rip has for it; own is its player's"},
		{"N", "lay the notes a file gives on the recording, asked for on the line: a .mid, a .jams, a label's .json, or text as notes prints it; they are heard and drawn as a rip's are"},
		{"e", "go to the other rip of the recording, or a file's notes of it, and back, at the moment and with the sound that is heard; of more, to the next"},
		{"d", "draw what differs from it, then from the next, then nothing: missing notes dotted and hits as ○, extra ones in a double line, moved, of another length or another player's lit; the row beside counts them, and opened ( ) go through them"},
	}}
	helpSaid = helpSection{"marks", []keyHelp{
		{"!", "mark the notes and hits chosen, the stretch chosen, or both; with neither, the note under the cursor, or as it plays what was just heard; then a key names the kind of fault, enter none, and the line takes words, @ and a line's name before them where the mark is about one"},
		{"marks", "the row of what was marked: enter opens it, ( ) go from mark to mark, u loops the one under the cursor with what is around it, enter changes its kind and words, del takes it away"},
		{"W", "words on the whole of what is shown"},
	}}
	helpReview = helpSection{"a cut of a set", []keyHelp{
		{"1 2 3", "hear that sound of the cut, at the moment the one before had reached; e the next of them. The notes shown are the sound's own where it has any"},
		{"y x c s f", "the answers, by what each means: good, not right, cannot tell, the same, another; 7 8 9 more of a kind. One goes on to the next cut with none, or asks for words first where it wants them; again takes it back"},
		{"H L", "the cut before, the next, heard at once"},
		{"n b", "the notes shown as stapes plays them, or beside the first sound; { } more of the one, of the other"},
		{"A", "answer the set's next question; with each answered, words on the whole set"},
		{"D", "say the set is done"},
		{"del", "close the set; what was said of it is in its folder, written as it was said, and it opens again where it was left"},
	}}
	helpPlain = helpSection{"a recording with no rip, or a file's notes on one", []keyHelp{
		{"0", "ask on the line for its rip: " + ripSpec},
		{"del", "close it"},
		{"esc", "back to the row of rips"},
	}}
	helpRip = helpSection{"rip", []keyHelp{
		{"↑ ↓", "a row of the stack: the sound, the grid, each decoder's stage that did something, the lines, the bars, the patterns, the song; in an opened row a lane of its"},
		{"enter", "open the row into its lanes, the keys in them: the sound's level, what a stage did, the lines, the bars' notes and hits; on patterns the cursor's bar's pattern in Synth, on song the song in Synth's list"},
		{"t", "turn every row between what it holds of the whole rip and at the cursor"},
		{"?", "a row that ends in ? and its bars is a span the rip is unsure of: lines, who plays some notes; grid, where the beat falls"},
		{"^Z ^Y", "undo the last edit made in either place, a pass or a rip again among them, the rip then as it was with the patterns it wrote; make it again. Of a rip brought back, its earlier passes and corrections are past undo"},
		{"y", "help the cursor's row's ?, the recording heard from the bar before: on the lines, name on the line who plays the notes of no sure player; on the grid, b taps each beat, space plays it again, enter gives the taps to pass, esc drops them"},
		{"G", "while live hears a rip, follow its newest frozen bar again, or in the sound's row the sound heard last; any other move leaves the cursor where it is put"},
		{"1 2", "rip it again at half, at double the tempo"},
		{"3 4 5", "rip it again at a tempo, in a meter, under a lead rule asked for"},
		{"6", "rip it again with the drums off, or on"},
		{"0", "rip it again under the name and words on the line, its own there to change: " + ripSpec + "; after a restart, the recording its song or its record names"},
		{"", "each that rips, fits or searches asks on the line, and enter starts it; a rip again comes in the rip's place, which stands until the new one does"},
		{"c p", "compress the rip into a song / play the song from its start"},
		{"f F", "fit the voices to the recording / refine the song"},
		{"x", "export the song, or the notes of a rip with none, to a file asked for"},
		{"esc", "out of a row's lanes, then back to the row of rips; tab is Synth, its list on the rip's patterns after a rip"},
	}}
	helpFiles = helpSection{"files", []keyHelp{
		{"↑ ↓ PgUp PgDn", "move; Home End the ends"},
		{"enter", "open the directory; open a recording in Rip, to hear it; load the document (sounds or patterns by its tables); run a script; open the set of cuts a review.json names; on a MIDI file, ask on the line for its rip"},
		{"space", "play a recording here, and again stop it; a coded one, an .mp3 or a video's sound, through ffmpeg"},
		{"r", "ask on the line for the rip of a recording or a MIDI file: " + ripSpec + ", a refusal said over the line, which stays open"},
		{"bksp / /", "up a directory / find the next name containing a term"},
		{"m", "merge the document onto the one in hand instead; a MIDI file's patterns and song, under a name asked for"},
		{"N", "lay the notes of a .mid, a .jams, a .json label or a .txt transcript on the recording Rip shows"},
		{"s S", "save the patterns, the sounds into this directory under a name asked for"},
		{"← →", "the list before, after: the voices, the patterns"},
		{"^Z", "undo a load or a merge"},
	}}
)

// helpFor is the key reference of where the keys are: Synth's list, the pattern
// in hand with its grid or its keyboard, or Rip's list or the rip open in it
func (a *tuiApp) helpFor() []helpSection {
	switch {
	case a.inFiles():
		return []helpSection{helpFiles}
	case a.view == viewRip && !a.ripOpen:
		return []helpSection{helpRips}
	case a.view == viewRip && a.shown() != nil && a.cutShown() >= 0:
		return []helpSection{a.reviewHelp(), helpReview, helpSaid, helpHear}
	case a.view == viewRip && a.shown() != nil && (a.shown().plain || a.shown().given != nil):
		return []helpSection{helpHear, helpSaid, helpPlain}
	case a.view == viewRip:
		return []helpSection{helpHear, helpSaid, helpRip}
	case a.focus == focusFields:
		return []helpSection{helpFields}
	case a.focus == focusMix && a.view == viewList:
		return []helpSection{helpMix, helpNames}
	case a.view != viewEdit || a.ed == nil:
		return []helpSection{helpList}
	case a.focus == focusKeys:
		return []helpSection{helpKeys, helpEditor, helpNames}
	}
	return []helpSection{helpGrid, helpEditor, helpNames}
}

func cmdHelp(s *Session, a []string) error {
	if len(a) == 1 && a[0] == "keys" {
		for _, sec := range []helpSection{helpList, helpMix, helpFields, helpGrid, helpEditor, helpKeys, helpNames, helpFiles, helpRips, helpHear, helpSaid, helpReview, helpPlain, helpRip, helpGlobal} {
			fmt.Fprintln(s.out, sec.title)
			for _, l := range sec.lines {
				fmt.Fprintf(s.out, "  %-14s %s\n", l.keys, l.what)
			}
		}
		return nil
	}
	if len(a) == 1 {
		c, ok := commands[a[0]]
		if !ok {
			return fmt.Errorf("unknown command %q", a[0])
		}
		fmt.Fprintf(s.out, "%s\n  %s\n", c.usage, c.help)
		return nil
	}
	fmt.Fprintln(s.out, "prefix '-' tolerates failure, '!' requires it; '#' comments; quote a path with a space")
	for _, k := range slices.Sorted(maps.Keys(commands)) {
		fmt.Fprintf(s.out, "  %-40s %s\n", commands[k].usage, commands[k].help)
	}
	return nil
}

// The kinds a document entry is of, in the order Synth's lists stand
const (
	kindPattern = iota
	kindSound
	kindVoice
	kindCount
)

var kindWords = [kindCount]string{"pattern", "sound", "voice"}

func kindWord(kind int) string { return kindWords[kind] }

func kindArg(s string) (int, error) {
	if i := slices.Index(kindWords[:], s); i >= 0 {
		return i, nil
	}
	return 0, fmt.Errorf("want sound|pattern|voice, got %q", s)
}
