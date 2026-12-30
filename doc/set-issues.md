# Faults found in the sets' own files

The rip's models train on public sets of recordings (the [credits](../CREDITS.md) name each, its version and its
page). This is every fault found in a set's own files while it was prepared, written down for the set's publishers
and for anyone else who uses it: the files, the count, how it was measured and the day, so that each can be checked
against the set's archive and mended at its source.

- Only a set's own files are described, as its archive unpacks. Nothing here is a fault of this repository's tools.
- **Found wrong** is something a publisher could mend. **Worth knowing** is no fault, but a user of the set would
  want it said.
- The tools that measured the sets of November are in [`tool/rip-lab`](../tool/rip-lab/README.md): `datasets/wavscan.py`
  for formats, levels and clipping, `datasets/vocalsing.py` for how VocalSet is sung, `labels/guitar.py` for GuitarSet's
  notes, `audit/stringrise.py` for where a string rises against its note's start. Those of December were read by checks
  of their own, which each entry names in a line.
- Each entry says how it was measured, in a line. A hash is a SHA-256 of a whole file. A level is in dB of full scale,
  the largest sample of a file against the largest a 16-bit file can hold.
- Every entry was measured on the day it gives, in November and December 2026, on the files alone; none is taken from an
  earlier reading. An entry is added when a fault is found, and a count taken on a part of a set says so.
- What was read and found right, and what was not read yet, closes the page, so that no check is run twice.
- Three readings come back below. An **onset curve** is the rise of a recording's log spectrum, summed over its bins, in
  windows of 1,024 samples every 256 (2,048 every 512 for MusicNet). A MIDI file's **lag** is the shift, within 2 s, at
  which its note starts meet the most of that curve, and it **stands out** by how far that shift's score lies over the
  others' median, in their own spread. A note's key is **heard** where its first eight harmonics hold more than those of
  the keys a semitone either side, from 30 to 150 ms into the note.

## Before you use a set

**Read three places before a set, or a new part of one, trains or measures anything:** its row here, its own section
below, and "Not read yet" at the end. A row says what the labels are known to be good for. What a row does not promise
has either failed or was never read, and neither is a yes. A check of some takes, an ear on two excerpts or a figure
averaged over a stretch does not answer an entry about single notes: MusicNet's quartets passed an ear and a reading
by stretches, and failed note by note.

| Set | Its labels are good for | Leave out, or mend first | Do not use for |
|---|---|---|---|
| VocalSet | which notes are sung, from the sheets of its exercises and its three songs, where the voice keeps to them | `male9`'s long tones, an octave under the sheet; 29 of the songs and scales sung half between two keys | the time of a note without an alignment of your own: the set has none |
| GuitarSet | starts, ends and keys, close to exact, on the microphone and on each string's own pickup | on a string's pickup what the other strings leave there; the fourteen takes with the most muted chords, named below; short muted strokes and some ends elsewhere; 2 to 3 notes in a hundred are missing | proof that an unlabeled note is not played |
| NSynth | single notes, by name | of the training split's 289,205 recordings the 15,965 an octave or two off, or with the octave below beside them; 1,061 half a semitone or more off, and 3,015 that may be; 1,305 silent within 0.15 s; some 7,800 more with nothing at their key, silence first, or another key sounding with theirs; `bass_synthetic_102`, `_012` and `_125`; what lies over a real bass's or guitar's last fret; **a note's start and end from its sound, not from the file: 13 in 100 begin 17 ms and more into it, and a third die before the key is let go** | instruments held out, unless their doubles under other names are held out too |
| E-GMD | hits, once a take's lag is off | eleven pads that are not the drum their key names, all the toms of `Custom3` among them; seven silent recordings; the first hit where it falls before the recording; strokes too soft to hear, 4 in 100, one in five of the closed hat's on the bow; quick hits the sound does not show, 13 in 100 of the snare's and 11 of the kick's | a split by kit: every test kit plays in training |
| **MusicNet** | which keys sound in the solo piano | `2204`, `2382`, and the stretches named | **the time of any note by the set's own labels, in training or in measuring; its string quartets by them at all.** MusicNetEM's labels, below, hold for them |
| MusicNetEM | starts and keys, to about 58 ms, of MusicNet's 15 Musopen string quartets, bowed and plucked, of a cello with piano and of a violin with piano (`2330`, `2501`, `2502`, `2570` to `2573`), of a clarinet with a cello and a piano (`2318` to `2320`) and of clarinets, horns and bassoons in pairs (`2415`, `2417`; a horn's starts only 56 % within 58 ms); starts, keys and ends of a violin alone, and, its broken chords mended, of a cello alone (`2217` to `2222`, `2293` to `2298`); starts and keys of the solo piano, 129 recordings | `1933` from 90 to 100 and from 250 to 260 s; a key written for two players at one start, and one still written as it is struck again; the double notes of `2186`; short notes beside a longer one that nothing bears out; in training, what it holds of MusicNet's ten test recordings | the end of a note among several players, or of a piano's closer than 0.2 s; the four of a violin with a harpsichord (`2282` to `2285`); which of two violins plays; loudness; a strike to a frame |
| Guitar-TECHS | starts and keys once mended; ends in 83 % | touches, lifts, brushed and muted strings written as notes; slides fret by fret; three takes moved; 142 late starts, most in player 2's chords; notes missing from its chords, and the stub of a strike; player 2's pinched harmonics | bends; velocities between takes |
| GOAT | the unaligned MIDI and the text tablature, which agree: keys, strings, and starts once the take's click is laid on the sound | items 62 and 110; item 96 from 68 s on; muted strokes; the chords the player strikes otherwise than written | the finely aligned MIDI, whose notes lie on whatever strike a search found; velocities |
| MAESTRO | starts, keys, velocities and pedal, exact | nothing | the end of a note's sound, without its pedal |
| ChoraleBricks | starts, ends and keys | three notes of one trombone; `VulpiusChris-03_bar` whole | nothing known |
| KRAISLER | starts and keys of the violin and the piano | cut 12 whole; the run at 53 s of cut 08; the chords of three and four named below; the ends that stand while the bow still holds | the upper note of an octave, which cannot be told; the piano of cut 02 without its shift |
| Expressive Solo Violin | starts, ends and keys of the eight exaggerated takes, 12 ms taken off; the eight normal ones once their keys are laid in | `06_normal`; ten short stretches of the normal takes; 68 places more, 73 s, where a note is missing, two stand under one label, or a stroke falls inside one | the nine flat takes and excerpt 08, which have no notes; loudness |
| Annotated Hardanger Fiddle | starts, ends and keys of the 60 takes of `P`, the eight usual takes of `S1` and `S2`, and `Baggen_dry` | `Baggen.wav`; the students' remastered copies, which are their takes again | the students' takes in the four moods, which have no notes; a key where the music plays between two; loudness |
| Virtuoso Strings | the starts of 110 takes, a player at a time, close to exact | keys and ends: its tables hold starts alone; the trio, which plays chords under one start; the cello of `Q-JH-VN1-SP-1` | counting its takes as so much music: three excerpts of a minute or two and one movement, over and over |
| CCOM-HuQin | the times of notes in its 57 excerpts; starts and keys to 58 ms in the 28 lively ones | the 29 slow excerpts, whose notes slide; in the others the notes that do; 7 in 10 of its single clips, which hold more than one stroke, slide, or are cut at their start | one key a note where the music slides; the key of a single clip, which no file states |
| MOSA: its violins | keys and starts, once mended as below | six takes whole; the 109 stretches its aligner filled in, most at a take's end; 1 key in 36, where the take's table differs from nearly every other take's of the page | ends as they stand; counting its takes as so much music: fourteen pages, over and over; loudness |
| Children's Song Dataset | keys, but for 7 in 1,000; starts where the voice comes in, 84 to 90 of 100 within 58 ms; ends, which hold the last consonant | 146 stretches, 38 s, where the key is neither clear nor held, or two keys stand under one label | more than one singer: it has one |
| **RWC** | **47 of its 328 tracks as they are mended: 41 right in every line, nearly all piano alone, and `C012`, `C041`, `J007`, `J008`, `J010` and `J014`, their starts moved note by note; no part as shipped** | the whole section below; `C041` from 122.5 to 125.4 s, `J007` from 110 to 170 s | any other track, until its lines are read note by note |
| JazzSAMBA: its first part | the drums and the piano as played, by their MIDI, once the drums' keys are named by their sound and the piano is moved by its lag; bars, by the click's grid | the piano's pedal; one drum stroke in ten | the machine's notes of the bass, the trumpet and the saxophones as a label; the mixture as shipped as a band in time, in 28 of its 50 songs |
| MDB Drums | which drum is struck, in 21 kinds, and when, to a hundredth of a second | `80sRock`: clipped, and its strokes look laid over by one sound | how hard a stroke is, which it does not say; its whole mixes as labeled music, whose other players have no notes |
| Six recorded drum kits: DRSKit, MuldjordKit, Naked Drums, Big Rusty Drums, Swirly Drums, Virtuosity Drums | one stroke at a time: which drum or cymbal, by which way of striking, and which of two is the harder | 238 strokes with a fault; the ways a folder's name hides, both below | how loud one piece is beside another, or one kit beside another; how hard a stroke of Naked Drums is, by its loudness |
| Nine sets of recorded basses: Karoryfer Samples' eight and D. Smolken's Double Bass | the key of a single note, by its file's name, an octave over the sound in six of them | 537 files of 4,483; all of Black And Blue's `btb`; releases, noises, ghost notes and looped bowings | when a note ends, which no set says |
| Irish Tin Whistle | it ships no notes; by a reading of our own keys, starts and ends of 283 notes, one player on two whistles | its cuts and taps, 20 to 50 ms, too short to place; every take lies off A440, by -4 to +36 cents: bring it there first | loudness; ornaments as notes; a person whistling, which it does not sound like |
| VCSL | the pitch class in a file's name | 21 files that hold the end of a note alone | the octave in a name: each of the 206 sounds an octave over it; loudness, of which it has one |
| The instrument sounds of RWC | how many notes a file holds, its instrument, its loudness and its way of playing | 20 of the pan flute's notes, and the 14 files of trills, flutters and slides, which were not read; every note lies up to 50 cents off its key, a pan flute's beginning up to 60 cents under where it settles: bring what is played there first | its table's range as a key, for the soprano and the tenor recorder; a tuning |
| vocadito | nothing is on record | | a figure that rests on it alone |

## VocalSet v1.2

20 singers, 3,613 recordings under `data_by_singer/`, 8.79 hours, every one 44.1 kHz mono 16-bit.

Found wrong, 15 November 2026:

- **`male9` sings the third of the long tones an octave under the sheet** (found 22 December 2026): F4 where the
  exercise has F5, in `long_tones/forte/m9_long_forte_{a,i,o}`, `messa/m9_long_messa_{a,i,o}` and
  `pp/m9_long_pp_{a,e}`. The odd multiples of F4 stand 56 to 73 dB over the floor beside them. No other singer's do.
- **Three recordings are held twice, byte for byte**, the second under a name that ends `(1)`; all three are
  female2's. By one hash a file: 3,613 files, 3,610 distinct.
  - `female2/scales/straight/f2_scales_straight_u(1).wav` is `f2_scales_straight_u.wav`
  - `female2/scales/slow_piano/f2_scales_f_slow_piano_u(1).wav` is `f2_scales_f_slow_piano_u.wav`
  - `female2/scales/vibrato/f2_scales_vibrato_a(1).wav` is `f2_scales_vibrato_a.wav`
- **File names that break the set's own pattern** (`<f or m><number>_<exercise>_..._<vowel>.wav`), by reading each
  name against the folders it lies in:
  - 33 names do not start with their singer: 13 of male10, 10 of female4, 4 of female2, 2 of male3, 2 of male8, 1 of
    female3, 1 of female9. So `female2/arpeggios/lip_trill/lip_trill_arps.wav`,
    `female4/scales/straight/scales_straight_a.wav`, `male10/scales/fast_piano/scales_c_fast_piano_a.wav`,
    `male3/scales/lip_trill/scales_lip_trill.wav`.
  - One of those starts with another singer: a vibrato excerpt under `male8/excerpts/vibrato/` is named `m9_...`,
    male9's prefix. Whether the name or the folder is wrong, the files do not say.
  - 20 of female2's are spelled `arepggios` (`female2/arpeggios/fast_forte/f2_arepggios_c_fast_forte_a.wav` and its
    like), and 10 of male8's `sow_forte` (`male8/scales/slow_forte/m8_scales_c_sow_forte_a.wav` and its like).
  - One name says another technique than its folder: `female9/arpeggios/fast_forte/arps_fast_piano_c.wav`. female9
    has 11 recordings under fast forte arpeggios and 5 under fast piano arpeggios, where most singers have 10 and 10.
- **Singers differ in how many recordings a technique holds**, most often by a missing half. By a count of the files
  in each folder: the count most singers have, then the singers who differ.
  - arpeggios, belt: 5; female6 has 10. Arpeggios, fast forte: 10; female9 11, male6 8. Arpeggios, fast piano: 10;
    female2 11, female9 5, male3 6, male6 8. Arpeggios, lip trill and vibrato: 5; female2 6 each.
  - scales, fast forte and slow forte: 10; female4 5 each. Scales, fast piano: 10; female3 11, female4 5. Scales,
    slow piano: 10; female2 11, female4 5, female7 11. Scales, lip trill: 5; male3 6. Scales, straight and vibrato: 5;
    female2 6 each. Scales, vocal fry: 5; female2 6, male1 2.
  - long tones, messa: 5; female4 4. Long tones, trill: 5; female4 has none. Excerpts, vibrato: 3; male2 2.
  - female4 has 156 recordings in all, where the others have 178 to 189.
- **Some recordings are very quiet for a 16-bit file, and three are clipped.** By each file's largest sample, and its
  longest run of samples at full scale:
  - 174 recordings peak under -30 dB and 18 under -40 dB, the lowest at -46.6 dB
    (`female1/arpeggios/vocal_fry/f1_arpeggios_vocal_fry_i.wav`); the median peak is -14.7 dB. A file that peaks at
    -40 dB uses about nine of its sixteen bits. The quietest are vocal fry and breathy takes.
  - 50 recordings hold a sample at full scale, and three a run of three or four of them, a clipped peak:
    `female9/arpeggios/slow_forte/f9_arpeggios_f_slow_forte_a.wav`,
    `female1/arpeggios/fast_forte/f1_arpeggios_f_fast_forte_a.wav`,
    `female7/arpeggios/fast_forte/f7_arpeggios_f_fast_forte_a.wav`.
- `test_singers_technique.txt` ends without a newline, so a count of its lines reads 4 for its 5 singers.
- **The set's page says what its files do not** (the page as read on 15 November 2026): "9 male, 11 female", where
  the folders and the set's own `readme-anon.txt` have 11 male and 9 female singers; and "10.1 hours", where
  `data_by_singer/` holds 8.79 hours by its WAV headers.

Worth knowing:

- The set states no notes, no pitch and no loudness beyond a technique's name. Notes for it have to be read from the
  sound by a pitch tracker, and are that tracker's and not the set's. Its sheet (`DataSetVocalises.pdf`, in the
  archive) does give what each take sings: an arpeggio is a bar of seven notes, a scale a bar of seventeen, a
  long-tones take three whole notes, so a label can be checked by its count of notes.
- The sheet lists an "Excerpt of Singer's Choice (ca. 1 minute)" after its three excerpts, each a piece in the
  public domain. The files hold the three alone: 139 recordings under `excerpts/`, 60, 40 and 39 by piece. So no
  recording of the set is a piece a singer chose.
- A trained voice's loud takes are hard for a pitch tracker that measures a period on the whole band. The takes of
  male10 and male1 sung forte or with vibrato hold 0.75 to 0.83 of their energy between 1.5 and 4 kHz, under a
  vibrato of 82 to 146 cents either way at 4 to 5.6 Hz on low notes (by the spectrum of a whole take, and by a pitch
  read under 700 Hz with a second's drift taken out; ten takes, 15 November 2026). A YIN reading of the whole band
  finds a clear period in 0.09 to 0.24 of their loud frames, and in 0.93 to 0.99 once the signal is low-passed at
  700 Hz.
- **Each singer keeps a pitch standard of their own, and two rise as they go on.** The takes are sung with no
  accompaniment. Against the key a take's name gives (C where it gives none), the first note of 2,554 takes of the
  arpeggios, scales and long tones, read by the pitch whose harmonics hold the most of the spectrum: a singer's
  median runs from 63 cents flat (male1) to 56 sharp (male6); female2, female3, female7, female9 and male6 sit 37 to
  56 cents sharp, male1 and male3 38 and 63 flat. female2 and male6 rise through a technique's takes: 12 and 15 of
  theirs begin more than a semitone and a half over the named key
  (`female2/scales/slow_forte/f2_scales_f_slow_forte_o.wav`, named for F, begins 263 cents over it;
  `female2/scales/slow_piano/f2_scales_c_slow_piano_e.wav`, named for C, is sung on D). Within a take the notes
  scatter about that standard: on 20,006 notes of 1,999 takes that are not fast ones, the settled middle of a note
  is within 10 cents of its key in 0.40, within 20 in 0.67, within 30 in 0.82 and within 50 in 0.95. So a take's
  name does not give its key, and a note's key by A440 is not settled for a take sung half a semitone off.
  15 November 2026.
- **A period's measure reads a loud low note an octave over.** Of the 2,978 takes of the arpeggios, scales and long
  tones, 240 hold a note that a YIN reading of the signal under 1.3 kHz puts 9 semitones or more from the key its
  exercise gives it, a whole note long: 233 an octave over and 7 under, 214 of them men's takes, most of them sung
  forte, belted or with vibrato (`male1/arpeggios/belt/m1_arpeggios_belt_i.wav`: the G at 196 Hz, both times it is
  sung). On 287 such notes the second harmonic stands 14 dB over the first (median; 11 to 17 for the middle half)
  and 19 over the third, twice the note's pitch lying from 333 to 1047 Hz; on 2,272 notes of the same takes read
  right it stands 5 dB over the first. Inside 211 of the 287 the measure holds both octaves, a tenth of the frames or
  more each, which no voice sings. A reading by harmonics (the pitch whose first ten harmonics hold the most of the
  spectrum) does little better: it says the octave over for 128 of them and the written octave for 139. The
  exercise says which octave is sung. 15 November 2026.
- **Vibrato reaches 180 cents either way.** By the held notes (0.4 s or more) of 2,518 takes, the middle three
  fifths of each: 56 cents either way at the median take, 81 at three quarters of them, over 100 in a tenth, the
  widest 180, at 5.7 Hz (4.3 to 7.7 for nine notes in ten). Takes named `straight` hold 12 to 16. A quarter of the
  takes hold 80 cents or more, under which a scale's semitone step is hard to find from the pitch alone.
  15 November 2026.

- **Half the takes of the three songs keep to their sheet** (29 December 2026). The archive's sheet has on its second
  page "Caro mio ben", "Dona nobis pacem" and "Row your boat". 407 takes of fifteen singers, 89 of the songs and 318
  scales and broken chords, were laid on what it writes, with the time found from the sound. 76 hold it, 43 of them
  songs; in 294 the voice lies on its written notes for under 80 of 100 moments: slides through fast scales, wide
  vibrato, another key than the sheet's.
  - **Twenty-nine takes are sung 35 to 50 cents off, between two keys,** so that their notes have no key of A440,
    among them `f3_caro_straight` (+40), `f4_dona_straight` (+49), `f4_row_straight` (-46), `m11_caro_straight` (-49),
    `m9_dona_vibrato` (-49). Played 2 to 3 in 100 faster or slower they lie on their keys.
  - **A sung word begins before its pitch and ends behind it.** In those 76 takes 291 consonants and note ends, 228 of
    them in the songs, stand where no note is written, a hiss before the voice comes in or an S or an M after it; a
    listener hears the consonant as the note's beginning.
  - **One written note is sung twice** in 106 places: the voice gives way by 5 dB and more inside it and comes back on
    the same key.

## GuitarSet v1.1.0

360 microphone recordings (`audio/*_mic.wav`), 3.05 hours, every one 44.1 kHz mono 16-bit; 360 JAMS files.

Found wrong, 15 November 2026:

- **Seven notes run past the start of the next note on their own string**, by nothing a float can hold in four and
  by one sample (22.676 microseconds) in three. By each `note_midi` annotation's times and durations, a string at a
  time, counted by two programs written apart.
  - by a sample: `00_BN1-147-Gb_comp.jams` string 4 at 1.4526 s; `00_SS2-88-F_solo.jams` string 0 at 2.7570 s;
    `02_BN2-131-B_comp.jams` string 3 at 2.9636 s
  - by a float's last digit: `00_Funk3-98-A_comp.jams` string 0 at 17.1188 s; `00_Jazz1-130-D_comp.jams` string 3
    at 16.4670 s; `00_Jazz2-110-Bb_solo.jams` string 1 at 26.9983 s; `01_SS1-68-E_comp.jams` string 1 at 24.7513 s

Nothing else: the 360 recordings read, none is held twice (by hash), none is clipped (36 touch full scale, none for
three samples running), and their peaks lie from -24.7 dB to full scale.

Found wrong, 18 November 2026, on the debleeded pickup recordings (`audio/hex/*_hex_cln.wav`, a channel a string)
beside the JAMS files. For each annotated note: where its own string's channel rises most (the 60 ms after over the
60 ms before) within 0.3 s either side of its start and between its neighbors on the string. A rise of 15 dB is
clear; 36,214 of the 62,476 notes have one, and the other 26,262 are not judged. A note starts on a silent string
when the 60 ms after its annotated start lie 20 dB or more under the 60 ms after the rise. By `audit/stringrise.py`,
a row a recording.

- **Two recordings are annotated ahead of their sound.** In `04_BN3-154-E_comp`, 41% of the 119 notes with a clear
  rise start on a silent string and sound over 100 ms later, and its median note rises 153 ms later than the set's
  median note does. Its chords annotated at 13.28, 16.37, 17.75, 19.53 and 20.85 s are heard, and rise on their
  strings by 27 to 40 dB, at 13.41, 16.53, 17.89, 19.67 and 21.00 s. In `04_Jazz1-200-B_comp` it is 18% of 131 and
  93 ms. No other recording is over 5.2%.
- **Over the set, 282 notes with a clear rise (0.8%) start on a silent string and sound over 100 ms later:** 154 in
  players 00 to 03 (of 23,797), 105 in player 04 (of 6,645), 23 in player 05 (of 5,772).
- **By the string's own pickup, note by note** (22 December 2026): of 35,115 notes whose strike could be read, 312 lie
  46 ms or more from it with a clear rise; for 70 the microphone rises at the same place.
- **A note the annotation lacks:** `03_BN3-154-E_comp`, string 5 rises 25 dB at 18.23 s (to -31 dB) and no note
  starts on it within 0.2 s. It is heard as a short high note.
- **A start with no strike:** `01_SS1-68-E_comp`, string 0 at 4.13 s (a note of 1.13 s): the channel's level does
  not rise within 0.12 s either side (+0.3 dB). It is heard as the note before it sounding on.

Worth knowing:

- The set states no velocity for a note.
- A `note_midi` value is a note's pitch as it was played, not a key: 816 of the 62,476 notes sit more than 0.4 of a
  semitone from the nearest key, the furthest at 0.5.
- **The debleeded pickup recordings keep the microphone's clock, not its level** (`audio_hex-pickup_debleeded.zip`, all
  360 read, 8 December 2026). By each file's header and samples:
  - 300 hold as many samples as their microphone recording and 60 hold one fewer (`00_BN1-129-Eb_comp`: 984,505 and
    984,506).
  - Each file is scaled so that its loudest channel touches full scale, so how loud one take was played beside another is
    lost. The six strings summed pass full scale in 292 of them, by up to 7.5 dB.
  - The microphone hears a note a median 1.6 ms after the pickup, by the two onset curves laid on each other.
- **The annotation misses notes** (found 22 December 2026): in 298 recordings, 51,832 notes, 273 are struck and held
  on a string and written nowhere, heard in the string's own pickup and in the microphone (`03_BN3-154-E_solo` at 3.67
  s, key 68), and 85 more that die within 0.15 s. The reading passes a quarter of the notes planted as missing, so
  some 2 to 3 in a hundred are likely missing in all.
- **Muted chords are in no annotation** (27 December 2026): a strum with the strings damped, a beat of the music with
  little or no pitch in it. By the strings' own pickups, a strike on one string and more where the annotation has
  none, 2,812 of them in 264 of the 276 takes read. Most stand in the comping takes in funk: from 20 to 180 a minute
  in the fourteen that hold the most (`01_Funk1-114-Ab_comp` 180, `01_Funk2-119-G_comp` 160). A model that writes a
  note there is counted wrong, and one trained on it learns that a strum may be silence.
- **Three small faults more, found by ear and then asked of every take** (26 December 2026, 276 takes, by the string's
  own pickup and by the microphone, which have to agree): 661 short strokes that sound at a pitch, a string struck and
  damped at once, stand nowhere; 611 notes end while their string rings on at its key, a tenth of a second and more;
  67 are a string the strum only brushed. For 734 more the microphone cannot tell.
- **Few ends come early, and few starts are loose** (22 December 2026): 247 of 39,021 notes (0.6 %) end over 70 ms
  before their string stops where a rest follows, a median 0.29 s; 3.8 % of the starts lie over 35 ms from the
  string's own strike, 0.7 % over 93.

- **Each string by itself** (29 December 2026): the debleeded pickup's six channels of 142 takes by players 00 to 03,
  the 652 with four notes and more, 5.4 hours, 23,527 notes. The annotation holds there as well: two tools together
  doubt 1.1 of 100 keys, 1.2 starts and 0.9 ends.
  - **The other strings are still in it.** A model writes 15 notes beside every 100 of the string's own where the
    string has none: 42 of 100 of those are another string's, heard through this one's pickup, 18 are the string
    itself, just let go. A string's silence in the annotation is no silence in its channel.
  - **A channel's level says nothing beside another take's,** since a file is scaled to its loudest channel.

## NSynth

Counted on 15 November 2026 on the part of the training split then unpacked, 48,635 notes of all 953 instruments
(about a sixth of the split), and on the test split's 4,096. To be taken again on the whole training split.

Found wrong:

- **Notes outside the pitches the set's page gives** ("every pitch of a standard MIDI piano (21-108)"). By the pitch
  in each file's name: 337 of the 48,635 training notes lie outside 21 to 108 (292 under, 45 over; the lowest 9, the
  highest 120), and 36 of the 4,096 test notes (30 under, 6 over; 9 to 119).
- **Notes of two pitches, or of two instruments, that are one file**, byte for byte. By one hash a note: 41 contents
  are held by notes of more than one instrument or pitch, 84 files in all.
  - 9 are one instrument at two pitches, eight a semitone apart and one a tone, so one label of the two is not the
    sound's: `bass_electronic_012-059-025.wav` is `bass_electronic_012-060-025.wav`,
    `guitar_acoustic_013-061-075.wav` is `guitar_acoustic_013-062-075.wav`, `bass_electronic_019-025-025.wav` is
    `bass_electronic_019-027-025.wav`. Read for its pitch (the pitch whose first ten harmonics hold the most of the
    spectrum of a tenth of a second, at five points of the note, octaves aside), the shared sound is the lower
    label's in six of the nine, all `guitar_acoustic` (013 at 61, 85 and 92 twice, 023 at 61, 025 at 58), so the
    note a semitone over is the mislabeled one; the reading settles nothing for the other three.
  - 31 are two instruments at one pitch: `string_acoustic_026-088-100.wav` is `string_acoustic_038-088-100.wav`.
- **Velocity layers that are one recording.** Of 11,301 pairs of an instrument and a pitch with two layers or more
  unpacked, 65 hold two layers that are one file byte for byte (77 files), most among `organ_electronic` (32 pairs),
  `string_acoustic` (15) and `keyboard_electronic` (6). Many more hold the same sound in other bytes: by the
  correlation of the softest layer's samples with the hardest's, up to 150 pairs a family, the two correlate above
  0.999 at a level gap of 0.00 dB in 97 of 149 pairs of `vocal_acoustic`, 72 of 129 of `keyboard_synthetic`, 31 of
  150 of `flute_acoustic`, 27 of 150 of `brass_acoustic` and of `bass_synthetic`. In those a velocity names nothing
  in the sound.
- **Voices whose sound is not their label's pitch throughout.** Of the 653 `vocal_acoustic` notes, 70 read more than
  0.6 of a semitone from their label at one of seven points between 0.1 s and 2 s (the same pitch reading): some
  scoop up from as much as a semitone under in their first fifth of a second (`vocal_acoustic_004-052-127.wav` reads
  51.0 at 0.1 s and 52.0 from 0.3 s), and some read an octave over their label (`vocal_acoustic_001-046-100.wav`,
  `vocal_acoustic_004-074-025.wav`), as a choir doubled at the octave would. This is what a voice does and may be
  no fault; it is here because a user who takes the label as the pitch of every instant is wrong about them.
  - Read again as held notes (22 December 2026, 0.1 to 0.6 s, two measures): of 229 such files 203 sound their label's
    key by both and the other 26 by one. A label that names the key of a held note is right about them.
- **Some recordings sound half a semitone or more off their key** (found 22 December 2026; 109,518 recordings of every
  kind read, by the power on ten multiples of a shifted pitch and by the period, each blind to the other): 274 are off
  by both measures, 1,037 by one. Most: `guitar_acoustic_036` and `_025`, `keyboard_acoustic_011` (flatter key by key,
  32 cents at 65 to 174 at 91), `_003`, `_017` and `_020`, `mallet_acoustic_025` and `_079`, `string_acoustic_072` and
  `_039`, `bass_synthetic_019`, `_131` and `_132`. Of recordings moved by 35 to 80 cents on purpose, 90 in 100 were
  found, to 4 cents.
- **`bass_synthetic_115` is a blip:** 30 dB down some 0.3 s after its strike, whatever length it is given; under other
  players its key is seldom heard (22 December 2026, the made bass in 984 mixes, note by note). Left out of the mixes.
- **`bass_synthetic_102` has no one pitch:** 40 to 200 cents off by one measure or the other over its keys (the same day).
- **Instruments that sound an octave or two under the pitch their files name** (4 December 2026; the whole training
  split's files of the instruments the lab's corpora play, which are all 953).
  - **The measure:** the power at a file's half-partials (a half, one and a half, two and a half times its named pitch)
    against its first three partials, in 8,192 samples from 0.2 s. 6 dB or more over is a file sounding an octave or
    more under its name.
  - **How many:** 208 of the 953 instruments hold such files.
  - **How they were confirmed:** on six files an instrument, the lowest partial within 25 dB of the strongest, in 16,384
    samples from 0.2 s.
  - **Two kinds:**
    - **The whole range an octave under, a patch transposed down:** `keyboard_electronic_059` (440 of 440 files) and
      `keyboard_electronic_021` (416 of 440) sound 12.0 to 12.9 semitones under their names at every key read from 21
      to 91, and `bass_synthetic_064` (324 of 440) from 23 to 51.
    - **The low range right, the upper range an octave or two under:**
      - `string_acoustic_084`: right at 53 and 59, 12 semitones under from 64. `-076` and `-077` peak 24 under, and
        38 of its 100 files are an octave or more under.
      - `guitar_acoustic_023`: right from 50 to 62, 12 to 13 under from 68 (83 of 205).
      - `organ_electronic_107`: right to 66, 12 under from 76 (138 of 305).
  - A label taken from these names asks a key an octave or two over what sounds. A user of the set would want to refuse
    those files, or name them by their sound.
- **The octave over the key can stand 9 to 25 dB over the key itself, and the note is still heard at its key** (26
  December 2026; it takes the place of an entry of that morning, which had called 900 low recordings an octave off).
  Of 3,963 recordings that a balance of odd and even partials, and the wave's period, put an octave off their name, a
  second witness (are the key's own partials there at all?) and an ear on 48 of them leave 131 wrong and 285 unsure;
  3,528 are right.
- **Many files begin with silence, or with a finger's noise, and a label at the file's first sample is early** (27
  December 2026, every file of the three splits). Of the training recordings 13 of 100 begin to sound, or are plucked,
  17 ms and more after their file does, 6 by 29 and more. **In 20 and more of the electric basses the pluck comes 40
  ms into the file at every key,** behind a noise 17 to 25 dB under it; in some electric guitars 20 to 40 ms; winds
  and brass creep up over as long. Whoever plays a file from its first sample and labels the note there writes it
  early.
- **Most of its synth basses are nearer a piano than a bass** (27 December 2026). Of the 128 that play up to G4, 60
  hardly fall in their first second and 16 are gone sooner than any string, where real plucked basses fall by 5 to 24
  dB. By their sound 98 are better called a synth; 30 both die like a string and lie nearer a bass.
- **A recording often dies long before its key is let go** (26 December 2026): 79,115 of 256,086 are 40 dB under their
  loudest before three seconds are over, 1,588 are 30 dB down within a tenth of a second. A label that lasts as long
  as the key asks for a note where nothing sounds.
- **One label, several strokes** (the same day). In thirteen synthetic or electronic instruments the one note a file
  holds is a row of strokes, gates or echoes, or its pitch and color jump while the key is held: `bass_synthetic_007`,
  `_040`, `_065`, `_066`, `_104`, `_124` and `_150`, `guitar_electronic_042`, `keyboard_electronic_087`,
  `mallet_synthetic_000` and `_001`, `synth_lead_synthetic_001` and `_003`. In six more some keys or layers do it:
  high keys of `vocal_synthetic_007`, `_010` and `_012` burst into noise, the hardest strokes of
  `guitar_electronic_004` dive off their pitch, `synth_lead_synthetic_005` leaves noise from key 89 up,
  `bass_synthetic_111` breaks off and comes back. An even tremolo is not counted. `brass_acoustic_025` is a fall,
  sliding off its pitch at once.
- **An instrument is sampled over keys it does not have** (the same day). Synthetic basses run to key 108, guitars
  from 21 to 108. Over a bass's last fret (67) or a guitar's (88) what sounds is a pure tone, a blip or a screech, the
  same under many names: 23,596 recordings. To the ear the high ones are synths, whatever the set calls them, and a
  guitar under E1 a bass; a quarter of them are noisy, change while they sound or are a tick.
- **Names that are not the sound's,** by ear (26 and 27 December 2026): `guitar_acoustic_007` is a piano synth at
  every key and `_034` a piano synth; `guitar_synthetic_007`, `guitar_electronic_002` (its A5, `-081-025`, a machine's
  beep), `bass_synthetic_027` and `_146` and `mallet_acoustic_051` a synth; `guitar_acoustic_019` a banjo or a plucked
  instrument of Asia. Forty more of its guitars were heard, two notes each: 33 pass, `guitar_acoustic_004` and `_032`
  and `guitar_electronic_036` and `_043` are synths, three cannot be told (`guitar_acoustic_027`,
  `guitar_electronic_019` and `_034`). 29 are not heard.
- **Two instruments more with no note to name** (28 December 2026): `guitar_acoustic_030` is noise throughout, by ear, and of
  `vocal_synthetic_004` eight notes hold nothing at their key. And two basses more that are heard as a synthesizer and
  no bass: `bass_synthetic_031` and `_081`, of sixteen asked by ear.
- **Instruments that sound an octave or two over the pitch their files name** (16 December 2026; the training split).
  - **The measure:** the power at the multiples of the named pitch that such a sound does not have (1, 3 and 5 for an
    octave; 1, 2, 3, 5, 6 and 7 for two) against that at those it has (2, 4 and 6; 4 and 8), in half a second from 0.1
    s. 20 dB or more under is a file that sounds over its name. Of up to 60 files of each of the 953 instruments, 27
    instruments hold three such in ten or more.
  - **How they were confirmed:** on every file of those 27, by the same measure with the half-partials among what is
    missing, and by the pitch at the shortest lag at which the autocorrelation comes within 0.05 of its highest peak,
    looked for from 14 semitones under the name to 30 over. Both say it of the 25 named here.
  - **The whole range:** `flute_acoustic_014` (185 files), `flute_acoustic_020` (185) and `keyboard_electronic_092`
    (88) an octave over, `flute_acoustic_003` (245) two; by both measures in 0.99, 0.94, 0.83 and 0.97 of their files.
    The keyboard's others are 15 of its highest keys, from 74 up.
  - **The low range,** every file there:
    - an octave over: `organ_electronic_003`, `_023`, `_033`, `_035`, `_045`, `_097`, `_098` and `_109` from 24 to 47,
      `_022` from 36 to 59, `_060` from 24 to 41, `_009` and `_081` from 24 to 35; `mallet_acoustic_037` from 36 to 54
    - two octaves over: `organ_electronic_006` from 24 to 47; `mallet_acoustic_038` from 21 to 60, but for its softest
      layer
  - **The soft layers:** `bass_synthetic_035` sounds an octave over at velocities 25, 50 and 75, every file from 21 to
    81, and its name's pitch at 100 and 127.
  - **Here and there,** in 0.20 to 0.50 of their files: `bass_synthetic_006` and `_082`, `guitar_electronic_027`,
    `guitar_synthetic_006` and `mallet_electronic_000`.
  - `flute_acoustic_003` is also one of the 208 of the entry above, by 61 of its files: with nothing at its first
    three partials, that measure took what lies between them for a sound an octave under.
- **Two synthetic basses 40 cents flat at every key** (16 December 2026): `bass_synthetic_023` (365 files named 24 to
  96) and `bass_synthetic_109` (305). The pitch at the strongest peak of a file's autocorrelation, half a second from
  0.1 s, lies a median 40 cents under the name in each; the strongest peak of the fundamental alone, 0.3 to 0.8 s into
  the 245 files of each from 36 to 84, lies 42 and 41 under.

Worth knowing:

- **A recording holds its key for three seconds and then lets go** (four seconds in all; the set's page says so). A
  longer note made from one falls silent there: by the sound 10 dB down at a median 3.1 s after its start (218 notes
  read, 23 December 2026). The lab's own takes had labeled 1.1 % of the synths' notes and one in a thousand of the
  winds', strings' and basses' to the end they were written to, up to 11 s; they end at three seconds since that day.
  In the generated loops 33 notes that play a recording are written 0.1 to 0.5 s past it.
- **A sound may die before its key is let go** (a first count, 23 December 2026; the whole of it is under "Found
  wrong"; every recording the lab's made takes play, 32,364): in 1 to 2 of a hundred of their notes the recording has
  fallen 40 dB under its loudest 0.3 to 0.8 s before the note's written end; most in `synth_lead_synthetic_007`, which
  sounds 0.8 s, and `_011`, 1.4 to 2 s. The label says when the key is let go, as a piano's does.
- A note's velocity is in its timbre and not in its level: over 400 pairs of an instrument and a pitch with three
  velocity layers or more, the loudest 50 ms of the hardest layer sat a median 0.1 dB from the softest's.
- **Two synthetic basses start on another pitch than their name's** (16 December 2026), which is the patch's sound and
  may be no fault; a label that says the named key sounds from the start is wrong about them.
  - `bass_synthetic_012` falls into its pitch: its fundamental lies 790 to 890 cents over the name in the 60 ms from
    0.06 s, 60 to 150 over in those from 0.12 s, and on it from 0.3 s (one file read at each of 36, 48, 60 and 72).
  - `bass_synthetic_125` wavers about its own: 30 to 65 cents under at 0.06 s and 112 over at 0.12 s, in the same
    four.
  - By autocorrelation the first 0.06 s lie over 50 cents from the pitch at 0.3 s in every file that could be read
    both times, 154 of the first (a median 510 cents) and 61 of the second (130).
- **A synthetic bass can sound a synth and not a bass** (by ear, 19 and 22 December 2026): `bass_synthetic_071` is a
  little like a synth, or at least like a bass with an effect, where `bass_electronic_028` passes. The set files both
  under bass; its source field alone tells them apart. Of three more heard in a band, `bass_synthetic_090` and `_141`
  are no bass to the listener, who would call them unknown, and `_026` is nearer one, though still odd. Sixteen
  electric basses heard alone all pass (`bass_electronic_000`, `_001`, `_003`, `_009`, `_010`, `_011`, `_014`, `_020`,
  `_024`, `_028`, `_029`, `_030`, `_033`, `_034`, `_035`, `_038`); `_033` sounds driven.
- **A sound made by software is filed under what it stands for** (23 December 2026): beside its synth leads the set holds
  54 synthetic instruments that are no bass: 15 it calls a vocal, 13 a guitar, 12 a keyboard, 7 a flute, 5 a mallet and 2 a
  reed. A model taught by those names is taught that a synthesizer is a singer or a piano: of the notes a singer plays in
  the generated loops and single notes one in five is such a sound's (1,962 of 10,513).
- **The set's `string` family holds bowed and plucked sounds, and plucked double basses among them** (26 December 2026,
  by how a note falls in the half second after its loudest: 15 dB or more plucked, 3 to 6 held): of the training split's
  85 string sounds 28 are plucked, seven of them down to a double bass's keys. `string_acoustic_028`, `_062` and `_068`
  play nothing else (keys 24 to 65 and 67), and so does `string_acoustic_014` of the held-out splits; `_000`, `_002`,
  `_027` and `_038` run on to key 96 and over. A model that is taught a recorded double bass as a bass calls these four
  one too. To our ear it is right: here they are named a bass.
- **The lowest keys of two of those double basses sound an octave up** (26 December 2026): `string_acoustic_062` at keys
  24 to 28 in every layer, and `string_acoustic_068` at keys 24 to 30 in its strongest two or three, 41 recordings: the
  odd multiples of the named pitch lie 12 to 26 dB under the even ones, and the wave repeats after half the named period
  about as well as after the whole of it. A measure of the period alone reads them right, since a tone an octave up
  repeats at the named period too. Of fifteen more, of these two and of `string_acoustic_028` at keys 25 to 33, neither
  measure tells which octave sounds.
- **More recordings sound an octave or two off their names** (22 December 2026): of 92,933 training recordings read
  one by one by two measures that share nothing (the power at the odd multiples of half the named pitch, or at the odd
  multiples alone; and the recording's own period), 5,127 of 184 instruments are off by both: 1,579 an octave or two
  under, 1,623 an octave or two over, and 1,925 that hold the octave below somewhat more weakly than the named one.
  Beside those named above: `bass_synthetic_008`, `_059` and `_094`, `bass_electronic_029`, `string_acoustic_029` and
  `_073` at key 32, `mallet_acoustic_063`, each in some layers or keys; `synth_lead_synthetic_002` and `_006` at one
  velocity each. `synth_lead_synthetic_008` and `bass_synthetic_076` sound their octave below too, softer than the
  named pitch.
- **The whole training split, one recording at a time** (23 December 2026, the two measures of the octave and the two
  of the tuning above, each blind to the others): of 289,205 recordings 15,965 are an octave or two off by both octave
  measures (4,965 over their names, 4,591 under, 6,409 that hold the octave below more weakly than the named pitch)
  and 3,603 by one of the two; 1,061 sound half a semitone or more off their key by both tuning measures and 3,015 by
  one. 264,848 are right by all four.
- **1,305 recordings hold no sound at all from 0.15 to 0.55 s** (the same day), a strike too short for either measure:
  236 of `guitar_electronic_005`'s, 200 of `bass_synthetic_019`'s, 144 each of `mallet_acoustic_014`'s and
  `mallet_electronic_001`'s, most at keys 84 and up. A label that gives such a note a length names a silence.
- **Faults the four measures above do not see** (23 December 2026, the whole training split again by four more readings;
  7,800 recordings, a third of them told as doubtful):
  - **Nothing at the named key,** in some 2,900: a click or a strike, and then a rumble, a boom far under it or a pitch a
    fifth over it. `mallet_acoustic_042` rings a fifth over its name at its lowest keys, `mallet_acoustic_009` sounds 23
    semitones under; `bass_synthetic_131`, `_138`, `_103`, `_120` and `_052` hold a click at their highest keys.
  - **Silent until the key is let go,** or for a tenth of a second and more: 121 recordings; `bass_synthetic_095` from key
    79 up sounds at 3 s alone.
  - **The octave below as one partial,** under a sound that is otherwise its name's, in some 3,000, most of synthetic basses:
    `synth_lead_synthetic_008` at every key from 24 to 80, where it swells in; `bass_synthetic_086`, `_057`, `_040`, `_074`,
    `_062`, `_110` and `_005`; `keyboard_electronic_036` and `_096`; `mallet_acoustic_027`.
  - **Another key sounds with every key,** in 1,080: a fifth over it in `synth_lead_synthetic_006`, `organ_electronic_010`
    and `_030` and `organ_acoustic_002`, a third in `organ_electronic_082`.
  - Of 3,000 recordings drawn from what is left, one in a hundred still reads odd by a crude measure; most of those are bells
    and bright low notes whose period is their key's. The test split holds 199 such recordings, the validation split 174.
- **`bass_synthetic_102` is a quarter tone flat** at every key read, 28 to 50 (22 December 2026).
- **One sound under two names** (all 293,301 training and test files by hash, 16 December 2026; in place of the counts
  taken on the first 48,635 notes): 1,798 contents are held by more than one file, 4,281 files in all. 249 are one
  sound under two or more names of its pitch: `organ_electronic_093` from 24 to 47 is `organ_electronic_029` from 36
  to 59, file for file, so one of the two names every key an octave off; most others are neighbors a semitone apart,
  in `guitar_acoustic_013`, `_023` and `_025`. 735 are two instruments at one pitch, most `string_acoustic`. **35
  sounds of the test split are in training** under another instrument's name (`mallet_acoustic_047` is `_000`,
  `string_acoustic_012` is `_073`). By waveform doubles are commoner than by hash: 13 to 15 % of the instruments have
  one of their own kind, of strings and reeds four in ten.
- **The validation split: 1,356 of its 12,678 notes (10.7 %) are not what their name says** (22 December 2026): 574
  sound an octave or two under it, or hold the octave below beside it (`flute_synthetic_000` 224 of 315,
  `keyboard_synthetic_000` 168 of 332, `organ_electronic_001` 123 of 233), 178 over it (`organ_electronic_113` 95,
  `organ_electronic_057` 48), 279 more are out of tune by 35 cents or more, 103 are cut short, 112 lie outside a
  piano's keys, and `brass_acoustic_046` is one sound under 25 names from 84 to 108. **It holds the test split's 53
  instruments, and 16 of them stand in training under another name:** `mallet_acoustic_047`, `brass_acoustic_059`
  (`_010`), `string_acoustic_012`, `_057`, `_071` and `_080`, `bass_synthetic_098` and `_135`, `brass_acoustic_006`,
  `keyboard_electronic_002`, `_003` and `_098`, `vocal_acoustic_000`, `organ_electronic_113`, `mallet_acoustic_056`,
  `guitar_electronic_028`.
- **Some low notes of `bass_electronic_013` sound 8 dB or more over the rest,** a loud buzz to the ear (21 December 2026).
- **The two held-out splits, one recording at a time** (25 December 2026, by the two measures of the octave and the
  two of the tuning the training split was read with): of the test split's 4,096 recordings 177 sound an octave or two
  under their names or hold the octave below with it, and 51 an octave or two over, by both octave measures, 15 more
  by one; 16 sound half a semitone or more off their key by both tuning measures and 29 by one; 10 hold no sound from
  0.15 to 0.55 s. 45 of them are `keyboard_synthetic_000`'s, of its 108. In the validation split the same reading
  finds 129 recordings beside those named above, 71 of them `vocal_synthetic_003`'s, which sounds 61 to 72 cents over
  its key in about one recording of four, in either split.

## E-GMD v1.0.0

A part of the set is unpacked; what follows is from a draw of 194 recordings (128,601 notes), 18 November 2026, where an
entry names no other.

Worth knowing:

- **A hi-hat pedal note (key 44) may not sound.** In `drummer8/session1/12_latin_118_beat_4-4_11`, the pedal notes
  at 135.23 and 137.29 s (struck at 45 and 40 of 127) are heard as nothing. Pedal notes are 14,448 of the draw's
  notes (11.2%). Found by ear at those two places; how many sound over the set is not measured yet.
- **A buzz stroke is held as a note a bounce.** In `drummer1/session2/6_rock_102_beat_3-4_51` the snare notes at 60.73,
  60.77, 60.81 and 60.83 s (struck at 35, 34, 26 and 20) are one stick left to bounce, heard as one hit that dies
  away. In the draw 5,737 of 44,430 snare notes (12.9%) come under 60 ms after the snare note before. By each
  MIDI file's note-ons.
- **A recording's MIDI lies off its sound by an offset of its own, and in one recording in ten the offset moves.** Read on
  1,812 recordings (1,443 of the training split, 369 of the test split; counted on 10 December 2026): the offset at which
  a file's hits meet the most of the recording's onset curve, looked for within half the usual gap between its strikes.
  - 1,503 have one offset. The sound comes a median 8.7 ms after the MIDI, from 16 ms before to 26 ms after in nine in ten.
    In 199 it is over 20 ms either way, and the furthest are 80 ms: `drummer7/session3/10_rock_60_beat_4-4_21` before,
    `drummer1/session2/74_punk_144_fill_4-4_8` after.
  - In 188 the two halves' offsets lie over 10 ms apart. In 13 no offset stands clear of another, and in 108 too few hits
    draw a rise to tell.
- **Soft snares and rides at which nothing new is heard, some 19,000 of 1.25 million strokes** (27 December 2026, by
  ear on seventeen strokes). Of nine by lot, 30 to 42 dB under their take's loud strokes, every hi-hat is heard, and
  of three snares and three rides all but one snare are no new hit. How soft a stroke is does not tell them apart; how
  far the sound rises at it, in the band where it rises most, did: the hats by 12 dB and more, the unheard by 7 to 11.
  Counted are the strokes 30 dB and more under at which the sound rises by under 12 dB for a snare, a ride or a crash,
  and by under 6 for a hat, a kick or a tom. Of eight more rides, 32 to 39 dB under and rising by 8 to 12, four are no
  new hit, three are and one cannot be told, five of the eight heard at full speed alone; neither figure parts those.
  Rides 17 to 30 dB under were called ringing in one take and are not read yet.
- **A soft kick or snare may not be heard where a hi-hat as soft is.** In `drummer5/session2/11_soul_96_beat_4-4_37`, the
  kicks and snares at 0.21, 2.4, 10.1, 10.78, 12.37 and 17.04 s (struck at 11 to 21 of 127, one snare at 30) are heard as
  nothing, and 25 hi-hats struck at 18 to 37 are all heard. By ear on that recording alone, 4 December 2026.
- **A first hit before the first sample** (found 22 December 2026): where a take's lag is negative its MIDI's first
  hit falls up to 80 ms before the recording begins, though it is heard: 349 hits in 223 of the takes read, 33 more in
  18 of the test split's 119.
- **Seven recordings of one performance are silent** (16 December 2026): `drummer7/session3/25_hiphop_67_fill_4-4_3`,
  `_31`, `_32`, `_33`, `_34`, `_35` and `_36` peak at -84 to -90 dB, where the performance's MIDI holds 15 notes
  struck at 57 to 119.
- **One stroke is played and is in no file** (22 December 2026): `drummer1/session2/9_jazz-march_120` at 57.84 s,
  heard on both kits read.
- **Four takes of the validation split stand off their MIDI by a steady shift** (22 December 2026), 70 to 75 ms early
  and 29 to 35 ms late: `27_rock_75` on kit 52, `15_rock_118` on kits 28, 19 and 37.
- **Strokes nobody can hear stand in its MIDI** (23 December 2026, by ear first). In `drummer7/session1/7_rock_93` on
  kits 53 and 54 and `drummer8/session1/2_funk_95` on kit 14 a listener hears none of the closed hats struck on the bow
  (note 42) at 4 to 22 of 127, where the file holds almost three times the hats the listener counts.
  - **How it was read:** a kit's pad sounds the same at the same strength, so its level by strength was learned from the
    541,208 hits that stand alone (each kit and note, nine bands), and every hit's own level set against its recording's
    loud hits, weighed as the ear does at 80 phon. Read back on lone hits it is 0.0 to 0.3 dB off in the middle for every
    drum, 1 to 3 dB in nine of ten. A second reading by another hand gave the same level, 0.0 dB apart in the middle.
  - **What it says:** those hats lie 42 to 66 dB under the loud hits; kicks of 16 to 24 and snares of 4 to 21 in two quiet
    recordings, where the same listener hears a hit at every one, 24 to 32 and 21 to 41. Of 1,723,152 hits of 5,102
    recordings 76,562 (4.4 %) lie 42 dB or more under: 20 % of note 42's, 15 % of 46's, 9 % of 54's, 6 % of the pedal's,
    4 % of the snare's (38), 4 % of the ride's, 3 % of the kick's. Strength alone does not tell them: of the hits struck at
    8 to 15 a third are among them, of those at 32 to 39 one in twenty-five.
  - **Another 84,032 hits** (5.2 % of 1.61 million) are loud enough alone but stand 6 dB or more under what is struck with
    them, pedal hats most (37,000). Nobody has said by ear whether they are heard.
- **Some pads are not the drum their key names** (23 December 2026). The snare's rim (key 40) of the kit `Nu RNB` is a
  sound like a flick of the fingers, neither snare nor hi-hat, by ear; that of `Ele-Drum` is the same sound as the
  kit's own snare, by ear, though its spectrum is nearer a hat's. Among the toms' rims five are nearer their kit's own
  hats than its toms, by the spectrum of the first 0.07 s of strokes that stand alone: the low tom's (key 58) of
  `Unplugged` and `Warmer Funk` and the middle one's (47) of `Unplugged` by two readings, the high one's (50) of
  `Custom3` and the low one's of `Compact Lite (w/ Tambourine HH)` by one. By ear none of the five is a tom: the low
  rim of `Compact Lite` is a hi-hat, those of `Unplugged` and `Warmer Funk` two sticks or a snare's edge.
- **In 18 of the 43 kits a playing's MIDI file holds other keys than in the other 25** (25 December 2026), whose files
  are alike hit by hit: the module wrote what a pad plays in that kit, not which pad was struck. All the hi-hat's pads
  are a tambourine (54) in `Compact Lite (w/ Tambourine HH)` and `Dark Hybrid`, the open ones in `Deep Daft`. The middle
  tom's rim (47) is a cowbell (56) in four kits, a clap (39) in four, a closed hat (42) in two, a snare (38) in one. The
  cross-stick (37) is the snare's rim (40) in seven. In `Big Room (Layered)` the snare's rim is its head, the high tom's
  rim a clap and the low tom's a kick. Read over all 1,059 playings; which pad a drummer struck is told by the 25.
- **The toms of the kit `Custom3` are no drums** (23 December 2026). Heads and rims alike are a synthesizer's or a
  pad's electric sound, a laser's, by ear on the high tom (keys 48 and 50); the three heads are one steady tone at
  three pitches (48, 45 and 43 at 267, 200 and 133 Hz). Its rims 47 and 58 were not heard by themselves.
- **Quick hits of one drum that the sound does not show** (25 December 2026, by ear first: a listener called 43 of 45 such
  hits extra on drummers' playings from the set, and the other two are the loud first strokes of two rolls). A stick left to
  bounce, a drag, a roll or a pad that fires twice writes two to six hits of one drum 20 to 80 ms apart, and at the soft ones
  among them the sound does not rise: they lie in the ring of what sounds already.
  - **How it was read:** at each hit that lies under 80 ms from another of its drum, the most of 12 ms windows from 2 ms
    before the blow to 25 after it over the mean of those just before it, nine bands weighed as the ear does at 80 phon. The
    hits called extra rise by 6 dB at most, the loud strokes their runs end in by 13 to 33. Where in the sound a recording's
    blows begin was found for each from its lone hits, since the MIDI lies some milliseconds off it.
  - **More of the kind,** on a second listening: a foot's hat 23 to 47 ms before a stick's is one hat to the ear, and a soft
    hit that trails a loud one is not heard where none of its drum's own bands rises by 4 dB. Of a group of quick hits one
    is heard where the blow as a whole rises in the drum's bands: its strongest.
  - **What it says:** of 1,723,152 hits of 5,102 recordings 238,677 are quick, and 169,224 hits (9.8 %) are not shown by the
    sound: 14 % of the snare's, 10 % of the kick's (a kick's second hit comes some 56 ms after the first, struck at 12 of 127
    in the middle: a beater's bounce), 9 % of the hi-hat's, 6 % of the ride's, 2 to 6 % of every other drum's.
  - **Strokes under all else:** some 41,000 more stand 10 dB and more under what else sounds at their moment in every one of
    nine bands, by their pad's own level: a foot's hat under a snare or a kick most.
- **A flam is written as two strokes** (26 December 2026, by ear first: ten snares of
  `drummer1/session2/9_jazz-march_120_beat_4-4` that nobody hears as played, each the second of two): a soft stroke 19
  to 40 ms before a harder one of the same drum, one blow played with both sticks. Of the 1.5 million strokes that
  stand after the entries above, 7,685 lie under 40 ms behind another of their drum, nine in ten of them snares. A
  model taught both writes a drum twice. Two strokes alike in strength from some 35 ms apart, a buzz's, are heard as
  two.
- **One playing of the test split sounds 58 to 70 ms after its MIDI** (23 December 2026) on each of the three kits
  read: `drummer5/eval_session/7_pop-groove7_138_beat_4-4_3`, `_31` and `_32`, 265 hits each.

- **About one stroke in a thousand sounds and is in no file** (28 December 2026): 83 places in 300 takes by lot of the
  training split, and 36 more that cannot be told; the first was found by ear, a snare 103 ms behind a loud one. The
  finder has not been tried on strokes known to be missing, so the figure is a first one. **A kit's own second bump
  looks the same and is none:** 485 more places stand always as far behind their kit's kick, and are the kick's sound.

## MusicNet v1.0

Read on a part of the set: its ten test recordings, and 129 of its training recordings, the solo piano of Paul Pitman,
Musopen and Kimiko Ishizaka (12.1 hours).

Found wrong, 10 December 2026:

- **One test recording leaves its labels' pitch partway.** `2382` (Beethoven's string quartet Op. 130, its second
  movement, from the European Archive) sounds 25 to 40 cents over its labels up to 72 s, where it can be read (the
  first 24 s and from 66 s), and 55 to 75 cents over from 78 to 108 s. Past half a semitone, the key that sounds is
  the one above the key named.
  - **By tuning:** the shift, in steps of 5 cents, at which the labeled notes of 150 ms or more hold the most power
    in their first eight harmonics, 6 s at a time.
  - **By key:** in each 8 s up to 72 s, 0.67 to 0.83 of the labeled keys are heard. After it 0.18 to 0.45 are, and
    the key above each in 0.43 to 0.58. 563 of the recording's 1,956 labels start there.
  - It is what a transfer gives when a disc's second side is played faster. The other nine test recordings hold one
    tuning throughout, from 5 cents under to 25 over.
- **A key is labeled twice at one start:** 236 of the 355,833 labels read repeat another's start, key and instrument, in
  18 of the 139 recordings, the most in `1735` (88), `1819` (51) and `1771` (30). 198 of them give another end: in `1735`,
  key 45 starts at sample 109,022 and ends at both 120,798 and 155,102. Two voices of a score that meet on one key would
  give this.
- The metadata spells one source `Museopen`, for Musopen (36 recordings).

Found wrong, 22 December 2026, in the string quartets of the training split:

- **A plucked part with no label.** Where the cello, or the viola with it, plays pizzicato, the set's label file holds
  no note of that player while the sound goes on: 18 spans in 6 of the 15 quartet recordings read, 535 s of 6,000.
  `1824` (Mozart, K. 421, the trio, 106 to 185 s) and `1931` (Dvorak, Op. 96, the Lento, 0 to 47, 87 to 143 and 199 to
  377 s) hold the most; shorter ones are in `1918`, `1919`, `1932` and `1933`.
  - Inside the spans 10 to 127 sounds a minute have no label, in the player's own range; outside them 1.5 to 8. Of 29
    other spans of 6 s or more where a player only rests, 23 hold none.
  - The set names no plucked instrument, so the same is to be expected wherever its strings are plucked.
- **Labels late against the sound:** five stretches of 10 s of 611, by 93 ms or more: `1918` at 0, 20 and 350 s (its
  first 30 s by 0.2 to 0.35 s), `1919` at 10 s and `1933` at 250 s, 268 notes in all.

- **Labels that part from the players for some seconds.** Where the players repeat, pause or take a second ending, the
  label file holds one chord through it or runs on past it. In `1919` (Dvorak's tenth quartet, the last movement) at 83,
  95, 255, 260, 349 and 421 s, 28 s and 242 notes in all, up to 2 s off or with music no label holds; in `2106` at 165 to
  172 s; `1813` has no label from 182 to 229 s. The rest of `1919` fits its sound within 0.1 s.

- **The time of a note in the string quartets is not in their labels** (22 December 2026, note by note): 15
  recordings, less `1824`, `1931` and every stretch named here, were cut into 21 pieces. Of a piece's starts 29 to 70
  % lie within 58 ms of the sound's own, and 12 to 46 % within 29, where an exactly labeled line reads about 95 %
  within 58 by the same measure. Against the strikes of the whole sound they do no better than chance (60 against 59
  %; a quartet of RWC's, `C013`, 75 against 49). No piece passes. A reading by stretches of ten seconds had passed
  them all: the middle of a stretch can be right where its notes are not.
  - **They are no truth to measure by either:** the ten test recordings read 67 % within 58 ms and 41 within 29, 74
    cuts of 30 s from the training split's ensembles 71 to 79 and 42 to 55. A strike found right there can count as an
    error.
  - **A second reading says how far that reaches** (23 December 2026, 71 cuts of the training split's ensembles): a
    transcription that had trained on none of these recordings, though on others of the set, writes its notes at the
    label, the middle 0 to 23 ms after it and half of them within 22 to 34 ms of that. Of 100 notes given it finds 1
    to 6 more where a start may lie 0.2 s off and not 0.1; with exact labels up to 2. Moving each start to where the
    strike reading above hears it takes the share found from 0.70 to 0.63, so under a bow and among other players that
    reading is the looser of the two. The labels say which notes are played and about when; they do not say where a
    strike falls within 58 ms.
  - **Others have labeled the same recordings better.** MusicNetEM (below) puts 75 to 88 % of the 15 quartets' starts
    within 58 ms of the sound by the measure that gives the set's own labels 42 to 68 there (23 December 2026).
- **`2204` (Bach's Partita in A minor for flute, the Sarabande) leaves its labels** from 90 s on (22 December 2026):
  they lie up to 1.1 s off the sound, and from 104 s an octave over it.
- **Stretches whose labels come before the sound** (the same day): `2106` at 20 to 30 and 100 to 150 s, by 81 to 116
  ms (622 notes); `1817` at 160 to 170 s, 93 ms; `1812` at 410 to 420 s, 87 ms, and its lower line at 381 to 386 s,
  0.35 to 0.45 s; `1811` at 383 to 386 s, 0.4 to 1.6 s; `1824` holds a chord from 186.3 to 198.9 s through 72 strikes.

Nothing else in these: no label starts after its recording ends, and in each of the 129 piano recordings 0.81 or more of
the labeled keys are heard (median 0.94), so none is a semitone or so off its labels.

Worth knowing:

- **A label's start is known to some tens of milliseconds, not to a frame.** On ten of the piano recordings (1733,
  1772, 2210, 2237, 2322, 2405, 2473, 2542, 2591, 2678), the 7,168 starts with no other within 139 ms, against the
  onset curve's highest point within 93 ms: 0.35 lie within 12 ms of it (0.17 of random times do), and nine in ten
  within 81 ms. They lean neither early nor late. Half a minute each of 2473 and 2542, slowed down, was heard as
  right. So the labels serve a listener, and not a model that must learn where a note is struck. 8 December 2026. Read
  again on 22 December: in 43 cuts of 10 s 39 % of the clear notes lie over 35 ms from their strike and 9 % over 93,
  where MAESTRO's read 9 and 5.
- **Six recordings are clipped,** by runs of three samples or more at full scale: `1756` (14), `2119` (6), `2382` (5),
  `1733` (4), `1735` and `2381` (3). 16 December 2026.

## MusicNetEM

Labels for 323 of MusicNet's 330 recordings by Ben Maman and Amit Bermano, a MIDI file a recording, 1,067,749 notes:
`musicnet_em.zip` of github.com/benadar293/benadar293.github.io at commit b505c69 (2022, SHA-256
13340a54ae8d4ec9239ea3f0652eb36346ce2e4b44354a090f727668dc3be5a6). As files all 323 were read; against the sound the
22 recordings of strings whose licenses let them train: 15 string quartets, a cello sonata with piano, four movements
for violin alone, 2.3 hours, 72,946 notes. On 23 December seven of a violin with piano were read too, 46 minutes, 28,813
notes: three sonatas by Beethoven.

Found wrong, 23 December 2026:

- **In the quartets the notes do not end where the sound does.** Where a note's own partials can be seen to fall, 26 %
  of the falls lie within 58 ms of the labeled end, against 19 % for a key nobody plays in the note's place.
  MusicNet's own ends read 25 %, and those of a quartet with good labels (RWC's `C013`) 38: among four bowed players
  most falls are covered, so the figure is to be read between 19 and 38 and is no share of right ends. In the cello
  sonata 25 against 16. For a violin alone they hold: 67 against 18.
- **Notes cut down to a step of the grid.** In the quartets 4 in 100 notes last under 50 ms, in `1932` and `1933` one
  in ten, where the sound goes on for 0.2 s in the middle. MusicNet's own lengths on these starts read better: 53 of
  100 ends lie within 0.1 s of where the note's own partials have fallen by 10 dB, 50 of the set's (8,065 notes, 23
  December 2026); a quartet with good labels (RWC's `C013`) has 75. In the cello sonata and for a violin alone the
  set's own ends are the better.
- **One key is written for two players at one start** 2,578 times among the 53,706 notes of the 15 quartets, 1,976 of
  them to one end; MusicNet's own labels hold 759 there. Who of the two plays it, or whether both do, the label does
  not say.
- **A key is struck again while the same player's note before it is still written:** some 5,200 of those notes, 3,600
  of them over a tenth of a second before that note's end; 214 in MusicNet's own. It is how the loose ends show, but
  for two violins on one line, of whom one may hold what the other strikes.
- **Every start lies about half a step early.** 96 in 100 of the set's starts stand on a grid of 32 ms, and the sound
  comes a middle 12 to 17 ms after them in the quartets, 6 to 12 in the cello sonata, 0 to 23 for the violin alone. 16
  ms added to every start mends it.
- **Ten seconds that cannot be told:** `1933` (Dvorak's Op. 96, its last movement) from 250 to 260 s, where 2 of 26
  notes show a strike at all; from 90 to 100 s one note in six is heard at its key.
- **One recording writes notes twice** (26 December 2026): `2186`, a violin alone, holds 127 notes at one key and one
  moment written twice, most from 19 to 50 s.
- **Short notes that neither the score nor the sound bears out,** beside a longer one of the same player or by
  themselves (the same day): 135 stretches, 73 s, in the cello suites, the cello with a piano and the violin with a
  piano.

Found wrong, 24 December 2026, in the 30 recordings that train or may:

- **Notes are left out.** MusicNet's own labels hold 1,941 notes that stand in no player's part here, 1 to 10 in 100 of a
  player's, most where another player holds the same key. Not all of them are played: a cello's are heard 28 times in
  100 for 59 of its written notes, a piano's 12 for 39, a clarinet's 11 for 36, and a key nobody plays 5 times. 401 were
  laid into the lab's tables, those in unison, on a key another holds, or heard. **1,534 can be neither shown nor
  disproved, 1.3 in 100 of all notes, spread over every recording.**
- **Whole bars are left empty that are played.** Six recordings begin or end with music and no note, for up to 14
  seconds: `1918`, `2330`, `2502` (its last ten seconds, some 30 strikes), `2571`, `2572` and `2573`; behind `2573`'s last
  note something else sounds as loud as the piece. In eight stretches of 3 to 6 seconds inside `1789`, `1824`, `1919`,
  `2113`, `2319` and `2571` a quarter or more of the score's notes are missing. 84 seconds in all, named in the blacklist.
  Of 35 others asked for their beginnings and ends alone, `1813`, `2075`, `2507`, `2586` and `2628` have the same.

Worth knowing:

- **The starts hold where MusicNet's own do not.** By how each note's own partials rise beside those of keys nobody
  plays then, the reading's own misses taken off, 75 to 88 % of a quartet's starts lie within 58 ms and 59 to 71
  within 29 (MusicNet's own: 42 to 68, and 23 to 48; `C013` 90; labels made exactly 98). The cello and the viola read
  88 %, plucked notes 92, the two violins 77, their long soft notes least. In the cello sonata the cello reads 89 and
  the piano 78; the violin alone 96 to 99.
- **What MusicNet's labels leave out is there:** the plucked parts, 951 notes in seven of the 15 quartets, 348 of them
  in `1824`; and the stretches where the players leave the score (`1919` at 83, 95, 255, 349 and 421 s, `1824` from
  186 to 199 s, `1918`'s first 30 s) read as well as the rest.
- **The two violins share one line,** and every velocity is 127: the labels say neither who of the two plays nor how loudly.
- **A violin with piano reads as the quartets do:** 74 to 88 % of the starts within 58 ms by recording (60 to 73 within
  29; MusicNet's own 48 to 73, and 25 to 47), the violin's 74 and the piano's 81, no stretch of ten seconds off its sound.
  MusicNet's own lengths fit better than the set's here too, by five in a hundred; with them 384 of the violin's 7,201
  notes come out under 0.06 s, where the sound goes on for 0.2 s in the middle.
- **How far a piano's own partials ring says nothing of where its note ends:** in MAESTRO, whose ends are exact, the sound
  goes on for 0.4 s in the middle past the end of a short note, by the same reading that finds 0.2 s here.
- **One recording wants its starts as shipped:** `2186`, a violin alone, stood within 5 ms of its sound before 16 ms were
  added to every start, and stands some 20 ms late with them; the other 28 are right with them (24 December 2026). It
  sounds 27 cents sharp throughout.
- **A cello alone** (25 December 2026): Bach's third and fourth suites, `2217` to `2222` and `2293` to `2298`, 49.5 minutes,
  read note by note. In time and in tune, but for:
  - **Its broken chords.** The bow takes the low strings first and rolls on to the upper ones 0.3 to 0.7 s later. The labels
    write many a chord with every note at the upper stroke, and leave low notes out: of 112 chords 41 starts belong to the
    first stroke, 25 notes of the score were missing, 35 second starts were none.
  - **`2297` sounds some 30 cents sharp throughout,** up to 49 in its last minute.
  - **Trills the player adds are in no label.** 11 could be read, on the higher partials; below key 55 that reading is
    all but blind, so there are more.
  - **103 s in 134 stretches are in doubt,** 3 in 100 of the music: a note that sounds and is not written, or one that is
    written and denied by more tools than bear it out. Of 104 notes that the score has and the labels leave out the sound
    shows 21.
- **A piano alone** (29 December 2026): 129 of MusicNet's solo pianos, 12.7 hours, 361,735 notes, read note by note.
  Keys and starts hold as MAESTRO's do, two tools together doubting 0.1 and 0.2 of 100 notes; the ends are loose. On a
  piano such tools see few wrong keys (4 of 100 planted), so a model that had heard none of the recordings was asked
  besides: it writes 90 of 100 of the notes at their key within 50 ms.
  - **Starts want some 9 ms, not 16:** a hammer speaks sooner than a bow.
  - **An end is held as if by a pedal the set does not give:** beside that model's, 58 to 63 of 100 lie within 0.1 s,
    14 to 19 are late by 0.2 s and more, 3 to 10 early. It cannot be named note by note.
  - **A quarter of the notes run on past their own key's next strike** (91,269 of 361,314, by 0.8 s in the middle),
    and 415 notes that MusicNet's own label has and that sound are left out.
  - **38 s of three recordings stand in no label:** `2391` at 458 to 463 s, `2392` at 160 to 170 s, `2393` from 360 s on.
  - **Seven more solo pianos have no notes there:** `2194`, `2211`, `2227`, `2230`, `2292`, `2305`, `2310`.
- **A violin with a harpsichord** (`2282` to `2285`, 16 minutes; 29 December 2026): notes are missing. MusicNet's own
  label has 369 that this one lacks, 133 of them the violin's, and at least 175 of the 369 sound; in `2282` the violin
  holds a B5 from 88.8 to 95.4 s that is not written.
- **Seven recordings have no labels:** `2194`, `2211`, `2227`, `2230`, `2292`, `2305`, `2310`.
- **It labels MusicNet's ten test recordings as well.** Who keeps them for measuring must take them out.

Nothing else: no note starts after its recording ends, none is written twice for one player, none is left hanging, and
each of the 22 recordings sounds within 25 cents of its keys; but for `2186`, in both.

## Guitar-TECHS

Zenodo record 14963133: 104 takes by three players, 5.02 hours, each as the guitar's direct input, the amplifier's
microphone and a MIDI file. The MP3 files of the head-worn and room microphones were not read.

Found wrong, 10 December 2026:

- **One MIDI file states the wrong tempo.** `P3_music/midi/midi_12.mid` says 120 beats a minute and was played at 140,
  so its notes run on to 47.3 s in a recording of 43.0 s. Read at 140, its lag is -16 ms, as its session's is, and
  stands out by 23; as written none does (under 5). Its keys are then heard in 0.79 of the notes, against 0.40. At
  139.5 or 140.5 its starts no longer meet the sound. Writing 140 in its tempo event mends it.
- **Fourteen of player 2's MIDI files lie on the other side of their sound from all the rest.** In 89 takes the sound
  comes 12 to 32 ms before the MIDI, as a pickup that must first find the pitch would give. In these 14 it comes 38 to
  56 ms after: the chords `Drop3_7`, `Drop3_Maj7`, `Drop3_m7`, `Drop3_m7b5`, all eight of `Set1`, `Set2_Maj7`, and the
  technique `PinchHarmonics`. A shift a file mends it: read a quarter of the take at a time, `Drop3_7`'s lag stays
  within 38 to 48 ms.
- **The finger's touch written as a note** (found 22 December 2026): 783 of the 16,537 notes of 88 takes (4.7 %, 55
  takes, up to 18 % of a chord take's) last under 60 ms and have another struck on the same string within 80 ms,
  mostly at the same key or a semitone off. The direct input rises at the second start, not the first.
- **`P2_chords`' `Drop3_Maj7` has 13 wrong keys** (found the same day): from 168 s the third string (channel 2) is written
  at the second's key, 17 semitones over the bass; the chord has it at 13, and there the direct input sounds.
- **Where one key stands twice at one start on two strings** outside that take (5 notes), the quieter is a ghost (velocity
  10): the louder and longer one is true, the reverse of GOAT's.
- **`P2_scales`' G: the first string is 1.25 s early** (found 22 December 2026): channel 0's 46 notes, in the direct
  input and the microphone alike; the other strings lie right. A move of 1.254 s mends it.
- **`P1_chords`' `Set1_7` is 65 ms early up to 94 s,** 94 of its 188 notes, and right after (found the same day). A
  move of 70 ms mends it.
- **A muted string written as a note** (found the same day): 20 notes that no string sounds, each found silent by two
  readings, the pickup's reading of a finger resting on a string.
- **Some starts are late by a string's own strike** (found 22 December 2026): 142 of the 15,661 notes of 88 takes as
  mended, over half in player 2's chords, 35 to 90 ms after the string's own rise and a strike in the direct input,
  with no strike at the label. The amplifier's microphone has a strike at the earlier place in 97 % of them and at the
  label in 3 %. A move to it mends each; `P2_chords`' `Set1_7` from 15 to 30 s is the densest stretch.
- **The bending takes hold no bend.** Neither player's `midi_Bendings.mid` has a pitch-bend message, so a bent note is
  named by the key it left from. In player 1's, the named key is the strongest of its neighbors in 0.70 of the frames
  of its long notes, where the scales have 0.88 to 0.98.
- **The pitch bends the set does hold say little of the sound.** All 2,226 are in eight of player 2's files: the
  scales `A`, `B`, `D`, `E`, `G` and `Gb` (2,142 of them) and the chords `Set1_Maj7` and `Set1_m7b5`. No file states
  its bend range. The commonest values off center, 682 either way, are a semitone if the range is an octave. Of 14
  stretches of 150 ms or more held at one or two such semitones, 12 sound the key as named and 2 the bent one.
- **Four of player 1's files are not a string a channel.** In `allsinglenotes`, `Harmonics`, `PalmMute` and
  `PinchHarmonics` all 425 notes are on channel 1, where the set's page says a file is annotated per string.
- **Two takes whose named keys are often not the sound's:** player 1's `PinchHarmonics` (0.61 of 99 notes heard;
  player 2's 1.00 of 119) and `P3_music/07` (0.58 of 147). No shift of the keys, from an octave down to two up, does
  much better.
- **One direct input is clipped:** `P2_techniques/audio/directinput/directinput_PinchHarmonics.wav`, with a run of 52
  samples at full scale. No other of the 208 recordings touches it.

Worth knowing:

- **A held chord dies away long before it is stopped,** by some 30 dB in three seconds, and is then damped where the
  MIDI's note ends: a reader that takes the dying for the end calls right ends late. Where a string's stop can be told
  (2,135 of 15,110 notes) 97 of 100 of the ends lie within 0.12 s of it (26 December 2026).
- **217 starts lie 23 ms and more from their string's strike,** 37 of them over 58, most in player 2's chords (26
  December 2026).
- **The formats differ by take.** 102 takes are at 48 kHz, and player 1's `Bendings` and `Vibrato` at 44.1. Player 1's
  other takes are mono, and these two and players 2's and 3's are stereo. Direct input is 24-bit and the microphone
  16-bit.
- **A velocity compares within a take at most.** The median of a file's velocities is 82 to 127 for player 1 (127 in
  most files), 10 to 76 for player 2 and 62 to 127 for player 3.
- **Some notes are the pickup's and not the player's.** 755 of the 18,941 notes last under 30 ms, and 7 have no
  length. They are 341 of 4,430 in player 1's chords and 9 of 4,028 in player 2's.

Found wrong, 22 December 2026, in what the set's pickup wrote as notes (its MIDI, a channel a string):

- **The finger leaving the string.** A note under 85 ms at the end of a longer one on its string, a semitone or two off,
  mostly below: about 350 of the 88 training takes' 15,729 notes, nearly all in the scales, and 71 in the ten takes held
  out. Nothing is struck there: the direct input gains no level.
- **A string the strum brushes.** 35 to 80 ms at a chord's strike, on a string the chord does not use: 127 notes, 79 of
  them in player 1's `Drop3_7` and `Drop3_m7`. In 99 no pitch is heard.
- **A slide written fret by fret.** In player 3's ten pieces of music: 46 slides, each step a note of 30 to 80 ms, none
  struck but the first.

Found wrong, 26 December 2026:

- **The moment a string is struck is written as a note of its own in some fifty places:** a note of 50 to 150 ms at a
  wrong key, or the right key written twice, the first for a tenth of a second. In the natural harmonics the label
  often has only that moment, at the open string's key, and the harmonic that rings on for three seconds is not
  written (9 places; of the pinched harmonics 12).
- **Its chords have notes missing and notes too many.** Each of the 55 chord takes keeps to one kind of chord with a
  fixed number of notes in three or four shapes, so each chord tells what it should have. Of some 2,160 chords 43 lack
  a note that rings as loud as the others, 11 one that is hardly heard; about 50 have a stub of 0.05 to 0.6 s where
  the pick brushed a string; in three a key is a semitone off. The test hears 96.9 of 100 notes known to be there and
  none of 1,081 known not to be.
- **In a slow strum a string's start can be out by 50 to 480 ms:** 37 such, most of them player 2's lowest string,
  which is struck last and written first.
- **Of player 2's chords 37 of 100 notes end in the label while their string still rings,** and 210 of all its notes
  go on a tenth of a second and more after the hand has stopped theirs.
- **Player 2's pinched harmonics are not to be used:** of 132 strokes 17 have no note and 13 a stub, and the squeal
  that rings is not the key that is written.

## GOAT

Zenodo record 15690894, as given on request in December 2026 (`GOAT.zip`, MD5 `00c21e34ee1728aef7e1f00c0d1368bc`): 172
items, each an electric guitar's direct input (5.96 hours in all), five amplifier renders, a Guitar Pro render, and
the tablature as Guitar Pro, text and MIDI, unaligned and finely aligned. The renders were read for their format and
length alone.

Found wrong, 10 December 2026:

- **No path in `metadata.csv` is a file.** Its 2,038 paths read `GOAT/item_0/item_0.wav`, and the archive unpacks to
  `GOAT/data/item_0/item_0.wav`. With `data/` put in, every one is there.
- **Two finely aligned MIDI files are an octave over their sound:** `item_54` (1,977 notes) and `item_95` (1,133).
  Their keys are the unaligned file's moved up by 12, and the unaligned file is right. An octave under the lowest note
  of each moment, the sound stands 4.7 and 0.9 dB over that note (median), where the median item has it 38 dB under.
- **The fine alignment drops the bends.** The unaligned MIDI of 77 items holds 6,376 pitch-bend messages, in 920 moves
  away from center, and no finely aligned file holds one (72 of the 77 have such a file). A bent note is then named by
  the key it left from.
- **It drops notes too:** 94 of the 152 finely aligned files hold fewer notes than their unaligned file, 1,514 of
  112,188 in all, the most in `item_77` (2,758 of 2,899). Keys struck twice at one instant, as a unison on two strings
  is, do not account for it in any of the 94.
- **One pitch written twice (to six times) at one start, with two ends** (found 22 December 2026): 3,021 of the 54,763
  notes of 78 takes, about 2,000 of them with ends over 4 frames apart (median 0.21 s). By the
  direct inputs the shorter end is the true one: 0.17 s after it the pitch has fallen over 12 dB in 35 % of them, 39 % after
  an ordinary end, 5 % inside a held note. So the one
  that ends first is the truer.
- **Muted strokes are written as notes** (found 22 December 2026): the text tablature marks a stroke with the strings
  damped `nfx:dead`, and the MIDI writes it at the string's key all the same: 2,286 of the 51,209 notes of the 76
  takes that have a text tablature (4.5 %, 34 takes; `item_120` 405, `item_94` 278, `item_131` 274). Read note by note
  on the direct input, about one in five still sounds its pitch, a string half damped: those keep their label. 1,811
  are left out from the next round on, each found silent by two readings.
- **One note in eight ends before its string does** (found the same day): an end is the length the tablature writes,
  and the player lets strings ring. 6,469 of 51,742 notes end 70 ms or more early, a median 0.35 s; `item_111` 85 %,
  134 76, 38 73. By the string's own fall 6,331 of them can be moved; a second reading contradicts 473 of the moves.
- **Two takes leave their sound past 58 ms for a stretch:** `item_20` (labeled 45 to 110 ms late, 36 to 168 s) and
  `item_72` (some 50 ms early from about 70 s).
- **Five more leave it for shorter stretches** (22 December 2026, strikes and partials agreeing): labeled 44 to 58 ms
  late in `item_157` (120 to 130 s), `item_79` (125 to 135 s), `item_32` (35 to 50 and 190 to 205 s) and `item_36` (45
  to 55 and 130 to 140 s); `item_170` wanders from 115 to 135 s. The rest of each take holds.
- **Four takes are loose over their whole length** (22 December 2026, each of the 78 takes read note by note): in
  items 27, 40, 119 and 122, 7 to 11 % of the notes that can be told are struck over 58 ms from their label, 2 % in
  the takes that hold. A first reading of that day named items 0, 55, 56, 94, 95, 138 and 167 too, and seven that are
  too short to tell; it was too harsh, for the same reading fails exactly labeled takes where the strumming is dense,
  and they stand but for the stretches named. In `item_55` (10 to 30 s), `item_56` (25 to 35 and 105 to 115 s) and
  `item_167` (5 to 15 and 105 to 120 s) the label is 46 to 70 ms late.
- **The finely aligned file is not the tablature brought to the sound; it is the tablature broken by a search** (26
  December 2026, every note of 67 direct inputs; it is the cause of three entries above: the notes the file drops, one
  pitch written twice at one start, takes loose over a stretch or their whole length). It holds the unaligned file's
  notes key for key and in order, but it lays them on whatever strike its search found: of the 43,578 notes of 67
  items 2,261 lie on the chord before or after or beside their own, 75 to 430 ms off; 385 are missing; and a chord
  struck again is laid on the instant of the next, so that one pitch stands there twice. The shorter of two such notes
  is no truer: it is the stroke before, which has no label where it sounds.
- **The unaligned file is right as it stands, but for one straight line.** Every take was played to a click: recording
  time is the file's time over one tempo ratio (1.0000, 1.0250, 1.0583, 1.1000, 1.2000, 1.5000 and the like) plus 0 to
  28 ms, in all 67 items and in 83 of the other 85 that have an aligned file. The player strays from the click by 14
  ms at the middle, by over 43 in 5 of 100 chords. So the timing of items 27, 40, 119 and 122 is the aligned file's
  looseness and not the player's.
- **The text tablature has the same notes in the same order** in 65 of the 67, with string, fret and marks (dead,
  hammer, slide, bend, palm mute, let ring): which string a note is on says when it must stop.
- **The player does not keep to the tablature by the letter** (134 takes, 5.1 hours). Of 100 chords about one is
  played a stroke earlier or later than it is written (items 87, 109, 114 and 153 most); some 4,200 strikes as strong
  as the take's own are written nowhere, a hand's noise or a string struck once more; and a chord written again is now
  and then not struck at all.
- **A muted stroke is a strike the notes do not show:** some 1,800 strokes of the 134 takes are marked dead in the
  tablature, many with some pitch in them.
- **A string rings open for a tenth of a second after a stopped note,** weaker and lower, as the finger leaves it
  (item 31 at 43.4 s; item 4 throughout).
- **A chord rolled slowly is written on one moment:** 0.1 to 0.3 s from its first string to its last in 7 of 100 of
  the held chords, most in items 9, 104, 36, 114 and 109.
- **Its aligned file stands late:** the label's start comes 22 ms after the string is plucked, by the wave itself, at
  the middle; GuitarSet's exact labels 7 by its microphone and 13 by its pickups, Guitar-TECHS' 8 and 10.
- **The tablature is not what is played** in items 62 (another tuning, one note in four at another pitch) and 110
  (half), and in item 96 from 68 s on.
- **A long chord is written at the end of its roll** (the same day): in chords of three strings or more held a second
  or more (2,069 of 46,769 notes) one string in six is struck over 58 ms before its label, the lowest first, 46 ms at
  the middle and the top one on time. In GuitarSet's chords of that kind 2 % read so.
- **Its own "let ring" is not acted on** (22 December 2026): where the tablature says a note rings (2,625 notes), nine
  in ten of the ends that can be told come before the sound stops.
- **A bent note stands at the fret's key** (the same day): 333 notes the tablature bends, 36 % of them silent at the
  key named. The tablature's own bend values say where each goes (one unit is 50 cents): in 223 of 287 followed in the
  direct input the pitch comes within 45 cents of it, and 108 of those begin bent by 40 cents or more.
- **Two amplifier renders are clipped:** `item_87_amp_5` (28,795 samples at full scale, the longest run 44) and
  `item_34_amp_1` (413, 32). The amplifiers' peaks range from -32.5 to 0.0 dB, the Guitar Pro's from -41.3 to -13.0.
  16 December 2026.
- **20 items have no finely aligned MIDI,** all in the training split: items 7, 15, 21, 25, 26, 42, 45, 61, 68, 70,
  78, 81, 83, 89, 117, 123, 136, 149, 163 and 164.
- **Two finely aligned files run far past their recording:** `item_96`, where 385 of 657 notes start after its 175.3 s
  (the last at 349.4 s), and `item_110`, 288 of 385 after its 26.5 s (the last at 55.1 s). The set's own measure gives
  them 0.24 and 0.68.
- **Four finely aligned files have an alignment score under 0.3 in `metadata.csv`** and stand in the splits with the
  rest: items 43 (0.24), 96 (0.24), 151 (0.12) and 169 (0.0).
- **Five direct inputs are clipped,** by runs of three samples or more at full scale: items 7 (15 samples), 165 (11),
  56 (6), 114 (5) and 39 (3).
- The archive holds 1,078 entries under `__MACOSX/` that are no part of the set.

Worth knowing:

- **A finely aligned start is known to about 50 ms, about a lag of the item's own.** For each of 109,935 notes of 147
  items, where its own key's harmonics rise most within 100 ms of its start. Nine notes in ten lie within 52 ms of
  their item's median. That median, the item's lag, runs from 53 ms before the MIDI to 51 ms after it in the 124 items
  whose notes were otherwise found right. 9 December 2026.
- **The aligned file lays some notes on their neighbor** (23 December 2026, by ear first: a B4 at 0.50 s of item 134 that
  the file strikes at 0.75 s, with the next note). Where the tablature strikes two notes 80 ms or more apart and the finely
  aligned file strikes them within 15 ms of each other, one of the two was moved: 104 notes stand elsewhere than the
  tablature puts them between its neighbors. By the rise of the note's own first three partials 39 of them are struck
  where the tablature has them, 33 where the aligned file does, and of 32 the sound does not say. Most in items 98, 72, 65,
  145 and 133.
- **A velocity says nothing.** Every note of the finely aligned files is at 100, and 167 of the 172 unaligned files
  hold one value.
- **The test split is seven items, and none shares a tablature with the training split.** Within the training split,
  eight pairs share half or more of their runs of sixteen notes: items 89 and 149 (0.93 of the smaller's), 83 and 163
  (0.89), 67 and 94 (0.87), 135 and 141 (0.82), 117 and 123 (0.78), 23 and 77 (0.70), 30 and 159 (0.65), 44 and 100
  (0.64).
- Items 62, 76, 104, 114, 134 and 160 have no text tablature. Items 5, 25, 43, 69, 82 and 102 hold under 20 notes. The
  direct inputs of items 115, 133 and 147 are stereo, and the rest mono.

## MAESTRO v3.0.0

`maestro-v3.0.0.zip` (108,445,099,632 bytes), read a member at a time, each member's CRC checked against the zip's own:
the CSV, the MIDI zip, and the train and validation recordings of 2004, 2006, 2009, 2014 and 2018; the test split was
not read. Each recording is a Yamaha Disklavier's, its MIDI taken on the keys as it was played.

Read on those five years' 504 train and validation recordings (114.4 hours, 3,817,899 notes), 2004 and 2018 on 12
December 2026 and the others on the 14th, and nothing found wrong. Each was read in two cuts of 90 s, 20 s in and 20 s
from its end (961 cuts, a short recording one): the median rise of its notes on the sound lies 0.0 ms from their
starts (at most 11.6 ms off in any cut), their own rise lies within a frame (11.6 ms) of them for 0.35 to 0.88 of them
against 0.08 to 0.20 at random times, and their key is heard at their start for 0.75 to 1.00.

Worth knowing:

- **Two rates:** the recordings of 2004, 2006, 2009 and 2014 are at 44,100 Hz and 2018's at 48,000 Hz, all 16 bits on
  two channels.
- **A key's release is not where its note ends:** 517,023 of 2004's 762,936 notes (67.8%) sound on past their key's
  release, held by the sustain pedal, a median 0.28 s (90th percentile 1.01 s); in 2006, 2009, 2014 and 2018 it is
  69.5%, 66.6%, 65.1% and 61.2%, a median 0.26 to 0.28 s. A label that ends a note at its note-off ends two in three
  early; ended where the pedal next rises, cut at its key's next strike, it ends where the damper falls.
- **In dense pedaled playing a random time finds a rise near most notes:** within four frames for 0.38 to 0.56 of
  them, so the share of a recording's notes that rise near their start says how dense its playing is, not where its
  MIDI lies.
- **Keys 89 and up have no dampers** (2.4 % of the notes; 22 December 2026): 0.6 s after the key is let go 73 % still
  stand within 20 dB of what they were, against 40 % at keys 85 to 88. At 51 to 63 of 127, the half pedal, 36 % of the
  notes have no clear stop.
- **Some presses make no sound:** at most 0.2 %, all struck under 10 of 127. Read again on 233 recordings (25 December 2026):
  5,988 notes struck under 10 of 127 rise in their key's own partials by 3.4 dB in the middle, places where the key was not
  pressed by 4.3, ordinary notes by 13.9. As a group they are not in the sound; one by one that reading tells little.
- **Some keys are only brushed** (23 December 2026): of the 1,392,290 notes of 2004's and 2018's 173 training
  recordings 3,533 (0.25 %) are held under 11.6 ms by the key in the set's MIDI, struck at a median 35 of 127, nine in
  ten under 59. A label in frames of that length gives the 1,555 of them that no pedal holds no length at all; those struck
  under 35 rise no more than places without a press, and of those struck at 50 and more half are heard.
- **Three of the 504 are clipped,** for a moment: 2006's `18_R1 ... Track04` (a run of 6) and `24_R1 ... Track05` (3),
  2014's `16-18_R1 ... 16_R1--1` (5).

## ChoraleBricks v1.1.0

The archive `01_AudioAndAnnotations.zip` of Zenodo record 20849469: 193 takes of one player each under `tracks/`, ten
chorales on 13 wind instruments, 2.17 hours, every one 44.1 kHz mono 16-bit, each with a table of its notes (9,097 in
all), an F0 file and an alignment table. The conducting videos were not read, nor the sheet music but for the pitches
its CSV tables hold.

Found wrong, 16 December 2026:

- **Six takes name a performer the set does not list.** In `metadata_tracks.csv`, `performer_1` (4 takes: `01_fh`,
  `01_tp`, `02_fh` and `02_tp`) and `performer_3` (2: `03_bar` and `04_bar`), all of
  `Vulpius_DieHelleSonnLeuchtJetztHerfuer`, are not in `metadata_performers.csv`, whose names run from `performer_01`
  to `performer_11`. `performer_01` plays the other 36 flugelhorn and trumpet takes, and `performer_03` 15 of the
  other 22 baritone ones, so a zero is likely missing.
- **A take an octave under its notation does not say so.** All 26 notes of `Vulpius_ChristusDerIstMeinLeben`'s
  `01_bar` have a `pitch` 12 under their `pitch_written`, and its `comments` field is empty, where 21 other takes have
  "Octave lower than notated" or "Octave higher than notated". Five more takes play a few notes an octave low with no
  word of it: `Crueger_AufAufMeinHerzMitFreuden`'s `03_bcl` (10 of 54), `04_bcl` and `04_bs` (1 of 51 each),
  `Jan_DuGrosserSchmerzensmann`'s `04_tb` (1 of 53) and `Vulpius_ChristusDerIstMeinLeben`'s `04_bs` (1 of 26). The
  tables' `pitch` is what sounds in all of them; only the comment is missing.
- **Nine notes start before the one before has ended,** by 3 to 35 ms, in eight takes of instruments that sound one
  note at a time. By each note table's own times, at the later note's start:
  - `Anonymous_AusMeinesHerzensGrunde`: `02_as` at 44.780 s, `04_tba` at 11.099 s
  - `Crueger_AufAufMeinHerzMitFreuden`: `01_fl` at 9.639 s, `01_tp` at 43.503 and 44.153 s, `04_tba` at 21.507 s
  - `Drese_JesuGehVoran`: `02_as` at 26.041 s; `Gesius_DuFriedensfuerstHerrJesuChrist`: `03_bar` at 18.588 s;
    `Jan_DuGrosserSchmerzensmann`: `02_fh` at 12.492 s

Nothing else: no recording is held twice (by hash) and none is clipped (the highest peak of `tracks/` is -0.4 dB),
every path of the metadata is there, no note outlasts its recording, and every alignment table has its note table's
notes.

Worth knowing:

- **A note's key is the score's, and a note may sound nearer the next one.** By the tables' `pitch_dev_cents`, 60 of
  the 9,097 notes lie over 50 cents from their key, 40 of them among the tuba's 466. The furthest are 99 cents over
  (`Drese_JesuGehVoran`'s `04_tba` at 19.24 s, `Vulpius_DieHelleSonnLeuchtJetztHerfuer`'s at 3.75 s) and 124 under
  (`Crueger_AufAufMeinHerzMitFreuden`'s `04_tb` at 26.06 s).
- **A start lies some 10 ms after the change it names.** At 2,927 changes from one key to another with no rest
  between, the first six harmonics of the new key take over from the old one's a median 10 ms before the labeled
  start, and within 20 ms of it in nine in ten; the tuba's, only 46, within 41. At two more no such moment was found
  within 0.15 s.
- **An end lies where the sound ends.** Before a rest of 0.25 s or more (1,016 notes, all but 9 read) the level has
  fallen 20 dB a median 6 ms before the labeled end, from 42 ms before to 60 after in eight in ten.
- The velocities are 100 (7,955 notes) and 102 (1,142) and say nothing of how loud a note was played.
- **One take's starts are not its sound's** (found 22 December 2026): the 28 notes of
  `Vulpius_ChristusDerIstMeinLeben`'s `03_bar` lie up to 150 ms from the sound, 64 % within 58 ms, where the 138 other
  recordings read 82 to 100. Leave it out.
- **Three low E's of one trombone sound flat** (found 22 December 2026): `CruegerAufAu-04_tb` at 9.57, 22.45 and 26.06
  s, played 75 to 140 cents under the note, so nearer the key below. No other key of the 973 takes made from the set
  is wrong.

## KRAISLER v1.0

Zenodo record 21082251: 20 cuts of pieces for violin and piano, 25 minutes, each as the violin, the piano and their
mix, dry and with two rooms' sound (180 recordings, 44.1 kHz 16-bit), the violin's notes as a table (3,428) and the
piano's as a Disklavier's MIDI.

Found wrong, 16 December 2026:

- **One cut's piano MIDI lies 27 ms before its sound:** `performance_midi/02_PF.mid`. Of 42 notes that start alone
  (none in the 0.12 s before, and struck at over 25 of 127), the power of a note's own first three partials in
  `02_PF_dry.wav` comes half way up a median 27 ms after its note-on, 22 to 37 ms in nine in ten. In the other 19 cuts
  that median lies from 5 ms before to 7 after. The whole file's lag against the onset curve says the same: 30 ms,
  against 0 to 10. A shift of the file mends it.

- **One run of cut 08 is not what the table says** (found 22 December 2026): from 53.1 to 55.1 s the violin climbs by
  semitones, 59 to 91, and the table holds 21 other notes there. Left as it is until the set is made again: 2 s of one
  cut, 0.01 % of a round's windows.

- **Cut 12 is loose throughout** (found 22 December 2026): 32 % of the violin's notes that can be told are struck over
  128 ms from their label, where the ten other cuts read alone have 5 to 11 %. Leave it out.

- **In chords of three and four strings the table holds notes the bow has left** (found 23 December 2026): a bow
  sounds two strings at once, and the low ones stop 0.2 to 0.8 s before their labels in cut 04 at 45.1 and 48.8 s and
  in cut 08 at 41.1 and 45.6 s; at 48.8 s the upper two begin 0.2 s after theirs; one note of cut 08's chords at 47.9
  and at 50.0 s and the lower note of an octave in cut 20 at 58.9 s are hardly heard.

- **Ten starts, or groups of them, are written 128 to 232 ms from the sound** (found 26 December 2026, by two or more of
  four readings, in the eleven cuts for a violin alone): in cut 01 at 4.2 and 52.5 s, 04 at 0.8, 07 at 54.7, 56.0 and
  57.8, 10 at 1.5, 16 at 40.7 and 43.3, and 20 at 10.3 s.

- **A quarter of its ends before a gap come while the violin is at its full level** (26 December 2026): cut 04 writes
  stubs of 50 to 70 ms for notes the bow holds for 0.2 to 0.3 s, cuts 08 and 20 end many a note early by as much; and
  at 13 notes the wave stands a key or two from the one written (cuts 04, 06, 08, 16 and 20).

Nothing else: no recording is held twice (by hash), none is clipped (the highest peak is -0.9 dB), the nine recordings
of a cut are of one length, every path of the metadata is there, and no note of the violin outlasts its recording.

Worth knowing:

- **Each cut's table has a lag of its own, and it wanders inside a cut** (26 December 2026; the ten cuts read for a
  violin alone, 1,482 notes, by each note's own partials and by when the wave comes to its period): the sound comes 8
  to 30 ms after the labeled start in cuts 01, 04, 06, 07, 10, 11, 15 and 16, 13 ms before it in cut 08 and 35 before
  it in cut 20, there 40 ms from 10 to 30 s and none at 45. A first count had said some 25 ms for all: at 1,815 places
  where one note follows another with no third near, the first three harmonics of the new key take over from the old
  one's a median 25 ms after the labeled start, within 65 ms of it in nine in ten. By cut the median runs from 0 to 45
  ms, but for cut 20, where the sound changes 25 ms before (77 places). At 19 of the 1,815 no such moment was found
  within 0.2 s, at most three in a cut. Double stops are on their keys (23 December 2026): in the eleven cuts read for
  a violin alone about one note in nine sounds together with another for 58 ms or more, and by each note's partials
  that the other does not share, 94 % of those that can be told stand highest at the key written, 93 % of single
  notes; a second reading, of 50 notes that share 0.14 s or more, finds none higher at a neighboring key. The upper
  note of an octave has no partial of its own and cannot be told.
- **A violin note's end is mostly the next note's start:** 1,906 of the 3,428 end within a millisecond of it, so such
  an end is the score's and was not taken from the sound.
- **The violin's table is nearly the score's part, not quite.** Counted by key, whatever the order, with tied notes as
  one: of the 3,444 notes of the cuts' `_VN.musicxml`, 50 are not in the tables, most in cuts 02 (9), 16 (8), 08 and
  18 (7 each), and 34 of the tables' notes are not in the score, most in 08 (11). Cuts 02, 16 and 18 hold grace notes.
  Which of the two was played was not heard.
- Every violin note's velocity is 127, so the set says nothing of how loud one was played.

## Expressive Solo Violin

Zenodo record 5765676, version 1: one violinist, nine excerpts, each played flat ("deadpan"), as usual ("normal") and
exaggerated, 27 takes, 22.1 minutes, on a near microphone (`_1`), a high one (`_2`) and a stereo pair (`_LR`), 81
recordings, 44.1 kHz 16-bit; tables of notes for 16 takes, 1,121 notes.

Found wrong, 23 December 2026:

- **Eight tables hold no pitch.** The `_exaggerated_2.csv` files have three columns (start, pitch in Hz, length), the
  `_normal_2.csv` files two (start, length), and nothing says so. The keys can be taken from the same excerpt's
  exaggerated take, whose notes come in the same order: of 563 notes 549 sound at the key so found.
- **Every start lies some 12 ms after its sound.** By how a note's own partials rise, the middle of each of 11 takes
  is 12 ms early, of the others 6 to 17, of `06_normal` 29.
- **One take's starts are loose:** `06_normal_2.csv`, 73 % within 58 ms of the sound and 39 within 29, where the other
  15 together read 95 and 86.
- **One name in two spellings:** the recordings of take 09 as usual are `09_Normal_*.wav`, its table `09_normal_2.csv`.
- **Double stops of which one note is written:** `06_exaggerated_2.csv` and `06_normal_2.csv` close on four (62 with
  74, 63 with 73, twice, by the set's `DvorakSonatine2.mscz`), and hold the lower notes alone; in the exaggerated take
  from 39.2 to 51.3 s. No other excerpt's score has one.
- **A note of 1 ms:** `09_normal_2.csv` at 41.610 s.
- **Notes the tables lack, by the scores that ship with the set** (24 December 2026). Ten grace notes: key 74 in
  `01_exaggerated` at 27.1 s and `01_normal` at 26.2; 71, 78 and 76 in both takes of excerpt 04 (1.5, 26.2 and 35.0 s;
  2.5, 26.0 and 34.2); 76 in both of 09 (22.8, 21.1). Five others, each in a normal take: 66 in `01` at 38 s, 77 in `04`
  at 28.5, 82 in `05` at 12, 74 in `09` at 38, and the close of `04`.
- **Two notes under one label,** the same key struck twice: `02_normal` from 21.69 s (57), `03_normal` 24.51 (79),
  `04_normal` 25.63 (76), `09_normal` 39.09 (71). The sound shows the second stroke inside each but the third.
- **One note written twice:** `01_exaggerated_2.csv` at 22.94 s (76).
- **Forty-nine labels hold a further stroke or a gap** 0.1 s or more from their ends: the bow's noise rises by 12 dB
  while the partials dip by 4, or they dip by 8, on all three microphones at once.
- **A note between two keys:** 77.5 in `04_exaggerated` at 28.4 s, for 0.7 s; 88.5 at 44.8.
- **Twenty-six starts 60 to 178 ms from their sound,** each seen in a picture of it (24 December 2026), by take, the
  second as written and the ms from there to where it sounds: `01_exaggerated` 22.9 (+135), 22.9 (+143); `01_normal`
  15.5 (+92), 33.0 (-67), 36.6 (-129); `02_exaggerated` 23.8 (-78), 36.3 (-139); `02_normal` 8.9 (-82), 23.9 (-84);
  `03_exaggerated` 33.8 (-71); `04_exaggerated` 1.6 (+108), 21.7 (-109), 35.1 (+99), 39.5 (-101), 44.0 (+178), 44.8
  (+106); `05_exaggerated` 17.5 (-60); `05_normal` 22.8 (+166); `06_exaggerated` 37.4 (-83), 48.3 (-82), 53.6 (-76);
  `07_exaggerated` 43.7 (-83); `07_normal` 40.3 (-116); `09_exaggerated` 32.2 (-64); `09_normal` 16.5 (-60), 27.0
  (+86).
- The record does not say that the nine flat takes and excerpt 08 have no notes, nor name the pieces: by the scores
  they are Dvorak's Sonatina op. 100, Elgar's Chanson de Matin and Chanson de Nuit, and Granados's violin sonata.

Worth knowing:

- Of the 1,105 notes that can be read 99 in 100 or more stand at their key, over a bar that one key in twenty nobody
  plays passes; the player is tuned 4 to 11 cents over A440.
- **The ends follow the sound:** 67 % of the falls that can be seen lie within 58 ms of the labeled end, 30 by chance.
- The three recordings of a take run in step within 2 ms.

Nothing else: no recording is held twice (by hash) and none is clipped (20 touch full scale).

- **Eight of the nine flat takes, which the set ships without notes, can be given their sisters'** (29 December 2026):
  562 notes, 6 minutes, were laid from the normal and the exaggerated take by the sound; of the 486 that both say, 476
  lie within 58 ms of each other. Excerpt 08 has no score in the set to lay.

## Annotated Hardanger Fiddle

The OSF project 935dq, version 1.0 with what was added by March 2025: 20 Norwegian fiddle tunes by three fiddlers
(`P`, a professional, twelve; `S1` and `S2`, students, four each), each as usual, angry, happy, sad and tender, and
one tune more, `Baggen` (`P2`): 102 recordings at 44.1 kHz, stereo, 16 to 32 bits, 40 remastered copies, and tables of
notes (start, end, pitch as a key with its fraction) for 69 of them, 117.6 minutes.

Found wrong, 23 December 2026:

- **Two strings on one pitch are two notes in the table.** 3,685 of 53,805 rows start within 30 ms of another of the
  same key or while it goes on for over 0.1 s more. Where such a second note starts inside the first, a strike shows
  in 14 of 100, and in 13 of 100 for keys nobody plays. Nothing in the table marks them.
- **`Strandaspringar.csv` and `Tjednbalen.csv` lack short ornaments** that `_M.csv` and `_S1.csv` beside them hold: 44
  and 66 notes, a middle length of 0.1 s, of which 61 and 59 % stand at their key in the sound. The tables of the four
  moods of both tunes have them.
- **Notes of no length,** 12 ms or less: 33 in the twelve `_S1.csv`, 12 in `_S2.csv`, 7 in `_M.csv`, and 13 in the
  tables that go with a take of its own.
- **`Baggen.csv` belongs to `Baggen_dry.wav`,** which nothing says, and covers 60 s of its 67. `Baggen.wav` is the
  same playing from 0.73 s on, 121 s long. The table holds written keys: the sound lies 13 cents under them, where the
  other tables give the pitch as it sounds.
- **A low string that sounds and is not written, or is written an octave too high:** 52 notes of 0.13 s to 2.4 s in 24
  of the 69 takes, mostly at the open strings 59 and 60 while 71 or 72 is written; as loud as at least one in ten of
  the take's written notes of that key, and risen by 10 dB or more as they begin.
- **The rows of `vossarull.csv` are out of order:** 126 of 504 start before the row above them.
- **Thirty-four starts 59 to 245 ms from their sound,** of 50,174 read (24 December 2026), each looked at in a picture; `?`
  where the picture does not settle it. By table, the second as written and the ms from there to where it sounds:
  `Godvaersdagen_happy` 65.9 (-59); `Godvaersdagen_sad` 133.2 (+61); `Godvaersdagen_tender` 81.4 (+158), 156.5 (-69);
  `GroHolto_angry` 28.3 (-109); `GroHolto_sad` 45.7 (-117), 47.4 (-115), 49.7 (-86?); `GroHolto_tender` 72.6 (-79);
  `Klunkelatten_happy` 1.8 (+245); `Klunkelatten_tender` 19.6 (+117); `Kongelatten_tender` 51.7 (-72);
  `Langaakern_angry` 37.8 (-107?); `Langaakern_sad` 47.2 (-79); `Perigarden_happy` 14.8 (+162), 28.0 (+167);
  `Perigarden_sad` 54.1 (+221), 68.1 (-65); `SigneUladalen` 41.9 (-100?); `Silkjegulen` 55.4 (+116); `Solmoy_angry`
  25.1 (-69), 56.2 (-72); `Solmoy_happy` 58.5 (-79); `Solmoy_sad` 2.1 (+101), 3.2 (-89), 12.0 (-102), 20.2 (-221?),
  83.2 (+70?); `Solmoy_tender` 9.8 (-115?); `Spretten_angry` 19.2 (-61); `Spretten_sad` 8.3 (+192); `Tjednbalen_sad`
  32.5 (-75); `Toingen_tender` 15.2 (-62); `Valdresspringar` 22.6 (+81?).
- **Two kinds of table:** the professional's have a line of names first and 13 or 14 columns, the students' no such
  line and five.
- **Names that do not match:** the usual take is `<tune>_original.wav` for eleven tunes of `P` and `<tune>.wav` for
  `Fuglesangen` and the students, its table `<tune>.csv` for all; `Vossarull.wav` goes with `vossarull.csv`.

Worth knowing:

- **The starts are the best of any recorded strings read here:** by how each note's own partials rise, the reading's
  own misses taken off, 0.94 (0.92 to 0.95) of the professional's lie within 58 ms and 0.89 within 29; labels made
  exactly read 98 and about 90 there, KRAISLER's violin 87 and 65.
- **The ends follow the bow, not the string:** 58 % of the falls that can be seen lie within 58 ms of the labeled end,
  24 by chance; an open string rings on after it, for seconds at times.
- **A take has a tuning of its own,** -29 to +19 cents off A440, and is steady within 3 cents. 1.4 % of its notes lie
  over 35 cents from any key of that tuning.
- Nine tenths of the time two notes are written at once, and 98 to 100 in 100 of them stand at their key.
- The students' other 32 takes have notes in the set's older release, whose license is not stated.
- **The remastered copies run in step with the takes they come from,** 39 of 40; `Valdresspringar`'s begins 1.045 s
  later in the playing, so its take's table lies that much late on it.
- **The first notes of three takes stand before their recording's playing begins** (25 December 2026): `Klunkelatten`,
  played sad, is played from 2.45 s, and four notes are written from 2.03 s on (keys 75, 74 and 73 twice; the first of
  them, to 3.67 s, does sound from 2.45); `Spretten`, sad, from 2.08 s, four from 1.52 (72, 83, 84, 83); `Spretten`,
  tender, from 1.25 s, four from 0.95 (the same keys). Before the playing the recordings hold their room alone, 45 to
  60 dB under full scale. Asked of every take of the set by its first notes.
- **A note of ten seconds that nobody plays** (25 December 2026): `Spretten`, played angry, key 85 from 1.01 to 10.90
  s, begins 0.9 s before the playing, and from there on its key lies 8 to 35 dB under the keys beside it at every
  place asked, one each half second; the longest other note of the take lasts 0.8 s. No other note of 0.8 s and more
  in the set's takes read so.

Nothing else: no label starts after its recording ends, and no recording is held twice (by hash); of the remastered
copies see above.

- **The students' moods, which this release ships without notes, can be given their usual take's** (29 December 2026):
  for `S1`'s and `S2`'s eight tunes in four moods, 32 takes, 33 minutes, 15,805 notes were laid from the usual take
  onto the mood by its sound. Tried first on eight takes of `P` that a hand has marked both ways: 97 of 100 carried
  starts lie within 58 ms of the hand's, 92 within
  29. Ornaments a player puts into one mood alone are not in them, some 4 beside every 100 notes.

## Virtuoso Strings

Version 2.2 of github.com/arme-project/virtuoso-strings at commit b9f35a5a, its sound from the Google Drive folder the
release links to: a professional string quartet, a microphone on each player: 746 recordings of one player each, 44.1
kHz, 16 bits, one channel, 11.96 hours, and starts, without keys or ends, for 410 of them.

Found wrong, 24 December 2026:

- **One start for a chord.** In the trio (`T-ED-*`) the printed page has two and three strings under many of the
  violin's and the viola's starts, and the tables one time each; of the violin's twelve tables six hold 158 starts and
  the others 174 to 198 for the same page.
- **One table looser than its part:** `VC-Q-JH-VN1-SP-1.txt`, 76 % of its starts within 58 ms of the sound, where the
  cello's other 71 takes of the Haydn read 96.
- **The number of starts differs by a few between takes of one page:** of the Haydn's four parts 50 to 55 of the 72
  takes hold the same count, the others one to five more or fewer.
- **Seventy-two file names stand in two folders each,** among the duets: `VN1-D-AM-A-NR-10.wav` and others, another
  recording with another partner in each.

Worth knowing:

- **The starts are close to exact:** by how each note's own partials rise, the reading's own misses taken off, 96 to
  100 % of a part's lie within 58 ms and 84 to 97 within 29.
- **A take's players run in step** within 2 to 9 ms, the way of the sound between them, and each microphone holds the
  others 27 to 40 dB down.
- **It is little music:** 72 takes are the same 48 bars of Haydn, by who leads and in three ways of playing.

Nothing else: no recording is held twice (by hash) and none is clipped (6 touch full scale).

## CCOM-HuQin

Zenodo record 11387046, version 2.0.1: 57 excerpts of Chinese bowed fiddles by seven players, 77.4 minutes, 48 kHz,
32-bit floats, one channel, 10,101 notes (start, pitch in Hz, length) made with the program Tony; and 11,995 clips of
single gestures, of which more below.

Found wrong, 24 December 2026:

- **Tables of two kinds:** 11 of the 57 `-onset.csv` files have no first line of names;
  `Shuang_Sheng_Hen-part2-onset.csv` has a comma too many in every row and a byte that is not UTF-8.
- **One label over two notes, or over a slide:** 2,066 of the 10,101 notes lie within 60 cents of their pitch for less
  than six tenths of their length, or for less than half of their first 0.12 s, by the set's own pitch tracks.
- **Metadata that does not find its file:** some pieces of `metadata-v2.0.csv` are spelled otherwise than their
  folders (`Henan_Bang-zi_Qiang`, `Chuan_Diao`).

Worth knowing:

- By how each note's own partials rise 85 % of the starts lie within 58 ms and 78 within 29; by piece from 50 to 100,
  the slow ones least, since their notes are slid into.
- Each piece is tuned for itself, 35 cents under A440 to 48 over.

- **The single clips** (`SinglePT`, 29 December 2026; every one read for its pitch): the set gives each a way of
  playing, in its name, and no key, start or end. Read from the sound, 3,523 of the 11,995 hold one stroke on one key,
  28 minutes, half of them under 0.2 s. The others hold more than one note, slide, or have one of these faults, which
  the names do not tell:
  - **Struck or bowed twice, 441 clips:** a hit more than 40 ms before the note, or a level that gives way by 6 dB
    inside it and comes back.
  - **Cut at the start, 305 clips:** the file begins with the stroke already sounding.
  - **On an open string the lowest tone is weak,** so a reading by the period says the octave over: 149 clips, by
    whether the overtones stand that only the lower key can have.

## MOSA, its violins

Zenodo record 11393449 (music with motion data and annotations), its violins alone: 470 takes by 15 players of
fourteen pages (Bach BWV 1004 and 1006, Beethoven op. 24 and op. 30 no. 1, two songs from Taiwan, Elgar's Salut
d'amour, Mendelssohn's concerto, Mozart's third), one to three takes a player. 465 have a recording, 19.1 hours at
44.1 kHz, 16 bits, one channel; the notes are the tables
`*_align_notetime.csv`, 228,773 for those takes. Its motion data and its piano were not read.

Found wrong, 29 December 2026:

- **Five takes have notes and no recording:** `ba1_ev02_t1`, `ba1_yv01_t3`, `ba1_yv02_t1`, `de1_yv07_t2`, `me4_yv06_t1`.
- **Six takes play what their table does not have,** 20 to 54 notes of 100 doubted by two tools together:
  `be4_yv02_t3`, `be4_yv04_t3`, `be4_yv10_t3`, `el1_yv08_t1`, `_t2` and `_t3`.
- **3,573 notes end at or before their start,** by the tables' own columns.
- **691 notes in 15 takes begin behind the end of their recording,** most in `be6_yv01_t1` (260), `be6_yv04_t1` (195)
  and `be4_ev01_t1` (110).
- **The aligner filled in what it did not find:** 109 stretches in 91 takes stand at one exact pace, beside the music
  or behind it, most at a take's end; the longest are the last 45 to 55 s of `be4_ev01_t1`, `_ev01_t2`, `_ev02_t1`,
  `_ev04_t1` and `_ev04_t2`.
- **A key that hardly another take of the page has:** at 6,315 of 231,469 notes (2.8 of 100) a take's table has a key
  that one take in four at the most has there, and lacks the one that three in four have; half lie a semitone off.
  Asked of the sound, 1,514 play the page's key and 2,714 the table's own, which is the player's; 2,083 cannot be
  told. No tool that reads a take by itself names such a note.
- **The starts are loose:** two tools together doubt 15.5 of 100 as shipped, against 0.6 to 2.7 for violins marked by
  hand; 28,707 lie elsewhere by both.
- **The pages' grace notes are in no table:** the sheets that ship with the takes have 2,314; 1,084 of them are heard.

Worth knowing:

- **Notes run on into the next:** in 11,900 places a note runs on into the next by over 60 ms, and the table does not
  say which of them are two strings at once.
- **A key bowed again** is loose or missing in the tables: some 5,200 places, and 2,200 strokes lie inside one held note.
- **It is little music for its hours:** each page is played some thirty times over.
- 463 of the 465 recordings touch full scale; whether they are clipped was not read.

## Children's Song Dataset

Zenodo record 4916302, version 1.1: 50 songs in English and 50 in Korean by one professional singer, a woman, alone,
each song in two keys: 200 recordings of 44.1 kHz in stereo, 4.9 hours, 30,256 notes made by hand, a syllable a note.
Read whole against its sound on 24 December 2026, every note of every take.

Found wrong, 24 December 2026, each by how many were put right:

- **A take's own lag:** 89 of the 200 takes lie to one side of their sound by 15 ms or more, the most by 60.
- **Starts:** 2,529 of the 30,256 moved to where the voice comes in; as shipped 84 of 100 in English and 90 in Korean
  lie within 58 ms of it, 95 and 98 within 93.
- **Ends:** 3,148 moved. The set's ends hold the last consonant: the voice stops 58 ms or more from one in ten.
- **Keys:** 213 put right, 7 in 1,000; no octave is wrong.

Doubtful, and left out: 146 stretches, 38 s, in which a key is neither clear nor held, a second key stands inside one
note, or a note has no voice.

Worth knowing:

- **One singer.** It teaches words, repeated notes and whole songs in one voice.
- **She slides into notes:** of the 9,296 notes after a pause one in nine comes up from under its key, over 0.19 s in
  the middle. The label begins with the voice, as VocalSet's do; a reader that looks for the key's own sound calls such
  a start late.
- **Half the songs share a tune** with a song in the other language, or two songs one tune: a song held out needs its
  sister held out too.
- The backing track she sang to is not heard: her pauses lie 76 dB under the voice and hold no pitch.
- The archive holds no licence file and no readme; the licence is the record's own field, CC BY-NC-SA 4.0.

## RWC Music Database

The sound of five parts, as downloaded on 22 December 2026, with the notes, beats and pitch curves of its
`annotations` archive: 328 tracks, `RWC-C` classical (61), `-G` genre (102), `-J` jazz (50), `-P` popular (100), `-R`
royalty-free (15); 1,967,942 notes in 2,920 lines, a line a player. Every line was read against the sound, start by
start where it could be.

**As shipped its scores are not labels.** The notes were typed as a score is and moved onto the recordings afterwards.
Each fault below is found in the files as they come; all were read on 22 December 2026.

Found wrong, what is written:

- **Drums filed under another instrument:** 76 lines, 77,550 hits, on a melodic channel under a piano's or a guitar's
  program.
- **The singer an octave or two over the voice:** 146 of 181 lines. `metadata_mapping_vocals.csv` says so rightly, but
  for `C047` (an octave; the table says none) and 105 notes of `P003`, `P005` and `P031` that jump an octave against
  the set's own pitch curve. Backing voices the table does not hold: `P046`'s line 13, `P047`'s 9, `P074`'s 4,
  `G067`'s 15 and `G100`'s 5 are an octave over too, and twenty more cannot be told.
- **Sung keys and starts:** against the pitch curve 1,030 of the main singers' 34,781 notes in P are on another key
  than is sung, and some 800 stand 0.02 to 0.3 s aside. Where the sound can tell, the curve is right in 299 of 309.
- **Sung notes held past the voice,** as long as the score says: 5,245 in P by the curve, by 0.1 s to several seconds.
  `G045`'s choruses hold two notes 4.6 and 3.7 s where the voice stops after 2.6 and 1.3. The other parts have no
  curve; the sound finds a third of theirs.
- **One key twice:** 144,871 notes begin within 30 ms of the same key in another line of their family (left and right
  guitars, two violins) or in their own. 7,990 drum hits are another line's too.
- **The sustain pedal is there and the notes do not hold it:** two in three of C's piano notes, half of G's and a
  quarter of J's are let go with control 64 down and written to the key's end. The pedal is real and in step with the
  sound but in 4 acoustic and 4 electric pianos and `J020`, where it stays down 203 s.
- **The pitch wheel does not belong to its notes:** the notes were moved onto the recordings and the wheel was not.
  The key as written is right in five of six notes the wheel would move.
- **Notes of no pitch or no sound:** 829 damped strums in `J006` and `J007`, 1,010 in `G023`'s second line; 167 notes
  past a recording's end; 294 of 2 ms or less.
- **Lines misnamed or no instrument:** some forty, most of them synthesizers named for a guitar, a wind or a piano, or
  under its program. `C042`'s HARP is a piano, `P033`'s KANE a strike of no pitch, the CONTRABASS of `G046` to `G048`
  a plucked bass. `G083`'s SE, 309 "drums", is the hand on a guitar's body, and so are `G082`'s and `G084`'s. `G014`
  and `G015` hold a rapper; `G080`'s drums are a tabla on a floor tom's and a ride's keys. Key 26 in `G100`'s line 17,
  `P085`'s 10 and `P086`'s 12 is a finger snap. `C038`'s PIZZ is its second violin.
- **`J045`'s bass:** keys 40 to 45, 91 of 202 notes, sound an octave under.

Found wrong, when it is written:

- **Each player has a lag of its own,** up to 93 ms, and within it the starts are loose. As shipped the starts within
  58 and 29 ms of the sound are 86 and 61 % in R, 92 and 71 in J, 93 and 74 in C, 87 and 62 in G, 81 and 51 in P. A
  steady lag can be taken off; looseness cannot.
- **Whole tracks of P and G are early,** 81 of them by 8 to 44 ms, and nine run at another speed than their recording
  (`P010` from 105 ms early to 31 late).
- **Tracks whose labels do not follow the sound:** `C004`, `C009`, `J044`. `G097` to `G099` are tuned 40 to 45 cents
  under A440, `G099` a semitone over besides.
- **Stretches off in tracks else in place:** `C003` 14 to 25 s, `C010` from 170, `C030` 200 to 230, `G029` from 60,
  `G036` from 255, `G039` 88 to 98 and 168 to 174, `G061` 110 to 160, `G072` 5 to 20 and 95 to 120, `G074` from 230,
  `G085` 45 to 55, `J006` to 12.8, `J007` 110 to 170, `P010` to 15, `P038` to 26 (written at 96 beats a minute, played
  at 100), `P093` 188 to 208; `G096` has no label for its singer from 114 s, `G095` none for much of its voice and
  strings.
- **Beats:** 20 to 40 ms late in `R006`, `R011`, `R012`, `R014`, `J016`, `J021`, `J023`, `P036`, `P039`, `P098` and
  `P100`; `C005`, `G077`, `G079` and `G085` have 20 s or more of notes and no beat. The rest stand on the sound.

**What is left once all of that is mended:** 353 of 2,816 lines (the drums' by the middle of their hits), a fifth of
the pianos' notes, under a tenth of any other pitched player's and no singer's, hold their starts note by note. 939
lines are too covered by others to be read at all, which is no clean result. **41 tracks are right in every line:**
`C013`, `C022` to `C038`, `G058`, `G059`, `G062`, `G063`, `J001` to `J005` and `J009`; 36 are a piano alone. `G082`
and `G084`, a guitar alone at 21 and 13 notes a second, are too dense for this reading, which fails exactly labeled
guitars there too: not shown wrong, and not shown right.

- **Six tracks more hold once their starts are moved note by note** (24 December 2026): `C012`, `C041` but for 122.5
  to 125.4 s, where the cello slides from note to note, `J007` but for 110 to 170 s, `J008`, `J010` and `J014`, 23.2
  minutes, each heard by ear. A start was moved where its own key's partials rise at one clear place elsewhere, 15 to
  28 in 100 of a track's notes, and stays where that cannot be told. Up to 22 notes in 1,000 are still denied by their
  own key's sound, as labels made exactly show up to 24; `J006` shows 47 and is not among them.
- **One guitar is written on two lines in `J006`, `J007`, `J008` and `J010`** (the same day): a key held on one line
  is struck again on the other, 11 to 98 times in 1,000 new strikes of a key, where GuitarSet, a string a line, has 1.
  The held note then runs on under the new one, 203 notes in the last three. Twelve strikes stand on both lines, 30 to
  80 ms apart, eleven in `J007` and one in `J010` at 106.5 s; one that is played stands on neither, key 66 in `J007`
  at 197.34 s.
- **Muted strokes of a bass are written as notes:** in `J014` 193 of its 259 notes under a tenth of a second have
  nothing at their key (the same day).
- **A fade-out is written to its end** (25 December 2026): `J014` fades from about 274 s on, and of the 39 notes
  written from 274.67 to 278.06 s, 37 to 64 dB under the piece's loud sound, 23 are not heard at their key. In `C013`
  one note, key 60 at 331.56 s, is not heard either.
- **What let faults through here:** a share taken from the middle of a line's notes, which gave a line with a tight
  core and strays 100 %; and a clip of 22 s heard as right in seven tracks a fifth or more of whose starts, in one
  line at least, lie over 58 ms off.

## JazzSAMBA v2, its first part

Zenodo record 24626406, CC BY-NC-SA 4.0: 50 jazz standards, two takes each, 11.2 hours, five players at once, each on
a track of their own at 48 kHz and 16 bit, and their mixture: a double bass, a piano, a trumpet, an alto or a tenor
saxophone, and electronic drums. Read whole on 25 and 26 December 2026.

Found wrong:

- **The piano sounds late in 28 of the 50 songs,** by 55 to 80 ms, most by some 75, behind its own MIDI and behind the
  whole band, in both takes and the same from beginning to end. In the other 22 it is on time. The mixture as shipped
  has it late as well.
- **The piano's pedal is in the MIDI and not in the sound.** A note falls as its MIDI ends as often with the pedal
  down (70 to 81 of 100) as up (77).
- **Four of the drums' 15 keys are not what General MIDI calls them.** Key 45, the most played but for the snare's, is
  a ride and no low tom (93,570 strokes); 51 and 59 are a crash and no ride; 55 is the edge of a crash and no splash.
  22 and 26, which General MIDI does not name, are a closed and an open hat.
- **The machine's notes of the bass, the trumpet and the saxophones are no label.** It marks the winds' starts 35 to
  40 ms early, holds 55,588 notes of the bass where some 92,000 can be read, leaves some songs' bass nearly out
  (`03-all_of_me`), and writes one in ten of the winds' notes into their rests.
- **One drum stroke in ten cannot be heard:** 31,032 of 311,457, doubled hits of a pad, soft strokes under loud ones,
  a foot's hat under a snare.

Worth knowing:

- **The alto plays 21 cents sharp** in all its fifty takes (14 to 27), the trumpet 6 over A440 and the tenor 3.
- **One click a song:** both takes lie on one grid, the piano's MIDI within 12 ms of it at the middle.
- `05-au_privave`, alternate, has one drum track on both sides.

Read and found right: no track holds another player; none is clipped; each mixture is the plain sum of its tracks.

## MDB Drums

The drums alone of 23 pieces, 21.8 minutes, with 7,994 strokes in 21 kinds. Every stroke read against its sound on
25 December 2026: right as it stands, but for one piece.

- **`80sRock` is doubtful.** 12 of its 26 strokes that fall alone have a twin 0.995 alike and more, as when one drum
  sound is laid over another; and it is the one file that is clipped, 11 samples in a row at full scale.
- **About one strike in a hundred has no stroke written near it:** 90 in the set.
- **It does not say how hard a stroke is.** In its whole mixes the other players have no notes.

A mended table of it is made since, by ear and by two measures of the wave (25 December 2026): of 7,891 strokes in 22 pieces
7,531 stand, 42 are moved, 24 come in and 318 ask nothing, most of them hats closed in their own wash and quick second hits.
The piece `Beatles` has twenty such second hits, on a snare and a tom, in 36 s.

Read and found right, the same day: the sound rises within 32 ms of the written start at 7,092 of the 7,136 strokes that
could be told, with no lag to take off; of 5,288 strokes that fall alone and could be told 5,137 sound as the drum they
are named, and the tool that doubts the others is wrong about 8 right ones in 100. Not told: 2,706 strokes that fall
together with others, a hat from a cymbal, a snare from a tom, and which soft strokes nobody can hear.

## Six recorded drum kits

DRSKit and MuldjordKit (DrumGizmo), Naked Drums (Wilkinson Audio), Big Rusty Drums and Swirly Drums (Karoryfer Samples),
Virtuosity Drums: 5,685 strokes in 28,043 files, each blow in two to sixteen microphones. Every stroke read on
25 December 2026; 5,447 are sound.

What a folder's name hides:

- **Big Rusty Drums:** `rc`, `sc` and `tc` are clicks on the rim, the shell and the tom holder, and the hi-hat's `perc`
  one on its shaft; the snare's ways that begin with `t` have a concert tom laid on it and those with `p` a tambourine;
  a ride's `ed` is a ride crashed.
- **Virtuosity Drums:** the hi-hat's `34` is three quarters open, the low tom's `crossstick` a click on its rim, and
  `halfopen` on a drum a blow half muted by the hand. The flat ride's `crash` is that ride struck on its edge, up to
  10 dB over its bow in the far microphones: alone it is heard as a ride, among other strokes as a crash (28 December
  2026).
- **MuldjordKit's `Trigger` files** hold the bass drums' trigger, no microphone's sound; the kit has no hi-hat closed by
  the foot. **DRSKit's `Snare_rim`** is a click on the rim, 17 dB under its snare, and no rimshot.
- **Naked Drums has two snares,** told apart by its own map alone.

Worth knowing:

- **Naked Drums' maker brought its strengths to about one level,** all but the kick's: its softest snare, hat, crash or
  ride lies 0 to 6 dB under its hardest and a tom 5 to 9, where the other kits' lie 10 to 40 apart. How hard a stroke
  was is in its tone alone. The maker's map lays five strengths on 1 to 27, 28 to 52, 53 to 77, 78 to 102 and 103 to 127.
- **Levels lie as each maker left them.** In the overheads the loudest kick peaks at -42 dB in MuldjordKit, -35 in Naked
  Drums, -26 in DRSKit and Virtuosity, -14 in Big Rusty and Swirly.
- **Strengths are the maker's own count.** DRSKit and MuldjordKit number a piece's strokes by strength and hold no repeat.
- **The blow comes at the file's start,** 4 to 6 ms behind it in Virtuosity, whose foot hi-hat's pedal is heard 25 to 50 ms
  before the cymbals meet.

Strokes with a fault, 238: 129 end before they have fallen 40 dB, in 75 a near microphone begins 40 ms and more after the
first, 16 are clipped in a microphone, 12 sound as another piece of their kit, 10 are held twice, 6 are silent or empty,
2 are out of their strength. Four of Naked Drums' kicks (`center`, strengths 20, 20, 30 and 50, their repeats 10, 7, 10
and 4) hold the pedal's return 0.2 s behind the blow, 26 to 31 dB under it.

## Nine sets of recorded basses

Seven electric basses in six sets of Karoryfer Samples (Big Little Bass, Black And Blue Basses, Fashionbass, Growlybass,
Pastabass, Swagbass), and one double bass, one player's, in Meatbass, Sneakybass and D. Smolken's Double Bass. 4,483
notes read on 25 December 2026, each octave by the wave's own period; 3,946 stand.

- **Six sets name a note an octave over its sound,** as a score writes a bass: Big Little Bass, Black And Blue Basses,
  Growlybass, Pastabass, Sneakybass and Swagbass. Three name what sounds: Double Bass, Fashionbass, Meatbass.
- **Sneakybass's `finger` files are no notes,** all 148: fingering noise by its maker's own label, 10 to 24 dB under the same
  keys plucked. Its `mute` ones sound a thump over the open low string.
- **184 files more hold no pitch that can be read,** 156 of them Sneakybass's, 27 Growlybass's, 1 Meatbass's.
- **112 are clipped:** Growlybass 55, Pastabass 40, Fashionbass 15, Double Bass 1, Meatbass 1.
- **55 lie over 35 cents off their key in their first 1.6 s,** 28 of them Fashionbass's: a slack string struck hard begins
  sharp and comes down, the F#0 from 143 cents over. 38 more sound another key than their name, or are doubted by two tools.
- **What is plucked behind the bridge** (`btb`, 168 files of Black And Blue Basses) sounds between E5 and F5 or no key at
  all, whatever its name says.
- **No set says when a note ends.** A plucked note falls 30 dB in 4.0 to 4.8 s in the middle, and the files run on for up to
  6 s more: a label to the file's end asks for a bass where nobody hears one.

## Irish Tin Whistle, and the whistle of the Celtic Constellation Reference Sessions

Two sets, both Preview v0.9, by Blake Pullen (Harmonic Frontier Audio) on Hugging Face, at the commits `87078c75` and
`269d13c7`. Taken: the twelve recordings of the whistle in D, 192 s, 96 kHz, 24 bits, one channel, and the dry stem of
a whistle in A, 22 s, two channels. Their demonstration tracks and finished mixes were not fetched. Read on 25
December 2026, every note.

Found wrong:

- **One recording is named otherwise in the set's own table:** `HFA_IrishWhistleD_Tonguing_G_Lower Octave.wav` stands
  there as `HFA_IrishWhistleD_Tonguing_G_LowerOctave.wav`.

Worth knowing:

- **It ships no notes.** Its table names a recording's kind and, for the ornaments and repeats, the key they are
  played on; those keys are right.
- **The whistle in A is not at A440.** The sessions' table gives A = 447.9 Hz, 31 cents over; its notes read 34 over
  in the middle, and by A440 one in four of them would fall between two keys. The whistle in D's takes lie from 4
  under to 36 over, each by itself.
- **Ornaments part a held note.** A cut or a tap lasts 20 to 50 ms, and the note after it is struck anew: 41 of them
  in the takes named for them. In the jig nearly every repeated key is parted so.
- None is clipped, and none is held twice.

## VCSL, the Versilian Community Sample Library: its recorders and ocarinas

`sgossner/VCSL` on GitHub at the commit `c1ea7bcc`: 206 recordings of single notes, two channels: four baroque
recorders (141, 48 kHz, 16 bits) and two ocarinas (65, 44.1 kHz, 24 bits), 21 of them the ends of the larger ocarina's
notes alone. Read on 25 December 2026, every note.

Found wrong:

- **Every file is named an octave under what sounds,** the ocarinas' too: `SopRecorder_Sus_C4` sounds C5,
  `BassRecorder_Stac_F2` F3. 206 of 206, by the partials and by the wave's period alike. Players write a recorder so;
  whoever takes a name for its key is an octave off.
- **One recording squeaks** (26 December 2026): `BassRecorder_SusVib_B2_rr1_Main`, which sounds B3, begins with an A4
  for a tenth of a second.

Worth knowing:

- **Six long notes with vibrato of the bass and the tenor recorder begin with breath,** the tone 58 ms and more behind
  it: they are labeled where the tone comes.
- **A held note's fundamental fades for a moment,** by 15 to 28 dB, in one channel at one time and in the other at
  another, most of all with vibrato: the tone and its echoes cancel at the microphone. The tone as a whole does not
  stop, and the note is one note.
- **It is quiet:** 31 of the 206 peak under -30 dB of full scale, the lowest at -43.6. None is clipped, and none is
  held twice.
- Its keys are in tune: the middle of each instrument lies within 2 cents of A440's.

## The instrument sounds of RWC (RWC-MDB-I-2001): its recorders and its pan flute

<https://zenodo.org/records/17170844>: 50 recordings, 1.08 hours, 44.1 kHz, 16 bits, one channel, each a climb by
semitones on one instrument at one loudness (soft, medium, loud) in one way of playing, with a second of silence after
each note: instruments 34 (soprano, alto and tenor recorder) and 33 (the pan flute). Read on 25 December 2026: every
note of the 36 recordings that are plain, short or with vibrato. The 9 of trills, 3 of slides and 2 of flutter-tongue
hold no single notes; they were not read and stay out.

Found wrong:

- **The tenor recorder's range is written an octave too high** in the set's table: C4 to C6 in its own naming, where
  C3 is the middle C; it sounds C3 to C5 there, the middle C and two octaves over it.
- **The soprano recorder sounds a semitone under its written range,** 72 to 98 cents, B4 to B6 for C5 to C7: an
  instrument at the old pitch.
- **Two recordings hold one note fewer than is written:** `341RCSTM` 24 of 25, its lowest, B4, is not there and the
  file begins in the attack of the next; `333PNSTF` 37 of 38, and which is missing its drifting pitch does not say.

Worth knowing:

- **The silence between its notes is digital,** exact zeros. A rule that sets a start by the level before it goes
  wrong there: half way up in dB is 75 dB under the tone, and starts came 40 to 60 ms early until that was bounded. A
  reader that sets a note against the keys beside it finds no strike at a breathy start, since every frequency rises
  at once: lay a faint hiss under it.
- **A loud note is sharper than a soft one,** in the middle of all notes, loud, medium and soft: soprano +28, +17 and
  +2 cents off the nearest key, alto +19, +7 and -9, tenor +19, +8 and -6. A pan flute's semitones are made by tilting
  it, so its single notes wander more, and its tuning drifts from a third of a semitone sharp at its lowest note to a
  whole one at its highest: it follows its keys note by note, by no one tuning.
- **One note is not the one that was meant:** in `333PNSTF`, at 8.0 s, the pipe jumped to the twelfth. The climb has
  F#4 there, and C#6 sounds, 8 to 25 dB over it; it is labeled C#6.
- **The pan flute's breath comes up to 0.4 s before its tone.** A note is labeled where its tone comes.
- **Its vibrato is made by the breath and nearly stops the tone:** 30 notes of the pan flute fall by over 25 dB and
  come back. Fifteen are labeled as the one note the set counts; at the others no two tools agree where the note ends,
  and they are left out.
- None is clipped, and none is held twice.

## Read and found right

What was read in the same days and needs no second reading while a set's version stands: a new check begins where this
list ends. An entry above is not repeated here.

- **VocalSet:** all 3,613 recordings for format, level and clipping, and by hash; but for the three held twice and the
  three clipped, every one is a file of its own, unclipped, at 44.1 kHz mono 16-bit. 15 November 2026.
- **GuitarSet:** all 360 microphone recordings, the same; the starts and ends of every `note_midi` annotation, string
  by string, which but for the seven notes named lie in order; the starts against the debleeded pickups in all 360, of
  which 358 hold (the two others are named above); the pickups' clock against the microphone's in all 360. 15 November
  to 8 December 2026.
- **NSynth:** the training split's 289,205 notes are all there, each of one size, and the same bytes as the archive's
  (15 November 2026), and each has been read for its octave and its tuning (23 December 2026), as have the validation
  split's 12,678 and the test split's 4,096 (25 December 2026). Of its 953 instruments,
  745 hold no note an octave or more under its name (4 December), and all but the 25 named above hold under three in
  ten that sound an octave or two over theirs (up to 60 notes of each, 16 December). Of the 344 reed, brass, flute,
  string and bass instruments, 272 sound within 35 cents of their names in 0.85 or more of the notes read, by two
  measures (up to 24 and 60 notes of each, 16 December).
- **E-GMD:** the offset between MIDI and sound in 1,812 recordings, 1,503 of which hold one offset throughout. 10
  December 2026.
- **MusicNet:** the ten test recordings and the 129 of solo piano: no label starts after its recording ends, and the
  keys labeled are the keys heard in all but the test recording named, which says nothing of when. 10 December 2026.
  All 330 files, 44.1 kHz mono in 32-bit floats, none held twice. 16 December 2026.
- **MusicNetEM:** all 323 files as files; note by note against the sound the 29 recordings named, but for the ends in
  the quartets and the cello sonata. 23 December 2026.
- **Guitar-TECHS:** all 104 takes: the 312 files of direct input, microphone and MIDI, none held twice; formats,
  levels and clipping of the 208 recordings, of which 207 are clean; the two recordings of a take, of one length to 3
  ms; no note past the end of its recording but in the MIDI file of the wrong tempo. 10 and 16 December 2026.
- **GOAT:** all 172 items: the direct inputs, the unaligned MIDI and the Guitar Pro files, none held twice; formats,
  levels and clipping of the direct inputs, 167 of them clean; the 860 amplifier renders, each as long as its direct
  input; the tablatures, of which no test item shares one with a training item. 10 December 2026.
- **MAESTRO:** 2004, 2006, 2009, 2014 and 2018, all 504 train and validation recordings: every one right, by its
  archive's CRC, its starts, its keys and its one offset. 12 and 14 December 2026.
- **ChoraleBricks:** all 193 takes and their normalized copies, for format, level, clipping, hash and paths; their
  note tables against the sound, the F0 files, the alignment tables and the score. 16 December 2026.
- **KRAISLER:** all 180 recordings, the same; the piano's MIDI against its sound, right in 19 cuts of 20; the violin's
  table against the sound and the score. 16 December 2026.

- **Expressive Solo Violin:** all 81 recordings for format, level, clipping and hash; the 16 tables against the sound,
  note by note, starts, ends and keys. 23 December 2026.
- **Annotated Hardanger Fiddle:** all 142 recordings for format, level, clipping and hash; the 69 tables that go with
  a recording against it, note by note, starts, ends and keys. 23 December 2026.
- **Virtuoso Strings:** all 746 recordings for format, level, clipping and hash; the starts of 369 against the sound,
  note by note. 24 December 2026.
- **CCOM-HuQin:** the 57 excerpts for format, level, clipping and hash, and their notes against the sound, starts,
  ends and keys. 24 December 2026. The 11,995 single clips for their pitch, start and end. 29 December 2026.
- **MOSA:** the 465 recordings of violins for format; their tables against the sound, note by note, keys, starts and
  ends. 29 December 2026.
- **MusicNetEM's solo pianos,** 129 recordings against their sound, note by note. 29 December 2026.
- **GuitarSet's strings apart,** 652 channels of the debleeded pickup against the annotation. 29 December 2026.
- **By level, clipping and hash,** 16 December 2026: E-GMD's 6,102 recordings read, NSynth's 293,301, GOAT's 1,032
  renders and MAESTRO's 504, none held twice but as named.
- **Every training label of these against its sound,** 22 December 2026: VocalSet's 1,910 takes of fifteen singers
  (each its sheet's notes, but `male9`'s), E-GMD's 1,394,045 hits of 4,229 takes (no take off by 25 ms), and note by
  note, each take by itself: GuitarSet's 238 takes and MAESTRO's 173 of 2004 and 2018 (all hold), Guitar-TECHS's 88 as
  mended, ChoraleBricks' 139 recordings, KRAISLER's eleven cuts for a violin alone and GOAT's 78 items, but for what
  is named above.

Not read yet, so that nobody takes silence for a clean result:

- **E-GMD:** the recordings past the 6,102 read for level and hash, and past the takes named above for their hits.
- **Labels against the sound, note by note:** MusicNet's training recordings but for the quartets and the cuts named
  above, of which no start is to be trusted before it is read; MAESTRO's other years, its test split, and 2006, 2009
  and 2014 but by two cuts a recording.
- **MusicNetEM:** its other recordings against their sound, most of the winds among them.
- **A single note's key** in a held pedal (MAESTRO) or among four bowed strings (MusicNet).
- **RWC:** 939 lines too covered by other players to be timed, 150 of too few notes, the drums but by the middle of a
  line's hits, and the octave of twenty backing voices.
- **Virtuoso Strings:** the 336 recordings that have no starts.
- **VocalSet's** fried, inhaled, trilled and spoken takes, 382, which no sheet writes.
- **MOSA:** its piano, its motion data, and its violins for clipping and hash.
- **GuitarSet's strings apart** of players 04 and 05.
- **Not opened:** Guitar-TECHS's head-worn and room microphones, ChoraleBricks' conducting videos. Of vocadito, which
  only measures, no check is on record.
