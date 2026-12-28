# Credits

stapes' code is under the BSD 3-Clause license in [LICENSE](LICENSE). The rip's
models learn from the collections below or are measured on them, each credited
here as its license asks. No file of any collection is in this repository, and
neither are the weight files (`ripframe.bin`, `ripnotes.bin`, `ripjudge.bin`):
a weight file passed on carries this file.

A collection under the Creative Commons Attribution 4.0 International license
(CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>, its text in
[CC-BY-4.0.txt](CC-BY-4.0.txt)) is offered as is, under the license's
disclaimer of warranties and limitation of liability (its section 5). What
stapes changes in each: a recording is read into band frames (22,050 Hz, a hop
of 256 samples, 315 bands in two planes) and cut into training windows, some
played at another speed, some heard through a simulated speaker, room and
phone, some through a codec, some mixed with other windows; its annotations
are rewritten as stapes' labels, a velocity left out where its list says the
set's tell nothing or measured from the recording.

A collection under a non-commercial license (CC BY-NC 4.0,
<https://creativecommons.org/licenses/by-nc/4.0/>, or its share-alike form, CC
BY-NC-SA) is offered as is on the same terms, for non-commercial use only:
weights that heard a share-alike one under CC BY-NC-SA 4.0
(<https://creativecommons.org/licenses/by-nc-sa/4.0/>).

## The collections

E-GMD, StemGMD, VocalSet, NSynth, GuitarSet, MusicNet, CocoChorales,
Guitar-TECHS, the Vienna 4x22 Piano Corpus, the pedaling set, KRAISLER,
ChoraleBricks, the Annotated Hardanger Fiddle, Expressive Solo Violin, DRSKit,
MuldjordKit, Naked Drums, Virtuosity Drums, Big Rusty Drums, Swirly Drums,
Karoryfer Samples' basses, D. Smolken's Double Bass, VCSL, MOSA and the
non-commercial GOAT, RWC, MusicNetEM, Virtuoso Strings, CCOM-HuQin, the
Children's Song Dataset, PianoVAM, MAESTRO, MAPS, Saarland Music Data, MDB Drums,
the tin whistle, the RWC Instruments Database and JazzSAMBA train the models,
their held-out parts measuring them, while vocadito, AAM and MDS only measure; a
set unused so far says so.
[Rip training](doc/rip-training.md) says how the corpora take them:

- **The Expanded Groove MIDI Dataset (E-GMD)** v1.0.0, by Lee Callender,
  Curtis Hawthorne and Jesse Engel, made available by Google LLC,
  <https://magenta.withgoogle.com/datasets/e-gmd>, CC BY 4.0, introduced in
  "Improving Perceptual Quality of Drum Transcription with the Expanded Groove
  MIDI Dataset" (Callender, Hawthorne and Engel, 2020, arXiv:2004.00188), as
  its page asks to be cited. Its recordings are labeled by their MIDI file's
  hits, each moved onto its sound and one that draws none left out; its train
  split trains the drums, its test split and 58 recordings of its validation
  split measure them.
- **StemGMD** v1.0.0, by Alessandro Ilic Mezza, Riccardo Giampiccolo, Alberto
  Bernardini and Augusto Sarti, <https://doi.org/10.5281/zenodo.7860223> and
  <https://doi.org/10.5281/zenodo.7882857>, CC BY 4.0, introduced in "Toward
  Deep Drum Source Separation" (Mezza et al., Pattern Recognition Letters 183,
  2024, doi:10.1016/j.patrec.2024.04.026), as its record asks to be cited. It
  renders, drum by drum on ten acoustic kits of Apple's Logic Pro X, the
  performances E-GMD re-recorded: those of the Groove MIDI Dataset (GMD), by
  Jon Gillick, Adam Roberts, Jesse Engel, Douglas Eck and David Bamman, made
  available by Google LLC, <https://magenta.withgoogle.com/datasets/groove>,
  CC BY 4.0, introduced in "Learning to Groove with Inverse Sequence
  Transformations" (ICML 2019), as its page asks to be cited. Unused so far:
  its train split is to train the drums and its test split to measure them, a
  performance on the side its E-GMD takes are on; its single hits, Apple's
  samples alone, stay out.
- **VocalSet: A Singing Voice Dataset** v1.2, by Julia Wilkins, Prem
  Seetharaman, Alison Wahl and Bryan Pardo,
  <https://doi.org/10.5281/zenodo.1442513>, CC BY 4.0. Its train split
  trains: a take's notes are those its exercise sheet writes, placed on the
  take's sound, each velocity measured from it; five singers are held out to
  measure.
- **vocadito** v3, by Rachel Bittner, Katherine Pasalo, Juan José Bosch,
  Gabriel Meseguer Brocal and David Rubinstein,
  <https://doi.org/10.5281/zenodo.5578807>, CC BY 4.0. Its clips and their
  first annotator's notes only measure (`tool/rip-lab/labels/measured.py`), alone
  and laid over held-out takes; they never train or fit.
- **The NSynth Dataset**, by Jesse Engel, Cinjon Resnick, Adam Roberts, Sander
  Dieleman, Douglas Eck, Karen Simonyan and Mohammad Norouzi, made available
  by Google Inc., <https://magenta.withgoogle.com/datasets/nsynth>, CC BY 4.0,
  introduced in "Neural Audio Synthesis of Musical Notes with WaveNet
  Autoencoders" (Engel et al., 2017, arXiv:1704.01279), as its page asks to be
  cited. Its notes play a rendered loop's tonal lines, a line with a chance
  of a half (`corpus ... sampled`), each note shifted up to three semitones,
  its level taken out and cut at its note-off; its held-out instruments
  measure what the models name.
- **GuitarSet** v1.1.0, by Qingyang Xi, Rachel M. Bittner, Johan Pauwels,
  Xuzhou Ye and Juan P. Bello, <https://doi.org/10.5281/zenodo.3371780>, CC BY
  4.0, introduced in "GuitarSet: A Dataset for Guitar Transcription" (ISMIR
  2018), as its record asks to be cited. Its recordings are labeled with
  their notes, pitch contours and beats, each note ending where its string's
  debleeded hexaphonic recording stops sounding it; players 00 to 03
  train, player 04 validates, picking the step a round exports, and 05 tests.
- **MusicNet** v1.0, by John Thickstun, Zaid Harchaoui and Sham M. Kakade,
  <https://doi.org/10.5281/zenodo.5120004>, CC BY 4.0, whose recordings are
  Creative Commons and public-domain performances from the Isabella Stewart
  Gardner Museum, the European Archive Foundation and Musopen, each one's
  source in its metadata. Its test recordings are labeled with their aligned
  scores (`tool/rip-lab/labels/measured.py`) and measure, a row an ensemble.
  Its train split trains, but for the sources [Rip
  training](doc/rip-training.md#other-sets) leaves out; its strings that train
  take their notes from MusicNetEM, below. Credit for the recordings that train
  under a license asking it: John Garner (CC BY 3.0, through Musopen), and,
  non-commercial, Stefano Ligoratti (CC BY-NC 3.0), Oliver Colbentson (CC
  BY-NC 3.0, through Musopen), Shuwen Zhang (CC BY-NC 4.0) and, share-alike
  too, Sayuri Yano (CC BY-NC-SA 3.0, through Musopen). Paul Pitman's,
  Musopen's, Kimiko Ishizaka's, Karine Gilanyan's, Timothy Jones's, Chris
  Borovas and Georgia Tsolaki's and the Skidmore Wind Ensemble's (through
  Musopen) are in the public domain. Those under a
  copyleft license only measure: the Pandora Records archive of Al Goldstein
  (<https://www.ibiblio.org/pandora/>, EFF Open Audio License 1.0) for the
  Soni Ventorum Wind Quintet, Soni Ventorum, Edward Auer, Roxana Pavel
  Goldstein, Neal O'Doan, William McColl and Scott Goff, and John Michel and
  the Irrera Brothers (CC BY-SA 3.0, through Musopen).
- **The CocoChorales Dataset**, by Yusong Wu,
  <https://magenta.withgoogle.com/datasets/cocochorales>, CC BY 4.0,
  introduced in "The Chamber Ensemble Generator: Limitless High-Quality MIR
  Data via Generative Modeling" (Yusong Wu, Josh Gardner, Ethan Manilow, Ian
  Simon, Curtis Hawthorne and Jesse Engel, 2022, arXiv:2209.14458), as its page
  asks to be cited. Its chorales were written by Coconet and played by
  MIDI-DDSP, trained on URMP's solo recordings. Unused so far: its train
  split is to train, each of a mix's four parts with its stem and notes, and
  its validation and test splits to measure.
- **AAM: Artificial Audio Multitracks Dataset** v1.1.0, by Fabian Ostermann and
  Igor Vatolkin, <https://doi.org/10.5281/zenodo.5794629>, CC BY 4.0,
  presented in "AAM: a dataset of Artificial Audio Multitracks for diverse
  music information retrieval tasks" (Ostermann, Vatolkin and Ebeling, EURASIP
  Journal on Audio, Speech, and Music Processing 2023:13,
  doi:10.1186/s13636-023-00278-7). Its music is generated. Unused
  so far; its mixes, with their notes, beats, chords and keys, only
  measure; they never train or fit.
- **Guitar-TECHS**, by Hegel Emmanuel Pedroza Villalobos, Termeh Taheri,
  Wallace Abreu, Ryan Corey and Iran R. Roman,
  <https://zenodo.org/records/14963133>, CC BY 4.0, introduced in
  "Guitar-TECHS: An Electric Guitar Dataset Covering Techniques, Musical
  Excerpts, Chords and Scales Using a Diverse Array of Hardware" (Pedroza et
  al., ICASSP 2025, doi:10.1109/ICASSP49660.2025.10887996), as its record asks
  to be cited. Three guitarists, each on an electric guitar and amplifier of
  their own, play techniques, chords, scales and solos of their own, each take
  as the guitar's direct input and its amplifier's microphone, its notes MIDI
  from a pickup that reads each string. Its takes train, some held out to
  measure; the MP3s of its head-worn and room microphones stay out.
- **The Vienna 4x22 Piano Corpus**, by Werner Goebl,
  <https://doi.org/10.21939/4X22>, CC BY 4.0, cited as its page gives it.
  Twenty-two pianists play four excerpts on a Bösendorfer SE290
  computer-controlled grand, recorded in 1999, its notes the
  piano's own MIDI record of its keys, set on the audio by each take's first
  onset, marked by hand. Unused so far: its takes are to train, some
  pianists held out to measure.
- **Dataset for Analysing Effects of Piano Pedalling Techniques**, by Beici
  Liang, <https://doi.org/10.5281/zenodo.3242149>, CC BY 4.0: notes, repeated
  notes, trills, triads and arpeggios written as MIDI files and played by a
  Yamaha Disklavier grand, without the sustain pedal and with it at three
  depths, the MIDI files their notes. Unused so far: they are to train; its
  four pieces, played from Saarland Music Data's MIDI, stay out.
- **KRAISLER** v1.0, by Hyemi Kim, Jiyun Park, Sein Lee, Taegyun Kwon, Sunjae
  Won and Juhan Nam, <https://doi.org/10.5281/zenodo.21082251>, CC BY 4.0, its
  record adding that it may not be used for commercial purposes, introduced in
  "KRAISLER: A Multi-Track Dataset of Piano and Violin Duet Recordings for Music
  Information Retrieval Research" (Kim et al., Transactions of the International
  Society for Music Information Retrieval 9(1), 2026, doi:10.5334/tismir.338),
  as its record asks to be cited. It is used here as a non-commercial set. A
  pianist and a violinist play excerpts of twenty classical pieces live in two
  isolated rooms: each instrument's stem alone, the piano's notes a Disklavier's
  MIDI and the violin's annotated. The violin's stem trains with its notes, some
  excerpts held out to measure; five stay out, their music or its arrangement
  still under copyright in Europe.
- **ChoraleBricks** v1.1.0, by Stefan Balke, Axel Berndt and Meinard Müller,
  <https://doi.org/10.5281/zenodo.20849469>, CC BY 4.0, introduced in
  "ChoraleBricks: A Modular Multitrack Dataset for Wind Music Research" (Balke,
  Berndt and Müller, Transactions of the International Society for Music
  Information Retrieval 8(1), 2025, doi:10.5334/tismir.252), as its record asks
  to be cited. Eleven players record ten chorales on thirteen wind instruments,
  each part alone, its notes and pitch annotated. Its parts train with them,
  some chorales and instruments held out to measure; its sheet music stays out.
- **Annotated Hardanger Fiddle** v1.0, by Olivier Lartillot, Mats Sigvard
  Johansson, Anders Elowsson, Lars Løberg Monstad and Mattias Cyvin,
  <https://osf.io/935dq/>, CC BY 4.0, introduced in "A Dataset of Norwegian
  Hardanger Fiddle Recordings with Precise Annotation of Note and Beat Onsets"
  (Transactions of the International Society for Music Information Retrieval
  6(1), 2023, doi:10.5334/tismir.139). Olav Luksengård Mjelva, Astrid Garmo and
  Henrik Nordtun Gjertsen play Norwegian fiddle tunes, each in five moods, and
  marked their own notes. Its 69 takes with notes train; its remastered copies
  stay out.
- **Expressive Solo Violin** v1, by Fábio José Muneratti Ortega,
  <https://doi.org/10.5281/zenodo.5765676>, CC BY 4.0. A professional violinist
  plays nine excerpts of Dvořák, Elgar and Granados, each flat, as usual and
  exaggerated. Fifteen of the sixteen takes with notes train, each on its three
  microphones; the keys of seven of them are taken over from the same excerpt's
  other take, note by note, each heard in the sound.
- **The MDS Dataset** v1.0.0, by Lukáš Samuel Marták, Patricia Hu and Gerhard
  Widmer, <https://doi.org/10.5281/zenodo.17467279>, CC BY 4.0, introduced in
  "Sound and Music Biases in Deep Music Transcription Models: A Systematic
  Analysis" (EURASIP Journal on Audio, Speech, and Music Processing, 2025,
  doi:10.1186/s13636-025-00428-z). Unused so far: its Random subset,
  generated sequences of up to 24 notes at once played by a Yamaha Disklavier,
  is only to measure.
- **DRSKit** v1.0, by Lars Muldjord and Bent Bisballe Nyeng of the DrumGizmo team
  with Jes Eiler of DRSDrums, its SFZ version mapped by kinwie,
  <https://github.com/sfzinstruments/DrumGizmo.DRSKit>, CC BY 4.0. A handmade drum
  kit, each piece struck alone at many strengths.
- **MuldjordKit** v1.0, by Lars Muldjord, its SFZ version mapped by kinwie,
  <https://github.com/sfzinstruments/DrumGizmo.MuldjordKit>, CC BY 4.0. A Tama
  Superstar kit, each piece struck alone at many strengths.
- **Naked Drums**, by Wilkinson Audio, its SFZ version by kinwie,
  <https://github.com/sfzinstruments/WilkinsonAudio.NakedDrums>, CC BY 4.0. A Yamaha
  Recording Custom kit, each piece struck alone, ten times at each of up to five
  strengths.
- **Virtuosity Drums**, by Versilian Studios, played by Austin McMahon at Virtuosity
  Musical Instruments in Boston, recorded by Samuel A. Gossner, mapped by Drogomir
  Smolken, <https://github.com/sfzinstruments/virtuosity_drums>, dedicated to the
  public domain (CC0 1.0). A jazz kit, each piece struck alone with sticks. Its two
  rides train, the rest held out to measure.
- **Big Rusty Drums**, by Karoryfer Samples,
  <https://github.com/sfzinstruments/karoryfer.big-rusty-drums>, dedicated to the
  public domain (CC0 1.0). A kit struck alone, piece by piece, with sticks, brushes
  and mallets.
- **Swirly Drums**, by Karoryfer Samples, recorded by Drogomir Smolken and Adam
  Sobolewski, <https://github.com/sfzinstruments/karoryfer.swirly-drums>, dedicated to
  the public domain (CC0 1.0). A kit struck and stirred with brushes. Unused so far.
- **Karoryfer Samples' basses**, by Karoryfer Samples and D. Smolken: Black And Blue
  Basses, Pastabass, Growlybass, Fashionbass, Swagbass, Big Little Bass, Meatbass and
  Sneakybass, eight repositories of <https://github.com/sfzinstruments>, dedicated to
  the public domain (CC0 1.0). Seven electric basses and a double bass of 1958 by Otto
  Rubner, note by note. Black And Blue Basses, a Washburn AB95 and a bass of parts, are
  recorded by Drogomir Smolken; Pastabass is a Squier Bass VI recorded by spacecoyote,
  Growlybass a Squier Jazz Bass, Big Little Bass a Washburn AB95; Fashionbass, Swagbass,
  Meatbass and Sneakybass are played by Smolken, Meatbass recorded by Ludwik Zamenhof.
  They ask for no credit.
- **D. Smolken's Double Bass**, by D. Smolken, <https://github.com/sfzinstruments>,
  dedicated to the public domain (CC0 1.0): the same double bass, bowed and plucked. It
  asks for no credit.
- **The Versilian Community Sample Library (VCSL)**, by Versilian Studios LLC,
  <https://github.com/sgossner/VCSL>, dedicated to the public domain (CC0 1.0). Taken of
  its instruments: the four baroque recorders, soprano to bass, and the two ocarinas,
  single notes. It asks for no credit.
- **MOSA**, the Music mOtion with Semantic Annotation dataset, by Yu-Fen Huang, Nikki
  Moran, Simon Coleman, Jon Kelly, Shun-Hwa Wei, Po-Yin Chen, Yun-Hsin Huang,
  Tsung-Ping Chen, Yu-Chia Kuo, Yu-Chi Wei, Chih-Hsuan Li, Da-Yu Huang, Hsuan-Kai Kao,
  Ting-Wei Lin and Li Su, <https://doi.org/10.5281/zenodo.11393449>, CC BY 4.0,
  introduced in "MOSA: Music Motion with Semantic Annotation Dataset for Multimedia
  Analysis and Generation" (IEEE/ACM Transactions on Audio, Speech and Language
  Processing, 2024, <https://doi.org/10.1109/TASLP.2024.3407529>). Unused so
  far: its violinists alone are to train.

The sets below are non-commercial:

- **GOAT: A Large Dataset of Paired Guitar Audio Recordings and Tablatures**,
  by Jackson Loth and Pedro Sarmento, <https://zenodo.org/records/15690894>, CC
  BY-NC 4.0, non-commercial, given on request, introduced in "GOAT: A Large
  Dataset of Paired Guitar Audio Recordings and Tablatures" (Loth, Sarmento,
  Sarkar, Guo, Barthet and Sandler, ISMIR 2025,
  doi:10.5281/zenodo.17811453). Electric guitars' direct input, several
  guitars and players, its notes Guitar Pro tablatures checked against each
  take and aligned to it. Its direct input trains, some takes held out to
  measure; its amplifier renders stay out.
- **MusicNetEM**, by Ben Maman and Amit H. Bermano,
  <https://github.com/benadar293/benadar293.github.io>, CC BY-NC-SA 4.0,
  non-commercial and share-alike, introduced in "Unaligned Supervision for
  Automatic Music Transcription in The Wild" (ICML 2022, Proceedings of Machine
  Learning Research 162, pages 14918 to 14934), as its page asks to be cited.
  Notes for MusicNet's recordings, made anew: its scores aligned to the sound
  by a transcriber that learns from its own alignments. They label MusicNet's
  string quartets, a cello sonata, a trio for clarinet, cello and piano, two
  movements of a wind sextet, movements of three violin sonatas and four for
  violin alone, each start moved 16 ms later, half a step of the grid they
  stand on, in the quartets and the violin sonatas each as long as MusicNet's own
  label has it, its end loose. What they hold of MusicNet's test recordings never
  trains.
- **RWC Music Database**, by Masataka Goto, Stefan Balke and Meinard Müller,
  <https://doi.org/10.5281/zenodo.18656623>, CC BY-NC 4.0, non-commercial,
  introduced in "RWC Music Database: Popular, Classical, and Jazz Music
  Databases" (Goto, Hashiguchi, Nishimura and Oka, ISMIR 2002) and "RWC Music
  Database: Music Genre Database and Musical Instrument Sound Database" (ISMIR
  2003), with "The Story Behind the RWC Music Database" (TISMIR 2025,
  doi:10.5334/tismir.261) and "RWC Revisited: Towards a Community-Driven MIR
  Corpus" (TISMIR 2026, doi:10.5334/tismir.326), as its record asks to be
  cited. Pop, jazz, classical, royalty-free and genre pieces recorded for the
  database, whole mixes, some of their players live and others sequenced, its
  notes MIDI files that karaoke transcribers wrote after production, from the
  AIST annotations ("AIST Annotation for the RWC Music Database", Goto, ISMIR
  2006), aligned to the audio again in 2026 by Johannes Zeitler and Stefan Balke
  (<https://github.com/rwc-music/rwc-annotations>, CC BY-NC 4.0). Nine of its
  recordings train: three whose notes read right against the sound and six whose
  starts were placed on it here. The others stay out.
- **Virtuoso Strings** v2.2, by Maciej Tomczak, Min Susan Li, Adrian Bradbury,
  Mark Elliott, Ryan Stables, Maria Witek, Tom Goodman, Diar Abdlkarim,
  Massimiliano Di Luca, Alan Wing and Jason Hockman,
  <https://github.com/arme-project/virtuoso-strings>, CC BY-NC-SA 4.0. A
  professional string quartet plays excerpts of Haydn, Beethoven, Dohnányi and
  Mozart as a quartet, a trio, duets and alone, a microphone on each player.
- **CCOM-HuQin** v2.0.1, by Yu Zhang, Ziya Zhou, Xiaobing Li, Feng Yu and
  Maosong Sun, <https://zenodo.org/records/11387046>, CC BY-NC-SA 4.0,
  introduced in "CCOM-HuQin: An Annotated Multimodal Chinese Fiddle Performance
  Dataset" (Transactions of the International Society for Music Information
  Retrieval 6(1), 2023, pages 60 to 74, doi:10.5334/tismir.146). Seven players
  on Chinese bowed fiddles, 57 excerpts with their notes and pitch annotated, of
  which 28 train.
- **Children's Song Dataset** (CSD) v1.1, by Soonbeom Choi, Wonil Kim, Saebyul
  Park, Sangeon Yong and Juhan Nam, <https://doi.org/10.5281/zenodo.4916302>,
  CC BY-NC-SA 4.0, introduced in "Children's Song Dataset for Singing Voice
  Research" (ISMIR 2020), as its record asks to be cited. One professional
  singer sings 50 Korean and 50 English songs, each in two keys, the notes
  written by hand; ten of the songs are held out to measure.
- **PianoVAM** v1.2, by Yonghyun Kim, Junhyung Park, Joonhyung Bae, Kirak Kim,
  Taegyun Kwon, Alexander Lerch and Juhan Nam,
  <https://huggingface.co/datasets/PianoVAM/PianoVAM_v1>, CC BY-NC 4.0,
  non-commercial, introduced in "PianoVAM: A Multimodal Piano Performance
  Dataset" (ISMIR 2025), as its card asks to be cited. Ten amateur pianists'
  practice on a Disklavier, its MIDI the notes, heard through one microphone.
  Unused so far: its audio is to train and its test split to measure; its
  video stays out.
- **The MAESTRO Dataset** v3.0.0, made available by Google LLC,
  <https://magenta.withgoogle.com/datasets/maestro>, CC BY-NC-SA 4.0,
  non-commercial and share-alike, introduced in "Enabling Factorized Piano
  Music Modeling and Generation with the MAESTRO Dataset" (Hawthorne, Stasyuk,
  Roberts, Simon, Huang, Dieleman, Elsen, Engel and Eck, ICLR 2019), as its
  page asks to be cited. Pianists of the International Piano-e-Competition on
  Yamaha Disklaviers, the instruments' MIDI aligned to the audio within about
  3 ms. Its train split trains and its validation and test splits measure.
- **MAPS - MIDI Aligned Piano Sounds** v0.4, by Valentin Emiya, Nancy Bertin
  and Roland Badeau, <https://zenodo.org/records/18160555>, CC BY-NC-SA 2.0
  France, non-commercial and share-alike, its pieces played from Bernd
  Krueger's MIDI files (<http://www.piano-midi.de>), introduced in "Multipitch
  estimation of piano sounds using a new probabilistic spectral smoothness
  principle" (Emiya, Badeau and David, IEEE Transactions on Audio, Speech and
  Language Processing, 2010), as its record names. A Yamaha Disklavier playing
  from MIDI files, heard close and from the room. Unused so far: its two
  Disklavier parts' chords and pieces are to train; its isolated notes and its
  seven software pianos stay out.
- **Saarland Music Data: MIDI-Audio Piano Music** v2.1, by Meinard Müller,
  Verena Konz, Vlora Arifi-Müller, Wolfgang Bogler and Johannes Zeitler,
  <https://doi.org/10.5281/zenodo.24585449>, CC BY-NC-SA 3.0, non-commercial
  and share-alike, introduced in "Saarland Music Data (SMD)" (Müller, Konz,
  Bogler and Arifi-Müller, ISMIR 2011 late-breaking session), as its record
  asks to be cited. Students of the Hochschule für Musik Saar on a Yamaha
  Disklavier, its MIDI the notes. Unused so far: its recordings are to
  train, some held out to measure; its synthesized renders stay out.
- **MDB Drums**, by Carl Southall, Chih-Wei Wu, Alexander Lerch and Jason
  Hockman, <https://github.com/CarlSouthall/MDBDrums>, CC BY-NC-SA 4.0,
  introduced in "MDB Drums: An Annotated Subset of MedleyDB for Automatic Drum
  Transcription" (ISMIR 2017). The drums of 23 pieces of MedleyDB ("MedleyDB: A
  Multitrack Dataset for Annotation-Intensive MIR Research", Bittner, Salamon,
  Tierney, Mauch, Cannam and Bello, ISMIR 2014), every stroke marked, in 21
  kinds.
- **Irish Tin Whistle** (Whistle in D), preview v0.9, played, recorded and produced by
  Blake Pullen for Harmonic Frontier Audio, <https://doi.org/10.5281/zenodo.17299039>,
  CC BY-NC 4.0, with the dry whistle in A from the same maker's Celtic Constellation
  Reference Sessions, preview v0.9, <https://doi.org/10.5281/zenodo.22088584>,
  CC BY-NC 4.0. A tin whistle alone: scales, tongued notes, cuts and taps, a phrase
  of a tune.
- **RWC Instruments Database** (RWC-MDB-I-2001), by Masataka Goto, Stefan Balke and
  Meinard Müller, <https://doi.org/10.5281/zenodo.17170844>, CC BY-NC 4.0, introduced
  in "RWC Music Database: Music Genre Database and Musical Instrument Sound Database"
  (Goto, Hashiguchi, Nishimura and Oka, ISMIR 2003). Taken of its fifty
  instruments: three recorders, soprano, alto and tenor, and a pan flute, single notes
  by professional players.
- **JazzSAMBA** v2, by Phillip Long, Jacob Nguyen, Jace Hosto, Gage Hosto, Jett
  Takazawa, Fares Nofal, Sebastian Stade, Nithya Shikarpur, Julian McAuley,
  Cheng-Zhi Anna Huang, Stephen Brade and Aleksandra Ma,
  <https://doi.org/10.5281/zenodo.24626406>, CC BY-NC-SA 4.0, released as
  "JazzSAMBA: A Synchronous and Asynchronous Multi-take Band Audio Dataset of Jazz
  Standards for Live Music Models" (2026). Taken of it: its first part, 50 jazz
  standards in two takes, each of its players recorded alone.

## The engine's sounds

The audio module fitted its piano and bass to the University of Iowa Musical
Instrument Samples, by Lawrence Fritts
(<https://theremin.music.uiowa.edu/MIS.html>, free for any use without
restriction), and measured its kit against them and against drum one-shots on
Freesound dedicated to the public domain (CC0 1.0). Neither asks for credit;
stapes renders its corpora on those voices.
