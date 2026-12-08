# Credits

stapes' code is under the BSD 3-Clause licence in [LICENSE](LICENSE). The rip's
models learn from the collections below or are measured on them, each credited
here as its licence asks. No file of any collection is in this repository, and
neither are the weight files (`ripframe.bin`, `ripnotes.bin`, `ripjudge.bin`):
a weight file passed on carries this file.

A collection under the Creative Commons Attribution 4.0 International licence
(CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>, its text in
[CC-BY-4.0.txt](CC-BY-4.0.txt)) is offered as is, under the licence's
disclaimer of warranties and limitation of liability (its section 5). What
stapes changes in each: a recording is read into band frames (22,050 Hz, a hop
of 256 samples, 315 bands in two planes) and cut into training windows, some
heard through a simulated speaker, room and phone, some through a codec, some
mixed with other windows; its annotations are rewritten as stapes' labels, a
velocity left out where its list says the set's tell nothing or measured from
the recording.

A collection under a non-commercial licence (CC BY-NC 4.0,
<https://creativecommons.org/licenses/by-nc/4.0/>, or its share-alike form, CC
BY-NC-SA) is offered as is on the same terms, for non-commercial use only:
weights that heard one are given away free, apart from the app, and those that
heard a share-alike one under CC BY-NC-SA 4.0
(<https://creativecommons.org/licenses/by-nc-sa/4.0/>).

## The collections

The [data rule](AGENTS.md#data) lets E-GMD, StemGMD, VocalSet, NSynth,
GuitarSet, MusicNet, CocoChorales, Guitar-TECHS, the Vienna 4x22 Piano Corpus,
the pedalling set, KRAISLER, Kimiko Ishizaka's Bach and the non-commercial
GOAT, RWC, PianoVAM, MAESTRO, MAPS and Saarland Music Data train the models,
their held-out parts measuring them, while vocadito, AAM and MDS only measure.
A round today trains on the engine's own loops, NSynth's notes and VocalSet's
train split, and picks the step it exports on GuitarSet's player 04; E-GMD and
GuitarSet's train split are labelled and in no round yet, MusicNet's test
recordings measure and its train split is in no round yet, and StemGMD,
CocoChorales, AAM and the sets after them are not yet fetched. [Rip
training](doc/rip-training.md) says how the corpora take them:

- **The Expanded Groove MIDI Dataset (E-GMD)** v1.0.0, by Lee Callender,
  Curtis Hawthorne and Jesse Engel, made available by Google LLC,
  <https://magenta.withgoogle.com/datasets/e-gmd>, CC BY 4.0, introduced in
  "Improving Perceptual Quality of Drum Transcription with the Expanded Groove
  MIDI Dataset" (Callender, Hawthorne and Engel, 2020, arXiv:2004.00188), as
  its page asks to be cited. In no round yet: its recordings are labelled by
  their MIDI file's hits, each moved onto its sound and one that draws none
  left out; its train split is to train the drums and its test split to
  measure them.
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
  Transformations" (ICML 2019), as its page asks to be cited. Not fetched yet:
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
  2018), as its record asks to be cited. Its recordings are labelled with
  their notes, pitch contours and beats, each note ending where its string's
  debleeded hexaphonic recording stops sounding it; player 04 validates,
  picking the step a round exports, and 05 tests, while players 00 to 03, the
  train split, are in no round yet.
- **MusicNet** v1.0, by John Thickstun, Zaid Harchaoui and Sham M. Kakade,
  <https://doi.org/10.5281/zenodo.5120004>, CC BY 4.0, whose recordings are
  Creative Commons and public-domain performances from the Isabella Stewart
  Gardner Museum, the European Archive Foundation and Musopen, each one's
  source in its metadata. Its test recordings are labelled with their aligned
  scores (`tool/rip-lab/labels/measured.py`) and measure, a row an ensemble.
  Its train split is to train, each recording under the licence its source
  gave it ([Rip training](doc/rip-training.md#sets-to-come) lists them): those
  under no-derivatives terms, the Gardner Museum's and Washington Musica Viva's
  concerts among them, and those whose licence is unread stay out. Credit for
  the recordings that train under a licence asking it: Stefano Ligoratti (CC
  BY-NC 3.0) and Shuwen Zhang (CC BY-NC 4.0), non-commercial. Paul Pitman's,
  Musopen's, Kimiko Ishizaka's and Karine Gilanyan's are in the public
  domain. Those under a copyleft licence only measure for now: the Pandora
  Records archive of Al Goldstein (<https://www.ibiblio.org/pandora/>, EFF
  Open Audio License 1.0) for the Soni Ventorum Wind Quintet, Soni Ventorum,
  Edward Auer, Roxana Pavel Goldstein, Neal O'Doan, William McColl and Scott
  Goff, and John Michel (CC BY-SA 3.0, through Musopen).
- **The CocoChorales Dataset**, by Yusong Wu,
  <https://magenta.withgoogle.com/datasets/cocochorales>, CC BY 4.0,
  introduced in "The Chamber Ensemble Generator: Limitless High-Quality MIR
  Data via Generative Modeling" (Yusong Wu, Josh Gardner, Ethan Manilow, Ian
  Simon, Curtis Hawthorne and Jesse Engel, 2022, arXiv:2209.14458), as its page
  asks to be cited. Its chorales were written by Coconet, trained on J.S.
  Bach's, and played by MIDI-DDSP, trained on URMP's solo recordings. Not
  fetched yet: its train split is to train, each of a mix's four parts with its
  stem and notes, and its validation and test splits to measure.
- **AAM: Artificial Audio Multitracks Dataset** v1.1.0, by Fabian Ostermann and
  Igor Vatolkin, <https://doi.org/10.5281/zenodo.5794629>, CC BY 4.0,
  presented in "AAM: a dataset of Artificial Audio Multitracks for diverse
  music information retrieval tasks" (Ostermann, Vatolkin and Ebeling, EURASIP
  Journal on Audio, Speech, and Music Processing 2023:13,
  doi:10.1186/s13636-023-00278-7). Its music is generated, its sound Native
  Instruments' Komplete 11 Ultimate and Best Service's Chris Hein Guitars and
  Ethno World 5, samplers whose makers' terms its licence cannot pass on
  (Native Instruments' bar training artificial intelligence on them). Not
  fetched yet; its mixes, with their notes, beats, chords and keys, only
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
  from a pickup that reads each string. Not fetched yet: its takes are to
  train, some held out to measure; the MP3s of its head-worn and room
  microphones stay out.
- **The Vienna 4x22 Piano Corpus**, by Werner Goebl,
  <https://doi.org/10.21939/4X22>, CC BY 4.0, cited as its page gives it.
  Twenty-two pianists play four excerpts of Chopin, Schubert and Mozart on a
  Bösendorfer SE290 computer-controlled grand, recorded in 1999, its notes the
  piano's own MIDI record of its keys, set on the audio by each take's first
  onset, marked by hand. Not fetched yet: its takes are to train, some
  pianists held out to measure.
- **Dataset for Analysing Effects of Piano Pedalling Techniques**, by Beici
  Liang, <https://doi.org/10.5281/zenodo.3242149>, CC BY 4.0: notes, repeated
  notes, trills, triads and arpeggios written as MIDI files and played by a
  Yamaha Disklavier grand, without the sustain pedal and with it at three
  depths, the MIDI files their notes. Not fetched yet: they are to train; its
  four pieces, played from Saarland Music Data's non-commercial MIDI, stay out.
- **KRAISLER** v1.0, by Hyemi Kim, Jiyun Park, Sein Lee, Taegyun Kwon, Sunjae
  Won and Juhan Nam, <https://doi.org/10.5281/zenodo.21082251>, CC BY 4.0,
  introduced in "KRAISLER: A Multi-Track Dataset of Piano and Violin Duet
  Recordings for Music Information Retrieval Research" (Kim et al.,
  Transactions of the International Society for Music Information Retrieval
  9(1), 2026, doi:10.5334/tismir.338), as its record asks to be cited. A
  pianist and a violinist play excerpts of twenty classical pieces, Kreisler's
  among them, live in two isolated rooms: each instrument's stem alone, the
  piano's notes a Disklavier's MIDI and the violin's annotated. Not fetched
  yet: both stems are to train with their notes, some excerpts held out to
  measure.
- **The MDS Dataset** v1.0.0, by Lukáš Samuel Marták, Patricia Hu and Gerhard
  Widmer, <https://doi.org/10.5281/zenodo.17467279>, CC BY 4.0, introduced in
  "Sound and Music Biases in Deep Music Transcription Models: A Systematic
  Analysis" (EURASIP Journal on Audio, Speech, and Music Processing, 2025,
  doi:10.1186/s13636-025-00428-z). Its page says it "is not intended for
  training models": its Random subset, generated sequences of up to 24 notes
  at once played by a Yamaha Disklavier, only measures. Its Genre subset,
  played from the ADL Piano MIDI dataset, which draws on Lakh's files, and its
  MAEtest subset, MAESTRO's, are not used.
- **The Open Goldberg Variations** and **The Well-Tempered Clavier, Book I**,
  by Kimiko Ishizaka, <https://archive.org/details/OpenGoldbergVariations> and
  <https://archive.org/details/OpenWell-TemperedClavier_Book_I>, CC0 1.0,
  which asks no credit: Bach on Bösendorfer grands at the Teldex Studio,
  Berlin, released with free scores. Book I's recordings are among MusicNet's
  and train with its labels; the Goldberg Variations are to train once a note
  file is aligned to them.

The sets below are non-commercial: they train only weights given away free,
apart from the app, and the share-alike ones put those weights under CC
BY-NC-SA 4.0 (the data rule):

- **GOAT: A Large Dataset of Paired Guitar Audio Recordings and Tablatures**,
  by Jackson Loth and Pedro Sarmento, <https://zenodo.org/records/15690894>, CC
  BY-NC 4.0, non-commercial, given on request, introduced in "GOAT: A Large
  Dataset of Paired Guitar Audio Recordings and Tablatures" (Loth, Sarmento,
  Sarkar, Guo, Barthet and Sandler, ISMIR 2025,
  doi:10.5281/zenodo.17811453). Electric guitars' direct input, several
  guitars and players, among them covers of popular songs, its notes Guitar
  Pro tablatures checked against each take and aligned to it. Not fetched yet:
  its direct input is to train, some takes held out to measure; its amplifier
  renders stay out.
- **RWC Music Database**, by Masataka Goto, Stefan Balke and Meinard Müller,
  <https://doi.org/10.5281/zenodo.18656623>, CC BY-NC 4.0, non-commercial,
  introduced in "RWC Music Database: Popular, Classical, and Jazz Music
  Databases" (Goto, Hashiguchi, Nishimura and Oka, ISMIR 2002) and "RWC Music
  Database: Music Genre Database and Musical Instrument Sound Database" (ISMIR
  2003), with "The Story Behind the RWC Music Database" (TISMIR 2025,
  doi:10.5334/tismir.261) and "RWC Revisited: Towards a Community-Driven MIR
  Corpus" (TISMIR 2026, doi:10.5334/tismir.326), as its record asks to be
  cited. Pop, jazz, classical and genre pieces recorded for the database, whole
  mixes, its notes MIDI files that karaoke transcribers wrote after production,
  aligned to the audio in 2026. Not fetched yet: its mixes are to train with
  those notes placed, some pieces held out to measure.
- **PianoVAM** v1.2, by Yonghyun Kim, Junhyung Park, Joonhyung Bae, Kirak Kim,
  Taegyun Kwon, Alexander Lerch and Juhan Nam,
  <https://huggingface.co/datasets/PianoVAM/PianoVAM_v1>, CC BY-NC 4.0,
  non-commercial, introduced in "PianoVAM: A Multimodal Piano Performance
  Dataset" (ISMIR 2025), as its card asks to be cited. Ten amateur pianists'
  practice on a Disklavier, its MIDI the notes, heard through one microphone.
  Not fetched yet: its audio is to train and its test split to measure; its
  video stays out.
- **The MAESTRO Dataset** v3.0.0, made available by Google LLC,
  <https://magenta.withgoogle.com/datasets/maestro>, CC BY-NC-SA 4.0,
  non-commercial and share-alike, introduced in "Enabling Factorized Piano
  Music Modeling and Generation with the MAESTRO Dataset" (Hawthorne, Stasyuk,
  Roberts, Simon, Huang, Dieleman, Elsen, Engel and Eck, ICLR 2019), as its
  page asks to be cited. Pianists of the International Piano-e-Competition on
  Yamaha Disklaviers, the instruments' MIDI aligned to the audio within about
  3 ms. Not fetched yet: its train split is to train and its validation and
  test splits to measure.
- **MAPS - MIDI Aligned Piano Sounds** v0.4, by Valentin Emiya, Nancy Bertin
  and Roland Badeau, <https://zenodo.org/records/18160555>, CC BY-NC-SA 2.0
  France, non-commercial and share-alike, its pieces played from Bernd
  Krueger's MIDI files (<http://www.piano-midi.de>), introduced in "Multipitch
  estimation of piano sounds using a new probabilistic spectral smoothness
  principle" (Emiya, Badeau and David, IEEE Transactions on Audio, Speech and
  Language Processing, 2010), as its record names. A Yamaha Disklavier playing
  from MIDI files, heard close and from the room. Not fetched yet: its two
  Disklavier parts' chords and pieces are to train; its isolated notes and its
  seven software pianos stay out.
- **Saarland Music Data: MIDI-Audio Piano Music** v2.1, by Meinard Müller,
  Verena Konz, Vlora Arifi-Müller, Wolfgang Bogler and Johannes Zeitler,
  <https://doi.org/10.5281/zenodo.24585449>, CC BY-NC-SA 3.0, non-commercial
  and share-alike, introduced in "Saarland Music Data (SMD)" (Müller, Konz,
  Bogler and Arifi-Müller, ISMIR 2011 late-breaking session), as its record
  asks to be cited. Students of the Hochschule für Musik Saar on a Yamaha
  Disklavier, its MIDI the notes. Not fetched yet: its recordings are to
  train, some held out to measure; its synthesized renders stay out.

## The engine's sounds

The audio module fitted its piano and bass to the University of Iowa Musical
Instrument Samples, by Lawrence Fritts
(<https://theremin.music.uiowa.edu/MIS.html>, free for any use without
restriction), and measured its kit against them and against drum one-shots on
Freesound dedicated to the public domain (CC0 1.0). Neither asks for credit;
stapes renders its corpora on those voices.

## Not used

- The Lakh MIDI Dataset v0.1, by Colin Raffel,
  <https://colinraffel.com/projects/lmd/>, CC BY 4.0, is out: its files are
  transcriptions of commercial songs, and its licence covers the collection,
  not the songs. Slakh2100 (CC BY 4.0) is rendered from it, so it is out with
  it.
- Dagstuhl ChoirSet (S. Rosenzweig et al.,
  <https://doi.org/10.5281/zenodo.4618287>, CC BY-NC-SA 4.0), singing, is not
  taken yet.
- URMP, by Bochen Li, Xinzhao Liu, Karthik Dinesh, Zhiyao Duan and Gaurav
  Sharma, states no licence on its own pages; its Dryad deposit is CC0 1.0
  under Dryad's terms. Planned, not used.
- IDMT-SMT-Guitar and IDMT-SMT-Bass-Single-Track (Fraunhofer IDMT, CC
  BY-NC-ND 4.0) are no-derivatives, so they stay out.
- GAPS (X. Riley et al., its labels CC BY-NC-SA 4.0) takes its audio from
  other parties' YouTube videos, each under its own licence, none read.
- SynthTab (Y. Zang et al., CC BY-NC 4.0) renders tablatures gathered from the
  web (DadaGP) rather than recording them.
- FürElise (R. Wang et al., CC BY-NC 4.0) holds audio synthesized from its
  MIDI, not recorded.
- EGDB, by Yu-Hua Chen, Wen-Yi Hsiao, Tsu-Kuang Hsieh, Jyh-Shing Roger Jang
  and Yi-Hsuan Yang, states no licence for its labels; EGDB-PG
  (<https://zenodo.org/records/19789500>, CC BY 4.0) holds its direct input
  and its renders without them.
- GuitarDuets, by Marios Glytsos, Christos Garoufis, Athanasia Zlatintsi and
  Petros Maragos, renders its training duets on Native Instruments' Session
  Guitarist, whose terms bar training, and its recorded duets carry no notes.
- FiloBass, by Xavier Riley and Simon Dixon, takes its bass lines from
  commercial play-along records and is shared with researchers only.
