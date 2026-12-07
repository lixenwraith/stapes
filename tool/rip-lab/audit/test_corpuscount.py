#!/usr/bin/env python3
"""test_corpuscount.py: corpuscount.py run on corpora this test writes by hand, with no code of stapes: two loops of
recordings, of frames and no WAV, their events at velocity -1, one stating its lag and a hit it leaves out, held in
left.tsv, and one left out and named in skip.txt; two arranged loops on kits, their strikes by piece; a loop of
notes of the guitar's family; and a hundred arranged loops, a share of them bands. Run with
`python3 -m unittest discover tool/rip-lab/audit`."""
import json, os, struct, subprocess, sys, tempfile, unittest

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'corpuscount.py')


class ACorpusOfRecordings(unittest.TestCase):
    def test_a_from_corpus_is_counted_from_its_labels_and_frames(self):
        """A velocity of -1 is a label that asks nothing and a loop with no WAV is counted from its label and its
        frames' header: the count exits 0 and says the hits, the lag and what is left out; a loop its label leaves
        out that skip.txt does not name, and a hit left out that left.tsv does not hold, may not be."""
        hit = lambda f, drum: {'frame': f, 'end': f, 'drum': drum, 'midi': 0, 'vel': -1, 'wave': -1, 'family': 7}
        note = {'frame': 4, 'end': 12, 'drum': -1, 'midi': 60, 'vel': -1, 'wave': -1, 'family': 1}
        head = {'bpm': 0, 'root': 0, 'scale': 0, 'bars': 0, 'tuning': 0}
        labels = [dict(head, frames=40, events=[hit(3, 0), hit(9, 1), hit(20, 2), hit(30, -1), note], source='a.wav', lag=0.0116, beats=[3, 20],
                       left=[{'frame': 25, 'key': 44, 'drum': 2, 'vel': 45 / 127, 'why': 'no sound'}]),
                  dict(head, frames=30, events=[hit(5, 0)], source='b.wav', skip='hits that draw no onset')]
        with tempfile.TemporaryDirectory() as d:
            for i, l in enumerate(labels):
                with open(f'{d}/loop_{i:03d}.json', 'w') as f: json.dump(l, f)
                with open(f'{d}/loop_{i:03d}.bands', 'wb') as f: f.write(struct.pack('<II', l['frames'], 630) + bytes(4 * 630 * l['frames']))
            with open(d + '/skip.txt', 'w') as f: f.write('loop_001\n')
            with open(d + '/left.tsv', 'w') as f: f.write('loop\tsource\tsec\tframe\tkey\tdrum\tvel\twhy\trise\nloop_000\ta.wav\t0.27870\t25\t44\t2\t0.3543\tno sound\t5.78e-05\n')
            run = subprocess.run([sys.executable, SCRIPT, d], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            for said in ('2 loops: 2 recorded; 1 notes', 'hits: 1 a strike of no line, 1 hihat, 2 kick, 1 snare; events of velocity -1, which ask nothing: 6',
                         'hits put on their sound in 1 loops, by a lag from +11.6 to +11.6 ms, median +11.6; left out: 1, 1 for hits that draw no onset; skip.txt names 1 loops',
                         'hits left out of their labels: 1, 1 for no sound; by key: 44 1; left.tsv rows: 1',
                         "loops with no WAV, counted from their labels and their frames' headers: 2", 'nothing that may not be'):
                self.assertIn(said, run.stdout)
            os.remove(d + '/skip.txt')
            os.remove(d + '/left.tsv')
            run = subprocess.run([sys.executable, SCRIPT, d], capture_output=True, text=True)
            self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
            self.assertIn('MAY NOT BE, a loop left out by its label that states a lag, or that skip.txt lacks: 1', run.stdout)
            self.assertIn("MAY NOT BE, left.tsv's rows that are not the hits its labels leave out: 1", run.stdout)

    def test_b_kits_are_counted_by_piece_and_place(self):
        """A kit's strikes are counted by piece and by kit size, its genes by tenths of their range and its pairs of
        pieces struck on one frame by whether their bands share a place: two pieces in bands 10 and 150 share one of
        two places and none of three, so a frame they strike together counts in the first and not the second. A piece
        that strikes nothing, and a strike that names a drum, may not be."""
        head = {'bpm': 120, 'root': 0, 'scale': 0, 'bars': 1, 'tuning': 0, 'frames': 40, 'kind': 'arranged', 'beats': [0, 10, 20, 30], 'downbeats': [0]}
        strike = lambda f, n: {'frame': f, 'end': f, 'drum': -1, 'midi': 0, 'vel': 0.8, 'wave': -1, 'family': 7, 'part': 'drums', 'piece': n}
        piece = lambda g, b: {'genes': [g] * 13, 'band': b}
        labels = [dict(head, events=[strike(0, 0), strike(0, 1), strike(10, 1), strike(20, 1)], kit=[piece(0.05, 10), piece(0.95, 150)]),
                  dict(head, events=[strike(0, 0), strike(5, 1), strike(30, 2)], kit=[piece(0.5, 300), piece(0.25, 301), piece(0.75, 20)])]
        with tempfile.TemporaryDirectory() as d:
            with open(f'{d}/corpus.json', 'w') as f: json.dump({'loops': 2, 'struck_genes': [f'g{k}' for k in range(13)]}, f)
            for i, l in enumerate(labels):
                with open(f'{d}/loop_{i:03d}.json', 'w') as f: json.dump(l, f)
            run = subprocess.run([sys.executable, SCRIPT, d, 'nowav'], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            for said in ('kits: 2 loops, by size: 2 1, 3 1; 5 pieces, 7 strikes; strikes a piece: fewest 1, median 1, most 3; pieces of one strike: 4',
                         'strikes a piece by kit size, the median and the fewest: 2: 2, 1, 3: 1, 1', 'g0 0 to 1 (0.05 to 0.95)',
                         '1 frames, 1 pairs of pieces', '2 100%, 3 0%', 'nothing that may not be'):
                self.assertIn(said, run.stdout)
            labels[1]['events'] = [dict(strike(0, 0), drum=2), strike(5, 1)]
            with open(f'{d}/loop_001.json', 'w') as f: json.dump(labels[1], f)
            run = subprocess.run([sys.executable, SCRIPT, d, 'nowav'], capture_output=True, text=True)
            self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
            self.assertIn('MAY NOT BE, a piece of a kit that strikes nothing: 1; first: loop 1 piece 2', run.stdout)
            self.assertIn('MAY NOT BE, a strike that names a drum, a key or an instrument: 1', run.stdout)


class AGuitarsRange(unittest.TestCase):
    def test_c_a_guitar_plays_inside_c_sharp_1_to_a6(self):
        """A note of the guitar's family is counted, the range's two ends pass and one key over it may not be; a note of
        another family outside it is no fault."""
        note = lambda midi, family: {'frame': 4, 'end': 12, 'drum': -1, 'midi': midi, 'vel': 0.5, 'wave': -1, 'family': family, 'part': 'single', 'instr': 'guitar_acoustic_000'}
        label = {'bpm': 0, 'root': 0, 'scale': 0, 'bars': 0, 'tuning': 0, 'frames': 40, 'kind': 'overlap', 'events': [note(25, 1), note(93, 1), note(100, 0)]}
        with tempfile.TemporaryDirectory() as d:
            with open(f'{d}/corpus.json', 'w') as f: json.dump({'loops': 1, 'families': ['piano', 'guitar', 'voice', 'bass', 'strings', 'winds', 'synth', 'drums', 'unknown']}, f)
            with open(f'{d}/loop_000.json', 'w') as f: json.dump(label, f)
            run = subprocess.run([sys.executable, SCRIPT, d, 'nowav'], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("notes of the guitar's family: 2, outside C#1 to A6: 0", run.stdout)
            label['events'].append(note(94, 1))
            with open(f'{d}/loop_000.json', 'w') as f: json.dump(label, f)
            run = subprocess.run([sys.executable, SCRIPT, d, 'nowav'], capture_output=True, text=True)
            self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
            self.assertIn("MAY NOT BE, a note of the guitar's family outside C#1 to A6: 1; first: loop 0 midi 94 on guitar_acoustic_000", run.stdout)



class BandsLineUps(unittest.TestCase):
    def test_d_a_band_is_counted_as_its_line_up_against_the_table(self):
        """A hundred arranged loops: with no band's chords (comp) they were drawn by a build from before bands; with the
        table's shares each line-up is counted at its share; a band's line on another family than its band's is said
        and not counted as its line-up; and a line-up's share off the table's past four binomial deviations, 25 loops
        where the table says 5, may not be."""
        fams = ['piano', 'guitar', 'voice', 'bass', 'strings', 'winds', 'synth', 'drums', 'unknown']
        note = lambda part, family: {'frame': 4, 'end': 12, 'drum': -1, 'midi': 60, 'vel': 0.5, 'wave': -1, 'family': fams.index(family), 'part': part}
        loop = lambda *lines: {'bpm': 120, 'root': 0, 'scale': 0, 'bars': 1, 'tuning': 0, 'frames': 40, 'kind': 'arranged', 'beats': [0, 10, 20, 30],
                               'downbeats': [0], 'events': [note(p, f) for p, f in lines]}
        texture = loop(('chords', 'piano'), ('melody', 'synth'))
        band = lambda comp, second, sung: loop(('comp', comp), ('bass', 'bass'), *[second] * bool(second), *[('sung', 'voice')] * sung)
        played = [band('guitar', None, False)] * 5 + [band('guitar', None, True)] * 5 + [band('guitar', ('melody', 'guitar'), False)] * 5 + \
                 [band('guitar', ('arpeggio', 'guitar'), True)] * 5 + [band('piano', None, False)] * 3 + [band('piano', None, True)] * 3
        with tempfile.TemporaryDirectory() as d:
            def count(labels):
                for f in os.listdir(d): os.remove(os.path.join(d, f))
                with open(f'{d}/corpus.json', 'w') as f: json.dump({'loops': len(labels), 'families': fams}, f)
                for i, l in enumerate(labels):
                    with open(f'{d}/loop_{i:03d}.json', 'w') as f: json.dump(l, f)
                return subprocess.run([sys.executable, SCRIPT, d, 'nowav'], capture_output=True, text=True)
            run = count([texture] * 100)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn('arranged, as bands: none, drawn by a build from before them', run.stdout)
            run = count(played + [texture] * 74)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("arranged, as bands (stapes' arrange.go bands): a guitar + bass + kit 5 (5.0%, the table 5%), a guitar + bass + kit + a sung line 5 "
                          '(5.0%, the table 5%), two guitars + bass + kit 5 (5.0%, the table 5%), two guitars + bass + kit + a sung line 5 (5.0%, the table 5%), '
                          'keys + bass + kit 3 (3.0%, the table 3%), keys + bass + kit + a sung line 3 (3.0%, the table 3%); a band with a line on another family: 0', run.stdout)
            run = count(played[:10] + [band('guitar', ('melody', 'piano'), False)] + played[11:] + [texture] * 74)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn('two guitars + bass + kit 4 (4.0%, the table 5%)', run.stdout)
            self.assertIn('a band with a line on another family: 1', run.stdout)
            run = count(played + [band('guitar', None, False)] * 20 + [texture] * 54)
            self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
            self.assertIn("MAY NOT BE, a line-up's share off the table's by more than four binomial deviations: 1; first: a guitar + bass + kit: 25 of 100", run.stdout)


class RegisterLengthAndRings(unittest.TestCase):
    def test_e_notes_at_c6_lengths_tempos_and_rings_are_counted(self):
        """Two arranged loops, of 4 bars at 60 bpm and of 8 at 200: a note at C6 is counted by its part; the loops'
        bars, seconds and tempos; a piano's note and a guitar's let ring past their ends by their rings, the guitar's
        key struck again while it rings. A ring on a voice of a sine, one that ends where its note does and one on a
        drum's hit may not be."""
        fams = ['piano', 'guitar', 'voice', 'bass', 'strings', 'winds', 'synth', 'drums', 'unknown']
        note = lambda f, end, midi, wave, family, part, **ring: dict({'frame': f, 'end': end, 'drum': -1, 'midi': midi, 'vel': 0.5, 'wave': wave,
                                                                      'family': fams.index(family), 'part': part, 'instr': family}, **ring)
        loop = lambda bpm, bars, frames, *events: {'bpm': bpm, 'root': 0, 'scale': 0, 'bars': bars, 'tuning': 0, 'frames': frames, 'kind': 'arranged',
                                                   'beats': [0, 100], 'downbeats': [0], 'events': list(events)}
        labels = [loop(60, 4, 400, note(0, 10, 60, 4, 'piano', 'chords', rings=30), note(10, 20, 84, 4, 'piano', 'chords'), note(40, 50, 60, 4, 'piano', 'chords')),
                  loop(200, 8, 800, note(0, 10, 64, 3, 'guitar', 'comp', rings=50), note(20, 30, 64, 3, 'guitar', 'comp'), note(0, 30, 72, 0, 'synth', 'melody'))]
        with tempfile.TemporaryDirectory() as d:
            def count():
                with open(f'{d}/corpus.json', 'w') as f: json.dump({'loops': 2, 'families': fams, 'waves': ['sine', 'saw', 'square', 'string', 'modal']}, f)
                for i, l in enumerate(labels):
                    with open(f'{d}/loop_{i:03d}.json', 'w') as f: json.dump(l, f)
                return subprocess.run([sys.executable, SCRIPT, d, 'nowav'], capture_output=True, text=True)
            run = count()
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            for said in ('at C6 or over: 1 notes (16.7%); by part: chords 33.3% of 3',
                         'lengths: arranged and bank loops by bars: 4 1, 8 1; seconds a loop from 4.6 to 9.3, median 7.0, mean 7.0; 0.00 hours in all',
                         'tempos: 60 to 200 bpm over 2 tempos; by tempo: 60 1, 200 1',
                         'notes let ring past their end: 2 of 6 (33.3%), past it by 0.23 to 0.46 s, median 0.35, nine in ten under 0.44; by family: piano 1, guitar 1; '
                         'their key struck again while they ring: 1', 'nothing that may not be'):
                self.assertIn(said, run.stdout)
            labels[1]['events'][2]['rings'] = 40
            labels[0]['events'][1]['rings'] = 20
            labels[0]['events'].append({'frame': 5, 'end': 5, 'drum': 0, 'midi': 0, 'vel': 0.5, 'wave': -1, 'family': 7, 'part': 'drums', 'rings': 9})
            run = count()
            self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
            for said in ('MAY NOT BE, a ring on an event that is no note: 1', "MAY NOT BE, a ring that ends at or before its note's end: 1",
                         'MAY NOT BE, a note let ring on a voice neither plucked nor struck: 1'):
                self.assertIn(said, run.stdout)


if __name__ == '__main__':
    unittest.main()
