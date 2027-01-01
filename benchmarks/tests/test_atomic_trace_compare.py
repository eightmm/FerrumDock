from array import array
import sys
import unittest

from benchmarks.empirical_scoring import atomic_trace_compare as cmp
from benchmarks.empirical_scoring import atomic_trace_device as wire

FIN, F = wire.FLAGS['FINISHED'], wire.FILL


def build_buffer(chains):
    words = array('I', [F] * wire.TOTAL_WORDS)
    for idx, ch in enumerate(chains):
        base, rows = idx * wire.STRIDE, ch['rows']
        words[base : base + wire.WORDS] = array('I', [
            ch.get('count', len(rows)), ch.get('solve', 0), ch.get('flags', FIN),
            ch.get('magic', wire.MAGIC), ch.get('mutate', F), *ch.get('tail', (F, F, F)),
        ])
        for r, row in enumerate(rows):
            off = base + (r + 1) * wire.WORDS
            words[off : off + wire.WORDS] = array('I', row)
    if sys.byteorder != 'little':
        words.byteswap()
    return words


def mk_row(status, solve=0, c=(1, 2), g=(3, 4), total=5, upper=6):
    c_lo, c_hi = c if status & wire.STATUS['DIGEST'] else (F, F)
    g_lo, g_hi = g if status & wire.STATUS['DIGEST'] else (F, F)
    tot = total if status & wire.STATUS['TOTAL'] else F
    return (status, solve, c_lo, c_hi, g_lo, g_hi, tot, upper)


class AtomicTraceCompareTests(unittest.TestCase):
    def test_valid_phase_masks_and_natural_sentinels(self):
        rows = [
            mk_row(1, solve=0, upper=F),
            mk_row(3, solve=1, c=(F, F), g=(0, F), upper=7),
            mk_row(5, solve=2, total=F, upper=8),
            mk_row(7, solve=3, c=(F, 1), g=(2, F), total=F, upper=F),
            mk_row(15, solve=4, c=(10, 20), g=(30, 40), total=0x3f800000, upper=0x40000000),
        ]
        parsed = cmp.parse(build_buffer([dict(solve=4, rows=rows)]).tobytes(), [5])
        got = parsed[0]['rows']
        self.assertEqual([r['status'] for r in got], [1, 3, 5, 7, 15])
        self.assertEqual((got[0]['solve'], got[0]['upper_bits'], got[0]['coords_digest'], got[0]['total_bits']), (0, F, None, None))
        self.assertEqual((got[1]['coords_digest'], got[1]['total_bits']), ((F << 32) | F, None))
        self.assertEqual((got[2]['coords_digest'], got[2]['total_bits']), (None, F))
        self.assertEqual((got[3]['total_bits'], got[4]['coords_digest']), (F, (20 << 32) | 10))
        self.assertEqual(cmp.first_differences(parsed, parsed), dict(chain_count=None, chains={}))

    def test_rejects_bad_bounds_flags_counts_tails_and_phase_bits(self):
        buf = build_buffer([dict(rows=[mk_row(15)])])
        raw = buf.tobytes()
        with self.assertRaises(ValueError):
            cmp.parse(raw[:-4], [1])
        for bad_counts in ([0] * (wire.CHAINS + 1), [-1], [wire.ROWS + 1], [True], '1'):
            with self.assertRaises(ValueError):
                cmp.parse(raw, bad_counts)
        with self.assertRaises(ValueError):
            cmp.parse(raw, [1], allow_mutation=1)
        bad_cases = [
            dict(magic=0x12345678, rows=[mk_row(15)]), dict(tail=(F, 0, F), rows=[mk_row(15)]),
            dict(flags=0, rows=[mk_row(15)]), dict(flags=FIN | wire.FLAGS['OVERFLOW'], rows=[mk_row(15)]),
            dict(flags=FIN | wire.FLAGS['UNTRACED_LBFGS'], rows=[mk_row(15)]),
            dict(flags=FIN | 16, rows=[mk_row(15)]), dict(mutate=wire.MUTATE_TAG | 0, rows=[mk_row(5)]),
            dict(count=2, rows=[mk_row(15)]), dict(rows=[(2, 0, 1, 2, 3, 4, 5, 6)]),
            dict(rows=[(9, 0, 1, 2, 3, 4, 5, 6)]), dict(rows=[(1, 0, 0, F, F, F, F, 6)]),
            dict(rows=[(3, 0, 1, 2, 3, 4, 0, 6)]), dict(rows=[(5, 0, F, F, F, 0, 5, 6)]),
        ]
        for ch in bad_cases:
            with self.assertRaises(ValueError):
                cmp.parse(build_buffer([ch]).tobytes(), [1])
        for word_idx in (2 * wire.WORDS, wire.STRIDE):
            dirty = array('I', buf)
            dirty[word_idx] = 0
            with self.assertRaises(ValueError):
                cmp.parse(dirty.tobytes(), [1])

    def test_issued_solve_ids_must_be_monotone_and_bound_to_header(self):
        for rows, solve in (([mk_row(1, solve=F)], F),
                            ([mk_row(1, solve=2), mk_row(1, solve=1)], 2),
                            ([mk_row(1, solve=4)], 3)):
            with self.subTest(solve=solve, rows=rows), self.assertRaisesRegex(ValueError, 'solve id'):
                cmp.parse(build_buffer([dict(rows=rows, solve=solve)]).tobytes(), [len(rows)])
        # A final solve can start and reject before evaluating a pose.
        self.assertEqual(cmp.parse(build_buffer([dict(rows=[mk_row(15)], solve=4)]).tobytes(), [1])[0]['solve'], 4)

    def test_mutation_controls_and_consistency(self):
        rows = [mk_row(5), mk_row(15)]
        hit = build_buffer([dict(flags=FIN | wire.FLAGS['MUTATED'], mutate=wire.MUTATE_TAG | 1, rows=rows)]).tobytes()
        with self.assertRaises(ValueError):
            cmp.parse(hit, [2], allow_mutation=False)
        self.assertEqual(cmp.parse(hit, [2], allow_mutation=True)[0]['mutate'], wire.MUTATE_TAG | 1)
        for target in (0, 2):
            missed = build_buffer([dict(flags=FIN, mutate=wire.MUTATE_TAG | target, rows=rows)]).tobytes()
            self.assertEqual(cmp.parse(missed, [2], allow_mutation=True)[0]['flags'], FIN)
        for flags, mutate in [
            (FIN | wire.FLAGS['MUTATED'], F), (FIN, 0x12340000), (FIN, wire.MUTATE_TAG | wire.ROWS),
            (FIN, wire.MUTATE_TAG | 1), (FIN | wire.FLAGS['MUTATED'], wire.MUTATE_TAG | 0),
        ]:
            with self.assertRaises(ValueError):
                cmp.parse(build_buffer([dict(flags=flags, mutate=mutate, rows=rows)]).tobytes(), [2], allow_mutation=True)

    def test_first_differences_per_chain_header_length_and_no_cross_chain_order(self):
        a = cmp.parse(build_buffer([
            dict(solve=1, rows=[mk_row(15, g=(3, 4)), mk_row(15, g=(3, 4))]),
            dict(solve=1, rows=[mk_row(5, total=10)]), dict(solve=1, rows=[mk_row(15)]),
            dict(solve=1, rows=[mk_row(15)]), dict(solve=1, rows=[mk_row(5, total=10)]),
        ]).tobytes(), [2, 1, 1, 1, 1])
        b = cmp.parse(build_buffer([
            dict(solve=1, flags=FIN | wire.FLAGS['MUTATED'], mutate=wire.MUTATE_TAG | 1,
                 rows=[mk_row(15, g=(3, 4)), mk_row(15, g=(9, 4))]),
            dict(solve=1, rows=[mk_row(15, total=20)]), dict(solve=1, rows=[mk_row(15), mk_row(15)]),
            dict(solve=2, rows=[mk_row(15)]), dict(solve=1, rows=[mk_row(15, total=10)]),
        ]).tobytes(), [2, 1, 2, 1, 1], allow_mutation=True)
        diff = cmp.first_differences(a, b)
        self.assertIsNone(diff['chain_count'])
        self.assertEqual(list(diff['chains']), [0, 1, 2, 3, 4])
        self.assertEqual((diff['chains'][0]['row'], diff['chains'][0]['reason']), (1, 'grad_digest'))
        self.assertIn('flags', diff['chains'][0]['header'])
        self.assertEqual((diff['chains'][1]['row'], diff['chains'][1]['reason']), (0, 'total_bits'))
        self.assertEqual((diff['chains'][2]['row'], diff['chains'][2]['reason'], diff['chains'][2]['length']), (1, 'length', (1, 2)))
        self.assertEqual((diff['chains'][3]['row'], diff['chains'][3]['reason'], diff['chains'][3]['header']), (None, 'header', dict(solve=(1, 2))))
        self.assertEqual((diff['chains'][4]['row'], diff['chains'][4]['reason']), (0, 'status'))
        self.assertEqual(cmp.first_differences(a[:2], b)['chain_count'], (2, 5))
