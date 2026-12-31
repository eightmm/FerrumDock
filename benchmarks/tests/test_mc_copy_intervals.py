import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
from mc_copy_intervals import FIELDS, main, reduce_copy_intervals

MC = 'fd_vina_mc_chunk_warp_f32'
STATE, VEC, ANGLES = 240, 32, 24  # two chains, three torsions
FLEX = [STATE, VEC, VEC, ANGLES, VEC, VEC, ANGLES]
RIGID = [STATE, VEC, VEC, VEC, VEC]


def record(*values):
    return dict(zip(FIELDS, map(str, values)))


def kernel(start, end, name=MC, stream=1, context=1, device=0):
    return record('kernel', device, context, stream, start, end, 0, 2, 128, 80, 0, name)


def copy(start, end, size, kind=2, stream=1, context=1, device=0):
    return record('copy', device, context, stream, start, end, size, 0, 0, 0, 0, kind)


def chunk(at, sizes, **where):
    """Kernel [at, at+10]; first copy 5 ns later, 2 ns copies, 1 ns apart."""
    return [kernel(at, at+10, **where)] + [
        copy(at+15+3*i, at+17+3*i, size, **where) for i, size in enumerate(sizes)]


class CopyIntervalTests(unittest.TestCase):
    def test_intervals_and_unrelated_copies(self):
        rows = [copy(1, 2, 7, kind=1), copy(3, 4, 9),  # before the first MC kernel
                *chunk(100, FLEX), copy(150, 151, 124, kind=1), *chunk(200, RIGID),
                kernel(300, 310, name='fd_vina_build_grid_checked_f32'), copy(311, 312, 4)]
        report = reduce_copy_intervals(reversed(rows), 2)
        first, second = report['chunks']
        self.assertEqual(
            [first[k] for k in ('initial_gap_ns', 'copy_sum_ns', 'inter_copy_gap_ns',
                                'span_ns', 'bytes', 'copies')],
            [5, 14, 6, 25, sum(FLEX), 7])
        self.assertEqual(second['span_ns'], 19)
        self.assertEqual(report['totals']['span_ns'], 44)
        self.assertEqual(report['totals']['bytes'], sum(FLEX + RIGID))
        self.assertEqual(report['chunks_by_copy_count'], {'5': 1, '7': 1})
        self.assertEqual(report['unrelated_copies_by_kind'],
                         {'1': dict(calls=2, sum_ns=2, bytes=131),
                          '2': dict(calls=2, sum_ns=2, bytes=13)})

    def test_snapshot_cannot_cross_an_upload(self):
        rows = chunk(100, FLEX)
        for gap in (111, 117, 126):
            with self.subTest(gap=gap), self.assertRaisesRegex(ValueError, 'DtoH copies'):
                reduce_copy_intervals(rows + [copy(gap, gap+1, 8, kind=1)], 1, (7,))
        rows.extend([copy(140, 141, 4, kind=1), copy(145, 146, 8)])
        report = reduce_copy_intervals(rows, 1, iter([7]))
        self.assertEqual(report['unrelated_copies_by_kind']['2']['bytes'], 8)

    def test_interleaved_streams_contexts_and_devices(self):
        rows = [r for where in ({}, dict(stream=2), dict(context=2), dict(device=1))
                for r in chunk(100, RIGID, **where)]
        self.assertEqual(reduce_copy_intervals(rows, 4)['chunk_count'], 4)

    def test_gap_coverage_counts_other_streams_only_once(self):
        # Two gaps [110,115) overlap two kernels [112,122) for 3 ns.
        # Another context/device must not fill the remaining 2 ns.
        rows = [*chunk(100, RIGID), *chunk(100, RIGID, stream=2),
                *chunk(112, FLEX, stream=3), *chunk(112, FLEX, stream=4),
                *chunk(105, FLEX, context=2), *chunk(105, FLEX, device=1)]
        report = reduce_copy_intervals(reversed(rows), 6)
        primary, second, third = report['mc_timeline_by_context']
        self.assertEqual(primary, dict(device=0, context=1, kernel_span_ns=22,
                                     kernel_union_ns=20, kernel_sum_ns=40,
                                     gap_sum_ns=20, gap_during_kernel_ns=6))
        self.assertEqual([(r['device'], r['context'], r['gap_during_kernel_ns'])
                          for r in (second, third)], [(0, 2, 0), (1, 1, 0)])

    def test_gap_coverage_handles_touching_intervals(self):
        rows = [*chunk(100, FLEX), *chunk(110, FLEX, stream=2),
                *chunk(125, FLEX, stream=3)]
        timeline, = reduce_copy_intervals(rows, 3)['mc_timeline_by_context']
        self.assertEqual(timeline['kernel_span_ns'], 35)
        self.assertEqual(timeline['kernel_union_ns'], 30)
        self.assertEqual(timeline['gap_during_kernel_ns'], 5)
        self.assertEqual(timeline['gap_sum_ns'], 15)

    def test_best_only_needs_opt_in(self):
        for sizes in ([STATE, VEC, VEC], [STATE, VEC, VEC, ANGLES]):
            with self.assertRaises(ValueError):
                reduce_copy_intervals(chunk(100, sizes), 1)
            self.assertEqual(reduce_copy_intervals(chunk(100, sizes), 1, (3, 4))['chunk_count'], 1)

    def test_bad_coverage_is_rejected(self):
        good = chunk(100, FLEX)
        cases = {
            'no copies': good[:1],
            'truncated': good[:-1],
            'extra copy': good + [copy(160, 161, 4)],
            'wrong size': chunk(100, FLEX[:-1] + [ANGLES+8]),
            'bad state': chunk(100, [STATE+1] + RIGID[1:]),
            'next kernel before last copy': good[:3] + [kernel(120, 121)] + good[3:],
            'copy overlaps kernel': [good[0], copy(109, 116, STATE)] + good[2:],
            'copies overlap': good[:2] + [copy(116, 119, VEC)] + good[3:],
            'duplicate': good + good[-1:],
        }
        for label, rows in cases.items():
            with self.subTest(label), self.assertRaises(ValueError):
                reduce_copy_intervals(rows, 1)
        for expected in (0, 2):
            with self.subTest(expected=expected), self.assertRaises(ValueError):
                reduce_copy_intervals(good, expected)

    def test_nonsensical_records_are_rejected(self):
        good = chunk(100, RIGID)
        for index, field, value in (
                (0, 'name', 'fd_vina_steric_exchange_f32'),
                (0, 'name', 'fd_vina_mc_chunk_ragged_f32'), (0, 'name', 'fd_new_mc_chunk'),
                (0, 'bytes', '1'), (0, 'grid_x', '0'), (0, 'kind', 'marker'),
                (0, 'start', '0'), (0, 'end', '99'), (0, 'end', '100'), (1, 'start', 'x'), (1, 'bytes', '0'),
                (1, 'stream', '-1'), (1, 'name', 'memcpy'), (1, 'grid_x', '1'), (1, 'end', None)):
            rows = [dict(r) for r in good]
            rows[index][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                reduce_copy_intervals(rows, 1)
        missing = {k: v for k, v in good[0].items() if k != 'bytes'}
        for bad in (missing, {**good[0], None: ['extra']}):
            with self.assertRaises(ValueError):
                reduce_copy_intervals([bad] + good[1:], 1)

    def test_independent_snapshot_inventory_detects_plausible_truncation(self):
        # Four torsions produce the same byte count as a Vec4. A partial
        # seven-copy snapshot can therefore look like a valid rigid one.
        rows = chunk(100, [STATE] + [VEC] * 6)
        expected = [(2, 4, True)]
        self.assertEqual(reduce_copy_intervals(rows, 1, expected_shapes=expected)['chunk_count'], 1)
        for n in (3, 4, 5):
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, 'inventory'):
                reduce_copy_intervals(rows[:1+n], 1, (3, 4, 5, 7), expected_shapes=expected)
        for shape in ((2, 3, True), (3, 4, True), (2, 4, False)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, 'inventory'):
                reduce_copy_intervals(rows, 1, expected_shapes=[shape])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace, out = Path(tmp)/'trace.tsv', Path(tmp)/'out.json'
            lines = [FIELDS] + [[r[k] for k in FIELDS] for r in chunk(100, RIGID)]
            trace.write_text(''.join('\t'.join(line) + '\n' for line in lines))
            inventory = Path(tmp)/'inventory.json'
            argv = [str(trace), str(out), '--expected-chunks', '1', '--inventory', str(inventory)]
            for bad in (None, [[2, 0]], [[2, 0, 1]], [[2, False, True]], [[2, 4, True]]):
                inventory.write_text(json.dumps(bad))
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    main(argv)
                self.assertFalse(out.exists())
            inventory.write_text(json.dumps([[2, 0, True]]))
            with contextlib.redirect_stdout(io.StringIO()):
                main(argv)
            report = json.loads(out.read_text())
            self.assertEqual(report['chunk_count'], 1)
            self.assertTrue(report['inventory_checked'])
            with self.assertRaises(ValueError):
                main(argv)  # never overwrite


if __name__ == '__main__':
    unittest.main()
