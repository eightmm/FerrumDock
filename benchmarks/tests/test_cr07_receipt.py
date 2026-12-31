import unittest

from benchmarks.empirical_scoring import cr07_receipt as receipt


class DiagnosticReceipt(unittest.TestCase):
    digest = 'a' * 64

    def fixture(self, serial=False, n=4):
        name = 'test live_cr07_first_resident_mc_divergence ... '
        start = 'CR07 PTX ' + self.digest
        return ['running 1 test', name + start if serial else start,
                *receipt.schedule(n), 'ok' if serial else name + 'ok',
                'test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 10 filtered out; finished in 2.00s']

    def check(self, lines, n=4, code=0):
        return receipt.verify('\n'.join(lines).encode(), self.digest, n, code)

    def test_unmodified_and_fresh_matrix(self):
        for serial in (False, True):
            self.assertEqual(self.check(self.fixture(serial, 0), 0)['fixture_comparisons'], 36)
            lines = self.fixture(serial)
            result = self.check(lines)
            self.assertEqual(result['prefix_launch_groups'], 408)
            self.assertEqual(result['fixture_comparisons'], 804)
            self.assertEqual(lines[4], 'fresh prefix init_cap=1 proposals=0 replay=1/4')
            self.assertEqual(lines[-7], 'fresh prefix init_cap=4 proposals=6 replay=4/4')
            self.assertEqual(lines[-3], 'staged ordered sequential vs concurrent original chunk 1hsg: matched through 6 requested proposals')

    def test_no_partial_or_duplicated_success(self):
        lines = self.fixture()
        for broken in [lines[:-1], lines[:5] + lines[6:], lines + lines,
                       lines[:4] + [lines[6]] + lines[5:],
                       [s.replace('10gs', '1hsg') for s in lines],
                       [s.replace(self.digest, 'b' * 64) for s in lines]]:
            with self.assertRaises(ValueError):
                self.check(broken)
        for n, code in [(4, 1), (4, 124), (0, 0), (33, 0)]:
            with self.assertRaises(ValueError):
                self.check(lines, n, code)

    def test_failure_keeps_checkpoint_diagnostic(self):
        with self.assertRaisesRegex(ValueError, '10gs seed=44 first differing checkpoint'):
            self.check(['ordinary 10gs seed=44 first differing checkpoint after 1 requested proposals'], code=101)

    def test_exact_harness_and_physical_lines(self):
        for serial in (False, True):
            lines = self.fixture(serial, 0)
            log = ('\r\n' + '\r\n'.join(lines) + '\r\n').encode()
            self.assertEqual(receipt.verify(log, self.digest, 0, 0)['fixture_comparisons'], 36)
            for bad in ('..s', '1.2.3s', '.5s', '2.s', '２.00s'):
                with self.subTest(serial=serial, duration=bad), self.assertRaises(ValueError):
                    self.check(lines[:-1] + [lines[-1].replace('2.00s', bad)], 0)
            for separator in ('\v', '\r', '\u2028'):
                merged = lines[:2] + [separator.join(lines[2:4])] + lines[4:]
                with self.subTest(serial=serial, separator=separator), self.assertRaises(ValueError):
                    self.check(merged, 0)
            with self.assertRaises(ValueError):
                self.check(lines[:2] + [' ' + lines[2]] + lines[3:], 0)
            for code in (False, 0.0):
                with self.assertRaises(ValueError):
                    self.check(lines, 0, code)

    def test_rejects_blank_and_mixed_records_inside_prefix_group(self):
        for serial in (False, True):
            lines = self.fixture(serial, 1)
            split = lines.index('ordinary sequential vs concurrent original chunk 1stp: '
                                'matched through 0 requested proposals')
            for ending in ('\n', '\r\n'):
                with self.subTest(serial=serial, ending=ending):
                    # Libtest separates completion from its summary with a blank line.
                    framed = ['', *lines[:-1], '', lines[-1], '', '']
                    result = receipt.verify(ending.join(framed).encode(), self.digest, 1, 0)
                    self.assertEqual(result['fixture_comparisons'], 228)
                    blank = lines[:split] + [''] + lines[split:]
                    with self.assertRaisesRegex(ValueError, 'blank'):
                        receipt.verify(ending.join(blank).encode(), self.digest, 1, 0)
            mixed = '\n'.join(lines[:split]) + '\n' + '\r\n'.join(lines[split:])
            with self.assertRaisesRegex(ValueError, 'mixed'):
                receipt.verify(mixed.encode(), self.digest, 1, 0)

    def test_first_failure_keeps_fresh_replay_and_field(self):
        lines = self.fixture(serial=True, n=1)
        marker = 'fresh prefix init_cap=4 proposals=0 replay=1/1'
        start = lines.index(marker, lines.index(
            'ordinary sequential vs concurrent one proposal 1hsg: matched through 6 requested proposals'))
        checkpoint = ('ordinary sequential vs concurrent original chunk 10gs seed=44 '
                      'first differing checkpoint after 0 requested proposals: '
                      '(evaluations, iterations, best chain) (953, 256, Some(1)) vs (953, 256, Some(1))')
        field = 'chain 0 first unequal field cur_total_energy: -4.5940986 vs -4.5972805'
        failed = lines[:start + 3] + [checkpoint, field, 'left: ...', 'right: ...',
                                      checkpoint.replace('10gs seed=44', '1hsg seed=45')]
        with self.assertRaises(ValueError) as error:
            self.check(failed, 1, 101)
        message = str(error.exception)
        self.assertIn(marker, message)
        self.assertIn(checkpoint, message)
        self.assertIn(field, message)
        self.assertNotIn('1hsg seed=45', message)
        for broken in (failed[:start - 1] + failed[start:],
                       [s.replace('seed=44', 'seed=42') for s in failed],
                       [s.replace('after 0 requested', 'after 1 requested') for s in failed]):
            with self.assertRaises(ValueError) as error:
                self.check(broken, 1, 101)
            self.assertNotIn(marker, str(error.exception))
        failed[1] = failed[1].replace(self.digest, 'b' * 64)
        with self.assertRaisesRegex(ValueError, 'PTX'):
            self.check(failed, 1, 101)

    def test_new_fold_does_not_inherit_previous_prefix(self):
        lines = self.fixture(n=1)
        start = lines.index('in-loop ordered same seed original chunk 3ptb: '
                            'matched through 8 requested proposals')
        checkpoint = ('in-loop ordered same seed original chunk 3ptb seed=42 '
                      'first differing checkpoint after 8 requested proposals: mismatch')
        with self.assertRaises(ValueError) as error:
            self.check(lines[:start] + [checkpoint], 1, 101)
        self.assertEqual(str(error.exception), checkpoint)

    def test_stepwise_failure_before_other_fixtures_finish(self):
        lines = self.fixture(n=1)
        start = lines.index('ordinary sequential vs concurrent one proposal 3ptb: '
                            'matched through 6 requested proposals')
        # Rust emits stepwise failures at the checkpoint, before successes
        # for earlier fixtures that only appear at the final checkpoint.
        checkpoint = ('ordinary sequential vs concurrent one proposal 10gs seed=44 '
                      'first differing checkpoint after 1 requested proposals: '
                      '(evaluations, iterations, best chain) (953, 256, Some(1)) vs (953, 256, Some(1))')
        with self.assertRaises(ValueError) as error:
            self.check(lines[:start] + [checkpoint] + lines[start:], 1, 101)
        self.assertEqual(str(error.exception), checkpoint)
