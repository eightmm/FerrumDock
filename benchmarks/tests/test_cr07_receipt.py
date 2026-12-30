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
