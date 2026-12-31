from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vina127_trace import read

FOOTER = 'timing setup_s=0.1 dock_and_output_s=3.0\n'
# As printed by vina127_reference.rs; no torsions leaves two spaces before '#'.
INIT = 'init 0 -7.5 1 -2.25 0.000000000000000012 1 0 0 0  # chain=0\n'
TRIAL = 'trial 0 0.5 0 0 0 1 0 0 0 -3.1 0.2 # chain=0\n'
HUNT = 'hunt 12 -1 0 0 0 1 0 0 0  # chain=0\n'
TRACE = INIT + TRIAL + HUNT


class StrictDockTraceReadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'trace'

    def read(self, text, upstream=False, **kwargs):
        self.path.write_text(text)
        return read(self.path, upstream, **kwargs)

    def reject(self, text):
        with self.subTest(text=text), self.assertRaises(ValueError):
            self.read(text, dock_only=True)

    def test_accept_current_output(self):
        second = TRACE.replace('chain=0', 'chain=1')
        chains, work = self.read(TRACE + second + FOOTER, dock_only=True)
        self.assertEqual((len(chains), work), (2, 0))
        self.assertEqual(chains[0][2][1][0], 12)

    def test_accept_finite_nonnegative_footer_times(self):
        for value in ('0', '12', '2.5e-05', '1E+3', '7e2'):
            for footer in (f'timing setup_s={value} dock_and_output_s=1\n',
                           f'timing setup_s=1 dock_and_output_s={value}\n'):
                with self.subTest(footer=footer):
                    self.assertEqual(len(self.read(TRACE + footer, dock_only=True)[0]), 1)

    def test_reject_bad_footer_times(self):
        for value in ('.', '1.2.3', '..', '-1', '-0.5', 'nan', 'inf', '1e999', '1e', '1_0', ''):
            self.reject(TRACE + f'timing setup_s={value} dock_and_output_s=1\n')
            self.reject(TRACE + f'timing setup_s=1 dock_and_output_s={value}\n')

    def test_reject_empty_and_comment_lines(self):
        for extra in ('\n', '   \n', '# chain=0\n', '# warning: fell back\n', '\x0c\n'):
            self.reject(extra + TRACE + FOOTER)
            self.reject(INIT + extra + TRIAL + HUNT + FOOTER)
            self.reject(TRACE + extra + FOOTER)
        self.reject(TRACE + FOOTER + '\n')

    def test_reject_text_hidden_by_exotic_line_breaks(self):
        for sep in ('\x0c', '\x0b', '\x1c', '\u2028'):
            self.reject(INIT.rstrip('\n') + sep + TRIAL + HUNT + FOOTER)

    def test_reject_malformed_counters_and_values(self):
        for counter in ('12.0', '1.2e1', '+12', '-0', '1_2', '\u0661\u0662', '9' * 400):
            self.reject(TRACE.replace('hunt 12 ', f'hunt {counter} ') + FOOTER)
        for value in ('-1_0', '+1', 'nan', 'inf', '1e999', '0x1'):
            self.reject(TRACE.replace('hunt 12 -1 ', f'hunt 12 {value} ') + FOOTER)

    def test_reject_trailing_or_mislabelled_text(self):
        for tail in ('# chain=0 lost device', '# chain=0 # chain=0', '# chain=00',
                     '# chain=1', '#chain=0 x', ''):
            self.reject(INIT + TRIAL + HUNT.replace('# chain=0', tail) + FOOTER)

    def test_historical_parsers_unchanged(self):
        loose = '\n# note\n' + TRACE.replace('hunt 12 ', 'hunt 12.0 ')
        self.assertEqual(len(self.read(loose)[0]), 1)
        upstream = loose.replace('# chain=0', '') + 'calls 20 16\n'
        for dock_only in (False, True):
            self.assertEqual(self.read(upstream, True, dock_only=dock_only)[1], 20)


if __name__ == '__main__':
    unittest.main()
