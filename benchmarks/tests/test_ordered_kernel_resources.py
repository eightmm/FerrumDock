import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
try:
    import ordered_kernel_resources as probe
finally:
    sys.path.pop(0)


LOG = f"""ptxas info    : Compiling entry function '{probe.ENTRY}' for 'sm_120'
ptxas info    : Function properties for {probe.ENTRY}
    624 bytes stack frame, 528 bytes spill stores, 1280 bytes spill loads
ptxas info    : Used 128 registers, used 1 barriers, 624 bytes cumulative stack size
ptxas info    : Function properties for {probe.EVAL}
    0 bytes stack frame, 68 bytes spill stores, 56 bytes spill loads
"""


class ResourceTests(unittest.TestCase):
    def test_entry_and_helper_are_distinct(self):
        got = probe.resources(LOG, 'sm_120')
        self.assertEqual(got['entry'], dict(stack_bytes=624, spill_store_bytes=528,
                                             spill_load_bytes=1280, registers=128))
        self.assertEqual(got['evaluator'], dict(stack_bytes=0, spill_store_bytes=68, spill_load_bytes=56))

    def test_malformed_or_mixed_report_cannot_pass(self):
        for text in [LOG * 2, LOG.replace('sm_120', 'sm_89'), LOG.replace(probe.EVAL, 'other'),
                     LOG.replace('68 bytes', '-1 bytes'), LOG.replace('128 registers', '0 registers'),
                     LOG.replace(probe.ENTRY, probe.ENTRY + '_other')]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                probe.resources(text, 'sm_120')

    def test_failed_compiler_keeps_attempt_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'probe.ptx'
            src.write_bytes(b'fixture')
            failed = subprocess.CompletedProcess([], 1, stdout=b'compiler failure')
            with patch.object(probe.subprocess, 'run', return_value=failed) as runner:
                with self.assertRaises(subprocess.CalledProcessError):
                    probe.compile_one('compiler', 'sm_120', src, root / 'run')
                self.assertEqual((root / 'run/ptxas.log').read_bytes(), failed.stdout)
                self.assertIn('"exit_code": 1', (root / 'run/attempt.json').read_text())
                with self.assertRaises(FileExistsError):
                    probe.compile_one('compiler', 'sm_120', src, root / 'run')
                runner.assert_called_once()
