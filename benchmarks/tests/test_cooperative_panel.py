import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
import cooperative_panel as panel


class CooperativePanelTests(unittest.TestCase):
    def test_paired_target_deltas_and_failed_attempts(self):
        ids = ['a','b']
        def row(hit, status='ok'):
            return dict(status=status,common_output={'top1_success_2a':hit})
        baseline = {(c,s):row(c=='a') for c in ids for s in panel.SEEDS}
        arm = {(c,s):row(c=='b') for c in ids for s in panel.SEEDS}
        arm['b',42] = row(True,'search_error')
        result = panel.contrast(baseline,arm,ids,'top1_success_2a')
        self.assertEqual((result['gains'],result['losses'],result['delta_pp']),(4,5,-10))
        self.assertEqual((result['low_pp'],result['high_pp']),(-100,80))

    def test_local_depth_requires_identical_initial_cohorts(self):
        key = ('a',42)
        baseline = {panel.ARMS[0]: {key: {'cohort_sha256': 'a'}}}
        candidate = {panel.ARMS[0]: {key: {'cohort_sha256': 'b'}}}
        with self.assertRaisesRegex(ValueError,'start mismatch'):
            list(panel.summarize(candidate,['a'],baseline))

    def test_missing_shards_fail_before_statistics(self):
        with self.assertRaisesRegex(ValueError,'incomplete panel'):
            panel.read_panel(Path(__file__).parent,Path('.'),['missing'])
