import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.empirical_scoring import run_p5_search_ablation as p5


class P5RunnerTests(unittest.TestCase):
    def test_wide_failure_remains_in_denominator_and_json_is_finite(self):
        from benchmarks.empirical_scoring import run_p5b_sampling_ablation as wide
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'box.json').write_text('{"center":[1,2,3],"size":[12,14,16]}')
            arm = wide.DEFAULT_ARMS[2]
            request = (Path('fd'), root, '10gs', arm, 42, 4096)
            with patch.object(p5.subprocess, 'run', return_value=subprocess.CompletedProcess([], 1, '', 'bad')):
                failed = wide.run_one(request, strict=True)
            self.assertEqual(failed['status'], 'failed')
            self.assertIsNone(failed['top1_rmsd'])
            self.assertIn('--cap-search-and-final', failed['command'])
            summary = wide.summarize_arms(['10gs'], [arm], [failed], arm)[0]
            self.assertEqual((summary['failures'], summary['n'], summary['top1']), (1, 1, 0))
            self.assertIsNone(summary['median_total_evals'])
            json.dumps([failed, summary], allow_nan=False)
            with self.assertRaises(ValueError):
                wide.summarize_arms(['10gs'], [arm], [failed, failed], arm)

    def execute(self, **updates):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'box.json').write_text('{"center":[1,2,3],"size":[12,14,16]}')
            row = dict(arm=p5.ARMS[0],seed=42,max_evals=100,total_evals=100,first_hit=0,
                       modes=1,top1_rmsd=2.8,best_rmsd=2.8,search_ms=1.,total_ms=2.,proposals=3,
                       clash_rejected=0,fast_min=0,full_ref=2,emp_evals=0,clash_audit_checked=0,clash_audit_better=0,
                       fast_promotions=0,screen_evals=0,fast_evals=0,full_evals=100,audit_evals=0,final_evals=0)
            row.update(updates)
            result = subprocess.CompletedProcess([],0,json.dumps(row),'')
            with patch.object(p5.subprocess,'run',return_value=result):
                return p5.run_one((Path('fd'),root,'target',p5.ARMS[0],42,100))

    def test_rejects_wrong_identity_budget_or_nonfinite(self):
        for update in (dict(seed=43),dict(arm='other'),dict(total_evals=101),dict(total_evals=True),
                       dict(top1_rmsd=float('nan')),dict(total_ms=float('inf')),dict(first_hit=2)):
            with self.subTest(update=update):
                self.assertEqual(self.execute(**update)['status'],'failed')

    def test_no_pose_does_not_become_hit(self):
        row = self.execute(modes=0,top1_rmsd=None,best_rmsd=None)
        self.assertEqual(row['status'],'no_valid_pose')
        self.assertIsNone(row['best_rmsd'])
        self.assertTrue(row['reason'])
        self.assertEqual(self.execute()['status'],'completed')
