import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
import replay_wave as replay


class ReplayTests(unittest.TestCase):
    def test_controls_bind_counters_and_policy_to_raw_manifest(self):
        plan = dict(binary_sha256='a'*64, device_ordinal=0, modes=50)
        cfg = dict(seed=42, search_evaluation_budget=32768, optimizer='opt00', num_modes=50,
                   exhaustiveness=16, local_max_evaluations=128, rmsd_metric='direct', rmsd_cutoff_angstrom=2.)
        manifest = dict(status='completed', exit_code=0, effort={'total_evaluations': 32768},
                        cuda_execution=dict(device_ordinal=0), configuration=cfg, objective={}, timing_ms={},
                        steric_cooperative={'mutations_accepted': 100}, build=dict(executable_sha256='a'*64))
        r = dict(manifest, mode='serial', seed=42, cap=32768, argv=['dock', '--benchmark-steric-control'])
        replay.check_manifest(r, manifest, plan)
        for patch in (dict(steric_cooperative={'mutations_accepted': 101}), dict(effort={}),
                      dict(configuration=dict(cfg, seed=43)), dict(mode='batch'), dict(seed=43), dict(cap=123)):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                replay.check_manifest(dict(r, **patch), manifest, plan)

    def test_p5_raw_checks(self):
        raw = dict(seed=42, arm='test', max_evals=32768, screen_evals=3, fast_evals=3,
                   full_evals=4, emp_evals=0, audit_evals=1, audit_reserve=1, final_evals=0,
                   total_evals=11, modes=1, first_hit=1, best_rmsd=1., top1_rmsd=1.)
        row = dict(raw, returncode=0, status='completed')
        self.assertEqual(replay.validate_p5(row, raw), (1, 11))
        for patch in (dict(first_hit=0), dict(audit_reserve=0), dict(total_evals=10), dict(modes=0)):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                replay.validate_p5(dict(row, **patch), dict(raw, **patch))
        with self.assertRaises(ValueError):
            replay.validate_p5(dict(row, seed=43), raw)
        with self.assertRaises(ValueError):
            replay.load('{"best_rmsd":1e999}')

    def test_failed_attempts_stay_in_denominator_without_a_summary(self):
        targets = [f'{i:04d}' for i in range(24)]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'plan.json').write_text(json.dumps(dict(cohort=targets, arms=replay.ARMS,
                seeds=replay.SEEDS, max_evals=32768)))
            path = root / 'attempts.jsonl'
            rows = [json.dumps(dict(target=t, seed=s, arm=a, max_evals=32768, status='failed',
                                    reason='nonzero', wall_s=1)) + '\n'
                    for t in targets for s in replay.SEEDS for a in replay.ARMS]
            path.write_text(''.join(rows))
            records, summary, issues, _ = replay.reduce_run(root)
            self.assertEqual((len(records), len(issues)), (432, 432))
            self.assertTrue(all(r['attempts'] == 72 and r['top1'] == 0 for r in summary))
            for bad in (rows[:-1], rows[:-1] + rows[:1]):
                path.write_text(''.join(bad))
                with self.assertRaises(ValueError):
                    replay.reduce_run(root)
