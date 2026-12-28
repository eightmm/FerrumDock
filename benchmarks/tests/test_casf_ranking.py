import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

try:
    import scipy.stats
except ImportError:
    scipy = None


def group(target, scores, labels=range(5)):
    return [dict(code=f'{target}_{i}', target=target, logKa=label,
                 vina=score, vinardo=-i, example=-i)
            for i, (score, label) in enumerate(zip(scores, labels, strict=True))]


@unittest.skipIf(scipy is None, 'NumPy and SciPy required')
class RankingPower(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
        try:
            import casf_ranking
            cls.ranking = casf_ranking
        finally:
            sys.path.pop(0)

    def report(self, rows, **options):
        result = self.ranking.report(rows, draws=100, **options)
        json.dumps(result, allow_nan=False)
        return result

    def test_g1_requires_whole_roster_and_native_receipts(self):
        rows = group(1, [4,3,2,1,0])
        rows[0]['g1'] = 0
        with self.assertRaisesRegex(ValueError, 'incomplete G1'):
            self.report(rows)
        for row in rows:
            row['g1'] = -row['vina']
        metrics = self.report(rows)['strata']['all']['paired']['g1_minus_vina']['metrics']
        self.assertAlmostEqual(metrics['predictive_index']['value'], -2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('summary.json','attempts.jsonl','binary'):
                (root/name).write_text('x')
            (root/'plan.json').write_text(json.dumps({'binary':'wrong'}))
            with self.assertRaisesRegex(ValueError, 'feature source drift'):
                self.ranking.replay_g1(rows,root,root,root/'binary','fd')

    def test_directions_and_weighted_inversion(self):
        rows = group(1, [4, 3, 2, 1, 0]) + group(2, [-4, -3, -2, -1, 0])
        rows += group(3, [0, -2, -1, -3, -4], [0, 1, 4, 5, 6])
        targets = self.report(rows[::-1])['per_target']['vina']
        for t, sign in ((1, 1), (2, -1)):
            for key in ('spearman', 'kendall_tau_b', 'predictive_index'):
                self.assertAlmostEqual(targets[t][key]['value'], sign)
        # Total gap weight 32, one reversed pair of weight 3.
        self.assertAlmostEqual(targets[3]['predictive_index']['value'], 26 / 32)
        self.assertEqual(targets[3]['strong_success']['value'], 0)
        self.assertEqual(targets[3]['weak_success']['value'], 1)
        self.assertEqual(targets[3]['top_weak_strict']['value'], 1)

    def test_ties_and_undefined_endpoints(self):
        rows = group(1, [0, -1, -2, -3, -3]) + group(2, [0] * 5)
        rows += group(3, range(5), [0, 1, 2, 3, 3]) + group(4, range(5), [1] * 5)
        result = self.report(rows)
        targets = result['per_target']['vina']
        self.assertAlmostEqual(targets[1]['predictive_index']['value'], 19 / 20)
        self.assertEqual(targets[1]['weak_success']['value'], 0)
        self.assertEqual(targets[1]['top_strong_inclusive']['value'], 1)
        self.assertEqual(targets[2]['predictive_index']['value'], 0)
        self.assertIsNone(targets[2]['spearman']['value'])
        self.assertIsNone(targets[3]['strong_success']['value'])
        self.assertIsNone(targets[3]['weak_success']['value'])
        self.assertEqual(targets[3]['predictive_index']['value'], -1)
        self.assertIsNone(targets[4]['predictive_index']['value'])
        metrics = result['strata']['all']['profiles']['vina']['metrics']
        self.assertEqual(metrics['predictive_index']['defined_targets'], 3)
        self.assertEqual(metrics['kendall_tau_b']['undefined_targets'], 2)
        paired = result['strata']['all']['paired']['vinardo_minus_vina']['metrics']
        self.assertEqual(paired['spearman']['defined_targets'], 2)
        self.assertEqual(paired['weak_success']['defined_targets'], 2)

    def test_missing_and_exposure_keep_whole_targets(self):
        rows = group(1, range(5)) + group(2, [None, -1, -2, -3, -4]) + group(3, range(5))
        rows[-1]['vinardo'] = None
        strict = {r['code'] for r in rows[1:]}
        result = self.report(rows, strict=strict)
        self.assertEqual(result['exposure']['exposed_complexes'], 1)
        self.assertEqual(result['exposure']['exposed_targets'], 1)
        self.assertEqual(result['strata']['exposed_groups']['total'], 5)
        clean = result['strata']['strict_whole_groups']
        self.assertEqual(clean['total'], 10)
        self.assertEqual(clean['profiles']['vina']['missing'], 1)
        self.assertEqual(clean['profiles']['vina']['complete_five'], 1)
        self.assertEqual(clean['paired']['vinardo_minus_vina']['complete_five'], 0)
        self.assertNotIn('predictive_index', result['per_target']['vina'][2])
        paired = result['strata']['all']['paired']['vinardo_minus_vina']
        self.assertEqual(paired['paired_targets'], [1])
        self.assertAlmostEqual(paired['metrics']['spearman']['value'], 2)
        self.assertIsNone(paired['metrics']['spearman']['interval']['low'])
        self.assertEqual(self.report(rows, strict=set())['strata']['strict_whole_groups']['targets'], 0)
        self.assertIsNone(self.report(rows)['exposure'])

    def test_equal_target_weight_and_reproducible_bootstrap(self):
        rows = group(1, range(5)) + group(2, [0, -1, -2, -3, -4], [0, 1, 5, 10, 50])
        result = self.report(rows)
        self.assertEqual(result, self.report(rows[::-1]))
        all_targets = result['strata']['all']
        self.assertEqual(all_targets['profiles']['vina']['metrics']['predictive_index']['value'], 0)
        delta = all_targets['paired']['vinardo_minus_vina']['metrics']['predictive_index']
        self.assertEqual(delta['value'], 1)
        self.assertEqual(delta['interval'], dict(low=0, high=2, valid_draws=100, reason=None))

    def test_invalid_inputs_and_incomplete_roster(self):
        rows = group(1, range(5))
        for invalid in (rows + rows, [rows[0] | {'vina': float('nan')}, *rows[1:]],
                        [rows[0] | {'logKa': float('inf')}, *rows[1:]]):
            with self.assertRaises(ValueError):
                self.report(invalid)
        with self.assertRaises(ValueError):
            self.report(rows, strict={'unknown'})
        short = self.report(rows[:4])['strata']['all']['profiles']['vina']
        self.assertEqual(short['complete_five'], 0)
        self.assertEqual(short['missing'], 0)

    def test_cli_replays_receipts_and_preserves_partial_status(self):
        rows = group(1, [None, -1, -2, -3, -4])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'summary.json').write_text('{}')
            out = root / 'new'
            argv = ['casf_ranking.py', folder, folder, str(out), '--overlap', folder]
            with patch.object(sys, 'argv', argv), \
                    patch.object(self.ranking, 'collect', return_value=(rows, {'binary': 'test'})) as collect, \
                    patch.object(self.ranking, 'strict_ids', return_value={'strict': set()}) as audit:
                self.assertEqual(self.ranking.main(), 3)
                collect.assert_called_once_with(root, root)
                audit.assert_called_once_with(root, rows, root)
                result = json.loads((out / 'summary.json').read_text())
                self.assertEqual(result['exposure']['exposed_targets'], 1)
                self.assertEqual(result['strata']['all']['profiles']['vina']['missing'], 1)
                with self.assertRaises(FileExistsError):
                    self.ranking.main()
