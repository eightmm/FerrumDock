import json
import math
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    import scipy.stats
except ImportError:
    np = None


def group(target, scores, affinities=None):
    if affinities is None:
        affinities = range(len(scores))
    return [dict(code=f"{target}_{i}", target=target, score=score, logKa=float(logka))
            for i, (score, logka) in enumerate(zip(scores, affinities))]


@unittest.skipIf(np is None, "NumPy and SciPy required")
class AffinityStatsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "empirical_scoring"))
        try:
            import affinity_stats
            cls.stats = affinity_stats
            from vina_competition import parse
            cls.parse_competition = staticmethod(parse)
            import vina_screen_reporting
            cls.screen = vina_screen_reporting
            from casf_features import stratify
            cls.stratify = staticmethod(stratify)
        finally:
            sys.path.pop(0)

    def test_torsion_reporting_changes_between_ligand_order_only(self):
        scores = {'active':-6.,'other':-7.}
        divisors = {'active':1.,'other':2.}
        pair = self.screen.contrast(scores,divisors,{'active','missing'})
        self.assertEqual([arm['roc_auc'] for arm in pair],[0.,1.])
        self.assertIsNone(self.screen.contrast(scores,divisors,{'missing'}))
        self.assertEqual(self.screen.aggregate([pair,pair])['roc_auc']['ci95'],[1.,1.])
        for bad in (0.,float('inf'),float('nan')):
            with self.assertRaises(ValueError):
                self.screen.contrast(scores,dict(divisors,other=bad),{'active'})

    def test_competition_reconstructs_score_only_and_checks_each_channel(self):
        text = ('-1.174878 -0.8811585 1 2 2 0.5 0.2937195\n'
                'inter -1.174878 -1.174878 0 0 0 0 2\n'
                'intra 0.840245 0.840245 0 0 1 0 0\nrotors 0\n')
        parsed = self.parse_competition(text,-1.174878)
        self.assertEqual(parsed['terms']['intra']['raw']['repulsion'],1)
        for old,new in [('rotors 0','rotors 1'),('0 0 1','0 0 2'),('0 0 0 0 2','0 0 0 0 3'),
                        ('-0.8811585','nan'),('0.2937195','0.3'),('intra','inter')]:
            with self.assertRaises(ValueError):
                self.parse_competition(text.replace(old,new),-1.174878)

    def test_feature_strata_preserve_exposure_misses_and_pairing(self):
        rows = group(1,[-1,-2,None])+group(2,[-3,-4,-5])
        flags = {r['code']:{'receptor':'[]' if r['target']==1 else '[MetalAtom]'}
                 for r in rows if r['score'] is not None}
        series = dict(vina=rows,g1=rows)
        report = self.stratify(series,flags,{'strict':{r['code'] for r in rows}},draws=16)
        self.assertEqual(report['strict']['vina']['coverage']['missing'],1)
        self.assertEqual(report['scored_flagged']['delta']['matched'],3)
        self.assertEqual(report['scored_unflagged']['delta']['matched'],2)
        self.assertIsNone(report['strict']['g1']['global']['rmse']['value'])
        with self.assertRaises(ValueError):
            self.stratify(series,{}, {},draws=16)
        with self.assertRaises(ValueError):
            self.stratify(dict(vina=rows,g1=rows[::-1]),flags,{},draws=16)

    def test_dimensionless_keys_do_not_become_pK(self):
        result = self.summarize(group(1, [-1,-2,-3]), energy=False, draws=16)
        self.assertAlmostEqual(result['global']['pearson']['value'],1)
        self.assertIsNone(result['global']['rmse']['value'])
        self.assertEqual(result['global']['mae']['reason'],'not an energy score')
        self.assertNotIn('rmse',result['bootstrap']['intervals'])

    def test_paired_bootstrap_matches_by_target_and_code(self):
        left = group(1, [1, 2, None]) + group(2, [1, 2, 3])
        right = group(1, [-1, -2, 9]) + group(2, [-1, -2, None])
        result = self.stats.paired_pearson(left, right[::-1], draws=100)
        self.assertEqual(result['matched'], 4)
        self.assertAlmostEqual(result['delta']['value'], 2)
        self.assertAlmostEqual(result['interval']['low'], 2)
        self.assertEqual(result['interval']['valid_draws'], 100)
        same = self.stats.paired_pearson(left, left, draws=100)
        self.assertEqual(same['interval']['high'], 0)
        for patch in ({'target': 2}, {'code':'other'}, {'logKa': 42}):
            with self.assertRaises(ValueError):
                self.stats.paired_pearson(left, [right[0] | patch, *right[1:]], draws=100)

    def summarize(self, rows, **kwargs):
        result = self.stats.summarize(rows, **kwargs)
        json.dumps(result, allow_nan=False)
        return result

    def test_raw_errors_and_descriptive_residuals(self):
        scale = 0.00198720425864083 * 298.15 * math.log(10)
        rows = group(1, [-scale, -2 * scale, -3 * scale], [1, 2, 5])
        result = self.summarize(rows, draws=10)
        self.assertAlmostEqual(result["rt_ln10_kcal_mol"], scale)
        metrics = result["global"]
        # Raw errors are 0, 0, -2. The fitted line has residuals 1/3, -2/3, 1/3.
        expected = {"bias": -2 / 3, "mae": 2 / 3, "rmse": math.sqrt(4 / 3),
                    "ols_residual_sd_n_minus_1": math.sqrt(1 / 3),
                    "ols_residual_sd_n_minus_2": math.sqrt(2 / 3),
                    "pearson": math.sqrt(12 / 13), "spearman": 1, "kendall_tau_b": 1}
        for key, value in expected.items():
            self.assertAlmostEqual(metrics[key]["value"], value, msg=key)
        self.assertIsNone(result["bootstrap"]["intervals"]["rmse"]["low"])

    def test_complete_targets_and_missing_denominator(self):
        rows = (group(1, [0, -1, -2, -3, -4]) + group(2, [0, 1, 2, 3, 4])
                + group(3, [0, None, -2, -3, -4]) + group(4, [1, 2]))
        result = self.summarize(rows, draws=50)
        self.assertEqual(result["coverage"], dict(total=17, scored=16, missing=1,
                                                  targets=4, complete_five=2,
                                                  missing_codes=["3_1"]))
        means = result["target_means"]
        for key in ("spearman", "kendall_tau_b"):
            self.assertAlmostEqual(means[key]["value"], 0)
            self.assertEqual(means[key]["defined_targets"], 2)
        for key in ("top_strong_strict", "top_weak_strict"):
            self.assertEqual(means[key]["value"], 0.5)
        self.assertTrue(result["per_target"][2]["reason"])
        self.assertTrue(result["per_target"][3]["reason"])

    def test_prediction_and_reference_ties(self):
        rows = (group(1, [0, 0, -1, -2, -2])
                + group(2, [0, -1, -2, -3, -4], [0, 1, 2, 4, 4])
                + group(3, [1] * 5))
        result = self.summarize(rows, draws=50)
        first, second, third = result["per_target"]
        self.assertAlmostEqual(first["kendall_tau_b"]["value"], math.sqrt(8 / 10))
        for label in ("strong", "weak"):
            self.assertEqual(first[f"top_{label}_strict"]["value"], 0)
            self.assertEqual(first[f"top_{label}_inclusive"]["value"], 1)
        self.assertIsNone(second["top_strong_strict"]["value"])
        self.assertTrue(second["top_strong_strict"]["reason"])
        self.assertEqual(second["top_weak_strict"]["value"], 1)
        self.assertIsNone(third["spearman"]["value"])
        self.assertEqual(result["target_means"]["top_strong_strict"]["defined_targets"], 2)
        self.assertEqual(result["target_means"]["top_weak_strict"]["defined_targets"], 3)

    def test_degenerate_samples(self):
        missing = self.summarize(group(1, [None] * 5), draws=10)
        for metric in missing["global"].values():
            self.assertIsNone(metric["value"])
            self.assertTrue(metric["reason"])
        constant = self.summarize(group(1, [-1, -2], [3, 3]), draws=10)["global"]
        self.assertIsNone(constant["pearson"]["value"])
        self.assertEqual(constant["ols_residual_sd_n_minus_1"]["value"], 0)
        self.assertIsNone(constant["ols_residual_sd_n_minus_2"]["value"])
        single = self.summarize(group(1, [-1]), draws=10)["global"]
        self.assertIsNone(single["spearman"]["value"])
        self.assertGreater(single["rmse"]["value"], 0)

    def test_cluster_bootstrap_against_scalar_reference(self):
        groups = [group(1, [-1, -3, -2]), group(2, [-5, None]), group(3, [None])]
        rows = sum(groups, [])
        result = self.summarize(rows, draws=200, seed=11)
        self.assertEqual(result, self.summarize(rows[::-1], draws=200, seed=11))
        intervals = result["bootstrap"]["intervals"]
        reference = {"pearson": [], "rmse": []}
        for indices in np.random.default_rng(11).integers(3, size=(200, 3)):
            sample = [r for i in indices for r in groups[i] if r["score"] is not None]
            if not sample:
                continue
            x = [-r["score"] for r in sample]
            y = [r["logKa"] for r in sample]
            if len(set(x)) > 1 and len(set(y)) > 1:
                reference["pearson"].append(scipy.stats.pearsonr(x, y)[0])
            errors = [a / self.stats.RT_LN10 - b for a, b in zip(x, y)]
            reference["rmse"].append(math.sqrt(sum(e * e for e in errors) / len(errors)))
        for key, values in reference.items():
            interval = intervals[key]
            self.assertEqual(interval["valid_draws"], len(values))
            np.testing.assert_allclose([interval["low"], interval["high"]],
                                       np.percentile(values, [2.5, 97.5]))

    def test_invalid_inputs(self):
        row = group(1, [-1])[0]
        invalid = [[], None, [None], [row, dict(row, code=row["code"].upper())],
                   [{k: v for k, v in row.items() if k != "score"}]]
        for key, bad in (("target", [True, 1.0, "1"]), ("code", ["", " A", None]),
                         ("logKa", [None, math.nan, math.inf, False]),
                         ("score", ["-1", -math.inf, math.nan, True])):
            invalid.extend([dict(row, **{key: value})] for value in bad)
        for rows in invalid:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.summarize(rows)
        for options in (dict(draws=0), dict(draws=True), dict(seed=-1), dict(seed=1.5)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.summarize([row], **options)


if __name__ == "__main__":
    unittest.main()
