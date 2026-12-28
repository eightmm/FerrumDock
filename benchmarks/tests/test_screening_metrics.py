import itertools
import json
import math
import random
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

try:
    from rdkit.ML.Scoring import Scoring as rdkit_scoring
except ImportError:
    rdkit_scoring = None


class ScreeningMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "empirical_scoring"))
        try:
            import screening_metrics

            cls.sm = screening_metrics
        finally:
            sys.path.pop(0)

    def test_perfect_and_worst_rankings(self):
        # 200 compounds, 4 actives; lower score is better (docking energy convention).
        scores = [-10.0 - i * 0.1 for i in range(4)] + [-5.0 + i * 0.01 for i in range(196)]
        actives = [1] * 4 + [0] * 196

        perfect = self.sm.summarize(scores, actives)
        json.dumps(perfect, allow_nan=False)
        self.assertEqual(perfect["n_total"], 200)
        self.assertEqual(perfect["n_actives"], 4)
        self.assertEqual(perfect["n_decoys"], 196)
        self.assertAlmostEqual(perfect["active_fraction"], 0.02)
        self.assertFalse(perfect["higher_is_better"])
        self.assertEqual(perfect["tie_policy"], "expected")
        self.assertEqual(
            perfect["ties"],
            {"has_ties": False, "tied_groups": 0, "tied_items": 0, "max_tie_group": 1},
        )
        self.assertAlmostEqual(perfect["roc_auc"], 1.0)
        self.assertAlmostEqual(perfect["average_precision"], 1.0)
        self.assertAlmostEqual(perfect["bedroc"], 1.0)
        self.assertEqual(perfect["ef_cutoffs"], {"0.5%": 1, "1%": 2, "5%": 10})
        # Top 1 (0.5%): 1/1 active -> EF = (1/1)/(4/200) = 50
        # Top 2 (1%):   2/2 active -> EF = (2/2)/(4/200) = 50
        # Top 10 (5%):  4/10 active -> EF = (4/10)/(4/200) = 20
        self.assertAlmostEqual(perfect["ef"]["0.5%"], 50.0)
        self.assertAlmostEqual(perfect["ef"]["1%"], 50.0)
        self.assertAlmostEqual(perfect["ef"]["5%"], 20.0)

        # Flipping direction makes the exact same scores worst-case.
        worst = self.sm.summarize(scores, actives, higher_is_better=True)
        self.assertAlmostEqual(worst["roc_auc"], 0.0)
        self.assertAlmostEqual(worst["bedroc"], 0.0)
        self.assertAlmostEqual(worst["ef"]["0.5%"], 0.0)
        self.assertAlmostEqual(worst["ef"]["1%"], 0.0)
        self.assertAlmostEqual(worst["ef"]["5%"], 0.0)
        expected_worst_ap = sum(j / (196 + j) for j in range(1, 5)) / 4.0
        self.assertAlmostEqual(worst["average_precision"], expected_worst_ap)

        # Negating scores with higher_is_better=True recovers the exact perfect metrics.
        negated = self.sm.summarize([-s for s in scores], actives, higher_is_better=True)
        self.assertAlmostEqual(negated["roc_auc"], perfect["roc_auc"])
        self.assertAlmostEqual(negated["average_precision"], perfect["average_precision"])
        self.assertAlmostEqual(negated["bedroc"], perfect["bedroc"])
        self.assertEqual(negated["ef"], perfect["ef"])

    def test_hand_calculated_mixed_ranking(self):
        # 5 compounds, ranks 1..5 have labels [1, 0, 1, 0, 0]
        scores = [-9.0, -8.0, -7.0, -6.0, -5.0]
        actives = [True, False, True, False, False]
        # ROC AUC: active@1 beats 3 decoys, active@3 beats 2 decoys -> 5 / (2*3) = 5/6
        self.assertAlmostEqual(self.sm.roc_auc(scores, actives), 5.0 / 6.0)
        # AP: (1/1 + 2/3) / 2 = 5/6
        self.assertAlmostEqual(self.sm.average_precision(scores, actives), 5.0 / 6.0)
        # EF at 20% (k=1): (1/1)/(2/5) = 2.5; at 60% (k=3): (2/3)/(2/5) = 5/3; at 100% (k=5): 1.0
        self.assertAlmostEqual(self.sm.enrichment_factor(scores, actives, 0.2), 2.5)
        self.assertAlmostEqual(self.sm.enrichment_factor(scores, actives, 0.6), 5.0 / 3.0)
        self.assertAlmostEqual(self.sm.enrichment_factor(scores, actives, 1.0), 1.0)
        # Untied: all three tie policies agree identically.
        for fn in (self.sm.roc_auc, self.sm.average_precision, self.sm.bedroc20):
            vals = [fn(scores, actives, tie_policy=p) for p in self.sm.TIE_POLICIES]
            self.assertAlmostEqual(vals[0], vals[1], places=15)
            self.assertAlmostEqual(vals[1], vals[2], places=15)

    def test_tie_policies_match_exact_permutation_enumeration(self):
        # Three tie blocks of sizes 3, 2, 3 -> 3! * 2! * 3! = 72 within-block permutations.
        # Cutoff at fraction=0.25 -> k=2 (straddles first tie block of size 3).
        # Cutoff at fraction=0.50 -> k=4 (straddles second tie block of size 2).
        blocks = [
            (-9.0, [1, 0, 1]),
            (-7.0, [1, 0]),
            (-5.0, [0, 1, 0]),
        ]
        scores = [score for score, labels in blocks for _ in labels]
        actives = [label for _, labels in blocks for label in labels]

        # Enumerate all 72 concrete within-block orderings using strictly spaced synthetic scores.
        n = len(scores)
        synthetic_scores = [float(i) for i in range(n)]
        permuted_orders = [
            list(itertools.chain.from_iterable(parts))
            for parts in itertools.product(*(itertools.permutations(labels) for _, labels in blocks))
        ]
        self.assertEqual(len(permuted_orders), 72)

        metric_specs = [
            ("roc_auc", lambda s, y, p: self.sm.roc_auc(s, y, tie_policy=p)),
            ("ap", lambda s, y, p: self.sm.average_precision(s, y, tie_policy=p)),
            ("ef_25", lambda s, y, p: self.sm.enrichment_factor(s, y, 0.25, tie_policy=p)),
            ("ef_50", lambda s, y, p: self.sm.enrichment_factor(s, y, 0.50, tie_policy=p)),
            ("bedroc20", lambda s, y, p: self.sm.bedroc20(s, y, tie_policy=p)),
        ]

        for name, fn in metric_specs:
            perm_vals = [fn(synthetic_scores, order, "expected") for order in permuted_orders]
            with self.subTest(metric=name):
                got_exp = fn(scores, actives, "expected")
                got_pess = fn(scores, actives, "pessimistic")
                got_opt = fn(scores, actives, "optimistic")
                self.assertAlmostEqual(got_exp, math.fsum(perm_vals) / len(perm_vals), places=14)
                self.assertAlmostEqual(got_pess, min(perm_vals), places=14)
                self.assertAlmostEqual(got_opt, max(perm_vals), places=14)
                self.assertLessEqual(got_pess, got_exp)
                self.assertLessEqual(got_exp, got_opt)

        summary = self.sm.summarize(scores, actives)
        self.assertEqual(
            summary["ties"],
            {"has_ties": True, "tied_groups": 3, "tied_items": 8, "max_tie_group": 3},
        )

    def test_all_tied_scores_and_signed_zero(self):
        # Mix +0.0 and -0.0; both must belong to the same single tie block.
        scores = [0.0, -0.0, 0.0, -0.0, 0.0, -0.0]
        actives = [1, 0, 1, 0, 0, 0]

        exp = self.sm.summarize(scores, actives, tie_policy="expected")
        self.assertEqual(exp["ties"], {"has_ties": True, "tied_groups": 1, "tied_items": 6, "max_tie_group": 6})
        self.assertAlmostEqual(exp["roc_auc"], 0.5)
        for ef_val in exp["ef"].values():
            self.assertAlmostEqual(ef_val, 1.0)

        pess = self.sm.summarize(scores, actives, tie_policy="pessimistic")
        opt = self.sm.summarize(scores, actives, tie_policy="optimistic")
        self.assertAlmostEqual(pess["roc_auc"], 0.0)
        self.assertAlmostEqual(opt["roc_auc"], 1.0)
        self.assertAlmostEqual(pess["bedroc"], 0.0)
        self.assertAlmostEqual(opt["bedroc"], 1.0)
        self.assertLess(pess["bedroc"], exp["bedroc"])
        self.assertLess(exp["bedroc"], opt["bedroc"])

    def test_order_invariance_across_random_shuffles(self):
        rng = random.Random(20261228)
        scores = [-9.5, -9.5, -8.2, -8.2, -8.2, -7.0, -6.1, -6.1, -5.0, -4.0] * 3
        actives = [1, 0, 1, 0, 1, 0, 1, 0, 0, 0] * 3

        for policy in self.sm.TIE_POLICIES:
            baseline = self.sm.summarize(scores, actives, tie_policy=policy)
            for _ in range(15):
                idx = list(range(len(scores)))
                rng.shuffle(idx)
                shuffled_scores = [scores[i] for i in idx]
                shuffled_actives = [actives[i] for i in idx]
                got = self.sm.summarize(shuffled_scores, shuffled_actives, tie_policy=policy)
                self.assertEqual(got["ties"], baseline["ties"])
                self.assertAlmostEqual(got["roc_auc"], baseline["roc_auc"], places=14)
                self.assertAlmostEqual(got["average_precision"], baseline["average_precision"], places=14)
                self.assertAlmostEqual(got["bedroc"], baseline["bedroc"], places=14)
                for key in baseline["ef"]:
                    self.assertAlmostEqual(got["ef"][key], baseline["ef"][key], places=14)

    def test_bedroc_limits_and_stability(self):
        scores = [-10.0, -9.0, -8.0, -7.0, -6.0, -5.0, -4.0, -3.0]
        actives = [1, 0, 1, 0, 0, 1, 0, 0]
        # As alpha -> 0+, BEDROC converges to ROC AUC (Truchon & Bayly 2007).
        auc = self.sm.roc_auc(scores, actives)
        small_alpha = self.sm.bedroc(scores, actives, alpha=1e-5)
        self.assertAlmostEqual(small_alpha, auc, places=5)
        # Very large alpha must remain finite and within [0, 1] without exp overflow.
        large_alpha = self.sm.bedroc(scores, actives, alpha=1000.0)
        self.assertTrue(0.0 <= large_alpha <= 1.0)
        self.assertAlmostEqual(large_alpha, 1.0, places=12)

    def test_summarize_rows_validation(self):
        rows = [
            {"id": "lig_a", "score": -9.2, "active": 1},
            {"id": "lig_b", "score": -8.1, "active": 0},
            {"id": "lig_c", "score": -7.5, "active": 1},
            {"id": "lig_d", "score": -6.0, "active": 0},
        ]
        by_rows = self.sm.summarize_rows(rows)
        by_seqs = self.sm.summarize(
            [r["score"] for r in rows],
            [r["active"] for r in rows],
        )
        self.assertEqual(by_rows, by_seqs)

        bad_rows_cases = [
            [],
            None,
            ["not_a_dict"],
            [{"id": "a", "score": -1.0}],  # missing active
            [{"id": "", "score": -1.0, "active": 1}, {"id": "b", "score": -2.0, "active": 0}],
            [{"id": " a", "score": -1.0, "active": 1}, {"id": "b", "score": -2.0, "active": 0}],
            [{"id": "a", "score": -1.0, "active": 1}, {"id": "a", "score": -2.0, "active": 0}],
            [{"id": "a", "score": None, "active": 1}, {"id": "b", "score": -2.0, "active": 0}],
        ]
        for bad in bad_rows_cases:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.sm.summarize_rows(bad)

    def test_fail_closed_invalid_inputs(self):
        valid_scores = [-9.0, -8.0, -7.0]
        valid_actives = [1, 0, 0]

        invalid_pairs = [
            ([], []),
            (None, valid_actives),
            (valid_scores, None),
            ("abc", [1, 0, 0]),
            (b"abc", [1, 0, 0]),
            ({"a": -1.0, "b": -2.0}, [1, 0]),
            ({-1.0, -2.0}, [1, 0]),
            (valid_scores, [1, 0]),  # length mismatch
            ([-9.0], [1]),  # single class
            ([-9.0, -8.0], [1, 1]),  # no decoys
            ([-9.0, -8.0], [0, 0]),  # no actives
            ([math.nan, -8.0], [1, 0]),
            ([math.inf, -8.0], [1, 0]),
            ([-math.inf, -8.0], [1, 0]),
            ([10**400, -8.0], [1, 0]),  # int overflowing float
            ([None, -8.0], [1, 0]),
            ([True, -8.0], [1, 0]),
            (["-9.0", -8.0], [1, 0]),
            ([-9.0, -8.0], [1.0, 0.0]),  # float labels rejected
            ([-9.0, -8.0], [2, 0]),
            ([-9.0, -8.0], [-1, 0]),
            ([-9.0, -8.0], ["1", "0"]),
            ([-9.0, -8.0], [None, 0]),
        ]
        for scores, actives in invalid_pairs:
            with self.subTest(scores=scores, actives=actives):
                with self.assertRaises(ValueError):
                    self.sm.summarize(scores, actives)

        for bad_hib in (1, 0, "false", None):
            with self.assertRaises(ValueError):
                self.sm.roc_auc(valid_scores, valid_actives, higher_is_better=bad_hib)

        for bad_policy in ("random", "average", "", None, 0):
            with self.assertRaises(ValueError):
                self.sm.roc_auc(valid_scores, valid_actives, tie_policy=bad_policy)

        for bad_frac in (0.0, -0.01, 1.01, math.nan, math.inf, True, "0.01", None):
            with self.assertRaises(ValueError):
                self.sm.enrichment_factor(valid_scores, valid_actives, bad_frac)

        for bad_alpha in (0.0, -20.0, math.nan, math.inf, True, "20", None, 1e-325):
            with self.assertRaises(ValueError):
                self.sm.bedroc(valid_scores, valid_actives, alpha=bad_alpha)

        for bad_fracs in ([], (0.01, 0.01), (0.01, 0.0)):
            with self.assertRaises(ValueError):
                self.sm.summarize(valid_scores, valid_actives, ef_fractions=bad_fracs)

    @unittest.skipIf(np is None, "NumPy required")
    def test_numpy_1d_accepted_and_2d_rejected(self):
        scores = np.array([-9.0, -8.0, -7.0, -6.0], dtype=np.float64)
        actives_bool = np.array([True, False, True, False], dtype=np.bool_)
        actives_int = np.array([1, 0, 1, 0], dtype=np.int64)
        res_bool = self.sm.summarize(scores, actives_bool)
        res_int = self.sm.summarize(scores, actives_int)
        self.assertEqual(res_bool, res_int)
        self.assertAlmostEqual(res_bool["roc_auc"], 0.75)

        with self.assertRaises(ValueError):
            self.sm.summarize(scores.reshape(2, 2), actives_int)
        with self.assertRaises(ValueError):
            self.sm.summarize(scores, actives_int.reshape(2, 2))
        with self.assertRaises(ValueError):
            self.sm.summarize(np.array([True, False], dtype=np.bool_), [1, 0])


@unittest.skipIf(rdkit_scoring is None, "RDKit required")
class RDKitSanityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "empirical_scoring"))
        try:
            import screening_metrics

            cls.sm = screening_metrics
        finally:
            sys.path.pop(0)

    def test_untied_metrics_match_rdkit_scoring(self):
        rng = random.Random(20261228)
        fractions = (0.005, 0.01, 0.05)

        for trial, (n_total, n_actives, higher_is_better) in enumerate(
            [
                (200, 10, False),
                (500, 15, True),
                (1000, 25, False),
                (1500, 50, True),
            ]
        ):
            # Strictly distinct scores so there are no ties.
            raw_scores = [i * 0.013 - 12.0 for i in range(n_total)]
            rng.shuffle(raw_scores)
            actives = [1] * n_actives + [0] * (n_total - n_actives)
            rng.shuffle(actives)

            summary = self.sm.summarize(
                raw_scores,
                actives,
                higher_is_better=higher_is_better,
                ef_fractions=fractions,
                bedroc_alpha=20.0,
            )

            ordered = sorted(
                zip(raw_scores, actives),
                key=lambda item: (-item[0] if higher_is_better else item[0]),
            )
            rdkit_rows = [[score, label] for score, label in ordered]

            ref_auc = rdkit_scoring.CalcAUC(rdkit_rows, 1)
            ref_efs = rdkit_scoring.CalcEnrichment(rdkit_rows, 1, list(fractions))
            ref_bedroc20 = rdkit_scoring.CalcBEDROC(rdkit_rows, 1, 20.0)
            ref_bedroc80 = rdkit_scoring.CalcBEDROC(rdkit_rows, 1, 80.5)

            with self.subTest(trial=trial, n_total=n_total, higher_is_better=higher_is_better):
                self.assertAlmostEqual(summary["roc_auc"], ref_auc, places=12)
                for frac, ref_ef in zip(fractions, ref_efs):
                    label = f"{frac * 100.0:g}%"
                    self.assertAlmostEqual(summary["ef"][label], ref_ef, places=12)
                self.assertAlmostEqual(summary["bedroc"], ref_bedroc20, places=12)
                self.assertAlmostEqual(
                    self.sm.bedroc(raw_scores, actives, alpha=80.5, higher_is_better=higher_is_better),
                    ref_bedroc80,
                    places=12,
                )

    def test_tied_bounds_match_rdkit_extreme_orderings(self):
        # Tied dataset where RDKit depends on within-tie order: pessimistic/optimistic
        # must match RDKit on decoys-first / actives-first tie resolutions, and expected
        # must sit strictly between them.
        scores = [-9.0] * 10 + [-8.0] * 10 + [-7.0] * 80
        actives = [1, 0, 1, 0, 0, 1, 0, 0, 0, 0] + [1, 1, 0, 0, 0, 0, 0, 0, 0, 0] + [0] * 80

        pess = self.sm.summarize(scores, actives, tie_policy="pessimistic")
        exp = self.sm.summarize(scores, actives, tie_policy="expected")
        opt = self.sm.summarize(scores, actives, tie_policy="optimistic")

        pess_rows = [[s, y] for s, y in sorted(zip(scores, actives), key=lambda item: (item[0], item[1]))]
        opt_rows = [[s, y] for s, y in sorted(zip(scores, actives), key=lambda item: (item[0], -item[1]))]

        self.assertAlmostEqual(pess["roc_auc"], rdkit_scoring.CalcAUC(pess_rows, 1), places=12)
        self.assertAlmostEqual(opt["roc_auc"], rdkit_scoring.CalcAUC(opt_rows, 1), places=12)
        self.assertLess(pess["roc_auc"], exp["roc_auc"])
        self.assertLess(exp["roc_auc"], opt["roc_auc"])

        self.assertAlmostEqual(pess["bedroc"], rdkit_scoring.CalcBEDROC(pess_rows, 1, 20.0), places=12)
        self.assertAlmostEqual(opt["bedroc"], rdkit_scoring.CalcBEDROC(opt_rows, 1, 20.0), places=12)
        self.assertLess(pess["bedroc"], exp["bedroc"])
        self.assertLess(exp["bedroc"], opt["bedroc"])

        pess_efs = rdkit_scoring.CalcEnrichment(pess_rows, 1, [0.01, 0.05])
        opt_efs = rdkit_scoring.CalcEnrichment(opt_rows, 1, [0.01, 0.05])
        for label, ref_p, ref_o in zip(("1%", "5%"), pess_efs, opt_efs):
            self.assertAlmostEqual(pess["ef"][label], ref_p, places=12)
            self.assertAlmostEqual(opt["ef"][label], ref_o, places=12)
            self.assertLess(pess["ef"][label], exp["ef"][label])
            self.assertLess(exp["ef"][label], opt["ef"][label])


if __name__ == "__main__":
    unittest.main()
