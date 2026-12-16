"""Frozen ranking tests use manufactured poses in one receptor frame."""
from copy import deepcopy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import steric_colony as colony  # noqa: E402


def bank(*items):
    rows = {
        cid: dict(candidate_id=cid, root_id=root, current_level=0, search_objective=energy,
                  heavy_coords=((x, 0.0, 0.0), (x, 2.0, 0.0)))
        for cid, (root, energy, x) in enumerate(items, 1)
    }
    return colony.selection.Selection((1, 3), rows, tuple(rows), {}, (), "", "", "")


class StericColony(unittest.TestCase):
    def test_receptor_frame_and_energy_formula(self):
        data = bank((1, -3, 0), (2, -2, 4), (3, -1, 6))
        before = deepcopy(data)
        scores = colony.rank(data, 2, tau=2, sigma=2)
        self.assertEqual([cid for cid, _ in scores], [1, 2])
        # Translation by four angstroms must cost exp(-2) even for identical shapes.
        self.assertAlmostEqual(scores[0][1], -2 * math.log((math.exp(1.5) + math.exp(-1)) / 2))
        self.assertEqual(data, before)
        singleton = colony.rank(data, 1)
        self.assertEqual(singleton, ((1, -3.0),))
        for row in data.candidates.values():
            row["rmsd_to_crystal"] = 1 if row["candidate_id"] == 2 else 99
        self.assertEqual(colony.rank(data, 2, tau=2, sigma=2), scores)

    def test_distinct_roots_and_duplicate_snapshots(self):
        # The two equal snapshots are correlated. Distinct independent roots
        # can still contribute separate evidence for the same conformation.
        initial = bank((1, 0, 0), (2, 0, 10))
        self.assertEqual([cid for cid, _ in colony.rank(initial, 9)], [1, 2])
        copy = bank((1, 0, 0), (2, 0, 10), (2, 0, 10))
        independent = bank((1, 0, 0), (2, 0, 10), (3, 0, 10))
        weighted = dict(colony.rank(copy, 9))
        self.assertAlmostEqual(weighted[1], weighted[2])
        self.assertAlmostEqual(weighted[2], dict(colony.rank(initial, 9))[2])
        self.assertEqual(colony.rank(copy, 9, balanced=False), colony.rank(independent, 9))
        self.assertEqual(colony.rank(independent, 9)[0][0], 2)
        mixed = bank((1, 0, 0), (1, 0, 3), (3, 0, 7))
        repeated = bank((1, 0, 0), (1, 0, 3), (3, 0, 7), (1, 0, 3))
        scores = dict(colony.rank(repeated, 9))
        for cid, score in colony.rank(mixed, 9):
            self.assertAlmostEqual(scores[cid], score)

    def test_extreme_shift_and_limits(self):
        close = bank((1, -1e6, 0), (2, 1e6, 1))
        self.assertTrue(all(math.isfinite(v) for _, v in colony.rank(close, 50, tau=0.001)))
        shifted = bank((1, 1e280, 0), (2, 1e280, 10), (3, 1e280, 10))
        self.assertEqual(colony.rank(shifted, 3)[0][0], 2)
        far = bank((1, 1, 0), (2, 1, 1e155))
        self.assertTrue(all(math.isfinite(v) for _, v in colony.rank(far, 2, sigma=1e155)))
        with self.assertRaises(ValueError):
            colony.rank(far, 2)
        for scalar in (0, -1, True, 10**400, math.nan, math.inf):
            with self.assertRaises(ValueError):
                colony.rank(close, 2, sigma=scalar)
            with self.assertRaises(ValueError):
                colony.rank(close, 2, tau=scalar)

    def test_malformed_or_unpromoted_candidates_rejected(self):
        with self.assertRaises(ValueError):
            colony.rank(bank((1, 0, 0)), 20, balanced=1)
        for bad in (dict(current_level=1), dict(current_level=False), dict(root_id=0), dict(root_id=2),
                    dict(candidate_id=2), dict(heavy_coords=[]), dict(search_objective=math.inf),
                    dict(heavy_coords=[(1, 2, 3), (4, 5, math.nan)])):
            data = bank((1, -1, 0))
            data.candidates[1].update(bad)
            with self.assertRaises(ValueError):
                colony.rank(data, 20)
        for depth in (True, 0, 51):
            with self.assertRaises(ValueError):
                colony.rank(bank((1, -1, 0)), depth)
        with self.assertRaises(ValueError):
            colony.rank(bank(), 20)
