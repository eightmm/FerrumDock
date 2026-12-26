import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
    import scipy.spatial
except ImportError:
    np = None


@unittest.skipIf(np is None, "optional NumPy/SciPy benchmark")
class Diversity31Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = str(Path(__file__).resolve().parents[1] / "empirical_scoring")
        sys.path.insert(0, path)
        try:
            import diversity31
            cls.d = diversity31
        finally:
            sys.path.remove(path)

    def test_thresholds_lock_prefix_and_compare_every_retained_pose(self):
        fps = [{0, 1, 2, 3}] * 3 + [{0, 1, 2}, {0, 1}, {0, 1}]
        fps.extend({i} for i in range(6, 20))
        self.assertEqual(self.d.select(fps, 0.50), ([0, 1, 2, 4, 6, 7, 8, 9, 10], 0))
        self.assertEqual(self.d.select(fps, 0.75), ([0, 1, 2, 3, 4, 6, 7, 8, 9], 0))

    def test_empty_and_duplicate_contacts_backfill_in_g1_order(self):
        for fp in (set(), {"same"}):
            self.assertEqual(self.d.select([fp] * 20, 0.50), (list(range(9)), 6))
        fps = [set()] * 20
        fps[18] = {"new"}
        self.assertEqual(self.d.select(fps, 0.50), ([0, 1, 2, 18, 3, 4, 5, 6, 7], 5))

    def test_contacts_follow_serials_not_dictionary_order(self):
        carbon = ("A1", "C", False, False, 0, True, (0., 0., 0.))
        oxygen = ("L1", "OA", False, True, 0, False, (0., 0., 0.))
        ligand = {12: oxygen, 7: carbon}
        xyz = np.array([[[4., 0., 0.], [10., 0., 0.]], [[10., 0., 0.], [4., 0., 0.]]])
        tree = self.d.cKDTree([carbon[-1]])
        fps = self.d.fingerprints(xyz, [7, 12], ligand, [carbon], tree)
        self.assertEqual(fps, [{("hydrophobic", "A1", "C")}, set()])
        with self.assertRaisesRegex(ValueError, "serial"):
            self.d.fingerprints(xyz, [7, 13], ligand, [carbon], tree)

    def test_sealed_pool_checks_ids_ties_and_manifest_order(self):
        d = self.d
        with tempfile.TemporaryDirectory() as tmp:
            pool = Path(tmp)
            root = pool / "0/tasks/T"
            root.mkdir(parents=True)
            ids = np.arange(100, 120)
            cs = [dict(candidate_id=int(cid), pool_index=i, feasible=True, polished=False,
                       raw_terms=dict.fromkeys(d.TERMS, 0.), core_v1_score=0.,
                       heavy_coords=[[i, 0, 0]]) for i, cid in enumerate(ids)]
            dump = dict(pose_ranking="empirical-core-v1", pre_rmsd_cutoff=2,
                        pb_clash_polish=False, heavy_serials=[7], candidates=cs)
            manifest = dict(status="completed", configuration={"seed": 42}, inputs={},
                            poses=[dict(candidate_id=int(cid)) for cid in ids[:9]])
            p, m = root / "empirical_pool.json", root / "manifest.json"
            p.write_text(json.dumps(dump))
            m.write_text(json.dumps(manifest))
            row = dict(task="T", part=0, seed=42, effort_mismatch=[], prior_sdf_equal=True,
                       pool_sha=d.sha(p), manifest_sha=d.sha(m))
            x = np.zeros((20, len(d.TERMS)))
            _, _, _, order = d.poses(pool, row, x, ids)
            self.assertEqual(order.tolist(), list(range(20)))
            with self.assertRaisesRegex(ValueError, "frozen pool drift"):
                d.poses(pool, row, x, ids[::-1])
            manifest["poses"].reverse()
            m.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "seal drift"):
                d.poses(pool, row, x, ids)
            row["manifest_sha"] = d.sha(m)
            with self.assertRaisesRegex(ValueError, "G1 ID order"):
                d.poses(pool, row, x, ids)

    def test_paired_gains_losses_and_uncovered_limits(self):
        d = self.d
        rows = [dict(target=t, seed=s) for t in ("A", "B") for s in range(42, 47)]
        names = [row["target"] for row in rows]
        orders = np.tile(np.arange(19, -1, -1), (10, 1))
        rmsd = np.full((10, 20), 4.)
        rmsd[5:] = np.inf
        rmsd[0, 19] = rmsd[1, 17] = rmsd[2, 11] = rmsd[3, 10] = 2.
        picks = np.tile(np.arange(9), (10, 3, 1))
        picks[:, 1, 8] = 9
        with patch.object(d, "EXCLUDED", {"B"}), patch.object(d, "BASELINE", (1, 2, 3, 4)):
            labels = d.evaluate(names, rmsd, orders, picks)
            with self.assertRaisesRegex(ValueError, "baseline"):
                d.evaluate(names, rmsd + 0.01, orders, picks)
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                summary = d.report(out, rows, orders, orders, picks, np.zeros((10, 3)),
                                   np.zeros(10), *labels)
                with (out / "targets.csv").open() as stream:
                    targets = list(csv.DictReader(stream))
        self.assertEqual(summary["max_possible_gains"], 1)
        self.assertEqual(summary["max_possible_losses"], 1)
        self.assertEqual(summary["uncovered_labeled_slots"], 1)
        self.assertEqual(summary["excluded_slots"], 5)
        self.assertEqual(len(targets), 6)
        result = summary["policies"]["jaccard_0.50"]
        self.assertEqual((result["gains"], result["losses"], result["delta"]), (1, 1, 0))
        self.assertEqual((targets[2]["gains"], targets[2]["losses"]), ("1", "1"))
        self.assertEqual(targets[3]["excluded"], "1")


if __name__ == "__main__":
    unittest.main()
