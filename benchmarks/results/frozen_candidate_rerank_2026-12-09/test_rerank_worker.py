"""Verify frozen-rank provenance and the within-attempt single-build energy policy."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import rerank_worker as worker


def entry(i, energy):
    score = {"intermolecular": energy}
    return dict(rank=i, direct_rmsd=float(i), minimized_direct_rmsd=float(i), initial_score=score,
                final_score=score, feasible=True, termination="maximum-evaluations", local_joint_evaluations=128)


class RankReuseTests(unittest.TestCase):
    def setUp(self):
        self.first = entry(1, -2.8)
        self.second = entry(2, -3.5)
        self.row = dict(ranks=[], reused_ranks=[], remeasured_ranks=[], overlap_abs_delta_kcal_mol=[])

    def obtain(self, previous):
        worker.obtain_ranks(SimpleNamespace(ferrumdock="unused"), None, [({},None)]*2,
                            [1.,2.], previous, self.row, "source-build", "fresh-build")

    def test_complete_same_attempt_uses_all_source_ranks(self):
        with patch.object(worker.prior, "measure", side_effect=AssertionError("unexpected fresh minimization")):
            self.obtain([self.first,self.second])
        self.assertEqual(self.row["ranks"], [self.first,self.second])
        self.assertEqual(self.row["reused_ranks"], [1,2])
        self.assertEqual(self.row["scoring_binary_sha256"], "source-build")

    def test_partial_attempt_remeasures_all_ranks_and_checks_overlap(self):
        with patch.object(worker.prior, "measure", side_effect=[self.first,self.second]) as fresh:
            self.obtain([self.first])
        self.assertEqual(fresh.call_count, 2)
        self.assertEqual(self.row["reused_ranks"], [])
        self.assertEqual(self.row["remeasured_ranks"], [1,2])
        self.assertEqual(self.row["scoring_binary_sha256"], "fresh-build")
        self.assertEqual(self.row["overlap_abs_delta_kcal_mol"], [0.])

    def test_wrong_rank_or_disagreeing_overlap_rejected(self):
        with self.assertRaisesRegex(ValueError, "frozen_rank_mismatch"):
            self.obtain([self.second,self.first])
        with patch.object(worker.prior, "measure", return_value=entry(1, -2.7)):
            with self.assertRaisesRegex(ValueError, "overlap_intermolecular_energy_mismatch"):
                self.obtain([self.first])

    def test_recovery_uses_successful_supplemental_retry_only_for_1hpx_44(self):
        args = SimpleNamespace(source="recovery", arm="vina-e8", target="1hpx", source_root=worker.HERE)
        self.assertEqual(worker.evidence_directory(args, "high", 44).name, "raw-vina-retry")
        self.assertEqual(worker.evidence_directory(args, "high", 43).name, "raw-vina-recovery")


if __name__ == "__main__":
    unittest.main()
