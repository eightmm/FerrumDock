import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
from scale_effort import decompose_effort


class ScaleEffortTests(unittest.TestCase):
    def setUp(self):
        # Three initialized chains, one failed after four attempts. One
        # successful chain retried once; two proposals failed locally.
        self.effort = dict(chains_requested=4, chains_completed=3,
                           mc_proposals_requested=6 * 4, mc_proposals_completed=18,
                           energy_only_evaluations=0, total_evaluations=2345,
                           total_local_solves=26, failed_local_solves=7,
                           truncated_local_solves=18, converged_local_solves=1)

    def test_shortfall_is_counted_not_rejected(self):
        self.assertEqual(decompose_effort(self.effort, 6), dict(
            missing_chains=1, missing_proposals=6, init_attempts=8,
            init_failures=5, proposal_failures=2))

    def test_steps_require_positive_integer_even_when_counters_match(self):
        for steps in (True, 0, 1.0):
            e = dict(self.effort, mc_proposals_requested=int(steps)*4, mc_proposals_completed=int(steps)*3,
                     total_local_solves=8+int(steps)*3, failed_local_solves=5,
                     truncated_local_solves=2+int(steps)*3, total_evaluations=80)
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                decompose_effort(e, steps)

    def test_rejects_inconsistent_counters(self):
        for patch in (dict(chains_completed=5), dict(chains_completed=True),
                      dict(mc_proposals_completed=17), dict(mc_proposals_requested=25),
                      dict(energy_only_evaluations=1), dict(total_evaluations=26 * 128 + 1),
                      dict(truncated_local_solves=17), dict(converged_local_solves=1.0),
                      dict(total_local_solves=24, truncated_local_solves=16),
                      dict(total_local_solves=35, truncated_local_solves=27),
                      dict(failed_local_solves=4, truncated_local_solves=21),
                      dict(failed_local_solves=24, truncated_local_solves=1)):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                decompose_effort(self.effort | patch, 6)

    def test_nonnegative_counters_required_even_if_partition_balances(self):
        with self.assertRaises(ValueError):
            decompose_effort(self.effort | dict(converged_local_solves=-1, truncated_local_solves=20), 6)
