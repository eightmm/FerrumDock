"""Check exact MC configuration changes, device timing receipts, and partial-chain accounting."""

import json
import subprocess
import sys
import unittest
from types import SimpleNamespace

import sweep_worker as worker


class Sensor:
    def __init__(self):
        self.counter = 0

    def used(self):
        self.counter += 1
        return self.counter * 1024


class SweepTests(unittest.TestCase):
    def test_budget_changes_only_two_command_values(self):
        case = worker.full.cmp.load_case(worker.prior.BENCH.parent / "fixtures/pdb_complexes/3ptb")
        scratch = worker.HERE
        original, original_pose = worker.prior.run_stage1.command("fd-cuda", "fd", case[0], case[1], scratch, 42, "high")
        for chains, steps in ((32, 15), (64, 15), (128, 15), (16, 30)):
            with self.subTest(chains=chains, steps=steps):
                args = SimpleNamespace(ferrumdock="fd", chains=chains, steps=steps)
                argv, pose = worker.command(args, case, scratch, 42)
                expected = original.copy()
                expected[expected.index("--exhaustiveness")+1] = str(chains)
                expected[expected.index("--mc-steps")+1] = str(steps)
                self.assertEqual((argv, pose), (expected, original_pose))

    def test_validated_requested_budget_preserves_partial_chain_completion(self):
        archived = worker.full.archive_rows("3ptb", "fd-cuda")[42]
        config = archived["configuration"].copy()
        effort = archived["effort"].copy()
        manifest = dict(configuration=config, effort=effort, cuda_execution=archived["cuda_execution"],
                        timing_ms=archived["stages"], status="completed", exit_code=0,
                        objective={"scoring_profile":"vina"}, code_build={"evaluation_mode":"grid"})
        config["exhaustiveness"] = 32
        effort.update(chains_requested=32, mc_proposals_requested=480, chains_completed=30, mc_proposals_completed=450)
        receipt = worker.execution(manifest, 32, 15, 42)
        self.assertEqual(receipt["effort"]["chains_completed"], 30)
        config["exhaustiveness"] = 16
        with self.assertRaisesRegex(ValueError, "configuration_mismatch"):
            worker.execution(manifest, 32, 15, 42)
        config["exhaustiveness"] = 32
        effort["mc_proposals_requested"] = 240
        with self.assertRaisesRegex(ValueError, "requested_effort_mismatch"):
            worker.execution(manifest, 32, 15, 42)

    def test_wait4_and_sampled_memory_record_success_and_timeout(self):
        row = {}
        worker.timed_command([sys.executable, "-c", "import time; time.sleep(.13)"], row, Sensor(), 5.)
        self.assertGreater(row["max_rss_kib"], 0)
        self.assertGreaterEqual(row["wall_seconds"], .13)
        self.assertGreaterEqual(row["gpu_memory"]["samples"], 2)
        self.assertEqual(row["gpu_memory"]["peak_minus_baseline_bytes"],
                         row["gpu_memory"]["peak_used_bytes"] - 1024)
        with self.assertRaises(subprocess.TimeoutExpired):
            worker.timed_command([sys.executable, "-c", "import time; time.sleep(10)"], row, Sensor(), .1)
        self.assertLess(row["exit_code"], 0)
        self.assertGreater(row["max_rss_kib"], 0)


if __name__ == "__main__":
    unittest.main()
