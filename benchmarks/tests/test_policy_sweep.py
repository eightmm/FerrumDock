"""Unit tests for benchmarks/results/t03_t04_t11_policy_2026-12-10/run_policy_sweep.py."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parents[1]
SWEEP_PATH = BENCH_DIR / "results" / "t03_t04_t11_policy_2026-12-10" / "run_policy_sweep.py"

spec = importlib.util.spec_from_file_location("policy_sweep_mod", SWEEP_PATH)
assert spec is not None and spec.loader is not None
SWEEP = importlib.util.module_from_spec(spec)
sys.modules["policy_sweep_mod"] = SWEEP
spec.loader.exec_module(SWEEP)


class PolicySweepTests(unittest.TestCase):
    def test_parses_24_high_torsion_targets_from_panel_v2_summary(self) -> None:
        summary_md = BENCH_DIR / "results" / "search_policy_rebh_2026-12-07" / "panel_v2_manifest_summary.md"
        targets = SWEEP.parse_panel_v2_targets(summary_md)
        self.assertEqual(len(targets), 121)
        high_tors = [tid for tid, m in targets.items() if m["ligand"]["torsion_stratum"] == "13+"]
        self.assertEqual(len(high_tors), 24)

    def test_command_builders_and_denominator_accounting(self) -> None:
        paths = {
            "receptor_manifest": Path("/tmp/rec.fdmol"),
            "ligand_manifest": Path("/tmp/lig.fdmol"),
            "box": Path("/tmp/box.json"),
        }
        argv_csa, _ = SWEEP.build_ferrumdock_cmd("/bin/fd", "rcsa_halton_opt00", paths, Path("/tmp/out"), 42)
        self.assertIn("--resident-csa", argv_csa)
        self.assertIn("halton", argv_csa)

        argv_opt01, _ = SWEEP.build_ferrumdock_cmd("/bin/fd", "rmc_c128_s30_opt01", paths, Path("/tmp/out"), 42)
        self.assertIn("opt01", argv_opt01)

        s = SWEEP.summarize_slice([
            {"target_id": "10gs", "success": True, "wall_seconds": 1.0, "search_seconds": 0.4, "kernel_seconds": 0.3,
             "top1_direct_rmsd": 1.5, "top9_direct_rmsd": 1.2, "top1_sym_rmsd": 1.4, "top9_sym_rmsd": 1.2},
            {"target_id": "10gs", "success": False, "failure_reason": "timeout_150s", "wall_seconds": 150.0,
             "search_seconds": None, "kernel_seconds": None, "top1_direct_rmsd": None, "top9_direct_rmsd": None,
             "top1_sym_rmsd": None, "top9_sym_rmsd": None},
        ])
        self.assertEqual(s["n_planned"], 2)
        self.assertEqual(s["n_completed"], 1)
        self.assertAlmostEqual(s["top1_sym"]["pct"], 50.0)


if __name__ == "__main__":
    unittest.main()
