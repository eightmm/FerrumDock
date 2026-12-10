"""Unit tests for benchmarks/results/t03_t04_t11_policy_2026-12-10/run_policy_sweep.py."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

BENCH_DIR = Path(__file__).resolve().parents[1]
SWEEP_PATH = BENCH_DIR / "results" / "t03_t04_t11_policy_2026-12-10" / "run_policy_sweep.py"

PANEL_V2_SUMMARY = BENCH_DIR / "results" / "search_policy_rebh_2026-12-07" / "panel_v2_manifest_summary.md"

spec = importlib.util.spec_from_file_location("policy_sweep_mod", SWEEP_PATH)
assert spec is not None and spec.loader is not None
SWEEP = importlib.util.module_from_spec(spec)
sys.modules["policy_sweep_mod"] = SWEEP
spec.loader.exec_module(SWEEP)


class PolicySweepTests(unittest.TestCase):
    def test_parses_24_high_torsion_targets_from_panel_v2_summary(self) -> None:
        targets = SWEEP.parse_panel_v2_targets(PANEL_V2_SUMMARY)
        self.assertEqual(len(targets), 121)
        high_tors = Counter(
            m["split"] for m in targets.values() if m["ligand"]["torsion_stratum"] == "13+"
        )
        self.assertEqual(high_tors, {"dev": 16, "held_out": 8})

    def sweep_args(self, directory: Path) -> list[str]:
        return [
            str(SWEEP_PATH), "--panel-v2-summary", str(PANEL_V2_SUMMARY),
            "--targets-dir", str(directory), "--arms", "rmc_c128_s30_opt00",
            "--seeds", "42", "--ferrumdock", "/bin/fd", "--no-gpu-lock",
            "--out-jsonl", str(directory / "results.jsonl"),
            "--summary-json", str(directory / "summary.json"),
            "--summary-md", str(directory / "summary.md"),
        ]

    def test_invalid_cohorts_fail_before_loading_cases(self) -> None:
        targets = SWEEP.parse_panel_v2_targets(PANEL_V2_SUMMARY)
        held_out = next(tid for tid, meta in targets.items() if meta["split"] == "held_out")
        dev_high = next(
            tid for tid, meta in targets.items()
            if meta["split"] == "dev" and meta["ligand"]["torsion_stratum"] == "13+"
        )
        for flags, message in [
            (["--split", "held_out"], "requires --confirm-held-out"),
            (["--split", "all"], "requires --confirm-held-out"),
            (["--targets", held_out, "--confirm-held-out"], "outside the requested split"),
            (["--targets", dev_high, "--stratum", "0-2"], "outside the requested split"),
            (["--targets", "unknown"], "unknown target IDs"),
            (["--targets", ","], "requires at least one target ID"),
            (["--stratum", "unavailable"], "no targets match"),
        ]:
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as tmp:
                stderr = io.StringIO()
                with mock.patch.object(sys, "argv", self.sweep_args(Path(tmp)) + flags), \
                     mock.patch.object(SWEEP.ce, "load_case") as load_case, \
                     mock.patch.object(SWEEP, "run_one") as run_one, \
                     contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
                    SWEEP.main()
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(message, stderr.getvalue())
                load_case.assert_not_called()
                run_one.assert_not_called()
                self.assertFalse((Path(tmp) / "results.jsonl").exists())

    def test_acknowledged_split_can_select_an_explicit_held_out_target(self) -> None:
        targets = SWEEP.parse_panel_v2_targets(PANEL_V2_SUMMARY)
        held_out = next(tid for tid, meta in targets.items() if meta["split"] == "held_out")
        for split in ("held_out", "all"):
            with self.subTest(split=split), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                args = self.sweep_args(directory) + [
                    "--split", split, "--confirm-held-out", "--targets", held_out,
                ]
                with mock.patch.object(sys, "argv", args), \
                     mock.patch.object(SWEEP.ce, "load_case", return_value=(None,) * 5), \
                     mock.patch.object(SWEEP, "rdkit_symmetry_permutations", return_value=([], "mock")), \
                     mock.patch.object(SWEEP, "run_one", return_value={
                         "arm": "rmc_c128_s30_opt00", "target_id": held_out, "seed": 42,
                         "split": "held_out", "torsion_stratum": targets[held_out]["ligand"]["torsion_stratum"],
                         "success": False, "wall_seconds": 1.0,
                     }) as run_one, contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(SWEEP.main(), 0)
                run_one.assert_called_once()
                self.assertEqual(run_one.call_args.args[1:3], (held_out, targets[held_out]))

    def test_resume_uses_frozen_split_and_preserves_selected_rows(self) -> None:
        targets = SWEEP.parse_panel_v2_targets(PANEL_V2_SUMMARY)
        high = {
            split: sorted(
                tid for tid, meta in targets.items()
                if meta["split"] == split and meta["ligand"]["torsion_stratum"] == "13+"
            )
            for split in ("dev", "held_out")
        }
        dev, held_out = high["dev"][0], high["held_out"][0]
        arm = "rmc_c128_s30_opt00"

        def failed_row(target_id: str, split: str) -> dict:
            return {
                "arm": arm, "target_id": target_id, "seed": 42, "split": split,
                "torsion_stratum": "13+", "success": False, "wall_seconds": 1.0,
                "failure_reason": "timeout",
            }

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            log = directory / "results.jsonl"
            historical_rows = "".join(
                json.dumps(row) + "\n"
                for row in (failed_row(dev, "dev"), failed_row(dev, "dev"), failed_row(held_out, "dev"))
            )
            log.write_text(historical_rows, encoding="utf-8")
            args = self.sweep_args(directory) + ["--stratum", "13+", "--resume"]
            with mock.patch.object(sys, "argv", args), \
                 mock.patch.object(SWEEP.ce, "load_case", return_value=(None,) * 5) as load_case, \
                 mock.patch.object(SWEEP, "rdkit_symmetry_permutations", return_value=([], "mock")), \
                 mock.patch.object(SWEEP, "run_one", side_effect=lambda _, tid, *args: failed_row(tid, "dev")) as run_one, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(SWEEP.main(), 0)

            self.assertEqual([call.args[0].name for call in load_case.call_args_list], high["dev"])
            self.assertEqual([call.args[1] for call in run_one.call_args_list], high["dev"][1:])
            self.assertTrue(log.read_text(encoding="utf-8").startswith(historical_rows))
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["metadata"]["split"], "dev")
            self.assertEqual(summary["metadata"]["n_targets"], 16)
            self.assertEqual(summary["metadata"]["total_records"], 16)
            self.assertEqual(set(summary["summary"]["by_split"][arm]), {"dev"})
            self.assertEqual(summary["summary"]["by_split"][arm]["dev"]["n_planned"], 16)

    def test_resume_rejects_conflicting_selected_receipts_before_loading_cases(self) -> None:
        targets = SWEEP.parse_panel_v2_targets(PANEL_V2_SUMMARY)
        dev = next(tid for tid, meta in targets.items() if meta["split"] == "dev")
        row = {
            "arm": "rmc_c128_s30_opt00", "target_id": dev, "seed": 42, "split": "dev",
            "torsion_stratum": targets[dev]["ligand"]["torsion_stratum"], "success": True,
        }
        for rows, message in [
            ([{**row, "split": "held_out"}], "has split='held_out', expected 'dev'"),
            ([{**row, "torsion_stratum": "unknown"}], "has torsion_stratum='unknown'"),
            ([row, {**row, "success": False}], "conflicting resumed rows"),
        ]:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                log = directory / "results.jsonl"
                historical_rows = "".join(json.dumps(receipt) + "\n" for receipt in rows)
                log.write_text(historical_rows, encoding="utf-8")
                args = self.sweep_args(directory) + ["--targets", dev, "--resume"]
                stderr = io.StringIO()
                with mock.patch.object(sys, "argv", args), \
                     mock.patch.object(SWEEP.ce, "load_case") as load_case, \
                     mock.patch.object(SWEEP, "run_one") as run_one, \
                     contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
                    SWEEP.main()
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(message, stderr.getvalue())
                load_case.assert_not_called()
                run_one.assert_not_called()
                self.assertEqual(log.read_text(encoding="utf-8"), historical_rows)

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
