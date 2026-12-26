"""Focused unit tests for benchmarks/screen_batch_compare.py."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

BENCH_DIR = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


SBC = _load("screen_batch_compare_mod", BENCH_DIR / "screen_batch_compare.py")

SAMPLE_PDBQT = """MODEL        1
REMARK VINA RESULT:      -7.5      0.000      0.000
ATOM      1  C   LIG A   1       1.000   2.000   3.000  1.00  0.00     0.000 C
ENDMDL
"""


def _write_case_files(root: Path, n_ligands: int = 2) -> Path:
    rec_pdbqt = root / "receptor.pdbqt"
    rec_fdmol = root / "receptor.fdmol"
    box_json = root / "box.json"
    rec_pdbqt.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00     0.000 C\n", encoding="utf-8")
    rec_fdmol.write_text('{"schema_version":"fdmol-v1","kind":"receptor"}\n', encoding="utf-8")
    box_json.write_text('{"center":[0.0,0.0,0.0],"size":[20.0,20.0,20.0]}\n', encoding="utf-8")
    ligands = []
    for i in range(n_ligands):
        lp = root / f"lig_{i}.pdbqt"
        lf = root / f"lig_{i}.fdmol"
        lp.write_text(
            f"ATOM      1  C   LIG A   1       {i}.000   0.000   0.000  1.00  0.00     0.000 C\n",
            encoding="utf-8",
        )
        lf.write_text(json.dumps({"schema_version": "fdmol-v1", "id": f"lig_{i}"}), encoding="utf-8")
        ligands.append({
            "task_id": f"lig_{i}",
            "ligand_pdbqt": lp.name,
            "ligand_fdmol": lf.name,
        })
    manifest = root / "screen_manifest.json"
    manifest.write_text(json.dumps({
        "receptor_pdbqt": rec_pdbqt.name,
        "receptor_fdmol": rec_fdmol.name,
        "box_json": box_json.name,
        "ligands": ligands,
    }), encoding="utf-8")
    return manifest


class ScreenBatchCompareTests(unittest.TestCase):
    def test_build_ferrumdock_screen_commands(self) -> None:
        m = Path("/tmp/m.json")
        out = Path("/tmp/out")
        cmd_wide = SBC.build_ferrumdock_screen_command("fd_screen_resident_wide", "/bin/fd", m, out, 7, device_ordinal=1)
        self.assertEqual(cmd_wide[:2], ["/bin/fd", "screen"])
        self.assertIn("--policy-preset", cmd_wide)
        self.assertIn("resident-wide@1", cmd_wide)
        self.assertIn("--backend", cmd_wide)
        self.assertIn("cuda", cmd_wide)
        self.assertIn("--device-ordinal", cmd_wide)
        self.assertIn("1", cmd_wide)

        cmd_sched = SBC.build_ferrumdock_screen_command("fd_screen_rmc_wide", "/bin/fd", m, out, 7)
        self.assertIn("--resident-mc", cmd_sched)
        self.assertIn("--exhaustiveness", cmd_sched)
        self.assertIn("128", cmd_sched)
        self.assertIn("--mc-steps", cmd_sched)
        self.assertIn("15", cmd_sched)

    def test_ragged16_preserves_window_and_scientific_flags(self) -> None:
        def command(arm):
            return SBC.build_ferrumdock_screen_command(arm, 'fd', Path('m'), Path('out'), 43)
        for arm, flag in [(SBC.RAGGED_ARM, '--ragged-mc'), (SBC.ORDERED_ARM, '--ordered-pair-gradients')]:
            actual = command(arm)
            actual.remove(flag)
            self.assertEqual(actual, command('fd_screen_rmc_1024x15_stream16'))

    def test_dynamic_slot_arms_keep_the_same_search(self) -> None:
        def command(arm):
            return SBC.build_ferrumdock_screen_command(arm, 'fd', Path('m'), Path('out'), 42)
        for arm, (width, dynamic) in SBC.SLOT_ARMS.items():
            actual = command(arm)
            if dynamic:
                actual.remove('--dynamic-slots')
            baseline = command('fd_screen_rmc_1024x15_stream16')
            baseline[baseline.index('--max-inflight') + 1] = str(width)
            self.assertEqual(actual, baseline)

    def test_no_mixed_warp_policy_aggregation(self) -> None:
        rows = [dict(task_id=str(i), arm='fd_screen_rmc_1024x15', seed=42,
                     mc_warps_override=value) for i, value in enumerate(('auto', '4'))]
        with self.assertRaisesRegex(ValueError, 'warp overrides'):
            SBC.summarize_arm(rows)

    def test_stream16_only_changes_operational_flags(self) -> None:
        for fast, base in SBC.STREAM_ARMS.items():
            def command(arm):
                return SBC.build_ferrumdock_screen_command(arm, 'fd', Path('m'), Path('out'), 42)
            actual = command(fast)
            pos = actual.index('--max-inflight')
            self.assertEqual(actual[pos:pos+3], ['--max-inflight', '16', '--output-worker'])
            self.assertEqual(actual[:pos] + actual[pos+3:], command(base))

    def test_duplicate_and_receptor_box_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _write_case_files(root, n_ligands=2)
            tids, cases = SBC.load_screen_cases(manifest)
            self.assertEqual(tids, ["lig_0", "lig_1"])
            self.assertEqual(SBC.plan_screen_batches(tids, cases, max_batch=64), [["lig_0", "lig_1"]])

            # Duplicate ligand.fdmol even when ligand.pdbqt differs
            (root / "lig_1.fdmol").write_text((root / "lig_0.fdmol").read_text(encoding="utf-8"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "identical ligand.fdmol"):
                SBC.load_screen_cases(manifest)

            # Case-insensitive task_id collision
            (root / "lig_1.fdmol").write_text('{"id":"lig_1"}', encoding="utf-8")
            data = json.loads(manifest.read_text(encoding="utf-8"))
            data["ligands"][1]["task_id"] = "LIG_0"
            manifest.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "collide case-insensitively"):
                SBC.load_screen_cases(manifest)

            # Mismatched box across targets
            t_manifest = root / "targets_manifest.json"
            (root / "box2.json").write_text('{"center":[1.0,0.0,0.0],"size":[20.0,20.0,20.0]}', encoding="utf-8")
            t_manifest.write_text(json.dumps({
                "targets": {
                    "lig_0": {
                        "receptor_pdbqt": "receptor.pdbqt", "receptor_fdmol": "receptor.fdmol",
                        "ligand_pdbqt": "lig_0.pdbqt", "ligand_fdmol": "lig_0.fdmol", "box_json": "box.json",
                    },
                    "lig_1": {
                        "receptor_pdbqt": "receptor.pdbqt", "receptor_fdmol": "receptor.fdmol",
                        "ligand_pdbqt": "lig_1.pdbqt", "ligand_fdmol": "lig_1.fdmol", "box_json": "box2.json",
                    },
                }
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "share one receptor and box"):
                SBC.load_screen_cases(t_manifest)

    def test_unidock_timing_batch_partial_and_timeout_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _write_case_files(root, n_ligands=2)
            tids, cases = SBC.load_screen_cases(manifest)
            bins = {"unidock": "unidock", "ferrumdock": "ferrumdock"}

            def fake_partial(argv, capture_output, text, timeout, check):
                out_dir = Path(argv[argv.index("--dir") + 1])
                (out_dir / "lig_0_out.pdbqt").write_text(SAMPLE_PDBQT, encoding="utf-8")
                return subprocess.CompletedProcess(argv, 0, "", "")

            with patch("subprocess.run", side_effect=fake_partial):
                rows, _ = SBC.run_unidock_timing_batch("unidock_gpu_balance_batch", tids, cases, 0, bins, 10, 0)
            by_id = {r["task_id"]: r for r in rows}
            self.assertTrue(by_id["lig_0"]["success"])
            self.assertEqual(by_id["lig_0"]["modes_written"], 1)
            self.assertEqual(by_id["lig_0"]["best_affinity_kcal"], -7.5)
            self.assertFalse(by_id["lig_1"]["success"])
            self.assertIn("missing_pose_output", by_id["lig_1"]["failure_reason"])
            for r in rows:
                self.assertTrue(r["timing_only"])
                self.assertNotIn("rmsd_angstrom", r)
                self.assertNotIn("symmetry_rmsd_angstrom", r)

            with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("unidock", 20)):
                rows_to, _ = SBC.run_unidock_timing_batch("unidock_gpu_balance_batch", tids, cases, 0, bins, 10, 0)
            self.assertTrue(all(not r["success"] and "timeout_20s_batch" in r["failure_reason"] for r in rows_to))

    def test_ferrumdock_screen_partial_failure_and_mode_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _write_case_files(root, n_ligands=2)
            tids, cases = SBC.load_screen_cases(manifest)
            bins = {"ferrumdock": "ferrumdock", "unidock": "unidock"}

            def fake_fd_partial(argv, capture_output, text, timeout, check):
                out_dir = Path(argv[argv.index("--out-dir") + 1])
                (out_dir / "tasks" / "lig_0").mkdir(parents=True)
                (out_dir / "tasks" / "lig_0" / "poses.pdbqt").write_text(SAMPLE_PDBQT, encoding="utf-8")
                (out_dir / "tasks" / "lig_0" / "manifest.json").write_text(
                    json.dumps({"timing_ms": {"search_ms": 42.5}, "effort": {"total_evaluations": 100}}),
                    encoding="utf-8",
                )
                (out_dir / "batch_manifest.json").write_text(
                    json.dumps({"configuration": {"backend": "cuda", "resident_mc": True}, "total_ms": 120.0}),
                    encoding="utf-8",
                )
                (out_dir / "batch_summary.tsv").write_text(
                    "task_id\tstatus\tfailure_kind\tbest_reported_score\tmodes_written\ttotal_evaluations\tgrid_cache\ttotal_ms\tout_dir\tmessage\n"
                    "lig_0\tcompleted\tnone\t-7.500000\t1\t100\tmiss\t50.000\ttasks/lig_0\tok\n"
                    "lig_1\tfailed\texecution\tNA\t0\t0\thit\t10.000\t\tcuda kernel error\n",
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(argv, 1, "", "")

            with patch("subprocess.run", side_effect=fake_fd_partial):
                rows, meta = SBC.run_ferrumdock_screen_batch("fd_screen_resident_wide", tids, cases, 0, bins, 10, 0)
            by_id = {r["task_id"]: r for r in rows}
            self.assertTrue(by_id["lig_0"]["success"])
            self.assertEqual(by_id["lig_0"]["search_seconds"], 0.0425)
            self.assertEqual(by_id["lig_0"]["total_evaluations"], 100)
            self.assertFalse(by_id["lig_1"]["success"])
            self.assertIn("execution: cuda kernel error", by_id["lig_1"]["failure_reason"])
            self.assertEqual(meta["batch_manifest"]["total_ms"], 120.0)

            # Reject CPU / non-resident fallback in batch_manifest.json
            def fake_fd_non_resident(argv, capture_output, text, timeout, check):
                out_dir = Path(argv[argv.index("--out-dir") + 1])
                out_dir.mkdir(parents=True)
                (out_dir / "batch_manifest.json").write_text(
                    json.dumps({"configuration": {"backend": "cuda", "resident_mc": False}}),
                    encoding="utf-8",
                )
                (out_dir / "batch_summary.tsv").write_text("task_id\tstatus\n", encoding="utf-8")
                return subprocess.CompletedProcess(argv, 0, "", "")

            with patch("subprocess.run", side_effect=fake_fd_non_resident):
                rows_bad, _ = SBC.run_ferrumdock_screen_batch("fd_screen_resident_wide", tids, cases, 0, bins, 10, 0)
            self.assertTrue(all(not r["success"] and r["failure_reason"] == "unexpected_execution_mode_in_batch_manifest" for r in rows_bad))

    def test_duplicate_record_rejection_and_aggregate_only_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _write_case_files(root, n_ligands=2)
            jsonl = root / "records.jsonl"
            summary = root / "summary.json"
            md = root / "report.md"
            records = [
                {"arm": "fd_screen_resident_wide", "seed": 0, "task_id": "lig_0", "success": True, "wall_seconds": 0.5, "batch_id": "b0", "batch_wall_seconds": 1.0, "search_seconds": 0.3},
                {"arm": "fd_screen_resident_wide", "seed": 0, "task_id": "lig_1", "success": False, "failure_reason": "execution: fail", "wall_seconds": 0.5, "batch_id": "b0", "batch_wall_seconds": 1.0},
                {"arm": "unidock_gpu_balance_batch", "seed": 0, "task_id": "lig_0", "success": True, "wall_seconds": 1.0, "batch_id": "u0", "batch_wall_seconds": 2.0},
                {"arm": "unidock_gpu_balance_batch", "seed": 0, "task_id": "lig_1", "success": True, "wall_seconds": 1.0, "batch_id": "u0", "batch_wall_seconds": 2.0},
            ]
            for row in records:
                row['batch_targets'] = ['lig_0', 'lig_1']
            jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, 'different screening plan'):
                SBC.main(['--manifest', str(manifest), '--out-jsonl', str(jsonl), '--batch-max', '1', '--aggregate-only'])
            rc = SBC.main([
                "--manifest", str(manifest),
                "--out-jsonl", str(jsonl),
                "--out-summary", str(summary),
                "--out-md", str(md),
                "--no-gpu-lock",
                "--aggregate-only",
            ])
            self.assertEqual(rc, 0)
            sum_data = json.loads(summary.read_text(encoding="utf-8"))
            self.assertTrue(sum_data["metadata"]["timing_only"])
            self.assertEqual(sum_data["arms"]["fd_screen_resident_wide"]["completion_rate_pct"], 50.0)
            self.assertEqual(sum_data["arms"]["unidock_gpu_balance_batch"]["n_completed"], 2)
            self.assertIn("no RMSD claimed", md.read_text(encoding="utf-8"))

            # Duplicate record rejected
            jsonl.write_text(jsonl.read_text(encoding="utf-8") + json.dumps(records[0]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate benchmark record"):
                SBC.main(["--manifest", str(manifest), "--out-jsonl", str(jsonl), "--no-gpu-lock", "--aggregate-only"])


if __name__ == "__main__":
    unittest.main()
