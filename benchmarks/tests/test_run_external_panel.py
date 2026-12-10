"""Unit tests for panel_v2 preparation and run_external_panel comparator harness."""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


PREPARE_V2 = load_module("panel_v2_prepare_panel_v2", BENCH_DIR / "panel_v2" / "prepare_panel_v2.py")
EXT_PANEL = load_module("run_external_panel_mod", BENCH_DIR / "run_external_panel.py")


class PanelV2Tests(unittest.TestCase):
    def test_parses_121_frozen_panel_v2_specs(self) -> None:
        summary_md = BENCH_DIR / "results" / "search_policy_rebh_2026-12-07" / "panel_v2_manifest_summary.md"
        specs = PREPARE_V2.parse_summary_specs(summary_md)
        self.assertEqual(len(specs), 121)
        dev = sum(1 for s in specs if s["split"] == "dev")
        held = sum(1 for s in specs if s["split"] == "held_out")
        self.assertEqual((dev, held), (82, 39))
        origins = {}
        for s in specs:
            k = f"{s['origin']}/{s['split']}"
            origins[k] = origins.get(k, 0) + 1
        self.assertEqual(
            origins,
            {
                "panel_v1/dev": 24,
                "panel_v1/held_out": 11,
                "panel_v1_quota/dev": 26,
                "panel_v1_quota/held_out": 14,
                "panel_v2_expansion/dev": 32,
                "panel_v2_expansion/held_out": 14,
            },
        )


class ExternalPanelHarnessTests(unittest.TestCase):
    def test_search_timing_reads_ferrumdock_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            self.assertIsNone(EXT_PANEL.read_search_seconds(manifest))
            for contents, expected in (
                ('{"timing_ms": {"search_ms": 1250.5, "search": 9}}', 1.2505),
                ('{"timing_ms": {"search_ms": 0}}', 0.0),
                ('{"timing_ms": {"search": 1250}}', None),
                ('{"timing_ms": {"search_ms": true}}', None),
                ('{"timing_ms": {"search_ms": "1250"}}', None),
                ('{"timing_ms": {"search_ms": -1}}', None),
                ('{"timing_ms": {"search_ms": 1e999}}', None),
                ('{"timing_ms": null}', None),
                ('[]', None),
                ('{', None),
            ):
                with self.subTest(contents=contents):
                    manifest.write_text(contents, encoding="utf-8")
                    self.assertEqual(EXT_PANEL.read_search_seconds(manifest), expected)

    def test_build_commands_for_all_arms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = {
                "receptor": root / "receptor.pdbqt",
                "ligand": root / "ligand.pdbqt",
                "receptor_manifest": root / "receptor.fdmol",
                "ligand_manifest": root / "ligand.fdmol",
                "box": root / "box.json",
            }
            box = {"center": [1.0, 2.0, 3.0], "size": [20.0, 20.0, 20.0]}
            bins = {
                "ferrumdock": "/bin/fd",
                "unidock": "/bin/unidock",
                "vina_python": "/bin/py",
                "gnina": "/bin/gnina",
            }

            argv_auto, pose_auto = EXT_PANEL.build_command("fd_cuda_rmc_auto", bins, paths, box, root / "a", 42)
            self.assertIn("--resident-mc", argv_auto)
            self.assertNotIn("--exhaustiveness", argv_auto)
            self.assertEqual(pose_auto.name, "poses.pdbqt")

            argv_high, _ = EXT_PANEL.build_command("fd_cuda_rmc_high", bins, paths, box, root / "h", 42)
            self.assertIn("128", argv_high)
            self.assertIn("30", argv_high)

            argv_ud, pose_ud = EXT_PANEL.build_command("unidock_gpu_balance", bins, paths, box, root / "ud", 42)
            self.assertTrue((root / "ud").is_dir())
            self.assertIn("--gpu_batch", argv_ud)
            self.assertIn("balance", argv_ud)
            self.assertEqual(pose_ud, root / "ud" / "ligand_out.pdbqt")

            argv_vina, pose_vina = EXT_PANEL.build_command("vina_cpu_exh8", bins, paths, box, root / "v", 42)
            self.assertEqual(argv_vina[:3], ["/bin/py", "-I", "-c"])
            self.assertEqual(pose_vina.name, "poses.pdbqt")

            argv_gnina, pose_gnina = EXT_PANEL.build_command("gnina_cnnoff", bins, paths, box, root / "g", 42)
            self.assertIn("--cnn_scoring", argv_gnina)
            self.assertIn("none", argv_gnina)
            self.assertEqual(pose_gnina.name, "poses.pdbqt")

    def test_symmetry_rmsd_improves_or_equals_direct_and_handles_renumbered_serials(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "pose.pdbqt"
            # Two atoms swapped relative to crystal (serials renumbered 10, 20)
            p.write_text(
                "MODEL        1\n"
                "REMARK VINA RESULT:     -5.100      0.000      0.000\n"
                "ATOM     10  C1  LIG A   1       1.000   0.000   0.000  1.00  0.00     0.000 C \n"
                "ATOM     20  C2  LIG A   1       0.000   0.000   0.000  1.00  0.00     0.000 C \n"
                "ENDMDL\n",
                encoding="ascii",
            )
            template = {
                1: (("C1", "C"), (0.0, 0.0, 0.0)),
                2: (("C2", "C"), (1.0, 0.0, 0.0)),
            }
            heavy = [1, 2]
            reference = {1: (0.0, 0.0, 0.0), 2: (1.0, 0.0, 0.0)}
            # Direct identity maps 1->0, 2->1 -> distance 1.0 A; symmetric flip maps 1->1, 2->0 -> 0.0 A
            res = EXT_PANEL.evaluate_pdbqt_poses(p, template, heavy, reference, [(0, 1), (1, 0)])
            self.assertAlmostEqual(res["top1_direct_rmsd"], 1.0, places=4)
            self.assertAlmostEqual(res["top1_sym_rmsd"], 0.0, places=4)

    def test_summary_keeps_failures_in_denominators_and_deterministic_ci(self) -> None:
        rows = [
            {
                "arm": "fd_cuda_rmc_high", "target_id": "3ptb", "seed": 42, "split": "dev", "origin": "panel_v1",
                "torsion_stratum": "0-2", "active_torsions": 1, "pocket_type": "buried", "metal_adjacent": True,
                "formal_charge": 0, "success": True, "failure_reason": None, "wall_seconds": 0.5,
                "search_seconds": 0.2, "top1_direct_rmsd": 0.9, "top9_direct_rmsd": 0.8,
                "top1_sym_rmsd": 0.9, "top9_sym_rmsd": 0.8,
            },
            {
                "arm": "fd_cuda_rmc_high", "target_id": "3ptb", "seed": 43, "split": "dev", "origin": "panel_v1",
                "torsion_stratum": "0-2", "active_torsions": 1, "pocket_type": "buried", "metal_adjacent": True,
                "formal_charge": 0, "success": False, "failure_reason": "timeout_150s", "wall_seconds": 150.0,
                "search_seconds": None, "top1_direct_rmsd": None, "top9_direct_rmsd": None,
                "top1_sym_rmsd": None, "top9_sym_rmsd": None,
            },
        ]
        s1 = EXT_PANEL.summarize_subset(rows)
        s2 = EXT_PANEL.summarize_subset(rows)
        self.assertEqual(s1["n_planned"], 2)
        self.assertEqual(s1["n_completed"], 1)
        self.assertEqual(s1["n_failed"], 1)
        self.assertEqual(s1["throughput_completed_per_hour"], round(3600 / 150.5, 1))
        self.assertEqual(s1["top1_direct"]["hits"], 1)
        self.assertEqual(s1["top1_direct"]["planned"], 2)
        self.assertAlmostEqual(s1["top1_direct"]["pct"], 50.0)
        self.assertEqual(s1["top1_direct"]["ci95_pct"], s2["top1_direct"]["ci95_pct"])

    def test_aggregate_only_cli_reads_jsonl_with_seeds_all(self) -> None:
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"targets": {"3ptb": {"split": "dev"}}}), encoding="utf-8")
            jsonl = root / "runs.jsonl"
            jsonl.write_text(
                json.dumps({
                    "arm": "fd_cuda_rmc_high", "target_id": "3ptb", "seed": 42, "split": "dev", "origin": "panel_v1",
                    "torsion_stratum": "0-2", "active_torsions": 1, "pocket_type": "buried", "metal_adjacent": True,
                    "formal_charge": 0, "success": True, "failure_reason": None, "wall_seconds": 0.4,
                    "search_seconds": 0.1, "top1_direct_rmsd": 1.1, "top9_direct_rmsd": 1.0,
                    "top1_sym_rmsd": 0.9, "top9_sym_rmsd": 0.9,
                }) + "\n",
                encoding="utf-8",
            )
            out_json = root / "sum.json"
            out_md = root / "sum.md"
            argv = [
                sys.executable, str(BENCH_DIR / "run_external_panel.py"),
                "--manifest", str(manifest), "--targets-dir", str(root),
                "--arms", "fd_cuda_rmc_high,vina_cpu_exh8", "--seeds", "all", "--aggregate-only",
                "--out-jsonl", str(jsonl), "--summary-json", str(out_json), "--summary-md", str(out_md),
                "--cpu-workers", "2", "--timeout", "33",
            ]
            subprocess.run(argv, check=True)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["metadata"]["total_records"], 1)
            self.assertEqual(data["metadata"]["seeds"], [42])
            self.assertNotIn("cpu_workers", data["metadata"])
            self.assertNotIn("timeout_s", data["metadata"])
            self.assertIn("CPU attempts can overlap", out_md.read_text(encoding="utf-8"))
            self.assertEqual(data["summary"]["overall"]["fd_cuda_rmc_high"]["top1_sym"]["hits"], 1)

            gpu_row = json.loads(jsonl.read_text(encoding="utf-8"))
            gpu_row["protocol"] = {"timeout_s": 150, "gpu_lock_enabled": False}
            cpu_row = {
                **gpu_row,
                "arm": "vina_cpu_exh8",
                "protocol": {"timeout_s": 150, "cpu_workers": 8},
            }
            for cpu_protocol, expected in (
                (cpu_row["protocol"], {"timeout_s": 150, "cpu_workers": 8}),
                ({"timeout_s": 200, "cpu_workers": 8}, {"cpu_workers": 8}),
                ({"timeout_s": 150, "cpu_workers": []}, {"timeout_s": 150}),
                (None, {}),
            ):
                with self.subTest(cpu_protocol=cpu_protocol):
                    cpu_row["protocol"] = cpu_protocol
                    jsonl.write_text(
                        "\n".join(json.dumps(row) for row in (gpu_row, cpu_row)) + "\n",
                        encoding="utf-8",
                    )
                    subprocess.run(argv, check=True)
                    metadata = json.loads(out_json.read_text(encoding="utf-8"))["metadata"]
                    protocol_keys = ("timeout_s", "cpu_workers", "gpu_lock_enabled")
                    self.assertEqual(
                        {key: metadata[key] for key in protocol_keys if key in metadata},
                        {**expected, "gpu_lock_enabled": False},
                    )



if __name__ == "__main__":
    unittest.main()
