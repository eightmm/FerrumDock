#!/usr/bin/env python3
"""Offline unit tests for Panel v2 GPU frozen-pool ablation harness and PB2-308 unseen_169 splits."""
from __future__ import annotations

import hashlib
import json
import math
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "benchmarks/empirical_scoring"))

import eval_pb2_308_gpu as pb2_eval  # noqa: E402
import run_panel_v2_gpu_ablation as p2  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_synthetic_target(
    tdir: Path,
    tid: str,
    *,
    metal: bool = False,
    symmetric_lig: bool = False,
) -> dict[str, dict]:
    tdir.mkdir(parents=True, exist_ok=True)

    rec_lines = [
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00     0.000 C ",
    ]
    if metal:
        rec_lines.append(
            "HETATM    2 ZN    ZN A 201       2.100   0.000   0.000  1.00  0.00     2.000 Zn"
        )
    (tdir / "receptor.pdbqt").write_text("\n".join(rec_lines) + "\n", encoding="utf-8")
    (tdir / "receptor.fdmol").write_text(
        "schema_version fdmol-v1\nrole receptor\npdbqt receptor.pdbqt\n",
        encoding="utf-8",
    )

    # 3-heavy-atom ligand: atom 1 at origin, atoms 2 and 3 at (0, +/-1.5, 0)
    # If symmetric_lig=True, atoms 2 and 3 have identical element/AD type & bond order (2-fold symmetry).
    a2_type = "OA" if symmetric_lig else "OA"
    a3_type = "OA" if symmetric_lig else "NA"
    a3_elem = "O" if symmetric_lig else "N"
    lig_lines = [
        f"ATOM      1  C1  LIG A   1       0.000   0.000   0.000  1.00  0.00     0.000 C ",
        f"ATOM      2  O1  LIG A   1       0.000   1.500   0.000  1.00  0.00     0.000 {a2_type}",
        f"ATOM      3  X2  LIG A   1       0.000  -1.500   0.000  1.00  0.00     0.000 {a3_type}",
    ]
    (tdir / "ligand.pdbqt").write_text("\n".join(lig_lines) + "\n", encoding="utf-8")
    (tdir / "ligand.fdmol").write_text(
        "\n".join(
            [
                "schema_version fdmol-v1",
                f"molecule_id {tid}-lig",
                "role ligand",
                "pdbqt ligand.pdbqt",
                "bond 1 2 single aromatic=false rotatable=false",
                "bond 1 3 single aromatic=false rotatable=false",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (tdir / "box.json").write_text(
        json.dumps({"center": [0.0, 0.0, 0.0], "size": [20.0, 20.0, 20.0]}, indent=2) + "\n",
        encoding="utf-8",
    )
    crystal = [
        {"serial": 1, "atom_name": "C1", "element": "C", "coords": [0.0, 0.0, 0.0]},
        {"serial": 2, "atom_name": "O1", "element": "O", "coords": [0.0, 1.5, 0.0]},
        {"serial": 3, "atom_name": "X2", "element": a3_elem, "coords": [0.0, -1.5, 0.0]},
    ]
    (tdir / "crystal_ligand_heavy.json").write_text(
        json.dumps(crystal, indent=2) + "\n", encoding="utf-8"
    )

    files_meta = {}
    for fname in (*p2.PACK_ALLOWED_FILES, "crystal_ligand_heavy.json"):
        fp = tdir / fname
        files_meta[fname] = {"sha256": _sha256(fp), "bytes": fp.stat().st_size}
    return files_meta


def _shifted_coords(dx: float, dy: float = 0.0, dz: float = 0.0) -> list[list[float]]:
    return [
        [0.0 + dx, 0.0 + dy, 0.0 + dz],
        [0.0 + dx, 1.5 + dy, 0.0 + dz],
        [0.0 + dx, -1.5 + dy, 0.0 + dz],
    ]


def _make_cand(
    pool_index: int,
    *,
    dx: float,
    vina_sum: float,
    core_v1_score: float,
    vinardo_sum: float | None = None,
    pb_wall_76: float = 0.0,
    rho_min: float = 0.95,
    pre_polish_rho_min: float | None = None,
    metal_coord: float = 0.0,
    hbond_geom_resid: float = 0.0,
    torsion_strain_hinge: float = 0.0,
    n_unique_chains: int = 1,
    polished: bool = False,
    polish_rmsd_shift: float = 0.0,
    polish_delta_vina: float = 0.0,
    heavy_coords: list[list[float]] | None = None,
) -> dict:
    return {
        "pool_index": pool_index,
        "vina_inter": vina_sum,
        "vina_intra": 0.0,
        "vinardo_inter": vinardo_sum if vinardo_sum is not None else vina_sum,
        "vinardo_intra": 0.0,
        "vina_sum": vina_sum,
        "vinardo_sum": vinardo_sum if vinardo_sum is not None else vina_sum,
        "core_v1_score": core_v1_score,
        "ionic_attract": 0.0,
        "halo_bond": 0.0,
        "pi_stack": 0.0,
        "metal_coord": metal_coord,
        "hbond_geom_resid": hbond_geom_resid,
        "torsion_strain": 0.0,
        "torsion_strain_hinge": torsion_strain_hinge,
        "pb_wall_76": pb_wall_76,
        "rho_min": rho_min,
        "pre_polish_rho_min": pre_polish_rho_min,
        "polished": polished,
        "polish_rmsd_shift": polish_rmsd_shift,
        "polish_delta_vina": polish_delta_vina,
        "n_unique_chains": n_unique_chains,
        "heavy_coords": heavy_coords if heavy_coords is not None else _shifted_coords(dx),
    }


class TestPanelV2GpuAblation(unittest.TestCase):
    def test_pack_bundle_sealing_smoke_selection_and_hash_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            targets_root = root / "targets"
            specs = [
                ("t01_dev", "dev", False, "3-6", 5),
                ("t02_metal", "dev", True, "3-6", 4),
                ("t03_rot13", "dev", False, "13+", 15),
                ("t04_held", "held_out", False, "7-12", 8),
                ("t05_held2", "held_out", False, "0-2", 1),
            ]
            manifest_targets = {}
            for tid, split, metal, stratum, active_tors in specs:
                files_meta = _write_synthetic_target(targets_root / tid, tid, metal=metal)
                manifest_targets[tid] = {
                    "target_id": tid,
                    "split": split,
                    "ligand": {
                        "torsion_stratum": stratum,
                        "active_torsions": active_tors,
                    },
                    "receptor": {
                        "retained_ions": ["ZN"] if metal else [],
                        "metal_adjacent": metal,
                    },
                    "files": files_meta,
                }
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps({"targets": manifest_targets}, indent=2) + "\n", encoding="utf-8")

            fake_bin = root / "ferrumdock"
            fake_bin.write_bytes(b"#!/bin/sh\necho ok\n")
            fake_bin.chmod(0o755)

            out_dir = root / "packed"
            tarball = out_dir / "bundle.tar.gz"
            receipt = p2.pack_panel_v2_bundle(
                panel_manifest=manifest_path,
                targets_root=targets_root,
                out_dir=out_dir,
                tarball_path=tarball,
                seeds=[42, 43, 44, 45, 46],
                binary_path=fake_bin,
            )

            self.assertEqual(receipt["num_targets"], 5)
            self.assertEqual(receipt["num_screen_tasks"], 25)
            self.assertEqual(receipt["num_smoke_tasks"], 4)
            self.assertTrue(receipt["pre_label_sealed_no_crystal"])
            self.assertEqual(receipt["bundled_binary_sha256"], _sha256(fake_bin))
            r5_cmd = receipt["commands"]["resident_dof_v2_r5"]
            self.assertIn("--policy-preset resident-dof-v2", r5_cmd)
            self.assertNotIn("--mc-steps", r5_cmd)
            self.assertNotIn("--local-evals", r5_cmd)

            smoke_tids = [x["target_id"] for x in receipt["smoke_targets"]]
            self.assertIn("t02_metal", smoke_tids)
            self.assertIn("t03_rot13", smoke_tids)
            self.assertIn("t04_held", smoke_tids)
            self.assertIn("t01_dev", smoke_tids)

            screen_man = json.loads((out_dir / "bundle/screen_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(screen_man["schema_version"], "fd-screen-manifest-v1")
            self.assertEqual(len(screen_man["tasks"]), 25)
            # Tasks are grouped by target for receptor grid reuse
            self.assertEqual(
                [t["task_id"] for t in screen_man["tasks"][:5]],
                [f"t01_dev__s{s}" for s in [42, 43, 44, 45, 46]],
            )

            # Strict pre-label sealing: zero crystal files in bundle dir or tarball
            staged_files = [p.name for p in (out_dir / "bundle").rglob("*") if p.is_file()]
            self.assertFalse(any("crystal" in name.lower() for name in staged_files))
            with tarfile.open(tarball, "r:gz") as tf:
                members = [m.name for m in tf.getmembers() if m.isfile()]
            self.assertFalse(any("crystal" in name.lower() for name in members))
            self.assertTrue(any(name.endswith("bin/ferrumdock") for name in members))

            # Fail-closed SHA-256 verification on corrupted input
            (targets_root / "t01_dev" / "box.json").write_text('{"center":[9,9,9],"size":[1,1,1]}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                p2.pack_panel_v2_bundle(
                    panel_manifest=manifest_path,
                    targets_root=targets_root,
                    out_dir=root / "packed_bad",
                    tarball_path=None,
                    seeds=[42],
                )

    def test_canonical_greedy_reclustering_and_r1_sibling_rescue(self) -> None:
        # Candidate 0: Vina decoy at dx=3.0 A (vina=-10.0, core_v1=-9.5)
        # Candidate 1: Native sibling at dx=1.6 A -> distance to cand 0 is 1.4 A (< 2.0 A, >= 1.25 A),
        #              better core_v1=-10.5, crystal RMSD = 1.6 A (<= 2.0 A HIT!)
        # Candidate 2: Distant decoy at dx=6.0 A (vina=-9.0, core_v1=-9.0)
        pool = p2.normalize_pool_candidates(
            [
                _make_cand(0, dx=3.0, vina_sum=-10.0, core_v1_score=-9.5),
                _make_cand(1, dx=1.6, vina_sum=-9.8, core_v1_score=-10.5),
                _make_cand(2, dx=6.0, vina_sum=-9.0, core_v1_score=-9.0),
            ]
        )

        a0_pool, a0_modes = p2.select_modes_for_arm("A0_core_v1_coarse", pool)
        self.assertEqual([c["pool_index"] for c in a0_pool], [0, 2])
        self.assertEqual([c["pool_index"] for c in a0_modes], [0, 2])

        a1_pool, a1_modes = p2.select_modes_for_arm("A1_R1_fine_pool50", pool)
        self.assertEqual([c["pool_index"] for c in a1_pool], [0, 1, 2])
        # Candidate 1 ranks #1; candidate 0 is 1.4 A away (< 2.0 A) so canonical re-clustering suppresses it;
        # candidate 2 is 4.4 A away (>= 2.0 A) so it becomes mode #2.
        self.assertEqual([c["pool_index"] for c in a1_modes], [1, 2])

    def test_all_eight_arm_formulas_and_promoted_combination(self) -> None:
        cand = p2.normalize_pool_candidates(
            [
                _make_cand(
                    0,
                    dx=0.0,
                    vina_sum=-8.0,
                    vinardo_sum=-10.0,
                    core_v1_score=-8.5,
                    pb_wall_76=2.4,
                    metal_coord=-1.2,
                    hbond_geom_resid=0.8,
                    torsion_strain_hinge=3.0,
                    n_unique_chains=7,
                )
            ]
        )[0]

        self.assertAlmostEqual(p2.score_candidate_for_arm("A0_core_v1_coarse", cand), -8.5, places=10)
        self.assertAlmostEqual(p2.score_candidate_for_arm("A1_R1_fine_pool50", cand), -8.5, places=10)
        self.assertAlmostEqual(p2.score_candidate_for_arm("A2_R2_wall", cand), -8.5 + 2.4, places=10)
        self.assertAlmostEqual(p2.score_candidate_for_arm("A3_R3_metal", cand), -8.5 + 1.5 * (-1.2), places=10)
        self.assertAlmostEqual(p2.score_candidate_for_arm("A4_R4a_hb_resid", cand), -8.5 + 0.5 * 0.8, places=10)
        self.assertAlmostEqual(p2.score_candidate_for_arm("A5_R4a_tors_hinge", cand), -8.5 + 0.10 * 3.0, places=10)
        self.assertAlmostEqual(
            p2.score_candidate_for_arm("A6_R4b_support", cand),
            -8.5 - 0.20 * math.log(8.0),
            places=10,
        )
        # 0.75 * (-8.0) + 0.25 * (-10.0) + (-8.5 - (-8.0)) = -6.0 - 2.5 - 0.5 = -9.0
        self.assertAlmostEqual(p2.score_candidate_for_arm("A7_R4b_vinardo", cand), -9.0, places=10)

        # Promoted combination sums exact additive deltas onto core_v1_score
        promoted = ("A2_R2_wall", "A3_R3_metal", "A7_R4b_vinardo")
        expected_comb = -8.5 + 2.4 + 1.5 * (-1.2) + 0.25 * (-10.0 - (-8.0))
        self.assertAlmostEqual(
            p2.score_candidate_for_arm(p2.PROMOTED_ARM, cand, promoted_arms=promoted),
            expected_comb,
            places=10,
        )

    def test_pure_python_symmetry_rmsd(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            _write_synthetic_target(tdir, "sym1", symmetric_lig=True)
            serials, ref_coords, _, _ = p2.load_heavy_crystal(tdir / "crystal_ligand_heavy.json")
            perms, backend = p2.compute_heavy_automorphisms(
                tdir / "ligand.fdmol",
                tdir / "ligand.pdbqt",
                serials,
                crystal_coords=ref_coords,
                use_rdkit=False,
            )
            self.assertEqual(backend, "fdmol-graph-pure-python")
            self.assertEqual(len(perms), 2)
            # Swap atom 2 (0, 1.5, 0) and atom 3 (0, -1.5, 0): direct RMSD > 2.0 A, sym RMSD == 0.0 A
            swapped = [(0.0, 0.0, 0.0), (0.0, -1.5, 0.0), (0.0, 1.5, 0.0)]
            d_r, s_r = p2.symmetry_rmsd(swapped, ref_coords, perms)
            self.assertGreater(d_r, 2.0)
            self.assertAlmostEqual(s_r, 0.0, places=9)

    def test_analyze_end_to_end_gates_promotion_and_r5(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            targets_root = root / "targets"
            runs_dir = root / "runs_wide"
            r5_dir = root / "runs_r5"
            out_dir = root / "analysis_out"

            specs = [
                ("t1_dev_clash", "dev", False, "3-6", 5),
                ("t2_dev_metal", "dev", True, "3-6", 4),
                ("t3_held_r1", "held_out", False, "7-12", 8),
                ("t4_held_rot13", "held_out", False, "13+", 16),
            ]
            manifest_targets = {}
            for tid, split, metal, stratum, active_tors in specs:
                files_meta = _write_synthetic_target(targets_root / tid, tid, metal=metal)
                manifest_targets[tid] = {
                    "target_id": tid,
                    "split": split,
                    "ligand": {"torsion_stratum": stratum, "active_torsions": active_tors},
                    "receptor": {"retained_ions": ["ZN"] if metal else [], "metal_adjacent": metal},
                    "files": files_meta,
                }
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps({"targets": manifest_targets}, indent=2) + "\n", encoding="utf-8")

            seeds = [42, 43]

            def write_pool(base_dir: Path, tid: str, seed: int, cands: list[dict]) -> None:
                p = base_dir / "tasks" / f"{tid}__s{seed}" / "empirical_pool.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({"candidates": cands}, indent=2) + "\n", encoding="utf-8")

            for seed in seeds:
                # t1_dev_clash: cand 0 is clashing decoy (rho_min=0.68, pb_wall=3.0) beating native cand 1 on core_v1,
                # so A2_R2_wall fixes Top-1 and eliminates the Top-1 clash!
                # Also give native cand 1 a high hbond_geom_resid so A4 hurts Top-1 on t3 below.
                write_pool(
                    runs_dir,
                    "t1_dev_clash",
                    seed,
                    [
                        _make_cand(
                            0,
                            dx=4.0,
                            vina_sum=-10.0,
                            core_v1_score=-10.0,
                            pb_wall_76=3.0,
                            rho_min=0.68,
                            pre_polish_rho_min=0.62,
                            polished=True,
                            polish_rmsd_shift=0.35,
                            polish_delta_vina=0.25,
                        ),
                        _make_cand(
                            1,
                            dx=0.3,
                            vina_sum=-9.5,
                            core_v1_score=-9.5,
                            pb_wall_76=0.0,
                            rho_min=0.96,
                            pre_polish_rho_min=0.96,
                        ),
                    ],
                )
                # t2_dev_metal: decoy at dx=5.0 beats native at dx=0.2 on core_v1,
                # native coordinates Zn at (2.1, 0, 0) -> dist ~ 1.9-2.1 A and metal_coord=-1.2 -> A3 rescues Top-1!
                write_pool(
                    runs_dir,
                    "t2_dev_metal",
                    seed,
                    [
                        _make_cand(0, dx=5.0, vina_sum=-9.5, core_v1_score=-9.5, metal_coord=0.0),
                        _make_cand(1, dx=0.1, vina_sum=-9.0, core_v1_score=-9.0, metal_coord=-1.2),
                    ],
                )
                # t3_held_r1: R1 1.4 A sibling rescue (cand 0 at 3.0 A, cand 1 at 1.6 A wins on core_v1);
                # cand 1 has hbond_geom_resid=4.0 so A4_R4a_hb_resid regresses Top-1 and fails Safety+Mechanism!
                write_pool(
                    runs_dir,
                    "t3_held_r1",
                    seed,
                    [
                        _make_cand(0, dx=3.0, vina_sum=-10.0, core_v1_score=-9.5, hbond_geom_resid=0.0),
                        _make_cand(1, dx=1.6, vina_sum=-9.8, core_v1_score=-10.5, hbond_geom_resid=4.0),
                    ],
                )
                # t4_held_rot13: wide run misses native completely (only decoy at dx=5.0),
                # while r5_dir finds native at dx=0.4 A (mode #1 -> oracle@9 jumps from 0% to 100%)!
                write_pool(
                    runs_dir,
                    "t4_held_rot13",
                    seed,
                    [_make_cand(0, dx=5.0, vina_sum=-8.0, core_v1_score=-8.0)],
                )
                # Copy t1..t3 into r5_dir unchanged, rescue t4_held_rot13 in r5_dir
                for tid in ("t1_dev_clash", "t2_dev_metal", "t3_held_r1"):
                    src = runs_dir / "tasks" / f"{tid}__s{seed}" / "empirical_pool.json"
                    dst = r5_dir / "tasks" / f"{tid}__s{seed}" / "empirical_pool.json"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(src.read_bytes())
                write_pool(
                    r5_dir,
                    "t4_held_rot13",
                    seed,
                    [
                        _make_cand(0, dx=5.0, vina_sum=-8.0, core_v1_score=-8.0),
                        _make_cand(1, dx=0.4, vina_sum=-8.5, core_v1_score=-8.5),
                    ],
                )

            summary = p2.analyze_panel_v2_pools(
                panel_manifest=manifest_path,
                targets_root=targets_root,
                runs_dir=runs_dir,
                r5_runs_dir=r5_dir,
                out_dir=out_dir,
                seeds=seeds,
                bootstrap_draws=2000,
                bootstrap_seed=20261224,
                use_rdkit=False,
            )

            # Sealed receipt & artifacts exist
            for fname in ("sealed_pool_receipt.json", "rows.json", "summary.json", "RESULTS.md"):
                self.assertTrue((out_dir / fname).is_file())

            # All 5 strata present
            self.assertEqual(set(summary["strata"].keys()), set(p2.STRATA_NAMES))
            self.assertEqual(summary["strata"]["pooled_121"]["num_targets"], 4)
            self.assertEqual(summary["strata"]["dev_82"]["num_targets"], 2)
            self.assertEqual(summary["strata"]["held_out_39"]["num_targets"], 2)
            self.assertEqual(summary["strata"]["metal_24"]["num_targets"], 1)
            self.assertEqual(summary["strata"]["rot13plus_24"]["num_targets"], 1)

            # R1 rescued t3_held_r1 on both seeds
            r1 = summary["mechanism_gates"]["A1_R1_fine_pool50"]
            self.assertTrue(r1["passed"])
            self.assertEqual(r1["sibling_pool_rescues"], 2)
            self.assertEqual(r1["sibling_top1_rescues"], 2)

            # R2 eliminated 2 clashes and kept polish_rmsd_shift <= 0.6 A
            r2 = summary["mechanism_gates"]["A2_R2_wall"]
            self.assertTrue(r2["passed"])
            self.assertEqual(r2["wall_top1_clashes_eliminated"], 2)
            self.assertTrue(r2["shift_within_0_6A"])
            self.assertEqual(r2["polish_diagnostics"]["polished_count"], 2)

            # R3 improved metal_24 with zero non-metal perturbation and realistic metal distance
            r3 = summary["mechanism_gates"]["A3_R3_metal"]
            self.assertTrue(r3["passed"])
            self.assertEqual(r3["non_metal_diffs"], 0)
            self.assertEqual(r3["metal_vs_A1_top1_sym"]["gains"], 2)
            self.assertEqual(r3["a3_in_coord_window_pct"], 100.0)

            # A4 regressed -> fails Safety & Mechanism -> excluded from promotion
            self.assertFalse(summary["safety_gates"]["A4_R4a_hb_resid"]["passed"])
            self.assertNotIn("A4_R4a_hb_resid", summary["promoted_arms"])

            # A2 and A3 auto-promoted into A8_promoted_combined!
            self.assertEqual(summary["promoted_arms"], ["A2_R2_wall", "A3_R3_metal"])
            pooled_arms = {a["arm"]: a for a in summary["strata"]["pooled_121"]["arms"]}
            # A8 wins on t1 (clash), t2 (metal), and t3 (R1 sibling) = 6/8 = 75.0%
            self.assertEqual(pooled_arms[p2.PROMOTED_ARM]["top1_sym"], 6)
            self.assertEqual(pooled_arms[p2.PROMOTED_ARM]["top1_clash_lt_75"], 0)
            self.assertTrue(summary["safety_gates"][p2.PROMOTED_ARM]["passed"])

            # R5 comparison rescues rot13plus_24 oracle@9 from 0% to 100%
            r5 = summary["r5_comparison"]
            self.assertIsNotNone(r5)
            self.assertTrue(r5["passed"])
            self.assertEqual(r5["rot13plus_24"]["wide_oracle9_pct"], 0.0)
            self.assertEqual(r5["rot13plus_24"]["r5_oracle9_pct"], 100.0)

    def test_eval_pb2_308_gpu_unseen_169_splits(self) -> None:
        # 5 synthetic targets: 2 in speed36 (both clean), 2 clean unseen, 1 mismatched unseen
        speed36_ids = {"S1", "S2"}
        target_specs = [
            ("S1", True, "strict-275"),
            ("S2", True, "strict-275"),
            ("U1", True, "strict-275"),
            ("U2", True, "experimental-full-31"),
            ("U3_MISMATCH", False, "strict-275"),
        ]
        arm_names = ["G0", "G1"]
        rows = []
        for tid, clean, tier in target_specs:
            for seed in (42, 43):
                for arm in arm_names:
                    # G1 beats G0 on U1 (clean unseen), ties everywhere else
                    hit = (tid == "S1") or (tid == "U1" and arm == "G1")
                    pb_ok = clean and hit
                    rows.append(
                        {
                            "target_id": tid,
                            "seed": seed,
                            "arm": arm,
                            "status": "ok",
                            "ligand_identity_match": clean,
                            "receptor_tier": tier,
                            "sym_first_hit": 1 if hit else 0,
                            "direct_first_hit": 1 if hit else 0,
                            "top1_pb_valid": pb_ok,
                            "top1_joint_hit": hit and pb_ok,
                            "wall_ms": 100.0,
                            "total_evaluations": 1000,
                            "chains_requested": 16,
                            "chains_completed": 16,
                        }
                    )

        subsets = pb2_eval.build_subsets(rows, arm_names, speed36_ids, enable_pb=True)
        by_label = {s["label"]: s for s in subsets}

        self.assertEqual(by_label["full_308"]["num_targets"], 5)
        self.assertEqual(by_label["clean_303"]["num_targets"], 4)
        self.assertEqual(by_label["speed36_139"]["num_targets"], 2)
        self.assertEqual(by_label["unseen_169"]["num_targets"], 3)
        self.assertEqual(by_label["unseen_169_clean"]["num_targets"], 2)

        # Verify exact arithmetic on unseen_169 (3 targets x 2 seeds = 6 trials): G0=0/6, G1=2/6 (+33.33 pp)
        u_g1 = by_label["unseen_169"]["arms"][1]
        self.assertEqual(u_g1["n"], 6)
        self.assertEqual(u_g1["top1_sym"], 2)
        self.assertEqual(u_g1["vs_G0_sym"]["gains"], 2)
        self.assertEqual(u_g1["vs_G0_sym"]["losses"], 0)
        self.assertAlmostEqual(u_g1["vs_G0_sym"]["delta_pp"], 33.33, places=2)

        # Verify exact arithmetic on unseen_169_clean (2 targets x 2 seeds = 4 trials): G0=0/4, G1=2/4 (+50.00 pp)
        uc_g1 = by_label["unseen_169_clean"]["arms"][1]
        self.assertEqual(uc_g1["n"], 4)
        self.assertEqual(uc_g1["top1_joint"], 2)
        self.assertAlmostEqual(uc_g1["vs_G0_joint"]["delta_pp"], 50.0, places=2)

        # Guard: empty speed36_ids must NOT emit unseen_169 with all targets
        subsets_no_s36 = pb2_eval.build_subsets(rows, arm_names, set(), enable_pb=True)
        labels_no_s36 = {s["label"] for s in subsets_no_s36}
        self.assertNotIn("speed36_139", labels_no_s36)
        self.assertNotIn("unseen_169", labels_no_s36)
        self.assertNotIn("unseen_169_clean", labels_no_s36)


if __name__ == "__main__":
    unittest.main()
