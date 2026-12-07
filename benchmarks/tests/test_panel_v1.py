"""Unit tests for FerrumDock Benchmark Panel v1 manifest, prepare checks, and run_matrix contracts."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

PANEL_DIR = Path(__file__).resolve().parents[1] / "panel_v1"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


RUN_MATRIX = load_module("panel_v1_run_matrix", PANEL_DIR / "run_matrix.py")
PREPARE_PANEL = load_module("panel_v1_prepare_panel", PANEL_DIR / "prepare_panel.py")


class RunMatrixTests(unittest.TestCase):
    def _sample_manifest(self) -> dict:
        return {
            "schema": "fd-benchmark-panel-v1",
            "targets": {
                "3ptb": {
                    "pdb_id": "3PTB",
                    "split": "dev",
                    "ligand": {"torsion_stratum": "0-2", "active_torsions": 1, "formal_charge": 0},
                    "pocket": {"pocket_type": "buried"},
                    "receptor": {"chain_count": 1, "metal_adjacent": False},
                    "files": {"box.json": {"sha256": "0" * 64}},
                },
                "1hsg": {
                    "pdb_id": "1HSG",
                    "split": "held_out",
                    "ligand": {"torsion_stratum": "13+", "active_torsions": 14, "formal_charge": 0},
                    "pocket": {"pocket_type": "interface"},
                    "receptor": {"chain_count": 2, "metal_adjacent": False},
                    "files": {"box.json": {"sha256": "1" * 64}},
                },
            },
        }

    def test_enforces_seed_thread_arm_and_heldout_contracts(self) -> None:
        m = self._sample_manifest()
        with self.assertRaisesRegex(ValueError, "at least 5 seeds"):
            RUN_MATRIX.build_matrix(m, Path("data"), "dev", list(RUN_MATRIX.DEFAULT_ARMS), [1, 2, 3, 4], [8192], [500], 8)
        with self.assertRaisesRegex(ValueError, "1..12"):
            RUN_MATRIX.build_matrix(m, Path("data"), "dev", list(RUN_MATRIX.DEFAULT_ARMS), list(RUN_MATRIX.DEFAULT_SEEDS), [8192], [500], 13)
        with self.assertRaisesRegex(ValueError, "proposed/unimplemented"):
            RUN_MATRIX.parse_arms("mc,rebh_swap")
        with self.assertRaisesRegex(ValueError, "proposed/unimplemented"):
            RUN_MATRIX.parse_arms("mc,rebh_noswap")
        with self.assertRaisesRegex(ValueError, "unsupported arm"):
            RUN_MATRIX.parse_arms("mc,bogus_arm")
        with self.assertRaisesRegex(ValueError, "confirm-held-out"):
            RUN_MATRIX.build_matrix(m, Path("data"), "held_out", list(RUN_MATRIX.DEFAULT_ARMS), list(RUN_MATRIX.DEFAULT_SEEDS), [8192], [500], 8)
        with self.assertRaisesRegex(ValueError, "confirm-held-out"):
            RUN_MATRIX.build_matrix(m, Path("data"), "all", list(RUN_MATRIX.DEFAULT_ARMS), list(RUN_MATRIX.DEFAULT_SEEDS), [8192], [500], 8)

    def test_default_arms_rotation_frozen_settings_and_no_clobber(self) -> None:
        m = self._sample_manifest()
        dev_matrix = RUN_MATRIX.build_matrix(
            m, Path("data/local/panel_v1"), "dev", list(RUN_MATRIX.DEFAULT_ARMS), list(RUN_MATRIX.DEFAULT_SEEDS), [8192], [500], 8
        )
        self.assertFalse(dev_matrix["includes_held_out"])
        self.assertEqual(dev_matrix["held_out_confirmation"], "DEV_ONLY")
        self.assertEqual(dev_matrix["arms"], ["mc", "lga", "csa"])
        self.assertEqual(dev_matrix["proposed_or_custom_arms"], [])
        self.assertEqual(dev_matrix["pilot_frozen_settings"]["scoring"], "cpu_fp64_vina_grid")

        custom_arms = RUN_MATRIX.parse_arms("mc,lga,csa,rebh_swap,rebh_noswap", allow_custom=True)
        matrix = RUN_MATRIX.build_matrix(
            m,
            Path("data/local/panel_v1"),
            "all",
            custom_arms,
            list(RUN_MATRIX.DEFAULT_SEEDS),
            [8192, 32768],
            [500, 2000],
            12,
            confirm_held_out=True,
        )
        self.assertTrue(matrix["includes_held_out"])
        self.assertEqual(matrix["held_out_confirmation"], "CONFIRMATORY_HELD_OUT_ACKNOWLEDGED")
        self.assertEqual(matrix["proposed_or_custom_arms"], ["rebh_swap", "rebh_noswap"])
        self.assertEqual(matrix["total_runs"], 2 * 5 * 4 * 5)
        self.assertEqual(matrix["runs"][0]["arm"], "mc")
        self.assertEqual(matrix["runs"][5]["arm"], "lga")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "m.json"
            RUN_MATRIX.write_exclusive(out, json.dumps(matrix))
            with self.assertRaises(FileExistsError):
                RUN_MATRIX.write_exclusive(out, "{}")


class PreparePanelTests(unittest.TestCase):
    def test_download_cached_verifies_sha256_and_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "10GS.pdb"
            payload = b"HEADER TEST\n"
            raw.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            data, _ = PREPARE_PANEL.download_cached("https://files.rcsb.org/download/10GS.pdb", raw, expected_sha256=digest)
            self.assertEqual(data, payload)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                PREPARE_PANEL.download_cached("https://files.rcsb.org/download/10GS.pdb", raw, expected_sha256="0" * 64)

            manifest_file = Path(tmp) / "manifest.json"
            PREPARE_PANEL.write_exclusive(manifest_file, "{}\n")
            with self.assertRaises(FileExistsError):
                PREPARE_PANEL.write_exclusive(manifest_file, "{}\n")

    def test_summarize_dropped_records_and_frozen_compare(self) -> None:
        records = [
            f"ATOM      1  CA  ALA A   1      {0:8.3f}{0:8.3f}{0:8.3f}",
            f"ATOM      2  CA  ALA C   1      {0:8.3f}{0:8.3f}{0:8.3f}",
            f"HETATM    3  O   HOH A 501      {0:8.3f}{0:8.3f}{0:8.3f}",
            f"HETATM    4  S   SO4 A 601      {0:8.3f}{0:8.3f}{0:8.3f}",
            f"HETATM    5  C1  BTN A 300      {0:8.3f}{0:8.3f}{0:8.3f}",
        ]
        dropped = PREPARE_PANEL.summarize_dropped_records(
            records,
            kept_chains=["A"],
            lig_id=("BTN", "A", 300),
            retained_ions=[],
            retained_cofactor_keys=set(),
            kept_modres_keys=set(),
        )
        self.assertEqual(dropped["water_atoms"], 1)
        self.assertEqual(dropped["by_resname_chain"], {"SO4:A": 1})
        self.assertEqual(dropped["dropped_protein_chains"], ["C"])

        base = {
            "schema": "fd-benchmark-panel-v1",
            "targets": {"3ptb": {"split": "dev", "raw_pdb_sha256": "a" * 64, "ccd_sha256": "b" * 64, "files": {"box.json": {"sha256": "c" * 64}}}},
        }
        PREPARE_PANEL.compare_against_frozen_manifest(base, json.loads(json.dumps(base)))
        drifted = json.loads(json.dumps(base))
        drifted["targets"]["3ptb"]["split"] = "held_out"
        with self.assertRaisesRegex(ValueError, "split mismatch"):
            PREPARE_PANEL.compare_against_frozen_manifest(base, drifted)

    def test_committed_manifest_has_provenance_and_advisories(self) -> None:
        manifest = json.loads((PANEL_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.assertIn("CC0 1.0", manifest["attribution"])
        self.assertIn("redistribution", manifest)
        self.assertIn("Astex Diverse", manifest["source_set_versions"])
        self.assertIn("anchor_gate_bypass", manifest["selection_rules"])
        self.assertEqual(len(manifest["targets"]), 35)
        self.assertEqual(manifest["targets"]["1stp"]["receptor"]["symmetry_mates"], {"B": {"source_chain": "A", "biomt_operator": 3}})
        for tid, rec in manifest["targets"].items():
            self.assertIn("dropped_hetatms", rec, tid)
            self.assertIn("symmetry_mates", rec["receptor"], tid)
