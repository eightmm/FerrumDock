"""Dependency-free tests for PoseBusters v2 source indexing, prep contracts, and aggregation."""
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from zipfile import ZipFile

POSEBUSTERS_DIR = Path(__file__).resolve().parents[1] / "posebusters_v2"
TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


MOD = _load("freeze_posebusters", POSEBUSTERS_DIR / "freeze_sources.py")
PREP = _load("prepare_posebusters_v2", POSEBUSTERS_DIR / "prepare_posebusters_v2.py")
RUN = _load("run_posebusters_v2", POSEBUSTERS_DIR / "run_posebusters_v2.py")


def archive_with(members):
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        for name, data in members:
            archive.writestr(name, data)
    stream.seek(0)
    return ZipFile(stream)


class TestPoseBustersSources(unittest.TestCase):
    def test_roster_is_sorted_and_duplicates_rejected(self):
        self.assertEqual(MOD.parse_roster(b"7abc_LIG\n6DEF_ABC\n", 2),
                         ["6DEF_ABC", "7ABC_LIG"])
        with self.assertRaises(ValueError):
            MOD.parse_roster(b"7abc_LIG\n7ABC_LIG\n", 2)
        with self.assertRaises(ValueError):
            MOD.parse_roster(b"unknown\n", 1)

    def test_full_roster_preserved_with_missing_files_and_overlap(self):
        names = [("data/7abc_LIG/7abc_LIG" + suffix, b"source")
                 for suffix in MOD.ROLES.values()]
        with archive_with(names) as archive:
            rows = MOD.index_archive(archive, ["6DEF_ABC", "7ABC_LIG"], {"7ABC"})
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["source_status"], "missing_source")
        self.assertEqual(rows[1]["source_status"], "indexed")
        self.assertTrue(rows[1]["exact_pdb_overlap"])
        self.assertEqual(len(rows[1]["files"]["reference"]["sha256"]), 64)

    def test_duplicate_member_role_rejected(self):
        with archive_with([
            ("a/7ABC_LIG_protein.pdb", b"first"),
            ("b/7ABC_LIG_protein.pdb", b"second"),
        ]) as archive:
            with self.assertRaises(ValueError):
                MOD.index_archive(archive, ["7ABC_LIG"], set())

    def test_archive_paths_not_extracted(self):
        with archive_with([("../7ABC_LIG_protein.pdb", b"data")]) as archive:
            with self.assertRaises(ValueError):
                MOD.index_archive(archive, ["7ABC_LIG"], set())

    def test_reference_box_uses_5a_face_padding_and_20a_minimum(self):
        box = PREP.compute_reference_box([(0.0, 0.0, 0.0), (4.0, 12.0, 2.0)])
        self.assertEqual(box["center"], [2.0, 6.0, 1.0])
        # X span 4 + 10 = 14 -> clamped to 20; Y span 12 + 10 = 22; Z span 2 + 10 = 12 -> 20
        self.assertEqual(box["size"], [20.0, 22.0, 20.0])
        self.assertEqual(box["box_policy"], "known-pocket-holo-redocking")

    def test_torsion_strata_buckets(self):
        self.assertEqual(PREP.torsion_stratum(0), "0-2")
        self.assertEqual(PREP.torsion_stratum(2), "0-2")
        self.assertEqual(PREP.torsion_stratum(3), "3-6")
        self.assertEqual(PREP.torsion_stratum(6), "3-6")
        self.assertEqual(PREP.torsion_stratum(7), "7-12")
        self.assertEqual(PREP.torsion_stratum(12), "7-12")
        self.assertEqual(PREP.torsion_stratum(13), "13+")

    def test_summary_keeps_prep_and_missing_failures_in_planned_denominator(self):
        rows = [
            {
                "target_id": "5AAA_L1", "status": "completed", "exact_pdb_overlap": False,
                "torsion_stratum": "3-6", "top1_sym_rmsd": 1.2, "top9_sym_rmsd": 1.2,
                "top1_direct_rmsd": 1.4, "top1_pb_valid": True, "top9_joint": True,
                "top1_pb_failed_checks": [], "wall_seconds": 0.9, "search_seconds": 0.4,
            },
            {
                "target_id": "5BBB_L2", "status": "completed", "exact_pdb_overlap": True,
                "torsion_stratum": "3-6", "top1_sym_rmsd": 1.5, "top9_sym_rmsd": 1.5,
                "top1_direct_rmsd": 1.5, "top1_pb_valid": False, "top9_joint": False,
                "top1_pb_failed_checks": ["internal_energy"], "wall_seconds": 1.1, "search_seconds": 0.6,
            },
            {
                "target_id": "5CCC_L3", "status": "prep_failed", "exact_pdb_overlap": False,
                "torsion_stratum": "unknown",
            },
            {
                "target_id": "5DDD_L4", "status": "missing_source", "exact_pdb_overlap": False,
                "torsion_stratum": "unknown",
            },
        ]
        agg = RUN.aggregate_all(rows, expected_pb=True)
        overall = agg["overall"]
        self.assertEqual(overall["n_planned"], 4)
        self.assertEqual(overall["n_completed"], 2)
        self.assertEqual(overall["n_failed"], 2)
        # 2 RMSD<=2 out of 4 planned = 50.0%; 1 joint out of 4 planned = 25.0%
        self.assertEqual(overall["top1_sym_le_2"]["pct"], 50.0)
        self.assertEqual(overall["top1_pb_valid"]["pct"], 25.0)
        self.assertEqual(overall["top1_joint"]["pct"], 25.0)
        self.assertEqual(overall["top9_joint"]["pct"], 25.0)
        self.assertEqual(overall["top1_pb_failed_checks"], {"internal_energy": 1})
        # Non-overlap excludes 5BBB_L2 (1 joint / 3 planned)
        self.assertEqual(agg["exact_pdb_nonoverlap"]["n_planned"], 3)
        self.assertEqual(agg["exact_pdb_nonoverlap"]["top1_joint"]["hits"], 1)

    def test_pb_missing_or_nonbinary_checks_fail_closed_and_positions_are_sorted(self):
        class Frame:
            columns = ["sanity", "clash", "rmsd_≤_2å"]

            def iterrows(self):
                return iter([
                    (("pose.sdf", "", 1), {"sanity": True, "clash": True, "rmsd_≤_2å": False}),
                    (("pose.sdf", "", 0), {"sanity": float("nan"), "clash": "False", "rmsd_≤_2å": True}),
                ])

        class PB:
            config = {"modules": [
                {"function": "rdkit_sanity", "chosen_binary_test_output": ["sanity", "clash", "missing"]},
                {"function": "rmsd", "chosen_binary_test_output": ["r"],
                 "rename_outputs": {"r": "RMSD ≤ 2Å"}},
            ]}

            def bust(self, *_args):
                return Frame()

        rows = RUN._evaluate_pb_df(PB(), Path("pred"), Path("ref"), Path("rec"))
        self.assertFalse(rows[0]["pb_valid"])
        self.assertEqual(rows[0]["pb_failed_checks"], ["clash", "missing", "sanity"])
        self.assertTrue(rows[0]["pb_rmsd_le_2"])
        self.assertFalse(rows[1]["pb_valid"])
        self.assertEqual(rows[1]["pb_missing_checks"], ["missing"])
        PB.config["modules"][0]["chosen_binary_test_output"].remove("missing")
        rows = RUN._evaluate_pb_df(PB(), Path("pred"), Path("ref"), Path("rec"))
        self.assertTrue(rows[1]["pb_valid"])
        self.assertFalse(rows[1]["pb_rmsd_le_2"])

    def test_pb_binary_values_are_strict(self):
        for value in (None, float("nan"), float("inf"), "", "true", 2):
            self.assertIsNone(RUN._binary_check(value))
        self.assertTrue(RUN._binary_check(True))
        self.assertFalse(RUN._binary_check(False))
        self.assertTrue(RUN._binary_check(1))
        self.assertFalse(RUN._binary_check(0))

    def test_load_target_geometry_allows_start_conf_different_from_crystal(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / "ligand.pdbqt").write_text(
                "ROOT\nATOM      1  C1  UNL     1       0.000   0.000   0.000  0.00  0.00     0.000 C \nENDROOT\nTORSDOF 0\n",
                encoding="ascii",
            )
            (tdir / "crystal_ligand_heavy.json").write_text(
                json.dumps([{"serial": 1, "atom_name": "C1", "element": "C", "coords": [10.0, 20.0, 30.0]}]),
                encoding="utf-8",
            )
            (tdir / "ligand_graph_map.json").write_text(
                json.dumps({"heavy_serial_to_ref_atom_idx": {"1": 0}}),
                encoding="utf-8",
            )
            template, heavy, reference, gmap = RUN._load_target_geometry(tdir)
            self.assertEqual(heavy, [1])
            self.assertEqual(reference[1], (10.0, 20.0, 30.0))
            self.assertEqual(template[1][1], (0.0, 0.0, 0.0))
            self.assertEqual(gmap["heavy_serial_to_ref_atom_idx"]["1"], 0)


if __name__ == "__main__":
    unittest.main()
