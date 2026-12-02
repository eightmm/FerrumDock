"""Dependency-free tests of the benchmark's mapping and metric gate."""
import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "compare_engines", Path(__file__).resolve().parents[1] / "compare_engines.py"
)
BENCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCH)


def atom(serial, name, x, kind="C"):
    return (f"ATOM  {serial:5d} {name:4s} LIG A   1    "
            f"{x:8.3f}{0.:8.3f}{0.:8.3f}{1.:6.2f}{0.:6.2f}    {0.:6.3f} {kind}")


class Metrics(unittest.TestCase):
    def test_reference_frame_and_explicit_permutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "poses.pdbqt"
            path.write_text("MODEL 1\n" + atom(1, "A", 2.) + "\n" + atom(2, "B", 0.) + "\nENDMDL\n")
            template = {1: (("A", "C"), (0., 0., 0.)), 2: (("B", "C"), (2., 0., 0.))}
            reference = {i: value[1] for i, value in template.items()}
            values = BENCH.evaluate_poses(path, template, [1, 2], reference, [(1, 2), (2, 1)], True)
            self.assertTrue(math.isclose(values["top1_direct"], 2.))
            self.assertEqual(values["top1_graph_diagnostic"], 0.)
            path.write_text(atom(1, "WRNG", 0.) + "\n" + atom(2, "B", 2.) + "\n")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                BENCH.evaluate_poses(path, template, [1, 2], reference, [(1, 2)], True)

    def test_duplicate_serial_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "poses.pdbqt"
            path.write_text(atom(1, "A", 0.) + "\n" + atom(1, "A", 1.) + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                BENCH.parse_poses(path)


if __name__ == "__main__":
    unittest.main()


class LoadCase(unittest.TestCase):
    ROOT = Path(__file__).resolve().parents[2] / "fixtures" / "pdb_complexes"

    def test_default_fixtures_load(self):
        for name in ("3ptb", "1stp", "1hsg", "10gs"):
            with self.subTest(name=name):
                BENCH.load_case(self.ROOT / name)

    def test_element_mismatch_rejected(self):
        import json
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / "case"
            shutil.copytree(self.ROOT / "3ptb", case)
            path = case / "crystal_ligand_heavy.json"
            ref = json.loads(path.read_text())
            ref[0]["element"] = "FE"
            path.write_text(json.dumps(ref))
            with self.assertRaisesRegex(ValueError, "element"):
                BENCH.load_case(case)

    def test_ad_type_mapping(self):
        self.assertEqual(BENCH.ad_type_element("OA"), "O")
        self.assertEqual(BENCH.ad_type_element("Cl"), "CL")
        self.assertEqual(BENCH.ad_type_element("Si"), "SI")
        self.assertEqual(BENCH.ad_type_element("At"), "AT")
        self.assertEqual(BENCH.ad_type_element("NA"), "N")
        for bad in ("Na", "cl", "XX"):
            self.assertIsNone(BENCH.ad_type_element(bad))
