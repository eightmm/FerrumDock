"""Dependency-free policy tests; actual chemistry requires pinned tools."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "prepare_input", Path(__file__).resolve().parents[1] / "prepare_input.py"
)
PREP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREP)


def line(serial, chain="A", alt=" ", kind="ATOM  ", res="ALA"):
    return (f"{kind}{serial:5d}  CA {alt}{res:3s} {chain}   1    "
            f"{0.:8.3f}{0.:8.3f}{0.:8.3f}{1.:6.2f}{20.:6.2f}          C ")


class ReceptorPolicy(unittest.TestCase):
    def test_explicit_hetero(self):
        data = ("\n".join([line(1), line(2, kind="HETATM", res="HOH")]) + "\n").encode()
        with self.assertRaisesRegex(ValueError, "HETATM"):
            PREP.select_receptor(data, "A", False)
        records, selected, discarded = PREP.select_receptor(data, "A", True)
        self.assertEqual(len(selected), 1)
        self.assertEqual(records[-1], "TER")
        self.assertEqual(discarded[0]["serial"], "2")

    def test_ambiguous_altloc(self):
        with self.assertRaisesRegex(ValueError, "alternate location"):
            PREP.select_receptor(line(1, alt="B").encode(), "A", False)

    def test_model_and_duplicate(self):
        with self.assertRaisesRegex(ValueError, "one model"):
            PREP.select_receptor(b"MODEL        1\nMODEL        2\n", None, False)
        data = (line(1) + "\n" + line(1)).encode()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            PREP.select_receptor(data, None, False)

    def test_intra_chain_ter_preserved(self):
        data = "\n".join([line(1), "TER", "TER", line(2), "TER   ", line(3, chain="B")]) + "\n"
        records, selected, _ = PREP.select_receptor(data.encode(), None, False)
        self.assertEqual(len(selected), 3)
        self.assertEqual(records, [line(1), "TER", line(2), "TER", line(3, chain="B"), "TER"])


class InterResidueBonds(unittest.TestCase):
    def test_atom_segments_split_on_ter(self):
        lines = [line(1), "TER", "TER", line(2, chain="B"), "TER"]
        self.assertEqual([seg for _, seg in PREP.atom_segments(lines)], [0, 1])

    def test_cross_ter_policy(self):
        segs = {"A": 0, "B": 1, "C": 0}
        with self.assertRaisesRegex(ValueError, "crosses explicit TER"):
            PREP.validate_inter_residue_bonds(segs, [("A", "C", "B", "N")])
        with self.assertRaisesRegex(ValueError, "crosses explicit TER"):
            PREP.validate_inter_residue_bonds(segs, [("A", "SG", "B", "SG")])
        PREP.validate_inter_residue_bonds(segs, [("A", "C", "C", "N")])
        PREP.validate_inter_residue_bonds(segs, [("A", "SG", "C", "SG")])


class Publish(unittest.TestCase):
    def test_dangling_symlink_rejected_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage, out = Path(tmp) / "stage", Path(tmp) / "out"
            stage.mkdir()
            out.symlink_to(Path(tmp) / "nonexistent")
            with self.assertRaisesRegex(ValueError, "already exists"):
                PREP.resolve_output_path(out)
            with self.assertRaisesRegex(ValueError, "already exists"):
                PREP.publish_directory(stage, out)
            self.assertTrue(out.is_symlink())
            self.assertFalse((Path(tmp) / "nonexistent").exists())

    def test_existing_empty_directory_rejected_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage, out = Path(tmp) / "stage", Path(tmp) / "out"
            stage.mkdir()
            out.mkdir()
            (stage / "a").write_text("x")
            with self.assertRaisesRegex(ValueError, "already exists"):
                PREP.publish_directory(stage, out)
            self.assertEqual(list(out.iterdir()), [])
            self.assertTrue((stage / "a").exists())

    def test_existing_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage, out = Path(tmp) / "stage", Path(tmp) / "out"
            stage.mkdir()
            out.write_text("keep")
            with self.assertRaisesRegex(ValueError, "already exists"):
                PREP.publish_directory(stage, out)
            self.assertEqual(out.read_text(), "keep")

    def test_publish_populated_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage, out = Path(tmp) / "stage", Path(tmp) / "out"
            stage.mkdir()
            (stage / "a").write_text("x")
            PREP.publish_directory(stage, out)
            self.assertEqual((out / "a").read_text(), "x")
            self.assertFalse(stage.exists())
