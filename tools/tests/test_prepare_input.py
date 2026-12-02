"""Dependency-free policy tests; actual chemistry requires pinned tools."""
import importlib.util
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


if __name__ == "__main__":
    unittest.main()
