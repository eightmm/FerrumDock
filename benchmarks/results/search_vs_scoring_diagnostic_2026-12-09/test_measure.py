"""Verify the chemistry-preserving transfer and all-retained-atom guard."""

from pathlib import Path
import tempfile
import unittest

import measure


class TransplantTests(unittest.TestCase):
    def setUp(self):
        self.case = measure.cmp.load_case(measure.BENCH.parent / "fixtures/pdb_complexes/3ptb")
        self.atoms = dict(self.case[2])
        self.hydrogen = next(i for i, (identity, _) in self.atoms.items() if identity[1] == "HD")

    def test_reordered_output_rebinds_coordinates_to_original_graph(self):
        posed = {i: (identity, (round(x + 1.125, 3), y, z))
                 for i, (identity, (x, y, z)) in reversed(list(self.atoms.items()))}
        with tempfile.TemporaryDirectory() as scratch:
            path = measure.materialize(self.case, posed, Path(scratch))
            new_ligand = path.with_name("ligand.pdbqt")
            actual = measure.cmp.parse_poses(new_ligand)[0][0]
            self.assertEqual(list(actual), list(self.atoms))
            self.assertEqual(actual, posed)
            self.assertEqual(path.read_text(), self.case[0]["ligand_manifest"].read_text().replace(
                measure.cmp.digest(self.case[0]["ligand"]), measure.cmp.digest(new_ligand)))
            before = self.case[0]["ligand"].read_text().splitlines()
            after = new_ligand.read_text().splitlines()
            self.assertEqual(len(before), len(after))
            for old, new in zip(before, after):
                if old.startswith(("ATOM  ", "HETATM")):
                    self.assertEqual(old[:30] + old[54:], new[:30] + new[54:])
                else:
                    self.assertEqual(old, new)

    def test_missing_or_mistyped_retained_hydrogen_rejected(self):
        without = self.atoms.copy()
        without.pop(self.hydrogen)
        with self.assertRaisesRegex(ValueError, "retained_serials_differ"):
            measure.validate_atoms(without, self.atoms)
        mistyped = self.atoms.copy()
        mistyped[self.hydrogen] = (("H", "H"), self.atoms[self.hydrogen][1])
        with self.assertRaisesRegex(ValueError, "retained_name_or_type_differs"):
            measure.validate_atoms(mistyped, self.atoms)


if __name__ == "__main__":
    unittest.main()
