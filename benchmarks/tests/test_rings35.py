import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
    from rdkit import Chem
except ImportError:
    np = None


SCRIPT = Path(__file__).resolve().parents[1] / "empirical_scoring" / "rings35.py"


def entry(smiles, *coords):
    return dict(smiles=smiles, selected=[dict(coords=x.tolist()) for x in coords])


@unittest.skipIf(np is None, "optional RDKit and NumPy")
class RingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]):
            import rings35
        cls.rings = rings35

    def test_systems_and_macrocycle_boundary(self):
        for smiles, counts, sizes in (
            ("CC", (0, 0, 0), []),
            ("c1ccccc1", (0, 0, 0), []),
            ("c1ccc2c(c1)CCCC2", (6, 1, 0), [6]),
            ("C1CC[C@H]2CCCC[C@H]2C1", (10, 2, 0), [10]),
            ("C1CCC2(CC1)CCCC2", (10, 2, 0), [10]),
            ("C1CCCCCC1", (7, 1, 0), [7]),
            ("C1CCCCCCC1", (8, 1, 1), [8]),
        ):
            with self.subTest(smiles=smiles):
                mol = Chem.MolFromSmiles(smiles)
                _, systems = self.rings.ring_systems(mol)
                self.assertEqual(list(map(len, systems)), sizes)
                xyz = np.arange(mol.GetNumAtoms() * 3).reshape(-1, 3)
                row = self.rings.characterize(entry(smiles, xyz, xyz, xyz, xyz))
                self.assertEqual((row["ring_atoms"], row["nonaromatic_rings"],
                                  row["macrocycle"]), counts)
                self.assertEqual((row["alternative"], row["distinct_ring"]), (1, 0))

    def test_separate_rings_and_one_to_one_mapping(self):
        angles = np.arange(6) * np.pi / 3
        ring = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(6)))
        reference = np.vstack((ring, 2 * ring + 5))
        moved = reference.copy()
        moved[6:] = moved[6:, [2, 0, 1]] + 10
        swapped = np.vstack((reference[6:], reference[:6]))
        duplicate = np.vstack((ring, ring + 5))
        row = self.rings.characterize(entry("C1CCCCC1C2CCCCC2", reference, moved,
                                            swapped, duplicate))
        self.assertEqual(row["ring_atoms"], 12)
        self.assertAlmostEqual(row["c1"], 0)
        self.assertAlmostEqual(row["c2"], 0)
        self.assertAlmostEqual(row["c3"], 1)
        self.assertEqual((row["alternative"], row["distinct_ring"]), (3, 1))

    def test_proper_rotation_and_full_graph_symmetry(self):
        xyz = np.array([[0, 0, 0], [1, 0, 0], [2, 1, 0], [1, 2, 1],
                        [0, 2, 0], [-1, 1, 0]], dtype=float)
        mirror = xyz * [-1, 1, 1]
        self.assertGreater(self.rings.system_rmsds(xyz, mirror[None])[0], 0.1)
        shifted = np.roll(xyz, 1, axis=0)
        row = self.rings.characterize(entry("C1CCCCC1", xyz, shifted, xyz, xyz))
        self.assertAlmostEqual(row["c1"], 0)
        # The methyl substituent fixes the first ring atom.
        decorated = np.vstack((np.zeros(3), xyz))
        moved = np.vstack((np.zeros(3), shifted))
        row = self.rings.characterize(entry("CC1CCCCC1", decorated, moved, decorated, decorated))
        self.assertGreater(row["c1"], 0.1)

    def test_chirality_and_overflow(self):
        mol = self.rings.graph("C[C@H]1CC[C@H](C)CC1")
        self.assertEqual(len(mol.GetSubstructMatches(mol, uniquify=False)), 4)
        self.assertEqual(len(self.rings.automorphisms(mol)), 2)
        with patch.object(self.rings, "MAX_MATCHES", 1):
            with self.assertRaisesRegex(ValueError, "cap"):
                self.rings.automorphisms(mol)

    def test_invalid_inputs(self):
        for smiles in ("[13CH2]1CCCCC1", "CC(O)F", "FC=CCl"):
            xyz = np.zeros((Chem.MolFromSmiles(smiles).GetNumAtoms(), 3))
            with self.subTest(smiles=smiles), self.assertRaises(ValueError):
                self.rings.characterize(entry(smiles, xyz, xyz, xyz, xyz))
        xyz = np.zeros((6, 3))
        for bad in (xyz[:-1], xyz + np.nan):
            with self.assertRaisesRegex(ValueError, "finite"):
                self.rings.characterize(entry("C1CCCCC1", xyz, bad, xyz, xyz))

    def test_cli_selection_and_fallback(self):
        angles = np.arange(6) * np.pi / 3
        xyz = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(6)))
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for block, scale in (("pilot1", 1.349), ("rest1", 1.351), ("pb1", 1.5)):
                folder = work / block
                folder.mkdir()
                ligand = entry("C1CCCCC1", xyz, xyz * 1.1, xyz * scale, xyz * 1.2)
                (folder / "plan.json").write_text(json.dumps(dict(prepared={block: ligand})))
            out = work / "rings.csv"
            subprocess.run([sys.executable, "-B", SCRIPT, work, out], check=True)
            with out.open() as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual([r["target"] for r in rows], ["pilot1", "rest1", "pb1"])
        self.assertEqual([r["block"] for r in rows], [r["target"] for r in rows])
        self.assertEqual([r["alternative"] for r in rows], ["1", "2", "2"])
        self.assertEqual([r["distinct_ring"] for r in rows], ["0", "1", "1"])
        np.testing.assert_allclose([float(rows[1][k]) for k in ("c1", "c2", "c3")],
                                   [0.1, 0.351, 0.2])
