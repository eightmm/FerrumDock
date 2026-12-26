"""Dependency-free policy tests; actual chemistry requires pinned tools."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

SPEC = importlib.util.spec_from_file_location(
    "meeko_offline", Path(__file__).resolve().parents[1] / "meeko_offline.py"
)
PREP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREP)


class ReceptorDiagnostics(unittest.TestCase):
    def test_short_contact_is_not_a_bond_assignment(self):
        spec = importlib.util.spec_from_file_location('meeko_receptor', Path(SPEC.origin).with_name('meeko_receptor.py'))
        receptor = importlib.util.module_from_spec(spec)
        with patch.dict('sys.modules', meeko_offline=PREP):
            spec.loader.exec_module(receptor)
        a = 'ATOM      1  NZ  LYS A 109       0.000   0.000   0.000  1.00'
        b = 'ATOM      2  OD2 ASP A 113       1.382   0.000   0.000  1.00'
        text = a + '\n' + b + '\n'
        self.assertIn('1.382 A', receptor._contact_hint(text))
        self.assertFalse(receptor._contact_hint(text + 'CONECT    2    1'))
        self.assertFalse(receptor._contact_hint(text + 'LINK        ' + a[12:27] + ' '*15 + b[12:26]))
        self.assertFalse(receptor._contact_hint(text.replace('1.382', '4.064')))
        thiols = text.replace('NZ  LYS', 'SG  CYS').replace('OD2 ASP', 'S2  BME').replace('1.382', '2.251')
        hint = receptor._contact_hint(thiols + thiols.splitlines()[0].replace('SG ', 'HG ').replace('1.00', '0.00'))
        self.assertIn('HG occupancy=0.00', hint)


class LigandPolicy(unittest.TestCase):
    def test_branch_requires_a_single_bond(self):
        prep, writer, mol = Mock(), Mock(), Mock()
        mol.GetNumAtoms.return_value = 0
        writer.write_string.return_value = ('BRANCH 3 24\n', True, '')
        prep.return_value.prepare.return_value = [SimpleNamespace(atoms=[])]
        with patch.multiple(PREP, create=True, MoleculePreparation=prep, PDBQTWriterLegacy=writer), \
                patch.object(PREP, 'graph_from') as graph:
            for order in ('triple', 'double', 'aromatic'):
                graph.return_value = ({(3, 24): (order, True)}, {})
                with self.assertRaisesRegex(ValueError, f'BRANCH 3-24 crosses a {order} bond'):
                    PREP.prepare_ligand(mol)
            graph.return_value = ({(3, 24): ('single', True)}, {})
            self.assertEqual(PREP.prepare_ligand(mol)[-1], 1)

    def test_macrocycle_policy_and_unmapped_atoms(self):
        prep, writer, mol = Mock(), Mock(), Mock()
        mol.GetNumAtoms.return_value = 0
        writer.write_string.return_value = ('', True, '')
        prep.return_value.prepare.return_value = [SimpleNamespace(
            atoms=[SimpleNamespace(index=0, is_ignore=False)])]
        with patch.multiple(PREP, create=True, MoleculePreparation=prep, PDBQTWriterLegacy=writer):
            for rigid in (False, True):
                with self.assertRaisesRegex(ValueError, 'pseudoatom'):
                    PREP.prepare_ligand(mol, **({'rigid_macrocycles': True} if rigid else {}))
                prep.assert_called_with(rigid_macrocycles=rigid)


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
