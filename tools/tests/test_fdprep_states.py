import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_states as states
import meeko_offline as pi

try:
    PINNED = all(version(k) == v for k, v in pi.PINNED.items())
except PackageNotFoundError:
    PINNED = False


@unittest.skipUnless(PINNED, 'requires pinned RDKit and Meeko')
class StateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pi.load_backend()

    def mol(self, smi):
        return states.source_molecule(smi.encode(), '.smi')

    def test_only_unassigned_sites_expand(self):
        m = self.mol('C[C@@H](O)C(F)Cl')
        with self.assertRaisesRegex(ValueError, 'unassigned'):
            states.stereoisomers(m, False)
        iso = states.stereoisomers(m, True)
        self.assertEqual(len(set(map(states.identity, iso))), 2)
        for x in iso:
            self.assertTrue(states.stereo(m).items() <= states.stereo(x).items())
            self.assertEqual(states.identity(states.source_molecule(states.embed(x, 42), '.sdf')), states.identity(x))

    def test_explicit_bond_and_phosphorus_are_preserved(self):
        for smi in ('F/C=C/Cl', 'CO[P@](=O)(O)OCC'):
            m = self.mol(smi)
            self.assertEqual(len(states.stereoisomers(m, True)), 1)
            self.assertEqual(states.embed(m, 46), states.embed(m, 46))

    def test_imine_requires_explicit_h_for_enumeration(self):
        states2 = states.stereoisomers(self.mol('CC=N'), True)
        self.assertEqual({states.identity(m) for m in states2}, {'[H]/N=C/C', '[H]/N=C\\C'})
        for m in states2:
            self.assertEqual(states.identity(states.source_molecule(states.embed(m, 42), '.sdf')), states.identity(m))
            self.assertEqual(len(states.stereoisomers(m, True)), 1)
        with self.assertRaisesRegex(ValueError, 'hydrogen expansion'):
            states.stereoisomers(self.mol('N=C(N)N'), True)

    def test_mirrored_3d_is_rejected_even_if_tags_were_unchanged(self):
        from unittest.mock import patch
        original = pi.AllChem.EmbedMolecule
        def reflect(m, params):
            result = original(m, params)
            conf = m.GetConformer()
            for i in range(m.GetNumAtoms()):
                p = conf.GetAtomPosition(i)
                conf.SetAtomPosition(i, (-p.x, p.y, p.z))
            return result
        with patch.object(pi.AllChem, 'EmbedMolecule', reflect), self.assertRaisesRegex(ValueError, '3D conformer'):
            states.embed(self.mol('C[C@H](F)Cl'), 42)

    def test_tautomers_and_ambiguous_products_are_separate(self):
        m = self.mol('CC(=O)C')
        taut = list(states.hypotheses(m, True))
        self.assertEqual({states.identity(x) for x, e in taut if not e}, {'CC(C)=O', 'C=C(C)O'})
        self.assertEqual(len(list(states.hypotheses(m, False))), 1)
        parent = self.mol('C[C@H](O)C(=O)C')
        variants = list(states.hypotheses(parent, True))
        self.assertTrue(any(e for _, e in variants))
        self.assertTrue(all(states.stereo(x) == states.stereo(parent) for x, e in variants if not e))

    def test_reject_salts_and_excessive_stereo(self):
        with self.assertRaises(ValueError):
            self.mol('C.[Na+]')
        with self.assertRaisesRegex(ValueError, 'four'):
            states.stereoisomers(self.mol('FC(Cl)C(Cl)C(Cl)C(Cl)C(Cl)Br'), True)
