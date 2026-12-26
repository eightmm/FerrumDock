"""Optional live checks under the pinned PDBFixer/OpenMM environment."""
import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location(
    'model_sidechains', Path(__file__).resolve().parents[1] / 'posebusters_v2/model_sidechains.py')
sc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sc)


def serine():
    atoms = [('N', 0, 0, 0), ('CA', 1.46, 0, 0), ('C', 2, 1.43, 0),
             ('O', 1.32, 2.43, 0), ('CB', 1.99, -0.76, -1.2)]
    return ''.join(f'ATOM  {i:5} {name:^4} SER A   1    {x:8.3f}{y:8.3f}{z:8.3f}'
                   f'  1.00 20.00          {name[0]:>2}  \n'
                   for i, (name, x, y, z) in enumerate(atoms, 1)).encode()


@unittest.skipUnless(importlib.util.find_spec('pdbfixer') and importlib.util.find_spec('openmm'),
                     'optional external PDBFixer environment')
class TestModelSidechains(unittest.TestCase):
    def test_only_missing_sidechain_added(self):
        source = serine() + b'TER\nHETATM   17 ZN    ZN B   2      20.000  20.000  20.000  1.00  0.00          ZN  \nEND\n'
        result, receipt = sc.model(source)
        self.assertEqual([(a['atom'], a['serial']) for a in receipt['added']], [('OG', 18)])
        added = result.splitlines(keepends=True)[5]
        self.assertEqual(result.replace(added, b''), source)
        self.assertEqual(sc.source_key(added.decode()), ('A', 1, '', 'SER'))
        self.assertEqual(sc.xyz(added.decode()), receipt['added'][0]['xyz'])

    def test_no_backbone_or_ambiguous_residue_repair(self):
        source = serine()
        for bad in (source.split(b'\n', 1)[1], source.replace(b' SER A', b'ASER A'),
                    source + source):
            with self.assertRaises(ValueError):
                sc.model(bad)
