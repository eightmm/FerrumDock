import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_his_model as hm
from fdprep_cli import arguments


def atom(serial, name, x, element):
    return (f'ATOM  {serial:5} {name:>4} HIS A   1    {x:8.3f}{0:8.3f}{0:8.3f}'
            f'  1.00  0.00          {element:>2}  \n')


class Hypothesis(unittest.TestCase):
    def test_explicit_only(self):
        args = ['receptor', 'input.pdb', '-o', 'output']
        self.assertIsNone(arguments(args).pb2_his_model)
        self.assertEqual(arguments(args + ['--pb2-his-model', '6YSP', 'header.pdb']).pb2_his_model,
                         ['6YSP', 'header.pdb'])

    def test_reject_unpinned_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            header = Path(tmp) / 'header.pdb'
            header.write_bytes(b'HEADER')
            for entry in ('6YSP', '7Q25', 'OTHER'):
                with self.assertRaises(ValueError):
                    hm.prepare(b'ATOM', b'ATOM', (entry, header), {}, {})

    def test_readback_tracks_observed_h_and_charge(self):
        nd, ne, he = atom(1, 'ND1', 0, 'N'), atom(2, 'NE2', 2, 'N'), atom(3, 'HE2', 3, 'H')
        src = (nd.replace('N  \n', 'N1+\n') + ne + he).encode()
        text = nd[:77] + 'NA\n' + ne[:77] + 'N\n' + he[:77] + 'HD\n'
        model = dict(entry='synthetic', sites={'A:1': dict(template='HIE')})
        def check(output=text, parent=2, charge=0):
            hm.validate(src, model, {1: 1, 2: 2}, {1: (charge, 0), 2: (0, 0)},
                        {3: parent}, output, {'A:1': 'HIE'})
        check()
        self.assertEqual(model['charge_disagreements'], 1)
        with self.assertRaisesRegex(ValueError, 'moved'):
            check(text.replace('3.000', '3.010'))
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            check(parent=1)
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            check(charge=1)
