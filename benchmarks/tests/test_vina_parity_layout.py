import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from benchmarks.empirical_scoring import vina_parity_check as parity

ROOT = Path(__file__).resolve().parents[2]/'fixtures/pdb_complexes'
EXPECTED = {'10gs':-1.564,'1hsg':-1.674,'1stp':-0.186,'3ptb':-0.043}


class LayoutTests(unittest.TestCase):
    def test_stored_ligand_intra_is_not_flex_inter(self):
        for name,intra in EXPECTED.items():
            with self.subTest(name=name):
                data = json.loads((ROOT/name/'vina_reference.json').read_text())
                fake = types.SimpleNamespace(__version__='1.2.7',Vina=unittest.mock.MagicMock())
                fake.Vina.return_value.score.return_value = data['score_only']
                with patch.dict(sys.modules,{'vina':fake}):
                    result = parity.run_vina_score(ROOT/name,'vina')
                self.assertEqual(result['intra'],intra)
                self.assertEqual(result['flex_inter'],0.)
                self.assertEqual(result['torsions'],data['score_only'][6])

    def test_layout_and_api_guards(self):
        for op in ('score','optimize'):
            parsed = parity.parse_energies('1.2.7','vina',op,list(range(8)))
            self.assertEqual((parsed.operation,parsed.lig_intra,parsed.torsions),(op,5,6))
        for version,sf,op,values in [('1.2.6','vina','score',[0]*8),('1.2.7','ad4','score',[0]*8),
                                     ('1.2.7','vina','energies',[0]*8),('1.2.7','vina','score',[0]*7),
                                     ('1.2.7','vina','optimize',[0]*9),('1.2.7','vina','score',[0]*7+[float('nan')]),
                                     ('1.2.7','vina','score',[[0]]*8)]:
            with self.assertRaises(ValueError):
                parity.parse_energies(version,sf,op,values)
