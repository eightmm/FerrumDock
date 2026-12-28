import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import fdprep_cli as cli


class StereoMode(unittest.TestCase):
    def test_modern_only_on_supplied_sdf_and_always_restore(self):
        with tempfile.TemporaryDirectory() as d:
            def args(suffix, flags):
                source = Path(d)/('test.'+suffix)
                source.write_text('invalid data')
                return cli.arguments(['ligand',str(source),'--binary',sys.executable,'-o',str(Path(d)/'out'),*flags])
            with patch.object(cli.pi,'load_backend'),patch.object(cli.pi,'Chem',create=True) as chem:
                chem.GetUseLegacyStereoPerception.return_value = True
                for suffix,flags in [('smi',[]),('sdf',['--embed'])]:
                    with self.assertRaisesRegex(ValueError,'requires supplied SDF'):
                        cli.run(args(suffix,['--modern-stereo',*flags]))
                chem.SetUseLegacyStereoPerception.assert_not_called()
                with patch.object(cli,'ligand',side_effect=ValueError('unassigned')):
                    with self.assertRaisesRegex(ValueError,'unassigned'):
                        cli.run(args('sdf',['--modern-stereo']))
                    self.assertEqual([c.args for c in chem.SetUseLegacyStereoPerception.call_args_list],[(False,),(True,)])
                    chem.reset_mock()
                    with self.assertRaisesRegex(ValueError,'unassigned'):
                        cli.run(args('sdf',[]))
                    chem.SetUseLegacyStereoPerception.assert_not_called()
