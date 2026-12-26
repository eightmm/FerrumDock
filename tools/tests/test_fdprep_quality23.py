"""Original-input and export checks for explicit PB2 models. No remote fixtures."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import fdprep_free_ace
import fdprep_w06


class PinnedOnly(unittest.TestCase):
    def test_wrong_inputs_rejected_before_reading_header(self):
        with self.assertRaisesRegex(ValueError, 'unverified original'):
            fdprep_free_ace.assemble(b'HEADER', b'', None, None)
        with self.assertRaisesRegex(ValueError, 'unverified original'):
            fdprep_w06.prepare(b'HEADER', None, None)

    def test_free_ace_rejects_external_bond(self):
        sites = [dict(source={'O':7,'C':8,'CH3':9})]
        mapping = {7:1,8:2,9:3}
        meta = {i:(0,0) for i in mapping.values()}
        bonds = {(1,2):('double',False), (2,3):('single',False)}
        fdprep_free_ace.validate(sites,mapping,bonds,meta,{})
        bonds[2,4] = ('single',False)
        with self.assertRaisesRegex(ValueError, 'exported graph'):
            fdprep_free_ace.validate(sites,mapping,bonds,meta,{})


@unittest.skipUnless(os.getenv('FDPREP_QUALITY23_ROOT'), 'requires PB2 local files and pinned Python environments')
class LiveModels(unittest.TestCase):
    def test_rebuild(self):
        sys.path.insert(0, str(TOOLS.parent/'benchmarks/posebusters_v2'))
        from replay_receptors23 import options
        root = Path(os.environ['FDPREP_QUALITY23_ROOT'])
        binary = os.environ['FDPREP_BINARY']
        repair = os.environ['FDPREP_REPAIR_PYTHON']
        cases = {
            '7AFX_R9K': ('b086f3894d35cf8f7702cbd07248d6f51f24657b29118172432a545a4c1402a2',10),
            '7XPO_UPG': ('528b2ddf39e486727e9ab734487e324c285d3c30ea08dee3dd76e12d944faa88',8),
            '6XBO_5MC': ('e25f2e29cad13eb3df67e7cdaa94e7cf2018bbae24f03c79339e2d850acbbe86',187),
            '7W06_ITN': ('f42d77f1cdf2fb98a0ff828a1e3513a83a0ecbf619715ad45956f146bf0da855',0),
            '7RNI_60I': ('013e2ac38c50ba606e08492229486fdc642d430cc6fc9d27a403d465e347b622',0),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for tid,(digest,count) in cases.items():
                with self.subTest(tid=tid):
                    src = root/f'source/inputs/{tid}/{tid}_protein.pdb'
                    dst = Path(tmp)/tid
                    tier,flags = options(tid, root, repair, None)
                    self.assertEqual(tier,'experimental')
                    cmd = [sys.executable,TOOLS/'fdprep','receptor',src,'-o',dst,'--binary',binary,
                           '--preset','biological','--require-complete-residues',*flags]
                    proc = subprocess.run(cmd,capture_output=True,text=True,timeout=300)
                    self.assertEqual(proc.returncode,0,proc.stderr[-800:])
                    receipt = json.loads((dst/'receipt.json').read_text())
                    self.assertEqual(hashlib.sha256((dst/'receptor.pdbqt').read_bytes()).hexdigest(),digest)
                    self.assertFalse(receipt['omitted_residues'])
                    self.assertEqual(receipt['raw_heavy_delta']['source_sha256'],hashlib.sha256(src.read_bytes()).hexdigest())
                    if count:
                        self.assertEqual(len(receipt['completion']['added']),count)
                        self.assertFalse(receipt['completion']['identifiable'])
                        self.assertEqual((dst/'source.pdb').read_bytes(),src.read_bytes())

    def test_xrl_requires_acknowledgment(self):
        root = Path(os.environ['FDPREP_QUALITY23_ROOT'])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'out'
            cmd = [sys.executable,TOOLS/'fdprep','receptor',root/'source/inputs/7XRL_FWK/7XRL_FWK_protein.pdb',
                   '--binary',os.environ['FDPREP_BINARY'],'--preset','biological','--ccd',root/'gap09/resources',
                   '--pb2-xrl-model',root/'research09/7XRL.pdb','-o',out]
            result = subprocess.run(cmd,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('--xrl-nonbonded-hypothesis',result.stderr)
            self.assertFalse(out.exists())
