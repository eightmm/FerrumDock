"""Prepared-chain overlap controls for the independent roster preflight."""
import hashlib
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

if __package__:
    from .test_leakage_audit import audit, panel, pb308_fixture, target
else:
    from test_leakage_audit import audit, panel, pb308_fixture, target


def receptor(hetero):
    # The ordinary chain is disjoint. Chain B matches MET via the MSE mapping.
    lines = ['ATOM      1  CA  TRP A   1', 'HETATM    2 ZN    ZN A   2']
    record = 'HETATM' if hetero else 'ATOM  '
    for i in range(3, 6):
        lines.append(f'{record}{i:5}  CA  MSE B{i:4}')
    return '\n'.join(lines) + '\n'


class IndependentPanelChainTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        keys = patch.object(audit, 'ligand_keys', side_effect=lambda smiles: (smiles, '', ''))
        keys.start()
        self.addCleanup(keys.stop)

    def prepared(self, tid, text, smiles):
        directory = self.root / tid
        directory.mkdir()
        files = {}
        for name, data in [('receptor.pdbqt', text), ('ligand.pdbqt', f'REMARK SMILES {smiles}\n')]:
            (directory / name).write_text(data)
            files[name] = {'sha256': hashlib.sha256(data.encode()).hexdigest()}
        return dict(target_id=tid, files=files, ligand_identity_match=True)

    def test_hidden_chain_cannot_pass_on_either_side(self):
        for external_hetero in (True, False):
            with self.subTest(external_hetero=external_hetero):
                candidate = self.prepared(f'4ab{int(external_hetero)}', receptor(external_hetero), 'CF')
                reference_text = receptor(not external_hetero).replace('TRP', 'ALA').replace('MSE', 'MET')
                reference = self.prepared(f'1ab{int(external_hetero)}', reference_text, 'CC')
                external = panel.load_targets([candidate], self.root, external=True)
                dev = panel.load_targets([reference], self.root, external=False)
                report = panel._compare('External', external, dev, [target('2abc', 'G', 'CN')],
                                        [target('3abc', 'C', 'CO')])
                self.assertFalse(report['passed'])
                self.assertEqual(report['decisions'][candidate['target_id']], 'FAIL')
                self.assertEqual(external[0]['chains'], {'A': 'W', 'B': 'MMM'})
                hit, = report['comparisons']['panel_v2_dev']['seq_ratio_ge_0_30']
                self.assertEqual((hit['train_chain'], hit['test_chain'], hit['identity']), ('B', 'B', 1))

    def test_mixed_records_keep_residue_order_and_block_unknown_backbone(self):
        text = ('ATOM      1  CA  ALA A   1\n'
                'HETATM    2  CA  MSE A   2\n'
                'HETATM    3 SE   MSE A   2\n'
                'ATOM      4  CA  GLY A   3\n'
                'HETATM    5  N   UNK A   4\n'
                'HETATM    6  CA  UNK A   4\n'
                'HETATM    7  C   UNK A   4\n')
        row = self.prepared('4abc', text, 'CF')
        loaded, = panel.load_targets([row], self.root, external=True)
        self.assertEqual(loaded['chains'], {'A': 'AMGX'})
        self.assertEqual(audit.missing_fields(loaded), ['unknown_residue'])

    def test_receptor_is_parsed_from_the_verified_bytes_only(self):
        row = self.prepared('4abc', receptor(True), 'CF')
        path = self.root / '4abc' / 'receptor.pdbqt'
        original = Path.read_bytes
        reads = []

        def read(p):
            if p == path:
                reads.append(p)
            return original(p)

        with patch.object(Path, 'read_bytes', read):
            loaded, = panel.load_targets([row], self.root, external=True)
        self.assertEqual(reads, [path])
        self.assertEqual(loaded['chains']['B'], 'MMM')
        path.write_text(receptor(False))
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            panel.load_targets([row], self.root, external=True)

    def test_pb2_hidden_overlap_takes_precedence_over_missing_identity(self):
        args = Namespace(external_manifest=self.root / 'external.json', external_targets=self.root,
                         panel_v2_targets=self.root, pb2_manifest=self.root / 'pb.json',
                         out=self.root / 'out.json')
        rows = [dict(self.prepared('1abc', 'ATOM      1  CA  ALA A   1\n', 'CC'), split='dev'),
                dict(self.prepared('2abc', 'ATOM      1  CA  GLY A   1\n', 'CN'), split='held_out')]
        manifest = self.root / 'panel.json'
        manifest.write_text(json.dumps({'targets': {row['target_id']: row for row in rows}}))
        candidate = self.prepared('4abc', receptor(False), 'CF')
        args.external_manifest.write_text(json.dumps(dict(name='External', fresh=True, targets=[candidate])))
        doc, ids_sha = pb308_fixture(args.pb2_manifest, '3', 'CYS', 'CO')
        row = doc['targets'][5]
        data = receptor(True).replace('TRP', 'CYS').encode()
        Path(row['receptor_pdbqt']).write_bytes(data)
        row['receptor_sha256'] = hashlib.sha256(data).hexdigest()
        blob = json.dumps(doc['targets'], sort_keys=True, separators=(',', ':')).encode()
        doc['targets_sha256'] = hashlib.sha256(blob).hexdigest()
        args.pb2_manifest.write_text(json.dumps(doc))
        with patch.object(panel, 'PANEL', manifest), \
                patch.object(panel, 'PANEL_SHA256', hashlib.sha256(manifest.read_bytes()).hexdigest()), \
                patch.object(audit, 'PB308_IDS_SHA256', ids_sha):
            self.assertEqual(panel.run(args), 1)
        report = json.loads(args.out.read_text())
        self.assertEqual(report['decisions'], {'4abc': 'FAIL'})
        self.assertEqual(report['exclusions']['4abc']['pb2_308'],
                         ['incomplete_reference', 'seq_ratio_ge_0_30'])
        self.assertEqual(report['comparisons']['pb2_308']['train_count'], 308)


if __name__ == '__main__':
    unittest.main()
