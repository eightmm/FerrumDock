import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "empirical_scoring/leakage_audit.py"
sys.path.insert(0, str(SCRIPT.parent))
try:
    import leakage_audit as audit
    import independent_panel as panel
finally:
    sys.path.pop(0)


def target(tid, seq, smiles="CC", scaffold=""):
    return {"target_id": tid, "pdb": audit.pdb_code(tid), "chains": {"A": seq},
            "smiles": smiles, "scaffold": scaffold}


def pb308_fixture(manifest, prefix='1', residue='ALA', smiles='CC'):
    rows = []
    for i in range(308):
        tid = f'{prefix}{i:03d}_AAA'
        folder = manifest.parent / tid
        folder.mkdir()
        row = dict(target_id=tid, ligand_identity_match=i >= 5)
        for name, text in [('ligand', f'REMARK SMILES {smiles}\n'),
                           ('receptor', f'ATOM      1  CA  {residue} A   1\n')]:
            path = folder / (name + '.pdbqt')
            path.write_text(text)
            row[name + '_pdbqt'] = str(path)
            row[name + '_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(row)
    doc = dict(schema_version='pb2-308-prepared-manifest-v1', roster_count=308,
               targets=rows, identity_mismatch_targets=[r['target_id'] for r in rows[:5]],
               targets_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True,
                                                       separators=(',', ':')).encode()).hexdigest())
    manifest.write_text(json.dumps(doc))
    ids = '\n'.join(row['target_id'] for row in rows).encode()
    return doc, hashlib.sha256(ids).hexdigest()


class IndependentPanelTests(unittest.TestCase):
    def setUp(self):
        self.dev = [target('1abc', 'A' * 10, 'CC', 'ring')]
        self.held = [target('2abc', 'G' * 10, 'CN')]
        self.pb = [target('3abc', 'C' * 10, 'CO')]
        self.clean = target('4abc', 'W' * 10, 'CF')

    def check(self, rows):
        return panel._compare('External 1', rows, self.dev, self.held, self.pb)

    def test_whole_roster_gate_retains_all_reasons_and_pairs(self):
        self.assertTrue(self.check([self.clean])['passed'])
        rows = [self.clean, target('1ABC_X', 'AAAWGGGWWW', 'CO', 'ring'),
                target('5abc', 'WWWWWWWWWW', 'CN')]
        report = self.check(rows)
        self.assertFalse(report['passed'])
        self.assertEqual(report['roster_count'], 3)
        self.assertEqual(report['decisions'], {'1ABC_X': 'FAIL', '4abc': 'PASS', '5abc': 'FAIL'})
        self.assertEqual(report['target_ids'], ['1ABC_X', '4abc', '5abc'])
        self.assertEqual(report['exclusions'], {
            '1ABC_X': {
                'panel_v2_dev': ['exact_pdb_overlap', 'same_murcko_scaffold', 'seq_ratio_ge_0_30'],
                'panel_v2_held_out': ['seq_ratio_ge_0_30'],
                'pb2_308': ['exact_smiles_overlap'],
            },
            '5abc': {'panel_v2_held_out': ['exact_smiles_overlap']},
        })
        for comparison in report['comparisons'].values():
            self.assertEqual(len(comparison['pairs']), 3)
        self.assertEqual(report, self.check(rows[::-1]))

    def test_missing_evidence_blocks_either_side(self):
        missing = target('5abc', 'WX', '')
        missing['ligand_error'] = 'unresolved_ligand_identity'
        report = self.check([self.clean, missing])
        self.assertFalse(report['passed'])
        self.assertEqual(report['exclusions']['5abc']['pb2_308'],
                         ['unresolved_ligand_identity', 'unknown_residue'])
        self.pb.append(missing)
        report = self.check([self.clean])
        self.assertFalse(report['passed'])
        self.assertEqual(report['exclusions']['4abc'], {'pb2_308': ['incomplete_reference']})
        self.assertEqual(report['decisions']['4abc'], 'BLOCKED')
        self.assertEqual(self.check(self.dev)['decisions']['1abc'], 'FAIL')
        self.assertEqual(report['comparisons']['pb2_308']['missing_train'],
                         {'5abc': ['unresolved_ligand_identity', 'unknown_residue']})
        self.held.clear()
        with self.assertRaisesRegex(ValueError, 'empty'):
            self.check([self.clean])

    def test_requires_named_fresh_external_roster(self):
        for name, fresh in [('', True), ('  ', True), ('PB2-308', True), ('Panel v2', True),
                            ('External', False), ('External', 1), ('External', None)]:
            with self.assertRaisesRegex(ValueError, 'fresh named'):
                panel.external_name({'name': name, 'fresh': fresh})
        with self.assertRaisesRegex(ValueError, 'full PB2'):
            audit.load_pb308({'targets': []})
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.check([self.clean, self.clean])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            panel.unique_keys([('targets', []), ('targets', [])])

    def test_file_preflight_preserves_frozen_pb_exclusions_and_rejects_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = Namespace(external_manifest=root / 'external.json', external_targets=root,
                             panel_v2_targets=root, pb2_manifest=root / 'pb.json', out=root / 'out.json')

            def prepared(tid, residue, smiles):
                directory = root / tid
                directory.mkdir()
                files = {}
                for name, text in [('receptor.pdbqt', f'ATOM      1  CA  {residue} A   1\n'),
                                   ('ligand.pdbqt', f'REMARK SMILES {smiles}\n')]:
                    (directory / name).write_text(text)
                    files[name] = {'sha256': hashlib.sha256(text.encode()).hexdigest()}
                return dict(target_id=tid, files=files, ligand_identity_match=True)

            rows = [dict(prepared('1abc', 'ALA', 'CC'), split='dev'),
                    dict(prepared('2abc', 'GLY', 'CN'), split='held_out')]
            manifest = root / 'panel.json'
            manifest.write_text(json.dumps({'targets': {r['target_id']: r for r in rows}}))
            external = dict(name='External 1', fresh=True, targets=[prepared('4abc', 'TRP', 'CF')])
            args.external_manifest.write_text(json.dumps(external))
            doc, ids_sha = pb308_fixture(args.pb2_manifest, '3', 'CYS', 'CO')
            with patch.object(panel, 'PANEL', manifest), \
                    patch.object(panel, 'PANEL_SHA256', hashlib.sha256(manifest.read_bytes()).hexdigest()), \
                    patch.object(audit, 'PB308_IDS_SHA256', ids_sha), \
                    patch.object(audit, 'ligand_keys', side_effect=lambda smiles: (smiles, '', '')):
                self.assertEqual(panel.run(args), 1)
                report = json.loads(args.out.read_text())
                self.assertFalse(report['passed'])
                self.assertEqual(report['comparisons']['pb2_308']['train_count'], 308)
                self.assertEqual(sorted(report['comparisons']['pb2_308']['missing_train']),
                                 doc['identity_mismatch_targets'])
                self.assertEqual(report['exclusions'], {'4abc': {'pb2_308': ['incomplete_reference']}})
                (root / '4abc/ligand.pdbqt').write_text('changed')
                with self.assertRaisesRegex(ValueError, 'ligand.*digest'):
                    panel.run(args)
                external['targets'].append(dict(external['targets'][0], target_id='4ABC'))
                args.external_manifest.write_text(json.dumps(external))
                with self.assertRaisesRegex(ValueError, 'duplicate'):
                    panel.run(args)


class LeakageAuditTests(unittest.TestCase):
    def test_duplicate_target_cannot_inflate_clean_counts(self):
        row = target('1abc', 'AAAA')
        other = target('2abc', 'GGGG', 'CN')
        for a, b in [([row, row], [other]), ([row], [other, other])]:
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                audit.audit_pair(a, b, 'duplicate')

    def test_pb308_preserves_unresolved_identity_and_checks_input_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / 'prepared_manifest.json'
            doc, ids_sha = pb308_fixture(manifest)
            rows = doc['targets']
            with self.assertRaisesRegex(ValueError, 'frozen 308'):
                audit.load_pb2(manifest)
            ids_patch = patch.object(audit, 'PB308_IDS_SHA256', ids_sha)
            ids_patch.start()
            self.addCleanup(ids_patch.stop)
            with patch.object(audit, 'ligand_keys', return_value=('CC', '', '')):
                loaded = audit.load_pb2(manifest)
            report = audit.audit_pair([target('2abc', 'G', 'CO')], loaded, 'fixture')
            self.assertEqual((report['test_count'], report['clean_strict_count']), (308, 303))
            self.assertEqual(report['missing_test']['1000_AAA'], ['unresolved_ligand_identity'])
            Path(rows[6]['receptor_pdbqt']).write_text('changed')
            with self.assertRaisesRegex(ValueError, 'receptor.*digest'):
                audit.load_pb2(manifest)
            rows[0]['ligand_identity_match'] = True
            manifest.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, 'roster digest'):
                audit.load_pb2(manifest)

    def test_all_pairs_and_inclusive_thresholds(self):
        # Six shared 5-mers would crowd out the best match in a top-five search.
        train = [target(f"1aa{i}", "AAAAA" + "G" * 20) for i in range(6)]
        train.append(target("2abc", "AAAAGAAAAG"))
        test = [target("3abc", "A" * 10, "CO"), target("4abc", "AAA" + "C" * 7, "CN")]
        report = audit.audit_pair(train, test, "fixture")
        self.assertEqual(len(report["pairs"]), 14)
        self.assertEqual(report["seq_ratio_ge_0_50"][0]["best_train"], "2abc")
        self.assertEqual(report["seq_ratio_ge_0_50"][0]["identity"], 0.8)
        self.assertEqual(report["seq_ratio_ge_0_30"][1]["identity"], 0.3)
        self.assertEqual(report["clean_strict_ids"], [])

    def test_chain_coverage_and_alignment_backends(self):
        train = target("1abc", "GG")
        train["chains"]["B"] = "ACGT"
        seq = audit.compare_sequences(train, target("2abc", "AC"))
        self.assertEqual(seq["train_chain"], "B")
        self.assertEqual((seq["identity"], seq["train_coverage"], seq["test_coverage"]),
                         (0.5, 0.5, 1.0))
        for a, b, expected in [("AC", "CA", (1, 3, 1)), ("AC", "AG", (1, 2, 2)),
                               ("ACGT", "AC", (2, 4, 2))]:
            self.assertEqual(audit.alignment_counts(a, b), expected)
            with patch.object(audit, "PairwiseAligner", None):
                self.assertEqual(audit.alignment_counts.__wrapped__(a, b), expected)

    def test_exclusions_and_missing_evidence(self):
        train = [target("1abc", "AAA", "CC", "ring")]
        test = [target("1ABC_X", "GGG", "CN"), target("2abc", "GGG", "CC"),
                target("3abc", "GGG", "CO", "ring"), target("4abc", "GGG", "CN"),
                target("5abc", "GXG", "CN"), target("6abc", "GGG", ""),
                target("unknown", "GGG", "CN")]
        report = audit.audit_pair(train, test, "fixture")
        self.assertEqual(report["clean_strict_ids"], ["4abc"])
        self.assertEqual(report["clean_no_pdb_or_smiles_ids"], ["3abc", "4abc", "5abc"])
        self.assertEqual(report["missing_test"]["5abc"], ["unknown_residue"])
        self.assertEqual(report["missing_test"]["unknown"], ["pdb"])
        train[0]["chains"] = {}
        report = audit.audit_pair(train, test, "fixture")
        self.assertEqual(report["missing_train"], {"1abc": ["missing_receptor"]})
        self.assertFalse(report["clean_strict_ids"])
        self.assertIsNone(report["pairs"][0]["sequence"])
        with patch.object(audit, "Chem", None):
            self.assertEqual(audit.ligand_keys("CC"), ("", "", "rdkit_unavailable"))

    @unittest.skipIf(audit.Chem is None, "optional RDKit")
    def test_ligand_keys(self):
        self.assertEqual(audit.canon_and_scaffold("OCC"), ("CCO", ""))
        self.assertEqual(audit.canon_and_scaffold("Cc1ccccc1")[1],
                         audit.canon_and_scaffold("Oc1ccccc1")[1])
        with tempfile.TemporaryDirectory() as tmp:
            sdf = Path(tmp) / "ligand.sdf"
            with audit.Chem.SDWriter(str(sdf)) as writer:
                writer.write(audit.Chem.MolFromSmiles("OCC"))
            self.assertEqual(audit.ligand_keys("", sdf), ("CCO", "", ""))

    def test_cli_seed_and_manifest_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            panel = [{"target_id": tid, "split": split} for tid, split in
                     [("1abc", "dev"), ("2abc", "dev"), ("3abc", "held_out"),
                      ("4abc", "held_out")]]
            pb2 = [{"target_id": tid, "target_dir": str(root / tid), "prep_status": status}
                   for tid, status in [("5abc", "prepared"), ("6abc", "prepared"),
                                       ("7abc", "prep_failed")]]
            for tid in ("1abc", "2abc", "3abc", "5abc", "6abc"):
                directory = root / tid
                directory.mkdir()
                (directory / "receptor.pdbqt").write_text(
                    "ATOM      1  CA  ALA A   1\nATOM      2  N   ALA A   1\n"
                    "ATOM      3 ZN    ZN A   2\nATOM      4  CA  GLY B   1\n")
                (directory / "ligand.pdbqt").write_text("REMARK SMILES IDX 1 2\nREMARK SMILES CC\n")
            self.assertEqual(audit.receptor_chains(root / "1abc/receptor.pdbqt"),
                             {"A": "A", "B": "G"})
            output = root / "out.json"
            results = []
            for seed in ("1", "987"):
                (root / "panel.json").write_text(json.dumps({"seed": seed, "targets": panel}))
                (root / "pb2.json").write_text(json.dumps({"targets": pb2}))
                subprocess.run([sys.executable, str(SCRIPT), "--panel-v2-manifest", str(root / "panel.json"),
                                "--panel-v2-targets", str(root), "--pb2-manifest", str(root / "pb2.json"),
                                "--out", str(output)], check=True, capture_output=True,
                               env=dict(os.environ, PYTHONHASHSEED=seed))
                results.append(output.read_bytes())
                panel.reverse()
                pb2.reverse()
            self.assertEqual(*results)
            report = json.loads(results[0])
            self.assertEqual(report["pb2_count"], 2)
            self.assertEqual(report['pb2_strict_against_both'], {'count': 0, 'ids': []})
            held = report["dev_vs_held_out"]
            self.assertEqual(held["seq_ratio_ge_0_50"][0]["best_train"], "1abc")
            self.assertIn("missing_receptor", held["missing_test"]["4abc"])
            self.assertEqual(held["clean_strict_ids"], [])


if __name__ == "__main__":
    unittest.main()
