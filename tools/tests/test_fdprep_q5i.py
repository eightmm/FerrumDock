"""Offline unit tests and env-gated live integration tests for tools/fdprep_q5i.py."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_q5i as q5i
import fdprep_cli as cli

HAS_NUMPY_SCIPY = (
    importlib.util.find_spec('numpy') is not None
    and importlib.util.find_spec('scipy') is not None
)


class Q5iOfflineTests(unittest.TestCase):
    def test_rejects_unverified_source_branch_and_header(self):
        with self.assertRaisesRegex(ValueError, 'unverified source or branch'):
            q5i.prepare(b'HEADER 7Q5I\n', 'missing-header', 'disulfide', Path('.'))
        with self.assertRaisesRegex(ValueError, 'unverified source or branch'):
            q5i.prepare(b'HEADER 7Q5I\n', 'missing-header', 'guess', Path('.'))
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'bad.cif'
            bad.write_bytes(b'data_7Q5I\n')
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                q5i._pinned(bad, q5i.HEADER)

    def test_branches_explicitly_expose_both_disulfide_and_thiol(self):
        self.assertEqual(q5i.BRANCHES, ('disulfide', 'thiol'))

    @unittest.skipUnless(HAS_NUMPY_SCIPY, 'numpy and scipy required')
    def test_zero_occ_hydroxyl_resolver_refuses_to_move_positive_occ_h(self):
        raw_occ1 = (
            'ATOM      1  CB  SER A   1       0.000   0.000   0.000  1.00 20.00           C  \n'
            'ATOM      2  OG  SER A   1       1.430   0.000   0.000  1.00 20.00           O  \n'
            'ATOM      3  HG  SER A   1       1.760   0.900   0.000  1.00 20.00           H  \n'
            'ATOM      4  N   ALA A   2       1.760   3.000   0.000  1.00 20.00           N  \n'
            'ATOM      5  H   ALA A   2       1.760   2.000   0.000  1.00 20.00           H  \n'
        ).encode('ascii')
        raw_occ0 = raw_occ1.replace(b' 1.00 20.00           H  \nATOM      4', b' 0.00 20.00           H  \nATOM      4')
        pdbqt = (
            'ATOM      1  CB  SER A   1       0.000   0.000   0.000  1.00  0.00    +0.100 C \n'
            'ATOM      2  OG  SER A   1       1.430   0.000   0.000  1.00  0.00    -0.400 OA\n'
            'ATOM      3  HG  SER A   1       1.760   0.900   0.000  1.00  0.00    +0.200 HD\n'
            'ATOM      4  N   ALA A   2       1.760   3.000   0.000  1.00  0.00    -0.300 N \n'
            'ATOM      5  H   ALA A   2       1.760   2.000   0.000  1.00  0.00    +0.160 HD\n'
        )
        bonds = {(1, 2): ('single', False), (2, 3): ('single', False), (4, 5): ('single', False)}
        parents = {3: 2, 5: 4}

        # Positive-occupancy HG (occ=1.00) must NOT be moved!
        with self.assertRaisesRegex(ValueError, 'positive-occupancy polar H clash'):
            q5i.resolve_zero_occ_hydroxyls(pdbqt, bonds, parents, raw_occ1, {})

        # Zero-occupancy HG (occ=0.00) rotates cleanly and clears the clash.
        rec = {}
        fixed = q5i.resolve_zero_occ_hydroxyls(pdbqt, bonds, parents, raw_occ0, rec)
        self.assertEqual(len(rec['zero_occ_oh_moves']), 1)
        self.assertEqual(rec['zero_occ_oh_moves'][0]['source_occupancy'], 0.0)
        self.assertGreaterEqual(rec['min_non_geminal_polar_H_H_A'], 1.60)
        self.assertIn('ATOM      3  HG', fixed)

    def test_validate_rejects_unverified_raw_source(self):
        with self.assertRaisesRegex(ValueError, 'raw source identity'):
            q5i.validate(b'WRONG', '', {}, {}, {}, {}, {}, {'branch': 'disulfide'})


class Q5iLiveTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('FDPREP_Q5I_ROOT'), 'pinned PB2 7Q5I and chemistry environment required')
    def test_live_both_branches_and_negative_controls(self):
        root = Path(os.environ['FDPREP_Q5I_ROOT'])
        raw = (root / 'source/inputs/7Q5I_I0F/7Q5I_I0F_protein.pdb').read_bytes()
        header = root / 'research09/7Q5I.cif'
        ccd = root / 'resources'
        binary = Path(os.environ.get('FDPREP_BINARY', 'target/release/ferrumdock'))
        fixture_lig = Path(__file__).resolve().parents[2] / 'fixtures/pdb_complexes/3ptb/ligand.fdmol'

        q5i.pi.load_backend()
        import fdprep_policy as pol
        import fdprep_residues as res_mod
        from meeko import chemtempgen
        from meeko_receptor import convert

        # Negative control 1: wrong header and invalid branch fail closed.
        with tempfile.TemporaryDirectory() as tmp:
            bad_hdr = Path(tmp) / 'bad.cif'
            bad_hdr.write_bytes(header.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                q5i.prepare(raw, bad_hdr, 'disulfide', ccd)
        with self.assertRaisesRegex(ValueError, 'unverified source or branch'):
            q5i.prepare(raw, header, 'auto', ccd)

        # Negative control 2: unmodified strict convert on raw 7Q5I still fails on BME linking fragment.
        def local(comp, **kwargs):
            return str(ccd / 'ccd' / f'{comp}.cif')

        with patch.object(chemtempgen, 'fetch_from_pdb', local):
            with self.assertRaisesRegex(ValueError, 'BME'):
                convert(raw)

        # Live end-to-end verification for BOTH explicit branches ('disulfide' and 'thiol').
        branch_hashes = {}
        for branch in q5i.BRANCHES:
            view, extra_templates, scoped, variants, bme_lines, ccd_graphs, rec = q5i.prepare(raw, header, branch, ccd)
            with patch.object(chemtempgen, 'fetch_from_pdb', local):
                text, bonds, parents, metadata, info = convert(
                    view, variants=variants, extra_templates=extra_templates, scoped_padders=scoped,
                )
            if branch == 'thiol':
                text, added_h, added_r = q5i.restore_thiol(text, bonds, parents, metadata, bme_lines, ccd_graphs, rec)
                self.assertEqual((added_h, added_r), (4, 1))
                info['heavy_atoms'] += added_h
                info['residues'] += added_r
            text = q5i.resolve_zero_occ_hydroxyls(text, bonds, parents, raw, rec)
            sm, _ = cli.heavy_atom_map(raw, text, metadata)
            self.assertFalse(info['omitted_residues'])
            self.assertEqual(len(sm), 6603)
            q5i.validate(raw, text, sm, bonds, metadata, parents, ccd_graphs, rec)
            self.assertFalse(res_mod.reconcile(raw, raw)['repaired']['incomplete'])
            self.assertGreaterEqual(rec['min_non_geminal_polar_H_H_A'], 1.60)
            branch_hashes[branch] = q5i.pi.sha256(text.encode('ascii'))

            with tempfile.TemporaryDirectory() as tmp:
                stage = Path(tmp)
                options = f'fdprep-v2 preset=biological q5i_model={q5i.POLICY}:{branch}'
                cli.emit(stage, 'receptor', 'receptor', text, options, parents, bonds, metadata)
                insp = subprocess.run([str(binary), 'inspect-prepared', str(stage / 'receptor.fdmol')],
                                      capture_output=True, text=True)
                self.assertEqual(insp.returncode, 0, insp.stderr)
                vina = subprocess.run(
                    [str(binary), 'score-complex', '--receptor', str(stage / 'receptor.fdmol'),
                     '--ligand', str(fixture_lig), '--mode', 'direct', '--backend', 'cpu', '--scoring', 'vina'],
                    capture_output=True, text=True,
                )
                self.assertEqual(vina.returncode, 0, vina.stderr)

            # Negative controls on validate() per branch:
            sg_out, s2_out = rec['cys783_bme905_audit']['exported_serials']
            ss_edge = tuple(sorted((sg_out, s2_out)))
            bad_bonds = dict(bonds)
            if branch == 'disulfide':
                del bad_bonds[ss_edge]
                with self.assertRaisesRegex(ValueError, 'disulfide branch'):
                    q5i.validate(raw, text, sm, bad_bonds, metadata, parents, ccd_graphs, rec)
            else:
                bad_bonds[ss_edge] = ('single', False)
                with self.assertRaisesRegex(ValueError, 'thiol branch must have ZERO covalent bond'):
                    q5i.validate(raw, text, sm, bad_bonds, metadata, parents, ccd_graphs, rec)

            # Corrupting LLP A680 formal charge must fail closed.
            bad_meta = dict(metadata)
            llp_p = sm[10577]
            bad_meta[llp_p] = (1, 0)
            with self.assertRaisesRegex(ValueError, 'LLP A680 formal charge'):
                q5i.validate(raw, text, sm, bonds, bad_meta, parents, ccd_graphs, rec)

        self.assertNotEqual(branch_hashes['disulfide'], branch_hashes['thiol'])


if __name__ == '__main__':
    unittest.main()
