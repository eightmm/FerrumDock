"""Offline unit tests and live pinned PB2 tests for tools/fdprep_xrl.py (7XRL_FWK)."""
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_xrl as xrl

HAS_NUMPY = importlib.util.find_spec('numpy') is not None


class XrlOfflineTests(unittest.TestCase):
    def test_no_unpinned_inputs(self):
        with self.assertRaisesRegex(ValueError, 'unverified source'):
            xrl.prepare(b'', 'absent', None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'header'
            path.write_bytes(b'HEADER 7XRL\n')
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                xrl._pinned(path, xrl.HEADER)

    @unittest.skipUnless(HAS_NUMPY, 'numpy required')
    def test_kabsch_exact_proper_rotation(self):
        import numpy as np
        P = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, 1.5, 0.0], [1.5, 1.5, 1.5]])
        # 90-deg rotation around Z + translation
        R_true = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        t_true = np.array([3.0, -2.0, 5.0])
        Q = P @ R_true.T + t_true
        R, t, rms = xrl._kabsch(P, Q)
        self.assertLess(rms, 1e-12)
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=9)
        self.assertTrue(np.allclose(P @ R.T + t, Q, atol=1e-9))

    def test_restore_keeps_co_and_k_and_charge_domain(self):
        n21 = 'HETATM    1  N21 B12 B 301      14.500   5.400  42.300  1.00 13.00    -0.200 NA\n'
        co = 'HETATM13344 CO   B12 B 301      14.527   3.575  42.309  1.00 13.69      L   Co2+'
        k = 'HETATM13342  K     K A 603      14.714  -7.613  35.911  1.00 12.82      I    K1+'
        full_atoms = {13345: 'HETATM13345  N21 B12 B 301      14.500   5.400  42.300  1.00 13.00      L    N  '}
        bonds, meta = {}, {1: (0, 0)}
        out, k_exp = xrl.restore(n21, bonds, meta, {13344: co}, [(13344, 13345)], {13342: k}, full_atoms)
        self.assertIn(f'REMARK FerrumDock charge-domain {xrl.DOMAIN}', out.splitlines())
        self.assertEqual(meta[2], (2, 0))
        self.assertEqual(meta[3], (1, 0))
        self.assertEqual(bonds, {(1, 2): ('single', False)})
        self.assertEqual(len(k_exp), 1)
        self.assertEqual(k_exp[0]['element'], 'K')
        atoms = xrl._atoms(out)
        self.assertEqual(atoms[2][77:].strip(), 'Co')
        self.assertEqual(float(atoms[2][70:76]), 0.0)
        self.assertEqual(atoms[3][77:].strip(), 'K')
        self.assertEqual(float(atoms[3][70:76]), 1.0)

    def test_verify_header_rejects_missing_remark470(self):
        with self.assertRaisesRegex(ValueError, 'missing header record'):
            xrl._verify_header(['HEADER 7XRL'], {})


class XrlLiveTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('FDPREP_XRL_ROOT'), 'pinned PB2 and chemistry environment required')
    def test_live_7xrl_full_pipeline_and_negative_controls(self):
        from meeko import chemtempgen
        from meeko_receptor import convert
        import fdprep_cli as cli

        root = Path(os.environ['FDPREP_XRL_ROOT'])
        binary = os.environ['FDPREP_BINARY']
        raw = (root / 'source/inputs/7XRL_FWK/7XRL_FWK_protein.pdb').read_bytes()
        header = root / 'research09/7XRL.pdb'
        ccd = root / 'gap09/resources'
        xrl.pi.load_backend()

        # Tampered source hash and strict unmodified ion02 rejection must fail closed
        with self.assertRaisesRegex(ValueError, 'unverified source'):
            xrl.prepare(raw + b'\n', header, ccd)
        with self.assertRaisesRegex(ValueError, 'embedded metal'):
            cli._ions(raw, True)

        full, view, extra_tpl, co_atoms, co_pairs, k_ions, b12_orders, rec = xrl.prepare(raw, header, ccd)
        full_atoms = xrl._atoms(full.decode('ascii'))
        self.assertEqual(len(full_atoms), 13543)
        self.assertEqual(len(rec['tail_transfer']['atoms']), 10)
        self.assertEqual(len(rec['lys_e135_refit']['moved_atoms']), 5)
        self.assertGreater(rec['lys_e135_refit']['refit_nz_o5_A'], 2.9)

        def local(component, **kwargs):
            return str(ccd / 'ccd' / f'{component}.cif')

        with patch.object(chemtempgen, 'fetch_from_pdb', local):
            text, bonds, parents, meta, info = convert(view, extra_templates=extra_tpl, variants={})
        self.assertFalse(info['omitted_residues'])
        text, k_exp = xrl.restore(text, bonds, meta, co_atoms, co_pairs, k_ions, full_atoms)
        sm, unassigned = cli.heavy_atom_map(full, text, meta)
        self.assertEqual(len(sm), 13543)
        self.assertFalse(unassigned)

        xrl.validate(full, text, sm, bonds, meta, parents, b12_orders, rec)
        self.assertEqual(len(rec['charge_differences']), 122)  # 100 ARG + 22 HIS

        # Native inspect-prepared + Vina direct smoke + AD4 rejection
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            opts = f'pb2-308-ion02 fdprep-v2 charge-domain={xrl.DOMAIN} xrl_model={xrl.POLICY}'
            cli.emit(stage, 'receptor', 'receptor', text, opts, parents, bonds, meta)
            proc = subprocess.run([binary, 'inspect-prepared', str(stage / 'receptor.fdmol')],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn(f'AD4 charge domain rejected:', proc.stdout)
            self.assertIn(xrl.DOMAIN, proc.stdout)

            lig = Path(__file__).resolve().parents[2] / 'fixtures/two_torsion_ligand.fdmol'
            vina_p = subprocess.run([binary, 'score-complex', '--receptor', str(stage / 'receptor.fdmol'),
                                     '--ligand', str(lig), '--scoring', 'vina'],
                                    capture_output=True, text=True)
            self.assertEqual(vina_p.returncode, 0, vina_p.stderr)
            ad4_p = subprocess.run([binary, 'score-complex', '--receptor', str(stage / 'receptor.fdmol'),
                                    '--ligand', str(lig), '--scoring', 'ad4'],
                                   capture_output=True, text=True)
            self.assertNotEqual(ad4_p.returncode, 0)
            self.assertIn(xrl.DOMAIN, ad4_p.stderr)

        # Negative controls on validate()
        # 1. Tampered Co formal charge (caught by source charge-conflict check)
        bad_meta = dict(meta)
        bad_meta[sm[13344]] = (0, 0)
        with self.assertRaisesRegex(ValueError, 'unexpected charge conflict'):
            xrl.validate(full, text, sm, bonds, bad_meta, parents, b12_orders, rec)

        # 1b. Tampered B12 N23 formal charge (caught by B12 formal charge check)
        bad_meta_n23 = dict(meta)
        bad_meta_n23[sm[13347]] = (0, 0)
        with self.assertRaisesRegex(ValueError, 'formal charge'):
            xrl.validate(full, text, sm, bonds, bad_meta_n23, parents, b12_orders, rec)

        # 2. Spurious covalent bond between LYS E135 NZ and B12 E301 O5
        bad_bonds = dict(bonds)
        bad_bonds[tuple(sorted((sm[11554], sm[13512])))] = ('single', False)
        with self.assertRaisesRegex(ValueError, 'B12 E301 heavy bond graph mismatch'):
            xrl.validate(full, text, sm, bad_bonds, meta, parents, b12_orders, rec)

        # 3. Spurious covalent axial Co-N3B bond
        bad_bonds2 = dict(bonds)
        bad_bonds2[tuple(sorted((sm[13344], sm[13427])))] = ('single', False)
        with self.assertRaisesRegex(ValueError, 'B12 B301 heavy bond graph mismatch'):
            xrl.validate(full, text, sm, bad_bonds2, meta, parents, b12_orders, rec)

        # 4. Dropped charge-domain remark
        no_remark = '\n'.join(l for l in text.splitlines() if xrl.DOMAIN not in l) + '\n'
        with self.assertRaisesRegex(ValueError, 'missing charge-domain remark'):
            xrl.validate(full, no_remark, sm, bonds, meta, parents, b12_orders, rec)

        # 5. Swapped B12 CO label must fail closed
        out_atoms = xrl._atoms(text)
        co_line = out_atoms[sm[13344]]
        swapped = text.replace(co_line, co_line[:12] + ' N21' + co_line[16:], 1)
        self.assertNotEqual(swapped, text)
        with self.assertRaisesRegex(ValueError, 'B12 B301 identity mismatch'):
            xrl.validate(full, swapped, sm, bonds, meta, parents, b12_orders, rec)


if __name__ == '__main__':
    unittest.main()
