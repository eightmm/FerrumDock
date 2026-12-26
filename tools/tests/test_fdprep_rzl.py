"""Offline unit tests and live pinned PB2 tests for tools/fdprep_rzl.py (7RZL_NPO)."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_rzl as rzl

HAS_NUMPY = importlib.util.find_spec('numpy') is not None


class RzlOfflineTests(unittest.TestCase):
    def test_no_unpinned_inputs(self):
        with self.assertRaisesRegex(ValueError, 'unverified source'):
            rzl.prepare(b'', b'', 'absent', 'od-rot', None)
        with patch.object(rzl.pi, 'sha256', return_value=rzl.SOURCE):
            with self.assertRaisesRegex(ValueError, 'unsupported branch'):
                rzl.prepare(b'', b'', 'absent', 'invalid', None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'header'
            path.write_bytes(b'HEADER 7RZL\n')
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                rzl._pinned(path, rzl.HEADER)

    @unittest.skipUnless(HAS_NUMPY, 'numpy required')
    def test_rotate_preserves_distance_and_angle(self):
        import numpy as np
        cb = np.array([0.0, 0.0, 0.0])
        sg = np.array([1.77, 0.0, 0.0])
        od = np.array([1.77 + 1.52 * 0.275, 1.52 * 0.961, 0.0])
        rot = rzl._rotate(od, sg, sg - cb, 145.0)
        self.assertAlmostEqual(float(np.linalg.norm(rot - sg)), float(np.linalg.norm(od - sg)), places=6)
        self.assertAlmostEqual(rzl._angle_deg(cb, sg, rot), rzl._angle_deg(cb, sg, od), places=6)

    def test_verify_header_rejects_missing_evidence(self):
        with self.assertRaisesRegex(ValueError, 'missing header evidence'):
            rzl._verify_header(['HEADER 7RZL'], {})


class RzlLiveTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('FDPREP_RZL_ROOT'), 'pinned PB2 and chemistry environment required')
    def test_live_7rzl_both_branches_and_negative_controls(self):
        from meeko import chemtempgen
        from meeko_receptor import convert
        from fdprep_policy import filter_pdb
        import fdprep_cli as cli

        root = Path(os.environ['FDPREP_RZL_ROOT'])
        binary = os.environ['FDPREP_BINARY']
        raw = (root / 'source/inputs/7RZL_NPO/7RZL_NPO_protein.pdb').read_bytes()
        header = root / 'research09/7RZL.pdb'
        ccd = root / 'resources'
        rzl.pi.load_backend()

        selected, removed = filter_pdb(raw, 'biological')
        self.assertEqual(len(removed), 2)
        self.assertTrue(all(r['name'] == 'EDO' for r in removed))

        # Negative controls: tampered hash, unsupported branch, and strict unmodified raw convert fail closed
        with self.assertRaisesRegex(ValueError, 'unverified source'):
            rzl.prepare(raw + b'\n', selected, header, 'od-rot', ccd)
        with self.assertRaisesRegex(ValueError, 'unsupported branch'):
            rzl.prepare(raw, selected, header, 'bad-branch', ccd)
        with patch.object(chemtempgen, 'fetch_from_pdb', lambda c, **kw: str(ccd / 'ccd' / f'{c}.cif')):
            with self.assertRaises(ValueError):
                convert(raw)

        lig = Path(__file__).resolve().parents[2] / 'fixtures/two_torsion_ligand.fdmol'
        for branch in rzl.BRANCHES:
            working, view, tpls, rec = rzl.prepare(raw, selected, header, branch, ccd)
            # Untouched raw source must differ from modeled working copy by exact moved atom count
            self.assertNotEqual(working, selected)
            expected_moved = 1 if branch == 'od-rot' else 2
            self.assertEqual(len(rec['clash_remediation']['moved_atoms']), expected_moved)
            self.assertEqual(len(rec['zero_occupancy_residues']), 1)
            self.assertEqual(rec['zero_occupancy_residues'][0]['residue'], 'MSE B 74')
            self.assertEqual(len(rec['zero_occupancy_residues'][0]['atoms']), 8)

            text, bonds, parents, meta = rzl.convert_with_se(view, tpls)
            sm, unassigned = cli.heavy_atom_map(working, text, meta)
            self.assertEqual(len(sm), 3622)
            self.assertFalse(unassigned)

            rzl.validate(working, text, sm, bonds, meta, parents, rec)
            self.assertGreaterEqual(rec['clash_remediation']['min_site_polar_h_A'], rzl.MIN_SITE_H_CLEARANCE)

            with tempfile.TemporaryDirectory() as tmp:
                stage = Path(tmp)
                opts = f'fdprep-v2 charge-domain={rzl.DOMAIN} rzl_model={rzl.POLICY} branch={branch}'
                cli.emit(stage, 'receptor', 'receptor', text, opts, parents, bonds, meta)
                proc = subprocess.run([binary, 'inspect-prepared', str(stage / 'receptor.fdmol')],
                                      capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn('AD4 charge domain rejected:', proc.stdout)
                self.assertIn(rzl.DOMAIN, proc.stdout)

                vina_p = subprocess.run([binary, 'score-complex', '--receptor', str(stage / 'receptor.fdmol'),
                                         '--ligand', str(lig), '--scoring', 'vina'],
                                        capture_output=True, text=True)
                self.assertEqual(vina_p.returncode, 0, vina_p.stderr)
                ad4_p = subprocess.run([binary, 'score-complex', '--receptor', str(stage / 'receptor.fdmol'),
                                        '--ligand', str(lig), '--scoring', 'ad4'],
                                       capture_output=True, text=True)
                self.assertNotEqual(ad4_p.returncode, 0)
                self.assertIn(rzl.DOMAIN, ad4_p.stderr)

            # Negative controls on validate() (run on od-rot)
            if branch == 'od-rot':
                se_src = next(i for i, l in rzl._atoms(working.decode('ascii')).items()
                              if l[17:20] == 'MSE' and l[21] == 'A' and int(l[22:26]) == 1 and l[12:16].strip() == 'SE')
                bad_meta = dict(meta)
                bad_meta[sm[se_src]] = (1, 0)
                with self.assertRaisesRegex(ValueError, 'MSE A1 SE charge/H state'):
                    rzl.validate(working, text, sm, bonds, bad_meta, parents, rec)

                no_remark = '\n'.join(l for l in text.splitlines() if rzl.DOMAIN not in l) + '\n'
                with self.assertRaisesRegex(ValueError, 'missing charge-domain remark'):
                    rzl.validate(working, no_remark, sm, bonds, meta, parents, rec)

                out_atoms = rzl._atoms(text)
                se_line = out_atoms[sm[se_src]]
                swapped = text.replace(se_line, se_line[:12] + ' CG ' + se_line[16:], 1)
                with self.assertRaisesRegex(ValueError, 'MSE A1 identity mismatch'):
                    rzl.validate(working, swapped, sm, bonds, meta, parents, rec)

                aliased = text.replace(se_line, se_line[:77] + 'S ', 1)
                with self.assertRaisesRegex(ValueError, 'MSE A1 SE type mismatch'):
                    rzl.validate(working, aliased, sm, bonds, meta, parents, rec)

                bad_bonds = dict(bonds)
                lys_nz = next(i for i, l in rzl._atoms(working.decode('ascii')).items()
                              if l[21] == 'B' and int(l[22:26]) == 65 and l[12:16].strip() == 'NZ')
                csx_od = next(i for i, l in rzl._atoms(working.decode('ascii')).items()
                              if l[21] == 'B' and int(l[22:26]) == 177 and l[12:16].strip() == 'OD')
                bad_bonds[tuple(sorted((sm[lys_nz], sm[csx_od])))] = ('single', False)
                with self.assertRaisesRegex(ValueError, 'spurious covalent bond between LYS B65 and CSX B177'):
                    rzl.validate(working, text, sm, bad_bonds, meta, parents, rec)


if __name__ == '__main__':
    unittest.main()
