"""Offline and live pinned tests for tools/fdprep_wkl.py (7WKL_CAQ)."""
from importlib.util import find_spec
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_wkl as wkl

HAS_NUMPY = find_spec('numpy') is not None


class WklOfflineTests(unittest.TestCase):
    def test_rejects_unpinned_source_and_branch(self):
        with self.assertRaisesRegex(ValueError, 'source identity mismatch'):
            wkl.prepare(b'ATOM\n', 'missing', 'B')
        with self.assertRaisesRegex(ValueError, 'source must be bytes'):
            wkl.prepare('not-bytes', 'missing', 'B')
        with patch.object(wkl, 'SOURCE', wkl.hashlib.sha256(b'dummy').hexdigest()):
            with self.assertRaisesRegex(ValueError, 'unsupported donor chain'):
                wkl.prepare(b'dummy', 'missing', 'A')
            with tempfile.TemporaryDirectory() as tmp:
                hdr = Path(tmp) / 'hdr.pdb'
                hdr.write_bytes(b'HEADER 7WKL\n')
                with self.assertRaisesRegex(ValueError, 'header identity mismatch'):
                    wkl.prepare(b'dummy', hdr, 'B')

    def test_verify_header_guards(self):
        good = (
            'HEADER    TEST                                    01-JAN-26   7WKL              \n'
            'REMARK 500   NZ   LYS A   109     OD2  ASP A   113              1.38            \n'
        ).encode('ascii')
        with patch.object(wkl, 'HEADER', wkl.hashlib.sha256(good).hexdigest()):
            wkl._verify_header(good)
        bad_link = good + b'LINK         NZ  LYS A 109                OD2 ASP A 113     1555   1555  1.38  \n'
        with patch.object(wkl, 'HEADER', wkl.hashlib.sha256(bad_link).hexdigest()):
            with self.assertRaisesRegex(ValueError, 'unexpected LINK'):
                wkl._verify_header(bad_link)
        no_rem = b'HEADER    TEST                                    01-JAN-26   7WKL              \n'
        with patch.object(wkl, 'HEADER', wkl.hashlib.sha256(no_rem).hexdigest()):
            with self.assertRaisesRegex(ValueError, 'missing REMARK 500'):
                wkl._verify_header(no_rem)

    @unittest.skipUnless(HAS_NUMPY, 'numpy required')
    def test_internal_geometry_helpers_and_kabsch(self):
        import numpy as np
        a = np.array([0.0, 0.0, 0.0])
        b = np.array([1.5, 0.0, 0.0])
        c = np.array([2.0, 1.4, 0.0])
        d = wkl._place(a, b, c, 1.52, 111.0, 180.0)
        self.assertAlmostEqual(wkl._dist(c, d), 1.52, places=6)
        self.assertAlmostEqual(wkl._angle(b, c, d), 111.0, places=4)
        self.assertAlmostEqual(abs(wkl._dihedral(a, b, c, d)), 180.0, places=4)
        rms, mx = wkl._kabsch_rms(np.array([a, b, c, d]) + 5.0, np.array([a, b, c, d]))
        self.assertLess(rms, 1e-10)
        self.assertLess(mx, 1e-10)

    @unittest.skipUnless(HAS_NUMPY, 'numpy required')
    def test_format_updated_line_preserves_columns(self):
        line = 'ATOM    849  NZ  LYS A 109      10.123  20.456  30.789  1.00 51.70           N1+\n'
        updated = wkl._format_updated_line(line, [1.234, -2.345, 3.456])
        self.assertEqual(len(updated), len(line))
        self.assertEqual(updated[:30], line[:30])
        self.assertEqual(updated[30:54], '   1.234  -2.345   3.456')
        self.assertEqual(updated[54:66], '  0.00  0.00')
        self.assertEqual(updated[66:], line[66:])


class WklLiveTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('FDPREP_STRUCT_ROOT') and os.getenv('FDPREP_BINARY'),
                         'live PB2 dataset and ferrumdock binary required')
    def test_live_all_donors_and_negative_controls(self):
        import meeko_offline as pi
        from meeko import chemtempgen
        from meeko_receptor import convert
        from fdprep_policy import filter_pdb
        from fdprep_cli import emit, heavy_atom_map, ligand as prep_ligand
        import fdprep_residues

        root = Path(os.environ['FDPREP_STRUCT_ROOT'])
        binary = os.environ['FDPREP_BINARY']
        raw = (root / 'source/inputs/7WKL_CAQ/7WKL_CAQ_protein.pdb').read_bytes()
        hdr = root / 'research09/7WKL.pdb'
        ccd = root / 'gap09/resources'
        pi.load_backend()

        def local_ccd(component, **kwargs):
            p = ccd / 'ccd' / f'{component}.cif'
            return str(p if p.exists() else root / 'resources/ccd' / f'{component}.cif')

        # Strict unmodified negative control must fail in Meeko.
        sel_raw, _ = filter_pdb(raw, 'biological')
        with patch.object(chemtempgen, 'fetch_from_pdb', local_ccd):
            with self.assertRaisesRegex(ValueError, 'meeko receptor parse failed'):
                convert(sel_raw)

        # Tampered source rejected before modeling.
        with self.assertRaisesRegex(ValueError, 'source identity mismatch'):
            wkl.prepare(raw + b'\n', hdr, 'B')

        for donor in wkl.BRANCHES:
            view, rec = wkl.prepare(raw, hdr, donor)
            self.assertEqual(rec['untouched_observed_heavy_atoms'], 11040)
            self.assertEqual(len(rec['adjusted_atoms']), 4)
            self.assertGreater(rec['modeled_nz_od2_A'], 3.5)
            self.assertLess(rec['backbone_fit_rms_A'], 0.06)

            selected, rem = filter_pdb(view, 'biological')
            self.assertEqual(rem, [])
            with patch.object(chemtempgen, 'fetch_from_pdb', local_ccd):
                text, bonds, parents, meta, info = convert(selected)
            sm, unass = heavy_atom_map(selected, text, meta)
            self.assertEqual(unass, [])
            self.assertEqual(len(sm), 11044)
            wkl.validate(raw, selected, text, sm, bonds, meta, parents, rec)
            comp = fdprep_residues.reconcile(selected, selected)
            self.assertEqual(comp['repaired']['incomplete'], [])

            if donor == 'B':
                # Negative controls on validate().
                a109_nz = sm[rec['adjusted_atoms'][-1]['serial']]
                # 1) Spurious covalent bond LYS A109 NZ - ASP A113 OD2
                out_map = {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}
                od2_s = next(s for s, l in out_map.items() if l[17:27] == 'ASP A 113 ' and l[12:16].strip() == 'OD2')
                bad_bonds = {**bonds, tuple(sorted((a109_nz, od2_s))): ('single', False)}
                with self.assertRaisesRegex(ValueError, 'spurious bond'):
                    wkl.validate(raw, selected, text, sm, bad_bonds, meta, parents, rec)
                # 2) Wrong NZ formal charge
                bad_meta = {**meta, a109_nz: (0, 0)}
                with self.assertRaisesRegex(ValueError, 'NZ must be \\+1'):
                    wkl.validate(raw, selected, text, sm, bonds, bad_meta, parents, rec)
                # 3) Moved untouched heavy atom
                untouched_s = next(s for s in sm if s not in {a['serial'] for a in rec['adjusted_atoms']})
                exp_s = sm[untouched_s]
                old_line = out_map[exp_s]
                x_shift = float(old_line[30:38]) + 0.5
                tampered_text = text.replace(old_line, old_line[:30] + f'{x_shift:8.3f}' + old_line[38:], 1)
                with self.assertRaisesRegex(ValueError, 'untouched observed atom'):
                    wkl.validate(raw, selected, tampered_text, sm, bonds, meta, parents, rec)
                # 4) Swapped atom label on LYS A109 NZ
                nz_line = out_map[a109_nz]
                swapped_text = text.replace(nz_line, nz_line[:12] + ' CE ' + nz_line[16:], 1)
                with self.assertRaisesRegex(ValueError, 'atom label mismatch'):
                    wkl.validate(raw, selected, swapped_text, sm, bonds, meta, parents, rec)

                # Native inspect-prepared + Vina direct smoke.
                with tempfile.TemporaryDirectory() as tmp:
                    stage = Path(tmp)
                    emit(stage, 'receptor', 'receptor', text, f'fdprep-v2 wkl={donor}', parents, bonds, meta)
                    p1 = subprocess.run([binary, 'inspect-prepared', str(stage / 'receptor.fdmol')],
                                        capture_output=True, text=True)
                    self.assertEqual(p1.returncode, 0, p1.stderr)
                    lig_dir = stage / 'lig'
                    lig_dir.mkdir()
                    prep_ligand((root / 'source/inputs/7WKL_CAQ/7WKL_CAQ_ligand_start_conf.sdf').read_bytes(),
                                'sdf', lig_dir, 'ligand')
                    p2 = subprocess.run([binary, 'score-complex', '--scoring', 'vina',
                                         '--receptor', str(stage / 'receptor.fdmol'),
                                         '--ligand', str(lig_dir / 'ligand.fdmol')],
                                        capture_output=True, text=True)
                    self.assertEqual(p2.returncode, 0, p2.stderr)


if __name__ == '__main__':
    unittest.main()
