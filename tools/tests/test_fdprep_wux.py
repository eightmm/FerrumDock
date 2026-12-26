"""Offline and live pinned tests for tools/fdprep_wux.py (7WUX_6OI)."""
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_wux as wux

HAS_NUMPY = find_spec('numpy') is not None


class WuxOfflineTests(unittest.TestCase):
    def test_rejects_unpinned_source_and_branch(self):
        with self.assertRaisesRegex(ValueError, 'source identity mismatch'):
            wux.prepare(b'ATOM\n', 'missing', 'rot1')
        with patch.object(wux, 'SOURCE', wux.hashlib.sha256(b'dummy').hexdigest()):
            with self.assertRaisesRegex(ValueError, 'unsupported branch'):
                wux.prepare(b'dummy', 'missing', 'bad-branch')

    def test_verify_header_guards(self):
        good = (
            'HEADER    TEST                                    01-JAN-26   7WUX              \n'
            'REMARK 470     ARG A 190    CZ   NH1  NH2                                       \n'
            'REMARK 470     ARG D  80    CD   NE   CZ   NH1  NH2                             \n'
            'REMARK 470     ARG D 180    CZ   NH1  NH2                                       \n'
        ).encode('ascii')
        with patch.object(wux, 'HEADER', wux.hashlib.sha256(good).hexdigest()):
            wux._verify_header(good)
        bad = good.replace(b'ARG D 180', b'ARG D 999')
        with patch.object(wux, 'HEADER', wux.hashlib.sha256(bad).hexdigest()):
            with self.assertRaisesRegex(ValueError, 'missing expected REMARK 470'):
                wux._verify_header(bad)

    @unittest.skipUnless(HAS_NUMPY, 'numpy required')
    def test_guanidinium_planarity_and_methylene_hs(self):
        import numpy as np
        cg = np.array([0.0, 0.0, 0.0])
        cd = np.array([1.52, 0.0, 0.0])
        ne = np.array([2.05, 1.36, 0.0])
        cz = wux._place(cg, cd, ne, 1.329, 124.2, -60.0)
        nh1 = wux._place(cd, ne, cz, 1.326, 120.3, 0.0)
        nh2 = wux._place(cd, ne, cz, 1.326, 120.3, 180.0)
        he = wux._place(cd, cz, ne, 1.010, 117.9, 180.0)
        self.assertLess(wux._plane_max_dev([cd, ne, he, cz, nh1, nh2]), 1e-6)
        h1, h2 = wux._methylene_hs(cg, cd, ne)
        self.assertAlmostEqual(wux._dist(cd, h1), 1.09, places=2)
        self.assertAlmostEqual(wux._dist(cd, h2), 1.09, places=2)
        self.assertAlmostEqual(wux._angle(h1, cd, h2), 109.5, delta=1.5)


class WuxLiveTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('FDPREP_STRUCT_ROOT') and os.getenv('FDPREP_BINARY'),
                         'live PB2 dataset and ferrumdock binary required')
    def test_live_rotamers_and_negative_controls(self):
        import meeko_offline as pi
        from meeko import chemtempgen
        from meeko_receptor import convert
        from fdprep_policy import filter_pdb
        from fdprep_cli import emit, heavy_atom_map, ligand as prep_ligand
        import fdprep_residues

        root = Path(os.environ['FDPREP_STRUCT_ROOT'])
        binary = os.environ['FDPREP_BINARY']
        repair_py = os.environ.get('FDPREP_REPAIR_PYTHON',
                                   str(Path.home() / '.local/share/mamba/envs/unidock2/bin/python'))
        raw = (root / 'source/inputs/7WUX_6OI/7WUX_6OI_protein.pdb').read_bytes()
        hdr = root / 'research09/7WUX.pdb'
        ccd = root / 'gap09/resources'
        pi.load_backend()

        def local_ccd(component, **kwargs):
            p = ccd / 'ccd' / f'{component}.cif'
            return str(p if p.exists() else root / 'resources/ccd' / f'{component}.cif')

        # Strict unmodified negative control must fail in fdprep_model.py on ARG A190.
        sel_raw, _ = filter_pdb(raw, 'biological', drop_orphan_h=True, ligand_name='6OI')
        with tempfile.TemporaryDirectory() as tmp:
            s_in, s_out = Path(tmp) / 'raw.pdb', Path(tmp) / 'out.pdb'
            s_in.write_bytes(sel_raw)
            p_strict = subprocess.run([repair_py, str(Path(__file__).resolve().parents[1] / 'fdprep_model.py'),
                                       str(s_in), str(s_out)], capture_output=True, text=True)
            self.assertNotEqual(p_strict.returncode, 0)
            self.assertIn("('A', 190, '', 'ARG')", p_strict.stderr)

        for branch in wux.BRANCHES:
            view, rec = wux.prepare(raw, hdr, branch)
            self.assertEqual(sum(1 for a in rec['adjusted_atoms'] if a['element'] != 'H'), 1)
            self.assertEqual(len(rec['added_atoms']), 11)
            selected, rem = filter_pdb(view, 'biological', drop_orphan_h=True, ligand_name='6OI')
            self.assertEqual(len(rem), 3)
            with tempfile.TemporaryDirectory() as tmp:
                stage = Path(tmp)
                s_in, s_out = stage / 'sel.pdb', stage / 'mod.pdb'
                s_in.write_bytes(selected)
                p_rep = subprocess.run([repair_py, str(Path(__file__).resolve().parents[1] / 'fdprep_model.py'),
                                        str(s_in), str(s_out)], capture_output=True, text=True)
                self.assertEqual(p_rep.returncode, 0, p_rep.stderr)
                working = s_out.read_bytes()
                with patch.object(chemtempgen, 'fetch_from_pdb', local_ccd):
                    text, bonds, parents, meta, info = convert(working)
                sm, unass = heavy_atom_map(working, text, meta)
                self.assertEqual(unass, [])
                wux.validate(raw, selected, working, text, sm, bonds, meta, parents, rec)
                comp = fdprep_residues.reconcile(selected, working)
                self.assertEqual(comp['repaired']['incomplete'], [])

                if branch == 'rot1':
                    # Negative control: wrong guanidinium formal charge on ARG A190.
                    out_map = {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}
                    nh1_s = next(s for s, l in out_map.items() if l[17:27] == 'ARG A 190 ' and l[12:16].strip() == 'NH1')
                    nh2_s = next(s for s, l in out_map.items() if l[17:27] == 'ARG A 190 ' and l[12:16].strip() == 'NH2')
                    bad_meta = {**meta, nh1_s: (0, 0), nh2_s: (0, 0)}
                    with self.assertRaisesRegex(ValueError, 'charge mismatch'):
                        wux.validate(raw, selected, working, text, sm, bonds, bad_meta, parents, rec)
                    # Negative control: swapped NH1 label on ARG A190.
                    nh1_line = out_map[nh1_s]
                    swapped = text.replace(nh1_line, nh1_line[:12] + ' NE ' + nh1_line[16:], 1)
                    with self.assertRaisesRegex(ValueError, 'incomplete after export'):
                        wux.validate(raw, selected, working, swapped, sm, bonds, meta, parents, rec)

                    # Native inspect-prepared + Vina direct smoke.
                    emit(stage, 'receptor', 'receptor', text, f'fdprep-v2 wux={branch}', parents, bonds, meta)
                    p1 = subprocess.run([binary, 'inspect-prepared', str(stage / 'receptor.fdmol')],
                                        capture_output=True, text=True)
                    self.assertEqual(p1.returncode, 0, p1.stderr)
                    lig_dir = stage / 'lig'
                    lig_dir.mkdir()
                    prep_ligand((root / 'source/inputs/7WUX_6OI/7WUX_6OI_ligand_start_conf.sdf').read_bytes(),
                                'sdf', lig_dir, 'ligand')
                    p2 = subprocess.run([binary, 'score-complex', '--scoring', 'vina',
                                         '--receptor', str(stage / 'receptor.fdmol'),
                                         '--ligand', str(lig_dir / 'ligand.fdmol')],
                                        capture_output=True, text=True)
                    self.assertEqual(p2.returncode, 0, p2.stderr)


if __name__ == '__main__':
    unittest.main()
