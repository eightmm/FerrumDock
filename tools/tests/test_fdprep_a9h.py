"""Offline and live pinned tests for tools/fdprep_a9h.py (7A9H_TPP)."""
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_a9h as a9h

HAS_NUMPY = find_spec('numpy') is not None


class A9hOfflineTests(unittest.TestCase):
    def test_rejects_unpinned_source_header_and_branch(self):
        with self.assertRaisesRegex(ValueError, 'source identity mismatch'):
            a9h.prepare(b'ATOM\n', 'missing', 'psi-150')
        with self.assertRaisesRegex(ValueError, 'invalid branch label'):
            a9h.parse_branch_id('bad')
        with self.assertRaisesRegex(ValueError, 'outside pinned psi grid'):
            a9h.parse_branch_id('psi+015')
        self.assertEqual(a9h.parse_branch_id('psi-150'), -150)
        self.assertEqual(a9h.parse_branch_id('psi+030'), 30)
        self.assertEqual(a9h.branch_id(-150), 'psi-150')
        self.assertEqual(a9h.branch_id(0), 'psi+000')

    def test_verify_header_guards(self):
        good = (
            'data_7A9H\n'
            '_pdbx_unobs_or_zero_occ_atoms.auth_atom_id\n'
            '3 1 Y 1 BBB ALA 63  ? CB  ? B ALA 63  CB \n'
            '5 1 Y 1 BBB GLY 222 ? N   ? B GLY 222 N  \n'
            '6 1 Y 1 BBB GLY 222 ? CA  ? B GLY 222 CA \n'
        ).encode('ascii')
        with patch.object(a9h, 'HEADER', a9h.hashlib.sha256(good).hexdigest()):
            a9h._verify_header(good)
        bad = good.replace(b'BBB GLY 222 ? CA', b'BBB GLY 222 ? XX')
        with patch.object(a9h, 'HEADER', a9h.hashlib.sha256(bad).hexdigest()):
            with self.assertRaisesRegex(ValueError, 'missing expected unobserved'):
                a9h._verify_header(bad)

    @unittest.skipUnless(HAS_NUMPY, 'numpy required')
    def test_canonical_l_ha_and_planar_ca(self):
        import numpy as np
        n = np.array([1.458, 0.0, 0.0])
        ca = np.array([0.0, 0.0, 0.0])
        c = np.array([-0.508, 1.430, 0.0])
        ha, vol = a9h._canonical_l_ha(n, ca, c)
        self.assertLess(vol, -1.5)
        self.assertAlmostEqual(a9h._dist(ca, ha), a9h.HA_LEN, places=2)
        self.assertAlmostEqual(a9h._angle(n, ca, ha), 109.5, delta=2.0)
        self.assertAlmostEqual(a9h._angle(c, ca, ha), 109.5, delta=2.0)

        c2 = np.array([0.0, 0.0, 0.0])
        o2 = np.array([0.0, 1.24, 0.0])
        n3 = np.array([1.33, -0.60, 0.0])
        ca2 = a9h._planar_ca(c2, o2, n3)
        self.assertAlmostEqual(a9h._dist(ca2, c2), a9h.CA_C, places=2)
        self.assertAlmostEqual(a9h._angle(ca2, c2, n3), a9h.CA_C_N, delta=0.5)
        self.assertAlmostEqual(ca2[2], 0.0, places=3)


class A9hLiveTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('FDPREP_STRUCT_ROOT') and os.getenv('FDPREP_BINARY'),
                         'live PB2 dataset and ferrumdock binary required')
    def test_live_branches_and_negative_controls(self):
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
        raw = (root / 'source/inputs/7A9H_TPP/7A9H_TPP_protein.pdb').read_bytes()
        hdr = root / 'research09/7A9H.cif'
        ccd = root / 'gap09/resources'
        pi.load_backend()

        def local_ccd(component, **kwargs):
            p = ccd / 'ccd' / f'{component}.cif'
            return str(p if p.exists() else root / 'resources/ccd' / f'{component}.cif')

        # Strict unmodified negative control must fail in fdprep_model.py on ALA B63 HA/CB clash.
        with tempfile.TemporaryDirectory() as tmp:
            s_in, s_out = Path(tmp) / 'raw.pdb', Path(tmp) / 'out.pdb'
            s_in.write_bytes(raw)
            p_strict = subprocess.run([repair_py, str(Path(__file__).resolve().parents[1] / 'fdprep_model.py'),
                                       str(s_in), str(s_out)], capture_output=True, text=True)
            self.assertNotEqual(p_strict.returncode, 0)
            self.assertIn("('B', 63, '', 'ALA')", p_strict.stderr)

        # Clashing psi branch rejected cleanly.
        with self.assertRaisesRegex(ValueError, 'rejected for steric clearance'):
            a9h.prepare(raw, hdr, 'psi+090')

        view, rec = a9h.prepare(raw, hdr, 'psi-150')
        self.assertEqual(rec['untouched_observed_heavy_atoms'], 8164)
        self.assertEqual(len(rec['adjusted_atoms']), 1)
        self.assertEqual(len(rec['added_atoms']), 2)
        self.assertGreater(rec['adjusted_atoms'][0]['before_signed_volume_A3'], 1.7)
        self.assertLess(rec['adjusted_atoms'][0]['after_signed_volume_A3'], -1.7)
        self.assertGreater(rec['geometry']['b204_c_to_b222_n_A'], 5.0)

        selected, rem = filter_pdb(view, 'biological')
        self.assertEqual(rem, [])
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
            a9h.validate(raw, working, text, sm, bonds, meta, parents, rec)
            comp = fdprep_residues.reconcile(selected, working)
            self.assertEqual(comp['repaired']['incomplete'], [])

            # Negative control: fake peptide bond bridging B204 C -> B222 N must fail validate().
            out_map = {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}
            b204_c = next(s for s, l in out_map.items() if l[17:27] == 'SER B 204 ' and l[12:16].strip() == 'C')
            b222_n = next(s for s, l in out_map.items() if l[17:27] == 'GLY B 222 ' and l[12:16].strip() == 'N')
            bad_bonds = {**bonds, tuple(sorted((b204_c, b222_n))): ('single', False)}
            with self.assertRaisesRegex(ValueError, 'no loop bridging'):
                a9h.validate(raw, working, text, sm, bad_bonds, meta, parents, rec)
            # Negative control: swapped GLY B222 N/CA label must fail validate().
            n_line = out_map[b222_n]
            swapped = text.replace(n_line, n_line[:12] + ' CA ' + n_line[16:], 1)
            with self.assertRaisesRegex(ValueError, 'heavy set mismatch'):
                a9h.validate(raw, working, swapped, sm, bonds, meta, parents, rec)

            # Native inspect-prepared + Vina direct smoke.
            emit(stage, 'receptor', 'receptor', text, 'fdprep-v2 a9h=psi-150', parents, bonds, meta)
            p1 = subprocess.run([binary, 'inspect-prepared', str(stage / 'receptor.fdmol')],
                                capture_output=True, text=True)
            self.assertEqual(p1.returncode, 0, p1.stderr)
            lig_dir = stage / 'lig'
            lig_dir.mkdir()
            prep_ligand((root / 'source/inputs/7A9H_TPP/7A9H_TPP_ligand_start_conf.sdf').read_bytes(),
                        'sdf', lig_dir, 'ligand')
            p2 = subprocess.run([binary, 'score-complex', '--scoring', 'vina',
                                 '--receptor', str(stage / 'receptor.fdmol'),
                                 '--ligand', str(lig_dir / 'ligand.fdmol')],
                                capture_output=True, text=True)
            self.assertEqual(p2.returncode, 0, p2.stderr)


if __name__ == '__main__':
    unittest.main()
