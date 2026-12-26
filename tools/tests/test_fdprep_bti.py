"""Offline and live pinned tests for tools/fdprep_bti.py (8BTI_RFO)."""
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_bti as bti

HAS_NUMPY = find_spec('numpy') is not None


class BtiOfflineTests(unittest.TestCase):
    def test_rejects_unpinned_source_and_header(self):
        with self.assertRaisesRegex(ValueError, 'source identity mismatch'):
            bti.prepare(b'ATOM\n', 'missing')
        with patch.object(bti, 'SOURCE', bti.hashlib.sha256(b'dummy').hexdigest()):
            with tempfile.TemporaryDirectory() as tmp:
                hdr = Path(tmp) / 'hdr.pdb'
                hdr.write_bytes(b'HEADER 8BTI\n')
                with self.assertRaisesRegex(ValueError, 'header identity mismatch'):
                    bti.prepare(b'dummy', hdr)

    def test_verify_header_guards(self):
        good = (
            'HEADER    TEST                                    01-JAN-26   8BTI              \n'
            'REMARK 465     THR A   284                                                      \n'
            'REMARK 470     PRO A 287    CG   CD                                             \n'
            'REMARK 500   O    CYS A   285     N    PRO A   287              2.17            \n'
            'SSBOND   1 CYS A  101    CYS A  183                          1555   1555  2.04  \n'
            'LINK         ND2 ASN A  96                 C1  NAG A 501     1555   1555  1.44  \n'
        ).encode('ascii')
        with patch.object(bti, 'HEADER', bti.hashlib.sha256(good).hexdigest()):
            bti._verify_header(good)
        bad_ss = good + b'SSBOND   2 CYS A  285    CYS A  300                          1555   1555  2.04  \n'
        with patch.object(bti, 'HEADER', bti.hashlib.sha256(bad_ss).hexdigest()):
            with self.assertRaisesRegex(ValueError, 'unexpectedly appears in SSBOND'):
                bti._verify_header(bad_ss)
        no_link = good.replace(b'LINK  ', b'REMARK')
        with patch.object(bti, 'HEADER', bti.hashlib.sha256(no_link).hexdigest()):
            with self.assertRaisesRegex(ValueError, 'missing ASN A96'):
                bti._verify_header(no_link)

    @unittest.skipUnless(HAS_NUMPY, 'numpy required')
    def test_plane_and_update_xyz_helpers(self):
        import numpy as np
        pts = [np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]),
               np.array([0.0, 1.0, 0.0]), np.array([1.0, 1.0, 0.01])]
        self.assertLess(bti._plane_max_dev(pts), 0.01)
        line = 'ATOM   1523  N   PRO A 287      31.773  63.640  66.624  1.00 45.35           N  \n'
        upd = bti._update_xyz(line, [1.0, 2.0, 3.0])
        self.assertEqual(len(upd), len(line))
        self.assertEqual(upd[54:66], '  0.00  0.00')


class BtiLiveTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('FDPREP_STRUCT_ROOT') and os.getenv('FDPREP_BINARY'),
                         'live PB2 dataset and ferrumdock binary required')
    def test_live_refit_glycan_and_negative_controls(self):
        import meeko_offline as pi
        from meeko import chemtempgen
        from meeko_receptor import convert
        from fdprep_policy import filter_pdb
        from fdprep_cli import emit, heavy_atom_map, ligand as prep_ligand
        import fdprep_glycan
        import fdprep_residues

        root = Path(os.environ['FDPREP_STRUCT_ROOT'])
        binary = os.environ['FDPREP_BINARY']
        repair_py = os.environ.get('FDPREP_REPAIR_PYTHON',
                                   str(Path.home() / '.local/share/mamba/envs/unidock2/bin/python'))
        raw = (root / 'source/inputs/8BTI_RFO/8BTI_RFO_protein.pdb').read_bytes()
        hdr = root / 'research09/8BTI.pdb'
        ccd = root / 'gap09/resources'
        pi.load_backend()

        def local_ccd(component, **kwargs):
            p = ccd / 'ccd' / f'{component}.cif'
            return str(p if p.exists() else root / 'resources/ccd' / f'{component}.cif')

        # Strict unmodified negative control must fail in fdprep_model.py on PRO A287.
        sel_raw, _ = filter_pdb(raw, 'biological')
        with tempfile.TemporaryDirectory() as tmp:
            s_in, s_out = Path(tmp) / 'raw.pdb', Path(tmp) / 'out.pdb'
            s_in.write_bytes(sel_raw)
            p_strict = subprocess.run([repair_py, str(Path(__file__).resolve().parents[1] / 'fdprep_model.py'),
                                       str(s_in), str(s_out)], capture_output=True, text=True)
            self.assertNotEqual(p_strict.returncode, 0)
            self.assertIn("('A', 287, '', 'PRO')", p_strict.stderr)

        view, rec = bti.prepare(raw, hdr)
        self.assertEqual(len(rec['adjusted_atoms']), 13)
        self.assertEqual(len(rec['added_atoms']), 2)
        self.assertGreater(rec['modeled_cys285_o_pro287_n_A'], 3.5)
        self.assertLess(-85.0, rec['modeled_pro287_phi_deg'])
        self.assertLess(rec['modeled_pro287_phi_deg'], -45.0)
        self.assertGreater(rec['min_external_heavy_clearance_A'], 2.5)

        selected, rem = filter_pdb(view, 'biological')
        self.assertEqual(len(rem), 8)
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            s_in, s_out = stage / 'sel.pdb', stage / 'mod.pdb'
            s_in.write_bytes(selected)
            p_rep = subprocess.run([repair_py, str(Path(__file__).resolve().parents[1] / 'fdprep_model.py'),
                                    str(s_in), str(s_out)], capture_output=True, text=True)
            self.assertEqual(p_rep.returncode, 0, p_rep.stderr)
            working = s_out.read_bytes()
            poly, tpls, glycans = fdprep_glycan.assemble_if_present(working, ccd)
            with patch.object(chemtempgen, 'fetch_from_pdb', local_ccd):
                text, bonds, parents, meta, info = convert(poly, extra_templates=tpls)
            sm, unass = heavy_atom_map(working, text, meta)
            self.assertEqual(unass, [])
            fdprep_glycan.validate(glycans, sm, bonds, meta, parents)
            bti.validate(raw, selected, working, text, sm, bonds, meta, parents, glycans, rec)
            comp = fdprep_residues.reconcile(selected, working)
            self.assertEqual(comp['repaired']['incomplete'], [])

            # Negative controls on validate():
            out_map = {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}
            raw_atoms, _ = bti._parse_atoms(raw.decode('ascii').splitlines(True))
            # 1) Missing ASN A96 - NAG A501 glycosidic bond
            asn_nd2 = sm[next(s for s, a in raw_atoms.items() if a['resname'] == 'ASN' and a['resseq'] == 96 and a['name'] == 'ND2')]
            nag_c1 = sm[next(s for s, a in raw_atoms.items() if a['resname'] == 'NAG' and a['resseq'] == 501 and a['name'] == 'C1')]
            bad_bonds = {k: v for k, v in bonds.items() if k != tuple(sorted((asn_nd2, nag_c1)))}
            with self.assertRaisesRegex(ValueError, 'glycosidic bond'):
                bti.validate(raw, selected, working, text, sm, bad_bonds, meta, parents, glycans, rec)
            # 2) Fake polar H on PRO A287 N
            pro_n = next(s for s, l in out_map.items() if l[17:27] == 'PRO A 287 ' and l[12:16].strip() == 'N')
            bad_parents = {**parents, 99999: pro_n}
            with self.assertRaisesRegex(ValueError, 'PRO A287 N must not carry polar H'):
                bti.validate(raw, selected, working, text, sm, bonds, meta, bad_parents, glycans, rec)
            # 3) Swapped PRO A287 CG label
            pro_cg = next(s for s, l in out_map.items() if l[17:27] == 'PRO A 287 ' and l[12:16].strip() == 'CG')
            cg_line = out_map[pro_cg]
            swapped = text.replace(cg_line, cg_line[:12] + ' CD ' + cg_line[16:], 1)
            with self.assertRaisesRegex(ValueError, 'PRO A287 incomplete'):
                bti.validate(raw, selected, working, swapped, sm, bonds, meta, parents, glycans, rec)

            # Native inspect-prepared + Vina direct smoke.
            emit(stage, 'receptor', 'receptor', text, 'fdprep-v2 bti=pro287', parents, bonds, meta)
            p1 = subprocess.run([binary, 'inspect-prepared', str(stage / 'receptor.fdmol')],
                                capture_output=True, text=True)
            self.assertEqual(p1.returncode, 0, p1.stderr)
            lig_dir = stage / 'lig'
            lig_dir.mkdir()
            prep_ligand((root / 'source/inputs/8BTI_RFO/8BTI_RFO_ligand_start_conf.sdf').read_bytes(),
                        'sdf', lig_dir, 'ligand')
            p2 = subprocess.run([binary, 'score-complex', '--scoring', 'vina',
                                 '--receptor', str(stage / 'receptor.fdmol'),
                                 '--ligand', str(lig_dir / 'ligand.fdmol')],
                                capture_output=True, text=True)
            self.assertEqual(p2.returncode, 0, p2.stderr)


if __name__ == '__main__':
    unittest.main()
