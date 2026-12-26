"""Offline and live pinned tests for fdprep_pocket, fdprep_m31_pocket, and fdprep_f4j_pocket."""
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_pocket as pocket
import fdprep_m31_pocket as m31p
import fdprep_f4j_pocket as f4jp

HAS_NUMPY = find_spec('numpy') is not None


def _pdb_line(serial, name, resname, chain, resseq, x, y, z, elem, rec='ATOM  ', occ=1.0):
    aname = f' {name:<3}' if len(name) < 4 else name[:4]
    return f'{rec:<6}{serial:5d} {aname} {resname:<3} {chain}{resseq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f} 20.00          {elem:>2}  \n'


def _synthetic_helix_chain(n_res=10, chain='A', x0=0.0):
    """Build a synthetic linear polypeptide with canonical N-CA=1.46, CA-C=1.46, C-O=1.23, C-N=1.33 A."""
    lines = []
    ser = 1
    for i in range(1, n_res + 1):
        bx = x0 + (i - 1) * 3.83
        lines.append(_pdb_line(ser, 'N', 'ALA', chain, i, bx + 0.00, 0.00, 0.00, 'N')); ser += 1
        lines.append(_pdb_line(ser, 'CA', 'ALA', chain, i, bx + 1.25, 0.75, 0.00, 'C')); ser += 1
        lines.append(_pdb_line(ser, 'C', 'ALA', chain, i, bx + 2.50, 0.00, 0.00, 'C')); ser += 1
        lines.append(_pdb_line(ser, 'O', 'ALA', chain, i, bx + 2.50, -1.23, 0.00, 'O')); ser += 1
        lines.append(_pdb_line(ser, 'CB', 'ALA', chain, i, bx + 1.25, 2.27, 0.00, 'C')); ser += 1
    return lines, ser


class PocketOfflineTests(unittest.TestCase):
    def test_margin_and_box_validation(self):
        lines, _ = _synthetic_helix_chain(6)
        pdb = ''.join(lines).encode('ascii')
        box = dict(center=[10.0, 0.0, 0.0], size=[6.0, 6.0, 6.0])
        for bad_margin in (7.99, 0.0, -5.0, float('nan')):
            with self.assertRaisesRegex(ValueError, 'margin must be >= 8.0'):
                pocket.crop(pdb, box, margin=bad_margin)
        with self.assertRaisesRegex(ValueError, 'positive finite'):
            pocket.load_box(dict(center=[0, 0, 0], size=[20, 0, 20]))
        with self.assertRaisesRegex(ValueError, 'must contain'):
            pocket.load_box(dict(center=[0, 0, 0]))

    def test_exact_observed_ace_nme_caps_and_zero_invented_coords(self):
        # 12 residues spaced by 3.8 A: x = 0..41.8 A.
        # Box centered at x=20.0, size=2.0 -> [19.0, 21.0]. Margin=8.0 -> [11.0, 29.0].
        # Kept residues will be middle residues (res 4..8), dropped: 1..3 and 9..12.
        # Artificial cuts between 3-4 (ACE from res 3 CA/C/O) and 8-9 (NME from res 9 N/CA).
        lines, _ = _synthetic_helix_chain(12)
        pdb = ''.join(lines).encode('ascii')
        box = dict(center=[20.0, 0.0, 0.0], size=[2.0, 2.0, 2.0])
        cropped, rec = pocket.crop(pdb, box, margin=8.0)
        self.assertEqual(rec['scope'], 'pocket-cropped-v1')
        self.assertEqual(len(rec['boundary_caps']), 2)
        ace, nme = rec['boundary_caps']
        self.assertEqual(ace['cap_type'], 'ACE')
        self.assertEqual(nme['cap_type'], 'NME')
        self.assertEqual(sorted(ace['serials'].keys()), ['C', 'CH3', 'O'])
        self.assertEqual(sorted(nme['serials'].keys()), ['CH3', 'N'])
        # Exact observed coords preserved bytewise from raw source!
        raw_by_ser = {int(l[6:11]): l for l in lines}
        crop_by_ser = {int(l[6:11]): l for l in cropped.decode('ascii').splitlines() if l.startswith('ATOM  ')}
        for cap in (ace, nme):
            for nm, s in cap['serials'].items():
                self.assertEqual(crop_by_ser[s][30:54], raw_by_ser[s][30:54])
                self.assertEqual(crop_by_ser[s][17:20], cap['cap_type'])
        self.assertIn('TER\n', cropped.decode('ascii'))

    def test_short_gap_bridging_prevents_cap_collision(self):
        # Two kept segments separated by a 1-residue dropped gap must bridge instead of colliding ACE/NME.
        # Box has bmax_y = -5.0, margin = 8.0 -> keeps any residue with min(y) <= 3.0.
        # Residue 4 arches to y=4.0 (all atoms >= 3.1 > 3.0), while res 3 and 5 reach y <= 3.0,
        # with valid peptide C-N bonds (~1.42 A) across every step.
        lines = []
        ser = 1
        ys = [1.8, 2.3, 2.8, 3.3, 2.8, 2.3, 1.8]
        for i, y in enumerate(ys, 1):
            bx = (i - 1) * 3.83
            lines.append(_pdb_line(ser, 'N', 'ALA', 'A', i, bx + 0.00, y, 0.0, 'N')); ser += 1
            lines.append(_pdb_line(ser, 'CA', 'ALA', 'A', i, bx + 1.25, y + 0.75, 0.0, 'C')); ser += 1
            lines.append(_pdb_line(ser, 'C', 'ALA', 'A', i, bx + 2.50, y, 0.0, 'C')); ser += 1
            lines.append(_pdb_line(ser, 'O', 'ALA', 'A', i, bx + 2.50, y + 1.23, 0.0, 'O')); ser += 1
        pdb = ''.join(lines).encode('ascii')
        box = dict(center=[10.0, -6.0, 0.0], size=[30.0, 2.0, 2.0])  # bmax_y = -5.0, margin=8.0 -> keeps min_y <= 3.0!
        cropped, rec = pocket.crop(pdb, box, margin=8.0)
        self.assertIn('ALA:A:4', rec['bridged_short_gaps'])
        self.assertIn('ALA:A:4', rec['kept_residues'])
        self.assertEqual(rec['boundary_caps'], [])

    def test_covalent_ssbond_kept_and_metal_link_not_dragged_by_default(self):
        # Chain A res 1 inside box; Chain B res 10 at x=30 linked by SSBOND -> MUST be kept!
        # HETATM MN Z 99 at x=35 linked by metal LINK to Chain A res 1 -> NOT kept unless follow_metal_links=True!
        lines = [
            _pdb_line(1, 'N', 'CYS', 'A', 1, 0.0, 0.0, 0.0, 'N'),
            _pdb_line(2, 'CA', 'CYS', 'A', 1, 1.46, 0.0, 0.0, 'C'),
            _pdb_line(3, 'C', 'CYS', 'A', 1, 2.47, 1.15, 0.0, 'C'),
            _pdb_line(4, 'O', 'CYS', 'A', 1, 2.47, 2.38, 0.0, 'O'),
            _pdb_line(5, 'SG', 'CYS', 'A', 1, 1.5, -1.5, 0.0, 'S'),
            'TER\n',
            _pdb_line(6, 'N', 'CYS', 'B', 10, 30.0, 0.0, 0.0, 'N'),
            _pdb_line(7, 'CA', 'CYS', 'B', 10, 31.46, 0.0, 0.0, 'C'),
            _pdb_line(8, 'C', 'CYS', 'B', 10, 32.47, 1.15, 0.0, 'C'),
            _pdb_line(9, 'O', 'CYS', 'B', 10, 32.47, 2.38, 0.0, 'O'),
            _pdb_line(10, 'SG', 'CYS', 'B', 10, 31.5, -1.5, 0.0, 'S'),
            'TER\n',
            _pdb_line(11, 'MN', 'OEY', 'Z', 99, 35.0, 0.0, 0.0, 'MN', rec='HETATM'),
        ]
        hdr = (
            'SSBOND   1 CYS A    1    CYS B   10                          1555   1555  2.05  \n'
            'LINK         O   CYS A   1                MN   OEY Z  99     1555   1555  2.20  \n'
        ).encode('ascii')
        pdb = ''.join(lines).encode('ascii')
        box = dict(center=[0.0, 0.0, 0.0], size=[4.0, 4.0, 4.0])
        _, rec_default = pocket.crop(pdb, box, margin=8.0, header_bytes=hdr)
        self.assertIn('CYS:B:10', rec_default['kept_residues'])
        self.assertNotIn('OEY:Z:99', rec_default['kept_residues'])
        _, rec_metal = pocket.crop(pdb, box, margin=8.0, header_bytes=hdr, follow_metal_links=True)
        self.assertIn('OEY:Z:99', rec_metal['kept_residues'])

    def test_missing_cap_anchor_fails_closed_when_extend_disabled(self):
        lines, _ = _synthetic_helix_chain(12)
        # Box [19, 21] + margin 8 -> [11, 29]: res 3 (max x=10.16) is dropped, res 4 (min x=11.49) is kept.
        # Drop CA from residue 3 (which would become ACE cap for residue 4).
        bad_lines = [l for l in lines if not (int(l[22:26]) == 3 and l[12:16].strip() == 'CA')]
        pdb = ''.join(bad_lines).encode('ascii')
        box = dict(center=[20.0, 0.0, 0.0], size=[2.0, 2.0, 2.0])
        with self.assertRaisesRegex(ValueError, 'cannot build ACE cap'):
            pocket.crop(pdb, box, margin=8.0, extend_missing_cap=False)
        _, rec = pocket.crop(pdb, box, margin=8.0, extend_missing_cap=True)
        self.assertIn('ALA:A:3', rec['extended_for_caps'])

    def test_pinned_m31_and_f4j_reject_unpinned_inputs(self):
        box = dict(center=[0.0, 0.0, 0.0], size=[20.0, 20.0, 20.0])
        with self.assertRaisesRegex(ValueError, 'source identity mismatch'):
            m31p.prepare(b'ATOM\n', 'missing', box, Path('.'))
        with self.assertRaisesRegex(ValueError, 'source identity mismatch'):
            f4jp.prepare(b'ATOM\n', 'missing', box, Path('.'))


class PocketLiveTests(unittest.TestCase):
    @unittest.skipUnless((os.getenv('FDPREP_POCKET_ROOT') or os.getenv('FDPREP_STRUCT_ROOT')) and os.getenv('FDPREP_BINARY'),
                         'live PB2 dataset and ferrumdock binary required')
    def test_live_equivalence_7m31_and_8f4j_with_negative_controls(self):
        import numpy as np
        import meeko_offline as pi
        from meeko import chemtempgen
        from meeko_receptor import convert
        from fdprep_policy import filter_pdb
        from fdprep_cli import emit, heavy_atom_map, ligand as prep_ligand

        root = Path(os.environ.get('FDPREP_POCKET_ROOT') or os.environ['FDPREP_STRUCT_ROOT'])
        binary = os.environ['FDPREP_BINARY']
        ccd = root / 'gap09/resources'
        boxes = json.loads((root / 'placement17/boxes.json').read_text())
        pi.load_backend()

        def local_ccd(component, **kwargs):
            p = ccd / 'ccd' / f'{component}.cif'
            return str(p if p.exists() else root / 'resources/ccd' / f'{component}.cif')

        def parse_e(stdout):
            out = {}
            for l in stdout.splitlines():
                m = re.match(r'\s*(intermolecular|reported_score)\s*=\s*([-+0-9.eE]+)', l)
                if m:
                    out[m.group(1)] = float(m.group(2))
            return out

        def box_args(b):
            return ['--center', ','.join(f'{v:.6f}' for v in b['center']),
                    '--size', ','.join(f'{v:.6f}' for v in b['size'])]

        # --- 1. Mathematical equivalence control on 6YQW_82I (direct + grid == 0.000e+00) ---
        raw_eq = (root / 'source/inputs/6YQW_82I/6YQW_82I_protein.pdb').read_bytes()
        ref_eq = root / 'source/references/6YQW_82I/6YQW_82I_ligand.sdf'
        mol = pi.Chem.SDMolSupplier(str(ref_eq), removeHs=True)[0]
        pts = np.array([tuple(mol.GetConformer().GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        box_eq = dict(center=[round(float(v), 4) for v in (lo + hi) / 2.0],
                      size=[round(float(max(20.0, hi[i] - lo[i] + 10.0)), 4) for i in range(3)])
        sel_eq, _ = filter_pdb(raw_eq, 'protein-only')
        crop_eq, rec_eq = pocket.crop(sel_eq, box_eq, margin=10.0)
        with patch.object(chemtempgen, 'fetch_from_pdb', local_ccd):
            tf, bf, pf, mf, _ = convert(sel_eq)
            tc, bc, pc, mc, _ = convert(crop_eq)
        tc = pocket.annotate_pdbqt(tc, rec_eq)
        smc, _ = heavy_atom_map(crop_eq, tc, mc)
        pocket.validate(sel_eq, crop_eq, tc, smc, bc, mc, pc, rec_eq)

        # Negative controls on pocket.validate(): missing remark & fake zwitterion charge.
        with self.assertRaisesRegex(ValueError, 'missing pocket-crop REMARK'):
            pocket.validate(sel_eq, crop_eq, tc.split('\n', 1)[1], smc, bc, mc, pc, rec_eq)
        ace_cap = next(c for c in rec_eq['boundary_caps'] if c['cap_type'] == 'ACE')
        bad_mc = {**mc, smc[ace_cap['serials']['C']]: (1, 0)}
        with self.assertRaisesRegex(ValueError, 'non-neutral formal charge'):
            pocket.validate(sel_eq, crop_eq, tc, smc, bc, bad_mc, pc, rec_eq)

        with tempfile.TemporaryDirectory() as tmp:
            st = Path(tmp)
            for sub in ('full', 'crop', 'lig'):
                (st / sub).mkdir()
            emit(st / 'full', 'receptor', 'receptor', tf, 'fdprep-v2 full', pf, bf, mf)
            emit(st / 'crop', 'receptor', 'receptor', tc, f'fdprep-v2 {pocket.options_token(rec_eq)}', pc, bc, mc)
            prep_ligand(ref_eq.read_bytes(), 'sdf', st / 'lig', 'ligand')
            for mode in ('direct', 'grid'):
                ef = parse_e(subprocess.run(
                    [binary, 'score-complex', '--scoring', 'vina', '--mode', mode,
                     '--receptor', str(st / 'full/receptor.fdmol'), '--ligand', str(st / 'lig/ligand.fdmol'),
                     *(box_args(box_eq) if mode == 'grid' else [])],
                    capture_output=True, text=True, check=True).stdout)
                ec = parse_e(subprocess.run(
                    [binary, 'score-complex', '--scoring', 'vina', '--mode', mode,
                     '--receptor', str(st / 'crop/receptor.fdmol'), '--ligand', str(st / 'lig/ligand.fdmol'),
                     *(box_args(box_eq) if mode == 'grid' else [])],
                    capture_output=True, text=True, check=True).stdout)
                self.assertLess(abs(ef['intermolecular'] - ec['intermolecular']), 1e-12)
                self.assertLess(abs(ef['reported_score'] - ec['reported_score']), 1e-12)

        # --- 2. Live 7M31_TDR pocket + negative controls + AD4 guard + CPU dock ---
        raw_7m = (root / 'source/inputs/7M31_TDR/7M31_TDR_protein.pdb').read_bytes()
        hdr_7m = root / 'research09/7M31.pdb'
        box_7m = dict(center=boxes['7M31_TDR']['center'], size=boxes['7M31_TDR']['size'])
        crop_7m, view_7m, tpls_7m, vars_7m, sf4, sf4_pairs, orders_7m, rec_7m = m31p.prepare(
            raw_7m, hdr_7m, box_7m, ccd, margin=10.0)
        with patch.object(chemtempgen, 'fetch_from_pdb', local_ccd):
            t7, b7, p7, m7, _ = convert(view_7m, variants=vars_7m, extra_templates=tpls_7m)
        t7 = m31p.restore(t7, b7, m7, sf4, sf4_pairs, rec_7m)
        sm7, _ = heavy_atom_map(crop_7m, t7, m7)
        m31p.validate(raw_7m, crop_7m, t7, sm7, b7, m7, p7, orders_7m, rec_7m)

        # Negative controls on 7M31 pocket validate(): swapped FE label + spurious SF4-CYS bond.
        out7 = m31p._atoms(t7)
        fe1_s = next(s for s, l in out7.items() if l[17:27] == 'SF4 C1103 ' and l[12:16].strip() == 'FE1')
        with self.assertRaisesRegex(ValueError, 'SF4 C1103 identity'):
            m31p.validate(raw_7m, crop_7m, t7.replace(out7[fe1_s], out7[fe1_s].replace('FE1', 'FE2'), 1),
                          sm7, b7, m7, p7, orders_7m, rec_7m)
        lnk = rec_7m['sf4_coordination'][0]['source_serials']
        bad_b7 = {**b7, tuple(sorted((sm7[lnk[0]], sm7[lnk[1]]))): ('single', False)}
        with self.assertRaisesRegex(ValueError, 'SF4 C1103 CCD bond graph|spurious covalent'):
            m31p.validate(raw_7m, crop_7m, t7, sm7, bad_b7, m7, p7, orders_7m, rec_7m)

        with tempfile.TemporaryDirectory() as tmp:
            st = Path(tmp)
            opts = f'fdprep-v2 {pocket.options_token(rec_7m["pocket_crop"])} charge-domain={m31p.DOMAIN}'
            emit(st, 'receptor', 'receptor', t7, opts, p7, b7, m7)
            p_in = subprocess.run([binary, 'inspect-prepared', str(st / 'receptor.fdmol')], capture_output=True, text=True)
            self.assertEqual(p_in.returncode, 0, p_in.stderr)
            self.assertIn('sf4-unassigned-v1', p_in.stdout)
            (st / 'lig').mkdir()
            prep_ligand((root / 'source/inputs/7M31_TDR/7M31_TDR_ligand_start_conf.sdf').read_bytes(), 'sdf', st / 'lig', 'ligand')
            p_ad4 = subprocess.run([binary, 'score-complex', '--scoring', 'ad4',
                                    '--receptor', str(st / 'receptor.fdmol'), '--ligand', str(st / 'lig/ligand.fdmol')],
                                   capture_output=True, text=True)
            self.assertNotEqual(p_ad4.returncode, 0)
            (st / 'box.json').write_text(json.dumps(box_7m))
            p_dk = subprocess.run([binary, 'dock', '--backend', 'cpu', '--scoring', 'vina',
                                   '--receptor', str(st / 'receptor.fdmol'), '--ligand', str(st / 'lig/ligand.fdmol'),
                                   '--box-json', str(st / 'box.json'), '--out-dir', str(st / 'dk'),
                                   '--seed', '42', '--exhaustiveness', '2', '--mc-steps', '2', '--local-evals', '16'],
                                  capture_output=True, text=True)
            self.assertEqual(p_dk.returncode, 0, p_dk.stderr)

        # --- 3. Live 8F4J_PHO pocket + negative controls + AD4 guard + CPU dock ---
        raw_8f = (root / 'source/inputs/8F4J_PHO/8F4J_PHO_protein.pdb').read_bytes()
        hdr_8f = root / 'research09/8F4J.pdb'
        box_8f = dict(center=boxes['8F4J_PHO']['center'], size=boxes['8F4J_PHO']['size'])
        work_8f, vars_8f, orders_8f, rec_8f = f4jp.prepare(raw_8f, hdr_8f, box_8f, ccd, margin=10.0)
        with patch.object(chemtempgen, 'fetch_from_pdb', local_ccd):
            t8, b8, p8, m8, _ = convert(work_8f, variants=vars_8f)
        t8 = f4jp.finalize_pdbqt(work_8f, t8, m8, rec_8f)
        sm8, _ = heavy_atom_map(work_8f, t8, m8)
        f4jp.validate(raw_8f, work_8f, t8, sm8, b8, m8, p8, orders_8f, rec_8f)
        self.assertEqual(len(rec_8f['completed_lipid_tails']), 18)
        self.assertEqual({x['site'] for x in rec_8f['excluded_incomplete_boundary_lipids']},
                         {'LMG:B:621', 'LMG:D:409', 'SQD:F:102'})

        # Negative controls on 8F4J pocket validate(): wrong CLA Mg formal charge & swapped Mg label.
        mg_exp = sm8[rec_8f['cla_mg_source_serials'][0]]
        with self.assertRaisesRegex(ValueError, 'CLA Mg charge'):
            f4jp.validate(raw_8f, work_8f, t8, sm8, b8, {**m8, mg_exp: (-2, 0)}, p8, orders_8f, rec_8f)
        out8 = f4jp._atoms(t8)
        with self.assertRaisesRegex(ValueError, 'CLA Mg label'):
            f4jp.validate(raw_8f, work_8f, t8.replace(out8[mg_exp], out8[mg_exp].replace('MG  ', 'NA  '), 1),
                          sm8, b8, m8, p8, orders_8f, rec_8f)

        with tempfile.TemporaryDirectory() as tmp:
            st = Path(tmp)
            opts = f'fdprep-v2 {pocket.options_token(rec_8f["pocket_crop"])} charge-domain={f4jp.DOMAIN}'
            emit(st, 'receptor', 'receptor', t8, opts, p8, b8, m8)
            p_in = subprocess.run([binary, 'inspect-prepared', str(st / 'receptor.fdmol')], capture_output=True, text=True)
            self.assertEqual(p_in.returncode, 0, p_in.stderr)
            self.assertIn('cofactor-unassigned-v1', p_in.stdout)
            (st / 'lig').mkdir()
            prep_ligand((root / 'source/inputs/8F4J_PHO/8F4J_PHO_ligand_start_conf.sdf').read_bytes(), 'sdf', st / 'lig', 'ligand')
            p_ad4 = subprocess.run([binary, 'score-complex', '--scoring', 'ad4',
                                    '--receptor', str(st / 'receptor.fdmol'), '--ligand', str(st / 'lig/ligand.fdmol')],
                                   capture_output=True, text=True)
            self.assertNotEqual(p_ad4.returncode, 0)
            (st / 'box.json').write_text(json.dumps(box_8f))
            p_dk = subprocess.run([binary, 'dock', '--backend', 'cpu', '--scoring', 'vina',
                                   '--receptor', str(st / 'receptor.fdmol'), '--ligand', str(st / 'lig/ligand.fdmol'),
                                   '--box-json', str(st / 'box.json'), '--out-dir', str(st / 'dk'),
                                   '--seed', '42', '--exhaustiveness', '8', '--mc-steps', '10', '--local-evals', '64'],
                                  capture_output=True, text=True)
            self.assertEqual(p_dk.returncode, 0, p_dk.stderr)


if __name__ == '__main__':
    unittest.main()
