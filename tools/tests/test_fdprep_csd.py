"""Unit and live-Meeko tests for strict internal CSD (3-sulfinoalanine) preparation."""
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_cli as cli
import fdprep_csd as csd
from fdprep_names import normalize
from fdprep_policy import filter_pdb
import meeko_offline as pi
import meeko_receptor

try:
    PINNED = all(version(k) == v for k, v in pi.PINNED.items())
except PackageNotFoundError:
    PINNED = False

PB2_ROOT = Path(__file__).resolve().parents[2] / 'data/local/pb2-308-v1'
PB2_RESOURCES = PB2_ROOT / 'resources'
PB2_7CTM_SRC = PB2_ROOT / 'source/inputs/7CTM_BDP/7CTM_BDP_protein.pdb'
PB2_7CTM_HDR = PB2_ROOT / 'research09/7CTM.pdb'
PB2_FD_BIN = PB2_ROOT / 'bin/ferrumdock-ion02'
FIXER_PY = Path.home() / '.local/share/mamba/envs/unidock2/bin/python'

# Coordinate excerpts: PoseBusters v2 7CTM_BDP_protein.pdb, Buttenschoen,
# Morris & Deane, doi:10.1039/D3SC04185A, Zenodo 8278563, CC BY 4.0
# https://creativecommons.org/licenses/by/4.0/ (A181 and peptide anchors,
# reformatted). Ideal coordinates: wwPDB CCD CSD.cif, pinned by csd.CCD_SHA256.
OBS_7CTM_CSD = {
    'N': (-1.411, 3.852, 107.451),
    'CA': (-2.156, 2.626, 107.690),
    'CB': (-1.579, 1.854, 108.865),
    'SG': (-2.282, 0.244, 108.950),
    'C': (-3.631, 2.911, 107.958),
    'O': (-4.004, 3.819, 108.705),
    'OD1': (-3.157, 0.279, 110.121),
    'OD2': (-0.956, -0.518, 109.676),
    'HA': (-2.099, 1.955, 106.778),
    'HB2': (-1.777, 2.418, 109.811),
    'HB3': (-0.467, 1.791, 108.756),
    'HD2': (-0.143, -0.383, 109.187),
}
IDEAL_CCD_CSD = {
    'N': (0.633, 1.636, 0.268),
    'CA': (0.872, 0.203, 0.482),
    'CB': (-0.179, -0.609, -0.279),
    'SG': (-1.833, -0.175, 0.327),
    'C': (2.246, -0.158, -0.021),
    'O': (2.807, 0.561, -0.814),
    'OD1': (-2.165, 1.138, -0.103),
    'OD2': (-2.747, -1.053, -0.516),
    'H': (1.273, 2.195, 0.811),
    'HA': (0.804, -0.022, 1.546),
    'HB2': (-0.111, -0.384, -1.343),
    'HB3': (-0.001, -1.673, -0.120),
    'HD2': (-3.687, -0.946, -0.318),
}
CCD_STEREO = {name: ('R' if name == 'CA' else 'N') for name in csd.TEMPLATE_ATOM_NAMES}


def _pdb_atom(serial, name, resname, chain, resseq, xyz, elem, charge='', rec='ATOM  '):
    aname = f' {name:<3}' if len(name) < 4 else name[:4]
    return (
        f'{rec}{serial:5d} {aname} {resname:>3} {chain}{resseq:4d}    '
        f'{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00          {elem:>2}{charge:>2}\n'
    )


def _minimal_csd_pdb():
    lines = [
        _pdb_atom(1, 'C', 'PHE', 'A', 180, (-0.241, 3.876, 106.817), 'C'),
    ]
    elem_of = {'N': 'N', 'CA': 'C', 'CB': 'C', 'SG': 'S', 'C': 'C', 'O': 'O',
               'OD1': 'O', 'OD2': 'O', 'HA': 'H', 'HB2': 'H', 'HB3': 'H', 'HD2': 'H'}
    for idx, (name, xyz) in enumerate(OBS_7CTM_CSD.items(), start=2):
        lines.append(_pdb_atom(idx, name, 'CSD', 'A', 181, xyz, elem_of[name]))
    lines.append(_pdb_atom(20, 'N', 'HIS', 'A', 182, (-4.496, 2.104, 107.342), 'N'))
    return ''.join(lines).encode('ascii')


class CsdPolicyTests(unittest.TestCase):
    def test_ter_breaks_either_peptide_link(self):
        lines = _minimal_csd_pdb().splitlines(True)
        for i in (1, len(lines)-1):
            with self.assertRaisesRegex(ValueError, 'TER'):
                csd.assemble(b''.join(lines[:i]+[b'TER\n']+lines[i:]), None)

    def test_noop_when_no_csd_present(self):
        pdb = _pdb_atom(1, 'C', 'PHE', 'A', 180, (0.0, 0.0, 0.0), 'C').encode('ascii')
        self.assertEqual(csd.assemble(pdb, None), (pdb, {}, []))

    def test_geometry_accepts_7ctm_sg_sign_disagreement_when_ccd_sg_unspec(self):
        geom = csd.check_geometry(IDEAL_CCD_CSD, OBS_7CTM_CSD, CCD_STEREO)
        self.assertGreater(geom['ca_signed_volume'], 2.0)
        self.assertGreater(geom['ca_ideal_signed_volume'], 2.0)
        self.assertGreater(geom['sg_signed_volume'], 3.5)
        self.assertLess(geom['sg_ideal_signed_volume'], -3.0)
        self.assertFalse(geom['sg_sign_matches_ccd_ideal'])
        self.assertFalse(geom['sg_stereospecified_in_ccd'])

    def test_fail_closed_if_ccd_declares_sg_stereospecified(self):
        bad_stereo = {**CCD_STEREO, 'SG': 'S'}
        with self.assertRaisesRegex(ValueError, 'stereospecified'):
            csd.check_geometry(IDEAL_CCD_CSD, OBS_7CTM_CSD, bad_stereo)

    def test_fail_closed_on_inverted_or_planar_ca(self):
        mirrored = {k: (-v[0], v[1], v[2]) for k, v in OBS_7CTM_CSD.items()}
        with self.assertRaisesRegex(ValueError, 'CA chirality'):
            csd.check_geometry(IDEAL_CCD_CSD, mirrored, CCD_STEREO)
        # Flatten CA into the (N, C, CB) plane.
        n, c, cb = OBS_7CTM_CSD['N'], OBS_7CTM_CSD['C'], OBS_7CTM_CSD['CB']
        flat = {**OBS_7CTM_CSD, 'CA': ((n[0] + c[0] + cb[0]) / 3,
                                       (n[1] + c[1] + cb[1]) / 3,
                                       (n[2] + c[2] + cb[2]) / 3)}
        with self.assertRaisesRegex(ValueError, 'CA chirality|bond'):
            csd.check_geometry(IDEAL_CCD_CSD, flat, CCD_STEREO)

    def test_fail_closed_on_planar_sg(self):
        cb, od1, od2 = OBS_7CTM_CSD['CB'], OBS_7CTM_CSD['OD1'], OBS_7CTM_CSD['OD2']
        # Place SG at the centroid of (CB, OD1, OD2) -> signed volume = 0.
        planar_sg = {**OBS_7CTM_CSD, 'SG': ((cb[0] + od1[0] + od2[0]) / 3,
                                            (cb[1] + od1[1] + od2[1]) / 3,
                                            (cb[2] + od1[2] + od2[2]) / 3)}
        with self.assertRaisesRegex(ValueError, 'planar|bond'):
            csd.check_geometry(IDEAL_CCD_CSD, planar_sg, CCD_STEREO)

    def test_fail_closed_on_missing_or_misplaced_hd2_or_contradictory_so_lengths(self):
        no_hd2 = {k: v for k, v in OBS_7CTM_CSD.items() if k != 'HD2'}
        with self.assertRaisesRegex(ValueError, 'HD2'):
            csd.check_geometry(IDEAL_CCD_CSD, no_hd2, CCD_STEREO)
        # Move HD2 next to OD1 instead of OD2.
        od1 = OBS_7CTM_CSD['OD1']
        bad_hd2 = {**OBS_7CTM_CSD, 'HD2': (od1[0] + 0.96, od1[1], od1[2])}
        with self.assertRaisesRegex(ValueError, 'hydrogen bond|HD2'):
            csd.check_geometry(IDEAL_CCD_CSD, bad_hd2, CCD_STEREO)
        # Swap OD1 and OD2 coordinates while keeping HD2 attached to the shorter S-O oxygen.
        swapped_o = {**OBS_7CTM_CSD, 'OD1': OBS_7CTM_CSD['OD2'], 'OD2': OBS_7CTM_CSD['OD1'],
                     'HD2': (od1[0] - 0.96, od1[1], od1[2])}
        with self.assertRaisesRegex(ValueError, 'contradict HD2 on OD2'):
            csd.check_geometry(IDEAL_CCD_CSD, swapped_o, CCD_STEREO)

    def test_assemble_rejects_metadata_conect_collision_and_bad_flanks(self):
        base = _minimal_csd_pdb()
        with self.assertRaisesRegex(ValueError, 'connectivity metadata'):
            csd.assemble(b'MODRES 7CTM CSD A  181  CYS  MODIFIED RESIDUE\n' + base, None)
        with self.assertRaisesRegex(ValueError, 'explicit CSD connectivity'):
            csd.assemble(base + b'CONECT    5    8\n', None)
        with self.assertRaisesRegex(ValueError, 'tag collision'):
            csd.assemble(base + _pdb_atom(30, 'CA', 'XSD', 'B', 1, (50.0, 50.0, 50.0), 'C').encode('ascii'), None)
        # Remove preceding PHE 180 C -> missing N-side peptide flank.
        no_prev = b'\n'.join(base.splitlines()[1:]) + b'\n'
        with self.assertRaisesRegex(ValueError, 'unique peptide flanks'):
            csd.assemble(no_prev, None)
        # Add competing heavy atom within 1.8 A of SG.
        clash = base + _pdb_atom(40, 'SG', 'CYS', 'B', 99, (-2.282, 0.244, 107.150), 'S').encode('ascii')
        with self.assertRaisesRegex(ValueError, 'competing covalent contact'):
            csd.assemble(clash, None)

    def test_validate_enforces_bonds_links_charges_polar_h_and_hd2_coords(self):
        rec = dict(
            site='CSD A 181 ',
            parent='CSD A 181 ',
            tag='XSD',
            serials={'N': 1, 'CA': 2, 'C': 3, 'O': 4, 'CB': 5, 'SG': 6, 'OD1': 7, 'OD2': 8},
            formal={},
            orders=[
                ['C', 'CA', 'single'], ['C', 'O', 'double'], ['CA', 'CB', 'single'],
                ['CA', 'N', 'single'], ['CB', 'SG', 'single'],
                ['OD1', 'SG', 'double'], ['OD2', 'SG', 'single'],
            ],
            polar=['N', 'OD2'],
            hd2_xyz=OBS_7CTM_CSD['HD2'],
        )
        smap = {i: 100 + i for i in range(1, 9)}
        bonds = {
            (101, 102): ('single', False), (102, 103): ('single', False),
            (103, 104): ('double', False), (102, 105): ('single', False),
            (105, 106): ('single', False), (106, 107): ('double', False),
            (106, 108): ('single', False),
            (99, 101): ('single', False), (103, 120): ('single', False),
            (101, 109): ('single', False), (108, 110): ('single', False),
        }
        meta = {i: (0, 0) for i in range(101, 111)}
        parents = {109: 101, 110: 108}
        hd2_line = _pdb_atom(110, 'HD2', 'XSD', 'A', 181, OBS_7CTM_CSD['HD2'], 'HD')
        csd.validate([dict(rec)], smap, bonds, meta, parents, pdbqt_text=hd2_line)

        # Permuted SG=OD1 / SG-OD2 bond orders must fail.
        swapped_bonds = {**bonds, (106, 107): ('single', False), (106, 108): ('double', False)}
        with self.assertRaisesRegex(ValueError, 'bond mismatch'):
            csd.validate([dict(rec)], smap, swapped_bonds, meta, parents)

        # Missing external peptide link must fail.
        no_ext = {k: v for k, v in bonds.items() if k != (99, 101)}
        with self.assertRaisesRegex(ValueError, 'external CSD link'):
            csd.validate([dict(rec)], smap, no_ext, meta, parents)

        # Non-zero formal charge must fail.
        charged = {**meta, 108: (-1, 0)}
        with self.assertRaisesRegex(ValueError, 'formal charge'):
            csd.validate([dict(rec)], smap, bonds, charged, parents)

        # Missing OD2 proton must fail.
        no_hd2_bonds = {k: v for k, v in bonds.items() if k != (108, 110)}
        with self.assertRaisesRegex(ValueError, 'hydrogen assignment'):
            csd.validate([dict(rec)], smap, no_hd2_bonds, meta, {109: 101})

        # Moved HD2 coordinates in PDBQT output must fail.
        shifted_hd2 = _pdb_atom(110, 'HD2', 'XSD', 'A', 181, (0.0, 0.0, 0.0), 'HD')
        with self.assertRaisesRegex(ValueError, 'HD2 coordinates'):
            csd.validate([dict(rec)], smap, bonds, meta, parents, pdbqt_text=shifted_hd2)


@unittest.skipUnless(
    PINNED and PB2_7CTM_SRC.is_file() and (PB2_RESOURCES / 'ccd/CSD.cif').is_file(),
    'requires pinned chem-venv and local PB2 7CTM dataset',
)
class CsdLivePb2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pi.load_backend()

    def test_ccd_verification_and_tampered_hash_rejected(self):
        elements, ideal, stereo, heavy_graph, full_graph = csd._ccd(PB2_RESOURCES)
        self.assertEqual(stereo['CA'], 'R')
        self.assertEqual(stereo['SG'], 'N')
        self.assertEqual(heavy_graph[csd.lc.edge('SG', 'OD1')], 'double')
        self.assertEqual(heavy_graph[csd.lc.edge('SG', 'OD2')], 'single')
        self.assertEqual(full_graph[csd.lc.edge('OD2', 'HD2')], 'single')
        with tempfile.TemporaryDirectory() as tmp:
            bad_root = Path(tmp)
            (bad_root / 'ccd').mkdir()
            raw = (PB2_RESOURCES / 'ccd/CSD.cif').read_bytes()
            (bad_root / 'ccd/CSD.cif').write_bytes(raw + b'\n')
            with self.assertRaisesRegex(ValueError, 'unqualified CSD CCD'):
                csd._ccd(bad_root)

    def test_7ctm_slice_negative_controls(self):
        base = _minimal_csd_pdb()
        # Removing HD2 must fail closed.
        no_hd2 = b''.join(l for l in base.splitlines(True) if b' HD2 ' not in l)
        with self.assertRaisesRegex(ValueError, 'explicit observed HD2'):
            csd.assemble(no_hd2, PB2_RESOURCES)
        # Renaming HD2 -> HD1 must fail closed.
        hd1 = base.replace(b' HD2 ', b' HD1 ')
        with self.assertRaisesRegex(ValueError, 'unexpected CSD atoms'):
            csd.assemble(hd1, PB2_RESOURCES)
        # Adding leaving OXT must fail closed.
        records = base.splitlines(True)
        records.insert(-1, _pdb_atom(25, 'OXT', 'CSD', 'A', 181, (-4.1, 2.0, 108.5), 'O').encode('ascii'))
        with_oxt = b''.join(records)
        with self.assertRaisesRegex(ValueError, 'terminal CSD'):
            csd.assemble(with_oxt, PB2_RESOURCES)
        # Non-zero formal charge on OD2 must fail closed.
        charged = base.replace(b' 109.676  1.00 20.00           O  \n', b' 109.676  1.00 20.00           O1-\n')
        with self.assertRaisesRegex(ValueError, 'untrusted CSD atom record'):
            csd.assemble(charged, PB2_RESOURCES)
        # HETATM record for CSD must fail closed.
        het = base.replace(b'ATOM      5  SG  CSD', b'HETATM    5  SG  CSD')
        with self.assertRaisesRegex(ValueError, 'untrusted CSD atom record'):
            csd.assemble(het, PB2_RESOURCES)

    @unittest.skipUnless(FIXER_PY.is_file(), 'requires local OpenMM/PDBFixer repair environment')
    def test_7ctm_repaired_both_his_a0_neutral_states_and_native_inspect(self):
        if PB2_7CTM_HDR.is_file():
            hdr = PB2_7CTM_HDR.read_text()
            self.assertIn('MODRES 7CTM CSD A  181  CYS', hdr)
            self.assertIn('REMARK 470     HIS A   0    CG   ND1  CD2  CE1  NE2', hdr)
        raw = PB2_7CTM_SRC.read_bytes()
        selected, _ = filter_pdb(raw, 'standard', (), drop_orphan_h=True, ligand_name='BDP')
        normalized, _, base_variants = normalize(selected)
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            src_pdb = stage / 'selected.pdb'
            mod_pdb = stage / 'modeled.pdb'
            src_pdb.write_bytes(normalized)
            proc = subprocess.run(
                [str(FIXER_PY), str(Path(__file__).resolve().parents[1] / 'fdprep_model.py'),
                 str(src_pdb), str(mod_pdb), '--free-thiol'],
                capture_output=True, text=True, check=True,
                env={**os.environ, 'OPENMM_CPU_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'},
            )
            repair_info = json.loads(proc.stdout)
            self.assertEqual(repair_info['source_sha256'], pi.sha256(normalized))
            working = mod_pdb.read_bytes()
            polymer, templates, decisions = csd.assemble(working, PB2_RESOURCES)
            self.assertEqual(set(templates), {csd.TAG})
            self.assertEqual(len(decisions), 1)
            rec = decisions[0]
            self.assertEqual(rec['site'], 'CSD A 181 ')
            self.assertEqual(rec['tag'], 'XSD')
            self.assertEqual(rec['flanks']['prev_site'], 'PHE A 180 ')
            self.assertEqual(rec['flanks']['next_site'], 'HIS A 182 ')
            self.assertFalse(rec['geometry']['sg_sign_matches_ccd_ideal'])
            self.assertFalse(rec['geometry']['sg_stereospecified_in_ccd'])
            # Never substitutes CYS at A 181.
            self.assertNotIn(b'CYS A 181 ', polymer)
            self.assertEqual(polymer.count(b'XSD A 181 '), 12)

            from meeko import chemtempgen
            ccd_index = json.loads((PB2_RESOURCES / 'ccd.json').read_text())

            def local_ccd(component, **kwargs):
                path = PB2_RESOURCES / 'ccd' / f'{component}.cif'
                entry = ccd_index[component]
                if pi.sha256(path.read_bytes()) != entry['sha256']:
                    raise ValueError(f'CCD mismatch for {component}')
                return str(path)

            for his_state in ('HID', 'HIE'):
                variants = cli._histidine_overrides(working, [f'A:0={his_state}'], base_variants)
                with patch.object(chemtempgen, 'fetch_from_pdb', local_ccd):
                    text, bonds, parents, metadata, info = meeko_receptor.convert(
                        polymer, variants=variants, extra_templates=templates,
                    )
                self.assertEqual(info['templates']['A:0'], his_state)
                self.assertEqual(info['templates']['A:181'], 'XSD')
                self.assertFalse(info['omitted_residues'])
                serial_map, unassigned = cli.heavy_atom_map(working, text, metadata)
                self.assertEqual(unassigned, [])
                self.assertEqual(len(serial_map), info['heavy_atoms'])
                step_decisions = [dict(rec)]
                csd.validate(step_decisions, serial_map, bonds, metadata, parents, pdbqt_text=text)
                if PB2_FD_BIN.is_file():
                    sub = stage / his_state
                    sub.mkdir()
                    cli.emit(sub, 'receptor', 'receptor', text, f'test-csd-{his_state}', parents, bonds, metadata)
                    res = subprocess.run(
                        [str(PB2_FD_BIN), 'inspect-prepared', str(sub / 'receptor.fdmol')],
                        capture_output=True, text=True,
                    )
                    self.assertEqual(res.returncode, 0, msg=res.stderr)


if __name__ == '__main__':
    unittest.main()
