from importlib import metadata
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_histidine as fh


def _has_pinned_openmm() -> bool:
    try:
        return metadata.version('openmm') == fh.PINNED_OPENMM
    except metadata.PackageNotFoundError:
        return False


def _pdb_line(
    serial: int,
    name: str,
    resname: str,
    chain: str,
    resseq: int,
    pos: tuple[float, float, float],
    element: str,
    *,
    het: bool = False,
    icode: str = ' ',
    altloc: str = ' ',
) -> str:
    rec = 'HETATM' if het else 'ATOM  '
    atom_field = f'{name:>4}' if len(name) == 4 else f' {name:<3}'
    x, y, z = pos
    return (
        f'{rec}{serial:5d} {atom_field}{altloc}{resname:>3} {chain}{resseq:4d}{icode}   '
        f'{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {element:>2}  \n'
    )


def _his_atoms(
    *,
    resname: str = 'HIS',
    chain: str = 'A',
    resseq: int = 80,
    icode: str = ' ',
    het: bool = False,
    omit: set[str] = frozenset(),
    extra: tuple[tuple[str, tuple[float, float, float], str], ...] = (),
) -> list[str]:
    # Planar imidazole ring in z = 0 plane:
    #   CG=(0.000, 0.000, 0.000)
    #   ND1=(0.720, 1.180, 0.000) -> estimated HD1 points roughly along (-0.10, +0.99, 0) -> (~0.62, 2.17, 0)
    #   CD2=(0.880, -1.040, 0.000)
    #   CE1=(2.010, 0.840, 0.000)
    #   NE2=(2.140, -0.490, 0.000) -> estimated HE2 points roughly along (+0.95, -0.32, 0) -> (~3.09, -0.81, 0)
    base = [
        ('N', (-3.480, 0.760, 1.217), 'N'),
        ('CA', (-2.022, 0.760, 1.217), 'C'),
        ('C', (-1.471, 2.180, 1.217), 'C'),
        ('O', (-2.229, 3.150, 1.217), 'O'),
        ('CB', (-1.494, 0.000, 0.000), 'C'),
        ('CG', (0.000, 0.000, 0.000), 'C'),
        ('ND1', (0.720, 1.180, 0.000), 'N'),
        ('CD2', (0.880, -1.040, 0.000), 'C'),
        ('CE1', (2.010, 0.840, 0.000), 'C'),
        ('NE2', (2.140, -0.490, 0.000), 'N'),
    ]
    lines = []
    serial = 1
    for name, pos, elem in base:
        if name in omit:
            continue
        lines.append(_pdb_line(serial, name, resname, chain, resseq, pos, elem, het=het, icode=icode))
        serial += 1
    for name, pos, elem in extra:
        lines.append(_pdb_line(serial, name, resname, chain, resseq, pos, elem, het=het, icode=icode))
        serial += 1
    return lines


def _neighbor_residue(
    start_serial: int,
    resname: str,
    chain: str,
    resseq: int,
    atoms: tuple[tuple[str, tuple[float, float, float], str], ...],
    *,
    het: bool = False,
) -> list[str]:
    return [
        _pdb_line(start_serial + idx, name, resname, chain, resseq, pos, elem, het=het)
        for idx, (name, pos, elem) in enumerate(atoms)
    ]


def _make_pdb(*groups: list[str], tail: str = '') -> bytes:
    body = ''.join(''.join(g) for g in groups) + tail + 'END\n'
    return body.encode('ascii')


# Acceptor O positioned along ND1 -> HD1 at ~2.80 A from ND1
ND1_ACCEPTOR_POS = (0.500, 3.970, 0.000)
# Acceptor O positioned along NE2 -> HE2 at ~2.80 A from NE2
NE2_ACCEPTOR_POS = (4.800, -1.400, 0.000)
# Non-H-bonding standard protein neighbor atom within 6.0 A context cutoff (but > 3.5 A from ND1/NE2)
NEUTRAL_CONTEXT_POS = (0.000, 0.000, 4.500)


class HistidinePolicyUnitTests(unittest.TestCase):
    def test_key_and_ph_validation(self):
        self.assertEqual(fh.parse_key('A:80'), ('A', 80, ''))
        self.assertEqual(fh.parse_key('B:12A'), ('B', 12, 'A'))
        self.assertEqual(fh.parse_key('A:-5'), ('A', -5, ''))
        for bad_key in ('', '80', 'A:', ':80', 'A:080', 'A:+80', 'AB:80', 'A:80=HIE', 'A:80AA'):
            with self.subTest(bad_key=bad_key), self.assertRaises(ValueError):
                fh.parse_key(bad_key)
        for bad_ph in (-0.1, 14.1, float('nan'), float('inf'), float('-inf'), True):
            with self.subTest(bad_ph=bad_ph), self.assertRaises(ValueError):
                fh.validate_ph(bad_ph)

    def test_rejects_non_his_aliases_incomplete_ring_and_ring_hydrogens(self):
        nd1_nbr = _neighbor_residue(50, 'ASP', 'B', 10, (('OD1', ND1_ACCEPTOR_POS, 'O'),))

        # Already-specified aliases or non-HIS residues
        for resname in ('HID', 'HIE', 'HIP', 'HSD', 'HSE', 'HSP', 'HIN', 'ALA'):
            src = _make_pdb(_his_atoms(resname=resname), nd1_nbr)
            with self.subTest(resname=resname), self.assertRaises(ValueError):
                fh.analyze_histidine(src, 'A:80', 7.4)

        # HETATM HIS
        with self.assertRaisesRegex(ValueError, 'ATOM record'):
            fh.analyze_histidine(_make_pdb(_his_atoms(het=True), nd1_nbr), 'A:80', 7.4)

        # Missing each imidazole ring atom
        for missing in ('CG', 'ND1', 'CD2', 'CE1', 'NE2'):
            src = _make_pdb(_his_atoms(omit={missing}), nd1_nbr)
            with self.subTest(missing=missing), self.assertRaisesRegex(ValueError, 'missing imidazole ring'):
                fh.analyze_histidine(src, 'A:80', 7.4)

        # Existing HD1, HE2, or renamed hydrogen bonded to ND1
        for extra_h in (
            ('HD1', (0.620, 2.170, 0.000), 'H'),
            ('HE2', (3.090, -0.810, 0.000), 'H'),
            ('HX1', (0.620, 2.170, 0.000), 'H'),
        ):
            src = _make_pdb(_his_atoms(extra=(extra_h,)), nd1_nbr)
            with self.subTest(extra_h=extra_h[0]), self.assertRaisesRegex(ValueError, 'hydrogen'):
                fh.analyze_histidine(src, 'A:80', 7.4)

        # Nonstandard heavy atom on HIS
        src = _make_pdb(_his_atoms(extra=(('CM1', (0.000, 3.000, 0.000), 'C'),)), nd1_nbr)
        with self.assertRaisesRegex(ValueError, 'nonstandard heavy atom'):
            fh.analyze_histidine(src, 'A:80', 7.4)

    def test_rejects_near_metals_and_nonstandard_local_environment(self):
        nd1_nbr = _neighbor_residue(50, 'ASP', 'B', 10, (('OD1', ND1_ACCEPTOR_POS, 'O'),))

        # Near metal within 3.5 A (even at pH <= 6.5)
        near_zn = _neighbor_residue(80, 'ZN', 'C', 200, (('ZN', (3.900, -0.490, 0.000), 'ZN'),), het=True)
        for ph in (7.4, 5.5):
            with self.subTest(ph=ph), self.assertRaisesRegex(ValueError, 'near metal'):
                fh.analyze_histidine(_make_pdb(_his_atoms(), nd1_nbr, near_zn), 'A:80', ph)

        # Nonstandard local residues within 3.5 A (HETATM ligand, water, modified amino acid)
        for resname, het, elem in (('LIG', True, 'C'), ('HOH', True, 'O'), ('MSE', False, 'C')):
            near_nstd = _neighbor_residue(80, resname, 'C', 201, (('X1', (3.900, -0.490, 0.000), elem),), het=het)
            with self.subTest(resname=resname), self.assertRaisesRegex(ValueError, 'nonstandard residue'):
                fh.analyze_histidine(_make_pdb(_his_atoms(), nd1_nbr, near_nstd), 'A:80', 7.4)

    def test_rejects_conflicts_silent_fallback_and_record_hazards(self):
        nd1_nbr = _neighbor_residue(50, 'ASP', 'B', 10, (('OD1', ND1_ACCEPTOR_POS, 'O'),))
        ne2_nbr = _neighbor_residue(60, 'GLU', 'B', 11, (('OE1', NE2_ACCEPTOR_POS, 'O'),))
        neutral_nbr = _neighbor_residue(70, 'ALA', 'B', 12, (('CA', NEUTRAL_CONTEXT_POS, 'C'),))

        # Both ND1 and NE2 have H-bond acceptors -> conflict
        with self.assertRaisesRegex(ValueError, 'conflicting H-bond'):
            fh.analyze_histidine(_make_pdb(_his_atoms(), nd1_nbr, ne2_nbr), 'A:80', 7.4)

        # Neither ND1 nor NE2 has an H-bond acceptor at pH 7.4 -> refuse silent OpenMM HID fallback
        with self.assertRaisesRegex(ValueError, 'silent HID fallback'):
            fh.analyze_histidine(_make_pdb(_his_atoms(), neutral_nbr), 'A:80', 7.4)

        amide = _neighbor_residue(50, 'ALA', 'B', 10, (('N', ND1_ACCEPTOR_POS, 'N'),))
        with self.assertRaisesRegex(ValueError, 'silent HID fallback'):
            fh.analyze_histidine(_make_pdb(_his_atoms(), amide), 'A:80', 7.4)

        # No local standard-protein environment at all -> rejected even at pH 5.5
        with self.assertRaisesRegex(ValueError, 'no explicit standard-protein local environment'):
            fh.analyze_histidine(_make_pdb(_his_atoms()), 'A:80', 5.5)

        # Explicit proton steric clash at estimated HD1 position
        clash_h = _neighbor_residue(90, 'ASN', 'B', 13, (('HD21', (0.620, 2.250, 0.000), 'H'),))
        with self.assertRaisesRegex(ValueError, 'hydrogen clash conflict'):
            fh.analyze_histidine(_make_pdb(_his_atoms(), nd1_nbr, clash_h), 'A:80', 7.4)

        # LINK, MODRES, cross-residue CONECT, MODEL, altloc
        link_line = 'LINK         NE2 HIS A  80                 OD1 ASP B  10     1555   1555  2.80\n'
        with self.assertRaisesRegex(ValueError, 'LINK'):
            fh.analyze_histidine(_make_pdb(_his_atoms(), nd1_nbr, tail=link_line), 'A:80', 7.4)

        modres_line = 'MODRES 1ABC HIS A   80  HIS  MODIFIED\n'
        with self.assertRaisesRegex(ValueError, 'MODRES'):
            fh.analyze_histidine(_make_pdb(_his_atoms(), nd1_nbr, tail=modres_line), 'A:80', 7.4)

        conect_line = 'CONECT   10   50\n'
        with self.assertRaisesRegex(ValueError, 'CONECT'):
            fh.analyze_histidine(_make_pdb(_his_atoms(), nd1_nbr, tail=conect_line), 'A:80', 7.4)

        model_src = b'MODEL        1\n' + _make_pdb(_his_atoms(), nd1_nbr)
        with self.assertRaisesRegex(ValueError, 'single PDB model'):
            fh.analyze_histidine(model_src, 'A:80', 7.4)

    def test_version_pin_and_unrecognized_or_mismatched_openmm_variant(self):
        nd1_nbr = _neighbor_residue(50, 'ASP', 'B', 10, (('OD1', ND1_ACCEPTOR_POS, 'O'),))
        src = _make_pdb(_his_atoms(), nd1_nbr)

        with patch.object(fh.metadata, 'version', return_value='8.6.1'):
            with self.assertRaisesRegex(ValueError, 'expected openmm 8.6.0'):
                fh.resolve_histidine(src, 'A:80', 7.4)

        with patch.object(fh.metadata, 'version', side_effect=metadata.PackageNotFoundError('openmm')):
            with self.assertRaisesRegex(ValueError, 'not installed'):
                fh.resolve_histidine(src, 'A:80', 7.4)

        for bad_variant in (None, 'HIN', 'UNK', [('HD1', 'ND1')]):
            with (
                self.subTest(bad_variant=bad_variant),
                patch.object(fh, 'check_openmm_version', return_value='8.6.0'),
                patch.object(fh, '_run_openmm_variant', return_value=bad_variant),
                self.assertRaisesRegex(ValueError, 'unrecognized OpenMM histidine variant'),
            ):
                fh.resolve_histidine(src, 'A:80', 7.4)

        with (
            patch.object(fh, 'check_openmm_version', return_value='8.6.0'),
            patch.object(fh, '_run_openmm_variant', return_value='HIE'),
            self.assertRaisesRegex(ValueError, 'disagrees with explicit local environment'),
        ):
            fh.resolve_histidine(src, 'A:80', 7.4)


@unittest.skipUnless(_has_pinned_openmm(), 'requires pinned openmm 8.6.0')
class PinnedOpenMMIntegrationTests(unittest.TestCase):
    def test_resolves_hid_hie_and_hip_deterministically_with_real_openmm(self):
        nd1_nbr = _neighbor_residue(50, 'ASP', 'B', 10, (('OD1', ND1_ACCEPTOR_POS, 'O'),))
        ne2_nbr = _neighbor_residue(60, 'GLU', 'B', 11, (('OE1', NE2_ACCEPTOR_POS, 'O'),))
        neutral_nbr = _neighbor_residue(70, 'ALA', 'B', 12, (('CA', NEUTRAL_CONTEXT_POS, 'C'),))
        distant_zn = _neighbor_residue(90, 'ZN', 'C', 200, (('ZN', (20.0, 20.0, 20.0), 'ZN'),), het=True)

        hid_src = _make_pdb(_his_atoms(), nd1_nbr, distant_zn)
        hid_1 = fh.resolve_histidine(hid_src, 'A:80', 7.4)
        hid_2 = fh.resolve_histidine(hid_src, 'A:80', 7.4)
        self.assertEqual(hid_1, hid_2)
        self.assertEqual(hid_1['key'], 'A:80')
        self.assertEqual(hid_1['state'], 'HID')
        self.assertEqual(hid_1['ph'], 7.4)
        self.assertEqual(hid_1['decision_basis'], 'hbond_nd1')
        self.assertEqual(hid_1['tools'], {'openmm': '8.6.0'})
        self.assertEqual(hid_1['platform'], 'CPU')
        self.assertFalse(hid_1['coordinates_used'])

        hie_src = _make_pdb(_his_atoms(icode='A'), ne2_nbr)
        hie = fh.resolve_histidine(hie_src, 'A:80A', 7.4)
        self.assertEqual(hie['key'], 'A:80A')
        self.assertEqual(hie['state'], 'HIE')
        self.assertEqual(hie['decision_basis'], 'hbond_ne2')

        hip_src = _make_pdb(_his_atoms(), neutral_nbr)
        for ph in (5.5, 6.5):
            hip = fh.resolve_histidine(hip_src, 'A:80', ph)
            self.assertEqual(hip['state'], 'HIP')
            self.assertEqual(hip['decision_basis'], 'ph_le_6.5')

    def test_cli_json_output_and_rejection_exit_code(self):
        script = Path(__file__).resolve().parents[1] / 'fdprep_histidine.py'
        ne2_nbr = _neighbor_residue(60, 'GLU', 'B', 11, (('OE1', NE2_ACCEPTOR_POS, 'O'),))
        neutral_nbr = _neighbor_residue(70, 'ALA', 'B', 12, (('CA', NEUTRAL_CONTEXT_POS, 'C'),))

        with tempfile.TemporaryDirectory() as tmp:
            good_pdb = Path(tmp) / 'good.pdb'
            good_pdb.write_bytes(_make_pdb(_his_atoms(), ne2_nbr))
            proc = subprocess.run(
                [sys.executable, str(script), str(good_pdb), 'A:80', '7.4'],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload['key'], 'A:80')
            self.assertEqual(payload['state'], 'HIE')
            self.assertEqual(payload['ph'], 7.4)
            self.assertFalse(payload['coordinates_used'])
            self.assertTrue(payload['limits'])

            fallback_pdb = Path(tmp) / 'fallback.pdb'
            fallback_pdb.write_bytes(_make_pdb(_his_atoms(), neutral_nbr))
            bad = subprocess.run(
                [sys.executable, str(script), str(fallback_pdb), 'A:80', '7.4'],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertEqual(bad.stdout.strip(), '')
            self.assertIn('silent HID fallback', bad.stderr)


if __name__ == '__main__':
    unittest.main()
