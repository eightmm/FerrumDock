"""Offline unit tests and env-gated live integration tests for tools/fdprep_ztl.py."""
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_ztl as ztl
import fdprep_cli as cli

HAS_NUMPY_SCIPY = (
    importlib.util.find_spec('numpy') is not None
    and importlib.util.find_spec('scipy') is not None
)


class ZtlOfflineTests(unittest.TestCase):
    def test_rejects_unverified_source_and_header(self):
        with self.assertRaisesRegex(ValueError, 'unverified source'):
            ztl.prepare(b'HEADER 7ZTL\n', 'missing-header', Path('.'))
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'bad.pdb'
            bad.write_bytes(b'HEADER 7ZTL\n')
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                ztl._pinned(bad, ztl.HEADER)

    @unittest.skipUnless(HAS_NUMPY_SCIPY, 'numpy and scipy required')
    def test_gln335_flip_preserves_bond_lengths_and_rejects_clash(self):
        def atom(ser, name, res, x, y, z, elem):
            return f'ATOM  {ser:5d}  {name:<3} {res}   {x:8.3f}{y:8.3f}{z:8.3f}  1.00 50.00           {elem:>2}  '

        atoms = {
            1682: atom(1682, 'CG', 'GLN A 335 ', -55.333, 23.032, 19.371, 'C'),
            1683: atom(1683, 'CD', 'GLN A 335 ', -56.273, 22.030, 19.982, 'C'),
            1684: atom(1684, 'OE1', 'GLN A 335 ', -56.281, 21.851, 21.199, 'O'),
            1685: atom(1685, 'NE2', 'GLN A 335 ', -57.133, 21.451, 19.171, 'N'),
            2235: atom(2235, 'NZ', 'LYS B  85 ', -57.303, 21.396, 16.296, 'N'),
        }
        flip = ztl._gln335_flip(atoms)
        self.assertEqual(flip['method'], 'rigid-chi3-180deg-about-CG-CD')
        self.assertAlmostEqual(flip['OE1']['CD_bond_A'], 1.2304, places=3)
        self.assertAlmostEqual(flip['NE2']['CD_bond_A'], 1.3166, places=3)
        self.assertLess(flip['raw_NE2_to_LYS_B85_NZ_A'], 2.90)

        # Placing a foreign heavy atom directly on the flipped OE1 site must fail closed.
        clashing = dict(atoms)
        nx, ny, nz = flip['OE1']['after']
        clashing[9999] = atom(9999, 'CA', 'ALA A 999 ', nx + 0.5, ny, nz, 'C')
        with self.assertRaisesRegex(ValueError, 'heavy clash'):
            ztl._gln335_flip(clashing)

    @unittest.skipUnless(HAS_NUMPY_SCIPY, 'numpy and scipy required')
    def test_resolve_hydroxyls_rotates_only_oh_and_rejects_non_oh_clash(self):
        # Synthetic C-O-H clashing with a fixed N-H at 1.1 A; rotating OH by 180 deg clears it.
        lines = [
            'ATOM      1  CB  SER A   1       0.000   0.000   0.000  1.00  0.00    +0.100 C ',
            'ATOM      2  OG  SER A   1       1.430   0.000   0.000  1.00  0.00    -0.400 OA',
            'ATOM      3  HG  SER A   1       1.760   0.900   0.000  1.00  0.00    +0.200 HD',
            'ATOM      4  N   ALA A   2       1.760   3.000   0.000  1.00  0.00    -0.300 N ',
            'ATOM      5  H   ALA A   2       1.760   2.000   0.000  1.00  0.00    +0.160 HD',
        ]
        text = '\n'.join(lines) + '\n'
        bonds = {(1, 2): ('single', False), (2, 3): ('single', False), (4, 5): ('single', False)}
        parents = {3: 2, 5: 4}
        rec = {}
        fixed = ztl.resolve_hydroxyls(text, bonds, parents, rec)
        self.assertEqual(len(rec['modeled_oh_moves']), 1)
        self.assertGreaterEqual(rec['min_polar_H_H_A'], 1.60)
        self.assertIn('ATOM      3  HG', fixed)

        # Two fixed N-H hydrogens clashing (no rotatable OH) must raise ValueError.
        bad_lines = [
            'ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00    -0.300 N ',
            'ATOM      2  H   ALA A   1       1.000   0.000   0.000  1.00  0.00    +0.160 HD',
            'ATOM      3  N   ALA A   2       3.000   0.000   0.000  1.00  0.00    -0.300 N ',
            'ATOM      4  H   ALA A   2       2.000   0.000   0.000  1.00  0.00    +0.160 HD',
        ]
        with self.assertRaisesRegex(ValueError, 'unresolved short polar H pair'):
            ztl.resolve_hydroxyls('\n'.join(bad_lines) + '\n', {(1, 2): ('single', False), (3, 4): ('single', False)},
                                  {2: 1, 4: 3}, {})

    def test_validate_rejects_unverified_raw_source(self):
        with self.assertRaisesRegex(ValueError, 'raw source identity'):
            ztl.validate(b'WRONG', b'', '', {}, {}, {}, {}, [], {}, {})


class ZtlLiveTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('FDPREP_ZTL_ROOT'), 'pinned PB2 7ZTL and chemistry environment required')
    def test_live_end_to_end_and_negative_controls(self):
        root = Path(os.environ['FDPREP_ZTL_ROOT'])
        raw = (root / 'source/inputs/7ZTL_BCN/7ZTL_BCN_protein.pdb').read_bytes()
        header = root / 'research09/7ZTL.pdb'
        ccd = root / 'resources'
        binary = Path(os.environ.get('FDPREP_BINARY', 'target/release/ferrumdock'))
        repair_py = Path(os.environ.get(
            'FDPREP_REPAIR_PYTHON',
            str(Path.home() / '.local/share/mamba/envs/unidock2/bin/python'),
        ))
        fixture_lig = Path(__file__).resolve().parents[2] / 'fixtures/pdb_complexes/3ptb/ligand.fdmol'

        ztl.pi.load_backend()
        import fdprep_crosslinks as xlink
        import fdprep_names as names_mod
        import fdprep_policy as pol
        import fdprep_residues as res_mod
        from meeko import chemtempgen
        from meeko_receptor import convert

        # Negative control 1: wrong header must fail closed.
        with tempfile.TemporaryDirectory() as tmp:
            bad_hdr = Path(tmp) / 'bad.pdb'
            bad_hdr.write_bytes(header.read_bytes() + b' ')
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                ztl.prepare(raw, bad_hdr, ccd)

        # Negative control 2: unmodified strict crosslinks must still reject LYS B85 NZ 1+.
        selected_strict, _ = pol.filter_pdb(raw, 'biological', drop_orphan_h=True, ligand_name='BCN')
        with self.assertRaisesRegex(ValueError, 'explicit charge 1\\+ conflicts'):
            xlink.assemble_checked(selected_strict, ccd)

        # Full live preparation + native verification + validate() negative controls.
        selection_input, ztl_variants, adp_bonds, rec = ztl.prepare(raw, header, ccd)
        selected, _ = pol.filter_pdb(selection_input, 'biological', drop_orphan_h=True, ligand_name='BCN')
        normalized, _, variants = names_mod.normalize(selected)
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            src_pdb, mod_pdb = stage / 'selected.pdb', stage / 'modeled.pdb'
            src_pdb.write_bytes(normalized)
            subprocess.run(
                [str(repair_py), str(Path(__file__).resolve().parents[1] / 'fdprep_model.py'), str(src_pdb), str(mod_pdb)],
                check=True, capture_output=True, text=True,
                env={**os.environ, 'OPENMM_CPU_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'},
            )
            working = mod_pdb.read_bytes()
            variants.update(ztl_variants)
            polymer, ions = cli._ions(working, True)
            used = {}
            polymer, x_tpls, crosslinks = xlink.assemble_checked(polymer, ccd)
            for s in crosslinks:
                used.update(s['linker']['ccd'])

            def local(comp, **kwargs):
                p = ccd / 'ccd' / f'{comp}.cif'
                used[comp] = ztl.pi.sha256(p.read_bytes())
                return str(p)

            with patch.object(chemtempgen, 'fetch_from_pdb', local):
                text, bonds, parents, metadata, info = convert(
                    polymer, variants=variants, extra_templates=x_tpls, scoped_padders=xlink.padders(),
                )
            text = ztl.resolve_hydroxyls(text, bonds, parents, rec)
            for line in ions:
                elem = line[76:78].strip().title()
                q, ser = pol.IONS[elem], len(metadata) + 1
                text = text.rstrip('\n') + '\n' + f'HETATM{ser:5}' + line[11:66] + f'    {q:+6.3f} {elem}\n'
                metadata[ser] = (q, 0)
            sm, _ = cli.heavy_atom_map(working, text, metadata)
            self.assertFalse(info['omitted_residues'])
            self.assertEqual(len(sm), 2360)
            xlink.validate(crosslinks, sm, bonds, metadata, parents)
            ztl.validate(raw, working, text, sm, bonds, metadata, parents, crosslinks, adp_bonds, rec)
            self.assertFalse(res_mod.reconcile(selected, working)['repaired']['incomplete'])
            self.assertEqual(len(rec['modeled_oh_moves']), 4)
            self.assertGreaterEqual(rec['min_polar_H_H_A'], 1.60)
            self.assertEqual(len(rec['charge_differences']), 27)

            # Emit and test native inspect-prepared + Vina direct load smoke + AD4 rejection.
            options = 'pb2-308-ion02 fdprep-v2 preset=biological ztl_model=' + ztl.POLICY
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
            ad4 = subprocess.run(
                [str(binary), 'score-complex', '--receptor', str(stage / 'receptor.fdmol'),
                 '--ligand', str(fixture_lig), '--mode', 'direct', '--backend', 'cpu', '--scoring', 'ad4'],
                capture_output=True, text=True,
            )
            self.assertNotEqual(ad4.returncode, 0)

            # Negative controls on validate(): broken amide bond, spurious metal bond, HIS A306 charge.
            bad_bonds = dict(bonds)
            del bad_bonds[tuple(sorted((sm[2235], sm[2322])))]
            with self.assertRaisesRegex(ValueError, 'LYS B85 NZ -- JWG C1'):
                ztl.validate(raw, working, text, sm, bad_bonds, metadata, parents, crosslinks, adp_bonds, rec)

            bad_metal_bonds = dict(bonds)
            bad_metal_bonds[tuple(sorted((sm[2296], sm[2270])))] = ('single', False)
            with self.assertRaisesRegex(ValueError, 'spurious covalent bond on metal'):
                ztl.validate(raw, working, text, sm, bad_metal_bonds, metadata, parents, crosslinks, adp_bonds, rec)

            bad_meta = dict(metadata)
            bad_meta[sm[2235]] = (1, 0)
            with self.assertRaisesRegex(ValueError, 'neutral amide'):
                ztl.validate(raw, working, text, sm, bonds, bad_meta, parents, crosslinks, adp_bonds, rec)


if __name__ == '__main__':
    unittest.main()
