"""Offline unit tests and env-gated live integration tests for tools/fdprep_pri.py."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_pri as pri
import fdprep_glycan as gly
import fdprep_cli as cli

HAS_NUMPY = importlib.util.find_spec('numpy') is not None


class PriOfflineTests(unittest.TestCase):
    def test_global_glycan_link_range_is_untouched(self):
        self.assertEqual(gly.LINK_RANGE_A, (1.20, 1.65))

    def test_rejects_unverified_source_and_header(self):
        with self.assertRaisesRegex(ValueError, 'unverified source'):
            pri.prepare(b'HEADER 7PRI\n', 'missing-header', Path('.'))
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'bad.cif'
            bad.write_bytes(b'data_7PRI\n')
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                pri._pinned(bad, pri.HEADER)

    def test_strip_for_meeko_removes_only_nag_b405_and_its_conects(self):
        def hline(ser, name, res):
            return f'HETATM{ser:5d}  {name:<3} {res}       1.000   2.000   3.000  1.00 30.00           C  \n'

        lines = [
            'ATOM   3712  ND2 ASN B 203       0.000   0.000   0.000  1.00 40.00           N  \n',
            *[hline(4559 + i, f'C{i+1}' if i < 6 else f'O{i-4}', 'NAG B 405 ') for i in range(14)],
            'CONECT 3712 4559\n',
            'CONECT 4559 3712 4560\n',
            'CONECT 4560 4559\n',
            'CONECT  100  101\n',
        ]
        view, removed = pri.strip_for_meeko(''.join(lines).encode('ascii'))
        self.assertEqual(len(removed), 14)
        text = view.decode('ascii')
        self.assertIn('ASN B 203', text)
        self.assertNotIn('NAG B 405', text)
        self.assertNotIn('4559', text)
        self.assertIn('CONECT  100  101', text)

        # Wrong count of NAG B405 atoms must fail closed.
        with self.assertRaisesRegex(ValueError, 'expected 14 NAG B405'):
            pri.strip_for_meeko(''.join(lines[:5]).encode('ascii'))

    @unittest.skipUnless(HAS_NUMPY, 'numpy required')
    def test_nag_stereochemistry_rejects_inverted_c1_anomer(self):
        def rec(ser, name, x, y, z):
            return f'HETATM{ser:5d}  {name:<3} NAG B 405    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 30.00           C  '

        # Construct a synthetic chair-like geometry where C1..C5 have valid (+,-,+,-,+) signed volumes.
        atoms = {
            1: rec(1, 'C1', 0.0, 0.0, 0.0),
            2: rec(2, 'O5', 1.4, 0.0, 0.0),
            3: rec(3, 'C2', 0.0, 1.5, 0.0),
            4: rec(4, 'C3', 0.0, 1.5, 1.5),
            5: rec(5, 'C4', 1.5, 1.5, 1.5),
            6: rec(6, 'C5', 1.5, 0.0, 1.5),
            7: rec(7, 'N2', 1.5, 1.5, 0.0),
            8: rec(8, 'O3', 0.0, 0.0, 1.5),
            9: rec(9, 'O4', 1.5, 1.5, 0.0),
            10: rec(10, 'C6', 0.0, 0.0, 1.5),
            99: rec(99, 'ND2', 0.0, 0.0, 2.0),
        }
        nag_map = {'C1': 1, 'O5': 2, 'C2': 3, 'C3': 4, 'C4': 5, 'C5': 6, 'N2': 7, 'O3': 8, 'O4': 9, 'C6': 10}
        vols = pri._nag_stereochemistry(atoms, nag_map, 99)
        self.assertGreater(vols['C1'], 1.0)
        # Inverting ND2 across C1-O5-C2 plane (alpha anomer) must be rejected.
        inverted = {**atoms, 99: rec(99, 'ND2', 0.0, 0.0, -2.0)}
        with self.assertRaisesRegex(ValueError, 'stereochemistry check failed at C1'):
            pri._nag_stereochemistry(inverted, nag_map, 99)

    def test_validate_rejects_unverified_raw_source(self):
        with self.assertRaisesRegex(ValueError, 'raw source identity'):
            pri.validate(b'WRONG', b'', '', {}, {}, {}, {}, [], {}, {})


class PriLiveTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('FDPREP_PRI_ROOT'), 'pinned PB2 7PRI and chemistry environment required')
    def test_live_end_to_end_and_negative_controls(self):
        root = Path(os.environ['FDPREP_PRI_ROOT'])
        raw = (root / 'source/inputs/7PRI_7TI/7PRI_7TI_protein.pdb').read_bytes()
        header = root / 'research09/7PRI.cif'
        ccd = root / 'resources'
        binary = Path(os.environ.get('FDPREP_BINARY', 'target/release/ferrumdock'))
        repair_py = Path(os.environ.get(
            'FDPREP_REPAIR_PYTHON',
            str(Path.home() / '.local/share/mamba/envs/unidock2/bin/python'),
        ))
        fixture_lig = Path(__file__).resolve().parents[2] / 'fixtures/pdb_complexes/3ptb/ligand.fdmol'

        pri.pi.load_backend()
        import fdprep_names as names_mod
        import fdprep_policy as pol
        import fdprep_residues as res_mod
        from meeko import chemtempgen
        from meeko_receptor import convert

        # Negative control 1: wrong header digest must fail closed.
        with tempfile.TemporaryDirectory() as tmp:
            bad_hdr = Path(tmp) / 'bad.cif'
            bad_hdr.write_bytes(header.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                pri.prepare(raw, bad_hdr, ccd)

        # Negative control 2: global unmodified fdprep_glycan still rejects 2.184 A NAG B405.
        selected, _ = pol.filter_pdb(raw, 'biological', drop_orphan_h=True, ligand_name='7TI')
        self.assertEqual(gly.LINK_RANGE_A, (1.20, 1.65))
        with self.assertRaisesRegex(ValueError, 'unexpected glycosidic bond length 2.184'):
            gly.assemble_if_present(selected, ccd)

        # Full live preparation + native verification + validate() negative controls.
        pri_variants, nag_ccd, rec = pri.prepare(raw, header, ccd)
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
            variants.update(pri_variants)
            polymer, nag405_lines = pri.strip_for_meeko(working)
            polymer, g_tpls, glycans = gly.assemble_if_present(polymer, ccd)
            self.assertEqual(len(glycans), 4)

            def local(comp, **kwargs):
                return str(ccd / 'ccd' / f'{comp}.cif')

            with patch.object(chemtempgen, 'fetch_from_pdb', local):
                text, bonds, parents, metadata, info = convert(polymer, variants=variants, extra_templates=g_tpls)
            text, bonds, parents, metadata, added_heavy, added_res = pri.restore(
                working, text, bonds, parents, metadata, nag405_lines, nag_ccd, rec,
            )
            self.assertEqual((added_heavy, added_res), (14, 1))
            sm, _ = cli.heavy_atom_map(working, text, metadata)
            self.assertFalse(info['omitted_residues'])
            self.assertEqual(len(sm), 4568)
            gly.validate(glycans, sm, bonds, metadata, parents)
            pri.validate(raw, working, text, sm, bonds, metadata, parents, glycans, nag_ccd, rec)
            self.assertFalse(res_mod.reconcile(selected, working)['repaired']['incomplete'])
            self.assertLessEqual(rec['b203_b405_restoration']['max_gasteiger_charge_diff_vs_G01_A74'], 0.002)
            self.assertGreaterEqual(rec['b203_b405_restoration']['min_local_polar_H_H_A'], 1.60)
            self.assertEqual(len(rec['charge_differences']), 48)

            # Native inspect-prepared + Vina direct load smoke.
            options = 'fdprep-v2 preset=biological pri_model=' + pri.POLICY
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

            # Negative controls on validate(): missing ND2--C1 bond, protonated Zn donor, broken disulfide.
            bad_bonds = dict(bonds)
            a, b = rec['b203_b405_restoration']['restored_bond']
            del bad_bonds[tuple(sorted((a, b)))]
            with self.assertRaisesRegex(ValueError, 'ASN B203 ND2 -- NAG B405 C1'):
                pri.validate(raw, working, text, sm, bad_bonds, metadata, parents, glycans, nag_ccd, rec)

            bad_parents = dict(parents)
            zn_donor_out = rec['zinc_coordination'][0]['exported_serials'][1]
            bad_parents[99999] = zn_donor_out
            with self.assertRaisesRegex(ValueError, 'Zn donor protonation'):
                pri.validate(raw, working, text, sm, bonds, metadata, bad_parents, glycans, nag_ccd, rec)

            bad_disulf = dict(bonds)
            d1, d2 = rec['disulfides'][0]['exported_serials']
            del bad_disulf[tuple(sorted((d1, d2)))]
            with self.assertRaisesRegex(ValueError, 'disulfide bond'):
                pri.validate(raw, working, text, sm, bad_disulf, metadata, parents, glycans, nag_ccd, rec)


if __name__ == '__main__':
    unittest.main()
