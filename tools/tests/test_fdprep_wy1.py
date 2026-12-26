"""Offline unit tests and live pinned PB2 tests for tools/fdprep_wy1.py (7WY1_D0L)."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_wy1 as wy1


class Wy1OfflineTests(unittest.TestCase):
    def test_no_unpinned_inputs(self):
        with self.assertRaisesRegex(ValueError, 'unverified source'):
            wy1.prepare(b'', b'', 'absent', None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'header'
            path.write_bytes(b'HEADER 7WY1\n')
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                wy1._pinned(path, wy1.HEADER)

    def test_restore_keeps_mi9_mo_oxo_and_charge_domain(self):
        n14 = 'HETATM    1  N14 MI9 A 501       1.000   0.000   0.000  1.00 10.00    -0.200 NA\n'
        mo = 'HETATM 7371 MO   MI9 A 501       0.000   0.000   0.000  1.00 10.00          Mo  '
        ox = 'HETATM 7372  O   MI9 A 501       0.000   0.000   1.800  1.00 10.00           O  '
        w_atoms = {7364: 'HETATM 7364  N14 MI9 A 501       1.000   0.000   0.000  1.00 10.00           N  '}
        bonds, meta = {}, {1: (0, 0)}
        out = wy1.restore(
            n14, bonds, meta,
            {7371: mo}, {7372: ox},
            [(7371, 7372, 'double'), (7371, 7364, 'single')],
            w_atoms,
        )
        self.assertIn(f'REMARK FerrumDock charge-domain {wy1.DOMAIN}', out.splitlines())
        self.assertEqual(meta[2], (None, 0))
        self.assertEqual(meta[3], (0, 0))
        self.assertEqual(bonds, {(2, 3): ('double', False), (1, 2): ('single', False)})
        atoms = wy1._atoms(out)
        self.assertEqual(atoms[2][77:].strip(), 'Mo')
        self.assertEqual(float(atoms[2][70:76]), 0.0)
        self.assertEqual(atoms[3][77:].strip(), 'OA')
        self.assertEqual(float(atoms[3][70:76]), 0.0)

    def test_verify_header_rejects_missing_evidence(self):
        with self.assertRaisesRegex(ValueError, 'missing header evidence'):
            wy1._verify_header(['HEADER 7WY1'], {})


class Wy1LiveTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('FDPREP_WY1_ROOT'), 'pinned PB2 and chemistry environment required')
    def test_live_7wy1_full_pipeline_and_negative_controls(self):
        from meeko import chemtempgen
        from meeko_receptor import convert
        from fdprep_policy import filter_pdb
        import fdprep_cli as cli

        root = Path(os.environ['FDPREP_WY1_ROOT'])
        binary = os.environ['FDPREP_BINARY']
        raw = (root / 'source/inputs/7WY1_D0L/7WY1_D0L_protein.pdb').read_bytes()
        header = root / 'research09/7WY1.pdb'
        ccd = root / 'resources'
        wy1.pi.load_backend()

        selected, removed = filter_pdb(raw, 'biological')
        self.assertEqual(len(removed), 0)

        # Negative control: tampered source hash & strict unmodified raw convert must fail closed
        with self.assertRaisesRegex(ValueError, 'unverified source'):
            wy1.prepare(raw + b'\n', selected, header, ccd)
        with patch.object(chemtempgen, 'fetch_from_pdb', lambda c, **kw: str(ccd / 'ccd' / f'{c}.cif')):
            with self.assertRaises(ValueError):
                convert(raw)

        (working, view, tpls, variants, mo_atoms, oxo_atoms,
         mi9_metal_pairs, mi9_orders, rec) = wy1.prepare(raw, selected, header, ccd)
        self.assertEqual(working, raw)
        self.assertEqual(len(mo_atoms), 2)
        self.assertEqual(len(oxo_atoms), 2)
        self.assertEqual(len(mi9_metal_pairs), 10)

        text, bonds, parents, meta, info = convert(view, extra_templates=tpls, variants=variants)
        self.assertFalse(info['omitted_residues'])
        text = wy1.restore(text, bonds, meta, mo_atoms, oxo_atoms, mi9_metal_pairs,
                           wy1._atoms(working.decode('ascii')))

        sm, unassigned = cli.heavy_atom_map(working, text, meta)
        self.assertEqual(len(sm), 7444)
        self.assertIn(len(unassigned), (0, 2))  # 0 (or 2 once cli.heavy_atom_map tracks Mo)
        self.assertEqual(sum(1 for s in sm.values() if meta[s][0] is None), 2)  # 2 MI9 Mo

        wy1.validate(working, text, sm, bonds, meta, parents, mi9_orders, rec)

        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            opts = f'fdprep-v2 charge-domain={wy1.DOMAIN} wy1_model={wy1.POLICY}'
            cli.emit(stage, 'receptor', 'receptor', text, opts, parents, bonds, meta)
            proc = subprocess.run([binary, 'inspect-prepared', str(stage / 'receptor.fdmol')],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn('AD4 charge domain rejected:', proc.stdout)
            self.assertIn(wy1.DOMAIN, proc.stdout)

            lig = Path(__file__).resolve().parents[2] / 'fixtures/two_torsion_ligand.fdmol'
            vina_p = subprocess.run([binary, 'score-complex', '--receptor', str(stage / 'receptor.fdmol'),
                                     '--ligand', str(lig), '--scoring', 'vina'],
                                    capture_output=True, text=True)
            self.assertEqual(vina_p.returncode, 0, vina_p.stderr)
            ad4_p = subprocess.run([binary, 'score-complex', '--receptor', str(stage / 'receptor.fdmol'),
                                    '--ligand', str(lig), '--scoring', 'ad4'],
                                   capture_output=True, text=True)
            self.assertNotEqual(ad4_p.returncode, 0)
            self.assertIn(wy1.DOMAIN, ad4_p.stderr)

        # Negative controls on validate()
        mo_a = sorted(mo_atoms)[0]
        bad_meta = dict(meta)
        bad_meta[sm[mo_a]] = (4, 0)
        with self.assertRaisesRegex(ValueError, 'MI9 A501 MO type/charge'):
            wy1.validate(working, text, sm, bonds, bad_meta, parents, mi9_orders, rec)

        bad_bonds = dict(bonds)
        c_link = rec['coordination'][0]['source_serials']
        bad_bonds[tuple(sorted((sm[c_link[0]], sm[c_link[1]])))] = ('single', False)
        with self.assertRaisesRegex(ValueError, 'MI9|spurious covalent coordination'):
            wy1.validate(working, text, sm, bad_bonds, meta, parents, mi9_orders, rec)

        no_remark = '\n'.join(l for l in text.splitlines() if wy1.DOMAIN not in l) + '\n'
        with self.assertRaisesRegex(ValueError, 'missing charge-domain remark'):
            wy1.validate(working, no_remark, sm, bonds, meta, parents, mi9_orders, rec)

        out_atoms = wy1._atoms(text)
        mo_line = out_atoms[sm[mo_a]]
        swapped = text.replace(mo_line, mo_line[:12] + ' O  ' + mo_line[16:], 1)
        self.assertNotEqual(swapped, text)
        with self.assertRaisesRegex(ValueError, 'MI9 A501 identity mismatch'):
            wy1.validate(working, swapped, sm, bonds, meta, parents, mi9_orders, rec)

        aliased = text.replace(mo_line, mo_line[:77] + 'Fe', 1)
        with self.assertRaisesRegex(ValueError, 'MI9 A501 MO type/charge'):
            wy1.validate(working, aliased, sm, bonds, meta, parents, mi9_orders, rec)


if __name__ == '__main__':
    unittest.main()
