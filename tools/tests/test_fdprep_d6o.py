"""Offline unit tests and live pinned PB2 tests for tools/fdprep_d6o.py (7D6O_MTE)."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_d6o as d6o


class D6oOfflineTests(unittest.TestCase):
    def test_no_unpinned_inputs(self):
        with self.assertRaisesRegex(ValueError, 'unverified source'):
            d6o.prepare(b'', b'', 'absent', None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'header'
            path.write_bytes(b'HEADER 7D6O\n')
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                d6o._pinned(path, d6o.HEADER)

    def test_restore_keeps_mos_fes_and_charge_domain(self):
        base = 'ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00    -0.300 N \n'
        mos = {
            19989: 'HETATM19989 MO   MOS A1404      65.162  25.480  32.582  1.00 28.06      F   Mo  ',
            19990: 'HETATM19990  S   MOS A1404      64.377  27.485  33.380  1.00 43.78      F    S  ',
            19991: 'HETATM19991  O1  MOS A1404      66.797  25.863  33.567  1.00 30.52      F    O  ',
        }
        fes = {
            19981: 'HETATM19981 FE1  FES A1401      10.000  10.000  10.000  1.00 15.00      A   Fe  ',
            19983: 'HETATM19983  S1  FES A1401      11.500  11.000  10.000  1.00 15.00      A    S  ',
        }
        bonds, meta = {}, {1: (0, 0)}
        out = d6o.restore(
            base, bonds, meta,
            mos, [(19989, 19990, 'single'), (19989, 19991, 'double')],
            fes, [(19981, 19983, 'single')],
        )
        self.assertIn(f'REMARK FerrumDock charge-domain {d6o.DOMAIN}', out.splitlines())
        self.assertEqual(meta[2], (None, 0))
        self.assertEqual(meta[3], (-1, 0))
        self.assertEqual(meta[4], (0, 0))
        self.assertEqual(meta[5], (None, 0))
        self.assertEqual(meta[6], (-2, 0))
        self.assertEqual(bonds, {
            (2, 3): ('single', False),
            (2, 4): ('double', False),
            (5, 6): ('single', False),
        })
        atoms = d6o._atoms(out)
        self.assertEqual(atoms[2][77:].strip(), 'Mo')
        self.assertEqual(float(atoms[2][70:76]), 0.0)
        self.assertEqual(atoms[4][77:].strip(), 'OA')
        self.assertEqual(atoms[5][77:].strip(), 'Fe')

    def test_verify_header_rejects_missing_evidence(self):
        with self.assertRaisesRegex(ValueError, 'missing header evidence'):
            d6o._verify_header(['HEADER 7D6O'], {})


class D6oLiveTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('FDPREP_D6O_ROOT'), 'pinned PB2 and chemistry environment required')
    def test_live_7d6o_full_pipeline_and_negative_controls(self):
        from meeko import chemtempgen
        from meeko_receptor import convert
        from fdprep_policy import filter_pdb
        import fdprep_cli as cli

        root = Path(os.environ['FDPREP_D6O_ROOT'])
        binary = os.environ['FDPREP_BINARY']
        raw = (root / 'source/inputs/7D6O_MTE/7D6O_MTE_protein.pdb').read_bytes()
        header = root / 'research09/7D6O.pdb'
        ccd = root / 'resources'
        d6o.pi.load_backend()

        selected, removed = filter_pdb(raw, 'biological')
        self.assertEqual(len(removed), 0)

        # Negative control: tampered source hash & strict unmodified raw convert must fail closed
        with self.assertRaisesRegex(ValueError, 'unverified source'):
            d6o.prepare(raw + b'\n', selected, header, ccd)
        with patch.object(chemtempgen, 'fetch_from_pdb', lambda c, **kw: str(ccd / 'ccd' / f'{c}.cif')):
            with self.assertRaises(ValueError):
                convert(raw)

        (working, view, tpls, variants, mos_atoms, mos_pairs,
         fes_atoms, fes_pairs, orders, rec) = d6o.prepare(raw, selected, header, ccd)
        self.assertEqual(working, raw)
        self.assertEqual(len(mos_atoms), 8)
        self.assertEqual(len(fes_atoms), 16)
        self.assertEqual(len(rec['external_ligand_coordination']), 4)

        text, bonds, parents, meta, info = convert(view, extra_templates=tpls, variants=variants)
        self.assertFalse(info['omitted_residues'])
        text = d6o.restore(text, bonds, meta, mos_atoms, mos_pairs, fes_atoms, fes_pairs)

        sm, unassigned = cli.heavy_atom_map(working, text, meta)
        self.assertEqual(len(sm), 20131)
        self.assertIn(len(unassigned), (8, 10))  # 8 FES Fe (10 once cli.heavy_atom_map tracks Mo)
        self.assertEqual(sum(1 for s in sm.values() if meta[s][0] is None), 10)  # 2 MOS Mo + 8 FES Fe

        d6o.validate(working, text, sm, bonds, meta, parents, orders, rec)

        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            opts = f'fdprep-v2 charge-domain={d6o.DOMAIN} d6o_model={d6o.POLICY}'
            cli.emit(stage, 'receptor', 'receptor', text, opts, parents, bonds, meta)
            proc = subprocess.run([binary, 'inspect-prepared', str(stage / 'receptor.fdmol')],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn('AD4 charge domain rejected:', proc.stdout)
            self.assertIn(d6o.DOMAIN, proc.stdout)

            lig = Path(__file__).resolve().parents[2] / 'fixtures/two_torsion_ligand.fdmol'
            vina_p = subprocess.run([binary, 'score-complex', '--receptor', str(stage / 'receptor.fdmol'),
                                     '--ligand', str(lig), '--scoring', 'vina'],
                                    capture_output=True, text=True)
            self.assertEqual(vina_p.returncode, 0, vina_p.stderr)
            ad4_p = subprocess.run([binary, 'score-complex', '--receptor', str(stage / 'receptor.fdmol'),
                                    '--ligand', str(lig), '--scoring', 'ad4'],
                                   capture_output=True, text=True)
            self.assertNotEqual(ad4_p.returncode, 0)
            self.assertIn(d6o.DOMAIN, ad4_p.stderr)

        # Negative controls on validate()
        bad_meta = dict(meta)
        bad_meta[sm[19989]] = (6, 0)
        with self.assertRaisesRegex(ValueError, 'MOS A1404 MO type/meta'):
            d6o.validate(working, text, sm, bonds, bad_meta, parents, orders, rec)

        bad_bonds = dict(bonds)
        c_link = rec['coordination'][0]['source_serials']
        bad_bonds[tuple(sorted((sm[c_link[0]], sm[c_link[1]])))] = ('single', False)
        with self.assertRaisesRegex(ValueError, 'FES|spurious covalent coordination'):
            d6o.validate(working, text, sm, bad_bonds, meta, parents, orders, rec)

        no_remark = '\n'.join(l for l in text.splitlines() if d6o.DOMAIN not in l) + '\n'
        with self.assertRaisesRegex(ValueError, 'missing charge-domain remark'):
            d6o.validate(working, no_remark, sm, bonds, meta, parents, orders, rec)

        out_atoms = d6o._atoms(text)
        mo_line = out_atoms[sm[19989]]
        swapped = text.replace(mo_line, mo_line[:12] + ' O1 ' + mo_line[16:], 1)
        self.assertNotEqual(swapped, text)
        with self.assertRaisesRegex(ValueError, 'MOS A1404 identity mismatch'):
            d6o.validate(working, swapped, sm, bonds, meta, parents, orders, rec)

        aliased = text.replace(mo_line, mo_line[:77] + 'Fe', 1)
        with self.assertRaisesRegex(ValueError, 'MOS A1404 MO type/meta'):
            d6o.validate(working, aliased, sm, bonds, meta, parents, orders, rec)


if __name__ == '__main__':
    unittest.main()
