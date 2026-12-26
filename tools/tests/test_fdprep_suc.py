"""Offline unit tests and live pinned PB2 tests for tools/fdprep_suc.py (7SUC_COM)."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_suc as suc


class SucOfflineTests(unittest.TestCase):
    def test_no_unpinned_inputs(self):
        with self.assertRaisesRegex(ValueError, 'unverified source'):
            suc.prepare(b'', b'', 'absent', None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'header'
            path.write_bytes(b'HEADER 7SUC\n')
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                suc._pinned(path, suc.HEADER)

    def test_restore_keeps_ni_and_charge_domain(self):
        na = 'HETATM    1  NA  F43 A 602      34.600  34.700 -58.300  1.00 20.00    -0.200 NA\n'
        ni = 'HETATM37648 NI   F43 A 602      34.628  36.777 -58.309  1.00 21.32      H   Ni1+'
        sel_atoms = {37649: 'HETATM37649  NA  F43 A 602      34.600  34.700 -58.300  1.00 20.00      H    N  '}
        bonds, meta = {}, {1: (0, 0)}
        out = suc.restore(na, bonds, meta, {37648: ni}, [(37648, 37649)], sel_atoms)
        self.assertIn(f'REMARK FerrumDock charge-domain {suc.DOMAIN}', out.splitlines())
        self.assertEqual(meta[2], (1, 0))
        self.assertEqual(bonds, {(1, 2): ('single', False)})
        atoms = suc._atoms(out)
        self.assertEqual(atoms[2][77:].strip(), 'Ni')
        self.assertEqual(float(atoms[2][70:76]), 0.0)

    def test_verify_header_rejects_empty_header(self):
        with self.assertRaisesRegex(ValueError, 'unexpected LINK counts'):
            suc._verify_header(['HEADER 7SUC'], {})


class SucLiveTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('FDPREP_SUC_ROOT'), 'pinned PB2 and chemistry environment required')
    def test_live_7suc_full_pipeline_and_negative_controls(self):
        from meeko import chemtempgen
        from meeko_receptor import convert
        from fdprep_policy import filter_pdb
        import fdprep_cli as cli

        root = Path(os.environ['FDPREP_SUC_ROOT'])
        binary = os.environ['FDPREP_BINARY']
        raw = (root / 'source/inputs/7SUC_COM/7SUC_COM_protein.pdb').read_bytes()
        header = root / 'research09/7SUC.pdb'
        ccd = root / 'gap09/resources'
        suc.pi.load_backend()

        selected, removed = filter_pdb(raw, 'biological')
        self.assertEqual([r['name'] for r in removed], ['EDO'])

        # Tampered source hash and strict unmodified raw convert must fail closed
        with self.assertRaisesRegex(ValueError, 'unverified source'):
            suc.prepare(raw + b'\n', selected, header, ccd)
        with self.assertRaises(ValueError):
            convert(raw)

        view, tpls, padders, variants, ni_atoms, ni_pairs, f43_orders, rec = suc.prepare(
            raw, selected, header, ccd
        )
        sel_atoms = suc._atoms(selected.decode('ascii'))

        def local(component, **kwargs):
            return str(ccd / 'ccd' / f'{component}.cif')

        with patch.object(chemtempgen, 'fetch_from_pdb', local):
            text, bonds, parents, meta, info = convert(
                view, extra_templates=tpls, scoped_padders=padders, variants=variants
            )
        self.assertFalse(info['omitted_residues'])
        text = suc.restore(text, bonds, meta, ni_atoms, ni_pairs, sel_atoms)
        sm, unassigned = cli.heavy_atom_map(selected, text, meta)
        self.assertEqual(len(sm), 19271)
        self.assertFalse(unassigned)

        suc.validate(selected, text, sm, bonds, meta, parents, f43_orders, rec)

        # Native inspect-prepared + Vina direct smoke + AD4 rejection
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            opts = f'fdprep-v2 charge-domain={suc.DOMAIN} suc_model={suc.POLICY}'
            cli.emit(stage, 'receptor', 'receptor', text, opts, parents, bonds, meta)
            proc = subprocess.run([binary, 'inspect-prepared', str(stage / 'receptor.fdmol')],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn('AD4 charge domain rejected:', proc.stdout)
            self.assertIn(suc.DOMAIN, proc.stdout)

            lig = Path(__file__).resolve().parents[2] / 'fixtures/two_torsion_ligand.fdmol'
            vina_p = subprocess.run([binary, 'score-complex', '--receptor', str(stage / 'receptor.fdmol'),
                                     '--ligand', str(lig), '--scoring', 'vina'],
                                    capture_output=True, text=True)
            self.assertEqual(vina_p.returncode, 0, vina_p.stderr)
            ad4_p = subprocess.run([binary, 'score-complex', '--receptor', str(stage / 'receptor.fdmol'),
                                    '--ligand', str(lig), '--scoring', 'ad4'],
                                   capture_output=True, text=True)
            self.assertNotEqual(ad4_p.returncode, 0)
            self.assertIn(suc.DOMAIN, ad4_p.stderr)

        # Negative controls on validate()
        bad_meta = dict(meta)
        bad_meta[sm[37648]] = (2, 0)
        with self.assertRaisesRegex(ValueError, 'unexpected charge conflict'):
            suc.validate(selected, text, sm, bonds, bad_meta, parents, f43_orders, rec)

        bad_bonds = dict(bonds)
        # Add spurious covalent bond across GLN A147 OE1 - F43 A602 NI coordination link
        c_link = rec['coordination'][0]['source_serials']
        bad_bonds[tuple(sorted((sm[c_link[0]], sm[c_link[1]])))] = ('single', False)
        with self.assertRaisesRegex(ValueError, 'F43|spurious covalent coordination'):
            suc.validate(selected, text, sm, bad_bonds, meta, parents, f43_orders, rec)

        no_remark = '\n'.join(l for l in text.splitlines() if suc.DOMAIN not in l) + '\n'
        with self.assertRaisesRegex(ValueError, 'missing charge-domain remark'):
            suc.validate(selected, no_remark, sm, bonds, meta, parents, f43_orders, rec)

        out_atoms = suc._atoms(text)
        ni_line = out_atoms[sm[37648]]
        swapped = text.replace(ni_line, ni_line[:12] + ' NA ' + ni_line[16:], 1)
        self.assertNotEqual(swapped, text)
        with self.assertRaisesRegex(ValueError, 'F43 A602 identity mismatch'):
            suc.validate(selected, swapped, sm, bonds, meta, parents, f43_orders, rec)


if __name__ == '__main__':
    unittest.main()
