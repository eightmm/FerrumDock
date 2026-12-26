"""Offline unit tests and live pinned PB2 tests for tools/fdprep_b2c.py (7B2C_TP7)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_b2c as b2c


class B2cOfflineTests(unittest.TestCase):
    def test_no_unpinned_inputs(self):
        with self.assertRaisesRegex(ValueError, 'unverified source'):
            b2c.prepare_pre_repair(b'', b'', 'absent', None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'header'
            path.write_bytes(b'HEADER 7B2C\n')
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                b2c._pinned(path, b2c.HEADER)

    def test_restore_keeps_ni_and_ion02_and_charge_domain(self):
        na = 'HETATM    1  NA  USN A1201      -3.200  -3.600  59.200  1.00 14.00    -0.200 NA\n'
        ni = 'HETATM20522 NI   USN A1201      -3.218  -1.589  59.211  1.00 14.04      G   Ni1+'
        k = 'HETATM20600  K     K A1206       1.000   2.000   3.000  1.00 14.00      K    K1+'
        w_atoms = {20571: 'HETATM20571  NA  USN A1201      -3.200  -3.600  59.200  1.00 14.00      G    N  '}
        bonds, meta = {}, {1: (0, 0)}
        out, ions = b2c.restore(na, bonds, meta, {20522: ni}, [(20522, 20571)], {20600: k}, w_atoms)
        self.assertIn(f'REMARK FerrumDock charge-domain {b2c.DOMAIN}', out.splitlines())
        self.assertEqual(meta[2], (1, 0))
        self.assertEqual(meta[3], (1, 0))
        self.assertEqual(bonds, {(1, 2): ('single', False)})
        self.assertEqual(len(ions), 1)
        atoms = b2c._atoms(out)
        self.assertEqual(atoms[2][77:].strip(), 'Ni')
        self.assertEqual(float(atoms[2][70:76]), 0.0)
        self.assertEqual(atoms[3][77:].strip(), 'K')
        self.assertEqual(float(atoms[3][70:76]), 1.0)

    def test_verify_header_rejects_missing_evidence(self):
        with self.assertRaisesRegex(ValueError, 'missing header evidence'):
            b2c._verify_header(['HEADER 7B2C'], {})


class B2cLiveTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('FDPREP_B2C_ROOT'), 'pinned PB2, repair, and chemistry environment required')
    def test_live_7b2c_full_pipeline_and_negative_controls(self):
        from meeko import chemtempgen
        from meeko_receptor import convert
        from fdprep_policy import filter_pdb
        import fdprep_cli as cli

        root = Path(os.environ['FDPREP_B2C_ROOT'])
        binary = os.environ['FDPREP_BINARY']
        repair_py = os.environ.get('FDPREP_REPAIR_PYTHON',
                                   str(Path.home() / '.local/share/mamba/envs/unidock2/bin/python'))
        raw = (root / 'source/inputs/7B2C_TP7/7B2C_TP7_protein.pdb').read_bytes()
        header = root / 'research09/7B2C.pdb'
        ccd = root / 'gap09/resources'
        b2c.pi.load_backend()

        selected, removed = filter_pdb(raw, 'biological')
        self.assertEqual(len(removed), 6)
        self.assertTrue(all(r['name'] == 'GOL' for r in removed))

        # Tampered source hash & strict unmodified raw convert must fail closed
        with self.assertRaisesRegex(ValueError, 'unverified source'):
            b2c.prepare_pre_repair(raw + b'\n', selected, header, ccd)
        with self.assertRaises(ValueError):
            convert(raw)

        pre_repair, usn_tpl, usn_orders, ni_atoms, ni_pairs, ion02_atoms, rec = b2c.prepare_pre_repair(
            raw, selected, header, ccd
        )
        self.assertEqual(len(rec['excluded_xenon']), 14)
        self.assertEqual(rec['excluded_uwt_c301']['observed_heavy'], 11)

        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            sp, mp = stage / 'pre.pdb', stage / 'modeled.pdb'
            sp.write_bytes(pre_repair)
            rp = subprocess.run([repair_py, str(Path(__file__).resolve().parents[1] / 'fdprep_model.py'),
                                 str(sp), str(mp)], capture_output=True, text=True, timeout=300,
                                env={**os.environ, 'OPENMM_CPU_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
            self.assertEqual(rp.returncode, 0, rp.stderr)
            self.assertEqual(len(json.loads(rp.stdout)['added']), 2)  # VAL C153/F153 CG2
            working = mp.read_bytes()

            view, tpls, padders = b2c.prepare_view(working, usn_tpl, ni_atoms, ion02_atoms, rec)
            with patch.object(chemtempgen, 'fetch_from_pdb', lambda c, **kw: str(ccd / 'ccd' / f'{c}.cif')):
                text, bonds, parents, meta, info = convert(
                    view, extra_templates=tpls, scoped_padders=padders, variants={}
                )
            self.assertFalse(info['omitted_residues'])
            text, ions = b2c.restore(text, bonds, meta, ni_atoms, ni_pairs, ion02_atoms,
                                     b2c._atoms(working.decode('ascii')))
            self.assertEqual(len(ions), 22)
            sm, unassigned = cli.heavy_atom_map(working, text, meta)
            self.assertEqual(len(sm), 20714)
            self.assertFalse(unassigned)

            b2c.validate(working, text, sm, bonds, meta, parents, usn_orders, rec)

            opts = f'pb2-308-ion02 fdprep-v2 charge-domain={b2c.DOMAIN} b2c_model={b2c.POLICY}'
            cli.emit(stage, 'receptor', 'receptor', text, opts, parents, bonds, meta)
            proc = subprocess.run([binary, 'inspect-prepared', str(stage / 'receptor.fdmol')],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn('AD4 charge domain rejected:', proc.stdout)
            self.assertIn(b2c.DOMAIN, proc.stdout)

            lig = Path(__file__).resolve().parents[2] / 'fixtures/two_torsion_ligand.fdmol'
            vina_p = subprocess.run([binary, 'score-complex', '--receptor', str(stage / 'receptor.fdmol'),
                                     '--ligand', str(lig), '--scoring', 'vina'],
                                    capture_output=True, text=True)
            self.assertEqual(vina_p.returncode, 0, vina_p.stderr)
            ad4_p = subprocess.run([binary, 'score-complex', '--receptor', str(stage / 'receptor.fdmol'),
                                    '--ligand', str(lig), '--scoring', 'ad4'],
                                   capture_output=True, text=True)
            self.assertNotEqual(ad4_p.returncode, 0)
            self.assertIn(b2c.DOMAIN, ad4_p.stderr)

            # Negative controls on validate()
            bad_meta = dict(meta)
            bad_meta[sm[20522]] = (2, 0)
            with self.assertRaisesRegex(ValueError, 'unexpected charge conflict'):
                b2c.validate(working, text, sm, bonds, bad_meta, parents, usn_orders, rec)

            bad_bonds = dict(bonds)
            c_link = rec['coordination'][0]['source_serials']
            bad_bonds[tuple(sorted((sm[c_link[0]], sm[c_link[1]])))] = ('single', False)
            with self.assertRaisesRegex(ValueError, 'USN|spurious covalent coordination'):
                b2c.validate(working, text, sm, bad_bonds, meta, parents, usn_orders, rec)

            no_remark = '\n'.join(l for l in text.splitlines() if b2c.DOMAIN not in l) + '\n'
            with self.assertRaisesRegex(ValueError, 'missing charge-domain remark'):
                b2c.validate(working, no_remark, sm, bonds, meta, parents, usn_orders, rec)

            out_atoms = b2c._atoms(text)
            ni_line = out_atoms[sm[20522]]
            swapped = text.replace(ni_line, ni_line[:12] + ' NA ' + ni_line[16:], 1)
            self.assertNotEqual(swapped, text)
            with self.assertRaisesRegex(ValueError, 'USN A1201 identity mismatch'):
                b2c.validate(working, swapped, sm, bonds, meta, parents, usn_orders, rec)


if __name__ == '__main__':
    unittest.main()
