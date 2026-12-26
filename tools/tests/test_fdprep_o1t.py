"""Offline unit tests and live pinned PB2 tests for tools/fdprep_o1t.py (7O1T_5X8)."""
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
import fdprep_o1t as o1t

HAS_NUMPY = importlib.util.find_spec('numpy') is not None


class O1tOfflineTests(unittest.TestCase):
    def test_no_unpinned_inputs(self):
        with self.assertRaisesRegex(ValueError, 'unverified source'):
            o1t.prepare_backbone(b'', 'absent', 'extended', None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'header'
            path.write_bytes(b'HEADER 7O1T\n')
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                o1t._pinned(path, o1t.HEADER)

    def test_rejects_unknown_branch(self):
        with self.assertRaisesRegex(ValueError, 'unverified source or branch'):
            o1t.prepare_backbone(b'bad', 'absent', 'helix', None)

    @unittest.skipUnless(HAS_NUMPY, 'numpy required')
    def test_cys401_amine_tetrahedral_geometry(self):
        atoms = {
            2827: 'ATOM   2827  N   CYS A 401       0.000   0.000   0.000  1.00 10.00           N  ',
            2828: 'ATOM   2828  CA  CYS A 401       1.460   0.000   0.000  1.00 10.00           C  ',
            2834: 'HETATM 2834 FE   FE2 A 402      -0.440   1.980   0.000  1.00 10.00          Fe2+',
        }
        hs = o1t._cys401_amine(atoms)
        self.assertEqual(len(hs), 2)
        for h in hs:
            self.assertAlmostEqual(math.dist(h, (0.0, 0.0, 0.0)), 1.02, places=2)
            self.assertGreater(math.dist(h, (-0.44, 1.98, 0.0)), 2.4)

    def test_restore_sf4_keeps_unknown_fe_and_domain(self):
        sf4 = {
            2866: 'HETATM 2866 FE1  SF4 A 409       1.000   2.000   3.000  1.00 16.00          Fe  ',
            2870: 'HETATM 2870  S1  SF4 A 409       2.000   4.000   3.000  1.00 16.00           S  ',
        }
        bonds, meta = {}, {}
        out = o1t.restore('', bonds, meta, sf4, [(2866, 2870)])
        self.assertIn(f'REMARK FerrumDock charge-domain {o1t.DOMAIN}', out.splitlines())
        self.assertEqual(meta, {1: (None, 0), 2: (-2, 0)})
        self.assertEqual(bonds, {(1, 2): ('single', False)})

    def test_verify_header_rejects_missing_records(self):
        with self.assertRaisesRegex(ValueError, 'missing header record'):
            o1t._verify_header(['HEADER 7O1T'], {})


class O1tLiveTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('FDPREP_O1T_ROOT'), 'pinned PB2, repair, and chemistry environment required')
    def test_live_7o1t_both_branches_and_negative_controls(self):
        from meeko import chemtempgen
        from meeko_receptor import convert
        import fdprep_cli as cli

        root = Path(os.environ['FDPREP_O1T_ROOT'])
        binary = os.environ['FDPREP_BINARY']
        repair_py = os.environ.get('FDPREP_REPAIR_PYTHON',
                                   str(Path.home() / '.local/share/mamba/envs/unidock2/bin/python'))
        raw = (root / 'source/inputs/7O1T_5X8/7O1T_5X8_protein.pdb').read_bytes()
        header = root / 'research09/7O1T.pdb'
        ccd = root / 'gap09/resources'
        o1t.pi.load_backend()

        # Tampered source hash, disallowed helix branch, and unmodified raw convert must fail closed
        with self.assertRaisesRegex(ValueError, 'unverified source'):
            o1t.prepare_backbone(raw + b'\n', header, 'extended', ccd)
        with self.assertRaisesRegex(ValueError, 'unverified source or branch'):
            o1t.prepare_backbone(raw, header, 'helix', ccd)
        with self.assertRaises(ValueError):
            convert(raw)

        def local(component, **kwargs):
            return str(ccd / 'ccd' / f'{component}.cif')

        for branch in o1t.BRANCHES:
            backbone, sf4, sf4_pairs, orders, rec = o1t.prepare_backbone(raw, header, branch, ccd)
            with tempfile.TemporaryDirectory() as tmp:
                stage = Path(tmp)
                src_p, mod_p = stage / 'backbone.pdb', stage / 'modeled.pdb'
                src_p.write_bytes(backbone)
                worker = [repair_py, str(Path(__file__).resolve().parents[1] / 'fdprep_model.py'),
                          str(src_p), str(mod_p), '--free-thiol']
                rp = subprocess.run(worker, capture_output=True, text=True, timeout=300,
                                    env={**os.environ, 'OPENMM_CPU_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
                self.assertEqual(rp.returncode, 0, rp.stderr)
                working = mod_p.read_bytes()
                rep = json.loads(rp.stdout)
                self.assertEqual(len(rep['added']), 42)

                view, templates, variants = o1t.prepare_view(working, sf4, rec)
                with patch.object(chemtempgen, 'fetch_from_pdb', local):
                    text, bonds, parents, meta, info = convert(view, variants=variants, extra_templates=templates)
                self.assertFalse(info['omitted_residues'])
                text = o1t.restore(text, bonds, meta, sf4, sf4_pairs)
                text = o1t.resolve_hydroxyls(text, bonds, parents, rec)
                sm, unassigned = cli.heavy_atom_map(working, text, meta)
                self.assertEqual(len(sm), 2904)
                self.assertEqual(len(unassigned), 4)  # 4 SF4 Fe atoms lack source charge

                o1t.validate(working, text, sm, bonds, meta, parents, orders, rec)
                self.assertEqual(len(rec['charge_differences']), 34)  # 28 ARG + 6 HIS

                # Native inspect-prepared + Vina direct smoke + AD4 rejection
                opts = f'fdprep-v2 charge-domain={o1t.DOMAIN} o1t_model={o1t.POLICY} branch={branch}'
                cli.emit(stage, 'receptor', 'receptor', text, opts, parents, bonds, meta)
                proc = subprocess.run([binary, 'inspect-prepared', str(stage / 'receptor.fdmol')],
                                      capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn('AD4 charge domain rejected:', proc.stdout)
                self.assertIn(o1t.DOMAIN, proc.stdout)

                lig = Path(__file__).resolve().parents[2] / 'fixtures/two_torsion_ligand.fdmol'
                vina_p = subprocess.run([binary, 'score-complex', '--receptor', str(stage / 'receptor.fdmol'),
                                         '--ligand', str(lig), '--scoring', 'vina'],
                                        capture_output=True, text=True)
                self.assertEqual(vina_p.returncode, 0, vina_p.stderr)
                ad4_p = subprocess.run([binary, 'score-complex', '--receptor', str(stage / 'receptor.fdmol'),
                                        '--ligand', str(lig), '--scoring', 'ad4'],
                                       capture_output=True, text=True)
                self.assertNotEqual(ad4_p.returncode, 0)
                self.assertIn(o1t.DOMAIN, ad4_p.stderr)

                if branch == 'extended':
                    # Negative controls on validate()
                    bad_meta = dict(meta)
                    bad_meta[sm[2866]] = (2, 0)
                    with self.assertRaisesRegex(ValueError, 'SF4 A409 charge'):
                        o1t.validate(working, text, sm, bonds, bad_meta, parents, orders, rec)

                    bad_bonds = dict(bonds)
                    bad_bonds[tuple(sorted((sm[600], sm[2867])))] = ('single', False)
                    with self.assertRaisesRegex(ValueError, 'SF4 A409 heavy bond graph mismatch'):
                        o1t.validate(working, text, sm, bad_bonds, meta, parents, orders, rec)

                    bad_parents = dict(parents)
                    bad_parents[99999] = sm[600]
                    bad_meta2 = {**meta, 99999: (0, 0)}
                    with self.assertRaisesRegex(ValueError, 'thiolate state'):
                        o1t.validate(working, text, sm, bonds, bad_meta2, bad_parents, orders, rec)

                    out_atoms = o1t._atoms(text)
                    fe1_line = out_atoms[sm[2866]]
                    swapped = text.replace(fe1_line, fe1_line.replace('FE1', 'FE2', 1), 1)
                    self.assertNotEqual(swapped, text)
                    with self.assertRaisesRegex(ValueError, 'SF4 A409 identity mismatch'):
                        o1t.validate(working, swapped, sm, bonds, meta, parents, orders, rec)


if __name__ == '__main__':
    unittest.main()
