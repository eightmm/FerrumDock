"""Offline unit tests and live E2E tests for tools/fdprep_state_library.py."""
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_state_library as slib
import fdprep_aggregate as agg
import meeko_offline as pi

REPO = Path(__file__).resolve().parents[2]
BINARY = Path(os.environ.get('FDPREP_BINARY', str(REPO / 'target/release/ferrumdock')))
try:
    PINNED = all(version(k) == v for k, v in pi.PINNED.items())
except PackageNotFoundError:
    PINNED = False


class StateLibraryOfflineTests(unittest.TestCase):
    def test_parse_smiles_stream_untitled_and_titled(self):
        data = b'\n  CCO  \nCC(O)F\tlig_a\nFC=CCl lig-b.1\n\n'
        recs = slib.parse_smiles_stream(data)
        self.assertEqual([r['parent_id'] for r in recs], ['mol-000001', 'lig_a', 'lig-b.1'])
        self.assertEqual([r['source_line'] for r in recs], [2, 3, 4])
        self.assertEqual([r['raw_smiles'] for r in recs], ['CCO', 'CC(O)F', 'FC=CCl'])

    def test_parse_smiles_stream_rejects_duplicates_malformed_and_bad_ids(self):
        with self.assertRaisesRegex(ValueError, 'duplicate parent_id'):
            slib.parse_smiles_stream(b'CCO dup\nCCN dup\n')
        with self.assertRaisesRegex(ValueError, 'expected SMILES'):
            slib.parse_smiles_stream(b'CCO id extra\n')
        with self.assertRaisesRegex(ValueError, 'invalid parent_id'):
            slib.parse_smiles_stream(b'CCO bad/id\n')
        with self.assertRaisesRegex(ValueError, 'invalid parent_id'):
            slib.parse_smiles_stream(b'CCO ..\n')
        with self.assertRaisesRegex(ValueError, 'no SMILES records'):
            slib.parse_smiles_stream(b'  \n\t\n')
        with self.assertRaisesRegex(ValueError, 'ASCII'):
            slib.parse_smiles_stream('CCO café\n'.encode('utf-8'))

    def test_parse_sdf_stream_titles_and_duplicates(self):
        r1 = b'molA\n  RDKit\n\n  0  0\nM  END\n$$$$\n'
        r2 = b'\n  RDKit\n\n  0  0\nM  END\n$$$$\n'
        recs = slib.parse_sdf_stream(r1 + r2)
        self.assertEqual([r['parent_id'] for r in recs], ['molA', 'mol-000002'])
        with self.assertRaisesRegex(ValueError, 'duplicate parent_id'):
            slib.parse_sdf_stream(r1 + r1)

    def test_make_task_id_bounds(self):
        self.assertEqual(slib.make_task_id('lig_1', 2, 3), 'lig_1__s002_c03')
        with self.assertRaisesRegex(ValueError, 'invalid parent_id'):
            slib.make_task_id('x' * 49, 0, 0)
        with self.assertRaisesRegex(ValueError, 'non-negative'):
            slib.make_task_id('lig_1', -1, 0)

    def test_kabsch_rmsd_proper_rotation_only_never_collapses_enantiomers(self):
        # Asymmetric chiral tetrahedron (4 non-coplanar vertices with distinct edge lengths).
        tetra = [
            (0.0, 0.0, 0.0),
            (1.5, 0.0, 0.0),
            (0.2, 2.1, 0.0),
            (0.4, 0.5, 2.7),
        ]
        # Pure proper rotation (90 deg about z) + translation -> RMSD must be ~0.
        rotated = [(-y + 10.0, x - 3.5, z + 2.0) for x, y, z in tetra]
        self.assertLess(slib.kabsch_rmsd(tetra, rotated), 1e-9)

        # Mirror reflection (enantiomer) -> proper-rotation RMSD MUST remain strictly positive!
        mirrored = [(x, y, -z) for x, y, z in tetra]
        self.assertGreater(slib.kabsch_rmsd(tetra, mirrored), 0.5)

        # Symmetry permutation: swapping atoms 1 and 2 via automorphism yields 0 RMSD.
        swapped = [tetra[0], tetra[2], tetra[1], tetra[3]]
        self.assertGreater(slib.kabsch_rmsd(tetra, swapped), 0.5)
        self.assertLess(
            slib.symmetry_rmsd(tetra, swapped, automorphisms=[(0, 1, 2, 3), (0, 2, 1, 3)]),
            1e-9,
        )

    def test_deduplicate_conformers_deterministic_and_disableable(self):
        c0 = [(0.0, 0.0, 0.0), (1.5, 0.0, 0.0), (0.0, 1.8, 0.0), (0.0, 0.0, 2.2)]
        c1_dup = [(-y + 5.0, x + 1.0, z + 0.05) for x, y, z in c0]  # rigid rot + tiny shift
        c2_distinct = [(0.0, 0.0, 0.0), (1.5, 0.0, 0.0), (0.0, 1.8, 0.0), (2.5, 2.5, 2.2)]
        cands = [('t0', c0, {}), ('t1', c1_dup, {}), ('t2', c2_distinct, {})]

        kept, dedup = slib.deduplicate_conformers(cands, 0.5)
        self.assertEqual([k[0] for k in kept], ['t0', 't2'])
        self.assertEqual(len(dedup), 1)
        self.assertEqual(dedup[0]['item_id'], 't1')
        self.assertEqual(dedup[0]['duplicate_of'], 't0')
        self.assertLess(dedup[0]['min_rmsd_A'], 0.05)

        kept_all, dedup_none = slib.deduplicate_conformers(cands, 0.0)
        self.assertEqual(len(kept_all), 3)
        self.assertEqual(dedup_none, [])

        with self.assertRaisesRegex(ValueError, 'finite and >= 0.0'):
            slib.deduplicate_conformers(cands, -0.1)

    def test_build_screen_manifest_schema_and_validation(self):
        recs = [
            {'row': 0, 'task_id': 'a__s000_c00'},
            {'row': 1, 'task_id': 'a__s001_c00'},
        ]
        manifest = slib.build_screen_manifest(recs, '/tmp/rec.fdmol', '/tmp/box.json', seed=7)
        self.assertEqual(manifest['schema_version'], 'fd-screen-manifest-v1')
        self.assertEqual(len(manifest['tasks']), 2)
        self.assertEqual(manifest['tasks'][1], {
            'task_id': 'a__s001_c00',
            'receptor': '/tmp/rec.fdmol',
            'ligand_row': 1,
            'box_json': '/tmp/box.json',
            'seed': 7,
        })
        with self.assertRaisesRegex(ValueError, 'zero rows'):
            slib.build_screen_manifest([], '/tmp/rec.fdmol', '/tmp/box.json')


@unittest.skipUnless(PINNED and BINARY.is_file(), 'requires pinned RDKit/Meeko and built ferrumdock binary')
class StateLibraryLiveE2ETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pi.load_backend()

    def test_symmetry_preserves_aromatic_hydrogen_state(self):
        for smiles in ('Cc1nc[nH]c1C', 'c1cnc[nH]1'):
            mol = pi.Chem.MolFromSmiles(smiles)
            expected = [tuple(range(mol.GetNumAtoms()))]
            self.assertEqual(slib._heavy_automorphisms(mol), expected)
            self.assertEqual(slib._heavy_automorphisms(pi.Chem.AddHs(mol)), expected)
        self.assertEqual(len(slib._heavy_automorphisms(pi.Chem.MolFromSmiles('CC(C)C'))), 6)

    def test_dense_heavy_symmetry_keeps_stereo_defining_h_in_graph(self):
        for smi in ('C/C=N/[H]', '[H]/N=C/C'):
            mol = pi.Chem.MolFromSmiles(smi)
            self.assertEqual(mol.GetNumAtoms(), 4)
            self.assertEqual(slib._heavy_automorphisms(mol), [(0, 1, 2)])
        # The end-for-end flip swaps stereochemically distinct branches.
        mol = pi.Chem.MolFromSmiles('C[C@H](F)C[C@H](F)C')
        self.assertEqual(slib._heavy_automorphisms(mol), [tuple(range(7))])
        self.assertEqual(len(slib._heavy_automorphisms(pi.Chem.MolFromSmiles('CCC'))), 2)

    def test_imine_library_and_source_bound(self):
        import fdprep_cli as cli
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'imine.smi'
            source.write_text('C/C=N/[H] imine\n', encoding='ascii')
            stage = root / 'out'
            stage.mkdir()
            with patch.object(slib, 'MAX_SOURCE_BYTES', source.stat().st_size - 1):
                with self.assertRaisesRegex(ValueError, 'source exceeds'):
                    slib.build_state_library(source, stage, str(BINARY), cli.ligand)
            self.assertFalse(list(stage.iterdir()))
            with patch.object(slib, 'MAX_SOURCE_BYTES', source.stat().st_size):
                slib.build_state_library(source, stage, str(BINARY), cli.ligand,
                                         conformers=2, conformer_rmsd=0.5)
            receipt = json.loads((stage / 'state-library-receipt.json').read_text())
            self.assertEqual(len(receipt['deduplicated']), 1)
            self.assertFalse(receipt['rejected'])

    def test_negative_controls_fail_closed(self):
        import fdprep_cli as cli
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Unassigned stereo rejected when --enumerate-stereo is False.
            smi_unassigned = root / 'unassigned.smi'
            smi_unassigned.write_text('CC(O)F chiral1\n', encoding='ascii')
            st1 = root / 'st1'
            st1.mkdir()
            with self.assertRaisesRegex(ValueError, 'unassigned stereo'):
                slib.build_state_library(smi_unassigned, st1, str(BINARY), cli.ligand, enumerate_stereo=False)
            self.assertEqual(list(st1.iterdir()), [])

            # 2. Salt rejected fail-closed.
            smi_salt = root / 'salt.smi'
            smi_salt.write_text('CCO.[Na+] salt1\n', encoding='ascii')
            st2 = root / 'st2'
            st2.mkdir()
            with self.assertRaisesRegex(ValueError, 'connected molecule'):
                slib.build_state_library(smi_salt, st2, str(BINARY), cli.ligand, enumerate_stereo=True)

            # 3. >4 unassigned stereo sites rejected fail-closed.
            smi_many = root / 'many.smi'
            smi_many.write_text('FC(Cl)C(Cl)C(Cl)C(Cl)C(Cl)Br big\n', encoding='ascii')
            st3 = root / 'st3'
            st3.mkdir()
            with self.assertRaisesRegex(ValueError, 'more than four unassigned'):
                slib.build_state_library(smi_many, st3, str(BINARY), cli.ligand, enumerate_stereo=True)

    def test_e2e_multi_smiles_rs_ez_tautomer_screen_both_layouts_and_sqlite(self):
        import fdprep_cli as cli

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            smi = root / 'ligands.smi'
            # (a) unassigned chiral R/S -> 2 isomers
            # (b) unassigned double-bond E/Z -> 2 isomers
            # (c) already-specified chiral -> 1 preserved isomer
            # (d) ketone with tautomer -> 2 same-charge tautomers
            smi.write_text(
                'CC(O)F chiral_rs\n'
                'FC=CCl alkene_ez\n'
                'C[C@H](O)F fixed_chiral\n'
                'CC(=O)C ketone_taut\n',
                encoding='ascii',
            )
            box_path = root / 'box.json'
            box_path.write_text(json.dumps({'center': [4.0, 0.5, 0.5], 'size': [16.0, 16.0, 16.0]}) + '\n')
            receptor = REPO / 'fixtures/mini_receptor.fdmol'

            lib_dir = root / 'state-lib'
            lib_dir.mkdir()
            receipt = slib.build_state_library(
                smi,
                lib_dir,
                str(BINARY),
                cli.ligand,
                enumerate_stereo=True,
                tautomers=True,
                conformers=3,
                conformer_rmsd=0.5,
                seed=42,
                receptor=receptor,
                box_json=box_path,
                screen_seed=17,
            )

            # Verify lineage counts and exact chemical state expansion.
            self.assertEqual(receipt['schema'], slib.SCHEMA)
            self.assertEqual(receipt['counts']['parents'], 4)
            self.assertEqual(receipt['counts']['states_total'], 7)  # 2 + 2 + 1 + 2
            self.assertEqual(receipt['counts']['attempts_total'], 21)
            self.assertEqual(
                receipt['counts']['prepared_rows'] + receipt['counts']['deduplicated'] + receipt['counts']['rejected'],
                21,
            )
            by_parent = {}
            for rec in receipt['records']:
                by_parent.setdefault(rec['parent_id'], set()).add(rec['isomeric_smiles'])
            self.assertEqual(len(by_parent['chiral_rs']), 2)
            self.assertEqual(len(by_parent['alkene_ez']), 2)
            self.assertEqual(by_parent['fixed_chiral'], {'C[C@H](O)F'})
            self.assertEqual(by_parent['ketone_taut'], {'CC(C)=O', 'C=C(C)O'})

            manifest_path = lib_dir / slib.MANIFEST_NAME
            self.assertTrue(manifest_path.is_file())
            self.assertTrue((lib_dir / slib.RECEIPT_NAME).is_file())

            # 1. Run REAL `ferrumdock screen --backend cpu` (standard tasks/ layout).
            screen_std = root / 'screen-std'
            proc_std = subprocess.run(
                [
                    str(BINARY), 'screen',
                    '--manifest', str(manifest_path),
                    '--ligand-library', str(lib_dir),
                    '--out-dir', str(screen_std),
                    '--backend', 'cpu',
                    '--cpu-threads', '2',
                    '--exhaustiveness', '2',
                    '--mc-steps', '4',
                    '--local-evals', '16',
                    '--num-modes', '3',
                ],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(proc_std.returncode, 0, proc_std.stderr)

            agg_std_dir = root / 'agg-std'
            rep_std = agg.aggregate(lib_dir, screen_std)
            agg.write_aggregated(rep_std, agg_std_dir)
            self.assertEqual(rep_std['result_source_layout'], 'tasks-tsv')
            self.assertEqual(rep_std['counts']['parents_total'], 4)
            self.assertEqual(rep_std['counts']['states_total'], 7)
            self.assertEqual(rep_std['counts']['tasks_completed'], receipt['counts']['prepared_rows'])
            self.assertEqual(rep_std['counts']['tasks_failed'], 0)
            self.assertIn('delta_G_taut', rep_std['scientific_notice'])
            self.assertTrue((agg_std_dir / 'aggregated.json').is_file())
            self.assertTrue((agg_std_dir / 'aggregated.tsv').is_file())
            self.assertTrue((agg_std_dir / 'aggregated.sqlite').is_file())

            # 2. Run REAL `ferrumdock screen --backend cpu --result-db` (results.parquet, NO tasks/ dir!).
            screen_db = root / 'screen-db'
            proc_db = subprocess.run(
                [
                    str(BINARY), 'screen',
                    '--manifest', str(manifest_path),
                    '--ligand-library', str(lib_dir),
                    '--out-dir', str(screen_db),
                    '--result-db',
                    '--backend', 'cpu',
                    '--cpu-threads', '2',
                    '--exhaustiveness', '2',
                    '--mc-steps', '4',
                    '--local-evals', '16',
                    '--num-modes', '3',
                ],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(proc_db.returncode, 0, proc_db.stderr)
            self.assertTrue((screen_db / 'results.parquet').is_file())
            self.assertFalse((screen_db / 'tasks').exists())

            # 2a. Aggregate --result-db using ferrumdock export (full per-pose scores.tsv extraction!).
            agg_db_dir = root / 'agg-db'
            rep_db = agg.aggregate(lib_dir, screen_db, binary=str(BINARY))
            agg.write_aggregated(rep_db, agg_db_dir)
            self.assertIn(rep_db['result_source_layout'], ('result-db-ferrumdock-export', 'result-db-pyarrow'))
            self.assertIsNotNone(rep_db['result_db_sha256'])
            self.assertEqual(rep_db['counts'], rep_std['counts'])

            # Exact score parity between standard tasks/ layout and --result-db layout!
            std_tops = {p['parent_id']: p['top_state']['best_reported_score'] for p in rep_std['parents']}
            db_tops = {p['parent_id']: p['top_state']['best_reported_score'] for p in rep_db['parents']}
            for pid in std_tops:
                self.assertAlmostEqual(std_tops[pid], db_tops[pid], places=5)

            # 2b. Aggregate --result-db without binary (batch_summary fallback still works cleanly).
            rep_fb = agg.aggregate(lib_dir, screen_db, binary=None)
            self.assertIn(rep_fb['result_source_layout'], ('result-db-batch-summary', 'result-db-pyarrow'))
            self.assertEqual(rep_fb['counts'], rep_std['counts'])

            # DOF stores three linked Parquet tables, not text-task directories.
            dof = root / 'screen-dof'
            command = list(proc_db.args)
            command[command.index(str(screen_db))] = str(dof)
            subprocess.run(command + ['--pose-store', 'dof'], capture_output=True,
                           check=True, timeout=120)
            rep_dof = agg.aggregate(lib_dir, dof, binary=str(BINARY))
            agg.write_aggregated(rep_dof, root / 'agg-dof')
            self.assertEqual(rep_dof['counts'], rep_std['counts'])
            self.assertEqual({p['parent_id']: p['top_state']['best_reported_score']
                              for p in rep_dof['parents']}, db_tops)
            with (dof / 'poses.parquet').open('ab') as corrupt:
                corrupt.write(b'corrupt')
            with self.assertRaises(ValueError):
                agg.aggregate(lib_dir, dof, binary=str(BINARY))

            # 3. Query `aggregated.sqlite` directly with SQL to verify schema, FKs, indexes, and hierarchy.
            conn = sqlite3.connect(str(agg_db_dir / 'aggregated.sqlite'))
            try:
                conn.execute('PRAGMA foreign_keys = ON')
                self.assertEqual(conn.execute('PRAGMA foreign_key_check').fetchall(), [])
                self.assertEqual(conn.execute('SELECT COUNT(*) FROM parents').fetchone()[0], 4)
                self.assertEqual(conn.execute('SELECT COUNT(*) FROM chemical_states').fetchone()[0], 7)
                self.assertEqual(
                    conn.execute('SELECT COUNT(*) FROM conformers').fetchone()[0],
                    receipt['counts']['prepared_rows'],
                )
                self.assertEqual(
                    conn.execute('SELECT COUNT(*) FROM screen_tasks WHERE status = "completed"').fetchone()[0],
                    receipt['counts']['prepared_rows'],
                )
                # Verify parent -> stereoisomer -> conformer SQL join returns exact R/S & E/Z states.
                rs_rows = conn.execute(
                    """
                    SELECT cs.isomeric_smiles, cs.best_score, st.intermolecular
                    FROM chemical_states cs
                    JOIN screen_tasks st ON st.task_id = cs.best_task_id
                    WHERE cs.parent_id = 'chiral_rs'
                    ORDER BY cs.state_rank_in_parent
                    """
                ).fetchall()
                self.assertEqual(len(rs_rows), 2)
                self.assertTrue(all(r[1] is not None and r[2] is not None for r in rs_rows))
                indexes = {r[1] for r in conn.execute("PRAGMA index_list('chemical_states')").fetchall()}
                self.assertTrue({'idx_chemical_states_parent_id', 'idx_chemical_states_isomeric_smiles',
                                 'idx_chemical_states_best_score'} <= indexes)
            finally:
                conn.close()


if __name__ == '__main__':
    unittest.main()
