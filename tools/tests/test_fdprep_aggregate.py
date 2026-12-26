"""Pure-Python offline unit tests for tools/fdprep_aggregate.py (zero external deps)."""
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_aggregate as agg


def _sample_receipt():
    return {
        'schema': 'fdprep-state-library-v1',
        'policy': 'fail-closed',
        'source': {'name': 'in.smi', 'format': 'smi', 'sha256': 'a' * 64, 'parent_count': 2},
        'records': [
            {
                'row': 0, 'task_id': 'ligA__s000_c00', 'parent_id': 'ligA',
                'source_smiles': 'CC(O)F', 'isomeric_smiles': 'C[C@H](O)F',
                'formal_charge': 0, 'isomer_index': 0, 'state_index': 0, 'tautomer': False,
                'conformer_index': 0, 'seed': 42, 'input_sha256': '1' * 64,
            },
            {
                'row': 1, 'task_id': 'ligA__s000_c01', 'parent_id': 'ligA',
                'source_smiles': 'CC(O)F', 'isomeric_smiles': 'C[C@H](O)F',
                'formal_charge': 0, 'isomer_index': 0, 'state_index': 0, 'tautomer': False,
                'conformer_index': 1, 'seed': 43, 'input_sha256': '2' * 64,
            },
            {
                'row': 2, 'task_id': 'ligA__s001_c00', 'parent_id': 'ligA',
                'source_smiles': 'CC(O)F', 'isomeric_smiles': 'C[C@@H](O)F',
                'formal_charge': 0, 'isomer_index': 1, 'state_index': 1, 'tautomer': False,
                'conformer_index': 0, 'seed': 44, 'input_sha256': '3' * 64,
            },
            {
                'row': 3, 'task_id': 'ligB__s000_c00', 'parent_id': 'ligB',
                'source_smiles': 'FC=CCl', 'isomeric_smiles': 'F/C=C/Cl',
                'formal_charge': 0, 'isomer_index': 0, 'state_index': 0, 'tautomer': False,
                'conformer_index': 0, 'seed': 45, 'input_sha256': '4' * 64,
            },
        ],
    }


def _scores_tsv(score, inter=-4.5, intra=0.2):
    return (
        'rank\tcandidate_id\tchain_id\tproposal_index\treported_score\tintermolecular\t'
        'intramolecular\tintramolecular_reference\tbox_penalty\tconstraint_penalty\t'
        'search_objective\trmsd_from_best\tmax_box_violation\tfeasible\tevaluation_mode\toptimizer\n'
        f'1\t0\t0\t1\t{score:.6f}\t{inter:.6f}\t{intra:.6f}\t{intra:.6f}\t0.000000\t0.000000\t'
        f'{score:.6f}\t0.000000\t0.000000\ttrue\tgrid\topt00\n'
    )


def _summary_header():
    return (
        'task_id\tstatus\tfailure_kind\tbest_reported_score\tmodes_written\ttotal_evaluations\t'
        'grid_cache\ttotal_ms\tout_dir\tmessage\n'
    )


class AggregateOfflineTests(unittest.TestCase):
    def _write_standard_screen(self, screen_dir: Path, scores: dict, failed=()):
        screen_dir.mkdir()
        lines = [_summary_header()]
        for tid, score in scores.items():
            if tid in failed:
                lines.append(f'{tid}\tfailed\tsearch\tNA\t0\t0\tmiss\t1.000\t\tno feasible pose\n')
            else:
                tdir = screen_dir / 'tasks' / tid
                tdir.mkdir(parents=True)
                (tdir / 'scores.tsv').write_text(_scores_tsv(score), encoding='utf-8')
                lines.append(f'{tid}\tcompleted\t\t{score:.6f}\t1\t100\thit\t2.500\ttasks/{tid}\t\n')
        (screen_dir / 'batch_summary.tsv').write_text(''.join(lines), encoding='utf-8')

    def test_standard_layout_grouping_tsv_and_sqlite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt_path = root / 'state-library-receipt.json'
            receipt_path.write_text(json.dumps(_sample_receipt()), encoding='utf-8')
            screen_dir = root / 'screen'
            self._write_standard_screen(screen_dir, {
                'ligA__s000_c00': -5.1,
                'ligA__s000_c01': -6.4,  # better conformer for state 0
                'ligA__s001_c00': -7.2,  # best state for ligA
                'ligB__s000_c00': -4.0,
            })

            report = agg.aggregate(receipt_path, screen_dir)
            self.assertEqual(report['schema'], agg.SCHEMA)
            self.assertEqual(report['result_source_layout'], 'tasks-tsv')
            self.assertEqual(report['counts'], {
                'parents_total': 2,
                'states_total': 3,
                'tasks_total': 4,
                'tasks_completed': 4,
                'tasks_failed': 0,
            })
            lig_a = report['parents'][0]
            self.assertEqual(lig_a['top_state']['isomeric_smiles'], 'C[C@@H](O)F')
            self.assertAlmostEqual(lig_a['top_state']['best_reported_score'], -7.2)
            self.assertEqual(lig_a['states'][1]['best_task_id'], 'ligA__s000_c01')
            self.assertAlmostEqual(lig_a['states'][1]['best_reported_score'], -6.4)

            out_dir = agg.write_aggregated(report, root / 'aggregated')
            tsv_lines = (out_dir / 'aggregated.tsv').read_text(encoding='utf-8').splitlines()
            self.assertEqual(len(tsv_lines), 4)  # header + 3 states
            self.assertTrue(tsv_lines[1].startswith('ligA\tC[C@@H](O)F\t0\tfalse\t1\ttrue\t-7.200000'))

            # Query SQLite directly.
            conn = sqlite3.connect(str(out_dir / 'aggregated.sqlite'))
            try:
                self.assertEqual(conn.execute('PRAGMA foreign_key_check').fetchall(), [])
                self.assertEqual(conn.execute('SELECT COUNT(*) FROM parents').fetchone()[0], 2)
                self.assertEqual(conn.execute('SELECT COUNT(*) FROM chemical_states').fetchone()[0], 3)
                self.assertEqual(conn.execute('SELECT COUNT(*) FROM conformers').fetchone()[0], 4)
                self.assertEqual(conn.execute('SELECT COUNT(*) FROM screen_tasks').fetchone()[0], 4)
                top_row = conn.execute(
                    'SELECT parent_id, isomeric_smiles, best_score FROM chemical_states '
                    'WHERE is_top_state_in_parent = 1 ORDER BY best_score ASC LIMIT 1'
                ).fetchone()
                self.assertEqual(top_row[0], 'ligA')
                self.assertEqual(top_row[1], 'C[C@@H](O)F')
                self.assertAlmostEqual(top_row[2], -7.2)
            finally:
                conn.close()

    def test_result_db_fallback_and_mocked_pyarrow_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt_path = root / 'state-library-receipt.json'
            receipt_path.write_text(json.dumps(_sample_receipt()), encoding='utf-8')
            screen_dir = root / 'screen-db'
            screen_dir.mkdir()
            (screen_dir / 'results.parquet').write_bytes(b'PAR1dummy-parquet-bytesPAR1')
            scores = {
                'ligA__s000_c00': -5.0,
                'ligA__s000_c01': -5.5,
                'ligA__s001_c00': -6.0,
                'ligB__s000_c00': -4.2,
            }
            lines = [_summary_header()] + [
                f'{tid}\tcompleted\t\t{sc:.6f}\t1\t50\thit\t1.000\t\t\n'
                for tid, sc in scores.items()
            ]
            (screen_dir / 'batch_summary.tsv').write_text(''.join(lines), encoding='utf-8')

            # A summary alone is not sufficient evidence of a result database.
            with self.assertRaisesRegex(ValueError, 'batch manifest'):
                agg.aggregate(receipt_path, screen_dir)
            manifest = dict(result_db_sha256=agg._sha256_file(screen_dir / 'results.parquet'),
                            tasks=[dict(task_id=tid, status='completed', failure_kind='',
                                        best_reported_score=sc, modes_written=1, total_evaluations=50)
                                   for tid, sc in scores.items()])
            (screen_dir / 'batch_manifest.json').write_text(json.dumps(manifest))
            # 1. Batch-summary fallback when neither pyarrow nor binary is present.
            with patch.object(agg.importlib.util, 'find_spec', return_value=None):
                rep_fb = agg.aggregate(receipt_path, screen_dir, binary=None)
            self.assertEqual(rep_fb['result_source_layout'], 'result-db-batch-summary')
            self.assertIsNotNone(rep_fb['result_db_sha256'])
            self.assertAlmostEqual(rep_fb['parents'][0]['top_state']['best_reported_score'], -6.0)

            # 2. Mocked pyarrow layout verifies scores_tsv embedded in results.parquet.
            fake_pq = {
                tid: {
                    'task_id': tid, 'status': 'completed', 'failure_kind': '',
                    'best_score': sc, 'modes_written': 1, 'total_evaluations': 50,
                    'scores_tsv': _scores_tsv(sc, inter=-5.2),
                }
                for tid, sc in scores.items()
            }
            with patch.object(agg.importlib.util, 'find_spec', return_value=object()), \
                 patch.object(agg, '_load_result_db_via_pyarrow', return_value=fake_pq):
                rep_pa = agg.aggregate(receipt_path, screen_dir)
            self.assertEqual(rep_pa['result_source_layout'], 'result-db-pyarrow')
            self.assertAlmostEqual(rep_pa['parents'][0]['states'][0]['best_intermolecular'], -5.2)

    def test_check_all_exported_scores_and_paths(self):
        header = 'rank\treported_score\tvina_inter\tvina_intra\n1\t-1\t-2\t1\n'
        for bad in ('1\t-1\t-2\t1', '2\tNaN\t-1\t0', '2\t0\t0'):
            with self.assertRaises(ValueError):
                agg._parse_scores_tsv_text(header + bad, -1, 'test', dof=True)
        with tempfile.TemporaryDirectory() as tmp:
            screen = Path(tmp) / 'run'
            self._write_standard_screen(screen, {'a': -1, 'b': -1})
            summary = screen / 'batch_summary.tsv'
            orig = summary.read_text()
            for other in ('../other', '/tmp', 'tasks/b'):
                summary.write_text(orig.replace('tasks/a', other))
                with self.assertRaisesRegex(ValueError, 'task score path'):
                    agg.load_screen_summary(screen)

    def test_fail_closed_missing_unexpected_score_mismatch_and_failed_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt_path = root / 'state-library-receipt.json'
            receipt_path.write_text(json.dumps(_sample_receipt()), encoding='utf-8')

            # Missing task_id fails closed.
            s_miss = root / 's_miss'
            self._write_standard_screen(s_miss, {'ligA__s000_c00': -5.0})
            with self.assertRaisesRegex(ValueError, 'missing task_ids'):
                agg.aggregate(receipt_path, s_miss)

            # Unexpected extra task_id fails closed.
            s_extra = root / 's_extra'
            self._write_standard_screen(s_extra, {
                'ligA__s000_c00': -5.0, 'ligA__s000_c01': -5.1,
                'ligA__s001_c00': -5.2, 'ligB__s000_c00': -5.3,
                'rogue__s000_c00': -9.9,
            })
            with self.assertRaisesRegex(ValueError, 'unexpected task_ids'):
                agg.aggregate(receipt_path, s_extra)

            # Score mismatch between scores.tsv and batch_summary.tsv fails closed.
            s_bad = root / 's_bad'
            self._write_standard_screen(s_bad, {
                'ligA__s000_c00': -5.0, 'ligA__s000_c01': -5.1,
                'ligA__s001_c00': -5.2, 'ligB__s000_c00': -5.3,
            })
            (s_bad / 'tasks/ligA__s000_c00/scores.tsv').write_text(_scores_tsv(-9.9), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'disagrees with batch_summary.tsv'):
                agg.aggregate(receipt_path, s_bad)

            # Failed task fails closed by default; allowed ONLY with allow_failed=True and kept in denominators!
            s_fail = root / 's_fail'
            self._write_standard_screen(
                s_fail,
                {'ligA__s000_c00': -5.0, 'ligA__s000_c01': -5.1, 'ligA__s001_c00': -5.2, 'ligB__s000_c00': -5.3},
                failed=('ligA__s000_c01', 'ligB__s000_c00'),
            )
            with self.assertRaisesRegex(ValueError, '2 of 4 tasks did not complete'):
                agg.aggregate(receipt_path, s_fail, allow_failed=False)

            rep_part = agg.aggregate(receipt_path, s_fail, allow_failed=True)
            self.assertEqual(rep_part['counts']['tasks_total'], 4)
            self.assertEqual(rep_part['counts']['tasks_completed'], 2)
            self.assertEqual(rep_part['counts']['tasks_failed'], 2)
            self.assertEqual(rep_part['failed_task_ids'], ['ligA__s000_c01', 'ligB__s000_c00'])
            lig_b = rep_part['parents'][1]
            self.assertIsNone(lig_b['top_state'])
            self.assertEqual((lig_b['tasks_completed'], lig_b['tasks_total'], lig_b['tasks_failed']), (0, 1, 1))

            out_part = agg.write_aggregated(rep_part, root / 'agg-partial')
            conn = sqlite3.connect(str(out_part / 'aggregated.sqlite'))
            try:
                failed_db = conn.execute(
                    "SELECT task_id, best_score FROM screen_tasks WHERE status != 'completed' ORDER BY task_id"
                ).fetchall()
                self.assertEqual(failed_db, [('ligA__s000_c01', None), ('ligB__s000_c00', None)])
            finally:
                conn.close()


if __name__ == '__main__':
    unittest.main()
