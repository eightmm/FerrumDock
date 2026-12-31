import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
import verify_scale


ORDERED = 'ordered-pair-warp4-per-chain'
STAGED = 'ordered-pair-staged-opt00-warp4-per-chain'


def batch_config(staged):
    config = dict(ordered_pair_gradients=True, cuda_mapping=STAGED if staged else ORDERED)
    if staged:
        config['staged_opt00_workspace'] = True
    return config


def result_row(mapping):
    poses = [dict(rank=i, candidate_id=i, chain_id=i, proposal_index=0, reported_score=-4 + i)
             for i in range(1, 4)]
    scores = 'rank\tcandidate_id\tchain_id\tproposal_index\treported_score\n'
    scores += ''.join(f'{i}\t{i}\t{i}\t0\t{i-4}\n' for i in range(1, 4))
    files = {'poses.sdf': 'sdf', 'poses.pdbqt': 'pdbqt', 'scores.tsv': scores}
    manifest = dict(
        status='completed', exit_code=0, poses=poses,
        artifacts=[dict(path=name, bytes=len(data), sha256=hashlib.sha256(data.encode()).hexdigest())
                   for name, data in files.items()],
        configuration=dict(seed=7, backend='cuda', cuda_mapping=mapping, optimizer='opt00',
                           search_execution='resident-mc', exhaustiveness=1024,
                           mc_steps_per_chain=15, local_max_evaluations=128),
        cuda_execution=dict(ptx_sha256='ptx', device_ordinal=0, ptx_source='rust-bundled',
                            kernel_mapping=mapping),
        build=dict(executable_sha256='binary', source_revision=None, source_dirty=None),
        objective=dict(scorer='vina-pair-reference'),
        effort=dict(chains_requested=1024, mc_proposals_requested=15360,
                    num_modes_requested=9, num_modes_written=3, total_evaluations=20000))
    return dict(task_id='t', status='completed', failure_kind=None, best_score=-3,
                modes_written=3, total_evaluations=20000, manifest_json=json.dumps(manifest),
                poses_sdf=files['poses.sdf'], poses_pdbqt=files['poses.pdbqt'], scores_tsv=scores)


class VerifyScaleWorkspace(unittest.TestCase):
    def test_batch_requires_exact_flags_and_mapping(self):
        for staged in (False, True):
            config = batch_config(staged)
            verify_scale.check_batch_mapping(dict(configuration=config), staged)
            with self.assertRaises(ValueError):
                verify_scale.check_batch_mapping(dict(configuration=config), not staged)
            for field in ('ordered_pair_gradients', 'staged_opt00_workspace'):
                for value in (False, 0, 1, 1.0, 'true', None):
                    with self.subTest(staged=staged, field=field, value=value), self.assertRaises(ValueError):
                        bad = dict(config, **{field: value})
                        verify_scale.check_batch_mapping(dict(configuration=bad), staged)
            for field in config:
                bad = config.copy()
                del bad[field]
                with self.assertRaises(ValueError):
                    verify_scale.check_batch_mapping(dict(configuration=bad), staged)
            with self.assertRaises(ValueError):
                bad = dict(config, cuda_mapping=ORDERED if staged else STAGED)
                verify_scale.check_batch_mapping(dict(configuration=bad), staged)
        with self.assertRaises(ValueError):
            verify_scale.check_batch_mapping(dict(configuration=batch_config(True)), 1)

    def test_misplaced_flag_in_counters_cannot_substitute_for_configuration(self):
        counters = dict(workspace_oom_splits=0, staged_opt00_workspace=True)
        batch = dict(batches=counters, configuration=batch_config(True))
        del batch['configuration']['staged_opt00_workspace']
        with self.assertRaises(ValueError):
            verify_scale.check_batch_mapping(batch, True)
        with self.assertRaises(ValueError):
            verify_scale.check_oom_counters(batch, allow_oom_recovery=True)

    def test_row_mappings_and_scientific_checks(self):
        args = (dict(seed=7), 'binary', 'ptx', 15)
        verify_scale.validate(result_row(ORDERED), *args)
        with self.assertRaisesRegex(ValueError, 'execution policy'):
            verify_scale.validate(result_row(STAGED), *args)
        options = dict(expect_staged_opt00_workspace=True)
        verify_scale.validate(result_row(STAGED), *args, **options)
        for section, field, value, error in (
                ('configuration', 'cuda_mapping', ORDERED, 'execution policy'),
                ('cuda_execution', 'kernel_mapping', ORDERED, 'execution policy'),
                ('configuration', 'optimizer', 'opt01', 'execution policy'),
                ('effort', 'mc_proposals_requested', 15359, 'budget mismatch')):
            row = result_row(STAGED)
            manifest = json.loads(row['manifest_json'])
            manifest[section][field] = value
            row['manifest_json'] = json.dumps(manifest)
            with self.assertRaisesRegex(ValueError, error):
                verify_scale.validate(row, *args, **options)

    def test_cli_propagates_expectation_to_measured_rows(self):
        arrow = MagicMock(__version__='fixture')
        modules = {'pyarrow': arrow, 'pyarrow.parquet': arrow.parquet}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules):
            root = Path(tmp)
            folder = root / '1'
            folder.mkdir()
            library = root / 'library'
            library.write_text('row 0 a b c ligand pdbqt\n')
            ptx = root / 'kernel.ptx'
            ptx.write_text('fixture')
            plan = dict(sizes=[1], binary='binary', library=verify_scale.digest(library))
            (root / 'plan.json').write_text(json.dumps(plan))
            task = dict(task_id='t', seed=7, ligand_row=0, receptor=str(library), box_json=str(root / 'box'))
            (root / 'box').write_text(json.dumps(dict(center=[0]*3, size=[20]*3)))
            (root / '1.json').write_text(json.dumps(dict(tasks=[task])))
            db = folder / 'results.parquet'
            db.write_bytes(b'fixture')
            record = dict(name='1', count=1, manifest_sha256=verify_scale.digest(root / '1.json'),
                          result_sha256=verify_scale.digest(db))
            (root / 'verified.jsonl').write_text('{"name":"warm"}\n' + json.dumps(record))
            row = result_row(STAGED)
            manifest = json.loads(row['manifest_json'])
            manifest['cuda_execution']['ptx_sha256'] = verify_scale.digest(ptx)
            manifest['inputs'] = dict(
                ligand=dict(molecule_id='t', fdmol_path='library#row=0', fdmol_sha256='ligand',
                            pdbqt_sha256='pdbqt'),
                receptor=dict(fdmol_path=str(library), fdmol_sha256=plan['library']))
            manifest['box'] = dict(center_angstrom=[0]*3, size_angstrom=[20]*3)
            row['manifest_json'] = json.dumps(manifest)
            batch = dict(configuration=batch_config(True), batches=dict(workspace_oom_splits=0),
                         tasks=[dict(task, ligand='library#row=0', status='completed', modes_written=3,
                                     total_evaluations=20000, best_reported_score=-3)],
                         result_db_sha256=record['result_sha256'], stage_timing_ms=dict(total_evaluations=20000))
            (folder / 'batch_manifest.json').write_text(json.dumps(batch))
            # Exercise the real verifier without a PyArrow installation.
            parquet = arrow.parquet.ParquetFile.return_value
            parquet.metadata.num_rows = parquet.metadata.num_row_groups = 1
            block = MagicMock()
            block.to_pylist.return_value = [row]
            parquet.iter_batches.return_value = [block]
            out = root / 'report.json'
            argv = [str(root), str(out), '--library', str(library), '--ptx', str(ptx)]
            with self.assertRaisesRegex(ValueError, 'unexpected staged_opt00_workspace'):
                verify_scale.main(argv)
            verify_scale.main([*argv, '--expect-staged-opt00-workspace'])
            self.assertIs(json.loads(out.read_text())['expect_staged_opt00_workspace'], True)
