import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
import scale_wave
import verify_scale


ORDERED = 'ordered-pair-warp4-per-chain'
STAGED = 'ordered-pair-staged-opt00-warp4-per-chain'


def batch_config(staged):
    config = dict(ordered_pair_gradients=True, cuda_mapping=STAGED if staged else ORDERED)
    if staged:
        config.update(staged_opt00_workspace=True, reuse_workspaces=False, dynamic_slots=False)
    return config


def result_row(mapping, stored_modes=3):
    poses = [dict(rank=i, candidate_id=i, chain_id=i, proposal_index=0, reported_score=-4 + i)
             for i in range(1, stored_modes + 1)]
    scores = 'rank\tcandidate_id\tchain_id\tproposal_index\treported_score\n'
    scores += ''.join(f'{i}\t{i}\t{i}\t0\t{i-4}\n' for i in range(1, stored_modes + 1))
    files = {'poses.sdf': 'sdf', 'poses.pdbqt': 'pdbqt', 'scores.tsv': scores}
    manifest = dict(
        status='completed', exit_code=0, poses=poses,
        artifacts=[dict(path=name, bytes=len(data), sha256=hashlib.sha256(data.encode()).hexdigest())
                   for name, data in files.items()],
        configuration=dict(seed=7, backend='cuda', cuda_mapping=mapping, optimizer='opt00',
                           search_execution='resident-mc', search_strategy='mc-chains@1', exhaustiveness=1024,
                           mc_steps_per_chain=15, local_max_evaluations=128),
        cuda_execution=dict(ptx_sha256='ptx', device_ordinal=0, ptx_source='rust-bundled',
                            kernel_mapping=mapping),
        build=dict(executable_sha256='binary', source_revision=None, source_dirty=None),
        objective=dict(scorer='vina-pair-reference'),
        effort=dict(chains_requested=1024, chains_completed=1023, mc_proposals_requested=15360,
                    mc_proposals_completed=15345, total_local_solves=16372, energy_only_evaluations=0,
                    converged_local_solves=0, truncated_local_solves=16368, failed_local_solves=4,
                    num_modes_requested=9, num_modes_written=stored_modes, total_evaluations=20000))
    return dict(task_id='t', status='completed', failure_kind=None, best_score=-3,
                modes_written=stored_modes, total_evaluations=20000, manifest_json=json.dumps(manifest),
                poses_sdf=files['poses.sdf'], poses_pdbqt=files['poses.pdbqt'], scores_tsv=scores)


def summarize_fixture(stored_modes=3):
    tasks = [dict(task_id='t', seed=7, ligand_row=0, receptor='rec.fdmol')]
    manifest = dict(
        accounting=dict(pipeline_drained=True, credits_released=True,
                        tasks_total=1, completed=1, failed=0, cancelled=0),
        verified_tasks_reused=0,
        configuration=dict(backend='cuda', ptx_source='rust-bundled',
                           ordered_pair_gradients=True, resident_mc=True,
                           store_modes=stored_modes),
        recovery_profile=dict(verify_inputs=dict(count=2)),
        tasks=[dict(task_id='t', receptor='rec.fdmol', ligand='lib#row=0', seed=7,
                    status='completed', evaluations_complete=True, device_ordinal=0,
                    total_evaluations=20000, modes_written=stored_modes,
                    ligand_atoms=20, torsions=4, total_ms=12.5)],
    )
    return manifest, tasks


ORDINARY_FLAGS = ['--backend', 'cuda', '--resident-mc', '--ordered-pair-gradients', '--optimizer', 'opt00']
STAGED_FLAGS = [*ORDINARY_FLAGS, '--staged-opt00-workspace']


def make_scale_run(root, *, staged_plan=False, staged_warm=False, staged_measured=False,
                   include_warm=True, plan_extra=None, plan_drop=(), warm_batch_override=None,
                   warm_record=None, measured_batches_extra=None, measured_record_batches=None,
                   warm_config_extra=None, measured_config_extra=None):
    library = root / 'library'
    library.write_text('row 0 a b c ligand pdbqt\n')
    ptx = root / 'kernel.ptx'
    ptx.write_text('fixture')
    plan = dict(
        sizes=[1],
        binary='binary',
        library=verify_scale.digest(library),
        flags=list(STAGED_FLAGS if staged_plan else ORDINARY_FLAGS),
    )
    if staged_plan:
        plan['override'] = {'staged_opt00_workspace': True}
        plan['width_series'] = False
    if plan_extra:
        plan.update(plan_extra)
    for key in plan_drop:
        plan.pop(key, None)
    (root / 'plan.json').write_text(json.dumps(plan))

    task = dict(task_id='t', seed=7, ligand_row=0, receptor=str(library), box_json=str(root / 'box'))
    (root / 'box').write_text(json.dumps(dict(center=[0]*3, size=[20]*3)))
    (root / '1.json').write_text(json.dumps(dict(tasks=[task])))

    warm_entry = dict(name='warm') if warm_record is None else dict(warm_record)
    if include_warm:
        warm = root / 'warm'
        warm.mkdir()
        warm_cfg = batch_config(staged_warm)
        if warm_config_extra:
            warm_cfg.update(warm_config_extra)
        warm_batch = (dict(configuration=warm_cfg, batches=dict(workspace_oom_splits=0))
                      if warm_batch_override is None else dict(warm_batch_override))
        (warm / 'results.parquet').write_bytes(b'warm fixture')
        warm_batch['result_db_sha256'] = warm_entry['result_sha256'] = verify_scale.digest(warm / 'results.parquet')
        (warm / 'batch_manifest.json').write_text(json.dumps(warm_batch))

    folder = root / '1'
    folder.mkdir()
    db = folder / 'results.parquet'
    db.write_bytes(b'fixture')
    record = dict(name='1', count=1, manifest_sha256=verify_scale.digest(root / '1.json'),
                  result_sha256=verify_scale.digest(db))
    if measured_record_batches is not None:
        record['batches'] = measured_record_batches
    (root / 'verified.jsonl').write_text(json.dumps(warm_entry) + '\n' + json.dumps(record))

    row = result_row(STAGED if staged_measured else ORDERED)
    manifest = json.loads(row['manifest_json'])
    manifest['cuda_execution']['ptx_sha256'] = verify_scale.digest(ptx)
    manifest['inputs'] = dict(
        ligand=dict(molecule_id='t', active_torsion_count=8, fdmol_path='library#row=0', fdmol_sha256='ligand',
                    pdbqt_sha256='pdbqt'),
        receptor=dict(fdmol_path=str(library), fdmol_sha256=plan['library']))
    manifest['box'] = dict(center_angstrom=[0]*3, size_angstrom=[20]*3)
    row['manifest_json'] = json.dumps(manifest)
    measured_batches = dict(workspace_oom_splits=0)
    if measured_batches_extra:
        measured_batches.update(measured_batches_extra)
    measured_cfg = batch_config(staged_measured)
    if measured_config_extra:
        measured_cfg.update(measured_config_extra)
    batch = dict(configuration=measured_cfg, batches=measured_batches,
                 tasks=[dict(task, ligand='library#row=0', torsions=8, status='completed', modes_written=3,
                             total_evaluations=20000, best_reported_score=-3)],
                 result_db_sha256=record['result_sha256'], stage_timing_ms=dict(total_evaluations=20000))
    (folder / 'batch_manifest.json').write_text(json.dumps(batch))
    return library, ptx, row


def run_cli(root, library, ptx, row, extra_args=(), out_name='report.json'):
    arrow = MagicMock(__version__='fixture')
    parquet = arrow.parquet.ParquetFile.return_value
    parquet.metadata.num_rows = parquet.metadata.num_row_groups = 1
    block = MagicMock()
    block.to_pylist.return_value = [row]
    parquet.iter_batches.return_value = [block]
    out = root / out_name
    argv = [str(root), str(out), '--library', str(library), '--ptx', str(ptx), *extra_args]
    with patch.dict(sys.modules, {'pyarrow': arrow, 'pyarrow.parquet': arrow.parquet}):
        verify_scale.main(argv)
    return json.loads(out.read_text())


class VerifyScaleWorkspace(unittest.TestCase):
    def test_receipt_pins_plan_and_records_as_parsed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = make_scale_run(root)
            plan = root/'plan.json'
            records = root/'verified.jsonl'
            expected = verify_scale.digest(plan), verify_scale.digest(records)
            verify = verify_scale.verify

            def replace_after_verification(*args, **kwargs):
                result = verify(*args, **kwargs)
                plan.write_bytes(b'{}')
                records.write_bytes(b'')
                return result

            with patch.object(verify_scale, 'verify', side_effect=replace_after_verification):
                report = run_cli(root, *args)
            self.assertEqual((report['plan_sha256'], report['records_sha256']), expected)

    def test_dangling_warm_links_are_not_legacy_omissions(self):
        for db in (False, True):
            with self.subTest(db=db), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                args = make_scale_run(root, include_warm=db)
                path = root / 'warm'
                if db:
                    path /= 'results.parquet'
                    path.unlink()
                path.symlink_to(root / 'missing', target_is_directory=not db)
                with self.assertRaisesRegex(ValueError, 'warm (batch manifest|Parquet file)'):
                    run_cli(root, *args)
                self.assertFalse((root / 'report.json').exists())

    def test_warm_result_digest_binds_batch_record_and_parquet(self):
        # None removes the field; 'same' leaves the fixture's matching value.
        for label, batch_value, record_value, db, error in (
                ('produced', 'same', 'same', 'same', None),
                ('db_not_archived', 'same', 'same', None, None),
                ('record_drift', 'same', '0'*64, 'same', 'differs from verified record'),
                ('batch_drift', '0'*64, 'same', None, 'differs from verified record'),
                ('record_missing', 'same', None, 'same', 'differs from verified record'),
                ('batch_missing', None, 'same', 'same', 'differs from verified record'),
                ('both_missing', None, None, None, 'differs from verified record'),
                ('both_malformed', 'x'*64, 'x'*64, None, 'differs from verified record'),
                ('db_changed', 'same', 'same', b'changed', 'bad warm Parquet digest'),
                ('manifests_agree_db_differs', '0'*64, '0'*64, 'same', 'bad warm Parquet digest')):
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                args = make_scale_run(root)
                manifest = root/'warm/batch_manifest.json'
                records = root/'verified.jsonl'
                batch = json.loads(manifest.read_text())
                entries = [json.loads(line) for line in records.read_text().splitlines()]
                for target, field, value in ((batch, 'result_db_sha256', batch_value),
                                             (entries[0], 'result_sha256', record_value)):
                    if value is None:
                        del target[field]
                    elif value != 'same':
                        target[field] = value
                manifest.write_text(json.dumps(batch))
                records.write_text(''.join(json.dumps(entry) + '\n' for entry in entries))
                if db is None:
                    (root/'warm/results.parquet').unlink()
                elif db != 'same':
                    (root/'warm/results.parquet').write_bytes(db)
                if error:
                    with self.assertRaisesRegex(ValueError, error):
                        run_cli(root, *args)
                    self.assertFalse((root/'report.json').exists())
                else:
                    report = run_cli(root, *args)
                    self.assertIs(report['warm_batch_verified'], True)
                    self.assertEqual(report['warm_db_sha256'],
                                     None if db is None else entries[0]['result_sha256'])

    def test_report_active_torsions_and_shortfall_from_cross_checked_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = make_scale_run(root)
            report = run_cli(root, *args)['reports'][0]['effort_by_active_torsions']
            self.assertEqual(set(report), {'8-11', '8+', 'all'})
            for group in report.values():
                self.assertEqual(group['tasks'], 1)
                self.assertEqual(group['chains_requested'], 1024)
                self.assertEqual(group['missing_chains'], 1)
                self.assertEqual(group['missing_proposals'], 15)
            path = root/'1/batch_manifest.json'
            batch = json.loads(path.read_text())
            for bad in (7, False, 8.0, None):
                batch['tasks'][0]['torsions'] = bad
                path.write_text(json.dumps(batch))
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'torsion'):
                    run_cli(root, *args, out_name=f'bad-{bad}.json')

    def test_validate_rejects_false_effort_and_wrong_start_policy(self):
        for mapping in (ORDERED, STAGED):
            for group, key, value in [('configuration', 'init_sampler', 'halton'),
                                      ('configuration', 'search_evaluation_budget', 20000),
                                      ('configuration', 'search_strategy', 'other'),
                                      ('effort', 'mc_proposals_completed', 15360),
                                      ('effort', 'chains_completed', 1024),
                                      ('effort', 'failed_local_solves', 0)]:
                row = result_row(mapping)
                manifest = json.loads(row['manifest_json'])
                manifest[group][key] = value
                row['manifest_json'] = json.dumps(manifest)
                with self.subTest(mapping=mapping, key=key), self.assertRaises(ValueError):
                    verify_scale.validate(row, dict(seed=7), 'binary', 'ptx',
                                          expect_staged_opt00_workspace=mapping == STAGED)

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

    def test_rehashed_tsv_cannot_hide_invalid_modes(self):
        for case in ('boolean_id', 'infinite_second', 'duplicate_header', 'extra_cell',
                     'different_component', 'missing_component', 'different_feasible', 'valid_component'):
            with self.subTest(case=case):
                row = result_row(ORDERED)
                manifest = json.loads(row['manifest_json'])
                lines = row['scores_tsv'].splitlines()
                if case == 'boolean_id':
                    manifest['poses'][0]['chain_id'] = True
                elif case == 'infinite_second':
                    manifest['poses'][1]['reported_score'] = float('inf')
                    lines[2] = lines[2].replace('-2', 'inf')
                elif case == 'duplicate_header':
                    lines[0] = 'rank\t' + lines[0]
                    lines[1:] = ['99\t' + line for line in lines[1:]]
                elif case == 'extra_cell':
                    lines[1] += '\t99'
                else:
                    for pose in manifest['poses']:
                        pose['intermolecular'] = -3.5
                        pose['feasible'] = True
                    lines[0] += '\tfeasible'
                    lines[1:] = [line + '\ttrue' for line in lines[1:]]
                    if case == 'different_feasible':
                        manifest['poses'][1]['feasible'] = False
                    if case != 'missing_component':
                        lines[0] += '\tintermolecular'
                        lines[1:] = [line + '\t-3.500000' for line in lines[1:]]
                    if case == 'different_component':
                        manifest['poses'][2]['intermolecular'] = -4.5
                row['scores_tsv'] = '\n'.join(lines) + '\n'
                data = row['scores_tsv'].encode()
                manifest['artifacts'][2].update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
                row['manifest_json'] = json.dumps(manifest)
                if case == 'valid_component':
                    verify_scale.validate(row, dict(seed=7), 'binary', 'ptx')
                else:
                    with self.assertRaises(ValueError):
                        verify_scale.validate(row, dict(seed=7), 'binary', 'ptx')

    def test_scale_policy_in_rehashed_scores(self):
        def check(mapping=ORDERED, *, columns=('evaluation_mode', 'optimizer'),
                  change=None, build_mode='grid', section=None, legacy=False):
            row = result_row(mapping)
            manifest = json.loads(row['manifest_json'])
            if not legacy:
                manifest['schema_version'] = 'fd-dock-run-v1'
                if build_mode is not None:
                    manifest['code_build'] = dict(evaluation_mode=build_mode)
            if section:
                manifest[section]['refine_direct'] = 'rescore'
            lines = row['scores_tsv'].splitlines()
            for rank, line in enumerate(lines):
                values = dict(evaluation_mode='grid', optimizer='opt00')
                if change and rank == change[0]:
                    _, side, key, value = change
                    if side == 'pose':
                        manifest['poses'][rank - 1][key] = value
                    else:
                        values[key] = value
                lines[rank] = '\t'.join([line, *(values[k] if rank else k for k in columns)])
            row['scores_tsv'] = '\n'.join(lines) + '\n'
            data = row['scores_tsv'].encode()
            manifest['artifacts'][2].update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            row['manifest_json'] = json.dumps(manifest)
            verify_scale.validate(row, dict(seed=7), 'binary', 'ptx',
                                  expect_staged_opt00_workspace=mapping == STAGED)

        for mapping in (ORDERED, STAGED):
            check(mapping)
        for columns in ((), ('optimizer',), ('evaluation_mode',)):
            with self.subTest(columns=columns), self.assertRaises(ValueError):
                check(columns=columns)
        for key, bad in [('optimizer', 'opt01'), ('evaluation_mode', 'direct')]:
            for side in ('pose', 'tsv'):
                for rank, value in enumerate((bad, '', bad.upper()), 1):
                    with self.subTest(side=side, key=key, rank=rank), self.assertRaises(ValueError):
                        check(change=(rank, side, key, value))
        for section in ('configuration', 'objective'):
            with self.subTest(section=section), self.assertRaises(ValueError):
                check(section=section)
        for mode in ('grid+direct-rescore', None):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                check(build_mode=mode)
        check(legacy=True, columns=('optimizer',))
        with self.assertRaises(ValueError):
            check(legacy=True, change=(2, 'tsv', 'optimizer', 'opt01'))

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
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library, ptx, row = make_scale_run(root, staged_plan=True, staged_warm=True, staged_measured=True)
            with self.assertRaisesRegex(ValueError, 'staged-opt00-workspace'):
                run_cli(root, library, ptx, row)
            report = run_cli(root, library, ptx, row, ['--expect-staged-opt00-workspace'])
            self.assertIs(report['expect_staged_opt00_workspace'], True)
            self.assertIs(report['warm_batch_verified'], True)
            self.assertEqual(report['reports'][0]['batch_sha256'], verify_scale.digest(root/'1/batch_manifest.json'))
            self.assertEqual(report['warm_batch_sha256'], verify_scale.digest(root/'warm/batch_manifest.json'))

    def test_staged_cli_rejects_conflicting_plan_flags_or_override(self):
        cases = [
            ('missing_flags', dict(plan_drop=('flags',)), 'plan flags'),
            ('flags_missing_staged', dict(plan_extra=dict(flags=list(ORDINARY_FLAGS))), '--staged-opt00-workspace'),
            ('flags_missing_ordered', dict(plan_extra=dict(flags=['--staged-opt00-workspace'])),
             '--ordered-pair-gradients'),
            ('duplicate_staged_flag', dict(plan_extra=dict(flags=[*STAGED_FLAGS, '--staged-opt00-workspace'])),
             '--staged-opt00-workspace'),
            ('equals_staged_flag', dict(plan_extra=dict(flags=[*ORDINARY_FLAGS, '--staged-opt00-workspace=true'])),
             '--staged-opt00-workspace'),
            ('ragged_flag', dict(plan_extra=dict(flags=[*STAGED_FLAGS, '--ragged-mc'])), '--ragged-mc'),
            ('cpu', dict(plan_extra=dict(flags=['cpu' if f == 'cuda' else f for f in STAGED_FLAGS])), '--backend'),
            ('wrong_opt', dict(plan_extra=dict(flags=[*STAGED_FLAGS, '--optimizer', 'opt01'])), '--optimizer'),
            ('missing_resident', dict(plan_extra=dict(flags=[f for f in STAGED_FLAGS if f != '--resident-mc'])),
             '--resident-mc'),
            ('missing_override', dict(plan_drop=('override',)), 'plan override'),
            ('wrong_override_axis', dict(plan_extra=dict(override={'streams': 16})), 'plan override'),
            ('non_bool_override', dict(plan_extra=dict(override={'staged_opt00_workspace': 1})), 'plan override'),
            ('false_override', dict(plan_extra=dict(override={'staged_opt00_workspace': False})), 'plan override'),
            ('multi_axis_override', dict(plan_extra=dict(override={'staged_opt00_workspace': True, 'streams': 16})),
             'plan override'),
            ('soak_with_staged', dict(plan_extra=dict(soak_hours=1)), 'soak_hours'),
            ('width_series_with_staged', dict(plan_extra=dict(width_series=True)), 'width_series'),
        ]
        for label, kwargs, pattern in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                library, ptx, row = make_scale_run(
                    root, staged_plan=True, staged_warm=True, staged_measured=True, **kwargs)
                with self.assertRaisesRegex(ValueError, pattern):
                    run_cli(root, library, ptx, row, ['--expect-staged-opt00-workspace'])

    def test_ordinary_cli_rejects_unexpected_staged_plan_or_malformed_fields(self):
        cases = [
            ('staged_flag', dict(plan_extra=dict(flags=list(STAGED_FLAGS))), 'unexpected --staged-opt00-workspace'),
            ('staged_flag_eq', dict(plan_extra=dict(flags=[*ORDINARY_FLAGS, '--staged-opt00-workspace=false'])),
             'unexpected --staged-opt00-workspace'),
            ('staged_override_true', dict(plan_extra=dict(override={'staged_opt00_workspace': True})),
             'unexpected staged_opt00_workspace'),
            ('staged_override_false', dict(plan_extra=dict(override={'staged_opt00_workspace': False})),
             'unexpected staged_opt00_workspace'),
            ('staged_override_mixed', dict(plan_extra=dict(override={'streams': 16, 'staged_opt00_workspace': None})),
             'unexpected staged_opt00_workspace'),
            ('malformed_flags_none', dict(plan_extra=dict(flags=None)), 'invalid plan flags'),
            ('malformed_flags_str', dict(plan_extra=dict(flags='--staged-opt00-workspace')), 'invalid plan flags'),
            ('malformed_override_list', dict(plan_extra=dict(override=['staged_opt00_workspace'])),
             'invalid plan override'),
            ('malformed_override_bool', dict(plan_extra=dict(override=True)), 'invalid plan override'),
        ]
        for label, kwargs, pattern in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                library, ptx, row = make_scale_run(
                    root, staged_plan=False, staged_warm=False, staged_measured=False, **kwargs)
                with self.assertRaisesRegex(ValueError, pattern):
                    run_cli(root, library, ptx, row)

    def test_staged_rejects_second_workspace_axis(self):
        for key in ('reuse_workspaces', 'dynamic_slots'):
            flags = STAGED_FLAGS + ['--' + key.replace('_', '-')]
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_scale.check_plan_workspace(dict(flags=flags, override={'staged_opt00_workspace': True}), True)
            with self.subTest(config=key), self.assertRaises(ValueError):
                verify_scale.check_batch_mapping(dict(configuration=batch_config(True) | {key: True}), True)

    def test_clean_warmup_rejects_recovery_or_record_drift(self):
        for staged in (True, False):
            for actual, recorded in ((1, 1), (0, 1)):
                with tempfile.TemporaryDirectory() as tmp, self.subTest(staged=staged, actual=actual):
                    root = Path(tmp)
                    batch = dict(configuration=batch_config(staged), batches=dict(workspace_oom_splits=actual))
                    entry = dict(name='warm', batches=dict(workspace_oom_splits=recorded))
                    args = make_scale_run(root, staged_plan=staged, staged_warm=staged, staged_measured=staged,
                                          warm_batch_override=batch, warm_record=entry)
                    with self.assertRaisesRegex(ValueError, 'OOM'):
                        run_cli(root, *args, ['--expect-staged-opt00-workspace'] if staged else [])

    def test_warm_batch_must_match_workspace_mode(self):
        # Staged mode rejects ordinary warm batch, missing warm dir, empty warm dir, and misplaced counters.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library, ptx, row = make_scale_run(root, staged_plan=True, staged_warm=False, staged_measured=True)
            with self.assertRaisesRegex(ValueError, 'expected staged_opt00_workspace'):
                run_cli(root, library, ptx, row, ['--expect-staged-opt00-workspace'])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library, ptx, row = make_scale_run(
                root, staged_plan=True, staged_warm=True, staged_measured=True, include_warm=False)
            with self.assertRaisesRegex(ValueError, 'missing warm batch manifest'):
                run_cli(root, library, ptx, row, ['--expect-staged-opt00-workspace'])
            (root / 'warm').mkdir()
            with self.assertRaisesRegex(ValueError, 'missing warm batch manifest'):
                run_cli(root, library, ptx, row, ['--expect-staged-opt00-workspace'])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_warm = dict(configuration=batch_config(True),
                            batches=dict(workspace_oom_splits=0, staged_opt00_workspace=True))
            library, ptx, row = make_scale_run(
                root, staged_plan=True, staged_warm=True, staged_measured=True, warm_batch_override=bad_warm)
            with self.assertRaisesRegex(ValueError, 'misplaced staged_opt00_workspace'):
                run_cli(root, library, ptx, row, ['--expect-staged-opt00-workspace'])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library, ptx, row = make_scale_run(
                root, staged_plan=True, staged_warm=True, staged_measured=True,
                warm_record=dict(name='warm', batches=dict(staged_opt00_workspace=True)))
            with self.assertRaisesRegex(ValueError, 'misplaced staged_opt00_workspace'):
                run_cli(root, library, ptx, row, ['--expect-staged-opt00-workspace'])

        # Ordinary mode rejects staged warm batch and empty warm directory.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library, ptx, row = make_scale_run(root, staged_plan=False, staged_warm=True, staged_measured=False)
            with self.assertRaisesRegex(ValueError, 'unexpected staged_opt00_workspace'):
                run_cli(root, library, ptx, row)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library, ptx, row = make_scale_run(
                root, staged_plan=False, staged_warm=False, staged_measured=False, include_warm=False)
            (root / 'warm').mkdir()
            with self.assertRaisesRegex(ValueError, 'missing warm batch manifest'):
                run_cli(root, library, ptx, row)

    def test_ordinary_mode_preserves_genuine_legacy_controls(self):
        # 1. Pre-override legacy ordinary control (ordinary flags, no override key, ordinary warm batch).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library, ptx, row = make_scale_run(root, staged_plan=False, staged_warm=False, staged_measured=False)
            report = run_cli(root, library, ptx, row)
            self.assertIs(report['expect_staged_opt00_workspace'], False)
            self.assertIs(report['warm_batch_verified'], True)

        # 2. Ordinary control with a non-staged single-axis override (matched plan flags and batch configs).
        for override, extra, extra_flags, cfg_extra in (
                ({'streams': 16}, {'width_series': False}, ['--resident-streams', '16'],
                 {'resident_stream_limit': 16}),
                ({'reuse_workspaces': True}, {'width_series': False}, ['--reuse-workspaces'],
                 {'reuse_workspaces': True, 'dynamic_slots': False}),
                ({'max_inflight': 16}, {'width_series': True}, ['--max-inflight', '16'],
                 {'max_inflight': 16}),
        ):
            with self.subTest(override=override), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                library, ptx, row = make_scale_run(
                    root, staged_plan=False, staged_warm=False, staged_measured=False,
                    plan_extra=dict(override=override, flags=[*ORDINARY_FLAGS, *extra_flags], **extra),
                    warm_config_extra=cfg_extra, measured_config_extra=cfg_extra)
                report = run_cli(root, library, ptx, row)
                self.assertIs(report['expect_staged_opt00_workspace'], False)
                self.assertIs(report['warm_batch_verified'], True)

        # 3. Legacy ordinary control archived without warm/ directory or without plan flags.
        for label, kwargs in (
                ('no_warm_dir', dict(include_warm=False)),
                ('no_plan_flags', dict(include_warm=False, plan_drop=('flags',))),
        ):
            with self.subTest(legacy=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                library, ptx, row = make_scale_run(
                    root, staged_plan=False, staged_warm=False, staged_measured=False, **kwargs)
                report = run_cli(root, library, ptx, row)
                self.assertIs(report['expect_staged_opt00_workspace'], False)
                self.assertIs(report['warm_batch_verified'], False)

    def test_grid_oom_exact_retries_validation_and_return_shape(self):
        clean = {'batches': {'workspace_oom_splits': 0}}
        explicit_zero = {'batches': {'workspace_oom_splits': 0, 'grid_oom_exact_retries': 0}}
        self.assertEqual(verify_scale.check_oom_counters(clean, record=explicit_zero), (0, 0))
        self.assertEqual(verify_scale.check_oom_counters(explicit_zero, record=clean), (0, 0))

        recovered = {'batches': {'workspace_oom_splits': 0, 'grid_oom_exact_retries': 2}}
        with self.assertRaisesRegex(ValueError, 'forbids OOM.*grid_oom_exact_retries=2'):
            verify_scale.check_oom_counters(recovered)
        # Retain 2-tuple shape and workspace-only meaning of exact_retries.
        self.assertEqual(verify_scale.check_oom_counters(recovered, allow_oom_recovery=True), (0, 0))
        self.assertEqual(
            verify_scale.check_oom_counters(recovered, allow_oom_recovery=True, record=recovered),
            (0, 0),
        )
        self.assertEqual(
            verify_scale.check_oom_counters(recovered, allow_oom_recovery=True, record={'name': '1'}),
            (0, 0),
        )

        mixed = {'batches': {'workspace_oom_splits': 1, 'workspace_oom_exact_retries': 3,
                             'grid_oom_exact_retries': 2}}
        self.assertEqual(
            verify_scale.check_oom_counters(mixed, allow_oom_recovery=True, record=mixed),
            (1, 3),
        )

        # Record drift is rejected whenever batches is present on the record.
        for batch, record in (
                (recovered, clean),
                (recovered, explicit_zero),
                (recovered, {'batches': {'workspace_oom_splits': 0, 'grid_oom_exact_retries': 1}}),
                (clean, recovered),
                (explicit_zero, recovered),
        ):
            with self.subTest(batch=batch, record=record):
                with self.assertRaisesRegex(ValueError, 'counters differ'):
                    verify_scale.check_oom_counters(batch, allow_oom_recovery=True, record=record)

        # Reject non-integer, bool, and negative values in batch or record.
        for bad in (None, False, True, -1, 0.0, 1.0, '0', '2', [], {}):
            bad_container = {'batches': {'workspace_oom_splits': 0, 'grid_oom_exact_retries': bad}}
            with self.subTest(bad_batch=bad), self.assertRaisesRegex(ValueError, 'grid_oom_exact_retries'):
                verify_scale.check_oom_counters(bad_container, allow_oom_recovery=True)
            with self.subTest(bad_record=bad), self.assertRaisesRegex(ValueError, 'grid_oom_exact_retries'):
                verify_scale.check_oom_counters(clean, allow_oom_recovery=True, record=bad_container)

        # Reject misplaced grid_oom_exact_retries in batch or record, even when 0 and recovery is allowed.
        misplaced_batches = [
            ('batch_top', {'batches': {'workspace_oom_splits': 0}, 'grid_oom_exact_retries': 0}),
            ('batch_grid_cache', {'batches': {'workspace_oom_splits': 0},
                                  'grid_cache': {'grid_oom_exact_retries': 1}}),
            ('batch_configuration', {'batches': {'workspace_oom_splits': 0},
                                     'configuration': dict(batch_config(False), grid_oom_exact_retries=0)}),
        ]
        for label, bad_batch in misplaced_batches:
            with self.subTest(misplaced=label):
                with self.assertRaisesRegex(ValueError, 'misplaced grid_oom_exact_retries'):
                    verify_scale.check_oom_counters(bad_batch, allow_oom_recovery=True)
        with self.assertRaisesRegex(ValueError, 'misplaced grid_oom_exact_retries'):
            verify_scale.check_batch_mapping(misplaced_batches[2][1], False)

        misplaced_records = [
            ('record_top_no_batches', {'name': '1', 'grid_oom_exact_retries': 0}),
            ('record_top_with_batches', {'name': '1', 'batches': {'workspace_oom_splits': 0},
                                         'grid_oom_exact_retries': 0}),
            ('record_cache_no_batches', {'name': '1', 'cache': {'grid_oom_exact_retries': 1}}),
            ('record_grid_cache_with_batches', {'name': '1', 'batches': {'workspace_oom_splits': 0},
                                                'grid_cache': {'grid_oom_exact_retries': 0}}),
        ]
        for label, bad_record in misplaced_records:
            with self.subTest(misplaced_record=label):
                with self.assertRaisesRegex(ValueError, 'misplaced grid_oom_exact_retries'):
                    verify_scale.check_oom_counters(clean, allow_oom_recovery=True, record=bad_record)

    def test_cli_grid_oom_exact_retries_fresh_warm_measured_and_recovery(self):
        # Clean run reports grid_oom_exact_retries=0 on per-size report.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = make_scale_run(root)
            report = run_cli(root, *args)
            per_size = report['reports'][0]
            self.assertEqual(per_size['workspace_oom_splits'], 0)
            self.assertEqual(per_size['workspace_oom_exact_retries'], 0)
            self.assertEqual(per_size['grid_oom_exact_retries'], 0)
            self.assertIs(per_size['oom_recovery_allowed'], False)

        # Measured batch with grid_oom_exact_retries > 0 fails fresh qualification, passes with --allow-oom-recovery.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = make_scale_run(
                root,
                measured_batches_extra={'grid_oom_exact_retries': 2},
                measured_record_batches={'workspace_oom_splits': 0, 'grid_oom_exact_retries': 2},
            )
            with self.assertRaisesRegex(ValueError, 'forbids OOM'):
                run_cli(root, *args, out_name='fresh.json')
            report = run_cli(root, *args, ['--allow-oom-recovery'], out_name='recovery.json')
            per_size = report['reports'][0]
            self.assertEqual(per_size['workspace_oom_splits'], 0)
            self.assertEqual(per_size['workspace_oom_exact_retries'], 0)
            self.assertEqual(per_size['grid_oom_exact_retries'], 2)
            self.assertIs(per_size['oom_recovery_allowed'], True)

        # Measured record drift fails even with --allow-oom-recovery.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = make_scale_run(
                root,
                measured_batches_extra={'grid_oom_exact_retries': 2},
                measured_record_batches={'workspace_oom_splits': 0},
            )
            with self.assertRaisesRegex(ValueError, 'counters differ'):
                run_cli(root, *args, ['--allow-oom-recovery'])

        # Warm batch with grid_oom_exact_retries > 0 fails fresh qualification, passes with --allow-oom-recovery,
        # and rejects warm record drift.
        for staged in (False, True):
            flags = ['--expect-staged-opt00-workspace'] if staged else []
            with self.subTest(staged=staged, case='warm_retry'), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                warm_batches = dict(workspace_oom_splits=0, grid_oom_exact_retries=1)
                warm_batch = dict(configuration=batch_config(staged), batches=warm_batches)
                warm_entry = dict(name='warm', batches=warm_batches)
                args = make_scale_run(root, staged_plan=staged, staged_warm=staged, staged_measured=staged,
                                      warm_batch_override=warm_batch, warm_record=warm_entry)
                with self.assertRaisesRegex(ValueError, 'forbids OOM'):
                    run_cli(root, *args, flags, out_name='fresh.json')
                report = run_cli(root, *args, [*flags, '--allow-oom-recovery'], out_name='recovery.json')
                self.assertEqual(report['reports'][0]['grid_oom_exact_retries'], 0)
                self.assertIs(report['oom_recovery_allowed'], True)

            with self.subTest(staged=staged, case='warm_drift'), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                warm_batch = dict(configuration=batch_config(staged), batches=dict(workspace_oom_splits=0))
                warm_entry = dict(name='warm', batches=dict(workspace_oom_splits=0, grid_oom_exact_retries=1))
                args = make_scale_run(root, staged_plan=staged, staged_warm=staged, staged_measured=staged,
                                      warm_batch_override=warm_batch, warm_record=warm_entry)
                with self.assertRaisesRegex(ValueError, 'counters differ'):
                    run_cli(root, *args, [*flags, '--allow-oom-recovery'])

        # Legacy run without warm/ still rejects misplaced or nonzero warm record grid_oom_exact_retries.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = make_scale_run(
                root, include_warm=False,
                warm_record=dict(name='warm', batches=dict(workspace_oom_splits=0, grid_oom_exact_retries=1)),
            )
            with self.assertRaisesRegex(ValueError, 'forbids OOM'):
                run_cli(root, *args)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = make_scale_run(
                root, include_warm=False,
                warm_record=dict(name='warm', grid_oom_exact_retries=0),
            )
            with self.assertRaisesRegex(ValueError, 'misplaced grid_oom_exact_retries'):
                run_cli(root, *args, ['--allow-oom-recovery'])

    def test_check_batch_override_matches_switches_and_supported_axes(self):
        # Ordinary control (override=None): legacy omission and explicit False both pass; True/non-bool fail.
        verify_scale.check_batch_override(dict(configuration=batch_config(False)), None)
        verify_scale.check_batch_override(
            dict(configuration=dict(batch_config(False), reuse_workspaces=False, dynamic_slots=False)),
            None,
        )
        for switch in ('reuse_workspaces', 'dynamic_slots'):
            for bad in (True, 0, 1, None, 'false'):
                with self.subTest(none_switch=switch, bad=bad), self.assertRaisesRegex(ValueError, 'wrong switch'):
                    verify_scale.check_batch_override(
                        dict(configuration=dict(batch_config(False), **{switch: bad})),
                        None,
                    )

        # Boolean switch overrides require exact check_switches semantics (both switches explicit bools).
        for active, other in (('reuse_workspaces', 'dynamic_slots'), ('dynamic_slots', 'reuse_workspaces')):
            valid = dict(batch_config(False), **{active: True, other: False})
            verify_scale.check_batch_override(dict(configuration=valid), {active: True})
            for bad_cfg in (
                    batch_config(False),
                    dict(batch_config(False), **{active: True}),
                    dict(batch_config(False), **{active: True, other: True}),
                    dict(batch_config(False), **{active: False, other: False}),
                    dict(batch_config(False), **{active: 1, other: False}),
                    dict(batch_config(False), **{active: True, other: 0}),
                    dict(batch_config(False), **{active: True, other: None}),
            ):
                with self.subTest(active=active, bad_cfg=bad_cfg), self.assertRaisesRegex(ValueError, 'wrong switch'):
                    verify_scale.check_batch_override(dict(configuration=bad_cfg), {active: True})

        # Staged switch override delegates to staged batch mapping.
        verify_scale.check_batch_override(dict(configuration=batch_config(True)), {'staged_opt00_workspace': True})
        with self.assertRaises(ValueError):
            verify_scale.check_batch_override(dict(configuration=batch_config(False)), {'staged_opt00_workspace': True})

        # Numeric overrides check exact scaled integer receipt and reject unexpected active switches.
        for override, key, expected in (
                ({'device_budget_mib': 4096}, 'device_budget_bytes', 4096 * 1024 * 1024),
                ({'device_budget_mib': 16384}, 'device_budget_bytes', 16384 * 1024 * 1024),
                ({'max_inflight': 8}, 'max_inflight', 8),
                ({'streams': 16}, 'resident_stream_limit', 16),
                ({'verify_overlap': 8}, 'verify_overlap', 8),
        ):
            legacy_ok = dict(batch_config(False), **{key: expected})
            modern_ok = dict(legacy_ok, reuse_workspaces=False, dynamic_slots=False)
            verify_scale.check_batch_override(dict(configuration=legacy_ok), override)
            verify_scale.check_batch_override(dict(configuration=modern_ok), override)
            for bad_val in (None, expected + 1, float(expected), str(expected), True):
                with self.subTest(override=override, bad_val=bad_val), self.assertRaisesRegex(ValueError, key):
                    verify_scale.check_batch_override(dict(configuration=dict(batch_config(False), **{key: bad_val})),
                                                      override)
            with self.subTest(override=override, missing=key), self.assertRaisesRegex(ValueError, key):
                verify_scale.check_batch_override(dict(configuration=batch_config(False)), override)
            for switch in ('reuse_workspaces', 'dynamic_slots'):
                with self.subTest(override=override, switch=switch), self.assertRaisesRegex(ValueError, 'wrong switch'):
                    verify_scale.check_batch_override(
                        dict(configuration=dict(legacy_ok, **{switch: True})),
                        override,
                    )

        # Invalid override shapes/values fail closed.
        for bad_override in (
                {},
                {'unknown': 1},
                {'streams': 16, 'max_inflight': 16},
                {'reuse_workspaces': False},
                {'reuse_workspaces': 1},
                {'dynamic_slots': None},
                {'device_budget_mib': 1024},
                {'max_inflight': 64},
                {'streams': 8},
                {'streams': True},
                {'verify_overlap': 0},
                {'verify_overlap': 32},
                {'verify_overlap': True},
        ):
            with self.subTest(bad_override=bad_override), self.assertRaises(ValueError):
                verify_scale.check_batch_override(dict(configuration=batch_config(False)), bad_override)

    def test_cli_compares_warm_and_measured_batches_against_plan_override(self):
        cases = [
            ('reuse_workspaces', {'reuse_workspaces': True}, ['--reuse-workspaces'],
             {'reuse_workspaces': True, 'dynamic_slots': False},
             {'reuse_workspaces': False, 'dynamic_slots': False}, 'wrong switch'),
            ('dynamic_slots', {'dynamic_slots': True}, ['--dynamic-slots'],
             {'reuse_workspaces': False, 'dynamic_slots': True},
             {'reuse_workspaces': False, 'dynamic_slots': False}, 'wrong switch'),
            ('device_budget_mib', {'device_budget_mib': 4096}, ['--device-budget-mib', '4096'],
             {'device_budget_bytes': 4096 * 1024 * 1024},
             {'device_budget_bytes': 8192 * 1024 * 1024}, 'device_budget_bytes'),
            ('max_inflight', {'max_inflight': 16}, ['--max-inflight', '16'],
             {'max_inflight': 16}, {'max_inflight': 32}, 'max_inflight'),
            ('streams', {'streams': 16}, ['--resident-streams', '16'],
             {'resident_stream_limit': 16}, {'resident_stream_limit': 32}, 'resident_stream_limit'),
            ('verify_overlap', {'verify_overlap': 8}, ['--verify-overlap', '8'],
             {'verify_overlap': 8}, {'verify_overlap': 16}, 'verify_overlap'),
            ('reuse_depth', {'verify_overlap': 8}, ['--verify-overlap', '8', '--reuse-workspaces'],
             {'verify_overlap': 8, 'reuse_workspaces': True, 'dynamic_slots': False},
             {'verify_overlap': 8, 'reuse_workspaces': False, 'dynamic_slots': False}, 'wrong switch'),
        ]
        for label, override, extra_flags, good_cfg, bad_cfg, error in cases:
            # Both warm and measured match: passes.
            with self.subTest(case=label, mode='match'), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                args = make_scale_run(
                    root,
                    plan_extra=dict(override=override, flags=[*ORDINARY_FLAGS, *extra_flags], width_series=False),
                    warm_config_extra=good_cfg,
                    measured_config_extra=good_cfg,
                )
                report = run_cli(root, *args)
                self.assertIs(report['warm_batch_verified'], True)

            # Stripped legacy plan without flags still enforces override on warm and measured batches.
            with self.subTest(case=label, mode='no_flags'), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                args = make_scale_run(
                    root,
                    plan_extra=dict(override=override),
                    plan_drop=('flags',),
                    warm_config_extra=good_cfg,
                    measured_config_extra=good_cfg,
                )
                if label == 'reuse_depth':
                    with self.assertRaisesRegex(ValueError, 'wrong switch'):
                        run_cli(root, *args)
                else:
                    self.assertIs(run_cli(root, *args)['warm_batch_verified'], True)

            # Warm batch drift is rejected.
            with self.subTest(case=label, mode='warm_drift'), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                args = make_scale_run(
                    root,
                    plan_extra=dict(override=override, flags=[*ORDINARY_FLAGS, *extra_flags], width_series=False),
                    warm_config_extra=bad_cfg,
                    measured_config_extra=good_cfg,
                )
                with self.assertRaisesRegex(ValueError, error):
                    run_cli(root, *args)
                self.assertFalse((root / 'report.json').exists())

            # Measured batch drift is rejected.
            with self.subTest(case=label, mode='measured_drift'), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                args = make_scale_run(
                    root,
                    plan_extra=dict(override=override, flags=[*ORDINARY_FLAGS, *extra_flags], width_series=False),
                    warm_config_extra=good_cfg,
                    measured_config_extra=bad_cfg,
                )
                with self.assertRaisesRegex(ValueError, error):
                    run_cli(root, *args)
                self.assertFalse((root / 'report.json').exists())

            # Missing override receipt in measured batch is rejected (no inferred default).
            with self.subTest(case=label, mode='measured_missing'), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                args = make_scale_run(
                    root,
                    plan_extra=dict(override=override, flags=[*ORDINARY_FLAGS, *extra_flags], width_series=False),
                    warm_config_extra=good_cfg,
                )
                with self.assertRaisesRegex(ValueError, error):
                    run_cli(root, *args)

        # Ordinary control (no override) rejects active switches in warm or measured batch.
        for switch in ('reuse_workspaces', 'dynamic_slots'):
            for target in ('warm', 'measured'):
                with self.subTest(ordinary_switch=switch, target=target), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    kwargs = {f'{target}_config_extra': {switch: True}}
                    args = make_scale_run(root, **kwargs)
                    with self.assertRaisesRegex(ValueError, f'wrong switch: {switch}'):
                        run_cli(root, *args)

    def test_cli_rejects_plan_override_and_flag_conflicts(self):
        cases = [
            ('switch_flag_without_override', dict(plan_extra=dict(flags=[*ORDINARY_FLAGS, '--reuse-workspaces'])),
             'unexpected --reuse-workspaces'),
            ('dynamic_flag_without_override', dict(plan_extra=dict(flags=[*ORDINARY_FLAGS, '--dynamic-slots=true'])),
             'unexpected --dynamic-slots'),
            ('width_series_without_override', dict(plan_extra=dict(width_series=True)), 'width_series'),
            ('override_missing_flag', dict(plan_extra=dict(override={'streams': 16}, flags=list(ORDINARY_FLAGS))),
             '--resident-streams 16'),
            ('override_wrong_flag_value',
             dict(plan_extra=dict(override={'streams': 16}, flags=[*ORDINARY_FLAGS, '--resident-streams', '32'])),
             '--resident-streams 16'),
            ('override_equals_flag',
             dict(plan_extra=dict(override={'streams': 16}, flags=[*ORDINARY_FLAGS, '--resident-streams=16'])),
             '--resident-streams 16'),
            ('multiple_workspace_switches',
             dict(plan_extra=dict(override={'streams': 16}, flags=[*ORDINARY_FLAGS,
                                  '--resident-streams', '16', '--reuse-workspaces', '--dynamic-slots'])),
             'forbids multiple workspace switches'),
            ('reuse_with_dynamic_flag',
             dict(plan_extra=dict(override={'reuse_workspaces': True},
                                  flags=[*ORDINARY_FLAGS, '--reuse-workspaces', '--dynamic-slots'])),
             'forbids --dynamic-slots'),
            ('override_with_soak',
             dict(plan_extra=dict(override={'streams': 16}, soak_hours=1,
                                  flags=[*ORDINARY_FLAGS, '--resident-streams', '16'])),
             'soak_hours'),
            ('non_inflight_width_series',
             dict(plan_extra=dict(override={'streams': 16}, width_series=True,
                                  flags=[*ORDINARY_FLAGS, '--resident-streams', '16'])),
             'width_series'),
            ('unsupported_override_axis', dict(plan_extra=dict(override={'bogus': 1})), 'unsupported plan override'),
            ('multi_axis_override', dict(plan_extra=dict(override={'streams': 16, 'max_inflight': 16})),
             'invalid plan override'),
        ]
        for label, kwargs, pattern in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                args = make_scale_run(root, **kwargs)
                with self.assertRaisesRegex(ValueError, pattern):
                    run_cli(root, *args)
                self.assertFalse((root / 'report.json').exists())

    def test_validate_expected_stored_modes_opt_in(self):
        args = (dict(seed=7), 'binary', 'ptx', 15)
        row3 = result_row(ORDERED, stored_modes=3)
        row9 = result_row(ORDERED, stored_modes=9)

        # Positive: default and explicit 3 accept top-3; explicit 9 accepts all-nine.
        verify_scale.validate(row3, *args)
        verify_scale.validate(row3, *args, expected_stored_modes=3)
        verify_scale.validate(row9, *args, expected_stored_modes=9)
        verify_scale.validate(result_row(STAGED, stored_modes=9), *args,
                              expect_staged_opt00_workspace=True, expected_stored_modes=9)

        # Cross-rejection: default and explicit 3 reject nine-mode; explicit 9 rejects top-3.
        with self.assertRaisesRegex(ValueError, 'budget mismatch'):
            verify_scale.validate(row9, *args)
        with self.assertRaisesRegex(ValueError, 'budget mismatch'):
            verify_scale.validate(row9, *args, expected_stored_modes=3)
        with self.assertRaisesRegex(ValueError, 'budget mismatch'):
            verify_scale.validate(row3, *args, expected_stored_modes=9)

        # Keyword-only enforcement and exact int (3 or 9) validation.
        with self.assertRaises(TypeError):
            verify_scale.validate(row9, *args, False, None, 9)
        for bad in (None, False, True, 0, 1, 2, 4, 8, 10, -3, 3.0, 9.0, '3', '9'):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'invalid expected_stored_modes'):
                verify_scale.validate(row3, *args, expected_stored_modes=bad)

        # Nine-mode row mutations: high-rank score, rehashed/unhashed artifacts,
        # rank count, duplicate candidate, float counts, and artifact file count still 3.
        def mutate_row9(mutate, rehash_tsv=True):
            row = result_row(ORDERED, stored_modes=9)
            manifest = json.loads(row['manifest_json'])
            mutate(row, manifest)
            if rehash_tsv:
                data = row['scores_tsv'].encode()
                manifest['artifacts'][2].update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            row['manifest_json'] = json.dumps(manifest)
            return row

        # High-rank (rank 9) score mismatch with rehashed scores.tsv.
        def bad_rank9_pose_score(row, manifest):
            manifest['poses'][8]['reported_score'] = 99

        def bad_rank9_tsv_score(row, manifest):
            lines = row['scores_tsv'].splitlines()
            lines[9] = '9\t9\t9\t0\t99'
            row['scores_tsv'] = '\n'.join(lines) + '\n'

        # High-rank artifact corruption without rehash (scores.tsv and poses.sdf).
        def corrupt_rank9_tsv(row, manifest):
            lines = row['scores_tsv'].splitlines()
            lines[9] = '9\t9\t9\t0\t99'
            row['scores_tsv'] = '\n'.join(lines) + '\n'

        def corrupt_poses_sdf(row, manifest):
            row['poses_sdf'] = 'mutated sdf'

        # Duplicate candidate at rank 9 (matching TSV so candidate check triggers).
        def dup_rank9_candidate(row, manifest):
            manifest['poses'][8]['candidate_id'] = 1
            lines = row['scores_tsv'].splitlines()
            lines[9] = '9\t1\t9\t0\t5'
            row['scores_tsv'] = '\n'.join(lines) + '\n'

        # Truncated ranks (8 poses/rows despite modes_written=9).
        def truncated_ranks(row, manifest):
            manifest['poses'].pop()
            row['scores_tsv'] = '\n'.join(row['scores_tsv'].splitlines()[:-1]) + '\n'

        # Artifact file count must remain 3 even when 9 modes are stored.
        def extra_artifact(row, manifest):
            manifest['artifacts'].append(dict(path='extra.tsv', bytes=0, sha256='0' * 64))

        # Float or mismatched written counts.
        def float_manifest_modes(row, manifest):
            manifest['effort']['num_modes_written'] = 9.0

        def float_row_modes(row, manifest):
            row['modes_written'] = 9.0

        for label, mutate, rehash, pattern in (
                ('rank9_pose_score', bad_rank9_pose_score, True, 'mismatched mode 9 reported_score'),
                ('rank9_tsv_score', bad_rank9_tsv_score, True, 'mismatched mode 9 reported_score'),
                ('corrupt_rank9_tsv', corrupt_rank9_tsv, False, 'corrupt scores.tsv'),
                ('corrupt_poses_sdf', corrupt_poses_sdf, False, 'corrupt poses.sdf'),
                ('dup_rank9_candidate', dup_rank9_candidate, True, 'duplicate candidate'),
                ('truncated_ranks', truncated_ranks, True, 'rank count'),
                ('extra_artifact', extra_artifact, True, 'artifact count'),
                ('float_manifest_modes', float_manifest_modes, True, 'budget mismatch'),
                ('float_row_modes', float_row_modes, True, 'budget mismatch'),
        ):
            with self.subTest(case=label), self.assertRaisesRegex(ValueError, pattern):
                verify_scale.validate(mutate_row9(mutate, rehash_tsv=rehash), *args,
                                      expected_stored_modes=9)

    def test_summarize_expected_stored_modes_opt_in(self):
        m3, tasks3 = summarize_fixture(stored_modes=3)
        m9, tasks9 = summarize_fixture(stored_modes=9)

        # Positive: default and explicit 3 accept top-3; explicit 9 accepts all-nine.
        expected_groups = {
            'all': dict(n=1, p50_task_ms=12.5, p95_task_ms=None),
            'small': dict(n=1, p50_task_ms=12.5, p95_task_ms=None),
            'low_torsion': dict(n=1, p50_task_ms=12.5, p95_task_ms=None),
        }
        self.assertEqual(scale_wave.summarize(m3, tasks3), expected_groups)
        self.assertEqual(scale_wave.summarize(m3, tasks3, expected_stored_modes=3), expected_groups)
        self.assertEqual(scale_wave.summarize(m9, tasks9, expected_stored_modes=9), expected_groups)

        # Cross-rejection: default and explicit 3 reject nine-mode; explicit 9 rejects top-3.
        with self.assertRaisesRegex(ValueError, 'invalid execution'):
            scale_wave.summarize(m9, tasks9)
        with self.assertRaisesRegex(ValueError, 'invalid execution'):
            scale_wave.summarize(m9, tasks9, expected_stored_modes=3)
        with self.assertRaisesRegex(ValueError, 'invalid execution'):
            scale_wave.summarize(m3, tasks3, expected_stored_modes=9)

        # Keyword-only enforcement and exact int (3 or 9) validation.
        with self.assertRaises(TypeError):
            scale_wave.summarize(m9, tasks9, 9)
        for bad in (None, False, True, 0, 1, 2, 4, 8, 10, -3, 3.0, 9.0, '3', '9'):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'invalid expected_stored_modes'):
                scale_wave.summarize(m3, tasks3, expected_stored_modes=bad)

        # Config store_modes vs per-task modes_written mismatch and non-int rejection.
        m_task_mismatch, t_task_mismatch = summarize_fixture(stored_modes=9)
        m_task_mismatch['tasks'][0]['modes_written'] = 3
        with self.assertRaisesRegex(ValueError, 'invalid task result'):
            scale_wave.summarize(m_task_mismatch, t_task_mismatch, expected_stored_modes=9)

        m_cfg_mismatch, t_cfg_mismatch = summarize_fixture(stored_modes=9)
        m_cfg_mismatch['configuration']['store_modes'] = 3
        with self.assertRaisesRegex(ValueError, 'invalid execution'):
            scale_wave.summarize(m_cfg_mismatch, t_cfg_mismatch, expected_stored_modes=9)

        m_cfg_float, t_cfg_float = summarize_fixture(stored_modes=9)
        m_cfg_float['configuration']['store_modes'] = 9.0
        with self.assertRaisesRegex(ValueError, 'invalid execution'):
            scale_wave.summarize(m_cfg_float, t_cfg_float, expected_stored_modes=9)

        m_task_float, t_task_float = summarize_fixture(stored_modes=9)
        m_task_float['tasks'][0]['modes_written'] = 9.0
        with self.assertRaisesRegex(ValueError, 'invalid task result'):
            scale_wave.summarize(m_task_float, t_task_float, expected_stored_modes=9)
