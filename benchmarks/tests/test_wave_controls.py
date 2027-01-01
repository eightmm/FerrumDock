import hashlib
import io
import json
from pathlib import Path
import tempfile
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
from compare_overlap import compare, check_switches
from journal_memory import attempt as measure_journal
from compare_reuse import analyze as reuse_analyze, compare_builds, parse_args as reuse_parse_args, selection_stages, snapshot_stages
from overlap_pairs import order, paired_metric, validate_receipt
from overlap_pilot import stages as pilot_stages
from cpu_cache_pairs import paired
from recovery_wave import by_task, private_receptors, validate_drain, validate_execution
from recover_scale import prefix
from soak_report import matched_plans, memory, peak_rss, progress_counts
from speed55 import check_clean_batches, signature
from activity_report import ORDERED_MC_KERNEL, mc_launch_envelope, reduce_activity
from scale_wave import assign_receptors, execution_flags, journal_check, verify_readback, soak_steps
from verify_scale import check_build, check_inputs, check_oom_counters, verify_roster, digest, restart_record
from verify_sdf_export import expected, audit


class WaveControls(unittest.TestCase):
    def test_unobserved_commit_keeps_every_pair_without_imputing_a_timestamp(self):
        key = 'first_visible_journal_commit_s'
        for arm in 'AB':
            pairs = [{a: {key: 1.0} for a in 'AB'} for _ in range(10)]
            pairs[4][arm][key] = None
            result = paired_metric(pairs, key)
            self.assertIsNone(result['paired_delta_pct'])
            self.assertIsNone(result['ci95'])
            self.assertEqual(result['missing'][arm], 1)
            self.assertIn('not observed', result['reason'])

    def test_selection_stages_are_separate_positive_measurements(self):
        profile = dict(resident_candidate_selection=13., resident_wait_snapshot=9., resident_workspace=2.,
                       resident_tail=10., resident_no_pending=3., writer_commit_ack=1.)
        self.assertEqual(selection_stages(dict(stage_profile_ms=profile)),
                         {k+'_ms':v for k,v in profile.items()})
        for invalid in [0, -1, True, float('nan'), float('inf'), None]:
            with self.assertRaises(ValueError):
                selection_stages(dict(stage_profile_ms=dict(profile,resident_tail=invalid)))

    def test_no_pending_requires_a_drain_followed_by_another_submission(self):
        profile = dict(resident_candidate_selection=13., resident_wait_snapshot=9., resident_workspace=2.,
                       resident_tail=10., writer_commit_ack=1.)
        key = 'resident_no_pending_ms'
        observed = selection_stages(dict(stage_profile_ms=dict(profile, resident_no_pending=3.)))
        absent = selection_stages(dict(stage_profile_ms=profile))
        self.assertIsNone(absent[key])
        self.assertEqual(observed.keys(), absent.keys())
        for invalid in [None, True, -1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                selection_stages(dict(stage_profile_ms=dict(profile, resident_no_pending=invalid)))
        for name in profile:
            with self.assertRaises(ValueError):
                selection_stages(dict(stage_profile_ms={k:v for k,v in profile.items() if k != name}))
        for arm in 'AB':
            pairs = [dict(A=observed, B=observed) for _ in range(10)]
            pairs[4][arm] = absent
            result = paired_metric(pairs, key)
            self.assertIsNone(result['paired_delta_pct'])
            self.assertIsNone(result['ci95'])
            self.assertEqual(result['missing'][arm], 1)
            self.assertIn('not observed', result['reason'])

    def test_snapshot_breakdown_is_optional_but_complete_and_nested(self):
        profile = dict(resident_candidate_selection=13., resident_wait_snapshot=9., resident_workspace=2.,
                       resident_tail=10., resident_no_pending=3., writer_commit_ack=1.)
        batch = dict(stage_profile_ms=profile, batches=dict(peak_pending_chunks=16, packed_launches=1),
                     recovery_profile=dict(verify_overlap_wait=dict(count=16, ms=1.)))
        self.assertNotIn('resident_stream_sync_ms', pilot_stages(batch, 16))
        profile['resident_stream_sync'] = 8.
        with self.assertRaises(ValueError):
            pilot_stages(batch, 16)
        for value in (-1, True, float('nan'), float('inf'), 1.1):
            profile['resident_snapshot_decode'] = value
            with self.assertRaises(ValueError):
                pilot_stages(batch, 16)
        profile['resident_snapshot_decode'] = 1.
        self.assertEqual(pilot_stages(batch, 16)['resident_stream_sync_ms'], 8.)
        with self.assertRaises(ValueError):
            pilot_stages(batch, 15)

    def test_snapshot_stages_guards_enclosing_wait_types_and_finiteness(self):
        good = dict(resident_wait_snapshot=9., resident_stream_sync=8., resident_snapshot_decode=1.)
        self.assertEqual(snapshot_stages(dict(stage_profile_ms=good)),
                         dict(resident_stream_sync_ms=8., resident_snapshot_decode_ms=1.))
        self.assertEqual(snapshot_stages(dict(stage_profile_ms=dict(resident_wait_snapshot=0.,
                                                                    resident_stream_sync=0.,
                                                                    resident_snapshot_decode=0.))),
                         dict(resident_stream_sync_ms=0., resident_snapshot_decode_ms=0.))
        self.assertEqual(snapshot_stages(dict(stage_profile_ms=dict(resident_wait_snapshot=9.)), required=False), {})
        with self.assertRaises(ValueError):
            snapshot_stages(dict(stage_profile_ms=dict(resident_wait_snapshot=9.)))
        for bad_batch in ({}, dict(stage_profile_ms=None), dict(stage_profile_ms=[])):
            with self.assertRaises(ValueError):
                snapshot_stages(bad_batch)
        for bad_wait in (None, True, False, '9', -1, float('nan'), float('inf'), float('-inf')):
            with self.assertRaises(ValueError):
                snapshot_stages(dict(stage_profile_ms=dict(good, resident_wait_snapshot=bad_wait)))
        for key in ('resident_stream_sync', 'resident_snapshot_decode'):
            for bad in (None, True, False, '1', -0.1, float('nan'), float('inf'), float('-inf')):
                with self.assertRaises(ValueError):
                    snapshot_stages(dict(stage_profile_ms=dict(good, **{key: bad})))
        with self.assertRaises(ValueError):
            snapshot_stages(dict(stage_profile_ms=dict(good, resident_snapshot_decode=1.00001)))

    def test_abba_compare_reuse_snapshot_stages_and_zero_safe_stats(self):
        from contextlib import redirect_stderr
        from unittest.mock import patch
        base_argv = ['root', 'base', 'cand', 'reader', 'out', '100']
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            reuse_parse_args([*base_argv, '--snapshot-stages'])
        parsed = reuse_parse_args([*base_argv, '--abba', '--snapshot-stages'])
        self.assertTrue(parsed.abba and parsed.snapshot_stages and not parsed.selection_stages)
        self.assertFalse(reuse_parse_args([*base_argv, '--abba']).snapshot_stages)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            order_lines = [f't {i//2+1} {arm}' for i, arm in enumerate(['base', 'candidate', 'candidate', 'base'] * 5)]
            (root/'order.log').write_text('\n'.join(order_lines) + '\n')
            size = 100
            selection = dict(resident_candidate_selection=13., resident_wait_snapshot=9., resident_workspace=2.,
                             resident_tail=10., resident_no_pending=3., writer_commit_ack=1.)
            reports = {}
            for i in range(1, 11):
                pair = root/str(i)
                pair.mkdir()
                rep = dict(
                    identity=dict(roster='r'), tasks=size, evaluations=1000,
                    base=dict(wall_ms=100. + i, throughput=100000./(100. + i), peak_open=4),
                    candidate=dict(wall_ms=95. + i, throughput=100000./(95. + i), peak_open=4),
                    throughput_delta_pct=100 * ((100. + i)/(95. + i) - 1),
                    builds=dict(base='a', candidate='b'),
                )
                (pair/'pair.json').write_text(json.dumps(rep))
                reports[pair] = rep
                for arm in ('base', 'candidate'):
                    dest = pair/arm/str(size)
                    dest.mkdir(parents=True)
                    (dest/'batch_manifest.json').write_text(json.dumps(dict(stage_profile_ms=dict(selection))))

            def fake_compare(folder, binaries, reader, sz, *, reference=None, staged_trial=False, reuse_trial=False):
                self.assertFalse(staged_trial or reuse_trial)
                if reference is not None:
                    reference.setdefault('science', (dict(roster='r'), {}, (dict(calls=1),), dict(base='a', candidate='b')))
                return json.loads(json.dumps(reports[folder]))

            with patch('compare_reuse.compare_builds', side_effect=fake_compare), \
                 patch('compare_reuse.telemetry', return_value=dict(samples=1)):
                # Old receipts without snapshot fields remain backward compatible when opt-in flag is off.
                rows, summary = reuse_analyze(root, {}, Path('r'), size)
                self.assertEqual(len(rows), 20)
                self.assertNotIn('resident_stream_sync_ms', summary['stats'])
                with self.assertRaises(ValueError):
                    reuse_analyze(root, {}, Path('r'), size, snapshot=True)

                # Add valid nested snapshot timings to all 20 launches.
                for i in range(1, 11):
                    for arm, sync, dec in (('base', 5. + i*0.1, 1. + i*0.05), ('candidate', 4. + i*0.1, 1. + i*0.05)):
                        path = root/str(i)/arm/str(size)/'batch_manifest.json'
                        profile = dict(selection, resident_stream_sync=sync, resident_snapshot_decode=dec)
                        path.write_text(json.dumps(dict(stage_profile_ms=profile)))

                rows, summary = reuse_analyze(root, {}, Path('r'), size, stages=True, snapshot=True)
                self.assertEqual(len(rows), 20)
                for key in ('resident_stream_sync_ms', 'resident_snapshot_decode_ms'):
                    self.assertIn(key, rows[0])
                    self.assertIsNotNone(summary['stats'][key]['paired_delta_pct'])
                json.dumps(summary, allow_nan=False)

                # Zero base duration must not trigger ZeroDivisionError.
                zero_path = root/'3'/'base'/str(size)/'batch_manifest.json'
                zero_profile = dict(selection, resident_stream_sync=0., resident_snapshot_decode=1.)
                zero_path.write_text(json.dumps(dict(stage_profile_ms=zero_profile)))
                _, zero_summary = reuse_analyze(root, {}, Path('r'), size, snapshot=True)
                sync_stat = zero_summary['stats']['resident_stream_sync_ms']
                self.assertIsNone(sync_stat['paired_delta_pct'])
                self.assertIsNone(sync_stat['ci95'])
                self.assertIn('zero baseline', sync_stat['reason'])
                self.assertGreater(sync_stat['medians']['A'], 0)
                json.dumps(zero_summary, allow_nan=False)

                # Corrupting the 20th launch fails closed.
                bad_path = root/'10'/'base'/str(size)/'batch_manifest.json'
                bad_profile = dict(selection, resident_stream_sync=8.5, resident_snapshot_decode=1.)
                bad_path.write_text(json.dumps(dict(stage_profile_ms=bad_profile)))
                with self.assertRaises(ValueError):
                    reuse_analyze(root, {}, Path('r'), size, snapshot=True)

    def test_full_sdf_export_preserves_records_and_orders_ties_by_id(self):
        def row(name, score):
            return dict(task_id=name, best_score=score, status='completed', modes_written=1,
                        poses_sdf=f'{name} payload\n$$$$\n')
        rows = [row('b', -0.0), row('a', 0.0), row('c', -2.0)]
        index = expected(rows, 3, 1)
        text = b''.join(f'{k} payload\n>  <FD_TASK_ID>\n{k}\n\n>  <FD_TASK_RANK>\n{i}\n\n>  <FD_MODE>\n1\n\n$$$$\n'.encode()
                        for i, k in enumerate('cab', 1))
        audit(io.BytesIO(text), index, 1)
        for bad in (text[:-1], text + text, text.replace(b'payload', b'wrong'),
                    text.replace(b'\na\n', b'\nb\n'), text.replace(b'\n1\n', b'\n2\n')):
            with self.assertRaises(ValueError):
                audit(io.BytesIO(bad), index, 1)
        for bad in (rows[:-1], rows + rows[:1], rows[:2] + rows[:1]):
            with self.assertRaises(ValueError):
                expected(bad, 3, 1)

    def test_reuse_comparison_requires_two_distinct_executables(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root/'binary'
            exe.write_bytes(b'same build')
            with self.assertRaisesRegex(ValueError, 'distinct builds'):
                compare_builds(root, dict(base=exe, candidate=exe), None, 1000)

    def test_staged_trial_only_allows_one_clean_build_and_one_switch(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root/'fd'
            exe.write_bytes(b'fd')
            identity = dict(binary=digest(exe), multi=True, ptx='ptx', roster='r', library='l')
            revision = 'a' * 40
            for arm in ('base', 'candidate'):
                folder = root/arm
                (folder/'1').mkdir(parents=True)
                (folder/'warm').mkdir()
                batch = dict(stage_timing_ms=dict(prepare_ms_total=1), batches=dict(workspace_oom_splits=0),
                             configuration=dict(reuse_workspaces=False, dynamic_slots=False, resident_stream_limit=32,
                                                max_inflight=32, verify_overlap=16, verify_overlap_receptors=4))
                (folder/'warm/batch_manifest.json').write_text(json.dumps(batch))
                (folder/'1/batch_manifest.json').write_text(json.dumps(batch))
                flags = ['--ordered-pair-gradients']
                if arm == 'candidate':
                    flags.append('--staged-opt00-workspace')
                (folder/'plan.json').write_text(json.dumps(dict(flags=flags, inputs={}, script='s')))
                (folder/'verified.jsonl').write_text('receipt')
                (folder/'1/results.parquet').write_bytes(b'db')
                record = dict(n=1, roster='r', receptor_count=4, effort={'calls': 2},
                              build=[revision, False], embedded_clean_revision=True,
                              sha256=digest(folder/'1/results.parquet'))
                proof = dict(identity, reports=[record], expected_revision=revision, verifier='v',
                             source_verified=True, oom_recovery_allowed=False,
                             effort_validator=digest(Path(__file__).resolve().parents[1]/'empirical_scoring/scale_effort.py'),
                             expect_staged_opt00_workspace=arm == 'candidate', warm_batch_verified=True,
                             warm_batch_sha256=digest(folder/'warm/batch_manifest.json'),
                             plan_sha256=digest(folder/'plan.json'), records_sha256=digest(folder/'verified.jsonl'))
                (root/(arm+'.json')).write_text(json.dumps(proof))

            def inspected(folder, reader, size, overlap, *, override):
                self.assertEqual(override, {'staged_opt00_workspace': True} if folder.name == 'candidate' else None)
                return identity.copy(), {'id': (dict(total_evaluations=2),)}, dict(wall_ms=1, throughput=1000)

            with patch('compare_reuse.inspect', side_effect=inspected):
                args = (root, dict(base=exe, candidate=exe), None, 1)
                report = compare_builds(*args, staged_trial=True)
                self.assertEqual(report['revision'], revision)
                self.assertEqual(report['identity']['binary'], digest(exe))
                for change in [dict(warm_batch_sha256='changed'), dict(warm_batch_verified=False),
                               dict(oom_recovery_allowed=True), dict(expected_revision=None),
                               dict(expect_staged_opt00_workspace=False), dict(expected_revision='b'*40),
                               dict(reports=[dict(record, restart_summary_sha256='r')])]:
                    (root/'candidate.json').write_text(json.dumps(dict(proof, **change)))
                    with self.subTest(change=change), self.assertRaises(ValueError):
                        compare_builds(*args, staged_trial=True)

    def test_reuse_trial_keeps_ordered_mapping_and_requires_one_axis(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root/'fd'
            exe.write_bytes(b'fd')
            revision = 'a' * 40
            identity = dict(binary=digest(exe), multi=True, ptx='ptx')
            for arm in ('base', 'candidate'):
                folder = root/arm
                (folder/'1').mkdir(parents=True)
                (folder/'warm').mkdir()
                reuse = arm == 'candidate'
                batch = dict(configuration=dict(reuse_workspaces=reuse, dynamic_slots=False, resident_stream_limit=32,
                                                max_inflight=32, verify_overlap=16, verify_overlap_receptors=4),
                             batches=dict(workspace_oom_splits=0), stage_timing_ms=dict(prepare_ms_total=1))
                for name in ('1', 'warm'):
                    (folder/name/'batch_manifest.json').write_text(json.dumps(batch))
                flags = ['--ordered-pair-gradients'] + (['--reuse-workspaces'] if reuse else [])
                (folder/'plan.json').write_text(json.dumps(dict(flags=flags, inputs={}, script='s')))
                record = dict(build=[revision, False], embedded_clean_revision=True)
                proof = dict(reports=[record], expected_revision=revision, verifier='v',
                             effort_validator=digest(Path(__file__).resolve().parents[1]/'empirical_scoring/scale_effort.py'),
                             oom_recovery_allowed=False, warm_batch_verified=True,
                             warm_batch_sha256=digest(folder/'warm/batch_manifest.json'))
                (root/(arm+'.json')).write_text(json.dumps(proof))

            def inspected(folder, reader, size, overlap, *, override):
                self.assertEqual(override, {'reuse_workspaces': True} if folder.name == 'candidate' else None)
                return identity.copy(), {'id': (dict(total_evaluations=2),)}, dict(wall_ms=1, throughput=1000)

            args = (root, dict(base=exe, candidate=exe), None, 1)
            with patch('compare_reuse.inspect', side_effect=inspected), \
                    patch('compare_reuse.validate_receipt', return_value={}) as receipt:
                report = compare_builds(*args, reuse_trial=True)
                self.assertTrue(report['reuse_workspace_trial'])
                self.assertTrue(all(c.kwargs['staged'] is False for c in receipt.call_args_list))
                with self.assertRaises(ValueError):
                    compare_builds(*args, reuse_trial=True, staged_trial=True)
                warm = root/'candidate/warm/batch_manifest.json'
                for stale in (None, '0'*64):
                    for arm in ('base', 'candidate'):
                        path = root/(arm+'.json')
                        previous = json.loads(path.read_text())
                        path.write_text(json.dumps(dict(previous, effort_validator=stale)))
                    with self.subTest(stale=stale), self.assertRaisesRegex(ValueError, 'validator'):
                        compare_builds(*args, reuse_trial=True)
                base = root/'base.json'
                base.write_text(json.dumps(dict(json.loads(base.read_text()), effort_validator=proof['effort_validator'])))
                for key, value in [('dynamic_slots', True), ('resident_stream_limit', 8), ('verify_overlap', 0)]:
                    warm.write_text(json.dumps(dict(batch, configuration=batch['configuration'] | {key: value})))
                    (root/'candidate.json').write_text(json.dumps(dict(proof, warm_batch_sha256=digest(warm))))
                    with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'warm'):
                        compare_builds(*args, reuse_trial=True)
                warm.write_text(json.dumps(dict(batch, configuration=batch['configuration'] | {'reuse_workspaces': False})))
                proof['warm_batch_sha256'] = digest(warm)
                (root/'candidate.json').write_text(json.dumps(proof))
                with self.assertRaisesRegex(ValueError, 'warm'):
                    compare_builds(*args, reuse_trial=True)

    def test_ordered_switches_match_screen_writer(self):
        plain = dict(ordered_pair_gradients=True, cuda_mapping='ordered-pair-warp4-per-chain',
                     reuse_workspaces=False, dynamic_slots=False)
        staged = dict(plain, staged_opt00_workspace=True,
                      cuda_mapping='ordered-pair-staged-opt00-warp4-per-chain')
        flags = ['--staged-opt00-workspace']
        check_switches({'configuration': plain}, [])
        check_switches({'configuration': staged}, flags)
        for config, args in [(plain, flags), (staged, []), (dict(plain, reuse_workspaces=0), []),
                             (dict(plain, staged_opt00_workspace=False), []),
                             (dict(staged, cuda_mapping=plain['cuda_mapping']), flags),
                             (dict(plain, cuda_mapping=staged['cuda_mapping']), [])]:
            with self.subTest(config=config, args=args), self.assertRaises(ValueError):
                check_switches({'configuration': config}, args)

    def test_paired_order_and_receipts_fail_closed(self):
        lines = [f'time {i//2+1} {mode}' for i, mode in enumerate(['inline','overlap','overlap','inline']*5)]
        order(lines)
        reuse = [line.replace('inline', 'base').replace('overlap', 'candidate') for line in lines]
        order(reuse, ('base', 'candidate'))
        with self.assertRaises(ValueError):
            order(reuse, ('candidate', 'base'))
        with self.assertRaises(ValueError):
            order(reuse)
        for bad in (lines[:-1], lines[::-1], [*lines, lines[-1]]):
            with self.assertRaises(ValueError):
                order(bad)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'1000').mkdir()
            for path in ('plan.json', 'verified.jsonl', '1000/results.parquet'):
                (root/path).write_text(path)
            identity = dict(binary='b', ptx='p', library='l', roster='r')
            record = dict(roster='r', n=1000, receptor_count=4, effort={'calls': 2},
                          sha256=digest(root/'1000/results.parquet'))
            proof = dict(identity, source_verified=True, multi=True, reports=[record],
                         plan_sha256=digest(root/'plan.json'), records_sha256=digest(root/'verified.jsonl'))
            self.assertEqual(validate_receipt(root, 1000, identity, proof), record['effort'])
            for invalid in (True, None, 0):
                for evidence in (dict(proof, oom_recovery_allowed=invalid),
                                 dict(proof, reports=[dict(record, oom_recovery_allowed=invalid)])):
                    with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'OOM'):
                        validate_receipt(root, 1000, identity, evidence)
            for field in ('workspace_oom_splits', 'workspace_oom_exact_retries', 'grid_oom_exact_retries'):
                for invalid in (1, False, '0', -1):
                    with self.subTest(field=field, invalid=invalid), self.assertRaisesRegex(ValueError, 'OOM'):
                        validate_receipt(root, 1000, identity, dict(proof, reports=[dict(record, **{field: invalid})]))
            staged = dict(proof, expect_staged_opt00_workspace=True)
            self.assertEqual(validate_receipt(root, 1000, identity, staged, staged=True), record['effort'])
            for evidence, expected in [(proof, True), (staged, False),
                                       (dict(proof, expect_staged_opt00_workspace=1), True)]:
                with self.assertRaises(ValueError):
                    validate_receipt(root, 1000, identity, evidence, staged=expected)
            for field in ('binary', 'ptx', 'library', 'source_verified', 'plan_sha256', 'records_sha256'):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    validate_receipt(root, 1000, identity, dict(proof, **{field: False}))
            (root/'1000/results.parquet').write_text('changed')
            with self.assertRaises(ValueError):
                validate_receipt(root, 1000, identity, proof)

    def test_compare_overlap_requires_matched_work_before_timing(self):
        ident = dict(binary='same', roster='fixed')
        rows = {'a': ['hash', {'total_evaluations': 50}]}
        before = (ident, rows, dict(wall_ms=100, throughput=10))
        after = dict(wall_ms=50, throughput=20)
        self.assertEqual(compare(before, (ident, rows, after))['throughput_delta_pct'], 100)
        for other in [(dict(ident, binary='other'), rows, after),
                      (ident, {'a': ['hash', {'total_evaluations': 49}]}, after),
                      (ident, {'a': ['other', {'total_evaluations': 50}]}, after),
                      (ident, rows, dict(after, wall_ms=49))]:
            with self.assertRaises(ValueError):
                compare(before, other)

    def test_duplicate_after_full_prefix_is_not_hidden(self):
        line = 'a\t0\t3\t10\tx\ty\tz\t{}\n'
        self.assertEqual(set(signature([line], {'a'})), {'a'})
        with self.assertRaises(ValueError):
            signature([line, line.replace('a', 'b'), line], {'a'})
        with self.assertRaises(ValueError):
            signature([], {'a'})

    def test_journal_probe_requires_specific_post_load_rejection(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root/'probe'
            timer = root/'timer'
            timer.write_text('#!/bin/sh\nshift 4\nexec "$@"\n')
            timer.chmod(0o700)
            override = patch('journal_memory.timer_command', return_value=str(timer))
            self.addCleanup(override.stop)
            override.start()
            for tag, rc, message in [('success', 0, 'done'), ('corrupt', 1, 'journal digest mismatch')]:
                exe.write_text(f'#!/bin/sh\necho "{message}" >&2\nexit {rc}\n')
                exe.chmod(0o700)
                with self.assertRaisesRegex(ValueError, 'unexpected outcome'):
                    measure_journal(exe, root, root, tag)

    def test_soak_memory_comparison_only_allows_build_change(self):
        base = dict(binary='a', flags=['--mc-steps', '24'], sizes=[100000], reader='r', script='s')
        candidate = dict(base, binary='b')
        matched_plans(base, candidate)
        for bad in (base, dict(candidate, flags=['--mc-steps', '15']), dict(candidate, reader='other'),
                    dict(candidate, extra=True), dict(candidate, sizes=[1000])):
            with self.assertRaises(ValueError):
                matched_plans(base, bad)

    def test_soak_uses_elapsed_time_and_preserves_missing_samples(self):
        rows = [dict(elapsed_s=str(i+0.5), rss_kib=str(1024*(i+1)), vram_mib='900') for i in range(20)]
        rows[0]['vram_mib'] = ''
        windows, gap = memory(rows, 20)
        self.assertEqual((gap, windows[0]['rss_median_mib'], windows[0]['vram_missing']), (1, 1.5, 1))
        self.assertEqual(windows[-1]['rss_max_mib'], 20)
        for bad in (rows[2:], rows[::-1], rows + rows[-1:], [dict(rows[0], elapsed_s='nan')] + rows[1:]):
            with self.assertRaises(ValueError):
                memory(bad, 20)

    def test_soak_rejects_sparse_process_memory_even_with_readings_in_each_decile(self):
        sparse = [dict(elapsed_s=str(i + 10), rss_kib='1024', vram_mib='900')
                  for i in range(0, 300, 30)]
        with self.assertRaisesRegex(ValueError, 'memory sample gap'):
            memory(sparse, 300)
        dense = [dict(elapsed_s=str(i + 0.5), rss_kib='1024', vram_mib='900')
                 for i in range(300)]
        for key in ('rss_kib', 'vram_mib'):
            for gap in (range(17), range(100, 117), range(283, 300)):
                with self.subTest(key=key, gap=gap):
                    rows = [dict(row, **{key: ''}) if i in gap else row for i, row in enumerate(dense)]
                    with self.assertRaisesRegex(ValueError, 'memory sample gap'):
                        memory(rows, 300)
            rows = [dict(row, **{key: ''}) if i in range(100, 114) else row for i, row in enumerate(dense)]
            self.assertEqual(memory(rows, 300)[1], 1)

    def test_soak_peak_rss_must_equal_hash_bound_receipt(self):
        verified = dict(peak_rss_mib=620.5)
        self.assertEqual(peak_rss(verified.copy(), verified), 620.5)
        for attempt in ({}, dict(peak_rss_mib=621), dict(peak_rss_mib='620.5')):
            with self.assertRaisesRegex(ValueError, 'GNU time RSS receipt drift'):
                peak_rss(attempt, verified)
        for invalid in (True, 0, -1, float('inf'), float('nan')):
            with self.assertRaisesRegex(ValueError, 'GNU time RSS receipt drift'):
                peak_rss(dict(peak_rss_mib=invalid), dict(peak_rss_mib=invalid))

    def test_soak_progress_requires_clean_endpoints(self):
        lines = [f'progress {i}/100 completed={i} failed=0 reused=0 eta_s=unknown' for i in (0, 50, 100)]
        self.assertEqual(progress_counts(lines, 100), [0, 50, 100])
        for bad in (lines[1:], lines[:-1], lines[::-1], [lines[0], lines[1].replace('failed=0','failed=1'), lines[2]]):
            with self.assertRaises(ValueError):
                progress_counts(bad, 100)

    def test_soak_effort_is_separate_from_speed_controls(self):
        self.assertEqual((soak_steps(1), soak_steps(6)), (24, 160))
        for bad in (True, 0, 2, 6.0):
            with self.assertRaises(ValueError):
                soak_steps(bad)
        flags = execution_flags(True, False, True)
        self.assertEqual(flags[flags.index('--mc-steps') + 1], '15')

    def test_restart_receipt_rejects_unbalanced_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'resumed').mkdir()
            (root/'interrupted.jsonl').write_text('prefix')
            def write(name, **data):
                (root/(name+'.json')).write_text(json.dumps(data))
            write('plan', binary='b', roster='r', minimum=5)
            write('summary', count=10, identical_per_id=True, progress=5, reused=6, retries=2,
                  result_sha256='new', total_evaluations=90)
            write('interrupted', returncode=-9, journal=digest(root/'interrupted.jsonl'),
                  progress=5, committed=6, pending=['a','b'])
            record = dict(count=10, manifest_sha256='r', result_sha256='old', stages=dict(total_evaluations=90))
            for count in (8, 7):
                write('resumed/batch_manifest', verified_tasks_reused=6, stage_timing_ms=record['stages'],
                      recovery_profile=dict(verify_inputs=dict(count=count)))
                if count == 8:
                    self.assertEqual(restart_record(root, record, 'b')['result_sha256'], 'new')
                else:
                    with self.assertRaises(ValueError):
                        restart_record(root, record, 'b')

    def test_restart_prefix_counts_only_open_intents(self):
        events = [dict(kind='intent', task_id=k) for k in ('a', 'b')]
        events += [dict(kind='observed', task_id='a'), dict(kind='db_commit', task_id='b')]
        self.assertEqual(prefix(events, ['a', 'b', 'c']), (1, {'a'}))
        for bad in [events + [events[-1]], events[:1] + events[2:], events + [events[0]],
                    events + [dict(kind='db_commit', task_id='c')]]:
            with self.assertRaises(ValueError):
                prefix(bad, ['a', 'b'])
        with self.assertRaises(ValueError):
            prefix([dict(kind='intent', task_id=i) for i in range(33)], range(33))

    def test_recovery_probes_use_independent_private_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            tasks = [dict(task_id=str(i)) for i in range(8)]
            root = Path(tmp)/'fixtures'
            private_receptors(tasks, root)
            self.assertEqual(len({r['receptor'] for r in tasks}), 4)
            self.assertEqual(tasks[0]['receptor'], tasks[4]['receptor'])
            for t in tasks[:4]:
                folder = Path(t['receptor']).parent
                self.assertEqual(folder.parent, root)
                for name in ('receptor.fdmol', 'receptor.pdbqt', 'box.json'):
                    src = Path(__file__).resolve().parents[2]/'fixtures/pdb_complexes'/folder.name/name
                    self.assertFalse(src.samefile(folder/name))
                    self.assertEqual(digest(src), digest(folder/name))
            with self.assertRaises(FileExistsError):
                private_receptors(tasks, root)

    def test_recovery_requires_measured_drains_and_fresh_dispatches(self):
        peaks = dict(unfinished=0, running_batches=0, occupied_slots=0, grid_pins=0, pending_loads=0, work_bytes=0)
        valid = dict(scheduler_drain_samples=1, scheduler_drain_max=peaks, verified_tasks_reused=2,
                     ready_wait_attempts=3, max_ready_wait_ms=1.2)
        self.assertEqual(validate_drain(valid, 5)['attempts'], 3)
        for key in peaks:
            for bad in (1, False, None):
                with self.assertRaises(ValueError):
                    validate_drain(dict(valid, scheduler_drain_max={**peaks, key: bad}), 5)
        for change in (dict(scheduler_drain_samples=0), dict(scheduler_drain_max={}),
                       dict(ready_wait_attempts=5), dict(max_ready_wait_ms=float('nan')),
                       dict(max_ready_wait_ms=False), dict(max_ready_wait_ms=-1)):
            with self.assertRaises(ValueError):
                validate_drain({**valid, **change}, 5)

    def test_recovery_rejects_fallback_and_leaked_credits(self):
        accounting = dict(completed=2, tasks_total=2, pipeline_drained=True, credits_released=True,
                          failed=0, cancelled=0)
        task = dict(status='completed', evaluations_complete=True, total_evaluations=10, device_ordinal=None)
        m = dict(configuration=dict(backend='cpu'), accounting=accounting, tasks=[task, task])
        validate_execution(m, [], 'cpu', 2)
        with self.assertRaises(ValueError):
            validate_execution(m, [], 'cuda', 2)
        accounting['credits_released'] = False
        with self.assertRaises(ValueError):
            validate_execution(m, [], 'cpu', 2)

    def test_source_prefix_binds_every_receptor_box_and_seed(self):
        fixtures = Path(__file__).resolve().parents[2]/'fixtures/pdb_complexes'
        source = [dict(task_id=str(i), seed=42, ligand_row=i) for i in range(8)]
        tasks = [r.copy() for r in source]
        assign_receptors(tasks)
        inputs = {r[k]: digest(Path(r[k])) for r in tasks for k in ('receptor', 'box_json')}
        plan = dict(multi=True, receptor_stride=1, inputs=inputs)
        verify_roster(source, tasks, plan, fixtures)
        for field in ('receptor', 'box_json', 'seed', 'ligand_row', 'task_id'):
            changed = [t.copy() for t in tasks]
            changed[5][field] = 43 if field == 'seed' else tasks[6][field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_roster(source, changed, plan, fixtures)
        with self.assertRaises(ValueError):
            verify_roster(source, tasks, dict(plan, receptor_stride=32), fixtures)
        inputs[tasks[3]['box_json']] = 'stale'
        with self.assertRaises(ValueError):
            verify_roster(source, tasks, plan, fixtures)

    def test_embedded_identity_is_not_just_task_id(self):
        task = dict(task_id='a', ligand_row=7, receptor='r', box_json='b')
        summary = dict(ligand='pack#row=7', receptor='r')
        library = {7: ('mol', 'qt')}
        refs = {('r', 'b'): ('rec', dict(center=[1, 0, 2], size=[20]*3))}
        lig = dict(molecule_id='a', fdmol_path='pack#row=7', fdmol_sha256='mol', pdbqt_sha256='qt')
        rec = dict(fdmol_path='r', fdmol_sha256='rec')
        box = dict(center_angstrom=[1, 0, 2], size_angstrom=[20]*3)
        manifest = dict(inputs=dict(ligand=lig, receptor=rec), box=box)
        check_inputs(manifest, task, summary, library, refs)
        for item in (lig, rec, box):
            for field, original in item.items():
                with self.subTest(field=field), self.assertRaises(ValueError):
                    item[field] = 'different'
                    check_inputs(manifest, task, summary, library, refs)
                item[field] = original

    def test_inline_verification_changes_only_overlap(self):
        default = execution_flags(False, False)
        index = default.index('--verify-overlap')
        self.assertEqual(default[index + 1], '16')
        expected = default[:index] + default[index + 2:]
        self.assertIn('--resume', expected)
        for multi, inline in ((False, True), (True, False), (True, True)):
            self.assertEqual(execution_flags(multi, inline), expected)
        self.assertEqual(execution_flags(False, False), default)
        self.assertEqual(execution_flags(True, False, True), default + ['--verify-overlap-receptors', '4'])
        for multi, inline in [(False, False), (True, True)]:
            with self.assertRaises(ValueError):
                execution_flags(multi, inline, True)

    def test_speed55_rejects_missing_or_unclean_oom_counters(self):
        clean = {'batches': {'workspace_oom_splits': 0}}
        check_clean_batches(clean)
        check_clean_batches({'batches': {'workspace_oom_splits': 0,
                                         'workspace_oom_exact_retries': 0,
                                         'grid_oom_exact_retries': 0}})
        for invalid in (None, {}, {'batches': None}, {'batches': {}}):
            with self.assertRaises(ValueError):
                check_clean_batches(invalid)
        for key in ('workspace_oom_splits', 'workspace_oom_exact_retries', 'grid_oom_exact_retries'):
            for value in (1, None, False, True, -1, 0.0, '0'):
                with self.assertRaisesRegex(ValueError, key):
                    check_clean_batches({'batches': dict(clean['batches'], **{key: value})})

    def test_scale_separates_no_oom_qualification_from_recovery(self):
        clean = {'batches': {'workspace_oom_splits': 0}}
        explicit = {'batches': dict(clean['batches'], workspace_oom_exact_retries=0)}
        self.assertEqual(check_oom_counters(clean, record=explicit), (0, 0))
        for index, key in enumerate(explicit['batches']):
            recovered = {'batches': dict(clean['batches'], **{key: 2})}
            with self.assertRaisesRegex(ValueError, 'forbids OOM'):
                check_oom_counters(recovered)
            self.assertEqual(check_oom_counters(recovered, allow_oom_recovery=True)[index], 2)
            with self.assertRaisesRegex(ValueError, 'counters differ'):
                check_oom_counters(recovered, allow_oom_recovery=True, record=clean)
            for value in (None, False, -1, 0.0, '0'):
                invalid = {'batches': dict(clean['batches'], **{key: value})}
                with self.assertRaisesRegex(ValueError, key):
                    check_oom_counters(invalid, allow_oom_recovery=True)
        for invalid in ({}, {'batches': None}, {'batches': {}}):
            with self.assertRaises(ValueError):
                check_oom_counters(invalid)
        for revision in ('bad', True, 'F' * 40):
            with self.assertRaisesRegex(ValueError, 'invalid expected revision'):
                check_build(None, None, revision)

    def test_scale_build_gate_rejects_unknown_dirty_or_mismatched_provenance(self):
        sha = 'ab' * 20
        self.assertFalse(check_build(None, None))  # archive replay, not qualified
        self.assertFalse(check_build(sha, None))
        for clean in (sha, 'f'*64):
            self.assertTrue(check_build(clean, False, clean))
        for revision, dirty in [(None, None), (sha, None), (sha, True), ('a'*40, False)]:
            with self.assertRaisesRegex(ValueError, 'dirty build|expected clean revision'):
                check_build(revision, dirty, sha)
        for revision, dirty in [(sha[:8], False), (sha.upper(), False), (sha, 0), (sha, 'false')]:
            with self.assertRaises(ValueError):
                check_build(revision, dirty)

    def test_receptor_assignment_and_budget(self):
        tasks = [dict(task_id=str(i), seed=42, ligand_row=i) for i in range(128)]
        assign_receptors(tasks)
        for start in range(0, len(tasks), 4):
            self.assertEqual(len({t['receptor'] for t in tasks[start:start+4]}), 4)
        for i, task in enumerate(tasks):
            self.assertEqual(Path(task['box_json']).parent, Path(task['receptor']).parent)
            self.assertEqual((task['task_id'], task['ligand_row'], task['seed']), (str(i), i, 42))
        manifest = dict(tasks=[dict(task_id='a', total_evaluations=10, modes_written=3, best_reported_score=0.0)])
        effort = dict(num_modes_requested=9, num_modes_written=3, total_evaluations=10, chains_requested=1024)
        prefix = '\t'.join(['a', '0'*16, '3', '10', *(['a'*64]*3), ''])
        verify_readback([prefix + json.dumps(effort)], manifest)
        for corrupt in [prefix.replace('0'*16, bits) for bits in ('g'*16, '7ff8000000000000',
                                                                   '7ff0000000000000', '3ff0000000000000')] + [
                prefix.replace('a'*64, 'z'*64, 1)]:
            with self.assertRaises(ValueError):
                verify_readback([corrupt + json.dumps(effort)], manifest)
        for k in effort:
            with self.assertRaises(ValueError):
                verify_readback([prefix + json.dumps({**effort, k: 0})], manifest)

    def test_journal_completion_is_required_and_terminal(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'journal.jsonl'
            outputs = ['results.parquet', 'batch_manifest.json', 'batch_summary.tsv']
            for name in outputs:
                (path.parent/name).write_bytes(name.encode())
            def write(kinds):
                previous = '0'*64
                with path.open('wb') as stream:
                    for i,k in enumerate(kinds):
                        event = dict(kind=k, task_id='x', attempt=1, failed=0)
                        if k == 'finalized':
                            event.update(dataset_sha256=digest(path.parent/outputs[0]),
                                         artifacts=[dict(name=n, sha256=digest(path.parent/n)) for n in outputs[1:]])
                        raw = json.dumps(event, separators=(',', ':'))
                        value = hashlib.sha256(f'{previous}:{i}:{raw}'.encode()).hexdigest()
                        record = dict(previous_sha256=previous, sequence=i, sha256=value, event=event)
                        stream.write((json.dumps(record, separators=(',', ':'))+'\n').encode())
                        previous = value
            good = ['header', 'intent', 'observed', 'db_commit', 'finalized']
            write(good)
            self.assertEqual(journal_check(path, {'x'}), 1)
            original = path.read_bytes()
            for damaged in (original[:-1], original.replace(b'\n', b'\r\n'),
                            original.replace(b'"failed":0', b'"failed":1', 1),
                            original.replace(b'"sha256":"', b'"sha256":"0', 1),
                            original.replace(b'"previous_sha256":"0', b'"previous_sha256":"1', 1)):
                path.write_bytes(damaged)
                with self.assertRaises(ValueError):
                    journal_check(path, {'x'})
            path.write_bytes(original)
            for name in outputs:
                output = path.parent/name
                output.write_bytes(b'corrupt')
                with self.assertRaises(ValueError):
                    journal_check(path, {'x'})
                output.write_bytes(name.encode())
            for bad in [good[:-1], good + ['finalized'], good[:2] + good[3:], good[:4]+good[3:]]:
                write(bad)
                with self.assertRaises(ValueError):
                    journal_check(path, {'x'})

    def test_overlapping_activity_is_not_additive(self):
        def row(start, end, stream, kind='kernel'):
            return dict(start=start, end=end, stream=stream, kind=kind, device=0, context=1,
                        name='example', bytes=0, grid_x=4, block_x=128, registers=96, local_bytes=8)
        activity = [row(4, 12, 2), row(1, 6, 1), row(5, 15, 3, 'copy'), row(15, 16, 2)]
        r = reduce_activity(activity)
        self.assertEqual(r['kernel_union_ns'], 12)
        self.assertEqual(r['by_name']['kernel:example']['sum_ns'], 14)
        self.assertEqual(r['simultaneous_copy_kernel_ns'], 7)
        self.assertEqual(r['activity_union_ns'], 15)
        self.assertEqual(r['concurrent_kernels_ns'], 2)
        for wrong in [[], [row(0, 1, 1)], [row(3, 2, 1)], [row(1, 2, 1, 'copy')],
                      [row(1, 6, 1), row(5, 7, 1)], activity + activity]:
            with self.assertRaises(ValueError):
                reduce_activity(wrong)

    def test_ordered_mc_cta_envelope_is_not_achieved_occupancy(self):
        def row(start, end, stream, **kwargs):
            return dict(dict(start=start, end=end, stream=stream, kind='kernel', device=0, context=1,
                             name=ORDERED_MC_KERNEL, grid_x=256, block_x=128, registers=128), **kwargs)
        activity = [row(10, 30, 1), row(15, 25, 2), row(18, 22, 3), row(35, 40, 2),
                    row(1, 100, 1, name='grid_build'), row(1, 100, 1, kind='copy')]
        report = mc_launch_envelope(reversed(activity), 752)
        self.assertEqual(report['launches'], 4)
        self.assertEqual(report['mc_span_ns'], 30)
        self.assertEqual(report['below_capacity_envelope_ns'], 26)
        self.assertEqual(report['time_by_overlapping_launches_ns'], {0: 5, 1: 15, 2: 6, 3: 4})
        self.assertEqual(report['cta_upper_bound_ns'], 9920)
        self.assertAlmostEqual(report['mean_cta_upper_bound_pct_of_capacity'], 100*9920/(30*752))
        for bad in (row(32, 32, 2), row(32, 34, 2, context=2), row(32, 34, 2, block_x=64),
                    row(32, 34, 2, grid_z=2), row(32, 34, 2, grid_x=0), row(21, 25, 1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mc_launch_envelope([*activity, bad], 752)
        with self.assertRaises(ValueError):
            mc_launch_envelope(activity, True)
        with self.assertRaises(ValueError):
            mc_launch_envelope(activity[-2:], 752)

    def test_two_sided_bootstrap(self):
        trials = [{'A': {'wall': 100}, 'B': {'wall': value}} for value in (90, 110)]
        lo, hi = paired(trials, 'wall')['ci95']
        self.assertAlmostEqual(lo, -10)
        self.assertAlmostEqual(hi, 10)

    def test_readback_matches_ids_not_completion_order(self):
        ids = ['a', 'b']
        a = b'a\t1\t3\t10\tx\ty\tz\t{}\n'
        b = b'b\t2\t3\t11\tx\ty\tz\t{}\n'
        self.assertEqual(by_task(a+b, ids), by_task(b+a, ids))
        self.assertNotEqual(by_task(a+b, ids), by_task(a+b.replace(b'11', b'12'), ids))
        for invalid in [a+a, a, a+b.replace(b'b', b'c'), a+b.replace(b'\tx', b'')]:
            with self.assertRaises(ValueError):
                by_task(invalid, ids)
