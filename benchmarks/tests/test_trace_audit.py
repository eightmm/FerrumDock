import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
import strict_panel
from trace_audit import analyze, first_difference, read


def _ligand_text():
    def atom(i):
        return f'ATOM  {i:5d} C{"":17s}{4:8.3f}{1:8.3f}{3:8.3f}{"":23s}C\n'
    return atom(1) + 'BRANCH 1 2\n' + atom(2) + 'ENDBRANCH 1 2\nTORSDOF 0\n'


def _wheel_text(score=-7.5):
    return (f'MODEL 1\nREMARK VINA RESULT: {score:8.3f}      0.000      0.000\n'
            + _ligand_text() + 'ENDMDL\n')


def _cpp_chain(calls, steps, *, diverge_step2=False):
    pose = ' 0 0 0 0 1 0 0 0 0\n'
    lines = ['init 0' + pose]
    count = 0
    for i in range(16):
        lines.append(f'trial {count}' + pose)
        count += 3 if (diverge_step2 and i == 1) else 2
        energy = -1.0 if (diverge_step2 and i == 1) else 0.0
        lines.append(f'hunt {count} {energy} 0 0 0 1 0 0 0 0\n')
        if i == 0:
            count += 2
            lines.append(f'save {count}' + pose)
    lines.append(f'calls {calls} {steps}\n')
    return ''.join(lines)


def _rust_chain(chain_index):
    pose = f' 0 0 0 0 1 0 0 0 0 # chain={chain_index}\n'
    lines = ['init 0' + pose]
    count = 0
    for i in range(16):
        lines.append(f'trial {count}' + pose)
        count += 2
        lines.append(f'hunt {count}' + pose)
        if i == 0:
            count += 2
            lines.append(f'save {count}' + pose)
    return ''.join(lines)


def _build_fixture(root, *, mismatch_diverges=True, cpp_steps_override=None,
                   legacy_cpp_row=False, mutate_attempt=None, mutate_full=None,
                   extra_controls=0, mutate_files=None):
    steps = 105 * 122  # 2 atoms, 1 active branch
    calls = 2 * steps + 2
    base_flags = strict_panel.FLAGS.copy()
    idx = base_flags.index('--cpu-workers')
    del base_flags[idx:idx + 2]

    full = root / 'full'
    traces = root / 'traces'
    full.mkdir()
    traces.mkdir()

    ref_bin = root / 'ref_bin'
    cpp_bin = root / 'cpp_bin'
    ref_bin.write_text('ref-binary')
    cpp_bin.write_text('cpp-binary')

    specs = [('mismatch_t', 0), ('control_t', 1)] + [(f'control_{i}', 1) for i in range(extra_controls)]
    mismatches = sorted(name for name, ok in specs if not ok)
    controls = sorted(name for name, ok in specs if ok)[:4]
    selected = set(mismatches + controls)
    plan_targets = {}
    full_rows = []
    trace_rows = []

    for name, all_match in specs:
        tdir = root / name
        tdir.mkdir()
        (tdir / 'ligand.pdbqt').write_text(_ligand_text())
        (tdir / 'box.json').write_text('{"center":[1,2,3],"size":[10,10,10]}')
        for fname in strict_panel.INPUTS - {'ligand.pdbqt', 'box.json'}:
            (tdir / fname).write_text(f'{name}:{fname}\n')
        wheel = root / f'{name}.wheel.pdbqt'
        wheel.write_text(_wheel_text(-7.5))
        inputs = {fname: strict_panel.digest(tdir / fname) for fname in strict_panel.INPUTS}
        plan_targets[name] = dict(
            directory=str(tdir),
            inputs=inputs,
            reference=str(wheel),
            wheel_sha=strict_panel.digest(wheel),
        )

        work = dict(proposals=8 * steps, accepted=8, extra_solves=8, search_calls=8 * calls,
                    refinement_calls=2, score_calls=1)
        counters = ', '.join(f'{key}: {value}' for key, value in work.items())
        score = -7.5 if all_match else -6.0
        parallel_out = (
            'numerics=cpp-search-audit\ncpu_workers=8\n'
            f'cpu_mc rng=mt19937-boost182-gcc-v1 seed=42 chains=8 probe_steps=None Work {{ {counters} }}\n'
            'finalization=vina127 margin=0.0001 slope=1000000 energy_range=100 outside=0 total=1 best_penalty=0\n'
            f'rank=1 affinity={score} penalty=0 coords=[[4,1,3],[4,1,3]]\n'
        ).encode()
        serial_out = parallel_out.replace(b'cpu_workers=8\n', b'')
        (full / f'{name}.stdout').write_bytes(parallel_out)
        full_row = dict(
            target=name,
            status='completed', returncode=0,
            all_match=all_match,
            sha=strict_panel.digest(full / f'{name}.stdout'),
            work=work,
        )
        if mutate_files:
            mutate_files(name, full, traces, tdir)
            full_row['sha'] = strict_panel.digest(full / f'{name}.stdout')
        if mutate_full:
            mutate_full(name, full_row)
        full_rows.append(full_row)

        if name not in selected:
            continue

        # Write trace outputs
        diverge = (all_match == 0 and mismatch_diverges)
        eff_steps = steps if cpp_steps_override is None else cpp_steps_override
        chain_call_list = [calls + (1 if (diverge and i == 0) else 0) for i in range(8)]
        cpp_stderr = ''.join(
            _cpp_chain(chain_call_list[i], eff_steps, diverge_step2=(diverge and i == 0))
            for i in range(8)
        )
        rust_stderr = ''.join(_rust_chain(i) for i in range(8)) + 'timing setup_s=0.1 dock_and_output_s=1.0\n'

        arm_files = {
            'cpp': ('-7.5\n', cpp_stderr),
            'serial': (serial_out.decode(), 'timing setup_s=0.1 dock_and_output_s=1.0\n'),
            'observed': (serial_out.decode(), rust_stderr),
        }
        arm_cmds = {
            'cpp': [str(cpp_bin), str(tdir), '42', '1', '2', '3', '10', '10', '10', '8', '0'],
            'serial': [str(ref_bin), str(tdir), *base_flags],
            'observed': [str(ref_bin), str(tdir), *base_flags, '--trace-prefix'],
        }
        for arm in ('cpp', 'serial', 'observed'):
            out_path = traces / f'{name}.{arm}'
            err_path = traces / f'{name}.{arm}.stderr'
            out_path.write_text(arm_files[arm][0])
            err_path.write_text(arm_files[arm][1])
            if mutate_files:
                mutate_files(f'{name}.{arm}', full, traces, tdir)
            row = dict(
                target=name,
                arm=arm,
                cmd=arm_cmds[arm],
                returncode=0,
                stdout_sha=strict_panel.digest(out_path),
                stderr_sha=strict_panel.digest(err_path),
            )
            if arm == 'cpp' and not legacy_cpp_row:
                row.update(steps_per_chain=eff_steps, chain_calls=chain_call_list)
            if mutate_attempt:
                mutate_attempt(name, arm, row, tdir)
            trace_rows.append(row)

    strict_panel.atomic_json(full / 'plan.json', dict(
        binary=strict_panel.digest(ref_bin),
        flags=strict_panel.FLAGS,
        targets=plan_targets,
    ))
    (full / 'attempts.jsonl').write_text('\n'.join(json.dumps(r) for r in full_rows) + '\n')
    strict_panel.atomic_json(traces / 'plan.json', dict(
        full=strict_panel.digest(full / 'plan.json'),
        attempts=strict_panel.digest(full / 'attempts.jsonl'),
        binary=strict_panel.digest(ref_bin),
        driver=strict_panel.digest(cpp_bin),
        mismatches=mismatches,
        controls=controls,
    ))
    (traces / 'attempts.jsonl').write_text('\n'.join(json.dumps(r) for r in trace_rows) + '\n')
    return full, traces, steps, calls


class TraceAuditTest(unittest.TestCase):
    def test_prefix_compares_calls_and_save_after_equal_hunt(self):
        state = [0.,0.,0.,0.,0.,1.,0.,0.,0.]
        events = [('init',state)]+[('trial',state),('hunt',state)]*16
        self.assertNotIn('event',first_difference(events, events))
        changed = events.copy()
        changed[4] = ('hunt',[1.,*state[1:]])
        diff = first_difference(events, changed)
        self.assertEqual((diff['stage'],diff['proposal'],diff['rust_calls']),('hunt',2,1))
        self.assertEqual(first_difference(events,events+[('save',state)])['stage'],'terminal-save-count')
        with self.assertRaises(ValueError):
            first_difference(events[:-2],events)

    def test_serialized_origin_difference_below_pose_threshold(self):
        state = [0.,0.,0.,0.,1.,1.,0.,0.,0.]
        events = [('init',state)]+[('trial',state),('hunt',state)]*16
        changed = events.copy()
        changed[0] = ('init',[*state[:4],1.0000000000000002,*state[5:]])
        self.assertNotIn('event',first_difference(events,changed))
        self.assertEqual(first_difference(events,changed,exact=True)['stage'],'init')

    def test_allow_only_explicit_dock_timing_footer(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'trace'
            trace=''.join(f'{k} 0 0 0 0 0 1 0 0 0 # chain=0\n' for k in ('init','trial','hunt'))
            path.write_text(trace+'timing setup_s=0.1 dock_and_output_s=3.0\n')
            self.assertEqual(len(read(path,False,dock_only=True)[0]),1)
            with self.assertRaises(ValueError):
                read(path,False)
            path.write_text(trace+'unrelated failure\n')
            with self.assertRaises(ValueError):
                read(path,False,dock_only=True)

    def test_analyze_accepts_valid_run_and_preserves_mismatch_reporting(self):
        with tempfile.TemporaryDirectory() as d:
            full, traces, _, calls = _build_fixture(Path(d))
            targets, chains = analyze(full, traces)
            by_target = {row['target']: row for row in targets}
            self.assertEqual(by_target['mismatch_t']['all_ranks_match'], 0)
            self.assertEqual(by_target['mismatch_t']['divergent_chains'], 1)
            self.assertEqual(by_target['mismatch_t']['cpp_calls'], 8 * calls + 1)
            self.assertEqual(by_target['mismatch_t']['rust_calls'], 8 * calls)
            self.assertTrue(by_target['mismatch_t']['cpp_scores_match_wheel'])
            self.assertEqual(by_target['control_t']['all_ranks_match'], 1)
            self.assertEqual(by_target['control_t']['divergent_chains'], 0)
            self.assertEqual(by_target['control_t']['cpp_calls'], 8 * calls)
            mismatch_c0 = next(c for c in chains if c['target'] == 'mismatch_t' and c['chain'] == 0)
            self.assertEqual((mismatch_c0['stage'], mismatch_c0['proposal']), ('hunt', 2))
            self.assertEqual(mismatch_c0['cpp_calls'], 7)
            self.assertEqual(mismatch_c0['rust_calls'], 6)
            control_stages = {c['stage'] for c in chains if c['target'] == 'control_t'}
            self.assertEqual(control_stages, {'no-observed-prefix-difference'})

    def test_analyze_rejects_failed_receipt_including_error_with_zero_returncode(self):
        for arm in ('cpp', 'serial', 'observed'):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as d:
                def add_error(name, a, row, _tdir):
                    if name == 'control_t' and a == arm:
                        row['error'] = 'post-run validation failed'
                full, traces, _, _ = _build_fixture(Path(d), mutate_attempt=add_error)
                with self.assertRaises(ValueError):
                    analyze(full, traces)

        for code in (False, 3):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as d:
                full, traces, _, _ = _build_fixture(
                    Path(d), mutate_full=lambda name, row: row.update(returncode=code))
                with self.assertRaises(ValueError):
                    analyze(full, traces)

        with self.subTest(case='failed_full_receipt'), tempfile.TemporaryDirectory() as d:
            def fail_full(name, row):
                if name == 'control_t':
                    row['error'] = 'full failure'
            full, traces, _, _ = _build_fixture(Path(d), mutate_full=fail_full)
            with self.assertRaises(ValueError):
                analyze(full, traces)

    def test_recompute_full_receipt_instead_of_trusting_summary(self):
        for field in ('search_calls', 'accepted', 'all_match'):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as d:
                def change(name, row):
                    if name == 'control_t':
                        if field == 'all_match':
                            row[field] = 2  # truthy, so the control roster still matches
                        else:
                            row['work'][field] += 1
                full, traces, _, _ = _build_fixture(Path(d), mutate_full=change)
                with self.assertRaisesRegex(ValueError, 'full output drift'):
                    analyze(full, traces)

    def test_analyze_revalidates_cpp_log_and_compares_reported_counters(self):
        with self.subTest(case='legacy_missing_both_valid_log'), tempfile.TemporaryDirectory() as d:
            full, traces, _, _ = _build_fixture(Path(d), legacy_cpp_row=True)
            targets, _ = analyze(full, traces)
            self.assertEqual(len(targets), 2)

        with self.subTest(case='legacy_missing_both_short_schedule'), tempfile.TemporaryDirectory() as d:
            full, traces, _, _ = _build_fixture(Path(d), legacy_cpp_row=True, cpp_steps_override=16)
            with self.assertRaises(ValueError):
                analyze(full, traces)

        with self.subTest(case='modern_row_with_short_schedule_log'), tempfile.TemporaryDirectory() as d:
            full, traces, _, _ = _build_fixture(Path(d), cpp_steps_override=16)
            with self.assertRaises(ValueError):
                analyze(full, traces)

        for drop_key in ('steps_per_chain', 'chain_calls'):
            with self.subTest(case=f'partial_missing_{drop_key}'), tempfile.TemporaryDirectory() as d:
                def drop(name, arm, row, _tdir):
                    if name == 'control_t' and arm == 'cpp':
                        del row[drop_key]
                full, traces, _, _ = _build_fixture(Path(d), mutate_attempt=drop)
                with self.assertRaises(ValueError):
                    analyze(full, traces)

        with self.subTest(case='mismatched_steps_per_chain'), tempfile.TemporaryDirectory() as d:
            def bad_steps(name, arm, row, _tdir):
                if name == 'control_t' and arm == 'cpp':
                    row['steps_per_chain'] += 1
            full, traces, _, _ = _build_fixture(Path(d), mutate_attempt=bad_steps)
            with self.assertRaises(ValueError):
                analyze(full, traces)

        with self.subTest(case='mismatched_chain_calls'), tempfile.TemporaryDirectory() as d:
            def bad_calls(name, arm, row, _tdir):
                if name == 'control_t' and arm == 'cpp':
                    row['chain_calls'][0] += 1
                    row['chain_calls'][1] -= 1
            full, traces, _, _ = _build_fixture(Path(d), mutate_attempt=bad_calls)
            with self.assertRaises(ValueError):
                analyze(full, traces)

    def test_analyze_binds_ligand_inputs_and_commands_to_planned_source(self):
        with self.subTest(case='drifted_ligand_input'), tempfile.TemporaryDirectory() as d:
            full, traces, _, _ = _build_fixture(Path(d))
            (Path(d) / 'control_t' / 'ligand.pdbqt').write_text(_ligand_text() + 'REMARK drift\n')
            with self.assertRaises(ValueError):
                analyze(full, traces)

        with self.subTest(case='drifted_serial_cmd_dir'), tempfile.TemporaryDirectory() as d:
            def bad_serial_dir(name, arm, row, _tdir):
                if name == 'control_t' and arm == 'serial':
                    row['cmd'][1] = str(Path(d) / 'mismatch_t')
            full, traces, _, _ = _build_fixture(Path(d), mutate_attempt=bad_serial_dir)
            with self.assertRaises(ValueError):
                analyze(full, traces)

        with self.subTest(case='drifted_serial_cmd_flags'), tempfile.TemporaryDirectory() as d:
            def bad_serial_flags(name, arm, row, _tdir):
                if name == 'control_t' and arm == 'serial':
                    row['cmd'].extend(['--cpu-workers', '8'])
            full, traces, _, _ = _build_fixture(Path(d), mutate_attempt=bad_serial_flags)
            with self.assertRaises(ValueError):
                analyze(full, traces)

        with self.subTest(case='drifted_observed_cmd'), tempfile.TemporaryDirectory() as d:
            def bad_observed(name, arm, row, _tdir):
                if name == 'control_t' and arm == 'observed':
                    row['cmd'].pop()
            full, traces, _, _ = _build_fixture(Path(d), mutate_attempt=bad_observed)
            with self.assertRaises(ValueError):
                analyze(full, traces)

        with self.subTest(case='drifted_observed_binary'), tempfile.TemporaryDirectory() as d:
            def bad_observed_bin(name, arm, row, _tdir):
                if name == 'control_t' and arm == 'observed':
                    row['cmd'][0] = str(Path(d) / 'other_ref_bin')
            full, traces, _, _ = _build_fixture(Path(d), mutate_attempt=bad_observed_bin)
            with self.assertRaises(ValueError):
                analyze(full, traces)

        with self.subTest(case='drifted_cpp_cmd'), tempfile.TemporaryDirectory() as d:
            def bad_cpp(name, arm, row, _tdir):
                if name == 'control_t' and arm == 'cpp':
                    row['cmd'][-1] = '16'
            full, traces, _, _ = _build_fixture(Path(d), mutate_attempt=bad_cpp)
            with self.assertRaises(ValueError):
                analyze(full, traces)

    def test_plan_requires_build_digests_even_when_receipts_agree(self):
        for key, value in (('binary', 'not-a-hash'), ('driver', None), ('driver', '0' * 63)):
            with self.subTest(key=key, value=value), tempfile.TemporaryDirectory() as d:
                full, traces, _, _ = _build_fixture(Path(d))
                plan = json.loads((traces / 'plan.json').read_text())
                if key == 'binary':
                    original = json.loads((full / 'plan.json').read_text())
                    original[key] = value
                    (full / 'plan.json').write_text(json.dumps(original))
                    plan['full'] = strict_panel.digest(full / 'plan.json')
                plan[key] = value
                (traces / 'plan.json').write_text(json.dumps(plan))
                with self.assertRaisesRegex(ValueError, 'build digest'):
                    analyze(full, traces)

    def test_prefix_rejects_nonfinite_values(self):
        state = [0., 0., 0., 0., 0., 1., 0., 0., 0.]
        events = [('init', state)] + [('trial', state), ('hunt', state)] * 16
        for idx, value in ((2, float('nan')), (5, float('nan')), (1, float('inf')), (2, float('inf'))):
            bad = events.copy()
            bad[0] = ('init', [*state[:idx], value, *state[idx + 1:]])
            for exact in (False, True):
                with self.subTest(idx=idx, value=value, exact=exact), self.assertRaises(ValueError):
                    first_difference(bad, bad if value == float('inf') else events, exact=exact)
        # Nonfinite value after an earlier divergence must still fail closed.
        diverged = events.copy()
        diverged[2] = ('hunt', [2., *state[1:]])
        diverged[-1] = ('hunt', [0., 0., float('nan'), *state[3:]])
        with self.assertRaises(ValueError):
            first_difference(events, diverged)

    def test_analyze_rejects_unselected_full_target_roster_drift(self):
        with self.subTest(case='valid_extra_controls'), tempfile.TemporaryDirectory() as d:
            full, traces, _, _ = _build_fixture(Path(d), extra_controls=4)
            targets, _ = analyze(full, traces)
            self.assertEqual(len(targets), 5)

        with self.subTest(case='hidden_mismatch_in_unselected_control'), tempfile.TemporaryDirectory() as d:
            def hide_mismatch(name, full_dir, _traces_dir, _tdir):
                if name == 'control_t':
                    path = full_dir / f'{name}.stdout'
                    path.write_bytes(path.read_bytes().replace(b'affinity=-7.5', b'affinity=-6.0'))
            full, traces, _, _ = _build_fixture(Path(d), extra_controls=4, mutate_files=hide_mismatch)
            with self.assertRaisesRegex(ValueError, 'full output drift'):
                analyze(full, traces)

        with self.subTest(case='non_int_all_match_in_unselected_control'), tempfile.TemporaryDirectory() as d:
            def bool_match(name, row):
                if name == 'control_t':
                    row['all_match'] = True
            full, traces, _, _ = _build_fixture(Path(d), extra_controls=4, mutate_full=bool_match)
            with self.assertRaisesRegex(ValueError, 'full output drift'):
                analyze(full, traces)

        with self.subTest(case='drifted_input_in_unselected_control'), tempfile.TemporaryDirectory() as d:
            full, traces, _, _ = _build_fixture(Path(d), extra_controls=4)
            (Path(d) / 'control_t' / 'ligand.pdbqt').write_text(_ligand_text() + 'REMARK drift\n')
            with self.assertRaises(ValueError):
                analyze(full, traces)

    def test_analyze_validates_stderr_footers_and_rust_prefix_effort(self):
        bad_serial_stderrs = (
            '',
            'timing setup_s=0.1 dock_and_output_s=1.0',
            'timing setup_s=nan dock_and_output_s=1.0\n',
            'timing setup_s=-0.1 dock_and_output_s=1.0\n',
            'warning: fallback\ntiming setup_s=0.1 dock_and_output_s=1.0\n',
        )
        for text in bad_serial_stderrs:
            with self.subTest(serial_stderr=text), tempfile.TemporaryDirectory() as d:
                def bad_serial(tag, _full_dir, traces_dir, _tdir):
                    if tag == 'control_t.serial':
                        (traces_dir / 'control_t.serial.stderr').write_text(text)
                full, traces, _, _ = _build_fixture(Path(d), mutate_files=bad_serial)
                with self.assertRaises(ValueError):
                    analyze(full, traces)

        with self.subTest(case='truncated_observed_stderr_newline'), tempfile.TemporaryDirectory() as d:
            def drop_nl(tag, _full_dir, traces_dir, _tdir):
                if tag == 'control_t.observed':
                    p = traces_dir / 'control_t.observed.stderr'
                    p.write_text(p.read_text().rstrip('\n'))
            full, traces, _, _ = _build_fixture(Path(d), mutate_files=drop_nl)
            with self.assertRaises(ValueError):
                analyze(full, traces)

        with self.subTest(case='rust_missing_step1_save_on_divergent_chain'), tempfile.TemporaryDirectory() as d:
            def drop_save(tag, _full_dir, traces_dir, _tdir):
                if tag == 'mismatch_t.observed':
                    p = traces_dir / 'mismatch_t.observed.stderr'
                    p.write_text(p.read_text().replace('save 4 0 0 0 0 1 0 0 0 0 # chain=0\n', '', 1))
            full, traces, _, _ = _build_fixture(Path(d), mutate_files=drop_save)
            with self.assertRaises(ValueError):
                analyze(full, traces)

        with self.subTest(case='rust_impossible_effort_after_divergence'), tempfile.TemporaryDirectory() as d:
            def bad_rust_calls(tag, _full_dir, traces_dir, _tdir):
                if tag == 'mismatch_t.observed':
                    p = traces_dir / 'mismatch_t.observed.stderr'
                    p.write_text(p.read_text().replace('hunt 8 0 0 0 0 1 0 0 0 0 # chain=0\n',
                                                       'hunt 7 0 0 0 0 1 0 0 0 0 # chain=0\n', 1))
            full, traces, _, _ = _build_fixture(Path(d), mutate_files=bad_rust_calls)
            with self.assertRaises(ValueError):
                analyze(full, traces)

        with self.subTest(case='rust_wrong_torsion_count_after_divergence'), tempfile.TemporaryDirectory() as d:
            def bad_rust_torsion(tag, _full_dir, traces_dir, _tdir):
                if tag == 'mismatch_t.observed':
                    p = traces_dir / 'mismatch_t.observed.stderr'
                    p.write_text(p.read_text().replace('hunt 8 0 0 0 0 1 0 0 0 0 # chain=0\n',
                                                       'hunt 8 0 0 0 0 1 0 0 0 # chain=0\n', 1))
            full, traces, _, _ = _build_fixture(Path(d), mutate_files=bad_rust_torsion)
            with self.assertRaises(ValueError):
                analyze(full, traces)

        with self.subTest(case='nonfinite_cpp_score'), tempfile.TemporaryDirectory() as d:
            def nan_score(tag, _full_dir, traces_dir, _tdir):
                if tag == 'control_t.cpp':
                    (traces_dir / 'control_t.cpp').write_text('nan\n')
            full, traces, _, _ = _build_fixture(Path(d), mutate_files=nan_score)
            with self.assertRaises(ValueError):
                analyze(full, traces)
