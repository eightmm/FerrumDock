"""Independently stream-check every embedded result and build receipt using PyArrow."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_engines import digest, atomic_json
from run_throughput_bench import require
from scale_effort import decompose_effort


def verify_roster(source, tasks, plan, fixtures):
    """Check the original ligand prefix and expected physical assignment independently."""
    require(0 < len(tasks) <= len(source), 'invalid source prefix length')
    stride = plan.get('receptor_stride')
    if plan.get('multi'):
        require(type(stride) is int and stride in (1, 32), 'unknown multi-receptor assignment')
    else:
        require(stride is None, 'unexpected single-receptor stride')
    pairs = set()
    for i, task in enumerate(tasks):
        expected = source[i].copy()
        if stride:
            folder = fixtures / ('3ptb', '10gs', '1stp', '1hsg')[(i // stride) % 4]
            expected.update(receptor=str(folder/'receptor.fdmol'), box_json=str(folder/'box.json'))
        require(task == expected, f'task {i} differs from source or expected receptor assignment')
        pairs.add((task['receptor'], task['box_json']))
    for pair in pairs:
        for name in pair:
            require(plan['inputs'].get(name) == digest(Path(name)), 'changed receptor or box')


def check_inputs(m, task, summary, library, receptors):
    key = task['task_id']
    ligand, receptor = (m['inputs'][k] for k in ('ligand', 'receptor'))
    receptor_sha, box = receptors[task['receptor'], task['box_json']]
    require(ligand['molecule_id'] == key and ligand['fdmol_path'] == summary['ligand'] and
            ligand['fdmol_path'].endswith(f"#row={task['ligand_row']}") and
            (ligand['fdmol_sha256'], ligand['pdbqt_sha256']) == library[task['ligand_row']],
            f'{key}: ligand identity')
    require(receptor['fdmol_path'] == task['receptor'] == summary['receptor'] and
            receptor['fdmol_sha256'] == receptor_sha and m['box']['center_angstrom'] == box['center']
            and m['box']['size_angstrom'] == box['size'], f'{key}: receptor or physical box')


STAGED_FLAG = '--staged-opt00-workspace'
STAGED_OVERRIDE = 'staged_opt00_workspace'
GRID_OOM_RETRIES = 'grid_oom_exact_retries'


def _reject_misplaced_grid_oom_retries(container, label):
    require(GRID_OOM_RETRIES not in container, f'misplaced {GRID_OOM_RETRIES} in {label}')
    for key, value in container.items():
        if key != 'batches' and isinstance(value, dict):
            require(GRID_OOM_RETRIES not in value,
                    f'misplaced {GRID_OOM_RETRIES} in {label} ({key})')


def _is_staged_flag(flag):
    return flag == STAGED_FLAG or flag.startswith(f'{STAGED_FLAG}=')


def ordered_mapping(expect_staged_opt00_workspace):
    require(type(expect_staged_opt00_workspace) is bool, 'invalid expect_staged_opt00_workspace')
    if expect_staged_opt00_workspace:
        return 'ordered-pair-staged-opt00-warp4-per-chain'
    return 'ordered-pair-warp4-per-chain'


def check_plan_workspace(plan, expect_staged_opt00_workspace):
    require(type(expect_staged_opt00_workspace) is bool, 'invalid expect_staged_opt00_workspace')
    require(isinstance(plan, dict), 'invalid plan')
    has_flags = 'flags' in plan
    flags = plan.get('flags')
    override_present = 'override' in plan and plan['override'] is not None
    override = plan.get('override')
    if expect_staged_opt00_workspace:
        require(has_flags and isinstance(flags, list) and all(isinstance(f, str) for f in flags),
                'missing or invalid plan flags')
        for flag in ('--ordered-pair-gradients', '--resident-mc'):
            require(flags.count(flag) == 1, f'expected one {flag} in plan flags')
        for flag, value in (('--backend', 'cuda'), ('--optimizer', 'opt00')):
            require(flags.count(flag) == 1 and flags[flags.index(flag)+1:][:1] == [value],
                    f'expected {flag} {value} in plan flags')
        require('--ragged-mc' not in flags, 'staged OPT00 workspace plan forbids --ragged-mc')
        require(not any(f.partition('=')[0] in ('--reuse-workspaces', '--dynamic-slots') for f in flags),
                'staged OPT00 workspace plan forbids additional workspace switches')
        staged_flags = [f for f in flags if _is_staged_flag(f)]
        require(staged_flags == [STAGED_FLAG], 'plan flags must opt in to --staged-opt00-workspace')
        require(isinstance(override, dict) and list(override) == [STAGED_OVERRIDE] and
                override[STAGED_OVERRIDE] is True,
                'plan override must opt in to staged_opt00_workspace')
        require(plan.get('soak_hours') is None, 'staged OPT00 workspace plan forbids soak_hours')
        require(plan.get('width_series', False) is False, 'staged OPT00 workspace plan forbids width_series')
        return
    # Preserve genuine legacy ordinary controls (absent override or non-staged
    # single-axis override; absent flags only for stripped legacy fixtures)
    # while rejecting unexpected staged opt-in or malformed fields.
    if has_flags:
        require(isinstance(flags, list) and all(isinstance(f, str) for f in flags),
                'invalid plan flags')
        require(not any(_is_staged_flag(f) for f in flags),
                'unexpected --staged-opt00-workspace in plan flags')
    if override_present:
        require(isinstance(override, dict), 'invalid plan override')
        require(STAGED_OVERRIDE not in override,
                'unexpected staged_opt00_workspace in plan override')
    _check_ordinary_override(plan)


def _override_axis(override):
    # Import at call time: the runner already uses check_batch_mapping here.
    from scale_wave import OVERRIDES, SWITCHES, OVERRIDE_CHOICES

    require(isinstance(override, dict) and len(override) == 1, 'invalid plan override')
    (name, value), = override.items()
    require(name in SWITCHES or name in OVERRIDES, f'unsupported plan override: {name}')
    if name in SWITCHES:
        require(value is True, f'invalid boolean plan override: {name}')
        return name, [SWITCHES[name]]
    require(type(value) is int and (value in OVERRIDE_CHOICES[name] if name in OVERRIDE_CHOICES
                                    else 0 < value < 32), f'invalid plan override: {name}={value}')
    return name, [OVERRIDES[name][0], str(value)]


def _check_ordinary_override(plan):
    from scale_wave import SWITCHES

    override = plan.get('override')
    name, expect = _override_axis(override) if override is not None else (None, [])
    if override is not None:
        require(plan.get('soak_hours') is None, 'plan override forbids soak_hours')
    width = plan.get('width_series', False)
    require(width is False or (width is True and name == 'max_inflight'),
            'width_series requires max_inflight override')
    if 'flags' not in plan:
        return  # Stripped archives can still be checked against batch receipts.
    flags = plan['flags']
    enabled = []
    for axis, flag in SWITCHES.items():
        found = [f for f in flags if f.partition('=')[0] == flag]
        if axis == name or not found:
            continue
        message = f'plan override {name} forbids' if name else 'unexpected'
        # Archived depth experiments can pin one explicit base switch and vary
        # a numeric axis. Bind that switch too, rather than dropping it.
        require(name is not None and name not in SWITCHES and found == [flag], f'{message} {flag}')
        enabled.append(axis)
    require(len(enabled) <= 1, 'plan forbids multiple workspace switches')
    if expect:
        found = [i for i, f in enumerate(flags) if f.partition('=')[0] == expect[0]]
        require(len(found) == 1 and flags[found[0]:found[0]+len(expect)] == expect,
                f'plan flags must record {" ".join(expect)}')


def check_batch_override(batch, override, flags=()):
    from scale_wave import check_override_receipt, SWITCHES

    config = batch['configuration']
    name, _ = _override_axis(override) if override is not None else (None, [])
    if name == STAGED_OVERRIDE:
        check_batch_mapping(batch, True)
    else:
        keys = ('reuse_workspaces', 'dynamic_slots')
        enabled = {key for key in keys if key == name or SWITCHES[key] in flags}
        for key in keys:
            # Only a claimed switch makes both fields mandatory. Older ordinary
            # batches may not carry the false-valued receipts at all.
            if enabled or key in config:
                require(config.get(key) is (key in enabled), f'wrong switch: {key}')
    if name is not None:
        check_override_receipt(config, override)


def check_batch_mapping(batch, expect_staged_opt00_workspace):
    mapping = ordered_mapping(expect_staged_opt00_workspace)
    require(isinstance(batch, dict), 'invalid batch manifest')
    _reject_misplaced_grid_oom_retries(batch, 'batch manifest')
    batches = batch.get('batches')
    if isinstance(batches, dict):
        require(STAGED_OVERRIDE not in batches, 'misplaced staged_opt00_workspace in batch manifest')
    # The screen writer emits trial flags in configuration and only counters in batches.
    config = batch.get('configuration')
    require(isinstance(config, dict), 'missing or invalid batch configuration')
    require(config.get('ordered_pair_gradients') is True, 'expected ordered_pair_gradients')
    if expect_staged_opt00_workspace:
        require(config.get(STAGED_OVERRIDE) is True, 'expected staged_opt00_workspace')
        require(config.get('reuse_workspaces') is False and config.get('dynamic_slots') is False,
                'expected staged workspace as the sole switch')
    else:
        require(STAGED_OVERRIDE not in config, 'unexpected staged_opt00_workspace')
    require(config.get('cuda_mapping') == mapping, 'wrong batch cuda_mapping')


def check_warm_batch(root, expect_staged_opt00_workspace, *, record=None, allow_oom_recovery=False,
                     bind_result=False, control_plan=None):
    require(type(expect_staged_opt00_workspace) is bool, 'invalid expect_staged_opt00_workspace')
    require(type(allow_oom_recovery) is bool, 'invalid allow_oom_recovery')
    warm_dir = root / 'warm'
    warm_manifest = warm_dir / 'batch_manifest.json'
    if not expect_staged_opt00_workspace and not warm_dir.exists() and not warm_dir.is_symlink():
        # Legacy ordinary controls may archive only measured sizes without warm/.
        if record is not None:
            require(isinstance(record, dict), 'invalid verified record')
            _reject_misplaced_grid_oom_retries(record, 'verified record')
            if 'batches' in record:
                splits, exact_retries, grid_retries = _parse_oom_counters(record, 'verified record')
                if not allow_oom_recovery:
                    require(splits == 0 and exact_retries == 0 and grid_retries == 0,
                            f'fresh scale qualification forbids OOM recovery '
                            f'(workspace_oom_splits={splits}, workspace_oom_exact_retries={exact_retries}, '
                            f'grid_oom_exact_retries={grid_retries})')
        return None
    require(warm_manifest.is_file(), 'missing warm batch manifest')
    data = warm_manifest.read_bytes()
    batch = json.loads(data)
    check_batch_mapping(batch, expect_staged_opt00_workspace)
    if control_plan is not None:
        check_batch_override(batch, control_plan.get('override'), control_plan.get('flags', ()))
    check_oom_counters(batch, record=record, allow_oom_recovery=allow_oom_recovery)
    if bind_result:
        result = batch.get('result_db_sha256')
        require(isinstance(result, str) and re.fullmatch('[0-9a-f]{64}', result) and
                isinstance(record, dict) and result == record.get('result_sha256'),
                'warm result digest differs from verified record')
    return hashlib.sha256(data).hexdigest()


def validate(row, task, binary, kernel, steps=15, *, expect_staged_opt00_workspace=False,
             phase_counts=None, expected_stored_modes=3):
    require(type(expected_stored_modes) is int and expected_stored_modes in (3, 9),
            'invalid expected_stored_modes')
    mapping = ordered_mapping(expect_staged_opt00_workspace)
    key = row['task_id']
    m = json.loads(row['manifest_json'])
    c, e, build = m['configuration'], m['effort'], m['build']
    require(row['status'] == m['status'] == 'completed' and m['exit_code'] == 0 and
            not row['failure_kind'] and math.isfinite(row['best_score']), f'{key}: task status')
    require(c['seed'] == task['seed'] and c['backend'] == 'cuda' and
            m['cuda_execution']['ptx_sha256'] == kernel and build['executable_sha256'] == binary,
            f'{key}: execution identity')
    cuda = m['cuda_execution']
    # Full dock manifests declare the grid policy independently of scores.tsv.
    # Legacy summaries without either marker may omit the TSV policy fields.
    full = 'code_build' in m or m.get('schema_version') == 'fd-dock-run-v1'
    if full:
        require(isinstance(m.get('code_build'), dict) and m['code_build'].get('evaluation_mode') == 'grid',
                f'{key}: expected unrefined grid evaluation')
    require(cuda['device_ordinal'] == 0 and cuda['ptx_source'] == 'rust-bundled' and
            cuda['kernel_mapping'] == c['cuda_mapping'] == mapping and
            c['optimizer'] == 'opt00' and c['search_execution'] == 'resident-mc' and
            c.get('search_strategy') == 'mc-chains@1' and c.get('init_sampler', 'random') == 'random' and
            c.get('search_evaluation_budget') is None and
            c.get('refine_direct', 'none') == m['objective'].get('refine_direct', 'none') == 'none' and
            m['objective']['scorer'] == 'vina-pair-reference', f'{key}: wrong execution policy')
    require((c['exhaustiveness'], c['mc_steps_per_chain'], c['local_max_evaluations']) == (1024, steps, 128)
            and e['chains_requested'] == 1024 and e['mc_proposals_requested'] == 1024 * steps
            and e['num_modes_requested'] == 9
            and type(e['num_modes_written']) is int and type(row['modes_written']) is int
            and e['num_modes_written'] == row['modes_written'] == expected_stored_modes
            and row['total_evaluations'] == e['total_evaluations'] > 0, f'{key}: budget mismatch')
    try:
        phases = decompose_effort(e, steps)
    except ValueError as error:
        raise ValueError(f'{key}: {error}') from error
    require(len(m['artifacts']) == 3, f'{key}: artifact count')
    files = {a['path']: a for a in m['artifacts']}
    for name in ('poses.sdf', 'poses.pdbqt', 'scores.tsv'):
        value = row[name.replace('.', '_')]
        data = value.encode() if isinstance(value, str) else value
        require(len(data) == files[name]['bytes'] and hashlib.sha256(data).hexdigest() == files[name]['sha256'],
                f'{key}: corrupt {name}')
    reader = csv.DictReader(row['scores_tsv'].splitlines(), delimiter='\t')
    fields = reader.fieldnames or []
    ids = ('rank', 'candidate_id', 'chain_id', 'proposal_index')
    require(len(fields) == len(set(fields)) and {*ids, 'reported_score'} <= set(fields),
            f'{key}: invalid score header')
    scores = list(reader)
    require(len(scores) == len(m['poses']) == expected_stored_modes, f'{key}: rank count')
    for i, (score, pose) in enumerate(zip(scores, m['poses'], strict=True), 1):
        require(None not in score and None not in score.values() and
                all(type(pose.get(k)) is int and pose[k] >= 0 and score[k] == str(pose[k]) for k in ids)
                and pose['rank'] == i, f'{key}: mismatched mode {i}')
        for field, expected in (('evaluation_mode', 'grid'), ('optimizer', c['optimizer'])):
            if full or field in score or field in pose:
                require(score.get(field) == pose.get(field, expected) == expected,
                        f'{key}: mismatched mode {i} {field}')
        if 'feasible' in pose or 'feasible' in score:
            require(type(pose.get('feasible')) is bool and
                    score.get('feasible') == str(pose['feasible']).lower(),
                    f'{key}: mismatched mode {i} feasible')
        # Older records may omit components. Never discard one side of a
        # comparison or allow a matching pair of infinities to pass.
        for k in ('reported_score', 'intermolecular', 'intramolecular', 'intramolecular_reference',
                  'box_penalty', 'constraint_penalty', 'search_objective', 'rmsd_from_best',
                  'max_box_violation'):
            if k in score or k in pose:
                require(k in score and type(pose.get(k)) in (int, float) and math.isfinite(pose[k])
                        and float(score[k]) == pose[k], f'{key}: mismatched mode {i} {k}')
    require(len({p['candidate_id'] for p in m['poses']}) == expected_stored_modes, f'{key}: duplicate candidate')
    require(abs(row['best_score'] - m['poses'][0]['reported_score']) <= 5.001e-7, f'{key}: rank one score')
    if phase_counts is not None:
        phase_counts.update(phases)
    return m, build['source_revision'], build['source_dirty']


def add_torsion_effort(groups, manifest, summary, phases):
    n = manifest['inputs']['ligand'].get('active_torsion_count')
    require(type(n) is int and n >= 0 and type(summary.get('torsions')) is int and summary['torsions'] == n,
            'batch and result active torsion count missing or inconsistent')
    band = '0-3' if n < 4 else '4-7' if n < 8 else '8-11' if n < 12 else '12+'
    # The 8+ subtotal overlaps two bands. Never add it to the mutually exclusive bins.
    labels = (band, 'all', '8+') if n >= 8 else (band, 'all')
    missing = phases['missing_chains']
    for label in labels:
        counts = groups.setdefault(label, Counter())
        counts.update(phases)
        counts.update(tasks=1, with_chain_shortfall=int(missing > 0))
        counts['max_missing_chains'] = max(counts['max_missing_chains'], missing)
        for field in ('chains_requested', 'total_evaluations', 'total_local_solves', 'failed_local_solves'):
            counts[field] += manifest['effort'][field]


def restart_record(path, record, binary):
    request = json.loads((path/'plan.json').read_text())
    summary = json.loads((path/'summary.json').read_text())
    interrupted = json.loads((path/'interrupted.json').read_text())
    n = record['count']
    require(request['binary'] == binary and request['roster'] == record['manifest_sha256'] and
            summary['count'] == n and summary['identical_per_id'] is True and
            interrupted['returncode'] == -9 and interrupted['journal'] == digest(path/'interrupted.jsonl') and
            0 < request['minimum'] <= interrupted['progress'] == summary['progress'] <=
            interrupted['committed'] == summary['reused'] < n and
            len(set(interrupted['pending'])) == len(interrupted['pending']) == summary['retries'] <= 32,
            'invalid interrupted run receipt')
    batch = json.loads((path/'resumed/batch_manifest.json').read_text())
    require(batch['verified_tasks_reused'] == summary['reused'] and
            batch['recovery_profile']['verify_inputs']['count'] == 2*(n-summary['reused']) and
            batch['stage_timing_ms']['total_evaluations'] == summary['total_evaluations'] ==
            record['stages']['total_evaluations'], 'wrong restart accounting')
    return dict(record, result_sha256=summary['result_sha256'])


HEX_REVISION_RE = re.compile(r'[0-9a-f]{40}(?:[0-9a-f]{24})?')


def check_revision_format(value, label='invalid embedded revision'):
    require(isinstance(value, str) and HEX_REVISION_RE.fullmatch(value) is not None, label)


def check_build(revision, dirty, expected_revision=None):
    # Archived binaries may predate embedded provenance. Keep that explicit
    # rather than inferring a clean build from the directory name or HEAD.
    if expected_revision is not None:
        check_revision_format(expected_revision, 'invalid expected revision')
    if revision is not None:
        check_revision_format(revision, 'invalid embedded revision')
    require(dirty is None or type(dirty) is bool, 'invalid source_dirty')
    require(dirty is not True, 'dirty build')
    clean = revision is not None and dirty is False
    if expected_revision is not None:
        require(clean and revision == expected_revision, 'expected clean revision not verified')
    return clean


def _parse_oom_counters(container, label='batch manifest'):
    require(isinstance(container, dict), f'invalid {label}')
    _reject_misplaced_grid_oom_retries(container, label)
    batches = container.get('batches')
    require(isinstance(batches, dict), f'missing or invalid batches summary in {label}')
    require('staged_opt00_workspace' not in batches, f'misplaced staged_opt00_workspace in {label}')
    require('workspace_oom_splits' in batches, f'missing workspace_oom_splits in {label}')
    splits = batches['workspace_oom_splits']
    require(type(splits) is int and splits >= 0, f'invalid workspace_oom_splits in {label}')
    if 'workspace_oom_exact_retries' in batches:
        exact_retries = batches['workspace_oom_exact_retries']
        require(type(exact_retries) is int and exact_retries >= 0,
                f'invalid workspace_oom_exact_retries in {label}')
    else:
        exact_retries = 0
    if GRID_OOM_RETRIES in batches:
        grid_retries = batches[GRID_OOM_RETRIES]
        require(type(grid_retries) is int and grid_retries >= 0,
                f'invalid {GRID_OOM_RETRIES} in {label}')
    else:
        grid_retries = 0
    return splits, exact_retries, grid_retries


def parse_oom_counters(container, label='batch manifest'):
    splits, exact_retries, _ = _parse_oom_counters(container, label)
    return splits, exact_retries


def _check_oom_counters(batch, *, allow_oom_recovery=False, record=None):
    require(type(allow_oom_recovery) is bool, 'invalid allow_oom_recovery')
    splits, exact_retries, grid_retries = _parse_oom_counters(batch, 'batch manifest')
    if record is not None:
        require(isinstance(record, dict), 'invalid verified record')
        _reject_misplaced_grid_oom_retries(record, 'verified record')
        if 'batches' in record:
            rec_splits, rec_retries, rec_grid_retries = _parse_oom_counters(record, 'verified record')
            require((rec_splits, rec_retries, rec_grid_retries) == (splits, exact_retries, grid_retries),
                    'verified record OOM counters differ from batch manifest')
    if not allow_oom_recovery:
        require(splits == 0 and exact_retries == 0 and grid_retries == 0,
                f'fresh scale qualification forbids OOM recovery '
                f'(workspace_oom_splits={splits}, workspace_oom_exact_retries={exact_retries}, '
                f'grid_oom_exact_retries={grid_retries})')
    return splits, exact_retries, grid_retries


def check_oom_counters(batch, *, allow_oom_recovery=False, record=None):
    splits, exact_retries, _ = _check_oom_counters(
        batch, allow_oom_recovery=allow_oom_recovery, record=record
    )
    return splits, exact_retries


def verify(root, size, binary, kernel, library, record, multi, restart=None, steps=15,
           expected_revision=None, allow_oom_recovery=False, *, expect_staged_opt00_workspace=False,
           control_plan=None):
    import pyarrow.parquet as pq
    manifest = root/f'{size}.json'
    require(digest(manifest) == record['manifest_sha256'] and record['count'] == size, 'roster drift')
    tasks = json.loads(manifest.read_text())['tasks']
    receptor_count = len({t['receptor'] for t in tasks})
    require(receptor_count == (4 if multi else 1), 'wrong receptor count')
    by_id = {t['task_id']: t for t in tasks}
    require(len(by_id) == len(tasks) == size and len({t['ligand_row'] for t in tasks}) == size, 'bad roster')
    directory = root/str(size)
    if restart is not None:
        record = restart_record(restart, record, binary)
        directory = restart/'resumed'
    batch_bytes = (directory/'batch_manifest.json').read_bytes()
    batch_sha256 = hashlib.sha256(batch_bytes).hexdigest()
    batch = json.loads(batch_bytes)
    del batch_bytes
    check_batch_mapping(batch, expect_staged_opt00_workspace)
    if control_plan is not None:
        check_batch_override(batch, control_plan.get('override'), control_plan.get('flags', ()))
    splits, exact_retries, grid_retries = _check_oom_counters(
        batch,
        allow_oom_recovery=allow_oom_recovery,
        record=record if restart is None else None,
    )
    require([r['task_id'] for r in batch['tasks']] == list(by_id), 'batch output order mismatch')
    summaries = {r['task_id']: r for r in batch['tasks']}
    receptors = {(r, b): (digest(r), json.loads(Path(b).read_text()))
                 for r, b in {(t['receptor'], t['box_json']) for t in tasks}}
    path = directory/'results.parquet'
    require(digest(path) == batch['result_db_sha256'] == record['result_sha256'], 'bad Parquet digest')
    file = pq.ParquetFile(path)
    require(file.metadata.num_rows == size, 'Parquet count')
    builds, effort, groups = set(), Counter(), {}
    for block in file.iter_batches(batch_size=128):
        block.validate(full=True)
        for row in block.to_pylist():
            task = by_id.pop(row['task_id'])
            phases = {}
            m, revision, dirty = validate(row, task, binary, kernel, steps, phase_counts=phases,
                                          expect_staged_opt00_workspace=expect_staged_opt00_workspace)
            summary = summaries[task['task_id']]
            e = m['effort']
            check_inputs(m, task, summary, library, receptors)
            require(summary['total_evaluations'] == e['total_evaluations'] and
                    summary['best_reported_score'] == m['poses'][0]['reported_score'] and
                    summary['modes_written'] == e['num_modes_written'] and
                    summary['seed'] == task['seed'] and summary['status'] == 'completed',
                    f"{task['task_id']}: inconsistent batch result")
            # Validate before set insertion: Python otherwise collapses 0 and False.
            check_build(revision, dirty, expected_revision)
            builds.add((revision, dirty))
            add_torsion_effort(groups, m, summary, phases)
            effort.update(e)
    require(not by_id and len(builds) == 1 and effort['total_evaluations'] ==
            batch['stage_timing_ms']['total_evaluations'], 'missing records or mixed builds')
    revision, dirty = builds.pop()
    clean = check_build(revision, dirty, expected_revision)
    return dict(n=size, batch_sha256=batch_sha256, row_groups=file.metadata.num_row_groups, effort=dict(effort),
                effort_by_active_torsions=groups,
                build=(revision, dirty), embedded_clean_revision=clean,
                workspace_oom_splits=splits, workspace_oom_exact_retries=exact_retries,
                grid_oom_exact_retries=grid_retries,
                oom_recovery_allowed=allow_oom_recovery,
                roster=record['manifest_sha256'], receptor_count=receptor_count, sha256=batch['result_db_sha256'])


def main(argv=None):
    import pyarrow
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--ptx', type=Path, required=True)
    p.add_argument('--library', type=Path, required=True, help='prepared-library.manifest used in this run')
    p.add_argument('--source', type=Path, help='original unmodified screen.json for independent prefix checks')
    p.add_argument('--fixtures', type=Path, help='pdb_complexes directory used to assign receptor paths')
    p.add_argument('--restart', type=Path, help='check recovered output against the original single-size plan')
    p.add_argument('--expected-revision', help='require exact full Git SHA and clean provenance on every measured row')
    p.add_argument('--expect-staged-opt00-workspace', action='store_true',
                   help='require staged OPT00 workspace in plan, warm batch, each measured batch and every row')
    p.add_argument('--allow-oom-recovery', action='store_true',
                   help='allow nonzero workspace_oom_splits, workspace_oom_exact_retries, '
                        'or grid_oom_exact_retries for intentional recovery/replay')
    args = p.parse_args(argv)
    require(not args.out.exists(), 'provide a new output file')
    plan_bytes = (args.root/'plan.json').read_bytes()
    plan = json.loads(plan_bytes)
    check_plan_workspace(plan, args.expect_staged_opt00_workspace)
    if args.expect_staged_opt00_workspace:
        require(plan['sizes'], 'staged OPT00 workspace verification needs measured rows')
    if args.expected_revision is not None:
        check_revision_format(args.expected_revision, 'invalid expected revision')
        require(args.source and plan['sizes'], 'revision gate needs source and measured rows')
    if args.restart:
        require(args.source and len(plan['sizes']) == 1, 'restart needs source and one size')
    steps = 15
    if plan.get('soak_hours') is not None:
        from scale_wave import soak_steps
        steps = soak_steps(plan['soak_hours'])
        require(plan['sizes'] == [100000] and plan['multi'] and args.source and
                plan['flags'][plan['flags'].index('--mc-steps')+1] == str(steps), 'wrong soak plan')
    kernel = digest(args.ptx)
    require(digest(args.library) == plan['library'], 'library manifest drift')
    library = {}
    with args.library.open() as stream:
        for line in stream:
            if line.startswith('row '):
                fields = line.split()
                index = int(fields[1])
                require(index not in library, 'duplicate library row')
                library[index] = (fields[5], fields[6])
    reports = []
    multi = plan.get('multi', False)
    record_bytes = (args.root/'verified.jsonl').read_bytes()
    records = [json.loads(line) for line in record_bytes.splitlines()]
    require([r['name'] for r in records] == ['warm', *map(str, plan['sizes'])], 'wrong scale run roster')
    if isinstance(records[0], dict) and isinstance(records[0].get('batches'), dict):
        require(STAGED_OVERRIDE not in records[0]['batches'], 'misplaced staged_opt00_workspace in warm record')
    warm_digest = check_warm_batch(args.root, args.expect_staged_opt00_workspace, record=records[0],
                                   allow_oom_recovery=args.allow_oom_recovery, bind_result=True,
                                   control_plan=plan)
    warm_db_digest = None
    if warm_digest is not None:
        path = args.root / 'warm' / 'results.parquet'
        # An archived manifest alone is not evidence of hashing the actual DB.
        if path.exists() or path.is_symlink():
            require(path.is_file(), 'invalid warm Parquet file')
            warm_db_digest = digest(path)
            require(warm_db_digest == records[0]['result_sha256'], 'bad warm Parquet digest')
    if args.source:
        require(digest(args.source) == plan['source'], 'source hash mismatch')
        source = json.loads(args.source.read_text())['tasks']
        require(not multi or args.fixtures is not None, 'multi source checks require --fixtures')
        fixtures = args.fixtures.resolve() if args.fixtures else None
        for size, record in zip([32, *plan['sizes']], records, strict=True):
            path = args.root/(record['name']+'.json')
            require(digest(path) == record['manifest_sha256'], 'manifest hash mismatch')
            tasks = json.loads(path.read_text())['tasks']
            require(len(tasks) == size, 'wrong prefix length')
            verify_roster(source, tasks, plan, fixtures)
    for size, record in zip(plan['sizes'], records[1:], strict=True):
        rec = verify(args.root, size, plan['binary'], kernel, library, record, multi, args.restart, steps,
                     args.expected_revision, allow_oom_recovery=args.allow_oom_recovery,
                     expect_staged_opt00_workspace=args.expect_staged_opt00_workspace, control_plan=plan)
        if args.restart:
            rec['restart_summary_sha256'] = digest(args.restart/'summary.json')
        print(size, rec['build'], rec['effort']['total_evaluations'], flush=True)
        reports.append(rec)
    atomic_json(args.out, dict(pyarrow=pyarrow.__version__, binary=plan['binary'], ptx=kernel,
                               library=plan['library'], verifier=digest(__file__), reports=reports,
                               effort_validator=digest(Path(__file__).with_name('scale_effort.py')),
                               multi=multi, source_verified=bool(args.source),
                               oom_recovery_allowed=args.allow_oom_recovery,
                               expect_staged_opt00_workspace=args.expect_staged_opt00_workspace,
                               warm_batch_verified=warm_digest is not None, warm_batch_sha256=warm_digest,
                               warm_db_sha256=warm_db_digest,
                               expected_revision=args.expected_revision,
                               plan_sha256=hashlib.sha256(plan_bytes).hexdigest(),
                               records_sha256=hashlib.sha256(record_bytes).hexdigest()))


if __name__ == '__main__':
    main()
