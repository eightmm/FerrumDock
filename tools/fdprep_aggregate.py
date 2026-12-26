"""Aggregate ferrumdock screen results back to parent molecules and chemical states.

Joins a `state-library-receipt.json` (from `tools/fdprep_state_library.py`) with
a completed `ferrumdock screen` output directory supporting these layouts:
- DOF (`tasks`, `molecules`, `poses` Parquet files via native export)
- Standard `tasks/<task_id>/scores.tsv` + `batch_summary.tsv`
- Single-file `--result-db` (`results.parquet` + `batch_summary.tsv`, using
  `pyarrow` when installed, `ferrumdock export` when a native binary is
  supplied/available, or `batch_summary.tsv` fallback with explicit provenance).

Publishes `aggregated.json`, `aggregated.tsv`, and a normalized, indexed
SQLite database `aggregated.sqlite` (`metadata`, `parents`, `chemical_states`,
`conformers`, `screen_tasks`) atomically into a new output directory.

Fails closed on missing task IDs, unexpected task IDs, corrupt/mismatched
scores.tsv files, or failed tasks (unless explicitly opted into partial audit
with `--allow-failed`, in which case failed rows remain in all denominators).
"""
import argparse
from collections import OrderedDict
import csv
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile

import meeko_offline as pi

SCHEMA = 'fdprep-aggregate-v1'
EXPECTED_RECEIPT_SCHEMA = 'fdprep-state-library-v1'
SUMMARY_REQUIRED_COLS = (
    'task_id',
    'status',
    'failure_kind',
    'best_reported_score',
    'modes_written',
    'total_evaluations',
    'grid_cache',
    'total_ms',
    'out_dir',
    'message',
)
SCORES_REQUIRED_COLS = (
    'rank',
    'reported_score',
    'intermolecular',
    'intramolecular',
    'box_penalty',
    'feasible',
)
VALID_TASK_STATUSES = ('completed', 'failed', 'cancelled')
DOF_DIGEST_KEYS = (
    'result_db_tasks_sha256',
    'result_db_molecules_sha256',
    'result_db_poses_sha256',
)
SCIENTIFIC_NOTICE = (
    'Docking scores alone do NOT establish stereoisomer or tautomer thermodynamic '
    'populations, relative internal tautomer free energies (delta_G_taut), or pKa states. '
    'All attempted tasks (including any failures) are counted explicitly in denominators.'
)
TSV_COLUMNS = (
    'parent_id',
    'isomeric_smiles',
    'formal_charge',
    'tautomer',
    'state_rank_in_parent',
    'is_top_state_in_parent',
    'best_reported_score',
    'best_task_id',
    'best_row',
    'best_conformer_index',
    'conformers_completed',
    'conformers_total',
    'conformers_failed',
    'parent_tasks_completed',
    'parent_tasks_total',
    'parent_tasks_failed',
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_finite(text: str, field: str, context: str) -> float:
    try:
        value = float(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{context}: non-numeric {field}: {text!r}') from exc
    if not math.isfinite(value):
        raise ValueError(f'{context}: non-finite {field}: {text!r}')
    return value


def _is_exact_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_state_library_receipt(path: Path) -> tuple[dict, str]:
    """Load and validate `state-library-receipt.json` (accepting file or directory)."""
    path = Path(path)
    if path.is_dir():
        path = path / 'state-library-receipt.json'
    if not path.is_file():
        raise ValueError(f'state-library receipt not found: {path}')
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        receipt = json.loads(raw.decode('utf-8'))
    except Exception as exc:
        raise ValueError(f'invalid JSON in receipt {path}: {exc}') from exc
    if not isinstance(receipt, dict) or receipt.get('schema') != EXPECTED_RECEIPT_SCHEMA:
        raise ValueError(
            f'unsupported receipt schema {receipt.get("schema") if isinstance(receipt, dict) else None!r}; '
            f'expected {EXPECTED_RECEIPT_SCHEMA!r}'
        )
    records = receipt.get('records')
    if not isinstance(records, list) or not records:
        raise ValueError('receipt contains no prepared records')
    seen_ids = set()
    for expected_row, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f'receipt record #{expected_row} is not an object')
        for key in ('row', 'task_id', 'parent_id', 'source_smiles', 'isomeric_smiles',
                    'formal_charge', 'isomer_index', 'state_index', 'tautomer', 'conformer_index', 'seed'):
            if key not in rec:
                raise ValueError(f'receipt record #{expected_row}: missing required field {key!r}')
        if rec['row'] != expected_row:
            raise ValueError(f'receipt row index mismatch: expected {expected_row}, got {rec["row"]!r}')
        tid = rec['task_id']
        if not isinstance(tid, str) or not tid or tid in seen_ids:
            raise ValueError(f'receipt has empty or duplicate task_id: {tid!r}')
        seen_ids.add(tid)
    return receipt, digest


def _parse_scores_tsv_text(text: str, expected_best: float, task_id: str, *, dof=False) -> dict:
    reader = csv.DictReader(io.StringIO(text), delimiter='\t')
    required = ('rank', 'reported_score', 'vina_inter', 'vina_intra') if dof else SCORES_REQUIRED_COLS
    if (not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames)
            or not set(required) <= set(reader.fieldnames)):
        raise ValueError(f'task {task_id!r}: scores.tsv missing required columns')
    rows = list(reader)
    if not rows:
        raise ValueError(f'task {task_id!r}: scores.tsv has zero ranked poses')
    for rank, row in enumerate(rows, 1):
        if None in row or None in row.values() or row['rank'].strip() != str(rank):
            raise ValueError(f'task {task_id!r}: malformed scores.tsv row or unexpected rank at {rank}')
        for field in required[1:]:
            if field != 'feasible':
                _parse_finite(row[field], field, f'task {task_id!r} rank {rank}')
        if not dof and row['feasible'].strip().lower() not in ('true', 'false'):
            raise ValueError(f'task {task_id!r}: invalid feasible flag at rank {rank}')
    first = rows[0]
    top_score = _parse_finite(first['reported_score'], 'reported_score', f'task {task_id!r} scores.tsv')
    if abs(top_score - expected_best) > 1e-5:
        raise ValueError(
            f'task {task_id!r}: scores.tsv rank-1 reported_score ({top_score:.6f}) '
            f'disagrees with batch_summary.tsv ({expected_best:.6f})'
        )
    if dof:
        # Compact exports do not contain feasibility or penalty. Unknown is not zero.
        return dict(reported_score=top_score,
                    intermolecular=_parse_finite(first['vina_inter'], 'vina_inter', task_id),
                    intramolecular=_parse_finite(first['vina_intra'], 'vina_intra', task_id),
                    box_penalty=None, feasible=None, modes_in_scores_tsv=len(rows))
    return dict(
        reported_score=top_score,
        intermolecular=_parse_finite(first['intermolecular'], 'intermolecular', f'task {task_id!r} scores.tsv'),
        intramolecular=_parse_finite(first['intramolecular'], 'intramolecular', f'task {task_id!r} scores.tsv'),
        box_penalty=_parse_finite(first['box_penalty'], 'box_penalty', f'task {task_id!r} scores.tsv'),
        feasible=str(first['feasible']).strip().lower() == 'true',
        modes_in_scores_tsv=len(rows),
    )


def _read_scores_tsv(scores_path: Path, expected_best: float, task_id: str) -> dict:
    if not scores_path.is_file():
        raise ValueError(f'task {task_id!r}: missing scores.tsv at {scores_path}')
    return _parse_scores_tsv_text(scores_path.read_text(encoding='utf-8'), expected_best, task_id)


def _load_result_db_via_pyarrow(parquet_path: Path) -> dict[str, dict]:
    import pyarrow.parquet as pq  # optional dependency
    table = pq.read_table(parquet_path)
    cols = set(table.column_names)
    required = {'task_id', 'status', 'failure_kind', 'best_score', 'modes_written', 'total_evaluations'}
    if not required <= cols:
        raise ValueError(f'results.parquet missing required columns: {sorted(required - cols)}')
    by_id = {}
    for row in table.to_pylist():
        tid = row['task_id']
        if not isinstance(tid, str) or not tid:
            raise ValueError(f'results.parquet invalid task_id {tid!r}')
        if tid in by_id:
            raise ValueError(f'results.parquet duplicate task_id {tid!r}')
        by_id[tid] = row
    return by_id


def _load_result_db_scores_via_export(screen_dir: Path, binary: str, completed_count: int,
                                      timeout: int) -> dict[str, str]:
    """Use `ferrumdock export SCREEN_DIR --top-ligands N --out TMP` to extract scores.tsv strings."""
    if completed_count <= 0:
        return {}
    with tempfile.TemporaryDirectory(prefix='.fdprep-export-') as scratch:
        export_dir = Path(scratch) / 'exported'
        proc = subprocess.run(
            [str(binary), 'export', str(screen_dir), '--top-ligands', str(completed_count), '--out', str(export_dir)],
            capture_output=True, text=True, timeout=timeout,
        )
        if proc.returncode != 0:
            raise ValueError(f'ferrumdock export failed (exit {proc.returncode}): {proc.stderr.strip()[-400:]}')
        scores_by_id = {}
        for scores_path in export_dir.rglob('scores.tsv'):
            tid = scores_path.parent.name
            if tid in scores_by_id:
                raise ValueError(f'duplicate task in native export: {tid!r}')
            scores_by_id[tid] = scores_path.read_text(encoding='utf-8')
        return scores_by_id


def load_screen_summary(screen_dir: Path, *, binary: str | None = None,
                        export_timeout: int = 120) -> tuple[dict[str, dict], dict]:
    """Load `batch_summary.tsv` and verify per-task `scores.tsv` or `results.parquet`."""
    if export_timeout <= 0:
        raise ValueError('--export-timeout must be positive')
    screen_dir = Path(screen_dir)
    summary_path = screen_dir / 'batch_summary.tsv'
    if not summary_path.is_file():
        raise ValueError(f'batch_summary.tsv not found in {screen_dir}')
    summary_sha = _sha256_file(summary_path)

    parquet_path = screen_dir / 'results.parquet'
    has_result_db = parquet_path.is_file()
    manifest = screen_dir / 'batch_manifest.json'
    header = json.loads(manifest.read_text(encoding='utf-8')) if manifest.is_file() else {}
    if not isinstance(header, dict) or header.get('result_db_format') not in (None, 'dof-v1'):
        raise ValueError('invalid or unsupported batch manifest format')
    dof = header.get('result_db_format') == 'dof-v1'
    parts = [screen_dir / (name + '.parquet') for name in ('tasks', 'molecules', 'poses')]
    if dof and (has_result_db or parquet_path.is_symlink()
                or not all(p.is_file() and not p.is_symlink() for p in parts)):
        raise ValueError('incomplete or mixed DOF result database')
    if not dof and (any(p.exists() or p.is_symlink() for p in parts)
                    or any(key in header for key in DOF_DIGEST_KEYS)):
        raise ValueError('DOF result files require a dof-v1 batch manifest')
    if dof and any(p.stat().st_size == 0 for p in parts):
        raise ValueError(f'empty DOF parquet table in {screen_dir}')
    result_db_sha = _sha256_file(parquet_path) if has_result_db and not parquet_path.is_symlink() else None
    if (has_result_db or parquet_path.is_symlink() or 'result_db_sha256' in header) and (
            not has_result_db or parquet_path.is_symlink() or result_db_sha != header.get('result_db_sha256')):
        raise ValueError('results.parquet does not match batch manifest')
    if has_result_db and parquet_path.stat().st_size == 0:
        raise ValueError(f'empty results.parquet in {screen_dir}')

    parsed_rows = []
    seen_ids = set()
    with summary_path.open('r', encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        if (reader.fieldnames is None
                or len(set(reader.fieldnames)) != len(reader.fieldnames)
                or not set(SUMMARY_REQUIRED_COLS) <= set(reader.fieldnames)):
            raise ValueError(f'batch_summary.tsv missing required columns: {SUMMARY_REQUIRED_COLS}')
        for idx, row in enumerate(reader, 1):
            if None in row or None in row.values():
                raise ValueError(f'batch_summary.tsv row {idx}: malformed column count')
            tid = row['task_id'].strip()
            if not tid:
                raise ValueError(f'batch_summary.tsv row {idx}: empty task_id')
            if tid in seen_ids:
                raise ValueError(f'batch_summary.tsv row {idx}: duplicate task_id {tid!r}')
            status = row['status'].strip()
            if status not in VALID_TASK_STATUSES:
                raise ValueError(f'batch_summary.tsv row {idx} ({tid!r}): unsupported status {status!r}')
            failure_kind = row['failure_kind'].strip()
            modes_written = int(row['modes_written'].strip())
            total_evals = int(row['total_evaluations'].strip())
            total_ms = _parse_finite(row['total_ms'].strip(), 'total_ms', f'task {tid!r}')
            if modes_written < 0 or total_evals < 0 or total_ms < 0:
                raise ValueError(f'batch_summary.tsv row {idx} ({tid!r}): negative task metric')
            best_score_text = row['best_reported_score'].strip()
            if status == 'completed':
                if failure_kind:
                    raise ValueError(f'task {tid!r}: completed task has failure_kind {failure_kind!r}')
                best_score = _parse_finite(best_score_text, 'best_reported_score', f'task {tid!r}')
                if modes_written < 1:
                    raise ValueError(f'task {tid!r}: completed task wrote zero modes')
            else:
                if best_score_text not in ('', 'NA'):
                    raise ValueError(
                        f'task {tid!r}: non-completed task has best_reported_score {best_score_text!r}'
                    )
                if modes_written != 0:
                    raise ValueError(f'task {tid!r}: non-completed task wrote {modes_written} modes')
                best_score = None
            seen_ids.add(tid)
            parsed_rows.append(dict(
                task_id=tid,
                status=status,
                failure_kind=failure_kind,
                best_reported_score=best_score,
                modes_written=modes_written,
                total_evaluations=total_evals,
                grid_cache=row['grid_cache'].strip(),
                total_ms=total_ms,
                out_dir=row['out_dir'].strip(),
                message=row['message'].strip(),
            ))
    if not parsed_rows:
        raise ValueError('batch_summary.tsv has zero task rows')

    # Determine layout and optional result-db score source.
    parquet_rows = None
    exported_scores = None
    if dof or has_result_db:
        tasks = header.get('tasks')
        if (not isinstance(tasks, list) or len(tasks) != len(parsed_rows)
                or any(not isinstance(t, dict) or not isinstance(t.get('task_id'), str) for t in tasks)
                or {t['task_id'] for t in tasks} != seen_ids):
            raise ValueError('database manifest task IDs disagree with batch_summary.tsv')
        by_id = {t['task_id']: t for t in tasks}
        for row in parsed_rows:
            task = by_id[row['task_id']]
            score = task.get('best_reported_score')
            if (task.get('status') != row['status'] or task.get('failure_kind') != row['failure_kind']
                    or not _is_exact_int(task.get('modes_written'))
                    or task['modes_written'] != row['modes_written']
                    or not _is_exact_int(task.get('total_evaluations'))
                    or task['total_evaluations'] != row['total_evaluations']
                    or (row['status'] == 'completed'
                        and (not _is_finite_number(score) or float(score) != row['best_reported_score']))
                    or (row['status'] != 'completed' and score is not None)):
                raise ValueError('database manifest task disagrees with batch_summary.tsv')
        completed = {t['task_id'] for t in tasks if t['status'] == 'completed'}
    if dof:
        resolved_bin = shutil.which(binary or 'ferrumdock')
        if not resolved_bin:
            raise ValueError('DOF aggregation requires --binary ferrumdock for native verification')
        hashes = {p.stem: _sha256_file(p) for p in parts}
        if any(header.get(f'result_db_{k}_sha256') != v for k, v in hashes.items()):
            raise ValueError('DOF table SHA-256 mismatch')
        result_db_sha = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
        if not completed:
            raise ValueError('no completed DOF rows available for native export')
        exported_scores = _load_result_db_scores_via_export(screen_dir, resolved_bin, len(completed), export_timeout)
        if set(exported_scores) != completed:
            raise ValueError('DOF export task IDs disagree with manifest')
        layout = 'result-db-dof-v1-export'
    elif has_result_db:
        if importlib.util.find_spec('pyarrow') is not None:
            parquet_rows = _load_result_db_via_pyarrow(parquet_path)
            layout = 'result-db-pyarrow'
        else:
            resolved_bin = shutil.which(binary) if binary else None
            if resolved_bin:
                if completed:
                    exported_scores = _load_result_db_scores_via_export(
                        screen_dir, resolved_bin, len(completed), export_timeout,
                    )
                    if set(exported_scores) != completed:
                        raise ValueError('exported IDs disagree with batch manifest')
                    layout = 'result-db-ferrumdock-export'
                else:
                    # `ferrumdock export` cannot inspect an all-failed DB; keep provenance honest.
                    layout = 'result-db-batch-summary'
            else:
                if binary:
                    raise ValueError('requested native exporter not found')
                layout = 'result-db-batch-summary'
    else:
        layout = 'tasks-tsv'

    rows_by_id = {}
    for row in parsed_rows:
        tid = row['task_id']
        status = row['status']
        failure_kind = row['failure_kind']
        modes_written = row['modes_written']
        total_evals = row['total_evaluations']
        out_dir_rel = row['out_dir']
        best_score = row['best_reported_score']
        scores_detail = None

        if status == 'completed':
            if layout == 'tasks-tsv':
                if Path(tid).name != tid or tid in ('.', '..') or (out_dir_rel and Path(out_dir_rel) != Path('tasks') / tid):
                    raise ValueError('unexpected task score path')
                task_dir = screen_dir / 'tasks' / tid
                if not (task_dir / 'scores.tsv').resolve().is_relative_to(screen_dir.resolve()):
                    raise ValueError('task score path escapes screen directory')
                scores_detail = _read_scores_tsv(task_dir / 'scores.tsv', best_score, tid)
                if scores_detail['modes_in_scores_tsv'] != modes_written:
                    raise ValueError(
                        f'task {tid!r}: scores.tsv rows ({scores_detail["modes_in_scores_tsv"]}) '
                        f'!= batch_summary modes_written ({modes_written})'
                    )
            elif layout == 'result-db-pyarrow':
                if tid not in parquet_rows:
                    raise ValueError(f'task {tid!r}: missing from results.parquet')
                prow = parquet_rows[tid]
                if (prow.get('status') != status
                        or (prow.get('failure_kind') or '') != failure_kind
                        or not _is_exact_int(prow.get('modes_written'))
                        or prow['modes_written'] != modes_written
                        or not _is_exact_int(prow.get('total_evaluations'))
                        or prow['total_evaluations'] != total_evals):
                    raise ValueError(f'task {tid!r}: results.parquet disagrees with batch_summary.tsv')
                p_best = prow.get('best_score')
                if not _is_finite_number(p_best) or abs(float(p_best) - best_score) > 1e-5:
                    raise ValueError(f'task {tid!r}: results.parquet best_score disagrees with batch_summary.tsv')
                stext = prow.get('scores_tsv')
                if not stext:
                    raise ValueError(f'task {tid!r}: empty scores_tsv for completed task')
                scores_detail = _parse_scores_tsv_text(stext, best_score, tid)
                if scores_detail['modes_in_scores_tsv'] != modes_written:
                    raise ValueError(f'task {tid!r}: results.parquet scores_tsv row count mismatch')
            elif exported_scores is not None:
                if tid not in exported_scores:
                    raise ValueError(f'task {tid!r}: ferrumdock export did not yield scores.tsv')
                scores_detail = _parse_scores_tsv_text(exported_scores[tid], best_score, tid, dof=dof)
                if scores_detail['modes_in_scores_tsv'] != modes_written:
                    raise ValueError(f'task {tid!r}: exported scores.tsv row count mismatch')
        elif layout == 'result-db-pyarrow':
            if tid not in parquet_rows:
                raise ValueError(f'task {tid!r}: failed task missing from results.parquet')
            prow = parquet_rows[tid]
            if (prow.get('status') != status
                    or (prow.get('failure_kind') or '') != failure_kind
                    or not _is_exact_int(prow.get('modes_written'))
                    or prow['modes_written'] != modes_written
                    or not _is_exact_int(prow.get('total_evaluations'))
                    or prow['total_evaluations'] != total_evals
                    or prow.get('best_score') is not None):
                raise ValueError(f'task {tid!r}: results.parquet failed task disagrees with batch_summary.tsv')

        rows_by_id[tid] = dict(row, scores_detail=scores_detail)

    if layout == 'result-db-pyarrow' and set(parquet_rows) != set(rows_by_id):
        raise ValueError('results.parquet task_id set disagrees with batch_summary.tsv')

    meta = dict(
        result_source_layout=layout,
        batch_summary_sha256=summary_sha,
        result_db_sha256=result_db_sha,
    )
    return rows_by_id, meta


def aggregate(
    receipt_path: Path,
    screen_dir: Path,
    *,
    allow_failed: bool = False,
    binary: str | None = None,
    export_timeout: int = 120,
) -> dict:
    """Join receipt lineage with screen outputs; group by parent_id -> chemical_state."""
    receipt, receipt_sha = load_state_library_receipt(receipt_path)
    summary_by_id, screen_meta = load_screen_summary(screen_dir, binary=binary, export_timeout=export_timeout)

    records = receipt['records']
    expected_ids = {r['task_id'] for r in records}
    observed_ids = set(summary_by_id)

    missing = sorted(expected_ids - observed_ids)
    if missing:
        raise ValueError(f'missing task_ids in batch_summary.tsv ({len(missing)}): {missing[:10]}')
    unexpected = sorted(observed_ids - expected_ids)
    if unexpected:
        raise ValueError(f'unexpected task_ids in batch_summary.tsv ({len(unexpected)}): {unexpected[:10]}')

    failed_ids = [r['task_id'] for r in records if summary_by_id[r['task_id']]['status'] != 'completed']
    if failed_ids and not allow_failed:
        preview = ', '.join(
            f"{tid} ({summary_by_id[tid]['status']}/{summary_by_id[tid]['failure_kind']})"
            for tid in failed_ids[:5]
        )
        raise ValueError(
            f'{len(failed_ids)} of {len(records)} tasks did not complete: {preview} '
            '(pass --allow-failed to audit partial results with explicit denominators)'
        )

    parents_map = OrderedDict()
    for rec in records:
        pid = rec['parent_id']
        if pid not in parents_map:
            parents_map[pid] = dict(
                parent_id=pid,
                source_smiles=rec['source_smiles'],
                states=OrderedDict(),
            )
        st_key = (rec['isomeric_smiles'], int(rec['formal_charge']), bool(rec['tautomer']))
        p_states = parents_map[pid]['states']
        if st_key not in p_states:
            p_states[st_key] = dict(
                isomeric_smiles=rec['isomeric_smiles'],
                formal_charge=int(rec['formal_charge']),
                tautomer=bool(rec['tautomer']),
                isomer_index=int(rec['isomer_index']),
                state_index=int(rec['state_index']),
                conformers=[],
            )
        srow = summary_by_id[rec['task_id']]
        detail = srow['scores_detail']
        p_states[st_key]['conformers'].append(dict(
            task_id=rec['task_id'],
            row=int(rec['row']),
            conformer_index=int(rec['conformer_index']),
            seed=int(rec['seed']),
            input_sha256=rec.get('input_sha256'),
            status=srow['status'],
            failure_kind=srow['failure_kind'],
            reported_score=srow['best_reported_score'],
            modes_written=srow['modes_written'],
            total_evaluations=srow['total_evaluations'],
            grid_cache=srow['grid_cache'],
            total_ms=srow['total_ms'],
            message=srow['message'],
            intermolecular=None if detail is None else detail['intermolecular'],
            intramolecular=None if detail is None else detail['intramolecular'],
            box_penalty=None if detail is None else detail['box_penalty'],
            feasible=None if detail is None else detail['feasible'],
        ))

    parents_out = []
    total_states = 0
    for pid, pinfo in parents_map.items():
        state_entries = []
        p_total = 0
        p_completed = 0
        p_failed = 0
        p_failed_ids = []
        for st in pinfo['states'].values():
            confs = st['conformers']
            completed = [c for c in confs if c['status'] == 'completed']
            failed = [c for c in confs if c['status'] != 'completed']
            p_total += len(confs)
            p_completed += len(completed)
            p_failed += len(failed)
            p_failed_ids.extend(c['task_id'] for c in failed)

            best_conf = None
            if completed:
                best_conf = min(completed, key=lambda c: (c['reported_score'], c['row']))

            state_entries.append(dict(
                isomeric_smiles=st['isomeric_smiles'],
                formal_charge=st['formal_charge'],
                tautomer=st['tautomer'],
                isomer_index=st['isomer_index'],
                state_index=st['state_index'],
                conformers_total=len(confs),
                conformers_completed=len(completed),
                conformers_failed=len(failed),
                best_reported_score=None if best_conf is None else best_conf['reported_score'],
                best_task_id=None if best_conf is None else best_conf['task_id'],
                best_row=None if best_conf is None else best_conf['row'],
                best_conformer_index=None if best_conf is None else best_conf['conformer_index'],
                best_intermolecular=None if best_conf is None else best_conf['intermolecular'],
                best_intramolecular=None if best_conf is None else best_conf['intramolecular'],
                best_box_penalty=None if best_conf is None else best_conf['box_penalty'],
                best_feasible=None if best_conf is None else best_conf['feasible'],
                conformers=confs,
            ))

        state_entries.sort(
            key=lambda s: (
                s['best_reported_score'] is None,
                math.inf if s['best_reported_score'] is None else s['best_reported_score'],
                s['isomeric_smiles'],
            )
        )
        for rank_idx, st in enumerate(state_entries, 1):
            st['state_rank_in_parent'] = rank_idx
            st['is_top_state_in_parent'] = (rank_idx == 1 and st['best_reported_score'] is not None)

        top = state_entries[0] if state_entries and state_entries[0]['best_reported_score'] is not None else None
        total_states += len(state_entries)
        parents_out.append(dict(
            parent_id=pid,
            source_smiles=pinfo['source_smiles'],
            tasks_total=p_total,
            tasks_completed=p_completed,
            tasks_failed=p_failed,
            failed_task_ids=p_failed_ids,
            states_total=len(state_entries),
            states_completed=sum(1 for s in state_entries if s['best_reported_score'] is not None),
            top_state=None if top is None else dict(
                isomeric_smiles=top['isomeric_smiles'],
                formal_charge=top['formal_charge'],
                tautomer=top['tautomer'],
                best_reported_score=top['best_reported_score'],
                best_task_id=top['best_task_id'],
                best_row=top['best_row'],
                best_conformer_index=top['best_conformer_index'],
            ),
            states=state_entries,
        ))

    return dict(
        schema=SCHEMA,
        scientific_notice=SCIENTIFIC_NOTICE,
        allow_failed=bool(allow_failed),
        receipt_sha256=receipt_sha,
        result_source_layout=screen_meta['result_source_layout'],
        batch_summary_sha256=screen_meta['batch_summary_sha256'],
        result_db_sha256=screen_meta['result_db_sha256'],
        source=receipt.get('source'),
        counts=dict(
            parents_total=len(parents_out),
            states_total=total_states,
            tasks_total=len(records),
            tasks_completed=len(records) - len(failed_ids),
            tasks_failed=len(failed_ids),
        ),
        failed_task_ids=failed_ids,
        parents=parents_out,
    )


def format_aggregated_tsv(report: dict) -> str:
    """Render one TSV row per (parent_id, chemical_state), ordered by parent best score."""
    ordered_parents = sorted(
        report['parents'],
        key=lambda p: (
            p['top_state'] is None,
            math.inf if p['top_state'] is None else p['top_state']['best_reported_score'],
            p['parent_id'],
        ),
    )
    lines = ['\t'.join(TSV_COLUMNS)]
    for parent in ordered_parents:
        for st in parent['states']:
            score = 'NA' if st['best_reported_score'] is None else f"{st['best_reported_score']:.6f}"
            row = [
                parent['parent_id'],
                st['isomeric_smiles'],
                str(st['formal_charge']),
                str(st['tautomer']).lower(),
                str(st['state_rank_in_parent']),
                str(st['is_top_state_in_parent']).lower(),
                score,
                '' if st['best_task_id'] is None else st['best_task_id'],
                '' if st['best_row'] is None else str(st['best_row']),
                '' if st['best_conformer_index'] is None else str(st['best_conformer_index']),
                str(st['conformers_completed']),
                str(st['conformers_total']),
                str(st['conformers_failed']),
                str(parent['tasks_completed']),
                str(parent['tasks_total']),
                str(parent['tasks_failed']),
            ]
            lines.append('\t'.join(row))
    return '\n'.join(lines) + '\n'


def write_sqlite(report: dict, db_path: Path) -> None:
    """Write normalized, indexed SQLite database with strict foreign-key verification."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute('PRAGMA foreign_keys = ON')
        conn.executescript(
            """
            CREATE TABLE metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE parents (
                parent_id TEXT PRIMARY KEY,
                source_smiles TEXT NOT NULL,
                tasks_total INTEGER NOT NULL,
                tasks_completed INTEGER NOT NULL,
                tasks_failed INTEGER NOT NULL,
                states_total INTEGER NOT NULL,
                states_completed INTEGER NOT NULL,
                top_isomeric_smiles TEXT,
                top_formal_charge INTEGER,
                top_tautomer INTEGER,
                top_reported_score REAL,
                top_task_id TEXT,
                top_row INTEGER,
                top_conformer_index INTEGER
            );

            CREATE TABLE chemical_states (
                state_pk INTEGER PRIMARY KEY AUTOINCREMENT,
                parent_id TEXT NOT NULL REFERENCES parents(parent_id),
                state_index INTEGER NOT NULL,
                isomer_index INTEGER NOT NULL,
                isomeric_smiles TEXT NOT NULL,
                formal_charge INTEGER NOT NULL,
                tautomer INTEGER NOT NULL,
                state_rank_in_parent INTEGER NOT NULL,
                is_top_state_in_parent INTEGER NOT NULL,
                conformers_total INTEGER NOT NULL,
                conformers_completed INTEGER NOT NULL,
                conformers_failed INTEGER NOT NULL,
                best_score REAL,
                best_task_id TEXT,
                best_row INTEGER,
                best_conformer_index INTEGER,
                best_intermolecular REAL,
                best_intramolecular REAL,
                best_box_penalty REAL,
                best_feasible INTEGER,
                UNIQUE(parent_id, isomeric_smiles, formal_charge, tautomer)
            );

            CREATE TABLE conformers (
                task_id TEXT PRIMARY KEY,
                state_pk INTEGER NOT NULL REFERENCES chemical_states(state_pk),
                parent_id TEXT NOT NULL REFERENCES parents(parent_id),
                row_index INTEGER NOT NULL UNIQUE,
                conformer_index INTEGER NOT NULL,
                seed INTEGER NOT NULL,
                input_sha256 TEXT
            );

            CREATE TABLE screen_tasks (
                task_id TEXT PRIMARY KEY REFERENCES conformers(task_id),
                status TEXT NOT NULL,
                failure_kind TEXT NOT NULL,
                best_score REAL,
                modes_written INTEGER NOT NULL,
                total_evaluations INTEGER NOT NULL,
                grid_cache TEXT NOT NULL,
                total_ms REAL NOT NULL,
                intermolecular REAL,
                intramolecular REAL,
                box_penalty REAL,
                feasible INTEGER,
                message TEXT NOT NULL
            );

            CREATE INDEX idx_chemical_states_parent_id ON chemical_states(parent_id);
            CREATE INDEX idx_chemical_states_isomeric_smiles ON chemical_states(isomeric_smiles);
            CREATE INDEX idx_chemical_states_best_score ON chemical_states(best_score);
            CREATE INDEX idx_conformers_parent_id ON conformers(parent_id);
            CREATE INDEX idx_conformers_state_pk ON conformers(state_pk);
            CREATE INDEX idx_screen_tasks_best_score ON screen_tasks(best_score);
            CREATE INDEX idx_screen_tasks_status ON screen_tasks(status);
            """
        )

        meta_rows = [
            ('schema', report['schema']),
            ('scientific_notice', report['scientific_notice']),
            ('allow_failed', str(report['allow_failed']).lower()),
            ('receipt_sha256', report['receipt_sha256']),
            ('result_source_layout', report['result_source_layout']),
            ('batch_summary_sha256', report['batch_summary_sha256']),
            ('result_db_sha256', report['result_db_sha256'] or ''),
            ('counts_json', json.dumps(report['counts'], sort_keys=True)),
        ]
        conn.executemany('INSERT INTO metadata(key, value) VALUES (?, ?)', meta_rows)

        for parent in report['parents']:
            top = parent['top_state']
            conn.execute(
                """
                INSERT INTO parents (
                    parent_id, source_smiles, tasks_total, tasks_completed, tasks_failed,
                    states_total, states_completed, top_isomeric_smiles, top_formal_charge,
                    top_tautomer, top_reported_score, top_task_id, top_row, top_conformer_index
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    parent['parent_id'],
                    parent['source_smiles'],
                    parent['tasks_total'],
                    parent['tasks_completed'],
                    parent['tasks_failed'],
                    parent['states_total'],
                    parent['states_completed'],
                    None if top is None else top['isomeric_smiles'],
                    None if top is None else top['formal_charge'],
                    None if top is None else int(top['tautomer']),
                    None if top is None else top['best_reported_score'],
                    None if top is None else top['best_task_id'],
                    None if top is None else top['best_row'],
                    None if top is None else top['best_conformer_index'],
                ),
            )
            for st in parent['states']:
                cur = conn.execute(
                    """
                    INSERT INTO chemical_states (
                        parent_id, state_index, isomer_index, isomeric_smiles, formal_charge,
                        tautomer, state_rank_in_parent, is_top_state_in_parent,
                        conformers_total, conformers_completed, conformers_failed,
                        best_score, best_task_id, best_row, best_conformer_index,
                        best_intermolecular, best_intramolecular, best_box_penalty, best_feasible
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        parent['parent_id'],
                        st['state_index'],
                        st['isomer_index'],
                        st['isomeric_smiles'],
                        st['formal_charge'],
                        int(st['tautomer']),
                        st['state_rank_in_parent'],
                        int(st['is_top_state_in_parent']),
                        st['conformers_total'],
                        st['conformers_completed'],
                        st['conformers_failed'],
                        st['best_reported_score'],
                        st['best_task_id'],
                        st['best_row'],
                        st['best_conformer_index'],
                        st['best_intermolecular'],
                        st['best_intramolecular'],
                        st['best_box_penalty'],
                        None if st['best_feasible'] is None else int(st['best_feasible']),
                    ),
                )
                state_pk = cur.lastrowid
                for conf in st['conformers']:
                    conn.execute(
                        """
                        INSERT INTO conformers (
                            task_id, state_pk, parent_id, row_index, conformer_index, seed, input_sha256
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            conf['task_id'],
                            state_pk,
                            parent['parent_id'],
                            conf['row'],
                            conf['conformer_index'],
                            conf['seed'],
                            conf.get('input_sha256'),
                        ),
                    )
                    conn.execute(
                        """
                        INSERT INTO screen_tasks (
                            task_id, status, failure_kind, best_score, modes_written,
                            total_evaluations, grid_cache, total_ms,
                            intermolecular, intramolecular, box_penalty, feasible, message
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            conf['task_id'],
                            conf['status'],
                            conf['failure_kind'],
                            conf['reported_score'],
                            conf['modes_written'],
                            conf['total_evaluations'],
                            conf['grid_cache'],
                            conf['total_ms'],
                            conf['intermolecular'],
                            conf['intramolecular'],
                            conf['box_penalty'],
                            None if conf['feasible'] is None else int(conf['feasible']),
                            conf['message'],
                        ),
                    )

        fk_errors = conn.execute('PRAGMA foreign_key_check').fetchall()
        if fk_errors:
            raise ValueError(f'SQLite foreign key check failed: {fk_errors[:5]}')
        integrity = conn.execute('PRAGMA integrity_check').fetchone()
        if not integrity or integrity[0] != 'ok':
            raise ValueError(f'SQLite integrity check failed: {integrity!r}')
        conn.commit()
    finally:
        conn.close()


def write_aggregated(report: dict, out_path: Path) -> Path:
    """Atomically publish `aggregated.json`, `aggregated.tsv`, and `aggregated.sqlite`."""
    out = pi.resolve_output_path(out_path)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.fdprep-aggregate-') as tmp:
        stage = Path(tmp) / 'output'
        stage.mkdir()
        (stage / 'aggregated.json').write_text(
            json.dumps(report, indent=2, allow_nan=False) + '\n',
            encoding='utf-8',
        )
        (stage / 'aggregated.tsv').write_text(format_aggregated_tsv(report), encoding='utf-8')
        write_sqlite(report, stage / 'aggregated.sqlite')
        pi.publish_directory(stage, out)
    return out


def _arguments(argv):
    parser = argparse.ArgumentParser(
        prog='fdprep aggregate',
        description='Aggregate ferrumdock screen results by parent_id and chemical state',
    )
    parser.add_argument('receipt', type=Path, help='state-library-receipt.json or state-library directory')
    parser.add_argument('--screen-dir', required=True, type=Path, help='completed ferrumdock screen output directory')
    parser.add_argument('-o', '--out', required=True,
                        help='new output directory for aggregated.json, aggregated.tsv, and aggregated.sqlite')
    parser.add_argument('--binary', default=shutil.which('ferrumdock'),
                        help='native exporter (required for DOF result databases)')
    parser.add_argument('--export-timeout', type=int, default=120)
    parser.add_argument('--allow-failed', action='store_true',
                        help='explicitly allow failed screen tasks while retaining them in all denominators')
    return parser.parse_args(argv)


def run(args):
    report = aggregate(
        args.receipt,
        args.screen_dir,
        allow_failed=args.allow_failed,
        binary=getattr(args, 'binary', None),
        export_timeout=args.export_timeout,
    )
    return write_aggregated(report, args.out)


def main(argv=None):
    args = _arguments(sys.argv[1:] if argv is None else argv)
    try:
        print(run(args))
    except Exception as exc:
        print(f'fdprep aggregate: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
