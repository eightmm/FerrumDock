"""Multi-ligand stereoisomer, tautomer, and 3D conformer state-library builder.

Expands a multi-record .smi or .sdf source using fdprep_states primitives
(unassigned R/S & E/Z stereo only, same-charge tautomers only, ETKDGv3 3D
conformers), optionally deduplicates redundant heavy-atom conformers within
each (parent_id, chemical_state) using proper-rotation Kabsch RMSD, packs all
accepted rows into a single verified native `prepared-library`, writes full
chemical lineage to `state-library-receipt.json`, and optionally emits a
ready-to-run `screen-manifest.json` for simultaneous shared-grid docking.

Exploratory only: no pKa/pH prediction, no thermodynamic tautomer or
stereoisomer population inference, and no silent dropping of invalid records.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import meeko_offline as pi
import fdprep_library as lib
import fdprep_relax as relax
import fdprep_diversity as diversity
import fdprep_states as states

SCHEMA = 'fdprep-state-library-v1'
POLICY = 'fail-closed'
RECEIPT_NAME = 'state-library-receipt.json'
MANIFEST_NAME = 'screen-manifest.json'
MANIFEST_SCHEMA = 'fd-screen-manifest-v1'
LIBRARY_FILES = lib.LIBRARY_FILES

MAX_PARENTS = 10_000
MAX_SOURCE_BYTES = 64 * 1024 * 1024  # This command materializes parent records.
MAX_ATTEMPTS_PER_PARENT = 128
MAX_TOTAL_ROWS = lib.MAX_RECORDS
# Q33: three Panel v2 ligands required 288–384 graph permutations.
# Bound the quadratic-in-conformers Kabsch work; never use a truncated set.
MAX_AUTOMORPHISMS = 512
DEFAULT_CONFORMER_RMSD = 0.5

PARENT_ID_RE = re.compile(r'^[A-Za-z0-9._-]{1,48}$')
TASK_ID_RE = re.compile(r'^[A-Za-z0-9._-]{1,64}$')

SCIENTIFIC_SCOPE = (
    'Exploratory state enumeration only. Expands only unassigned tetrahedral R/S '
    'and double-bond E/Z sites and same-charge tautomers. No pKa/pH assignment, '
    'no thermodynamic stereoisomer/tautomer populations, and no affinity calibration.'
)


def _validate_parent_id(parent_id, context):
    if parent_id in ('.', '..') or not PARENT_ID_RE.fullmatch(parent_id):
        raise ValueError(
            f'{context}: invalid parent_id {parent_id!r} '
            '(must be 1-48 characters of [A-Za-z0-9._-] and not "." or "..")'
        )
    return parent_id


def make_task_id(parent_id, state_index, conformer_index):
    """Build a deterministic, screen-valid task_id from parent/state/conformer indices."""
    _validate_parent_id(parent_id, 'task_id')
    if state_index < 0 or conformer_index < 0:
        raise ValueError('state_index and conformer_index must be non-negative')
    tid = f'{parent_id}__s{state_index:03d}_c{conformer_index:02d}'
    if tid in ('.', '..') or not TASK_ID_RE.fullmatch(tid):
        raise ValueError(f'invalid generated task_id {tid!r}')
    return tid


def parse_smiles_stream(data: bytes) -> list[dict]:
    """Parse multi-record .smi supporting untitled `SMILES` and titled `SMILES<ws>ID`."""
    try:
        text = data.decode('ascii')
    except UnicodeDecodeError as exc:
        raise ValueError('SMILES input must be ASCII') from exc
    records = []
    seen_ids = set()
    ordinal = 0
    for lineno, raw_line in enumerate(text.splitlines(), 1):
        if len(raw_line.encode('ascii')) > lib.MAX_SMILES_LINE_BYTES:
            raise ValueError(f'line {lineno}: exceeds {lib.MAX_SMILES_LINE_BYTES} bytes')
        if any(ord(ch) < 32 and ch != '\t' for ch in raw_line):
            raise ValueError(f'line {lineno}: control character in SMILES input')
        stripped = raw_line.strip()
        if not stripped:
            continue
        ordinal += 1
        if ordinal > MAX_PARENTS:
            raise ValueError(f'line {lineno}: source exceeds {MAX_PARENTS} parent records')
        parts = stripped.split()
        if len(parts) == 1:
            raw_smiles = parts[0]
            parent_id = f'mol-{ordinal:06d}'
        elif len(parts) == 2:
            raw_smiles, parent_id = parts[0], parts[1]
            _validate_parent_id(parent_id, f'record {ordinal} (line {lineno})')
        else:
            raise ValueError(
                f'record {ordinal} (line {lineno}): expected SMILES or "SMILES ID", got {len(parts)} fields'
            )
        if parent_id in seen_ids:
            raise ValueError(f'record {ordinal} (line {lineno}): duplicate parent_id {parent_id!r}')
        seen_ids.add(parent_id)
        smi_bytes = (raw_smiles + '\n').encode('ascii')
        records.append(dict(
            record=ordinal,
            source_line=lineno,
            parent_id=parent_id,
            raw_smiles=raw_smiles,
            raw_bytes=smi_bytes,
            input_sha256=pi.sha256(smi_bytes),
        ))
    if not records:
        raise ValueError('no SMILES records in input')
    return records


def parse_sdf_stream(data: bytes) -> list[dict]:
    """Parse multi-record .sdf with fail-closed parent_id extraction from title line."""
    import io
    digest = hashlib.sha256()
    records = []
    seen_ids = set()
    for ordinal, (start_line, rec_bytes) in enumerate(lib._sdf_records(io.BytesIO(data), digest), 1):
        if ordinal > MAX_PARENTS:
            raise ValueError(f'record {ordinal}: source exceeds {MAX_PARENTS} parent records')
        first_line = rec_bytes.splitlines()[0].decode('ascii', errors='strict').strip() if rec_bytes else ''
        if first_line:
            parent_id = _validate_parent_id(first_line, f'record {ordinal} (line {start_line})')
        else:
            parent_id = f'mol-{ordinal:06d}'
        if parent_id in seen_ids:
            raise ValueError(f'record {ordinal} (line {start_line}): duplicate parent_id {parent_id!r}')
        seen_ids.add(parent_id)
        records.append(dict(
            record=ordinal,
            source_line=start_line,
            parent_id=parent_id,
            raw_smiles=None,
            raw_bytes=rec_bytes,
            input_sha256=pi.sha256(rec_bytes),
        ))
    if not records:
        raise ValueError('no SDF records in input')
    return records


def _jacobi_max_eigenvalue_4x4(mat):
    """Exact largest eigenvalue of a symmetric 4x4 matrix via cyclic Jacobi rotations."""
    a = [row[:] for row in mat]
    for _ in range(50):
        off = 0.0
        for p in range(4):
            for q in range(p + 1, 4):
                off = max(off, abs(a[p][q]))
        if off < 1e-14:
            break
        for p in range(4):
            for q in range(p + 1, 4):
                apq = a[p][q]
                if abs(apq) < 1e-15:
                    continue
                tau = (a[q][q] - a[p][p]) / (2.0 * apq)
                t = math.copysign(1.0 / (abs(tau) + math.hypot(1.0, tau)), tau) if tau != 0.0 else 1.0
                c = 1.0 / math.hypot(1.0, t)
                s = t * c
                app = a[p][p] - t * apq
                aqq = a[q][q] + t * apq
                a[p][p] = app
                a[q][q] = aqq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for r in range(4):
                    if r == p or r == q:
                        continue
                    arp, arq = a[r][p], a[r][q]
                    a[r][p] = a[p][r] = c * arp - s * arq
                    a[r][q] = a[q][r] = s * arp + c * arq
    return max(a[i][i] for i in range(4))


def kabsch_rmsd(coords_a, coords_b) -> float:
    """Exact proper-rotation (det R = +1) Kabsch RMSD in angstroms (Horn 1987).

    Pure Python with zero third-party dependencies. Never allows improper
    reflections so enantiomers cannot collapse.
    """
    n = len(coords_a)
    if n == 0 or n != len(coords_b):
        raise ValueError('kabsch_rmsd requires non-empty equal-length coordinate sequences')
    if n == 1:
        return 0.0
    ca = [sum(p[k] for p in coords_a) / n for k in range(3)]
    cb = [sum(p[k] for p in coords_b) / n for k in range(3)]
    pa = [(p[0] - ca[0], p[1] - ca[1], p[2] - ca[2]) for p in coords_a]
    pb = [(p[0] - cb[0], p[1] - cb[1], p[2] - cb[2]) for p in coords_b]

    norm_sq = sum(x * x + y * y + z * z for x, y, z in pa) + sum(x * x + y * y + z * z for x, y, z in pb)
    sxx = sum(a[0] * b[0] for a, b in zip(pa, pb))
    sxy = sum(a[0] * b[1] for a, b in zip(pa, pb))
    sxz = sum(a[0] * b[2] for a, b in zip(pa, pb))
    syx = sum(a[1] * b[0] for a, b in zip(pa, pb))
    syy = sum(a[1] * b[1] for a, b in zip(pa, pb))
    syz = sum(a[1] * b[2] for a, b in zip(pa, pb))
    szx = sum(a[2] * b[0] for a, b in zip(pa, pb))
    szy = sum(a[2] * b[1] for a, b in zip(pa, pb))
    szz = sum(a[2] * b[2] for a, b in zip(pa, pb))

    # Horn (1987) symmetric 4x4 key matrix N for proper rotations.
    nmat = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ]
    lam_max = _jacobi_max_eigenvalue_4x4(nmat)
    msd = max(0.0, (norm_sq - 2.0 * lam_max) / n)
    return math.sqrt(msd)


def symmetry_rmsd(coords_a, coords_b, automorphisms=None) -> float:
    """Minimum proper-rotation Kabsch RMSD across optional heavy-atom automorphisms."""
    if not automorphisms:
        return kabsch_rmsd(coords_a, coords_b)
    best = math.inf
    for perm in automorphisms:
        permuted_b = [coords_b[i] for i in perm]
        d = kabsch_rmsd(coords_a, permuted_b)
        if d < best:
            best = d
    return best


def deduplicate_conformers(candidates, threshold_rmsd: float, automorphisms=None):
    """Deterministically filter redundant conformers within one chemical state.

    Each candidate is a tuple `(item_id, heavy_coords, payload)`.
    Returns `(kept_list, deduplicated_list)` preserving deterministic order.
    """
    if not math.isfinite(threshold_rmsd) or threshold_rmsd < 0.0:
        raise ValueError(f'conformer_rmsd must be finite and >= 0.0, got {threshold_rmsd!r}')
    if threshold_rmsd == 0.0:
        return list(candidates), []
    kept = []
    deduped = []
    for item_id, coords, payload in candidates:
        nearest_id = None
        nearest_rmsd = math.inf
        for kept_id, kept_coords, _ in kept:
            rmsd = symmetry_rmsd(coords, kept_coords, automorphisms=automorphisms)
            if rmsd < nearest_rmsd:
                nearest_rmsd = rmsd
                nearest_id = kept_id
        if nearest_id is not None and nearest_rmsd < threshold_rmsd:
            deduped.append(dict(
                item_id=item_id,
                duplicate_of=nearest_id,
                min_rmsd_A=round(nearest_rmsd, 6),
                payload=payload,
            ))
        else:
            kept.append((item_id, coords, payload))
    return kept, deduped


def build_screen_manifest(records, receptor_path, box_json_path, *, seed=None) -> dict:
    """Build a native `fd-screen-manifest-v1` document referencing `ligand_row`."""
    if not records:
        raise ValueError('cannot build screen manifest with zero rows')
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool) or seed < 0):
        raise ValueError('screen seed must be a non-negative integer')
    tasks = []
    seen = set()
    for rec in records:
        tid = rec['task_id']
        if tid in seen or tid in ('.', '..') or not TASK_ID_RE.fullmatch(tid):
            raise ValueError(f'invalid or duplicate task_id in screen manifest: {tid!r}')
        seen.add(tid)
        entry = {
            'task_id': tid,
            'receptor': str(receptor_path),
            'ligand_row': int(rec['row']),
            'box_json': str(box_json_path),
        }
        if seed is not None:
            entry['seed'] = int(seed)
        tasks.append(entry)
    return {
        'schema_version': MANIFEST_SCHEMA,
        'tasks': tasks,
    }


def _heavy_coords_from_sdf_block(block: bytes) -> list[tuple[float, float, float]]:
    Chem = pi.Chem
    mol = Chem.MolFromMolBlock(block.decode('ascii'), removeHs=False, strictParsing=True)
    if mol is None or mol.GetNumConformers() != 1:
        raise ValueError('embedded SDF block lacks a valid 3D conformer')
    conf = mol.GetConformer()
    return [
        tuple(float(v) for v in conf.GetAtomPosition(a.GetIdx()))
        for a in mol.GetAtoms() if a.GetAtomicNum() != 1
    ]


def state_preserving_matches(query, target, matches):
    """Reject substructure matches exchanging different atom states.

    Plain RDKit molecule queries can match aromatic n onto [nH], even when
    chirality is enabled. Compare total H including explicit neighbours so
    equivalent H representations do not depend on the input file format.
    """
    def labels(mol):
        return [(a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge(),
                 a.GetNumRadicalElectrons(), a.GetIsAromatic(),
                 a.GetTotalNumHs(includeNeighbors=True)) for a in mol.GetAtoms()]

    src, dst = labels(query), labels(target)
    return tuple(m for m in matches if len(m) == len(src) and
                 all(src[i] == dst[j] for i, j in enumerate(m)))


def _heavy_automorphisms(mol) -> list[tuple[int, ...]]:
    Chem = pi.Chem
    # RemoveHs intentionally retains stereo-defining H (e.g. terminal imines).
    # Match with those neighbours present, but permute only the dense heavy
    # coordinate array emitted by _heavy_coords_from_sdf_block.
    graph = Chem.RemoveHs(mol)
    indices = [a.GetIdx() for a in graph.GetAtoms() if a.GetAtomicNum() != 1]
    dense = {idx: rank for rank, idx in enumerate(indices)}
    matches = graph.GetSubstructMatches(graph, uniquify=False, useChirality=True,
                                        maxMatches=MAX_AUTOMORPHISMS + 1)
    if len(matches) > MAX_AUTOMORPHISMS:
        raise ValueError('heavy-atom symmetry exceeds conformer deduplication cap; '
                         'use --conformer-rmsd 0 to keep all conformers')
    matches = state_preserving_matches(graph, graph, matches)
    if not indices or not matches:
        raise ValueError('cannot determine heavy-atom symmetry of chemical state')
    return list(dict.fromkeys(tuple(dense[match[i]] for i in indices) for match in matches))


def _selected_attempts(st, attempts, kept, perms, threshold, limit, unselected):
    pool = list(attempts)
    energies = [lineage['relaxation']['energy_after'] for lineage, _, _ in pool]
    coords = [xyz for _, _, xyz in pool]
    attempted = set()
    for i in diversity.select(st['mol'], energies, coords,
                              lambda a, b: symmetry_rmsd(a, b, perms), limit, threshold,
                              accepted=lambda i: bool(kept and kept[-1][0] == pool[i][0]['task_id'])):
        attempted.add(i)
        pool[i][0]['selection_rank'] = len(kept) + 1
        yield pool[i]
    floor = min(energies, default=math.inf)
    for i, (lineage, _, _) in enumerate(pool):
        if i not in attempted:
            reason = 'energy-window' if energies[i] > floor + diversity.WINDOW else 'diversity-or-limit'
            unselected.append(dict(lineage, reason=reason))


def build_state_library(
    source: Path,
    stage: Path,
    binary: str,
    ligand_fn,
    *,
    enumerate_stereo: bool = False,
    tautomers: bool = False,
    conformers: int = 1,
    seed: int = 42,
    conformer_rmsd: float = DEFAULT_CONFORMER_RMSD,
    conformer_relax: str = 'none',
    conformer_pool=None,
    receptor: Path | None = None,
    box_json: Path | None = None,
    screen_seed: int | None = None,
) -> dict:
    """Expand a multi-record .smi/.sdf into a verified native prepared-library + receipt."""
    source, stage = Path(source), Path(stage).resolve()
    fmt = source.suffix.lower().lstrip('.')
    if fmt not in ('smi', 'sdf'):
        raise ValueError(f'state-library source must be .smi or .sdf: {source}')
    if not source.is_file():
        raise ValueError(f'state-library source is not a regular file: {source}')
    if not stage.is_dir() or any(stage.iterdir()):
        raise ValueError(f'stage must be an empty directory: {stage}')
    if not 1 <= conformers <= 16:
        raise ValueError('conformers must be in 1..16')
    if not 0 <= seed <= 2147483647:
        raise ValueError('seed must be in 0..2147483647')
    if not math.isfinite(conformer_rmsd) or conformer_rmsd < 0.0:
        raise ValueError('conformer-rmsd must be finite and >= 0.0')
    if conformer_relax not in ('none', relax.METHOD):
        raise ValueError('conformer-relax must be none or mmff94s')
    if conformer_pool is not None and (conformer_relax != relax.METHOD or conformer_rmsd <= 0):
        raise ValueError('conformer-pool requires --conformer-relax mmff94s and positive conformer-rmsd')
    if (receptor is None) != (box_json is None):
        raise ValueError('provide both --receptor and --box-json to write screen-manifest.json')
    if receptor is not None:
        receptor = Path(receptor).resolve()
        box_json = Path(box_json).resolve()
        if not receptor.is_file():
            raise ValueError(f'receptor file does not exist: {receptor}')
        if not box_json.is_file():
            raise ValueError(f'box-json file does not exist: {box_json}')

    binary = shutil.which(str(binary))
    if not binary:
        raise ValueError('cannot find FerrumDock executable')
    with source.open('rb') as stream:
        raw_data = stream.read(MAX_SOURCE_BYTES + 1)
    if len(raw_data) > MAX_SOURCE_BYTES:
        raise ValueError(f'state-library source exceeds {MAX_SOURCE_BYTES} bytes; split the input')
    source_sha = pi.sha256(raw_data)
    parent_inputs = parse_smiles_stream(raw_data) if fmt == 'smi' else parse_sdf_stream(raw_data)
    del raw_data

    accepted_records = []
    parent_summaries = []
    all_deduplicated = []
    all_rejected = []
    unselected = []
    all_reviews = []
    attempts_total = 0
    states_total = 0

    with tempfile.TemporaryDirectory(prefix='.fdprep-state-lib-', dir=stage.parent) as scratch:
        work = Path(scratch)
        for p_rec in parent_inputs:
            pid = p_rec['parent_id']
            suffix = '.' + fmt
            try:
                orig_mol = states.source_molecule(p_rec['raw_bytes'], suffix)
                source_smiles = states.identity(orig_mol)
                source_charge = pi.Chem.GetFormalCharge(orig_mol)
                isomers = states.stereoisomers(orig_mol, enumerate_stereo)
            except Exception as exc:
                raise ValueError(
                    f"parent {pid!r} (record {p_rec['record']}, line {p_rec['source_line']}): {exc}"
                ) from exc

            chem_states = []
            seen_smiles = set()
            parent_reviews = []
            for iso_idx, isomer in enumerate(isomers):
                iso_smiles = states.identity(isomer)
                for candidate, reason in states.hypotheses(isomer, tautomers):
                    if reason:
                        rev = dict(parent_id=pid, isomer_index=iso_idx, reason=reason)
                        parent_reviews.append(rev)
                        all_reviews.append(rev)
                        continue
                    cand_smiles = states.identity(candidate)
                    if cand_smiles not in seen_smiles:
                        seen_smiles.add(cand_smiles)
                        chem_states.append(dict(
                            isomer_index=iso_idx,
                            mol=candidate,
                            isomeric_smiles=cand_smiles,
                            formal_charge=pi.Chem.GetFormalCharge(candidate),
                            tautomer=(cand_smiles != iso_smiles),
                        ))

            budgets = [diversity.budget(conformer_pool, conformers, st['mol']) for st in chem_states]
            if sum(budgets) > MAX_ATTEMPTS_PER_PARENT:
                raise ValueError(
                    f'parent {pid!r}: {sum(budgets)} conformer attempts exceed '
                    f'per-parent cap {MAX_ATTEMPTS_PER_PARENT}; reduce --conformers or --conformer-pool'
                )
            unselected_start = len(unselected)

            states_total += len(chem_states)
            p_prepared = 0
            p_dedup = 0
            rejected_start = len(all_rejected)

            for st_idx, st in enumerate(chem_states):
                automorphisms = (_heavy_automorphisms(st['mol'])
                                 if conformer_rmsd > 0 and budgets[st_idx] > 1 else None)
                kept_coords_for_state = []  # list of (task_id, heavy_coords)
                offset = sum(budgets[:st_idx])

                def generate(conf_idx):
                    attempt_seed = (seed + p_rec['record'] * 1009 + offset + conf_idx) % (1 << 31)
                    tid = make_task_id(pid, st_idx, conf_idx)
                    lineage = dict(
                        parent_id=pid, task_id=tid, isomer_index=st['isomer_index'],
                        state_index=st_idx, conformer_index=conf_idx, seed=attempt_seed,
                        isomeric_smiles=st['isomeric_smiles'], tautomer=st['tautomer'],
                    )
                    if conformer_relax == relax.METHOD:
                        lineage.update(relaxation=relax.attempt(), formal_charge=st['formal_charge'])
                    try:
                        if conformer_pool is None:
                            block = states.embed(st['mol'], attempt_seed)
                        else:
                            small, random = bool(conf_idx & 2), bool(conf_idx & 1)
                            lineage.update(embedding='srETKDGv3' if small else 'ETKDGv3', random_coords=random)
                            block = states.embed(st['mol'], attempt_seed, small_ring=small, random_coords=random)
                        if conformer_relax == relax.METHOD:
                            block = relax.relax(block, st['mol'], lineage['relaxation'])
                        heavy_coords = _heavy_coords_from_sdf_block(block)
                    except (ValueError, RuntimeError) as exc:
                        if conformer_relax == 'none' and not isinstance(exc, ValueError):
                            raise
                        if conformer_relax == relax.METHOD:
                            lineage['relaxation']['error'] = str(exc)
                        all_rejected.append(dict(lineage, reason=str(exc)))
                        return None
                    return lineage, block, heavy_coords

                attempts_total += budgets[st_idx]
                candidates = filter(None, map(generate, range(budgets[st_idx])))
                if conformer_pool is not None:
                    candidates = _selected_attempts(st, candidates, kept_coords_for_state, automorphisms,
                                                    conformer_rmsd, conformers, unselected)
                for lineage, block, heavy_coords in candidates:
                    tid, attempt_seed = lineage['task_id'], lineage['seed']
                    if conformer_pool is None and conformer_rmsd > 0.0 and kept_coords_for_state:
                        nearest_id, nearest_rmsd = None, math.inf
                        for kept_tid, kept_xyz in kept_coords_for_state:
                            d = symmetry_rmsd(heavy_coords, kept_xyz, automorphisms=automorphisms)
                            if d < nearest_rmsd:
                                nearest_rmsd = d
                                nearest_id = kept_tid
                        if nearest_id is not None and nearest_rmsd < conformer_rmsd:
                            p_dedup += 1
                            all_deduplicated.append(dict(
                                lineage,
                                duplicate_of=nearest_id,
                                min_rmsd_A=round(nearest_rmsd, 6),
                            ))
                            continue

                    folder = work / tid
                    folder.mkdir()
                    try:
                        prep_info = ligand_fn(block, 'sdf', folder, tid, seed=attempt_seed)
                        if (prep_info['isomeric_smiles'] != st['isomeric_smiles']
                                or prep_info['formal_charge'] != st['formal_charge']):
                            raise ValueError('ligand preparation changed chemical state or charge')
                        states.check_export(
                            block,
                            (folder / 'ligand.pdbqt').read_text(encoding='ascii'),
                            prep_info['rdkit_index_to_serial'],
                            st['isomeric_smiles'],
                        )
                        check = subprocess.run(
                            [str(binary), 'inspect-prepared', str(folder / 'ligand.fdmol')],
                            capture_output=True, text=True, timeout=60,
                        )
                        if check.returncode != 0:
                            raise ValueError('native rejection: ' + check.stderr.strip()[-500:])
                    except Exception as exc:
                        shutil.rmtree(folder, ignore_errors=True)
                        all_rejected.append(dict(lineage, reason=str(exc)))
                        continue

                    row_index = len(accepted_records)
                    if row_index >= MAX_TOTAL_ROWS:
                        raise ValueError(f'total prepared rows exceed native cap {MAX_TOTAL_ROWS}')
                    kept_coords_for_state.append((tid, heavy_coords))
                    p_prepared += 1
                    accepted_records.append(dict(
                        lineage,
                        row=row_index,
                        record=p_rec['record'],
                        source_line=p_rec['source_line'],
                        source_smiles=source_smiles,
                        formal_charge=st['formal_charge'],
                        input_sha256=pi.sha256(block),
                        preparation=prep_info,
                    ))

            if p_prepared == 0:
                first_reason = next(
                    (r['reason'] for r in all_rejected if r['parent_id'] == pid),
                    'no usable conformers produced',
                )
                raise ValueError(f'parent {pid!r}: zero prepared conformers ({first_reason})')

            parent_summaries.append(dict(
                parent_id=pid,
                record=p_rec['record'],
                source_line=p_rec['source_line'],
                source_smiles=source_smiles,
                formal_charge=source_charge,
                stereoisomers=len(isomers),
                states=len(chem_states),
                prepared_rows=p_prepared,
                deduplicated=p_dedup,
                rejected=len(all_rejected)-rejected_start,
                reviews=len(parent_reviews),
            ))
            if conformer_pool is not None:
                parent_summaries[-1].update(attempts_per_state=budgets, unselected=len(unselected)-unselected_start)

        if not accepted_records:
            raise ValueError('no prepared state-library rows produced')

        fdmol_list = work / 'fdmol-list.txt'
        packed = work / 'packed'
        fdmol_list.write_text(
            ''.join(f"{r['task_id']}/ligand.fdmol\n" for r in accepted_records),
            encoding='ascii',
        )
        lib._native(binary, 'build', '--fdmol-list', str(fdmol_list), '--out', str(packed))

        manifest_written = False
        try:
            for fname in LIBRARY_FILES:
                os.rename(packed / fname, stage / fname)
            verified = lib._native(binary, 'verify', str(stage))
            if verified.get('verified_rows') != str(len(accepted_records)):
                raise ValueError(
                    f"native verify reported {verified.get('verified_rows')} rows, "
                    f"expected {len(accepted_records)}"
                )

            files_digest = {fname: lib._file_sha256(stage / fname) for fname in LIBRARY_FILES}
            manifest_meta = None
            if receptor is not None and box_json is not None:
                manifest = build_screen_manifest(accepted_records, receptor, box_json, seed=screen_seed)
                manifest_path = stage / MANIFEST_NAME
                manifest_path.write_text(
                    json.dumps(manifest, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8',
                )
                manifest_written = True
                files_digest[MANIFEST_NAME] = lib._file_sha256(manifest_path)
                manifest_meta = dict(
                    file=MANIFEST_NAME,
                    schema_version=MANIFEST_SCHEMA,
                    receptor=str(receptor),
                    box_json=str(box_json),
                    task_count=len(accepted_records),
                    screen_seed=screen_seed,
                )

            receipt = dict(
                schema=SCHEMA,
                policy=POLICY,
                source=dict(
                    name=source.name,
                    format=fmt,
                    sha256=source_sha,
                    parent_count=len(parent_inputs),
                ),
                options=dict(
                    enumerate_stereo=bool(enumerate_stereo),
                    tautomers=bool(tautomers),
                    conformers=int(conformers),
                    seed=int(seed),
                    conformer_rmsd=float(conformer_rmsd),
                    method='ETKDGv3',
                ),
                counts=dict(
                    parents=len(parent_inputs),
                    states_total=states_total,
                    attempts_total=attempts_total,
                    prepared_rows=len(accepted_records),
                    deduplicated=len(all_deduplicated),
                    rejected=len(all_rejected),
                    reviews=len(all_reviews),
                ),
                rows_sha256=verified.get('rows_sha256'),
                files=files_digest,
                screen_manifest=manifest_meta,
                parents=parent_summaries,
                records=accepted_records,
                deduplicated=all_deduplicated,
                rejected=all_rejected,
                reviews=all_reviews,
                versions=dict(pi.PINNED),
                binary_sha256=lib._file_sha256(binary),
                scope=SCIENTIFIC_SCOPE,
            )
            if conformer_relax == relax.METHOD:
                receipt['options'].update(conformer_relax=conformer_relax, relaxation=relax.settings())
            if conformer_pool is not None:
                receipt['options'].update(conformer_pool=conformer_pool, selection=diversity.POLICY,
                                          method='ETKDGv3+srETKDGv3', energy_window_kcal_mol=diversity.WINDOW)
                receipt['counts']['unselected'] = len(unselected)
                receipt['unselected'] = unselected
            with open(stage / RECEIPT_NAME, 'x', encoding='utf-8') as stream:
                json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write('\n')
        except BaseException:
            to_clean = [*LIBRARY_FILES, RECEIPT_NAME]
            if manifest_written:
                to_clean.append(MANIFEST_NAME)
            for fname in to_clean:
                (stage / fname).unlink(missing_ok=True)
            raise
    return receipt


def _arguments(argv):
    parser = argparse.ArgumentParser(
        prog='fdprep state-library',
        description='Expand multi-ligand R/S, E/Z, tautomer, and 3D conformer states into a native prepared-library',
    )
    parser.add_argument('source', type=Path, help='multi-record .smi (SMILES or SMILES ID) or .sdf')
    parser.add_argument('-o', '--out', required=True, help='new output directory')
    parser.add_argument('--binary', default='ferrumdock', help='native ferrumdock executable')
    parser.add_argument('--enumerate-stereo', action='store_true', help='expand unassigned R/S and E/Z sites only')
    parser.add_argument('--tautomers', action='store_true', help='expand same-charge tautomers only (no pKa)')
    parser.add_argument('--conformers', type=int, default=1, help='attempts per state (1..16); with --conformer-pool, maximum exported per state')
    relax.add_argument(parser)
    diversity.add_argument(parser)
    parser.add_argument('--conformer-rmsd', type=float, default=DEFAULT_CONFORMER_RMSD,
                        help='heavy-atom Kabsch RMSD deduplication threshold in A within each state (0 disables)')
    parser.add_argument('--seed', type=int, default=42, help='base deterministic RNG seed')
    parser.add_argument('--receptor', type=Path, help='optional prepared receptor .fdmol for screen-manifest.json')
    parser.add_argument('--box-json', type=Path, help='optional search box JSON for screen-manifest.json')
    parser.add_argument('--screen-seed', type=int, help='optional fixed docking seed written into screen-manifest.json')
    return parser.parse_args(argv)


def run(args, ligand_fn=None):
    out = pi.resolve_output_path(args.out)
    binary = shutil.which(args.binary)
    if not binary:
        raise ValueError(f'cannot find FerrumDock executable: {args.binary}')
    if ligand_fn is None:
        import fdprep_cli as cli
        ligand_fn = cli.ligand
    pi.load_backend()
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.fdprep-state-lib-stage-') as tmp:
        stage = Path(tmp) / 'output'
        stage.mkdir()
        build_state_library(
            args.source,
            stage,
            binary,
            ligand_fn,
            enumerate_stereo=args.enumerate_stereo,
            tautomers=args.tautomers,
            conformers=args.conformers,
            seed=args.seed,
            conformer_rmsd=args.conformer_rmsd,
            conformer_relax=getattr(args, 'conformer_relax', 'none'),
            conformer_pool=getattr(args, 'conformer_pool', None),
            receptor=args.receptor,
            box_json=args.box_json,
            screen_seed=args.screen_seed,
        )
        pi.publish_directory(stage, out)
    return out


def main(argv=None):
    args = _arguments(sys.argv[1:] if argv is None else argv)
    try:
        print(run(args))
    except Exception as exc:
        print(f'fdprep state-library: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
