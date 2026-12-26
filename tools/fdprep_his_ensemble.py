"""Enumerate every tied neutral HID/HIE receptor preparation (offline, isolated).

Usage::

    python tools/fdprep_his_ensemble.py SOURCE.pdb -o NEWDIR [--jobs N] -- \
        --binary B --ccd DIR --repair-sidechains --repair-python PY ...

Everything after ``--`` is passed to ``fdprep receptor``; ``--histidine``,
``--his-ph`` and output options are rejected because this tool owns them.

Method: run the existing ``fdprep receptor`` code on the *original* source
with no pH resolver. Each Meeko "tied for fewest missing and excess H" error
names one histidine and its tied templates; that residue is pinned to its first
neutral state and the run repeated until preparation succeeds. The final
successful run is itself one branch (no duplicate heavy work); the remaining
HID/HIE combinations are then prepared. Charged (HIP) and ring-H overrides are
refused. The tool never ranks, scores or picks a branch and makes no claim
that any state is the true one. ``ensemble.json`` states this explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import sys

NEUTRAL = ('HID', 'HIE')
RING_H_NAMES = frozenset({'HD1', 'HE2', 'HND1', 'HNE2', 'HN1', 'HN2', '1HD', '2HE'})
KEEP_HEAVY = ('CB', 'CG', 'ND1', 'CD2', 'CE1', 'NE2')
HYDROGEN_TYPES = frozenset({'H', 'HD', 'HS'})
FORBIDDEN_ARGS = ('--histidine', '--his-ph', '-o', '--out')
TIE = re.compile(
    r"residue_key='(?P<key>[A-Za-z0-9]?:-?\d+[A-Za-z]?)'.*"
    r"tied for fewest missing and excess H: (?P<states>(?:HI[DEP] ?)+)", re.S)
KEY = re.compile(r'([A-Za-z0-9]?):(-?\d+)([A-Za-z]?)')
STATEMENT = ('All branches are equally supported tied templates. No score, pose or heuristic '
             'selected among them; no unique protonation state is claimed.')


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def key_order(key):
    chain, num, icode = KEY.fullmatch(key).groups()
    return (chain, int(num), icode)


def parse_tie(message):
    """Return (residue key, tied states) from a Meeko tie message, else None."""
    match = TIE.search(str(message))
    return (match['key'], tuple(match['states'].split())) if match else None


def record_key(line):
    return f'{line[21].strip()}:{int(line[22:26])}{line[26].strip()}'


def source_histidine(source: bytes, key):
    """Source atoms of generic HIS ``key``; reject absent residues and ring H."""
    atoms = {}
    for line in source.decode('ascii').splitlines():
        if line.startswith('ATOM  ') and line[17:20] == 'HIS' and record_key(line) == key:
            name = line[12:16].strip()
            if name in ('ND1', 'NE2') and line[78:80].strip():
                raise ValueError(f'{key} has an explicit ring charge')
            atoms[name] = line[30:54]
    if not atoms:
        raise ValueError(f'{key} is not a generic HIS ATOM residue in the source')
    if atoms.keys() & RING_H_NAMES:
        raise ValueError(f'{key} already carries ring hydrogens; refusing ring-H override')
    return atoms


def validate_arguments(extra):
    for arg in extra:
        if arg in FORBIDDEN_ARGS or arg.startswith(('--histidine=', '--his-ph=', '--out=')):
            raise ValueError(f'{arg} is managed by fdprep_his_ensemble')
        if arg in ('receptor', 'ligand', 'library'):
            raise ValueError('pass only receptor options after --')


def branch_name(assignment):
    return '_'.join(f'{key.replace(":", "")}-{state}' for key, state in sorted(
        assignment.items(), key=lambda item: key_order(item[0])))


def _argv(source, dest, extra, assignment):
    argv = ['receptor', str(source), '-o', str(dest), *extra]
    for key, state in sorted(assignment.items(), key=lambda item: key_order(item[0])):
        if state not in NEUTRAL:
            raise ValueError(f'refusing non-neutral histidine state {state} at {key}')
        argv += ['--histidine', f'{key}={state}']
    return argv


def default_run(argv):
    """In-process existing CLI; raises ValueError exactly as fdprep does."""
    tools = str(Path(__file__).resolve().parent)
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import fdprep_cli
    return fdprep_cli.run(fdprep_cli.arguments(argv))


def read_branch(folder: Path):
    """Receipt, heavy PDBQT records and per-residue hydrogen names."""
    receipt = json.loads((folder / 'receipt.json').read_text())
    heavy, hydrogens = [], {}
    for line in (folder / 'receptor.pdbqt').read_text().splitlines():
        if not line.startswith(('ATOM  ', 'HETATM')):
            continue
        kind = line[77:79].strip()
        if not kind:
            raise ValueError('PDBQT atom without type')
        name = line[12:16].strip()
        if kind in HYDROGEN_TYPES:
            hydrogens.setdefault(record_key(line), set()).add(name)
        else:
            heavy.append((line[12:54], name, record_key(line)))
    return receipt, heavy, hydrogens


def verify_branch(folder, assignment, source_sha, source_atoms, reference=None):
    receipt, heavy, hydrogens = read_branch(folder)
    problems = []
    if receipt.get('omitted_residues'):
        problems.append(f'omitted residues {receipt["omitted_residues"]}')
    if receipt.get('source_sha256') != source_sha:
        problems.append('source hash mismatch')
    if receipt.get('histidine_decisions'):
        problems.append('unexpected OpenMM pH decision')
    if sorted(receipt.get('histidine_overrides', [])) != sorted(f'{k}={s}' for k, s in assignment.items()):
        problems.append('override record mismatch')
    ring = {}
    for key, state in assignment.items():
        template = receipt.get('templates', {}).get(key)
        if template != state:
            problems.append(f'template at {key} is {template}, not {state}')
        names = hydrogens.get(key, set()) & {'HD1', 'HE2'}
        expected = 'HD1' if state == 'HID' else 'HE2'
        if names != {expected}:
            problems.append(f'{key} {state} carries {sorted(names)}, expected {expected}')
        ring[key] = sorted(names)
        for atom, coords in source_atoms[key].items():
            if atom in KEEP_HEAVY and not any(
                    n == atom and k == key and rec[18:] == coords for rec, n, k in heavy):
                problems.append(f'source coordinate of {key} {atom} not preserved')
    heavy_lines = [record for record, _, _ in heavy]
    if len(heavy_lines) != receipt.get('heavy_atoms'):
        problems.append('heavy-atom count mismatch')
    for ext in ('pdbqt', 'fdmol'):
        if sha256_bytes((folder / f'receptor.{ext}').read_bytes()) != receipt.get(f'{ext}_sha256'):
            problems.append(f'{ext} hash mismatch')
    if reference is not None and heavy_lines != reference:
        problems.append('heavy-atom records differ from the first branch')
    if problems:
        raise ValueError(f'{Path(folder).name}: ' + '; '.join(problems))
    return receipt, heavy_lines, ring


def _worker(argv):
    try:
        default_run(argv)
    except ValueError as exc:
        return str(exc)
    return None


def enumerate_ensemble(source, out, extra=(), runner=None, jobs=1, max_residues=4):
    """Prepare all neutral combinations into a new ``out``; returns the manifest."""
    source, out = Path(source), Path(out)
    if not 1 <= max_residues <= 4 or not 1 <= jobs <= 16:
        raise ValueError('expected --max-residues 1..4 and --jobs 1..16')
    extra = list(extra)
    validate_arguments(extra)
    data = source.read_bytes()
    if jobs > 1 and runner is not None:
        raise ValueError('--jobs requires the default in-process runner')
    out.mkdir(parents=True)  # must be new
    try:
        return _enumerate(source, out, data, sha256_bytes(data), extra,
                          runner or default_run, jobs, max_residues, runner is None)
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise


def _enumerate(source, out, data, source_sha, extra, run, jobs, max_residues, default):
    branches = out / 'branches'
    branches.mkdir()
    tied, charged, assignment = {}, {}, {}
    attempt = 0
    while True:
        dest = out / f'.discovery-{attempt}'
        try:
            run(_argv(source, dest, extra, assignment))
            break
        except ValueError as exc:
            found = parse_tie(exc)
            if found is None:
                raise
            key, states = found
            if key in assignment:
                raise ValueError(f'tie at {key} persisted despite an override') from exc
            neutral = tuple(s for s in NEUTRAL if s in states)
            if neutral != NEUTRAL:
                raise ValueError(f'{key} tie {states} is not a HID/HIE neutral tie') from exc
            source_histidine(data, key)
            if len(tied) >= max_residues:
                raise ValueError(f'more than {max_residues} tied histidines; refusing 2^n expansion') from exc
            tied[key] = neutral
            charged[key] = [s for s in states if s not in NEUTRAL]
            assignment[key] = NEUTRAL[0]
        attempt += 1
    if not tied:
        raise ValueError('source has no tied histidine; nothing to enumerate')
    keys = sorted(tied, key=key_order)
    source_atoms = {key: source_histidine(data, key) for key in keys}
    combos = [dict(zip(keys, states)) for states in itertools.product(NEUTRAL, repeat=len(keys))]
    names = [branch_name(c) for c in combos]
    if len(set(names)) != len(names):
        raise ValueError('branch name collision')
    if combos[0] != assignment:
        raise ValueError('internal: discovery run is not the first combination')
    os.replace(dest, branches / names[0])  # reuse the successful discovery run
    todo = [_argv(source, branches / n, extra, c) for c, n in zip(combos[1:], names[1:])]
    if default and jobs > 1:
        import concurrent.futures as cf
        with cf.ProcessPoolExecutor(jobs) as pool:
            failed = [e for e in pool.map(_worker, todo) if e]
        if failed:
            raise ValueError(f'branch preparation failed: {failed[0]}')
    else:
        for argv in todo:
            run(argv)
    results, reference = [], None
    for combo, name in zip(combos, names):
        receipt, heavy, ring = verify_branch(branches / name, combo, source_sha, source_atoms, reference)
        reference = heavy
        results.append(dict(
            name=name, states=combo, directory=f'branches/{name}', ring_hydrogen_names=ring,
            receptor_pdbqt_sha256=sha256_bytes((branches / name / 'receptor.pdbqt').read_bytes()),
            receptor_fdmol_sha256=receipt['fdmol_sha256'], heavy_atoms=receipt['heavy_atoms'],
            omitted_residues=receipt['omitted_residues']))
    for key in keys:
        if {r['states'][key] for r in results} != set(NEUTRAL):
            raise ValueError(f'{key} lacks both HID and HIE templates')
    manifest = dict(
        tool='fdprep_his_ensemble-v1', source=str(source), source_sha256=source_sha, passthrough=extra,
        tied_residues={k: list(tied[k]) for k in keys}, excluded_charged_states={k: charged[k] for k in keys},
        branch_count=len(results), invariant_heavy_atoms=len(reference), branches=results,
        selection=None, unique_state_claimed=False, statement=STATEMENT)
    (out / 'ensemble.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if '--' in argv:
        split = argv.index('--')
        argv, extra = argv[:split], argv[split + 1:]
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('source', type=Path)
    parser.add_argument('-o', '--out', required=True, type=Path, help='new output directory')
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--max-residues', type=int, default=4)
    args = parser.parse_args(argv)
    try:
        manifest = enumerate_ensemble(args.source, args.out, extra, jobs=args.jobs,
                                      max_residues=args.max_residues)
    except Exception as exc:
        print(f'fdprep_his_ensemble: {exc}', file=sys.stderr)
        return 1
    print(json.dumps({k: manifest[k] for k in ('tied_residues', 'branch_count')}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
