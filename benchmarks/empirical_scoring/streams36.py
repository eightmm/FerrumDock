"""Q36 research only. Run from the repo root under the GPU lock.

python benchmarks/empirical_scoring/streams36.py BINARY WORK OUT

OUT must be fresh. Only extra.json is measured on CUDA. all.json indexes the
combined archive, and all.seal.json wall time covers only the extra run.
"""
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase

from frozen24 import features, read, require, sha
from strain33 import check, graph, identity


BLOCKS = {'pilot1': (32, 24), 'rest1': (89, 62), 'pb1': (48, 36)}
PANEL = Path('benchmarks/panel_v2/manifest.json')
FLAGS = ('screen --backend cuda --device-ordinal 0 --policy-preset resident-wide@1 '
         '--scoring vina --exhaustiveness 256 --mc-steps 30 --local-evals 128 '
         '--num-modes 9 --max-inflight 5 --device-budget-mib 8192 --profile-stages '
         '--optimizer opt00 --ordered-pair-gradients --pose-ranking-pool 20 '
         '--pose-ranking empirical-core-v1 --dump-empirical-pool').split()
PRIOR = ((0,), (0, 1), (0, 2), (0, 3))
EXTRA = ((), (2, 3), (), (1, 2))


def tasks(prepared, streams):
    for target, meta in prepared.items():
        require(target.isascii() and target.replace('_', '').isalnum(), target)
        for seed in range(42, 47):
            for j, conformers in enumerate(streams):
                for c in conformers:
                    yield dict(task_id=f'{target}_s{seed}_r{j}_c{c}',
                               ligand=meta['selected'][c]['path'],
                               receptor=meta['receptor'], box_json=meta['box'],
                               seed=seed + 1000 * j)


def inputs(target, meta, panel_files):
    receptor, box = Path(meta['receptor']), Path(meta['box'])
    for key, path in [('receptor', receptor), ('box', box)]:
        digest = meta[key + '_sha'] if panel_files is None else panel_files[path.name]['sha256']
        require(sha(path) == digest, f'{target} {key} drift')
    mol = graph(meta['smiles'])
    expected = identity(mol)
    elements = [a.GetAtomicNum() for a in mol.GetAtoms()]
    selected = meta['selected']
    require(len(selected) == len({c['path'] for c in selected}) == 4
            and len({c['receipt']['pdbqt_sha256'] for c in selected}) == 4
            and len({c['receipt']['torsions'] for c in selected}) == 1
            and len(meta['source_serials']) == len(set(meta['source_serials'])) == len(elements), target)
    for conf in selected:
        ligand = Path(conf['path'])
        receipt = conf['receipt']
        require(sha(ligand) == receipt['fdmol_sha256']
                and sha(ligand.with_suffix('.pdbqt')) == receipt['pdbqt_sha256'],
                f'{target} ligand drift')
        require(receipt['isomeric_smiles'] == expected
                and receipt['formal_charge'] == Chem.GetFormalCharge(mol)
                and conf['serials'] == [receipt['rdkit_index_to_serial'][str(i)]
                                        for i in range(len(elements))]
                and len(set(conf['serials'])) == len(elements), f'{target} state or mapping')
    return dict(target=target, expected=expected, elements=elements, box=read(box),
                receptor=(sha(receptor), sha(receptor.with_suffix('.pdbqt'))))


def hashes(folder):
    return [sha(folder / name) for name in ('manifest.json', 'empirical_pool.json')]


def native(folder, manifest, pool, task, state, serials, rank=1):
    key = task['task_id']
    sdf = folder / 'poses.sdf'
    digest, = [a['sha256'] for a in manifest['artifacts'] if a['name'] == sdf.name]
    require(sha(sdf) == digest, f'{key} SDF drift')
    require(1 <= rank <= len(manifest['poses']), f'{key} missing native rank')
    winner = Chem.SDMolSupplier(str(sdf), removeHs=False)[rank-1]
    require(winner is not None and identity(winner) == state['expected'], f'{key} native identity')
    check(winner, state['expected'])
    cid = manifest['poses'][rank-1]['candidate_id']
    require(winner.GetProp('FERRUMDOCK_MOLECULE_ID') == state['target']
            and winner.GetProp('FERRUMDOCK_CANDIDATE_ID') == str(cid)
            and winner.GetProp('FERRUMDOCK_EXECUTION') ==
            f"backend=cuda optimizer=opt00 seed={task['seed']}", f'{key} native ID or seed')
    pairs = [tuple(map(int, pair.split(':'))) for pair in
             winner.GetProp('FERRUMDOCK_ATOM_SERIAL_MAP').split(',')]
    ptr = {serial: i - 1 for i, serial in pairs}
    require(len(ptr) == len(pairs) == winner.GetNumAtoms()
            and [i for i, _ in pairs] == list(range(1, len(pairs) + 1))
            and [winner.GetAtomWithIdx(ptr[s]).GetAtomicNum() for s in serials] == state['elements'],
            f'{key} native atom mapping')
    pos = winner.GetConformer().GetPositions()[[ptr[s] for s in pool['heavy_serials']]]
    candidate, = [c for c in pool['candidates'] if c['candidate_id'] == cid]
    require(np.allclose(pos, candidate['heavy_coords'], atol=.000051, rtol=0), f'{key} native coordinates')


def validate_task(folder, task, conf, state, row):
    key = task['task_id']
    m = read(folder / 'manifest.json')
    cfg, effort = m['configuration'], m['effort']
    require(m['status'] == 'completed' and cfg['seed'] == task['seed']
            and cfg['backend'] == 'cuda' and cfg['optimizer'] == 'opt00'
            and cfg['cuda_mapping'] == 'ordered-pair-warp4-per-chain'
            and cfg['exhaustiveness'] == 256 and cfg['mc_steps_per_chain'] == 30
            and cfg['local_max_evaluations'] == 128 and cfg['num_modes'] == 9
            and m['objective']['scoring_profile'] == 'vina', f'{key} configuration')
    require(effort['chains_requested'] == 256 and effort['mc_proposals_requested'] == 7680
            and 0 < effort['chains_completed'] <= 256
            and effort['mc_proposals_completed'] == 30 * effort['chains_completed']
            and effort['total_evaluations'] == row['total_evaluations'] > 0
            and effort['num_modes_written'] == row['modes_written'] == len(m['poses']) > 0,
            f'{key} effort')
    receipt = conf['receipt']
    ligand = m['inputs']['ligand']
    require(ligand['molecule_id'] == state['target']
            and ligand['active_torsion_count'] == receipt['torsions'], f'{key} ligand identity')
    for role, digests in [('receptor', state['receptor']),
                          ('ligand', (receipt['fdmol_sha256'], receipt['pdbqt_sha256']))]:
        inp = m['inputs'][role]
        require(inp['fdmol_path'] == task[role]
                and (inp['fdmol_sha256'], inp['pdbqt_sha256']) == digests, f'{key} {role}')
    require(m['box']['source'] == 'box-json' and all(
        m['box'][axis + '_angstrom'] == state['box'][axis] for axis in ('center', 'size')),
        f'{key} box')
    pool = read(folder / 'empirical_pool.json')
    raw = pool['candidates']
    serials = conf['serials']
    require(len(pool['heavy_serials']) == len(serials)
            and set(pool['heavy_serials']) == set(serials)
            and len(raw) == len({c['candidate_id'] for c in raw}) == 20
            and all(c['feasible'] and not c['polished'] for c in raw)
            and np.shape([c['heavy_coords'] for c in raw]) == (20, len(serials), 3)
            and np.isfinite([c['heavy_coords'] for c in raw]).all(), f'{key} pool')
    _, order = features(raw)
    require([raw[i]['candidate_id'] for i in order[:len(m['poses'])]]
            == [p['candidate_id'] for p in m['poses']], f'{key} ranking')
    native(folder, m, pool, task, state, serials)


def validate_batch(root, name, items, lookup, sealed=None):
    folder = root / name
    batch = read(folder / 'batch_manifest.json')
    cfg, accounting = batch['configuration'], batch['accounting']
    require(cfg['backend'] == 'cuda' and cfg['ordered_pair_gradients']
            and cfg['pose_ranking'] == 'empirical-core-v1' and cfg['pose_ranking_pool'] == 20
            and cfg['dump_empirical_pool'] and cfg['resident_mc'], f'{folder} configuration')
    require(accounting['tasks_total'] == accounting['completed'] == len(items)
            and accounting['failed'] == accounting['cancelled'] == 0
            and accounting['pipeline_drained'] and accounting['credits_released'], f'{folder} accounting')
    ids = [t['task_id'] for t in items]
    require(read(root / (name + '.json')) == dict(tasks=items)
            and [r['task_id'] for r in batch['tasks']] == ids
            and {p.name for p in (folder / 'tasks').iterdir()} == set(ids)
            and (sealed is None or set(sealed) == set(ids)), f'{folder} task roster')
    result = {}
    for task, row in zip(items, batch['tasks'], strict=True):
        key = task['task_id']
        require(row['status'] == 'completed' and row['evaluations_complete']
                and row['artifact_dir'] == 'tasks/' + key
                and all(row[k] == task[k] for k in ('seed', 'ligand', 'receptor')), key)
        path = folder / 'tasks' / key
        result[key] = hashes(path)
        require(sealed is None or result[key] == sealed[key], f'{key} seal drift')
        validate_task(path, task, *lookup[task['ligand']], row)
    return result


def preflight(binary, work):
    plan = dict(binary=sha(binary), panel=sha(PANEL), flags=FLAGS, rdkit=rdBase.rdkitVersion,
                prepared={}, sources={})
    panel = read(PANEL)['targets']
    lookup, prior = {}, {}
    for block, (total, eligible) in BLOCKS.items():
        root = work / block
        source = read(root / 'plan.json')
        seal = read(root / 'all.seal.json')
        require(sha(root / 'plan.json') == seal['plan']
                and all(source[k] == plan[k] for k in ('binary', 'panel', 'flags', 'rdkit'))
                and bool(source.get('pb2')) == (block == 'pb1'), f'{block} plan drift')
        prepared = source['prepared']
        with (root / 'roster.csv').open() as stream:
            roster = list(csv.DictReader(stream))
        require(len(roster) == len({r['target'] for r in roster}) == total
                and len(prepared) == eligible
                and [r['target'] for r in roster if r['eligible'] == '1'] == list(prepared)
                and not plan['prepared'].keys() & prepared.keys(), f'{block} eligibility')
        plan['prepared'].update(prepared)
        plan['sources'][block] = dict(plan=seal['plan'], seal=sha(root / 'all.seal.json'),
                                      targets=list(prepared), wall=seal['wall'])
        for target, meta in prepared.items():
            state = inputs(target, meta, None if block == 'pb1' else panel[target]['files'])
            for conf in meta['selected']:
                require(conf['path'] not in lookup, 'duplicate ligand')
                lookup[conf['path']] = (conf, state)
        items = list(tasks(prepared, PRIOR))
        validate_batch(root, 'all', items, lookup, seal['hashes'])
        prior.update({key: (root / 'all/tasks' / key, digest) for key, digest in seal['hashes'].items()})
    return plan, lookup, prior


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream)


def main(binary, work, out):
    out.mkdir()
    plan, lookup, prior = preflight(binary, work)
    extra = list(tasks(plan['prepared'], EXTRA))
    require(len(extra) * 7 == len(prior) * 4
            and not prior.keys() & {t['task_id'] for t in extra}, 'stream overlap or omission')
    write(out / 'plan.json', plan)
    plan_hash = sha(out / 'plan.json')
    for name, items in [('warm', extra[:5]), ('extra', extra)]:
        path = out / (name + '.json')
        write(path, dict(tasks=items))
        with (out / (name + '.log')).open('x') as stream:
            start = time.monotonic()
            subprocess.run([binary, *plan['flags'], '--manifest', path, '--out-dir', out / name],
                           stdout=stream, stderr=stream, check=True, timeout=1200)
            wall = time.monotonic() - start
        measured = validate_batch(out, name, items, lookup)
        write(out / (name + '.seal.json'), dict(hashes=measured, wall=wall, plan=plan_hash))
        print(name, len(items), wall, flush=True)

    merged = out / 'all/tasks'
    merged.mkdir(parents=True)
    combined = list(tasks(plan['prepared'], tuple(sorted(a + b) for a, b in zip(PRIOR, EXTRA))))
    write(out / 'all.json', dict(tasks=combined))
    digests = {}
    for task in combined:
        key = task['task_id']
        source, digest = prior[key] if key in prior else (out / 'extra/tasks' / key, measured[key])
        shutil.copytree(source, merged / key)
        require(hashes(merged / key) == digest, f'{key} copy drift')
        artifacts = read(merged / key / 'manifest.json')['artifacts']
        for artifact in artifacts:
            require(artifact['name'] in ('poses.sdf', 'poses.pdbqt', 'scores.tsv')
                    and sha(merged / key / artifact['name']) == artifact['sha256'],
                    f'{key} artifact drift')
        digests[key] = digest
    require(len(digests) == len(prior) + len(measured), 'merged task count')
    write(out / 'all.seal.json', dict(hashes=digests, wall=wall, plan=plan_hash))
    print('all', len(digests), 'including', len(prior), 'reused')


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*(Path(p).resolve() for p in sys.argv[1:]))
