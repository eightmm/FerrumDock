"""Frozen top-three blind reranking. Reference coordinates only enter evaluation."""
import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from frozen24 import CORE, features, read, sha
from eval_panel_ms3 import save, poses, load_heavy_crystal, compute_heavy_automorphisms, symmetry_rmsd


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def probe(binary, rec, lig, serials, xyz):
    text = [' '.join(map(str, serials))]
    text.extend(' '.join(map(str, pose.flatten())) for pose in np.asarray(xyz))
    run = subprocess.run([binary, rec, lig], input='\n'.join(text)+'\n', capture_output=True, text=True, timeout=120)
    if run.returncode:
        raise ValueError((lig, run.stderr))
    result = np.loadtxt(run.stdout.splitlines())
    assert result.shape == (15, 11) and np.isfinite(result).all()
    assert (result[:, :10] <= 0).all() and ((0 <= result[:, 10]) & (result[:, 10] <= 1)).all()
    return result.reshape(5, 3, 11)


def scores(base, extras, mask):
    metal = extras[..., mask & 7]
    if mask & 32:
        metal = metal * extras[..., 10]
    score = base[..., 0] + 1.125 * metal + .0625 * base[..., 1]
    if mask & 8:
        score += .15 * extras[..., 8]
    if mask & 16:
        score += .15 * extras[..., 9]
    return score


def collect(binary, pb, panel, run, out):
    q = pb/'quality24'
    pool = q/'pool20'
    z = dict(np.load(q/'x20.npz'))
    assert sha(pool/'sealed.json') == str(z['seal_sha'])
    tasks = sorted(read(pool/'sealed.json')['rows'], key=lambda r: (r['target'], r['seed']))
    plan = read(run/'paired1/plan.json')
    meta = read(Path('benchmarks/panel_v2/manifest.json'))['targets']
    prior = {(r['target'], int(r['seed'])): r for r in rows(run/'report1/trials.csv')}
    expected = {(r['target'], int(r['seed'])): r for r in rows(q/'guard2/candidates.csv')
                if r['model'] == 'metal_strain' and r['reorder_first'] == '3'}
    assert len(tasks) == 1540 and len(meta) == 121

    def target(index):
        panel_mode = index >= 308
        if panel_mode:
            t = plan['targets'][index-308]
            folder = panel/'targets'/t
            rec, lig = folder/'receptor.fdmol', folder/'ligand.fdmol'
            for name, file in meta[t]['files'].items():
                assert sha(folder/name) == file['sha256']
            serials, ref, _, _ = load_heavy_crystal(folder/'crystal_ligand_heavy.json')
            perms, _ = compute_heavy_automorphisms(lig, folder/'ligand.pdbqt', serials, ref, max_matches=4097)
            assert 0 < len(perms) <= 4096
            arm = 'a-G1' if index-308 < 60 else 'b-G1'
            seal = read(run/'paired1'/(arm+'.seal.json'))['hashes']
        else:
            t = tasks[index*5]['target']
            folder = pb/'quality23/all23b'/t
            rec, lig = folder/'receptor/receptor.fdmol', folder/'ligand/ligand.fdmol'
        xyz, data, labels, ids, check = [], [], [], [], []
        for j, seed in enumerate(range(42, 47)):
            if panel_mode:
                k = f'{t}__s{seed}'
                path = run/'terms1/tasks'/k/'empirical_pool.json'
                _, native, coords = poses(run/'paired1'/arm/'tasks'/k, seal[k], serials)
                labels.append([symmetry_rmsd(coords[i], ref, perms)[1] for i in native[:3]])
                check.append(int(prior[t, seed]['MS3_id']))
            else:
                i = index*5+j
                r = tasks[i]
                assert (t, seed) == (r['target'], r['seed']) == (z['targets'][i], z['seeds'][i])
                path = pool/str(r['part'])/'tasks'/r['task']/'empirical_pool.json'
                assert sha(path) == r['pool_sha']
                manifest = path.with_name('manifest.json')
                assert sha(manifest) == r['manifest_sha']
                native = [v['candidate_id'] for v in read(manifest)['poses']]
                check.append(int(expected[t, seed]['id1']))
            obj = read(path)
            if not j and not panel_mode:
                serials = obj['heavy_serials']
            assert serials == obj['heavy_serials']
            cs = obj['candidates']
            assert all(c['feasible'] and not c['polished'] for c in cs)
            x, order = features(cs)
            top = order[:3]
            assert [cs[a]['candidate_id'] for a in top] == native[:3]
            ids.append(native[:3])
            if not panel_mode:
                assert [cs[a]['candidate_id'] for a in top] == z['ids'][i, top].tolist()
                labels.append(z['rmsd'][i, top])
            pose = np.array([cs[a]['heavy_coords'] for a in top])
            if panel_mode:
                assert np.allclose(pose, [coords[a] for a in native[:3]], atol=.000501, rtol=0)
            xyz.extend(pose)
            data.append(np.column_stack((np.add.accumulate(x[top]*CORE, axis=1)[:, -1], x[top, 11], x[top, 17])))
        extras = probe(binary, rec, lig, serials, xyz)
        base = np.asarray(data)
        assert np.allclose(extras[:, :, 0], base[:, :, 2], rtol=0, atol=1e-8), (t, extras[:, :, 0], base[:, :, 2])
        picked = scores(base, extras, 0).argmin(axis=1)
        assert np.array_equal(np.asarray(ids)[np.arange(5), picked], check), t
        return t, ids, data, extras, labels

    with ThreadPoolExecutor(6) as executor:
        samples = list(executor.map(target, range(429)))
    names, ids, base, extras, rms = map(np.array, zip(*samples))
    np.savez(out/'keys.npz', names=names, ids=ids, base=base, extras=extras, rms=rms, binary=sha(binary))


def report(out):
    z = np.load(out/'keys.npz')
    names, base, extras, rms = (z[k] for k in ('names', 'base', 'extras', 'rms'))
    hit = rms <= 2
    g1 = hit[:, :, 0]
    picks = np.stack([scores(base, extras, mask).argmin(axis=2) for mask in range(64)])
    success = np.take_along_axis(hit[None], picks[..., None], axis=3)[..., 0]
    assert [g1[:308].sum(), g1[308:].sum(), success[0,:308].sum(), success[0,308:].sum()] == [851,375,890,371]
    summary, targets = [], []
    for panel, sl in [('pb2', slice(308)), ('panel', slice(308, None))]:
        rng = np.random.default_rng(20261226)
        n = len(names[sl])
        draws = rng.integers(n, size=(10000, n))
        for mask, h in enumerate(success[:, sl]):
            ref = success[0, sl]
            delta = h.sum(axis=1)-ref.sum(axis=1)
            lo, hi = np.quantile(delta[draws].mean(axis=1)*20, [.025, .975])
            row = dict(panel=panel, mask=mask, top1=h.sum(), gain=(h & ~ref).sum(), loss=(~h & ref).sum(),
                       changed=(picks[mask, sl] != picks[0, sl]).sum(), lower=lo, upper=hi)
            summary.append(row)
            if mask in (0, 1, 2, 4, 7, 8, 16, 32, 63):
                print(panel, mask, *[int(row[k]) for k in ('top1','gain','loss','changed')], round(lo,2),round(hi,2))
            for t, change, y, v in zip(names[sl], delta, h, ref):
                targets.append(dict(panel=panel, mask=mask, target=t, MS3=v.sum(), hits=y.sum(), delta=change))
    save(out/'summary.csv', summary)
    save(out/'targets.csv', targets)
    np.save(out/'picks.npy', picks)
    (out/'seal.json').write_text(json.dumps({n:sha(out/n) for n in ['keys.npz','picks.npy','summary.csv','targets.csv']}))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    *inputs, output = map(Path, sys.argv[1:])
    output.mkdir()
    collect(*inputs, output)
    report(output)
