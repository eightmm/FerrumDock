"""Frozen-list diagnostic only. See RERANK.md for prespecified contrasts."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import run_posebusters_v2 as pb


class Prepared:
    def __init__(self, folder, name):
        path = folder / name
        self.atoms, = [a for a, _ in pb.ce.parse_poses(path.with_suffix('.pdbqt'))]
        self.ids = sorted(self.atoms)
        index = {s: i for i, s in enumerate(self.ids)}
        types = np.array([self.atoms[s][0][1] for s in self.ids])
        self.acceptor = np.isin(types, ['OA', 'NA', 'SA'])
        self.hd = types == 'HD'
        self.heavy = ~np.isin(types, ['HD', 'H'])
        self.parent = np.full(len(index), -1)
        for line in path.with_suffix('.fdmol').read_text().splitlines():
            if line.startswith('atom ') and 'retained_parent=' in line:
                self.parent[index[int(line.split()[1])]] = index[int(line.split('retained_parent=')[1].split()[0])]
        if np.any(self.parent[self.hd] < 0) or not self.heavy[self.parent[self.hd]].all():
            raise ValueError('missing HD parent')
        charges = {int(l[6:11]): float(l[70:76]) for l in path.with_suffix('.pdbqt').read_text().splitlines()
                   if l.startswith(('ATOM  ', 'HETATM'))}
        self.q = np.array([charges[s] for s in self.ids])
        self.xyz = self.positions(self.atoms)

    def positions(self, atoms):
        if atoms.keys() != self.atoms.keys() or any(atoms[s][0] != self.atoms[s][0] for s in self.ids):
            raise ValueError('pose atom identity mismatch')
        return np.array([atoms[s][1] for s in self.ids])


def hydrogen(dh, ha, dist):
    cosine = np.sum(dh * ha, axis=1) / (np.linalg.norm(dh, axis=1) * dist)
    return -0.5 * np.sum(np.clip(cosine, 0, 1)**2 * np.exp(-0.5*((dist-1.95)/0.4)**2))


def corrections(lig, xyz, rec, tree):
    pairs = cKDTree(xyz).sparse_distance_matrix(tree, 8., output_type='ndarray')
    i, j, d = pairs['i'], pairs['j'], pairs['v']
    charge = 8 * np.sum(lig.q[i]*rec.q[j]*(1-(d/8)**2)**2 / np.maximum(d, 2)**2)
    count = np.bincount(i[(d <= 4.5) & rec.heavy[j]], minlength=len(xyz))
    buried = lig.acceptor & (count >= 8)
    buried[i[(d <= 2.5) & rec.hd[j]]] = False
    hb = 0.
    for donor, pos, h, acceptor, other, a in ((lig, xyz, i, rec, rec.xyz, j), (rec, rec.xyz, j, lig, xyz, i)):
        mask = donor.hd[h] & acceptor.acceptor[a] & (d <= 3.5)
        dh = pos[h[mask]] - pos[donor.parent[h[mask]]]
        hb += hydrogen(dh, other[a[mask]] - pos[h[mask]], d[mask])
    return hb, charge, .25 * buried.sum()


def rank(folder, lig, rec, tree, digest):
    path = folder / 'poses.pdbqt'
    if pb._sha256(path) != digest:
        raise ValueError('pose hash drift')
    poses = pb.ce.parse_poses(path)
    with (folder / 'scores.tsv').open() as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    marks = [l.split() for l in path.read_text().splitlines() if l.startswith('REMARK FERRUMDOCK SCORE_KCAL_MOL=')]
    scores, internal, terms = [], [], []
    for k, ((atoms, _), row, mark) in enumerate(zip(poses, rows, marks, strict=True), 1):
        s, u = float(row['reported_score']), float(row['intramolecular'])
        if int(row['rank']) != k or s != float(mark[2].split('=')[1]) or u != float(mark[4].split('=')[1]):
            raise ValueError('score mismatch')
        scores.append(s)
        internal.append(u)
        terms.append(corrections(lig, lig.positions(atoms), rec, tree))
    delta = dict(zip(('hb', 'charge', 'burial'), np.array(terms).T, strict=True))
    delta['internal'] = .25 * (np.asarray(internal) - min(internal))
    delta['combined'] = sum(delta.values())
    if not np.isfinite([scores, *delta.values()]).all():
        raise ValueError('nonfinite score')
    return poses, {'original': 0, **{k: int(np.argmin(scores + v)) for k, v in delta.items()}}


def evaluate(args):
    raw = json.loads(args.manifest.read_text())['targets']
    targets = {t['target_id']: t for t in raw if t['prep_status'] == 'prepared'}
    records = [json.loads(l) for l in (args.full/'fd.jsonl').read_text().splitlines()]
    pb._validate_records(records, raw, list(range(42, 47)))
    lookup = {(r['target_id'], r['seed']): r for r in records}
    if len(targets) != 139 or len(raw) != 308:
        raise ValueError('wrong cohort')
    rows = []
    for tid, t in sorted(targets.items()):
        d = Path(t['target_dir'])
        if any(pb._sha256(d/k) != t['prepared_sha256'][k] for k in pb.PREPARED_FILES):
            raise ValueError('input drift')
        lig, rec = Prepared(d, 'ligand'), Prepared(d, 'receptor')
        tree = cKDTree(rec.xyz)
        _, heavy, ref, _ = pb._load_target_geometry(d, verify_reference_graph=True)
        perms, method = pb.rep.rdkit_symmetry_permutations(d, heavy, ref)
        if method != pb.MEASURED_SYMMETRY_METHOD:
            raise ValueError('missing symmetry')
        ref_xyz = np.array([ref[s] for s in heavy])
        for seed in range(42, 47):
            r = lookup[tid, seed]
            folder = args.full/'fd'/f'{tid}-42'/'out/tasks'/f'{tid}-{seed}'
            poses, winners = rank(folder, lig, rec, tree, r['poses_sha256'])
            hits = []
            for (atoms, _), check in zip(poses, r['pb_pose_checks'], strict=True):
                xyz = np.array([atoms[s][1] for s in heavy])
                sq = ((xyz[np.asarray(perms)] - ref_xyz)**2).sum(axis=2).mean(axis=1).min()
                hits.append(int(sq <= 4 and check['pb_valid']))
            if any(hits) != r['top9_joint'] or hits[0] != (r['top1_sym_rmsd'] <= 2 and r['top1_pb_valid']):
                raise ValueError('baseline mismatch')
            rows.append(dict(target_id=tid, seed=seed, top9=int(any(hits)), **{k: hits[v] for k,v in winners.items()},
                             **{k+'_rank': v+1 for k,v in winners.items()}))
    if (sum(x['original'] for x in rows), sum(x['top9'] for x in rows)) != (359,545):
        raise ValueError('wrong baseline')
    return rows


def summarize(rows):
    samples = np.random.default_rng(20240601).integers(0,139,(10000,139))
    for arm in ('original','hb','charge','burial','internal','combined'):
        diff = np.array([x[arm]-x['original'] for x in rows])
        low,high = np.percentile(diff.reshape(139,5).mean(axis=1)[samples].mean(axis=1)*100,[2.5,97.5])
        yield dict(arm=arm,hits=sum(x[arm] for x in rows),n=len(rows),flips=sum(x[arm+'_rank']!=1 for x in rows),
                   gains=int(sum(diff>0)),losses=int(sum(diff<0)),delta_pp=diff.mean()*100,low_pp=low,high_pp=high)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','full','out'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    with np.errstate(invalid='raise', divide='raise'):
        rows = evaluate(args)
    summary = list(summarize(rows))
    args.out.mkdir()
    for name, data in [('summary',summary),('trials',rows)]:
        with (args.out/(name+'.csv')).open('x',newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(summary)
